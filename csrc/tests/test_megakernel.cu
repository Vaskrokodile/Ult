#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "ult/core/test_harness.hpp"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/megakernel/persistent_decode.cuh"
#include "ult/ult_c_api.h"

namespace ult_mega_test_detail {

using ult::megakernel::kBlockThreads;
using ult::megakernel::kShortConvLen;
using ult::megakernel::kShortConvStateL;
using ult::megakernel::kW4GroupSize;
using ult::megakernel::kWarpsPerBlock;

/* =========================================================================
 * Unfused Sequential Reference GPU Kernels (1 launch per op = 36 launches)
 * Exact same math & layouts as the persistent megakernel for apples-to-apples
 * parity and single-launch vs multi-launch latency comparison.
 * ========================================================================= */

__global__ void seq_rmsnorm_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__       out,
    uint32_t                     dim_k,
    float                        eps
) {
    __shared__ float s_red[32];
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < dim_k; i += blockDim.x) {
        const float v = ult::bf16_to_f32(x[i]);
        local_sq = fmaf(v, v, local_sq);
    }

    const float warp_sq = ult::warp_reduce_sum(local_sq);
    if (lane_id == 0u) {
        s_red[warp_id] = warp_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float val = (lane_id < (blockDim.x >> 5)) ? s_red[lane_id] : 0.0f;
        val = ult::warp_reduce_sum(val);
        if (lane_id == 0u) {
            s_red[0] = rsqrtf(val / static_cast<float>(dim_k) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_red[0];
    for (uint32_t i = tid; i < dim_k; i += blockDim.x) {
        const float v = ult::bf16_to_f32(x[i]);
        const float g = ult::bf16_to_f32(w[i]);
        out[i] = ult::f32_to_bf16(v * inv_rms * g);
    }
}

__device__ __forceinline__ float seq_dot_w4_u32(
    uint32_t                  word,
    const float* __restrict__ act_ptr
) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b  = (word >> (i * 8)) & 0xFFu;
        const float    w0 = static_cast<float>(static_cast<int32_t>(b & 0x0Fu) - 8);
        const float    w1 = static_cast<float>(static_cast<int32_t>(b >> 4) - 8);
        sum = fmaf(w0, act_ptr[i * 2],     sum);
        sum = fmaf(w1, act_ptr[i * 2 + 1], sum);
    }
    return sum;
}

__global__ void seq_w4a16_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__  w_q4,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__       dst,
    uint32_t                     dim_m,
    uint32_t                     dim_k
) {
    __shared__ float s_act[64 * 33];
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t k = tid; k < dim_k; k += blockDim.x) {
        s_act[(k >> 5) * 33u + (k & 31u)] = ult::bf16_to_f32(x_bf16[k]);
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= dim_m) {
        return;
    }

    const uint32_t        row_bytes  = dim_k >> 1;
    const uint32_t        num_groups = dim_k / kW4GroupSize;
    const uint4* const    row_v4     = reinterpret_cast<const uint4*>(
        w_q4 + static_cast<size_t>(row) * row_bytes);
    const uint16_t* const row_scales = scales + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (uint32_t g = lane_id; g < num_groups; g += 32u) {
        const uint4 packed = row_v4[g];
        const float* a     = s_act + g * 33u;
        float g_dot = seq_dot_w4_u32(packed.x, a + 0);
        g_dot += seq_dot_w4_u32(packed.y, a + 8);
        g_dot += seq_dot_w4_u32(packed.z, a + 16);
        g_dot += seq_dot_w4_u32(packed.w, a + 24);
        acc = fmaf(g_dot, ult::bf16_to_f32(row_scales[g]), acc);
    }

    acc = ult::warp_reduce_sum(acc);
    if (lane_id == 0u) {
        dst[row] = ult::f32_to_bf16(acc);
    }
}

__global__ void seq_swiglu_mlp_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__  w_gu,
    const uint16_t* __restrict__ s_gu,
    uint16_t* __restrict__       dst,
    uint32_t                     dim_m,
    uint32_t                     dim_k
) {
    __shared__ float s_act[64 * 33];
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t k = tid; k < dim_k; k += blockDim.x) {
        s_act[(k >> 5) * 33u + (k & 31u)] = ult::bf16_to_f32(x_bf16[k]);
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= dim_m) {
        return;
    }

    const uint32_t        row_bytes  = dim_k >> 1;
    const uint32_t        pair_bytes = row_bytes << 1;
    const uint32_t        num_groups = dim_k / kW4GroupSize;
    const uint8_t* const  pair_base  = w_gu + static_cast<size_t>(row) * pair_bytes;
    const uint4* const    gate_v4    = reinterpret_cast<const uint4*>(pair_base);
    const uint4* const    up_v4      = reinterpret_cast<const uint4*>(pair_base + row_bytes);

    const size_t          s_base      = static_cast<size_t>(row) * 2u * num_groups;
    const uint16_t* const gate_scales = s_gu + s_base;
    const uint16_t* const up_scales   = s_gu + s_base + num_groups;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
    for (uint32_t g = lane_id; g < num_groups; g += 32u) {
        const uint4 gp = gate_v4[g];
        const uint4 up = up_v4[g];
        const float* a = s_act + g * 33u;
        float g_dot = seq_dot_w4_u32(gp.x, a + 0) + seq_dot_w4_u32(gp.y, a + 8) +
                      seq_dot_w4_u32(gp.z, a + 16) + seq_dot_w4_u32(gp.w, a + 24);
        float u_dot = seq_dot_w4_u32(up.x, a + 0) + seq_dot_w4_u32(up.y, a + 8) +
                      seq_dot_w4_u32(up.z, a + 16) + seq_dot_w4_u32(up.w, a + 24);
        gate_acc = fmaf(g_dot, ult::bf16_to_f32(gate_scales[g]), gate_acc);
        up_acc   = fmaf(u_dot, ult::bf16_to_f32(up_scales[g]),   up_acc);
    }

    gate_acc = ult::warp_reduce_sum(gate_acc);
    up_acc   = ult::warp_reduce_sum(up_acc);
    if (lane_id == 0u) {
        dst[row] = ult::f32_to_bf16(ult::silu_exact(gate_acc) * up_acc);
    }
}

__global__ void seq_shortconv_l7_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__       dst_bf16,
    uint16_t* __restrict__       state_ring,
    uint32_t                     dim_k,
    int                          position,
    bool                         update_ring
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim_k) {
        return;
    }

    const uint32_t cur_slot = static_cast<uint32_t>(position % static_cast<int>(kShortConvStateL));
    const uint16_t x_bits   = x_bf16[c];
    const float    x_val    = ult::bf16_to_f32(x_bits);
    const uint16_t* wc      = w_conv + static_cast<size_t>(c) * kShortConvLen;

    float acc = ult::bf16_to_f32(wc[0]) * x_val;
#pragma unroll
    for (uint32_t tap = 1u; tap < kShortConvLen; ++tap) {
        const uint32_t slot = (cur_slot + kShortConvStateL - tap) % kShortConvStateL;
        const float    hist = ult::bf16_to_f32(
            state_ring[static_cast<size_t>(slot) * dim_k + c]);
        acc = fmaf(ult::bf16_to_f32(wc[tap]), hist, acc);
    }

    dst_bf16[c] = ult::f32_to_bf16(acc);
    if (update_ring) {
        state_ring[static_cast<size_t>(cur_slot) * dim_k + c] = x_bits;
    }
}

__global__ void seq_residual_add_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__       dst,
    uint32_t                     dim_k,
    float                        scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim_k) {
        return;
    }
    const float s = (scale == 0.0f) ? 1.0f : scale;
    dst[i] = ult::f32_to_bf16(fmaf(s, ult::bf16_to_f32(b[i]), ult::bf16_to_f32(a[i])));
}

/* Launch the exact same UltMegaOp tape via separate sequential kernels */
void launch_sequential_tape(
    const std::vector<UltMegaOp>& h_ops,
    int                           position,
    cudaStream_t                  stream
) {
    for (const auto& op : h_ops) {
        if (op.op_type == ULT_MEGA_OP_END) {
            break;
        }
        switch (op.op_type) {
            case ULT_MEGA_OP_RMSNORM:
                seq_rmsnorm_kernel<<<1, kBlockThreads, 0, stream>>>(
                    static_cast<const uint16_t*>(op.src_a),
                    static_cast<const uint16_t*>(op.src_b),
                    static_cast<uint16_t*>(op.dst),
                    op.dim_k,
                    op.scalar_f32);
                break;

            case ULT_MEGA_OP_W4A16_GEMV: {
                const uint32_t blocks = (op.dim_m + kWarpsPerBlock - 1u) / kWarpsPerBlock;
                seq_w4a16_gemv_kernel<<<blocks, kBlockThreads, 0, stream>>>(
                    static_cast<const uint16_t*>(op.src_a),
                    static_cast<const uint8_t*>(op.src_b),
                    static_cast<const uint16_t*>(op.src_c),
                    static_cast<uint16_t*>(op.dst),
                    op.dim_m,
                    op.dim_k);
                break;
            }

            case ULT_MEGA_OP_SHORTCONV_L7: {
                const uint32_t blocks = (op.dim_k + kBlockThreads - 1u) / kBlockThreads;
                const bool update_ring = ((op.flags & ULT_MEGA_FLAG_NO_STATE_UPDATE) == 0u);
                seq_shortconv_l7_kernel<<<blocks, kBlockThreads, 0, stream>>>(
                    static_cast<const uint16_t*>(op.src_a),
                    static_cast<const uint16_t*>(op.src_b),
                    static_cast<uint16_t*>(op.dst),
                    static_cast<uint16_t*>(op.aux_ptr),
                    op.dim_k,
                    position,
                    update_ring);
                break;
            }

            case ULT_MEGA_OP_RESIDUAL_ADD: {
                const uint32_t blocks = (op.dim_k + kBlockThreads - 1u) / kBlockThreads;
                seq_residual_add_kernel<<<blocks, kBlockThreads, 0, stream>>>(
                    static_cast<const uint16_t*>(op.src_a),
                    static_cast<const uint16_t*>(op.src_b),
                    static_cast<uint16_t*>(op.dst),
                    op.dim_k,
                    op.scalar_f32);
                break;
            }

            case ULT_MEGA_OP_SWIGLU_MLP: {
                const uint32_t blocks = (op.dim_m + kWarpsPerBlock - 1u) / kWarpsPerBlock;
                seq_swiglu_mlp_kernel<<<blocks, kBlockThreads, 0, stream>>>(
                    static_cast<const uint16_t*>(op.src_a),
                    static_cast<const uint8_t*>(op.src_b),
                    static_cast<const uint16_t*>(op.src_c),
                    static_cast<uint16_t*>(op.dst),
                    op.dim_m,
                    op.dim_k);
                break;
            }

            default:
                break;
        }
    }
}

/* =========================================================================
 * CPU FP32 Exact Reference for the 4-Layer Transformer/ShortConv Block
 * ========================================================================= */

void cpu_rmsnorm(
    const std::vector<uint16_t>& x,
    const std::vector<uint16_t>& w,
    std::vector<uint16_t>&       out,
    uint32_t                     dim_k,
    float                        eps
) {
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim_k; ++i) {
        const double v = static_cast<double>(ult::bf16_to_f32(x[i]));
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim_k) + static_cast<double>(eps));
    for (uint32_t i = 0; i < dim_k; ++i) {
        const double v = static_cast<double>(ult::bf16_to_f32(x[i]));
        const double g = static_cast<double>(ult::bf16_to_f32(w[i]));
        out[i] = ult::f32_to_bf16(static_cast<float>(v * inv_rms * g));
    }
}

void cpu_w4a16_gemv(
    const std::vector<uint16_t>& x,
    const std::vector<uint8_t>&  w_q4,
    const std::vector<uint16_t>& scales,
    std::vector<uint16_t>&       out,
    uint32_t                     dim_m,
    uint32_t                     dim_k
) {
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;
    for (uint32_t r = 0; r < dim_m; ++r) {
        double acc = 0.0;
        for (uint32_t g = 0; g < num_groups; ++g) {
            double g_sum = 0.0;
            const size_t b_base = static_cast<size_t>(r) * row_bytes + static_cast<size_t>(g) * 16u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = w_q4[b_base + j];
                const double  w0   = static_cast<double>(static_cast<int32_t>(byte & 0x0Fu) - 8);
                const double  w1   = static_cast<double>(static_cast<int32_t>(byte >> 4) - 8);
                const uint32_t k0  = g * kW4GroupSize + j * 2u;
                g_sum += w0 * static_cast<double>(ult::bf16_to_f32(x[k0]));
                g_sum += w1 * static_cast<double>(ult::bf16_to_f32(x[k0 + 1u]));
            }
            const double scale = static_cast<double>(
                ult::bf16_to_f32(scales[static_cast<size_t>(r) * num_groups + g]));
            acc += g_sum * scale;
        }
        out[r] = ult::f32_to_bf16(static_cast<float>(acc));
    }
}

void cpu_swiglu_mlp(
    const std::vector<uint16_t>& x,
    const std::vector<uint8_t>&  w_gu,
    const std::vector<uint16_t>& s_gu,
    std::vector<uint16_t>&       out,
    uint32_t                     dim_m,
    uint32_t                     dim_k
) {
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t pair_bytes = row_bytes << 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;
    for (uint32_t r = 0; r < dim_m; ++r) {
        double gate_acc = 0.0;
        double up_acc   = 0.0;
        const size_t gate_base = static_cast<size_t>(r) * pair_bytes;
        const size_t up_base   = gate_base + row_bytes;
        const size_t sg_base   = static_cast<size_t>(r) * 2u * num_groups;
        const size_t su_base   = sg_base + num_groups;

        for (uint32_t g = 0; g < num_groups; ++g) {
            double g_sum = 0.0;
            double u_sum = 0.0;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t gb = w_gu[gate_base + static_cast<size_t>(g) * 16u + j];
                const uint8_t ub = w_gu[up_base + static_cast<size_t>(g) * 16u + j];
                const uint32_t k0 = g * kW4GroupSize + j * 2u;
                const double a0 = static_cast<double>(ult::bf16_to_f32(x[k0]));
                const double a1 = static_cast<double>(ult::bf16_to_f32(x[k0 + 1u]));
                g_sum += static_cast<double>(static_cast<int32_t>(gb & 0x0Fu) - 8) * a0 +
                         static_cast<double>(static_cast<int32_t>(gb >> 4) - 8) * a1;
                u_sum += static_cast<double>(static_cast<int32_t>(ub & 0x0Fu) - 8) * a0 +
                         static_cast<double>(static_cast<int32_t>(ub >> 4) - 8) * a1;
            }
            gate_acc += g_sum * static_cast<double>(ult::bf16_to_f32(s_gu[sg_base + g]));
            up_acc   += u_sum * static_cast<double>(ult::bf16_to_f32(s_gu[su_base + g]));
        }
        const float val = ult::silu_exact(static_cast<float>(gate_acc)) * static_cast<float>(up_acc);
        out[r] = ult::f32_to_bf16(val);
    }
}

void cpu_shortconv_l7(
    const std::vector<uint16_t>& x,
    const std::vector<uint16_t>& w_conv,
    std::vector<uint16_t>&       out,
    std::vector<uint16_t>&       state_ring,
    uint32_t                     dim_k,
    int                          position,
    bool                         update_ring
) {
    const uint32_t cur_slot = static_cast<uint32_t>(position % static_cast<int>(kShortConvStateL));
    for (uint32_t c = 0; c < dim_k; ++c) {
        double acc = static_cast<double>(ult::bf16_to_f32(w_conv[static_cast<size_t>(c) * kShortConvLen])) *
                     static_cast<double>(ult::bf16_to_f32(x[c]));
        for (uint32_t tap = 1u; tap < kShortConvLen; ++tap) {
            const uint32_t slot = (cur_slot + kShortConvStateL - tap) % kShortConvStateL;
            acc += static_cast<double>(ult::bf16_to_f32(w_conv[static_cast<size_t>(c) * kShortConvLen + tap])) *
                   static_cast<double>(ult::bf16_to_f32(state_ring[static_cast<size_t>(slot) * dim_k + c]));
        }
        out[c] = ult::f32_to_bf16(static_cast<float>(acc));
        if (update_ring) {
            state_ring[static_cast<size_t>(cur_slot) * dim_k + c] = x[c];
        }
    }
}

void cpu_residual_add(
    const std::vector<uint16_t>& a,
    const std::vector<uint16_t>& b,
    std::vector<uint16_t>&       out,
    uint32_t                     dim_k,
    float                        scale
) {
    const float s = (scale == 0.0f) ? 1.0f : scale;
    for (uint32_t i = 0; i < dim_k; ++i) {
        out[i] = ult::f32_to_bf16(ult::bf16_to_f32(a[i]) + s * ult::bf16_to_f32(b[i]));
    }
}

/* =========================================================================
 * 4-Layer Test Fixture (Host + Device Buffers & Op-Tape Builder)
 * ========================================================================= */

struct LayerHostWeights {
    std::vector<uint16_t> norm1_w;
    std::vector<uint8_t>  w_in_q4;
    std::vector<uint16_t> s_in;
    std::vector<uint16_t> conv_w;
    std::vector<uint16_t> conv_state_init;
    std::vector<uint8_t>  w_out_q4;
    std::vector<uint16_t> s_out;
    std::vector<uint16_t> norm2_w;
    std::vector<uint8_t>  w_gu_q4;
    std::vector<uint16_t> s_gu;
    std::vector<uint8_t>  w_down_q4;
    std::vector<uint16_t> s_down;
};

struct LayerDeviceBuffers {
    uint16_t* d_norm1_w    = nullptr;
    uint8_t*  d_w_in_q4    = nullptr;
    uint16_t* d_s_in       = nullptr;
    uint16_t* d_conv_w     = nullptr;
    uint16_t* d_conv_state = nullptr;
    uint8_t*  d_w_out_q4   = nullptr;
    uint16_t* d_s_out      = nullptr;
    uint16_t* d_norm2_w    = nullptr;
    uint8_t*  d_w_gu_q4    = nullptr;
    uint16_t* d_s_gu       = nullptr;
    uint8_t*  d_w_down_q4  = nullptr;
    uint16_t* d_s_down     = nullptr;
};

struct FourLayerFixture {
    static constexpr int      kNumLayers = 4;
    static constexpr uint32_t kHiddenDim = 1024u;
    static constexpr uint32_t kMlpDim    = 2048u;
    static constexpr float    kEps       = 1.0e-6f;

    std::vector<uint16_t>           h_input;
    std::vector<LayerHostWeights>   h_layers;
    std::vector<LayerDeviceBuffers> d_layers;

    uint16_t*  d_hidden  = nullptr;
    uint16_t*  d_buf_a   = nullptr;
    uint16_t*  d_buf_b   = nullptr;
    uint16_t*  d_mlp_mid = nullptr;
    UltMegaOp* d_ops     = nullptr;

    std::vector<UltMegaOp> h_ops;
    size_t                 bytes_per_step = 0u;

    FourLayerFixture() : h_layers(kNumLayers), d_layers(kNumLayers) {
        std::mt19937 rng(20261218u);
        std::uniform_real_distribution<float> dist_act(-1.0f, 1.0f);
        std::uniform_real_distribution<float> dist_norm(0.8f, 1.2f);
        std::uniform_real_distribution<float> dist_scale(0.002f, 0.008f);
        std::uniform_real_distribution<float> dist_conv(-0.25f, 0.25f);
        std::uniform_int_distribution<int>    dist_q4(1, 14); /* [-7, +6] symmetric int4 */

        auto fill_q4 = [&](std::vector<uint8_t>& vec, size_t nbytes) {
            vec.resize(nbytes);
            for (size_t i = 0; i < nbytes; ++i) {
                const uint8_t lo = static_cast<uint8_t>(dist_q4(rng) & 0x0F);
                const uint8_t hi = static_cast<uint8_t>(dist_q4(rng) & 0x0F);
                vec[i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        };

        auto fill_bf16 = [&](std::vector<uint16_t>& vec, size_t n, std::uniform_real_distribution<float>& d) {
            vec.resize(n);
            for (size_t i = 0; i < n; ++i) {
                vec[i] = ult::f32_to_bf16(d(rng));
            }
        };

        fill_bf16(h_input, kHiddenDim, dist_act);

        const uint32_t h_groups   = kHiddenDim / kW4GroupSize;
        const uint32_t mlp_groups = kMlpDim / kW4GroupSize;

        for (int l = 0; l < kNumLayers; ++l) {
            auto& hl = h_layers[static_cast<size_t>(l)];
            auto& dl = d_layers[static_cast<size_t>(l)];

            fill_bf16(hl.norm1_w, kHiddenDim, dist_norm);
            fill_q4(hl.w_in_q4, static_cast<size_t>(kHiddenDim) * (kHiddenDim / 2u));
            fill_bf16(hl.s_in, static_cast<size_t>(kHiddenDim) * h_groups, dist_scale);
            fill_bf16(hl.conv_w, static_cast<size_t>(kHiddenDim) * kShortConvLen, dist_conv);
            fill_bf16(hl.conv_state_init, static_cast<size_t>(kShortConvStateL) * kHiddenDim, dist_act);
            fill_q4(hl.w_out_q4, static_cast<size_t>(kHiddenDim) * (kHiddenDim / 2u));
            fill_bf16(hl.s_out, static_cast<size_t>(kHiddenDim) * h_groups, dist_scale);
            fill_bf16(hl.norm2_w, kHiddenDim, dist_norm);
            fill_q4(hl.w_gu_q4, static_cast<size_t>(kMlpDim) * 2u * (kHiddenDim / 2u));
            fill_bf16(hl.s_gu, static_cast<size_t>(kMlpDim) * 2u * h_groups, dist_scale);
            fill_q4(hl.w_down_q4, static_cast<size_t>(kHiddenDim) * (kMlpDim / 2u));
            fill_bf16(hl.s_down, static_cast<size_t>(kHiddenDim) * mlp_groups, dist_scale);

            auto alloc_copy = [](auto** d_ptr, const auto& h_vec) {
                const size_t nb = h_vec.size() * sizeof(h_vec[0]);
                ULT_CHECK(cudaMalloc(d_ptr, nb) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(*d_ptr, h_vec.data(), nb, cudaMemcpyHostToDevice) == cudaSuccess);
            };

            alloc_copy(&dl.d_norm1_w,    hl.norm1_w);
            alloc_copy(&dl.d_w_in_q4,    hl.w_in_q4);
            alloc_copy(&dl.d_s_in,       hl.s_in);
            alloc_copy(&dl.d_conv_w,     hl.conv_w);
            alloc_copy(&dl.d_conv_state, hl.conv_state_init);
            alloc_copy(&dl.d_w_out_q4,   hl.w_out_q4);
            alloc_copy(&dl.d_s_out,      hl.s_out);
            alloc_copy(&dl.d_norm2_w,    hl.norm2_w);
            alloc_copy(&dl.d_w_gu_q4,    hl.w_gu_q4);
            alloc_copy(&dl.d_s_gu,       hl.s_gu);
            alloc_copy(&dl.d_w_down_q4,  hl.w_down_q4);
            alloc_copy(&dl.d_s_down,     hl.s_down);

            bytes_per_step +=
                hl.norm1_w.size() * 2u +
                hl.w_in_q4.size() + hl.s_in.size() * 2u +
                hl.conv_w.size() * 2u + hl.conv_state_init.size() * 2u +
                hl.w_out_q4.size() + hl.s_out.size() * 2u +
                hl.norm2_w.size() * 2u +
                hl.w_gu_q4.size() + hl.s_gu.size() * 2u +
                hl.w_down_q4.size() + hl.s_down.size() * 2u;
        }

        ULT_CHECK(cudaMalloc(&d_hidden,  kHiddenDim * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_buf_a,   kHiddenDim * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_buf_b,   kHiddenDim * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_mlp_mid, kMlpDim * sizeof(uint16_t)) == cudaSuccess);

        build_tape(ULT_MEGA_FLAG_NONE);
    }

    ~FourLayerFixture() {
        cudaFree(d_ops);
        cudaFree(d_mlp_mid);
        cudaFree(d_buf_b);
        cudaFree(d_buf_a);
        cudaFree(d_hidden);
        for (auto& dl : d_layers) {
            cudaFree(dl.d_s_down);
            cudaFree(dl.d_w_down_q4);
            cudaFree(dl.d_s_gu);
            cudaFree(dl.d_w_gu_q4);
            cudaFree(dl.d_norm2_w);
            cudaFree(dl.d_s_out);
            cudaFree(dl.d_w_out_q4);
            cudaFree(dl.d_conv_state);
            cudaFree(dl.d_conv_w);
            cudaFree(dl.d_s_in);
            cudaFree(dl.d_w_in_q4);
            cudaFree(dl.d_norm1_w);
        }
    }

    void build_tape(uint32_t conv_flags) {
        h_ops.clear();
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& dl = d_layers[static_cast<size_t>(l)];

            /* 1. RMSNorm: d_hidden -> d_buf_a */
            UltMegaOp op1{};
            op1.op_type    = ULT_MEGA_OP_RMSNORM;
            op1.dim_k      = kHiddenDim;
            op1.scalar_f32 = kEps;
            op1.src_a      = d_hidden;
            op1.src_b      = dl.d_norm1_w;
            op1.dst        = d_buf_a;
            h_ops.push_back(op1);

            /* 2. W4A16 GEMV (in_proj): d_buf_a -> d_buf_b */
            UltMegaOp op2{};
            op2.op_type = ULT_MEGA_OP_W4A16_GEMV;
            op2.dim_m   = kHiddenDim;
            op2.dim_k   = kHiddenDim;
            op2.aux_u32 = kW4GroupSize;
            op2.src_a   = d_buf_a;
            op2.src_b   = dl.d_w_in_q4;
            op2.src_c   = dl.d_s_in;
            op2.dst     = d_buf_b;
            h_ops.push_back(op2);

            /* 3. ShortConv L=7: d_buf_b -> d_buf_a */
            UltMegaOp op3{};
            op3.op_type = ULT_MEGA_OP_SHORTCONV_L7;
            op3.flags   = conv_flags;
            op3.dim_k   = kHiddenDim;
            op3.aux_u32 = kShortConvLen;
            op3.src_a   = d_buf_b;
            op3.src_b   = dl.d_conv_w;
            op3.dst     = d_buf_a;
            op3.aux_ptr = dl.d_conv_state;
            h_ops.push_back(op3);

            /* 4. W4A16 GEMV (out_proj): d_buf_a -> d_buf_b */
            UltMegaOp op4{};
            op4.op_type = ULT_MEGA_OP_W4A16_GEMV;
            op4.dim_m   = kHiddenDim;
            op4.dim_k   = kHiddenDim;
            op4.aux_u32 = kW4GroupSize;
            op4.src_a   = d_buf_a;
            op4.src_b   = dl.d_w_out_q4;
            op4.src_c   = dl.d_s_out;
            op4.dst     = d_buf_b;
            h_ops.push_back(op4);

            /* 5. Residual Add: d_hidden + d_buf_b -> d_hidden */
            UltMegaOp op5{};
            op5.op_type    = ULT_MEGA_OP_RESIDUAL_ADD;
            op5.dim_k      = kHiddenDim;
            op5.scalar_f32 = 1.0f;
            op5.src_a      = d_hidden;
            op5.src_b      = d_buf_b;
            op5.dst        = d_hidden;
            h_ops.push_back(op5);

            /* 6. RMSNorm (pre-MLP): d_hidden -> d_buf_a */
            UltMegaOp op6{};
            op6.op_type    = ULT_MEGA_OP_RMSNORM;
            op6.dim_k      = kHiddenDim;
            op6.scalar_f32 = kEps;
            op6.src_a      = d_hidden;
            op6.src_b      = dl.d_norm2_w;
            op6.dst        = d_buf_a;
            h_ops.push_back(op6);

            /* 7. Fused SwiGLU MLP (gate + up + SiLU): d_buf_a -> d_mlp_mid */
            UltMegaOp op7{};
            op7.op_type = ULT_MEGA_OP_SWIGLU_MLP;
            op7.dim_m   = kMlpDim;
            op7.dim_k   = kHiddenDim;
            op7.aux_u32 = kW4GroupSize;
            op7.src_a   = d_buf_a;
            op7.src_b   = dl.d_w_gu_q4;
            op7.src_c   = dl.d_s_gu;
            op7.dst     = d_mlp_mid;
            h_ops.push_back(op7);

            /* 8. W4A16 GEMV (down_proj): d_mlp_mid -> d_buf_b */
            UltMegaOp op8{};
            op8.op_type = ULT_MEGA_OP_W4A16_GEMV;
            op8.dim_m   = kHiddenDim;
            op8.dim_k   = kMlpDim;
            op8.aux_u32 = kW4GroupSize;
            op8.src_a   = d_mlp_mid;
            op8.src_b   = dl.d_w_down_q4;
            op8.src_c   = dl.d_s_down;
            op8.dst     = d_buf_b;
            h_ops.push_back(op8);

            /* 9. Residual Add: d_hidden + d_buf_b -> d_hidden */
            UltMegaOp op9{};
            op9.op_type    = ULT_MEGA_OP_RESIDUAL_ADD;
            op9.dim_k      = kHiddenDim;
            op9.scalar_f32 = 1.0f;
            op9.src_a      = d_hidden;
            op9.src_b      = d_buf_b;
            op9.dst        = d_hidden;
            h_ops.push_back(op9);
        }

        UltMegaOp op_end{};
        op_end.op_type = ULT_MEGA_OP_END;
        h_ops.push_back(op_end);

        if (d_ops != nullptr) {
            cudaFree(d_ops);
            d_ops = nullptr;
        }
        const size_t ops_bytes = h_ops.size() * sizeof(UltMegaOp);
        ULT_CHECK(cudaMalloc(&d_ops, ops_bytes) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_ops, h_ops.data(), ops_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    void reset_device_state() {
        ULT_CHECK(cudaMemcpy(
            d_hidden, h_input.data(), kHiddenDim * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& hl = h_layers[static_cast<size_t>(l)];
            auto&       dl = d_layers[static_cast<size_t>(l)];
            ULT_CHECK(cudaMemcpy(
                dl.d_conv_state,
                hl.conv_state_init.data(),
                hl.conv_state_init.size() * sizeof(uint16_t),
                cudaMemcpyHostToDevice) == cudaSuccess);
        }
    }

    std::vector<uint16_t> run_cpu_reference(
        int                                 position,
        bool                                update_ring,
        std::vector<std::vector<uint16_t>>& out_conv_states
    ) const {
        std::vector<uint16_t> h = h_input;
        std::vector<uint16_t> buf_a(kHiddenDim);
        std::vector<uint16_t> buf_b(kHiddenDim);
        std::vector<uint16_t> mlp_mid(kMlpDim);

        out_conv_states.resize(kNumLayers);
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& hl = h_layers[static_cast<size_t>(l)];
            out_conv_states[static_cast<size_t>(l)] = hl.conv_state_init;

            cpu_rmsnorm(h, hl.norm1_w, buf_a, kHiddenDim, kEps);
            cpu_w4a16_gemv(buf_a, hl.w_in_q4, hl.s_in, buf_b, kHiddenDim, kHiddenDim);
            cpu_shortconv_l7(
                buf_b, hl.conv_w, buf_a, out_conv_states[static_cast<size_t>(l)],
                kHiddenDim, position, update_ring);
            cpu_w4a16_gemv(buf_a, hl.w_out_q4, hl.s_out, buf_b, kHiddenDim, kHiddenDim);
            cpu_residual_add(h, buf_b, h, kHiddenDim, 1.0f);

            cpu_rmsnorm(h, hl.norm2_w, buf_a, kHiddenDim, kEps);
            cpu_swiglu_mlp(buf_a, hl.w_gu_q4, hl.s_gu, mlp_mid, kMlpDim, kHiddenDim);
            cpu_w4a16_gemv(mlp_mid, hl.w_down_q4, hl.s_down, buf_b, kHiddenDim, kMlpDim);
            cpu_residual_add(h, buf_b, h, kHiddenDim, 1.0f);
        }
        return h;
    }
};

} /* namespace ult_mega_test_detail */

using namespace ult_mega_test_detail;

ULT_TEST(megakernel_abi_and_occupancy) {
    ULT_CHECK_EQ(sizeof(UltMegaOp), 64u);
    ULT_CHECK_EQ(sizeof(ult::megakernel::UltMegaSmemPages), 32768u);

    int grid_blocks   = 0;
    int blocks_per_sm = 0;
    ULT_CHECK_STATUS(ult::megakernel::query_cooperative_grid_blocks(
        0, &grid_blocks, &blocks_per_sm));

    std::printf(
        "    [megakernel occupancy] grid_blocks=%d (blocks_per_sm=%d, paged_smem=%u B)\n",
        grid_blocks, blocks_per_sm, ult::megakernel::kPagedSmemBytes);

    ULT_CHECK(grid_blocks > 0);
    ULT_CHECK(blocks_per_sm > 0);

    /* Argument validation checks */
    UltMegaDecodeParams bad_params{};
    ULT_CHECK_EQ(ult_megakernel_decode_step(nullptr, nullptr, 4, 0, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_megakernel_decode_step(&bad_params, nullptr, 0, 0, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_megakernel_decode_step(&bad_params, nullptr, 4, -1, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_megakernel_decode_step(&bad_params, nullptr, 4, 0, nullptr), ULT_ERR_INVALID_ARG);
}

ULT_TEST(megakernel_4layer_parity_vs_unfused_and_cpu) {
    FourLayerFixture fix;
    constexpr int kTestPos = 13;

    /* 1. CPU FP32/FP64 exact reference */
    std::vector<std::vector<uint16_t>> cpu_states;
    const std::vector<uint16_t> cpu_out_bf16 = fix.run_cpu_reference(kTestPos, true, cpu_states);

    /* 2. Unfused sequential GPU kernels (36 separate launches) */
    fix.reset_device_state();
    launch_sequential_tape(fix.h_ops, kTestPos, nullptr);
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> seq_out_bf16(FourLayerFixture::kHiddenDim);
    ULT_CHECK(cudaMemcpy(
        seq_out_bf16.data(), fix.d_hidden,
        FourLayerFixture::kHiddenDim * sizeof(uint16_t),
        cudaMemcpyDeviceToHost) == cudaSuccess);

    /* 3. Single-launch Persistent Cooperative Megakernel */
    fix.reset_device_state();
    UltMegaDecodeParams params{};
    params.d_ops      = fix.d_ops;
    params.num_ops    = static_cast<int>(fix.h_ops.size());
    params.hidden_dim = static_cast<int>(FourLayerFixture::kHiddenDim);

    ULT_CHECK_STATUS(ult_megakernel_decode_step(
        &params, nullptr, FourLayerFixture::kNumLayers, kTestPos, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> mega_out_bf16(FourLayerFixture::kHiddenDim);
    ULT_CHECK(cudaMemcpy(
        mega_out_bf16.data(), fix.d_hidden,
        FourLayerFixture::kHiddenDim * sizeof(uint16_t),
        cudaMemcpyDeviceToHost) == cudaSuccess);

    /* Convert outputs to FP32 and verify exact parity */
    std::vector<float> cpu_f32(FourLayerFixture::kHiddenDim);
    std::vector<float> seq_f32(FourLayerFixture::kHiddenDim);
    std::vector<float> mega_f32(FourLayerFixture::kHiddenDim);

    for (uint32_t i = 0; i < FourLayerFixture::kHiddenDim; ++i) {
        cpu_f32[i]  = ult::bf16_to_f32(cpu_out_bf16[i]);
        seq_f32[i]  = ult::bf16_to_f32(seq_out_bf16[i]);
        mega_f32[i] = ult::bf16_to_f32(mega_out_bf16[i]);
        ULT_CHECK(std::isfinite(mega_f32[i]));
    }

    const double cos_vs_seq = ult::test::compute_cosine_f32(
        mega_f32.data(), seq_f32.data(), FourLayerFixture::kHiddenDim);
    const float max_abs_seq = ult::test::max_abs_diff_f32(
        mega_f32.data(), seq_f32.data(), FourLayerFixture::kHiddenDim);

    const double cos_vs_cpu = ult::test::compute_cosine_f32(
        mega_f32.data(), cpu_f32.data(), FourLayerFixture::kHiddenDim);
    const float max_abs_cpu = ult::test::max_abs_diff_f32(
        mega_f32.data(), cpu_f32.data(), FourLayerFixture::kHiddenDim);

    std::printf(
        "    [4-layer parity] vs_unfused: cos=%.8f max_abs=%.6f | vs_cpu: cos=%.8f max_abs=%.6f\n",
        cos_vs_seq, static_cast<double>(max_abs_seq),
        cos_vs_cpu, static_cast<double>(max_abs_cpu));

    /* 4-layer stacked Marlin FP16x2 tolerance vs FP32 reference (cos >= 0.99998, max_abs <= 1-2 BF16 ULPs) */
    ULT_CHECK(cos_vs_seq >= 0.99998);
    ULT_CHECK(max_abs_seq < 5.0e-2f);
    ULT_CHECK(cos_vs_cpu >= 0.99998);
    ULT_CHECK(max_abs_cpu < 5.0e-2f);

    /* Verify ShortConv L=7 ring buffer state update parity across all 4 layers */
    for (int l = 0; l < FourLayerFixture::kNumLayers; ++l) {
        const size_t n = fix.h_layers[static_cast<size_t>(l)].conv_state_init.size();
        std::vector<uint16_t> gpu_state(n);
        ULT_CHECK(cudaMemcpy(
            gpu_state.data(),
            fix.d_layers[static_cast<size_t>(l)].d_conv_state,
            n * sizeof(uint16_t),
            cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<float> gs_f32(n);
        std::vector<float> cs_f32(n);
        for (size_t i = 0; i < n; ++i) {
            gs_f32[i] = ult::bf16_to_f32(gpu_state[i]);
            cs_f32[i] = ult::bf16_to_f32(cpu_states[static_cast<size_t>(l)][i]);
        }
        const double st_cos = ult::test::compute_cosine_f32(gs_f32.data(), cs_f32.data(), n);
        ULT_CHECK(st_cos >= 0.99998);
    }
}

ULT_TEST(megakernel_4layer_benchmark_500_iters) {
    FourLayerFixture fix;
    fix.build_tape(ULT_MEGA_FLAG_NO_STATE_UPDATE);

    UltMegaDecodeParams params{};
    params.d_ops      = fix.d_ops;
    params.num_ops    = static_cast<int>(fix.h_ops.size());
    params.hidden_dim = static_cast<int>(FourLayerFixture::kHiddenDim);

    constexpr int kWarmupIters = 20;
    constexpr int kTimedIters  = 500;

    /* Warmup & time 1-launch Persistent Megakernel */
    fix.reset_device_state();
    for (int i = 0; i < kWarmupIters; ++i) {
        ULT_CHECK_STATUS(ult_megakernel_decode_step(
            &params, nullptr, FourLayerFixture::kNumLayers, i, nullptr));
    }
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    ult::test::GpuTimer timer;
    timer.start();
    for (int i = 0; i < kTimedIters; ++i) {
        ULT_CHECK_STATUS(ult_megakernel_decode_step(
            &params, nullptr, FourLayerFixture::kNumLayers, i, nullptr));
    }
    const float mega_total_ms = timer.stop_ms();

    /* Warmup & time 36-launch Unfused Sequential Kernels */
    fix.reset_device_state();
    for (int i = 0; i < kWarmupIters; ++i) {
        launch_sequential_tape(fix.h_ops, i, nullptr);
    }
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    timer.start();
    for (int i = 0; i < kTimedIters; ++i) {
        launch_sequential_tape(fix.h_ops, i, nullptr);
    }
    const float seq_total_ms = timer.stop_ms();

    const double mega_us_per_step = (static_cast<double>(mega_total_ms) * 1000.0) / kTimedIters;
    const double seq_us_per_step  = (static_cast<double>(seq_total_ms) * 1000.0) / kTimedIters;
    const double speedup          = seq_us_per_step / mega_us_per_step;
    const double mega_gb_s        = (static_cast<double>(fix.bytes_per_step) / 1.0e9) /
                                    (mega_us_per_step * 1.0e-6);
    const double seq_gb_s         = (static_cast<double>(fix.bytes_per_step) / 1.0e9) /
                                    (seq_us_per_step * 1.0e-6);

    std::printf(
        "    [4-layer 500-iter bench] megakernel=%.2f us/step (%.2f GB/s) | "
        "multi-launch(36x)=%.2f us/step (%.2f GB/s) | speedup=%.2fx (bytes/step=%.2f MB)\n",
        mega_us_per_step, mega_gb_s,
        seq_us_per_step, seq_gb_s,
        speedup,
        static_cast<double>(fix.bytes_per_step) / (1024.0 * 1024.0));

    ULT_CHECK(mega_us_per_step > 0.0);
    ULT_CHECK(seq_us_per_step > 0.0);
}

ULT_TEST(megakernel_v2_fused_ops_and_sense_barrier) {
    using namespace ult::megakernel;

    /* 1. Test W4A16_GEMV_RESIDUAL + RESIDUAL_RMSNORM + ARGMAX_BF16 + Q4K_GEMV + Q4K_SWIGLU
     *    across BOTH cg::grid.sync() (mode=0) and PTX sense-reversing barrier (mode=1). */
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kI = 512u;
    constexpr uint32_t kVocab = 1024u;
    constexpr uint32_t kNumGroupsH = kH / 32u;
    constexpr uint32_t kSuperH = kH / 256u;
    constexpr float kEps = 1.0e-5f;

    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint16_t> h_x(kH), h_resid(kH), h_rw(kH), h_logits(kVocab);
    for (uint32_t i = 0; i < kH; ++i) {
        h_x[i]     = ult::f32_to_bf16(dist(rng));
        h_resid[i] = ult::f32_to_bf16(dist(rng));
        h_rw[i]    = ult::f32_to_bf16(0.5f + sdist(rng) * 8.0f);
    }
    int32_t cpu_argmax = 0;
    float   cpu_max    = -1.0e30f;
    for (uint32_t i = 0; i < kVocab; ++i) {
        h_logits[i] = ult::f32_to_bf16(dist(rng) * 4.0f);
        const float v = ult::bf16_to_f32(h_logits[i]);
        if (v > cpu_max) {
            cpu_max = v;
            cpu_argmax = static_cast<int32_t>(i);
        }
    }
    /* Force a tie at a higher index to verify lowest-index-wins determinism */
    if (cpu_argmax > 10) {
        h_logits[cpu_argmax + 3 < static_cast<int32_t>(kVocab) ? cpu_argmax + 3 : cpu_argmax] =
            h_logits[cpu_argmax];
    }

    std::vector<uint8_t>  h_w(static_cast<size_t>(kH) * (kH / 2u));
    std::vector<uint16_t> h_s(static_cast<size_t>(kH) * kNumGroupsH);
    for (auto& b : h_w) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s) s = ult::f32_to_bf16(sdist(rng));

    /* CPU oracle: W4A16_GEMV_RESIDUAL */
    std::vector<float> cpu_res_out(kH, 0.0f);
    for (uint32_t r = 0; r < kH; ++r) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < kNumGroupsH; ++g) {
            float gd = 0.0f;
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint8_t b = h_w[static_cast<size_t>(r) * (kH / 2u) + g * 16u + i];
                const float w0 = static_cast<float>(static_cast<int>(b & 0xFu) - 8);
                const float w1 = static_cast<float>(static_cast<int>(b >> 4) - 8);
                gd = fmaf(w0, ult::bf16_to_f32(h_x[g * 32u + i * 2u]), gd);
                gd = fmaf(w1, ult::bf16_to_f32(h_x[g * 32u + i * 2u + 1u]), gd);
            }
            acc = fmaf(gd, ult::bf16_to_f32(h_s[r * kNumGroupsH + g]), acc);
        }
        cpu_res_out[r] = ult::bf16_to_f32(ult::f32_to_bf16(acc + ult::bf16_to_f32(h_resid[r])));
    }

    /* CPU oracle: RESIDUAL_RMSNORM(a=cpu_res_out, b=h_x, w=h_rw) */
    std::vector<float> cpu_h(kH), cpu_norm(kH);
    float sq = 0.0f;
    for (uint32_t i = 0; i < kH; ++i) {
        const float hv = ult::bf16_to_f32(ult::f32_to_bf16(cpu_res_out[i] + ult::bf16_to_f32(h_x[i])));
        cpu_h[i] = hv;
        sq += hv * hv;
    }
    const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(kH) + kEps);
    for (uint32_t i = 0; i < kH; ++i) {
        cpu_norm[i] = ult::bf16_to_f32(ult::f32_to_bf16(cpu_h[i] * inv_rms * ult::bf16_to_f32(h_rw[i])));
    }

    /* Build synthetic BlockQ4_K & BlockQ8_1 fixtures for Q4K_GEMV + Q4K_SWIGLU */
    std::vector<BlockQ8_1> h_xq8(kSuperH * 8u);
    for (auto& blk : h_xq8) {
        blk.d_f16 = ult::f32_to_f16(0.03f);
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>((i * 7 + byte_dist(rng)) % 25 - 12);
            blk.qs[i] = q;
            s += static_cast<float>(q) * 0.03f;
        }
        blk.s_f16 = ult::f32_to_f16(s);
    }
    std::vector<BlockQ4_K> h_qg(static_cast<size_t>(kI) * kSuperH);
    std::vector<BlockQ4_K> h_qu(static_cast<size_t>(kI) * kSuperH);
    auto fill_q4k = [&](std::vector<BlockQ4_K>& v) {
        for (auto& b : v) {
            b.d    = ult::f32_to_f16(0.02f);
            b.dmin = ult::f32_to_f16(0.005f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(byte_dist(rng) & 0x3Fu);
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
        }
    };
    fill_q4k(h_qg);
    fill_q4k(h_qu);

    auto cpu_q4k_row = [&](const std::vector<BlockQ4_K>& mat, uint32_t r) -> float {
        const BlockQ4_K& blk = mat[r];
        const float d = ult::f16_to_f32(blk.d);
        const float dm = ult::f16_to_f32(blk.dmin);
        float sd = 0.0f, sm = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const int j0 = 2 * c, j1 = 2 * c + 1;
            auto gsc = [&](int j) -> int {
                if (j < 4) return blk.scales[j] & 63;
                return (blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4);
            };
            auto gmn = [&](int j) -> int {
                if (j < 4) return blk.scales[j + 4] & 63;
                return (blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4);
            };
            int32_t dot0 = 0, dot1 = 0;
            for (int i = 0; i < 32; ++i) {
                const uint8_t qv = blk.qs[c * 32 + i];
                dot0 += static_cast<int32_t>(qv & 0x0F) * static_cast<int32_t>(h_xq8[j0].qs[i]);
                dot1 += static_cast<int32_t>(qv >> 4)   * static_cast<int32_t>(h_xq8[j1].qs[i]);
            }
            sd += static_cast<float>(gsc(j0)) * ult::f16_to_f32(h_xq8[j0].d_f16) * static_cast<float>(dot0);
            sd += static_cast<float>(gsc(j1)) * ult::f16_to_f32(h_xq8[j1].d_f16) * static_cast<float>(dot1);
            sm += static_cast<float>(gmn(j0)) * ult::f16_to_f32(h_xq8[j0].s_f16);
            sm += static_cast<float>(gmn(j1)) * ult::f16_to_f32(h_xq8[j1].s_f16);
        }
        return d * sd - dm * sm;
    };

    std::vector<float> cpu_q4k_lin(kI), cpu_q4k_swi(kI);
    for (uint32_t r = 0; r < kI; ++r) {
        const float gv = cpu_q4k_row(h_qg, r);
        const float uv = cpu_q4k_row(h_qu, r);
        cpu_q4k_lin[r] = gv;
        cpu_q4k_swi[r] = ult::bf16_to_f32(ult::f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv));
    }

    /* Allocate device buffers */
    uint16_t *d_x = nullptr, *d_resid = nullptr, *d_rw = nullptr, *d_out_res = nullptr;
    uint16_t *d_out_h = nullptr, *d_out_norm = nullptr, *d_logits = nullptr;
    uint16_t *d_q4k_lin = nullptr, *d_q4k_swi = nullptr, *d_s = nullptr;
    uint8_t  *d_w = nullptr;
    BlockQ8_1* d_xq8 = nullptr;
    BlockQ4_K *d_qg = nullptr, *d_qu = nullptr;
    int32_t  *d_argmax = nullptr;
    uint32_t *d_bar = nullptr;
    UltMegaOp* d_ops = nullptr;

    auto dalloc_copy = [&](auto** ptr, const auto& vec) {
        const size_t nb = vec.size() * sizeof(vec[0]);
        ULT_CHECK(cudaMalloc(ptr, nb) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(*ptr, vec.data(), nb, cudaMemcpyHostToDevice) == cudaSuccess);
    };
    dalloc_copy(&d_x, h_x);
    dalloc_copy(&d_resid, h_resid);
    dalloc_copy(&d_rw, h_rw);
    dalloc_copy(&d_w, h_w);
    dalloc_copy(&d_s, h_s);
    dalloc_copy(&d_logits, h_logits);
    dalloc_copy(&d_xq8, h_xq8);
    dalloc_copy(&d_qg, h_qg);
    dalloc_copy(&d_qu, h_qu);
    ULT_CHECK(cudaMalloc(&d_out_res,  kH * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out_h,    kH * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out_norm, kH * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q4k_lin,  kI * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q4k_swi,  kI * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_argmax,   sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_bar,      2 * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemset(d_bar, 0,    2 * sizeof(uint32_t)) == cudaSuccess);

    /* Intentionally odd number of barriers (5 active ops + END) to stress sense-reversing replay! */
    std::vector<UltMegaOp> ops;
    UltMegaOp op{};
    op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV_RESIDUAL; op.dim_m = kH; op.dim_k = kH; op.aux_u32 = 32;
    op.scalar_f32 = 1.0f; op.src_a = d_x; op.src_b = d_w; op.src_c = d_s; op.aux_ptr = d_resid; op.dst = d_out_res;
    ops.push_back(op);
    op = {}; op.op_type = ULT_MEGA_OP_RESIDUAL_RMSNORM; op.dim_k = kH; op.scalar_f32 = kEps;
    op.src_a = d_out_res; op.src_b = d_x; op.src_c = d_rw; op.aux_ptr = d_out_h; op.dst = d_out_norm;
    ops.push_back(op);
    op = {}; op.op_type = ULT_MEGA_OP_Q4K_GEMV; op.dim_m = kI; op.dim_k = kH;
    op.src_a = d_xq8; op.src_b = d_qg; op.dst = d_q4k_lin;
    ops.push_back(op);
    op = {}; op.op_type = ULT_MEGA_OP_Q4K_SWIGLU; op.dim_m = kI; op.dim_k = kH;
    op.src_a = d_xq8; op.src_b = d_qg; op.src_c = d_qu; op.dst = d_q4k_swi;
    ops.push_back(op);
    op = {}; op.op_type = ULT_MEGA_OP_ARGMAX_BF16; op.dim_k = kVocab;
    op.src_a = d_logits; op.dst = d_argmax;
    ops.push_back(op);
    op = {}; op.op_type = ULT_MEGA_OP_END;
    ops.push_back(op);
    dalloc_copy(&d_ops, ops);

    UltMegaDecodeParams params{};
    params.d_ops = d_ops;
    params.num_ops = static_cast<int>(ops.size());
    params.hidden_dim = static_cast<int>(kH);
    params.reserved = 1; /* mixed Q4_K + W4A16 megakernel variant */

    for (int mode = 0; mode <= 1; ++mode) {
        const int reps = (mode == 1) ? 200 : 2;
        for (int r = 0; r < reps; ++r) {
            ULT_CHECK_STATUS(ult_megakernel_decode_step_v2(&params, nullptr, 1, r, d_bar, mode, nullptr));
        }
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> g_res(kH), g_h(kH), g_norm(kH), g_qlin(kI), g_qswi(kI);
        int32_t g_argmax = -1;
        ULT_CHECK(cudaMemcpy(g_res.data(),  d_out_res,  kH * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(g_h.data(),    d_out_h,    kH * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(g_norm.data(), d_out_norm, kH * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(g_qlin.data(), d_q4k_lin,  kI * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(g_qswi.data(), d_q4k_swi,  kI * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(&g_argmax,   d_argmax,   4,      cudaMemcpyDeviceToHost) == cudaSuccess);

        auto bf16_cos = [](const std::vector<uint16_t>& g, const std::vector<float>& c) {
            std::vector<float> gf(g.size());
            for (size_t i = 0; i < g.size(); ++i) gf[i] = ult::bf16_to_f32(g[i]);
            return ult::test::compute_cosine_f32(gf.data(), c.data(), g.size());
        };
        const double c_res  = bf16_cos(g_res,  cpu_res_out);
        const double c_h    = bf16_cos(g_h,    cpu_h);
        const double c_norm = bf16_cos(g_norm, cpu_norm);
        const double c_qlin = bf16_cos(g_qlin, cpu_q4k_lin);
        const double c_qswi = bf16_cos(g_qswi, cpu_q4k_swi);
        std::printf("    [megakernel_v2 mode=%d reps=%d] res=%.6f h=%.6f norm=%.6f q4k=%.6f q4k_swi=%.6f argmax=%d/%d\n",
                    mode, reps, c_res, c_h, c_norm, c_qlin, c_qswi, g_argmax, cpu_argmax);
        ULT_CHECK(c_res  >= 0.99995);
        ULT_CHECK(c_h    >= 0.99995);
        ULT_CHECK(c_norm >= 0.99995);
        ULT_CHECK(c_qlin >= 0.99995);
        ULT_CHECK(c_qswi >= 0.99995);
        ULT_CHECK(g_argmax == cpu_argmax);
    }

    cudaFree(d_x); cudaFree(d_resid); cudaFree(d_rw); cudaFree(d_out_res);
    cudaFree(d_out_h); cudaFree(d_out_norm); cudaFree(d_logits); cudaFree(d_q4k_lin);
    cudaFree(d_q4k_swi); cudaFree(d_s); cudaFree(d_w); cudaFree(d_xq8); cudaFree(d_qg);
    cudaFree(d_qu); cudaFree(d_argmax); cudaFree(d_bar); cudaFree(d_ops);
}
