#include <cstdint>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/w4a16_lop3.cuh"

/* =========================================================================
 * Standalone raw sm_86 CUBIN ELF machine-code kernels (ZERO cudart linkage!)
 * Loaded directly from .rdata via cuModuleLoadDataEx (nvcuda.dll Driver API).
 * ========================================================================= */

namespace {

constexpr int kHotWarps = 4;
constexpr int kHotThreads = kHotWarps * 32;
constexpr int kHotTileG128 = 16;
constexpr int kHotTileWords = kHotTileG128 * 16;

__device__ __forceinline__ void stage_x_tile(
    uint4*          __restrict__ s_xh2,
    float*          __restrict__ s_xsum,
    const uint16_t* __restrict__ x_bf16,
    int                          g_base,
    int                          tile_words,
    int                          tid
) {
    for (int w_base = 0; w_base < tile_words; w_base += kHotThreads) {
        const int  w_idx = w_base + tid;
        const bool valid = (w_idx < tile_words);
        float local_sum = 0.0f;
        if (valid) {
            const int64_t x_off = (static_cast<int64_t>(g_base) << 7) + static_cast<int64_t>(w_idx << 3);
            const uint4 xv = ult::ptx::ldg_u4(x_bf16 + x_off);
            const float x0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)));
            const float x1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)));
            const float x2 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)));
            const float x3 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)));
            const float x4 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu)));
            const float x5 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.z >> 16)));
            const float x6 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu)));
            const float x7 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.w >> 16)));

            uint4 xh2;
            xh2.x = ult::quant::pack_f32_to_h2(x0, x4);
            xh2.y = ult::quant::pack_f32_to_h2(x1, x5);
            xh2.z = ult::quant::pack_f32_to_h2(x2, x6);
            xh2.w = ult::quant::pack_f32_to_h2(x3, x7);
            s_xh2[w_idx] = xh2;
            local_sum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        }
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 8, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 4, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1, 16);
        if (valid && ((w_idx & 15) == 0)) {
            s_xsum[w_idx >> 4] = local_sum;
        }
    }
}

} /* namespace */

extern "C" __global__ __launch_bounds__(kHotThreads, 8)
void ult_cubin_w4a16_gemv_bf16(
    const uint32_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_bf16,
    const uint16_t* __restrict__ w_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t*       __restrict__ out_bf16,
    int                          out_features,
    int                          in_features,
    int                          apply_silu
) {
    __shared__ uint4 s_xh2[kHotTileWords];
    __shared__ float s_xsum[kHotTileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float acc = 0.0f;
    for (int g_base = 0; g_base < n_g128; g_base += kHotTileG128) {
        const int tile_g     = ((n_g128 - g_base) < kHotTileG128) ? (n_g128 - g_base) : kHotTileG128;
        const int tile_words = tile_g * 16;
        stage_x_tile(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const uint32_t* w_ptr = w_q4 + row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);
                const uint4 w4 = ult::ptx::ldg_u4(w_ptr);
                uint32_t acc_h2 = 0u;
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.x, x_ptr[0], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.y, x_ptr[1], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.z, x_ptr[2], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.w, x_ptr[3], acc_h2);
                const float dot_centered = ult::quant::h2_sum_to_f32(acc_h2);
                const float sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_scales_bf16 + row_sc_off + g_idx)));
                if (q4_lane == 0) {
                    const float zr = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_zeros_bf16 + row_sc_off + g_idx)));
                    acc += sc * fmaf(8.0f - zr, s_xsum[gl], dot_centered);
                } else {
                    acc = fmaf(sc, dot_centered, acc);
                }
            }
        }
        __syncthreads();
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(sum) : sum);
    }
}

extern "C" __global__ __launch_bounds__(kHotThreads, 8)
void ult_cubin_w4a16_swiglu_bf16(
    const uint32_t* __restrict__ w_gate_q4,
    const uint16_t* __restrict__ w_gate_scales_bf16,
    const uint16_t* __restrict__ w_gate_zeros_bf16,
    const uint32_t* __restrict__ w_up_q4,
    const uint16_t* __restrict__ w_up_scales_bf16,
    const uint16_t* __restrict__ w_up_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t*       __restrict__ out_bf16,
    int                          out_features,
    int                          in_features
) {
    __shared__ uint4 s_xh2[kHotTileWords];
    __shared__ float s_xsum[kHotTileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g_base = 0; g_base < n_g128; g_base += kHotTileG128) {
        const int tile_g     = ((n_g128 - g_base) < kHotTileG128) ? (n_g128 - g_base) : kHotTileG128;
        const int tile_words = tile_g * 16;
        stage_x_tile(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const int64_t w_off = row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);
                const uint4 x0 = x_ptr[0], x1 = x_ptr[1], x2 = x_ptr[2], x3 = x_ptr[3];
                const uint4 wg = ult::ptx::ldg_u4(w_gate_q4 + w_off);
                const uint4 wu = ult::ptx::ldg_u4(w_up_q4 + w_off);

                uint32_t g_h2 = 0u;
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.x, x0, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.y, x1, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.z, x2, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.w, x3, g_h2);

                uint32_t u_h2 = 0u;
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.x, x0, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.y, x1, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.z, x2, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.w, x3, u_h2);

                const float g_sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_scales_bf16 + row_sc_off + g_idx)));
                const float u_sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_scales_bf16 + row_sc_off + g_idx)));
                if (q4_lane == 0) {
                    const float xs = s_xsum[gl];
                    g_acc += g_sc * fmaf(8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_zeros_bf16 + row_sc_off + g_idx))), xs, ult::quant::h2_sum_to_f32(g_h2));
                    u_acc += u_sc * fmaf(8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_zeros_bf16 + row_sc_off + g_idx))), xs, ult::quant::h2_sum_to_f32(u_h2));
                } else {
                    g_acc = fmaf(g_sc, ult::quant::h2_sum_to_f32(g_h2), g_acc);
                    u_acc = fmaf(u_sc, ult::quant::h2_sum_to_f32(u_h2), u_acc);
                }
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

extern "C" __global__ __launch_bounds__(kHotThreads, 6)
void ult_cubin_q4k_gemv_bf16(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;
    if (row >= out_features) {
        return;
    }
    const BlockQ4_K* row_w = weights + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        acc += ult::quant::vecdot_q4_k_q8_1(row_w + b, activations + (b << 3));
    }
    acc = ult::warp_reduce_sum(acc);
    if (lane == 0) {
        out_bf16[row] = ult::f32_to_bf16(acc);
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void ult_cubin_stream_read_u4(
    const uint4* __restrict__ src,
    uint4*       __restrict__ sink,
    int                       n_vec16
) {
    const int tid = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 128;
    uint32_t acc = 0u;
    for (int i = tid; i < n_vec16; i += stride) {
        const uint4 v = ult::ptx::ldg_u4(src + i);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu && tid == 0) {
        sink[0] = make_uint4(acc, 0u, 0u, 0u);
    }
}
