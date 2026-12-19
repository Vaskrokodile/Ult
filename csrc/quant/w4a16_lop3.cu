#include "ult/quant/w4a16_lop3.cuh"

#include <cstdint>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kW4WarpsPerCta = 4;
constexpr int kW4Threads     = kW4WarpsPerCta * 32;
constexpr int kW4TileG128    = 16; /* 16 Group-128 = 2048 elements = 256 uint4s = 4096 B SMEM */
constexpr int kW4TileWords   = kW4TileG128 * 16; /* 256 uint32_t words per tile */

/* Vectorized 128-bit LDG.E.128 staging of x_bf16 into paired FP16x2 + Group-128 sum */
__device__ __forceinline__ void stage_w4_x_tile_u4(
    uint4*          __restrict__ s_xh2,
    float*          __restrict__ s_xsum,
    const uint16_t* __restrict__ x_bf16,
    int                          g_base,
    int                          tile_words,
    int                          tid
) {
    for (int w_base = 0; w_base < tile_words; w_base += kW4Threads) {
        const int  w_idx = w_base + tid;
        const bool valid = (w_idx < tile_words);
        float local_sum  = 0.0f;
        if (valid) {
            const int64_t x_off = (static_cast<int64_t>(g_base) << 7) + static_cast<int64_t>(w_idx << 3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 xv = ult::ptx::ldg_u4(x_bf16 + x_off);
#else
            const uint4 xv = *reinterpret_cast<const uint4*>(x_bf16 + x_off);
#endif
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
        /* 16 consecutive lanes = 16 words = 128 elements = 1 exact Group-128 */
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 8, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 4, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1, 16);
        if (valid && ((w_idx & 15) == 0)) {
            s_xsum[w_idx >> 4] = local_sum;
        }
    }
}

/* =========================================================================
 * 1. Marlin-style lop3.b32 + 0x64006400u FP16x2 W4A16 Group-128 GEMV
 *    Grid = ((N + 3) / 4,), Block = (128,) -> 4 warps = 4 output rows/CTA.
 *    Upgraded: 128-bit LDG.E.128 x_bf16 staging + __launch_bounds__(128, 8).
 * ========================================================================= */
__global__ __launch_bounds__(kW4Threads, 8) void w4a16_lop3_gemv_bf16_kernel(
    const uint32_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_bf16,
    const uint16_t* __restrict__ w_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__       out_bf16,
    int                          out_features,
    int                          in_features,
    int                          apply_silu
) {
    __shared__ uint4 s_xh2[kW4TileWords];
    __shared__ float s_xsum[kW4TileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kW4WarpsPerCta + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float acc = 0.0f;

    for (int g_base = 0; g_base < n_g128; g_base += kW4TileG128) {
        const int tile_g     = ((n_g128 - g_base) < kW4TileG128) ? (n_g128 - g_base) : kW4TileG128;
        const int tile_words = tile_g * 16;

        stage_w4_x_tile_u4(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const uint32_t* w_ptr =
                    w_q4 + row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint4 w4 = ult::ptx::ldg_u4(w_ptr);
#else
                const uint4 w4 = *reinterpret_cast<const uint4*>(w_ptr);
#endif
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
        const float out_val = (apply_silu != 0) ? ult::silu_exact(sum) : sum;
        out_bf16[row] = ult::f32_to_bf16(out_val);
    }
}

/* =========================================================================
 * 1B. Fused Marlin W4A16 LOP3 Gate + Up + exact IEEE SwiGLU GEMV
 *     Stages x_bf16 once per tile, computes both gate and up in 1 launch!
 * ========================================================================= */
__global__ __launch_bounds__(kW4Threads, 8) void w4a16_lop3_gate_up_swiglu_bf16_kernel(
    const uint32_t* __restrict__ w_gate_q4,
    const uint16_t* __restrict__ w_gate_scales_bf16,
    const uint16_t* __restrict__ w_gate_zeros_bf16,
    const uint32_t* __restrict__ w_up_q4,
    const uint16_t* __restrict__ w_up_scales_bf16,
    const uint16_t* __restrict__ w_up_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__       out_bf16,
    int                          out_features,
    int                          in_features
) {
    __shared__ uint4 s_xh2[kW4TileWords];
    __shared__ float s_xsum[kW4TileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kW4WarpsPerCta + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int g_base = 0; g_base < n_g128; g_base += kW4TileG128) {
        const int tile_g     = ((n_g128 - g_base) < kW4TileG128) ? (n_g128 - g_base) : kW4TileG128;
        const int tile_words = tile_g * 16;

        stage_w4_x_tile_u4(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const int64_t w_off = row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);

                const uint4 x0 = x_ptr[0];
                const uint4 x1 = x_ptr[1];
                const uint4 x2 = x_ptr[2];
                const uint4 x3 = x_ptr[3];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint4 wg = ult::ptx::ldg_u4(w_gate_q4 + w_off);
                const uint4 wu = ult::ptx::ldg_u4(w_up_q4 + w_off);
#else
                const uint4 wg = *reinterpret_cast<const uint4*>(w_gate_q4 + w_off);
                const uint4 wu = *reinterpret_cast<const uint4*>(w_up_q4 + w_off);
#endif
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

                const float g_dot = ult::quant::h2_sum_to_f32(g_h2);
                const float u_dot = ult::quant::h2_sum_to_f32(u_h2);
                const float g_sc  = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_scales_bf16 + row_sc_off + g_idx)));
                const float u_sc  = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_scales_bf16 + row_sc_off + g_idx)));
                if (q4_lane == 0) {
                    const float g_zr = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_zeros_bf16 + row_sc_off + g_idx)));
                    const float u_zr = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_zeros_bf16 + row_sc_off + g_idx)));
                    const float xs   = s_xsum[gl];
                    g_acc += g_sc * fmaf(8.0f - g_zr, xs, g_dot);
                    u_acc += u_sc * fmaf(8.0f - u_zr, xs, u_dot);
                } else {
                    g_acc = fmaf(g_sc, g_dot, g_acc);
                    u_acc = fmaf(u_sc, u_dot, u_acc);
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

/* =========================================================================
 * 1C. Multi-Token (M in [1..4]) W4A16 LOP3 GEMV (Weight-Reuse 4x Multiplier)
 *     Stages up to 4 tokens x 8 Group-128 (8,192 B SMEM), loads each uint4
 *     weight tile ONCE, and accumulates acc[0..3] in registers with 0 spills.
 * ========================================================================= */
constexpr int kW4M4TileG128  = 8;
constexpr int kW4M4TileWords = kW4M4TileG128 * 16; /* 128 uint32_t words/token */

__global__ __launch_bounds__(kW4Threads, 6) void w4a16_lop3_gemv_m4_bf16_kernel(
    const uint32_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_bf16,
    const uint16_t* __restrict__ w_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__       out_bf16,
    int                          out_features,
    int                          in_features,
    int                          num_tokens,
    int                          apply_silu
) {
    __shared__ uint4 s_xh2[4][kW4M4TileWords];
    __shared__ float s_xsum[4][kW4M4TileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kW4WarpsPerCta + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int g_base = 0; g_base < n_g128; g_base += kW4M4TileG128) {
        const int tile_g     = ((n_g128 - g_base) < kW4M4TileG128) ? (n_g128 - g_base) : kW4M4TileG128;
        const int tile_words = tile_g * 16;

        stage_w4_x_tile_u4(s_xh2[0], s_xsum[0], x_bf16, g_base, tile_words, tid);
        if (num_tokens > 1) {
            stage_w4_x_tile_u4(s_xh2[1], s_xsum[1], x_bf16 + static_cast<int64_t>(in_features), g_base, tile_words, tid);
        }
        if (num_tokens > 2) {
            stage_w4_x_tile_u4(s_xh2[2], s_xsum[2], x_bf16 + static_cast<int64_t>(2) * in_features, g_base, tile_words, tid);
        }
        if (num_tokens > 3) {
            stage_w4_x_tile_u4(s_xh2[3], s_xsum[3], x_bf16 + static_cast<int64_t>(3) * in_features, g_base, tile_words, tid);
        }
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            if (g_in_step < tile_g) {
                const int gl    = g_in_step;
                const int g_idx = g_base + gl;
                const int x_off = (gl << 4) + (q4_lane << 2);
                const uint32_t* w_ptr =
                    w_q4 + row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint4 w4 = ult::ptx::ldg_u4(w_ptr);
#else
                const uint4 w4 = *reinterpret_cast<const uint4*>(w_ptr);
#endif
                const float sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_scales_bf16 + row_sc_off + g_idx)));
                const float z_bias = (q4_lane == 0)
                    ? (8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_zeros_bf16 + row_sc_off + g_idx))))
                    : 0.0f;

                auto accum_tok = [&](int m, float& a) {
                    const uint4* xp = s_xh2[m] + x_off;
                    uint32_t ah2 = 0u;
                    ah2 = ult::quant::dot_word8_lop3_h2(w4.x, xp[0], ah2);
                    ah2 = ult::quant::dot_word8_lop3_h2(w4.y, xp[1], ah2);
                    ah2 = ult::quant::dot_word8_lop3_h2(w4.z, xp[2], ah2);
                    ah2 = ult::quant::dot_word8_lop3_h2(w4.w, xp[3], ah2);
                    const float dc = ult::quant::h2_sum_to_f32(ah2);
                    if (q4_lane == 0) {
                        a += sc * fmaf(z_bias, s_xsum[m][gl], dc);
                    } else {
                        a = fmaf(sc, dc, a);
                    }
                };

                accum_tok(0, acc0);
                if (num_tokens > 1) accum_tok(1, acc1);
                if (num_tokens > 2) accum_tok(2, acc2);
                if (num_tokens > 3) accum_tok(3, acc3);
            }
        }
        __syncthreads();
    }

    const float s0 = ult::warp_reduce_sum(acc0);
    const float s1 = (num_tokens > 1) ? ult::warp_reduce_sum(acc1) : 0.0f;
    const float s2 = (num_tokens > 2) ? ult::warp_reduce_sum(acc2) : 0.0f;
    const float s3 = (num_tokens > 3) ? ult::warp_reduce_sum(acc3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const int64_t n = static_cast<int64_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(s0) : s0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(s1) : s1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(s2) : s2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(s3) : s3);
    }
}

/* =========================================================================
 * 1D. Multi-Token (M in [1..4]) Fused W4A16 LOP3 Gate + Up + IEEE SwiGLU
 *     Sequential gate-then-up passes inside each tile ensure wg and wu are
 *     never simultaneously live in registers (STACK:0, LOCAL:0).
 * ========================================================================= */
__global__ __launch_bounds__(kW4Threads, 6) void w4a16_lop3_gate_up_swiglu_m4_bf16_kernel(
    const uint32_t* __restrict__ w_gate_q4,
    const uint16_t* __restrict__ w_gate_scales_bf16,
    const uint16_t* __restrict__ w_gate_zeros_bf16,
    const uint32_t* __restrict__ w_up_q4,
    const uint16_t* __restrict__ w_up_scales_bf16,
    const uint16_t* __restrict__ w_up_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__       out_bf16,
    int                          out_features,
    int                          in_features,
    int                          num_tokens
) {
    __shared__ uint4 s_xh2[4][kW4M4TileWords];
    __shared__ float s_xsum[4][kW4M4TileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kW4WarpsPerCta + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int g_base = 0; g_base < n_g128; g_base += kW4M4TileG128) {
        const int tile_g     = ((n_g128 - g_base) < kW4M4TileG128) ? (n_g128 - g_base) : kW4M4TileG128;
        const int tile_words = tile_g * 16;

        stage_w4_x_tile_u4(s_xh2[0], s_xsum[0], x_bf16, g_base, tile_words, tid);
        if (num_tokens > 1) {
            stage_w4_x_tile_u4(s_xh2[1], s_xsum[1], x_bf16 + static_cast<int64_t>(in_features), g_base, tile_words, tid);
        }
        if (num_tokens > 2) {
            stage_w4_x_tile_u4(s_xh2[2], s_xsum[2], x_bf16 + static_cast<int64_t>(2) * in_features, g_base, tile_words, tid);
        }
        if (num_tokens > 3) {
            stage_w4_x_tile_u4(s_xh2[3], s_xsum[3], x_bf16 + static_cast<int64_t>(3) * in_features, g_base, tile_words, tid);
        }
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            if (g_in_step < tile_g) {
                const int gl    = g_in_step;
                const int g_idx = g_base + gl;
                const int x_off = (gl << 4) + (q4_lane << 2);
                const int64_t w_off = row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);

                auto eval_matrix = [&](const uint32_t* wq, const uint16_t* ws, const uint16_t* wz,
                                       float& a0, float& a1, float& a2, float& a3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint4 w4 = ult::ptx::ldg_u4(wq + w_off);
#else
                    const uint4 w4 = *reinterpret_cast<const uint4*>(wq + w_off);
#endif
                    const float sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(ws + row_sc_off + g_idx)));
                    const float zb = (q4_lane == 0) ? (8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(wz + row_sc_off + g_idx)))) : 0.0f;
                    auto dot_one = [&](int m, float& a) {
                        const uint4* xp = s_xh2[m] + x_off;
                        uint32_t ah2 = 0u;
                        ah2 = ult::quant::dot_word8_lop3_h2(w4.x, xp[0], ah2);
                        ah2 = ult::quant::dot_word8_lop3_h2(w4.y, xp[1], ah2);
                        ah2 = ult::quant::dot_word8_lop3_h2(w4.z, xp[2], ah2);
                        ah2 = ult::quant::dot_word8_lop3_h2(w4.w, xp[3], ah2);
                        const float dc = ult::quant::h2_sum_to_f32(ah2);
                        a = (q4_lane == 0) ? (a + sc * fmaf(zb, s_xsum[m][gl], dc)) : fmaf(sc, dc, a);
                    };
                    dot_one(0, a0);
                    if (num_tokens > 1) dot_one(1, a1);
                    if (num_tokens > 2) dot_one(2, a2);
                    if (num_tokens > 3) dot_one(3, a3);
                };

                eval_matrix(w_gate_q4, w_gate_scales_bf16, w_gate_zeros_bf16, g0, g1, g2, g3);
                eval_matrix(w_up_q4, w_up_scales_bf16, w_up_zeros_bf16, u0, u1, u2, u3);
            }
        }
        __syncthreads();
    }

    const float gs0 = ult::warp_reduce_sum(g0);
    const float us0 = ult::warp_reduce_sum(u0);
    const float gs1 = (num_tokens > 1) ? ult::warp_reduce_sum(g1) : 0.0f;
    const float us1 = (num_tokens > 1) ? ult::warp_reduce_sum(u1) : 0.0f;
    const float gs2 = (num_tokens > 2) ? ult::warp_reduce_sum(g2) : 0.0f;
    const float us2 = (num_tokens > 2) ? ult::warp_reduce_sum(u2) : 0.0f;
    const float gs3 = (num_tokens > 3) ? ult::warp_reduce_sum(g3) : 0.0f;
    const float us3 = (num_tokens > 3) ? ult::warp_reduce_sum(u3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const int64_t n = static_cast<int64_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16(ult::silu_exact(gs0) * us0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16(ult::silu_exact(gs1) * us1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16(ult::silu_exact(gs2) * us2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16(ult::silu_exact(gs3) * us3);
    }
}

/* =========================================================================
 * 2. Q4_1 M<=8 INT8 Tensor-Core (mma.sync.aligned.m16n8k32) GEMM
 *    Upgraded: REAL 2-stage cp.async.cg.shared.global.L2::256B pipeline!
 *      - 8 x BlockQ4_1 = 160 bytes = 10 x 16B (exact 16B aligned when K%128==0)
 *      - 8 x BlockQ8_1 = 288 bytes = 18 x 16B (exact 16B aligned when K%128==0)
 *      - Overlaps next tile's GDDR6 fetch directly behind mma.sync compute!
 *    Explicitly guarded for arbitrary N (N % 64 != 0) and T in [1..8].
 * ========================================================================= */
constexpr int kTcWarpsPerCta = 4;
constexpr int kTcThreads     = kTcWarpsPerCta * 32;
constexpr int kTcTileG32     = 8; /* 8 Group-32 blocks = K_tile 256 */

__device__ __forceinline__ void tc_stage_x_async_or_sync(
    BlockQ8_1                     s_x[8][kTcTileG32],
    const BlockQ8_1* __restrict__ x_q8,
    int                           tid,
    int                           num_tokens,
    int                           n_g32,
    int                           g_tile,
    int                           tile_g,
    bool                          can_cp_async
) {
    if (can_cp_async) {
        /* Each token row of 8 BlockQ8_1 = 288 B = 18 x 16B chunks.
         * 8 tokens x 18 chunks = 144 chunks across 128 threads -> 2 iterations! */
        constexpr int kChunksPerTok = (kTcTileG32 * static_cast<int>(sizeof(BlockQ8_1))) / 16; /* 18 */
        constexpr int kTotalChunks  = 8 * kChunksPerTok; /* 144 */
        for (int c = tid; c < kTotalChunks; c += kTcThreads) {
            const int tok = c / kChunksPerTok;
            const int ch  = c - tok * kChunksPerTok;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(s_x[tok]) + ch * 16;
            if (tok < num_tokens) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    x_q8 + static_cast<int64_t>(tok) * static_cast<int64_t>(n_g32) + g_tile) + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else if (tid < 64) {
        const int tok = tid >> 3;
        const int gi  = tid & 7;
        if (tok < num_tokens && gi < tile_g) {
            const BlockQ8_1& src =
                x_q8[static_cast<int64_t>(tok) * static_cast<int64_t>(n_g32) + (g_tile + gi)];
            s_x[tok][gi].d_f16 = __ldg(&src.d_f16);
            s_x[tok][gi].s_f16 = __ldg(&src.s_f16);
            const int32_t* src_u32 = reinterpret_cast<const int32_t*>(src.qs);
            int32_t* dst_u32 = reinterpret_cast<int32_t*>(s_x[tok][gi].qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst_u32[k] = __ldg(src_u32 + k);
            }
        } else {
            s_x[tok][gi].d_f16 = 0u;
            s_x[tok][gi].s_f16 = 0u;
            int32_t* dst_u32 = reinterpret_cast<int32_t*>(s_x[tok][gi].qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst_u32[k] = 0;
            }
        }
    }
}

__device__ __forceinline__ void tc_stage_w_async_or_sync(
    BlockQ4_1                     s_w[16][kTcTileG32],
    const BlockQ4_1* __restrict__ weights,
    int                           base_row,
    int                           out_features,
    int                           n_g32,
    int                           g_tile,
    int                           tile_g,
    int                           lane,
    bool                          can_cp_async
) {
    if (can_cp_async) {
        /* Each row of 8 BlockQ4_1 = 160 B = 10 x 16B chunks.
         * 16 rows x 10 chunks = 160 chunks across 32 warp lanes -> exactly 5 cp.async/lane! */
        constexpr int kChunksPerRow = (kTcTileG32 * static_cast<int>(sizeof(BlockQ4_1))) / 16; /* 10 */
        constexpr int kTotalChunks  = 16 * kChunksPerRow; /* 160 */
#pragma unroll
        for (int c = lane; c < kTotalChunks; c += 32) {
            const int r_loc       = c / kChunksPerRow;
            const int ch          = c - r_loc * kChunksPerRow;
            const int global_row  = base_row + r_loc;
            const int clamped_row = (global_row < out_features) ? global_row : (out_features - 1);
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[r_loc]) + ch * 16;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(
                weights + static_cast<int64_t>(clamped_row) * static_cast<int64_t>(n_g32) + g_tile) + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
        }
    } else {
        const int c8 = lane & 7;
        const int r4 = lane >> 3;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            const int r_loc       = rb + r4;
            const int global_row  = base_row + r_loc;
            const int clamped_row = (global_row < out_features) ? global_row : (out_features - 1);
            if (c8 < tile_g) {
                const BlockQ4_1* blk =
                    weights + static_cast<int64_t>(clamped_row) * static_cast<int64_t>(n_g32) +
                    static_cast<int64_t>(g_tile + c8);
                s_w[r_loc][c8].d = __ldg(&blk->d);
                s_w[r_loc][c8].m = __ldg(&blk->m);
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(blk->qs);
                uint32_t* dst_u32       = reinterpret_cast<uint32_t*>(s_w[r_loc][c8].qs);
                dst_u32[0] = __ldg(src_u32 + 0);
                dst_u32[1] = __ldg(src_u32 + 1);
                dst_u32[2] = __ldg(src_u32 + 2);
                dst_u32[3] = __ldg(src_u32 + 3);
            }
        }
    }
}

__global__ __launch_bounds__(kTcThreads, 2) void q4_1_tc_m8_bf16_kernel(
    const BlockQ4_1* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           in_features,
    int                           num_tokens
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2; /* 0..7 */
    const int t       = lane & 3;  /* 0..3 */
    const int col0    = t * 2;
    const int col1    = col0 + 1;

    const int base_row = static_cast<int>(blockIdx.x) * 64 + warp_id * 16;
    const int row0     = base_row + g;
    const int row1     = base_row + g + 8;

    const int n_g32   = in_features >> 5;
    const int n_tiles = (n_g32 + kTcTileG32 - 1) / kTcTileG32;

    /* 16B-aligned raw SMEM buffers for true cp.async.cg.L2::256B double-buffering */
    __shared__ alignas(16) BlockQ8_1 s_x[2][8][kTcTileG32];                   /* 4,608 B */
    __shared__ alignas(16) BlockQ4_1 s_w[2][kTcWarpsPerCta][16][kTcTileG32];  /* 20,480 B */

    const bool ptrs_aligned =
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u) &&
        ((n_g32 & 3) == 0); /* 4 * 20B = 80B (16B aligned), 4 * 36B = 144B (16B aligned) */

    float f0 = 0.0f;
    float f1 = 0.0f;
    float f2 = 0.0f;
    float f3 = 0.0f;

    /* Prologue: issue async fetch of tile 0 into stage 0 */
    if (n_tiles > 0) {
        const int  tg0    = (n_g32 < kTcTileG32) ? n_g32 : kTcTileG32;
        const bool async0 = ptrs_aligned && (tg0 == kTcTileG32);
        tc_stage_x_async_or_sync(s_x[0], activations, tid, num_tokens, n_g32, 0, tg0, async0);
        tc_stage_w_async_or_sync(s_w[0][warp_id], weights, base_row, out_features, n_g32, 0, tg0, lane, async0);
        if (async0) {
            ult::ptx::cp_async_commit();
        }
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur    = it & 1;
        const int nxt    = cur ^ 1;
        const int g_tile = it * kTcTileG32;
        const int tile_g = ((n_g32 - g_tile) < kTcTileG32) ? (n_g32 - g_tile) : kTcTileG32;

        bool issued_next_async = false;
        if (it + 1 < n_tiles) {
            const int  ng_tile = (it + 1) * kTcTileG32;
            const int  ntile_g = ((n_g32 - ng_tile) < kTcTileG32) ? (n_g32 - ng_tile) : kTcTileG32;
            const bool async_n = ptrs_aligned && (ntile_g == kTcTileG32);
            tc_stage_x_async_or_sync(s_x[nxt], activations, tid, num_tokens, n_g32, ng_tile, ntile_g, async_n);
            tc_stage_w_async_or_sync(s_w[nxt][warp_id], weights, base_row, out_features, n_g32, ng_tile, ntile_g, lane, async_n);
            if (async_n) {
                ult::ptx::cp_async_commit();
                issued_next_async = true;
            }
        }

        if (issued_next_async) {
            ult::ptx::cp_async_wait_group<1>();
        } else {
            ult::ptx::cp_async_wait_all();
        }
        __syncthreads();

#pragma unroll
        for (int gi = 0; gi < kTcTileG32; ++gi) {
            if (gi < tile_g) {
                const BlockQ4_1& bw0 = s_w[cur][warp_id][g][gi];
                const BlockQ4_1& bw1 = s_w[cur][warp_id][g + 8][gi];
                const uint32_t w_r0  = reinterpret_cast<const uint32_t*>(bw0.qs)[t];
                const uint32_t w_r1  = reinterpret_cast<const uint32_t*>(bw1.qs)[t];

                uint32_t a[4];
                a[0] = w_r0 & 0x0F0F0F0Fu;
                a[1] = w_r1 & 0x0F0F0F0Fu;
                a[2] = (w_r0 >> 4) & 0x0F0F0F0Fu;
                a[3] = (w_r1 >> 4) & 0x0F0F0F0Fu;

                const uint32_t* bx = reinterpret_cast<const uint32_t*>(s_x[cur][g][gi].qs);
                uint32_t b[2];
                b[0] = bx[t];
                b[1] = bx[4 + t];

                const int32_t c[4] = {0, 0, 0, 0};
                int32_t d[4];
                ult::ptx::mma_m16n8k32_s8(d, a, b, c);

                const float sc0 = ult::f16_to_f32(bw0.d);
                const float mn0 = ult::f16_to_f32(bw0.m);
                const float sc1 = ult::f16_to_f32(bw1.d);
                const float mn1 = ult::f16_to_f32(bw1.m);

                const float dx0 = ult::f16_to_f32(s_x[cur][col0][gi].d_f16);
                const float sx0 = ult::f16_to_f32(s_x[cur][col0][gi].s_f16);
                const float dx1 = ult::f16_to_f32(s_x[cur][col1][gi].d_f16);
                const float sx1 = ult::f16_to_f32(s_x[cur][col1][gi].s_f16);

                f0 = fmaf(sc0 * dx0, static_cast<float>(d[0]), fmaf(mn0, sx0, f0));
                f1 = fmaf(sc0 * dx1, static_cast<float>(d[1]), fmaf(mn0, sx1, f1));
                f2 = fmaf(sc1 * dx0, static_cast<float>(d[2]), fmaf(mn1, sx0, f2));
                f3 = fmaf(sc1 * dx1, static_cast<float>(d[3]), fmaf(mn1, sx1, f3));
            }
        }
        __syncthreads();
    }

    const int64_t n_stride = static_cast<int64_t>(out_features);
    if (row0 < out_features && col0 < num_tokens) {
        out_bf16[static_cast<int64_t>(col0) * n_stride + row0] = ult::f32_to_bf16(f0);
    }
    if (row0 < out_features && col1 < num_tokens) {
        out_bf16[static_cast<int64_t>(col1) * n_stride + row0] = ult::f32_to_bf16(f1);
    }
    if (row1 < out_features && col0 < num_tokens) {
        out_bf16[static_cast<int64_t>(col0) * n_stride + row1] = ult::f32_to_bf16(f2);
    }
    if (row1 < out_features && col1 < num_tokens) {
        out_bf16[static_cast<int64_t>(col1) * n_stride + row1] = ult::f32_to_bf16(f3);
    }
#else
    (void)weights;
    (void)activations;
    (void)out_bf16;
    (void)out_features;
    (void)in_features;
    (void)num_tokens;
#endif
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

ULT_API ult_status_t ult_w4a16_lop3_gemv_bf16(
    const uint32_t* w_q4,
    const uint16_t* w_scales_bf16,
    const uint16_t* w_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             apply_silu,
    void*           stream
) {
    if (w_q4 == nullptr || w_scales_bf16 == nullptr || w_zeros_bf16 == nullptr ||
        x_bf16 == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kW4WarpsPerCta - 1) / kW4WarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    w4a16_lop3_gemv_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                  dim3(static_cast<unsigned int>(kW4Threads), 1u, 1u),
                                  0, cuda_stream>>>(
        w_q4, w_scales_bf16, w_zeros_bf16, x_bf16, out_bf16,
        out_features, in_features, apply_silu);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_w4a16_lop3_gate_up_swiglu_bf16(
    const uint32_t* w_gate_q4,
    const uint16_t* w_gate_scales_bf16,
    const uint16_t* w_gate_zeros_bf16,
    const uint32_t* w_up_q4,
    const uint16_t* w_up_scales_bf16,
    const uint16_t* w_up_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    void*           stream
) {
    if (w_gate_q4 == nullptr || w_gate_scales_bf16 == nullptr || w_gate_zeros_bf16 == nullptr ||
        w_up_q4 == nullptr || w_up_scales_bf16 == nullptr || w_up_zeros_bf16 == nullptr ||
        x_bf16 == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kW4WarpsPerCta - 1) / kW4WarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    w4a16_lop3_gate_up_swiglu_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                            dim3(static_cast<unsigned int>(kW4Threads), 1u, 1u),
                                            0, cuda_stream>>>(
        w_gate_q4, w_gate_scales_bf16, w_gate_zeros_bf16,
        w_up_q4, w_up_scales_bf16, w_up_zeros_bf16,
        x_bf16, out_bf16, out_features, in_features);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_w4a16_lop3_gemv_m4_bf16(
    const uint32_t* w_q4,
    const uint16_t* w_scales_bf16,
    const uint16_t* w_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             num_tokens,
    int             apply_silu,
    void*           stream
) {
    if (w_q4 == nullptr || w_scales_bf16 == nullptr || w_zeros_bf16 == nullptr ||
        x_bf16 == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens < 1 || num_tokens > 4) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kW4WarpsPerCta - 1) / kW4WarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    w4a16_lop3_gemv_m4_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                     dim3(static_cast<unsigned int>(kW4Threads), 1u, 1u),
                                     0, cuda_stream>>>(
        w_q4, w_scales_bf16, w_zeros_bf16, x_bf16, out_bf16,
        out_features, in_features, num_tokens, apply_silu);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_w4a16_lop3_gate_up_swiglu_m4_bf16(
    const uint32_t* w_gate_q4,
    const uint16_t* w_gate_scales_bf16,
    const uint16_t* w_gate_zeros_bf16,
    const uint32_t* w_up_q4,
    const uint16_t* w_up_scales_bf16,
    const uint16_t* w_up_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             num_tokens,
    void*           stream
) {
    if (w_gate_q4 == nullptr || w_gate_scales_bf16 == nullptr || w_gate_zeros_bf16 == nullptr ||
        w_up_q4 == nullptr || w_up_scales_bf16 == nullptr || w_up_zeros_bf16 == nullptr ||
        x_bf16 == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens < 1 || num_tokens > 4) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kW4WarpsPerCta - 1) / kW4WarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    w4a16_lop3_gate_up_swiglu_m4_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                               dim3(static_cast<unsigned int>(kW4Threads), 1u, 1u),
                                               0, cuda_stream>>>(
        w_gate_q4, w_gate_scales_bf16, w_gate_zeros_bf16,
        w_up_q4, w_up_scales_bf16, w_up_zeros_bf16,
        x_bf16, out_bf16, out_features, in_features, num_tokens);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_q4_1_tc_m8_bf16(
    const BlockQ4_1* weights,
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
    if (out_features <= 0 || in_features <= 0 || (in_features % 32) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0 || num_tokens > 8) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + 63) / 64;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    q4_1_tc_m8_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                             dim3(static_cast<unsigned int>(kTcThreads), 1u, 1u),
                             0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, in_features, num_tokens);

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
