#include "ult/quant/w4a16_lop3.cuh"

#include <cstdint>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kW4WarpsPerCta = 4;
constexpr int kW4Threads     = kW4WarpsPerCta * 32;
constexpr int kW4TileG128    = 16; /* 16 Group-128 = 2048 elements = 256 uint4s = 4096 B SMEM */
constexpr int kW4TileWords   = kW4TileG128 * 16; /* 256 uint32_t words per tile */

/* =========================================================================
 * 1. Marlin-style lop3.b32 + 0x64006400u FP16x2 W4A16 Group-128 GEMV
 *    Grid = ((N + 3) / 4,), Block = (128,) -> 4 warps = 4 output rows/CTA.
 *    ZERO poly_silu, ZERO atomicAdd.
 * ========================================================================= */
__global__ __launch_bounds__(kW4Threads, 4) void w4a16_lop3_gemv_bf16_kernel(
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
        const int tile_g = ((n_g128 - g_base) < kW4TileG128) ? (n_g128 - g_base) : kW4TileG128;
        const int tile_words = tile_g * 16;

        /* Stage x_bf16 into paired FP16x2 AND compute per-Group-128 sum_x in 1 pass (0 extra loads!) */
        for (int w_base = 0; w_base < tile_words; w_base += kW4Threads) {
            const int w_idx = w_base + tid;
            const bool valid = (w_idx < tile_words);
            float local_sum = 0.0f;
            if (valid) {
                const int64_t x_off = (static_cast<int64_t>(g_base) << 7) + static_cast<int64_t>(w_idx << 3);
                const float x0 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 0)));
                const float x1 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 1)));
                const float x2 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 2)));
                const float x3 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 3)));
                const float x4 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 4)));
                const float x5 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 5)));
                const float x6 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 6)));
                const float x7 = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off + 7)));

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
        __syncthreads();

        if (row < out_features) {
            /* 4 lanes per Group-128 -> 8 Group-128s per warp step, 100% coalesced LDG.E.128! */
            const int g_in_step = lane >> 2; /* 0..7 */
            const int q4_lane   = lane & 3;  /* 0..3 -> 4 uint32_t words (16 B) */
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
                const float sc = ult::bf16_to_f32(__ldg(w_scales_bf16 + row_sc_off + g_idx));
                if (q4_lane == 0) {
                    const float zr = ult::bf16_to_f32(__ldg(w_zeros_bf16 + row_sc_off + g_idx));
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
 * 2. Q4_1 M<=8 INT8 Tensor-Core (mma.sync.aligned.m16n8k32) GEMM
 *    Grid = ((N + 63) / 64,), Block = (128,) -> 4 warps = 64 output rows/CTA.
 *    Explicitly guarded for arbitrary N (N % 64 != 0) and T in [1..8].
 * ========================================================================= */
constexpr int kTcWarpsPerCta = 4;
constexpr int kTcThreads     = kTcWarpsPerCta * 32;
constexpr int kTcTileG32     = 8; /* 8 Group-32 blocks = K_tile 256 */

__device__ __forceinline__ void tc_stage_x_tile(
    BlockQ8_1              s_x[8][kTcTileG32],
    const BlockQ8_1* __restrict__ x_q8,
    int                    tid,
    int                    num_tokens,
    int                    n_g32,
    int                    g_tile,
    int                    tile_g
) {
    /* 64 total slots = 8 tokens x 8 Group-32 blocks; 128 threads -> first 64 stage 1 block each */
    if (tid < 64) {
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

__device__ __forceinline__ void tc_stage_q4_1_warp(
    uint32_t                      s_w[16][32],
    uint16_t                      s_sc[16][kTcTileG32],
    uint16_t                      s_mn[16][kTcTileG32],
    const BlockQ4_1* __restrict__ weights,
    int                           base_row,
    int                           out_features,
    int                           n_g32,
    int                           g_tile,
    int                           tile_g,
    int                           lane
) {
    const int c8 = lane & 7;  /* 0..7 Group-32 index within tile */
    const int r4 = lane >> 3; /* 0..3 row sub-index */

#pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        const int r_loc = rb + r4;
        const int global_row = base_row + r_loc;
        const int clamped_row = (global_row < out_features) ? global_row : (out_features - 1);

        if (c8 < tile_g) {
            const BlockQ4_1* blk =
                weights + static_cast<int64_t>(clamped_row) * static_cast<int64_t>(n_g32) +
                static_cast<int64_t>(g_tile + c8);
            s_sc[r_loc][c8] = __ldg(&blk->d);
            s_mn[r_loc][c8] = __ldg(&blk->m);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(blk->qs);
            s_w[r_loc][c8 * 4 + 0] = __ldg(qs_u32 + 0);
            s_w[r_loc][c8 * 4 + 1] = __ldg(qs_u32 + 1);
            s_w[r_loc][c8 * 4 + 2] = __ldg(qs_u32 + 2);
            s_w[r_loc][c8 * 4 + 3] = __ldg(qs_u32 + 3);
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

    __shared__ BlockQ8_1 s_x[2][8][kTcTileG32];
    __shared__ uint32_t  s_w[2][kTcWarpsPerCta][16][32];
    __shared__ uint16_t  s_sc[2][kTcWarpsPerCta][16][kTcTileG32];
    __shared__ uint16_t  s_mn[2][kTcWarpsPerCta][16][kTcTileG32];

    float f0 = 0.0f;
    float f1 = 0.0f;
    float f2 = 0.0f;
    float f3 = 0.0f;

    if (n_tiles > 0) {
        const int tg0 = (n_g32 < kTcTileG32) ? n_g32 : kTcTileG32;
        tc_stage_x_tile(s_x[0], activations, tid, num_tokens, n_g32, 0, tg0);
        tc_stage_q4_1_warp(
            s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id],
            weights, base_row, out_features, n_g32, 0, tg0, lane);
    }
    __syncthreads();

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        const int g_tile = it * kTcTileG32;
        const int tile_g = ((n_g32 - g_tile) < kTcTileG32) ? (n_g32 - g_tile) : kTcTileG32;

        if (it + 1 < n_tiles) {
            const int ng_tile = (it + 1) * kTcTileG32;
            const int ntile_g = ((n_g32 - ng_tile) < kTcTileG32) ? (n_g32 - ng_tile) : kTcTileG32;
            tc_stage_x_tile(s_x[nxt], activations, tid, num_tokens, n_g32, ng_tile, ntile_g);
            tc_stage_q4_1_warp(
                s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id],
                weights, base_row, out_features, n_g32, ng_tile, ntile_g, lane);
        }

#pragma unroll
        for (int gi = 0; gi < kTcTileG32; ++gi) {
            if (gi < tile_g) {
                const int off = gi * 4 + t;
                const uint32_t w_r0 = s_w[cur][warp_id][g][off];
                const uint32_t w_r1 = s_w[cur][warp_id][g + 8][off];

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

                const float sc0 = ult::f16_to_f32(s_sc[cur][warp_id][g][gi]);
                const float mn0 = ult::f16_to_f32(s_mn[cur][warp_id][g][gi]);
                const float sc1 = ult::f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                const float mn1 = ult::f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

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

    /* Explicit bounds guards: safe for ANY out_features (including N % 64 != 0) and T in [1..8] */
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

    const int grid_x = (out_features + kW4WarpsPerCta - 1) / kW4WarpsPerCta;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    w4a16_lop3_gemv_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                  dim3(static_cast<unsigned int>(kW4Threads), 1u, 1u),
                                  0, cuda_stream>>>(
        w_q4, w_scales_bf16, w_zeros_bf16, x_bf16, out_bf16,
        out_features, in_features, apply_silu);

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

    const int grid_x = (out_features + 63) / 64;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    q4_1_tc_m8_bf16_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                             dim3(static_cast<unsigned int>(kTcThreads), 1u, 1u),
                             0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, in_features, num_tokens);

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
