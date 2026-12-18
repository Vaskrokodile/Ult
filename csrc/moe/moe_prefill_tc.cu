#include "ult/moe/moe_prefill_tc.cuh"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ult {
namespace moe {

__device__ __forceinline__ void safe_mma_m16n8k32_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const int32_t (&c)[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::mma_m16n8k32_s8(d, a, b, c);
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

/* =========================================================================
 * Kernel 1: Fast NaN/Inf-Safe BF16 -> BlockQ8_1 Quantizer
 * Grid: (M, (K / 32 + 7) / 8), Block: (256,) = 8 warps (1 warp per 32-elem block)
 * ========================================================================= */
__global__ void quantize_bf16_to_q8_1_kernel(
    const uint16_t* __restrict__ x_bf16,
    BlockQ8_1*      __restrict__ out_q8_1,
    int                          M,
    int                          K
) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_k = K >> 5;
    const int kb   = static_cast<int>(blockIdx.y) * 8 + warp;

    if (row >= M || kb >= nb_k) {
        return;
    }

    const int64_t x_off = static_cast<int64_t>(row) * static_cast<int64_t>(K)
                          + static_cast<int64_t>(kb) * 32 + lane;
    const float v     = ult::finite_or_zero(ult::bf16_to_f32(__ldg(x_bf16 + x_off)));
    const float amax  = ult::warp_reduce_max(fabsf(v));
    const float d_sc  = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q = __float2int_rn(v * inv_d);
    q = (q > 127) ? 127 : ((q < -127) ? -127 : q);

    int q_sum = q;
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 16);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 8);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 4);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 2);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 1);

    BlockQ8_1* dst = out_q8_1 + static_cast<int64_t>(row) * static_cast<int64_t>(nb_k) + kb;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d_f16 = ult::f32_to_f16(d_sc);
        dst->s_f16 = ult::f32_to_f16(d_sc * static_cast<float>(q_sum));
    }
}

/* Cooperative 16B cp.async.cg.L2::256B staging of 64 x 4 BlockQ8_1 (= 64 x 144 B = 9,216 B) */
__device__ __forceinline__ void stage_a_q8_1_k128(
    BlockQ8_1                     sm_a[64][4],
    const BlockQ8_1* __restrict__ activations,
    int                           bm_base,
    int                           M,
    int                           nb_k32,
    int                           ksb,
    int                           tid,
    bool                          can_cp_async
) {
    if (can_cp_async) {
        /* 64 rows x 9 chunks (144 B / 16 B) = 576 chunks across 256 threads */
        constexpr int kChunksPerRow = 9;
        constexpr int kTotalChunks  = 64 * kChunksPerRow;
        for (int c = tid; c < kTotalChunks; c += 256) {
            const int r   = c / kChunksPerRow;
            const int ch  = c - r * kChunksPerRow;
            const int g_m = bm_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_a[r]) + ch * 16;
            if (g_m < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(g_m) * static_cast<int64_t>(nb_k32) +
                    static_cast<int64_t>(ksb) * 4) + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const int r  = tid >> 2; /* 0..63 */
        const int sb = tid & 3;  /* 0..3  */
        const int g_m = bm_base + r;
        const int kb  = ksb * 4 + sb;
        if (g_m < M && kb < nb_k32) {
            const BlockQ8_1& src = activations[static_cast<int64_t>(g_m) * static_cast<int64_t>(nb_k32) + kb];
            sm_a[r][sb].d_f16 = __ldg(&src.d_f16);
            sm_a[r][sb].s_f16 = __ldg(&src.s_f16);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src.qs);
            uint32_t*       d32 = reinterpret_cast<uint32_t*>(sm_a[r][sb].qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) d32[k] = __ldg(s32 + k);
        } else {
            sm_a[r][sb].d_f16 = 0u;
            sm_a[r][sb].s_f16 = 0u;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(sm_a[r][sb].qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) d32[k] = 0u;
        }
    }
}

/* Cooperative 16B cp.async.cg.L2::256B staging of 128 x 4 BlockQ4_1 (= 128 x 80 B = 10,240 B) */
__device__ __forceinline__ void stage_b_q4_1_k128(
    BlockQ4_1                     sm_b[128][4],
    const BlockQ4_1* __restrict__ weights,
    int                           bn_base,
    int                           N,
    int                           nb_k32,
    int                           ksb,
    int                           tid,
    bool                          can_cp_async
) {
    if (can_cp_async) {
        /* 128 rows x 5 chunks (80 B / 16 B) = 640 chunks across 256 threads */
        constexpr int kChunksPerRow = 5;
        constexpr int kTotalChunks  = 128 * kChunksPerRow;
        for (int c = tid; c < kTotalChunks; c += 256) {
            const int r   = c / kChunksPerRow;
            const int ch  = c - r * kChunksPerRow;
            const int g_n = bn_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_b[r]) + ch * 16;
            if (g_n < N) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    weights + static_cast<int64_t>(g_n) * static_cast<int64_t>(nb_k32) +
                    static_cast<int64_t>(ksb) * 4) + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (int idx = tid; idx < 128 * 4; idx += 256) {
            const int r   = idx >> 2;
            const int sb  = idx & 3;
            const int g_n = bn_base + r;
            const int kb  = ksb * 4 + sb;
            if (g_n < N && kb < nb_k32) {
                const BlockQ4_1& src = weights[static_cast<int64_t>(g_n) * static_cast<int64_t>(nb_k32) + kb];
                sm_b[r][sb].d = __ldg(&src.d);
                sm_b[r][sb].m = __ldg(&src.m);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src.qs);
                uint32_t*       d32 = reinterpret_cast<uint32_t*>(sm_b[r][sb].qs);
                d32[0] = __ldg(s32 + 0);
                d32[1] = __ldg(s32 + 1);
                d32[2] = __ldg(s32 + 2);
                d32[3] = __ldg(s32 + 3);
            } else {
                sm_b[r][sb].d = 0u;
                sm_b[r][sb].m = 0u;
                uint32_t* d32 = reinterpret_cast<uint32_t*>(sm_b[r][sb].qs);
                d32[0] = 0u; d32[1] = 0u; d32[2] = 0u; d32[3] = 0u;
            }
        }
    }
}

/* =========================================================================
 * Kernel 2: SOTA Direct-Quantized INT8 Tensor-Core Prefill GEMM (Q4_1 x Q8_1)
 *   - CTA Tile: BM = 64, BN = 128, BK = 128 (4 x BlockQ4_1 per stage!)
 *   - 2-stage cp.async.cg.shared.global.L2::256B pipeline (38.0 KiB SMEM)
 *   - 8 warps (4x2): each warp computes 16x64 = 8 N-tiles x 4 K-subblocks = 32 MMAs/stage!
 *   - Packed BF16x2 (uint32_t) epilogue stores.
 * ========================================================================= */
__global__ __launch_bounds__(256, 2)
void moe_prefill_tc_q4_1_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_1* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BM = 64;
    constexpr int BN = 128;

    const int bm_base = static_cast<int>(blockIdx.y) * BM;
    const int bn_base = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int warp_m = warp_id >> 1; /* 0..3 (16 rows/warp) */
    const int warp_n = warp_id & 1;  /* 0..1 (64 cols/warp = 8 x N=8 tiles) */

    const int group_id   = lane >> 2; /* 0..7 */
    const int tid_in_grp = lane & 3;  /* 0..3 */

    const int nb_k32  = K >> 5;
    const int nb_k128 = (nb_k32 + 3) >> 2;

    /* 2 x (9,216 B + 10,240 B) = 38,912 B (38.0 KiB <= 48 KiB) */
    __shared__ alignas(16) BlockQ8_1 sm_a[2][BM][4];
    __shared__ alignas(16) BlockQ4_1 sm_b[2][BN][4];

    const bool ptrs_aligned =
        ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) &&
        ((nb_k32 & 3) == 0);

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    /* Prologue: prefetch tile 0 into stage 0 */
    if (nb_k128 > 0) {
        const bool async0 = ptrs_aligned && (4 <= nb_k32);
        stage_a_q8_1_k128(sm_a[0], activations, bm_base, M, nb_k32, 0, tid, async0);
        stage_b_q4_1_k128(sm_b[0], weights, bn_base, N, nb_k32, 0, tid, async0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (async0) ult::ptx::cp_async_commit();
#endif
    }

    const int32_t c_zero[4] = {0, 0, 0, 0};

    for (int ksb = 0; ksb < nb_k128; ++ksb) {
        const int cur = ksb & 1;
        const int nxt = cur ^ 1;

        bool issued_next_async = false;
        if (ksb + 1 < nb_k128) {
            const bool async_n = ptrs_aligned && (((ksb + 2) * 4) <= nb_k32);
            stage_a_q8_1_k128(sm_a[nxt], activations, bm_base, M, nb_k32, ksb + 1, tid, async_n);
            stage_b_q4_1_k128(sm_b[nxt], weights, bn_base, N, nb_k32, ksb + 1, tid, async_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (async_n) {
                ult::ptx::cp_async_commit();
                issued_next_async = true;
            }
#endif
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (issued_next_async) {
            ult::ptx::cp_async_wait_group<1>();
        } else {
            ult::ptx::cp_async_wait_all();
        }
#endif
        __syncthreads();

        /* 4 sub-blocks x 8 N-tiles = 32 hardware m16n8k32 MMAs per stage! */
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const BlockQ8_1& a0 = sm_a[cur][row0_local][sb];
            const BlockQ8_1& a1 = sm_a[cur][row1_local][sb];

            const uint32_t* a0_u32 = reinterpret_cast<const uint32_t*>(a0.qs);
            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1.qs);
            uint32_t frag_a[4];
            frag_a[0] = a0_u32[tid_in_grp];
            frag_a[1] = a1_u32[tid_in_grp];
            frag_a[2] = a0_u32[tid_in_grp + 4];
            frag_a[3] = a1_u32[tid_in_grp + 4];

            const float da0 = ult::f16_to_f32(a0.d_f16);
            const float sa0 = ult::f16_to_f32(a0.s_f16);
            const float da1 = ult::f16_to_f32(a1.d_f16);
            const float sa1 = ult::f16_to_f32(a1.s_f16);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_tile_base = warp_n * 64 + nt * 8;
                const int n_b_row     = n_tile_base + group_id;

                const uint32_t raw_q4 = reinterpret_cast<const uint32_t*>(sm_b[cur][n_b_row][sb].qs)[tid_in_grp];
                uint32_t frag_b[2];
                frag_b[0] = raw_q4 & 0x0F0F0F0Fu;
                frag_b[1] = (raw_q4 >> 4) & 0x0F0F0F0Fu;

                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, frag_a, frag_b, c_zero);

                const int col0 = n_tile_base + tid_in_grp * 2;
                const int col1 = col0 + 1;
                const float dw0 = ult::f16_to_f32(sm_b[cur][col0][sb].d);
                const float mw0 = ult::f16_to_f32(sm_b[cur][col0][sb].m);
                const float dw1 = ult::f16_to_f32(sm_b[cur][col1][sb].d);
                const float mw1 = ult::f16_to_f32(sm_b[cur][col1][sb].m);

                acc[nt][0] = fmaf(da0 * dw0, static_cast<float>(d_i32[0]), fmaf(mw0, sa0, acc[nt][0]));
                acc[nt][1] = fmaf(da0 * dw1, static_cast<float>(d_i32[1]), fmaf(mw1, sa0, acc[nt][1]));
                acc[nt][2] = fmaf(da1 * dw0, static_cast<float>(d_i32[2]), fmaf(mw0, sa1, acc[nt][2]));
                acc[nt][3] = fmaf(da1 * dw1, static_cast<float>(d_i32[3]), fmaf(mw1, sa1, acc[nt][3]));
            }
        }
        __syncthreads();
    }

    /* Epilogue: packed BF16x2 stores where aligned */
    const int out_m0 = bm_base + row0_local;
    const int out_m1 = bm_base + row1_local;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int out_n0 = bn_base + warp_n * 64 + nt * 8 + tid_in_grp * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n1 < N && ((static_cast<int64_t>(out_m0) * N + out_n0) & 1) == 0) {
                const uint32_t packed = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][0])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][1])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<int64_t>(out_m0) * N + out_n0) = packed;
            } else {
                if (out_n0 < N) out_bf16[static_cast<int64_t>(out_m0) * N + out_n0] = ult::f32_to_bf16(acc[nt][0]);
                if (out_n1 < N) out_bf16[static_cast<int64_t>(out_m0) * N + out_n1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            if (out_n1 < N && ((static_cast<int64_t>(out_m1) * N + out_n0) & 1) == 0) {
                const uint32_t packed = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][2])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][3])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<int64_t>(out_m1) * N + out_n0) = packed;
            } else {
                if (out_n0 < N) out_bf16[static_cast<int64_t>(out_m1) * N + out_n0] = ult::f32_to_bf16(acc[nt][2]);
                if (out_n1 < N) out_bf16[static_cast<int64_t>(out_m1) * N + out_n1] = ult::f32_to_bf16(acc[nt][3]);
            }
        }
    }
}

/* =========================================================================
 * Kernel 3: SOTA Direct-Quantized INT8 Tensor-Core Prefill GEMM (W2_G128 x Q8_1)
 *   - CTA Tile: BM = 64, BN = 128, BK = 128 (4 K=32 sub-blocks per stage!)
 *   - 2-stage cp.async.cg.L2::256B for A + double-buffered B (27.0 KiB SMEM)
 *   - 8 warps (4x2): 32 hardware m16n8k32 MMAs per stage!
 * ========================================================================= */
__device__ __forceinline__ void stage_b_w2_g128(
    BlockW2_G128                     sm_b[128],
    const BlockW2_G128* __restrict__ weights,
    int                              bn_base,
    int                              N,
    int                              nb_k128,
    int                              ksb,
    int                              tid
) {
    /* 128 rows x 9 uint32_t (36 B) = 1,152 uint32_t across 256 threads (~4.5 loads/thread) */
    const int r = tid >> 1; /* 0..127 */
    const int h = tid & 1;  /* 0..1   */
    const int g_n = bn_base + r;
    if (g_n < N) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            weights + static_cast<int64_t>(g_n) * static_cast<int64_t>(nb_k128) + ksb);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&sm_b[r]);
        if (h == 0) {
            dst[0] = __ldg(src + 0);
            dst[1] = __ldg(src + 1);
            dst[2] = __ldg(src + 2);
            dst[3] = __ldg(src + 3);
            dst[4] = __ldg(src + 4);
        } else {
            dst[5] = __ldg(src + 5);
            dst[6] = __ldg(src + 6);
            dst[7] = __ldg(src + 7);
            dst[8] = __ldg(src + 8);
        }
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>(&sm_b[r]);
        if (h == 0) {
            dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u; dst[4] = 0u;
        } else {
            dst[5] = 0u; dst[6] = 0u; dst[7] = 0u; dst[8] = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void moe_prefill_tc_w2_g128_kernel(
    const BlockQ8_1*    __restrict__ activations,
    const BlockW2_G128* __restrict__ weights,
    uint16_t*           __restrict__ out_bf16,
    int                              M,
    int                              N,
    int                              K
) {
    constexpr int BM = 64;
    constexpr int BN = 128;

    const int bm_base = static_cast<int>(blockIdx.y) * BM;
    const int bn_base = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int nb_k32  = K >> 5;
    const int nb_k128 = K >> 7;

    /* 2 x (9,216 B + 4,608 B) = 27,648 B (27.0 KiB) */
    __shared__ alignas(16) BlockQ8_1    sm_a[2][BM][4];
    __shared__ alignas(16) BlockW2_G128 sm_b[2][BN];

    const bool a_can_async =
        ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u) && ((nb_k32 & 3) == 0);

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    if (nb_k128 > 0) {
        stage_a_q8_1_k128(sm_a[0], activations, bm_base, M, nb_k32, 0, tid, a_can_async);
        stage_b_w2_g128(sm_b[0], weights, bn_base, N, nb_k128, 0, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (a_can_async) ult::ptx::cp_async_commit();
#endif
    }

    const int32_t c_zero[4] = {0, 0, 0, 0};

    for (int ksb = 0; ksb < nb_k128; ++ksb) {
        const int cur = ksb & 1;
        const int nxt = cur ^ 1;

        bool issued_next_async = false;
        if (ksb + 1 < nb_k128) {
            stage_a_q8_1_k128(sm_a[nxt], activations, bm_base, M, nb_k32, ksb + 1, tid, a_can_async);
            stage_b_w2_g128(sm_b[nxt], weights, bn_base, N, nb_k128, ksb + 1, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (a_can_async) {
                ult::ptx::cp_async_commit();
                issued_next_async = true;
            }
#endif
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (issued_next_async) {
            ult::ptx::cp_async_wait_group<1>();
        } else {
            ult::ptx::cp_async_wait_all();
        }
#endif
        __syncthreads();

        /* 4 sub-blocks x 8 N-tiles = 32 hardware m16n8k32 MMAs per stage! */
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const BlockQ8_1& a0 = sm_a[cur][row0_local][sb];
            const BlockQ8_1& a1 = sm_a[cur][row1_local][sb];
            const uint32_t* a0_u32 = reinterpret_cast<const uint32_t*>(a0.qs);
            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1.qs);

            uint32_t frag_a[4];
            frag_a[0] = a0_u32[tid_in_grp];
            frag_a[1] = a1_u32[tid_in_grp];
            frag_a[2] = a0_u32[tid_in_grp + 4];
            frag_a[3] = a1_u32[tid_in_grp + 4];

            const float da0 = ult::f16_to_f32(a0.d_f16);
            const float sa0 = ult::f16_to_f32(a0.s_f16);
            const float da1 = ult::f16_to_f32(a1.d_f16);
            const float sa1 = ult::f16_to_f32(a1.s_f16);

            const int word_off  = (sb >= 2) ? 4 : 0;
            const int bit_shift = (sb & 1) * 4;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_tile_base = warp_n * 64 + nt * 8;
                const int n_b_row     = n_tile_base + group_id;

                const uint32_t raw_w2 =
                    reinterpret_cast<const uint32_t*>(sm_b[cur][n_b_row].qs)[word_off + tid_in_grp];
                uint32_t frag_b[2];
                frag_b[0] = (raw_w2 >> bit_shift) & 0x03030303u;
                frag_b[1] = (raw_w2 >> (bit_shift + 2)) & 0x03030303u;

                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, frag_a, frag_b, c_zero);

                const int col0 = n_tile_base + tid_in_grp * 2;
                const int col1 = col0 + 1;
                const float dw0 = ult::f16_to_f32(sm_b[cur][col0].d_f16);
                const float mw0 = ult::f16_to_f32(sm_b[cur][col0].m_f16);
                const float dw1 = ult::f16_to_f32(sm_b[cur][col1].d_f16);
                const float mw1 = ult::f16_to_f32(sm_b[cur][col1].m_f16);

                acc[nt][0] = fmaf(da0 * dw0, static_cast<float>(d_i32[0]), fmaf(mw0, sa0, acc[nt][0]));
                acc[nt][1] = fmaf(da0 * dw1, static_cast<float>(d_i32[1]), fmaf(mw1, sa0, acc[nt][1]));
                acc[nt][2] = fmaf(da1 * dw0, static_cast<float>(d_i32[2]), fmaf(mw0, sa1, acc[nt][2]));
                acc[nt][3] = fmaf(da1 * dw1, static_cast<float>(d_i32[3]), fmaf(mw1, sa1, acc[nt][3]));
            }
        }
        __syncthreads();
    }

    const int out_m0 = bm_base + row0_local;
    const int out_m1 = bm_base + row1_local;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int out_n0 = bn_base + warp_n * 64 + nt * 8 + tid_in_grp * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n1 < N && ((static_cast<int64_t>(out_m0) * N + out_n0) & 1) == 0) {
                const uint32_t packed = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][0])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][1])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<int64_t>(out_m0) * N + out_n0) = packed;
            } else {
                if (out_n0 < N) out_bf16[static_cast<int64_t>(out_m0) * N + out_n0] = ult::f32_to_bf16(acc[nt][0]);
                if (out_n1 < N) out_bf16[static_cast<int64_t>(out_m0) * N + out_n1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            if (out_n1 < N && ((static_cast<int64_t>(out_m1) * N + out_n0) & 1) == 0) {
                const uint32_t packed = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][2])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][3])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<int64_t>(out_m1) * N + out_n0) = packed;
            } else {
                if (out_n0 < N) out_bf16[static_cast<int64_t>(out_m1) * N + out_n0] = ult::f32_to_bf16(acc[nt][2]);
                if (out_n1 < N) out_bf16[static_cast<int64_t>(out_m1) * N + out_n1] = ult::f32_to_bf16(acc[nt][3]);
            }
        }
    }
}

} /* namespace moe */
} /* namespace ult */

extern "C" {

ULT_API ult_status_t ult_moe_quantize_bf16_to_q8_1(
    const uint16_t* x_bf16,
    BlockQ8_1*      out_q8_1,
    int             M,
    int             K,
    void*           stream
) {
    if (!x_bf16 || !out_q8_1 || M <= 0 || K <= 0 || (K & 31) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int nb_k = K >> 5;
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(M),
                    static_cast<unsigned int>((nb_k + 7) / 8), 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::quantize_bf16_to_q8_1_kernel<<<grid, block, 0, cu_stream>>>(
        x_bf16, out_q8_1, M, K);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_moe_prefill_tc_q4_1(
    const BlockQ8_1* activations,
    const BlockQ4_1* weights,
    uint16_t*        out_bf16,
    int              M,
    int              N,
    int              K,
    void*            stream
) {
    if (!activations || !weights || !out_bf16 || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>((N + 127) / 128),
                    static_cast<unsigned int>((M + 63) / 64), 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::moe_prefill_tc_q4_1_kernel<<<grid, block, 0, cu_stream>>>(
        activations, weights, out_bf16, M, N, K);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_moe_prefill_tc_w2_g128(
    const BlockQ8_1*    activations,
    const BlockW2_G128* weights,
    uint16_t*           out_bf16,
    int                 M,
    int                 N,
    int                 K,
    void*               stream
) {
    if (!activations || !weights || !out_bf16 || M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>((N + 127) / 128),
                    static_cast<unsigned int>((M + 63) / 64), 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::moe_prefill_tc_w2_g128_kernel<<<grid, block, 0, cu_stream>>>(
        activations, weights, out_bf16, M, N, K);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* extern "C" */
