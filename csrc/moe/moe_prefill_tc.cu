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
 * Kernel 1: Fast BF16 -> BlockQ8_1 Quantizer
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
    const float v     = ult::bf16_to_f32(__ldg(x_bf16 + x_off));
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

/* =========================================================================
 * Kernel 2: Direct-Quantized INT8 Tensor-Core Prefill GEMM (Q4_1 x Q8_1)
 *   - Uses hardware `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
 *   - CTA Tile: BM = 64, BN = 64, BK = 32 (8 warps arranged 4x2)
 *   - Each warp computes a 16x32 tile (1 M-tile x 4 N-tiles = 4 MMAs/K-step)
 *   - ZERO global BF16 weight expansion HBM round-trip!
 * ========================================================================= */
__global__ __launch_bounds__(256, 3)
void moe_prefill_tc_q4_1_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_1* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    const int bm_base = static_cast<int>(blockIdx.y) * BM;
    const int bn_base = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int warp_m = warp_id >> 1; /* 0..3 (16 rows/warp) */
    const int warp_n = warp_id & 1;  /* 0..1 (32 cols/warp = 4 x N=8 tiles) */

    const int group_id   = lane >> 2; /* 0..7 */
    const int tid_in_grp = lane & 3;  /* 0..3 */

    const int nb_k = K >> 5;

    /* Padded SMEM to avoid bank conflicts */
    __shared__ uint32_t sm_a_qs[BM][9];
    __shared__ float    sm_a_d[BM];
    __shared__ float    sm_a_s[BM];

    __shared__ uint32_t sm_b_qs[BN][5];
    __shared__ float    sm_b_d[BN];
    __shared__ float    sm_b_m[BN];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int ld_r = tid >> 2; /* 0..63 */
    const int ld_c = tid & 3;  /* 0..3  */

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    for (int kb = 0; kb < nb_k; ++kb) {
        /* Cooperative load of A [64 x BlockQ8_1] into SMEM */
        const int g_m = bm_base + ld_r;
        if (g_m < M) {
            const uint32_t* a_ptr = reinterpret_cast<const uint32_t*>(
                activations + static_cast<int64_t>(g_m) * static_cast<int64_t>(nb_k) + kb);
            sm_a_qs[ld_r][ld_c]     = __ldg(a_ptr + 1 + ld_c);
            sm_a_qs[ld_r][ld_c + 4] = __ldg(a_ptr + 5 + ld_c);
            if (ld_c == 0) {
                const uint32_t ds = __ldg(a_ptr);
                sm_a_d[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(ds & 0xFFFFu));
                sm_a_s[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(ds >> 16));
            }
        } else {
            sm_a_qs[ld_r][ld_c]     = 0u;
            sm_a_qs[ld_r][ld_c + 4] = 0u;
            if (ld_c == 0) {
                sm_a_d[ld_r] = 0.0f;
                sm_a_s[ld_r] = 0.0f;
            }
        }

        /* Cooperative load of B [64 x BlockQ4_1] into SMEM */
        const int g_n = bn_base + ld_r;
        if (g_n < N) {
            const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(
                weights + static_cast<int64_t>(g_n) * static_cast<int64_t>(nb_k) + kb);
            sm_b_qs[ld_r][ld_c] = __ldg(b_ptr + 1 + ld_c);
            if (ld_c == 0) {
                const uint32_t dm = __ldg(b_ptr);
                sm_b_d[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
                sm_b_m[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(dm >> 16));
            }
        } else {
            sm_b_qs[ld_r][ld_c] = 0u;
            if (ld_c == 0) {
                sm_b_d[ld_r] = 0.0f;
                sm_b_m[ld_r] = 0.0f;
            }
        }
        __syncthreads();

        /* Load A fragment (16x32 int8) once for all 4 N-tiles */
        uint32_t frag_a[4];
        frag_a[0] = sm_a_qs[row0_local][tid_in_grp];
        frag_a[1] = sm_a_qs[row1_local][tid_in_grp];
        frag_a[2] = sm_a_qs[row0_local][tid_in_grp + 4];
        frag_a[3] = sm_a_qs[row1_local][tid_in_grp + 4];

        const float da0 = sm_a_d[row0_local];
        const float sa0 = sm_a_s[row0_local];
        const float da1 = sm_a_d[row1_local];
        const float sa1 = sm_a_s[row1_local];

        const int32_t c_zero[4] = {0, 0, 0, 0};

        /* 4x mma.sync.aligned.m16n8k32 across 32 output columns */
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base = warp_n * 32 + nt * 8;
            const int n_b_row     = n_tile_base + group_id;

            /* Unpack Q4_1 nibbles directly in registers: low -> K[0..15], high -> K[16..31] */
            const uint32_t raw_q4 = sm_b_qs[n_b_row][tid_in_grp];
            uint32_t frag_b[2];
            frag_b[0] = raw_q4 & 0x0F0F0F0Fu;
            frag_b[1] = (raw_q4 >> 4) & 0x0F0F0F0Fu;

            int32_t d_i32[4];
            safe_mma_m16n8k32_s8(d_i32, frag_a, frag_b, c_zero);

            const int col0 = n_tile_base + tid_in_grp * 2 + 0;
            const int col1 = col0 + 1;
            const float dw0 = sm_b_d[col0];
            const float mw0 = sm_b_m[col0];
            const float dw1 = sm_b_d[col1];
            const float mw1 = sm_b_m[col1];

            acc[nt][0] = fmaf(da0 * dw0, static_cast<float>(d_i32[0]), fmaf(mw0, sa0, acc[nt][0]));
            acc[nt][1] = fmaf(da0 * dw1, static_cast<float>(d_i32[1]), fmaf(mw1, sa0, acc[nt][1]));
            acc[nt][2] = fmaf(da1 * dw0, static_cast<float>(d_i32[2]), fmaf(mw0, sa1, acc[nt][2]));
            acc[nt][3] = fmaf(da1 * dw1, static_cast<float>(d_i32[3]), fmaf(mw1, sa1, acc[nt][3]));
        }
        __syncthreads();
    }

    /* Epilogue: write BF16 output [M, N] */
    const int out_m0 = bm_base + row0_local;
    const int out_m1 = bm_base + row1_local;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int out_n0 = bn_base + warp_n * 32 + nt * 8 + tid_in_grp * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n0 < N) {
                out_bf16[static_cast<int64_t>(out_m0) * N + out_n0] = ult::f32_to_bf16(acc[nt][0]);
            }
            if (out_n1 < N) {
                out_bf16[static_cast<int64_t>(out_m0) * N + out_n1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            if (out_n0 < N) {
                out_bf16[static_cast<int64_t>(out_m1) * N + out_n0] = ult::f32_to_bf16(acc[nt][2]);
            }
            if (out_n1 < N) {
                out_bf16[static_cast<int64_t>(out_m1) * N + out_n1] = ult::f32_to_bf16(acc[nt][3]);
            }
        }
    }
}

/* =========================================================================
 * Kernel 3: Direct-Quantized INT8 Tensor-Core Prefill GEMM (W2_G128 x Q8_1)
 *   - Uses hardware `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
 *   - CTA Tile: BM = 64, BN = 64, BK = 128 (4 K=32 sub-blocks per barrier!)
 *   - Unpacks 2-bit W2_G128 weights directly in registers:
 *       qs[0..15]: sb0 (bits 0..1, 2..3), sb1 (bits 4..5, 6..7)
 *       qs[16..31]: sb2 (bits 0..1, 2..3), sb3 (bits 4..5, 6..7)
 *   - ZERO global BF16 weight expansion HBM round-trip!
 * ========================================================================= */
__global__ __launch_bounds__(256, 3)
void moe_prefill_tc_w2_g128_kernel(
    const BlockQ8_1*    __restrict__ activations,
    const BlockW2_G128* __restrict__ weights,
    uint16_t*           __restrict__ out_bf16,
    int                              M,
    int                              N,
    int                              K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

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

    /* 4 sub-blocks of A (10 KB) + 1 block of W2_G128 B (2.5 KB) = 12.5 KB SMEM */
    __shared__ uint32_t sm_a_qs[4][BM][9];
    __shared__ float    sm_a_d[4][BM];
    __shared__ float    sm_a_s[4][BM];

    __shared__ uint32_t sm_b_qs[BN][9];
    __shared__ float    sm_b_d[BN];
    __shared__ float    sm_b_m[BN];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int ld_r = tid >> 2; /* 0..63 */
    const int ld_c = tid & 3;  /* 0..3  */

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    for (int ksb = 0; ksb < nb_k128; ++ksb) {
        /* Cooperative load of 4 consecutive BlockQ8_1 tiles for A */
        const int g_m = bm_base + ld_r;
        if (g_m < M) {
            const BlockQ8_1* row_a = activations
                + static_cast<int64_t>(g_m) * static_cast<int64_t>(nb_k32)
                + static_cast<int64_t>(ksb) * 4;
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t* a_ptr = reinterpret_cast<const uint32_t*>(row_a + sb);
                sm_a_qs[sb][ld_r][ld_c]     = __ldg(a_ptr + 1 + ld_c);
                sm_a_qs[sb][ld_r][ld_c + 4] = __ldg(a_ptr + 5 + ld_c);
                if (ld_c == 0) {
                    const uint32_t ds = __ldg(a_ptr);
                    sm_a_d[sb][ld_r] = ult::f16_to_f32(static_cast<uint16_t>(ds & 0xFFFFu));
                    sm_a_s[sb][ld_r] = ult::f16_to_f32(static_cast<uint16_t>(ds >> 16));
                }
            }
        } else {
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                sm_a_qs[sb][ld_r][ld_c]     = 0u;
                sm_a_qs[sb][ld_r][ld_c + 4] = 0u;
                if (ld_c == 0) {
                    sm_a_d[sb][ld_r] = 0.0f;
                    sm_a_s[sb][ld_r] = 0.0f;
                }
            }
        }

        /* Cooperative load of 1 BlockW2_G128 tile for B */
        const int g_n = bn_base + ld_r;
        if (g_n < N) {
            const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(
                weights + static_cast<int64_t>(g_n) * static_cast<int64_t>(nb_k128) + ksb);
            sm_b_qs[ld_r][ld_c]     = __ldg(b_ptr + 1 + ld_c);
            sm_b_qs[ld_r][ld_c + 4] = __ldg(b_ptr + 5 + ld_c);
            if (ld_c == 0) {
                const uint32_t dm = __ldg(b_ptr);
                sm_b_d[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
                sm_b_m[ld_r] = ult::f16_to_f32(static_cast<uint16_t>(dm >> 16));
            }
        } else {
            sm_b_qs[ld_r][ld_c]     = 0u;
            sm_b_qs[ld_r][ld_c + 4] = 0u;
            if (ld_c == 0) {
                sm_b_d[ld_r] = 0.0f;
                sm_b_m[ld_r] = 0.0f;
            }
        }
        __syncthreads();

        const int32_t c_zero[4] = {0, 0, 0, 0};

        /* 4 sub-blocks x 4 N-tiles = 16 hardware m16n8k32 MMAs per barrier! */
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            uint32_t frag_a[4];
            frag_a[0] = sm_a_qs[sb][row0_local][tid_in_grp];
            frag_a[1] = sm_a_qs[sb][row1_local][tid_in_grp];
            frag_a[2] = sm_a_qs[sb][row0_local][tid_in_grp + 4];
            frag_a[3] = sm_a_qs[sb][row1_local][tid_in_grp + 4];

            const float da0 = sm_a_d[sb][row0_local];
            const float sa0 = sm_a_s[sb][row0_local];
            const float da1 = sm_a_d[sb][row1_local];
            const float sa1 = sm_a_s[sb][row1_local];

            const int word_off  = (sb >= 2) ? 4 : 0;
            const int bit_shift = (sb & 1) * 4;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base = warp_n * 32 + nt * 8;
                const int n_b_row     = n_tile_base + group_id;

                const uint32_t raw_w2 = sm_b_qs[n_b_row][word_off + tid_in_grp];
                uint32_t frag_b[2];
                frag_b[0] = (raw_w2 >> bit_shift) & 0x03030303u;
                frag_b[1] = (raw_w2 >> (bit_shift + 2)) & 0x03030303u;

                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, frag_a, frag_b, c_zero);

                const int col0 = n_tile_base + tid_in_grp * 2 + 0;
                const int col1 = col0 + 1;
                const float dw0 = sm_b_d[col0];
                const float mw0 = sm_b_m[col0];
                const float dw1 = sm_b_d[col1];
                const float mw1 = sm_b_m[col1];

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
    for (int nt = 0; nt < 4; ++nt) {
        const int out_n0 = bn_base + warp_n * 32 + nt * 8 + tid_in_grp * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n0 < N) {
                out_bf16[static_cast<int64_t>(out_m0) * N + out_n0] = ult::f32_to_bf16(acc[nt][0]);
            }
            if (out_n1 < N) {
                out_bf16[static_cast<int64_t>(out_m0) * N + out_n1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            if (out_n0 < N) {
                out_bf16[static_cast<int64_t>(out_m1) * N + out_n0] = ult::f32_to_bf16(acc[nt][2]);
            }
            if (out_n1 < N) {
                out_bf16[static_cast<int64_t>(out_m1) * N + out_n1] = ult::f32_to_bf16(acc[nt][3]);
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
    const dim3 grid(static_cast<unsigned int>((N + 63) / 64),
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
    const dim3 grid(static_cast<unsigned int>((N + 63) / 64),
                    static_cast<unsigned int>((M + 63) / 64), 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::moe_prefill_tc_w2_g128_kernel<<<grid, block, 0, cu_stream>>>(
        activations, weights, out_bf16, M, N, K);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* extern "C" */
