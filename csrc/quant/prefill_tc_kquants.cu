#include "ult/quant/prefill_tc_kquants.cuh"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/ggml_vecdotq.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace ult::quant::tc {

namespace {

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

__device__ __forceinline__ void safe_mma_m16n8k16_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const int32_t (&c)[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::mma_m16n8k16_s8(d, a, b, c);
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

/* =========================================================================
 * Kernel 1: Direct-Quantized INT8 Tensor-Core Prefill GEMM (Q4_K x Q8_1)
 *   - Template BM in {32, 64}, BN = 64, BK = 256 (1 BlockQ4_K = 8 BlockQ8_1)
 *   - BM=64: 256 threads (4x2 warps), SMEM = 18.0 + 18.0 + 1.5 = 37.5 KiB (2-stage cp.async double-buffered)
 *   - BM=32: 128 threads (2x2 warps), SMEM =  9.0 + 18.0 + 1.5 = 28.5 KiB (2-stage cp.async double-buffered)
 *   - Each warp computes 16x32 = 4 N-tiles -> acc[4][4] = 16 regs (STACK:0!)
 *   - CRITICAL Q4_K layout: qs+c*32 low nibbles -> sub-block 2*c,
 *                           qs+c*32 high nibbles -> sub-block 2*c+1.
 * ========================================================================= */
template <int BM>
__global__ __launch_bounds__(BM * 4, (BM == 64) ? 1 : 2)
void prefill_tc_q4k_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BN       = 64;
    constexpr int NTHREADS = BM * 4; /* BM=64 -> 256 (8 warps: 4x2), BM=32 -> 128 (4 warps: 2x2) */

    const int bm_base = static_cast<int>(blockIdx.y) * BM;
    const int bn_base = static_cast<int>(blockIdx.x) * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int warp_m = warp_id >> 1; /* 0..BM/16-1 */
    const int warp_n = warp_id & 1;  /* 0..1 (32 cols/warp = 4 x N=8 tiles) */

    const int group_id   = lane >> 2; /* 0..7 */
    const int tid_in_grp = lane & 3;  /* 0..3 */

    const int nb_k32  = K >> 5;
    const int nb_k256 = K >> 8;

    __shared__ alignas(16) BlockQ8_1 sm_a[BM][8];
    /* 2-stage cp.async double-buffered weights (2 x 9 KiB = 18 KiB; total 37.5 KiB <= 48 KiB!) */
    __shared__ alignas(16) BlockQ4_K sm_b[2][BN];
    /* Pre-decoded Q4_K scales/mins/d/dmin once per BK=256 tile (eliminates 8x re-unpack) */
    __shared__ float   sm_d[BN];
    __shared__ float   sm_dmin[BN];
    __shared__ uint8_t sm_sc[BN][8];
    __shared__ uint8_t sm_mn[BN][8];

    const bool ptrs_aligned =
        ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u);

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;
    const int32_t c_zero[4] = {0, 0, 0, 0};

    constexpr int kAChunksPerRow = 18; /* 8 * 36 B = 288 B = 18 * 16 B */
    constexpr int kBChunksPerRow = 9;  /* 144 B = 9 * 16 B */

    auto issue_load_b = [&](int buf_idx, int kb_idx) {
        if (ptrs_aligned) {
            constexpr int kTotalB = BN * kBChunksPerRow;
            for (int c = tid; c < kTotalB; c += NTHREADS) {
                const int r  = c / kBChunksPerRow;
                const int ch = c - r * kBChunksPerRow;
                const int gn = bn_base + r;
                uint8_t* dst = reinterpret_cast<uint8_t*>(&sm_b[buf_idx][r]) + ch * 16;
                if (gn < N) {
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(
                        weights + static_cast<int64_t>(gn) * nb_k256 + kb_idx) + ch * 16;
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
            for (int r = tid; r < BN; r += NTHREADS) {
                const int gn = bn_base + r;
                sm_b[buf_idx][r] = (gn < N) ? weights[static_cast<int64_t>(gn) * nb_k256 + kb_idx] : BlockQ4_K{};
            }
        }
    };

    auto issue_load_a = [&](int kb_idx) {
        if (ptrs_aligned) {
            constexpr int kTotalA = BM * kAChunksPerRow;
            for (int c = tid; c < kTotalA; c += NTHREADS) {
                const int r  = c / kAChunksPerRow;
                const int ch = c - r * kAChunksPerRow;
                const int gm = bm_base + r;
                uint8_t* dst = reinterpret_cast<uint8_t*>(sm_a[r]) + ch * 16;
                if (gm < M) {
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(
                        activations + static_cast<int64_t>(gm) * nb_k32 + static_cast<int64_t>(kb_idx) * 8) + ch * 16;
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
            for (int idx = tid; idx < BM * 8; idx += NTHREADS) {
                const int r  = idx >> 3;
                const int sb = idx & 7;
                const int gm = bm_base + r;
                sm_a[r][sb] = (gm < M)
                    ? activations[static_cast<int64_t>(gm) * nb_k32 + static_cast<int64_t>(kb_idx) * 8 + sb]
                    : BlockQ8_1{};
            }
        }
    };

    /* Prologue: prefetch weight tile 0 into stage 0 */
    if (nb_k256 > 0) {
        issue_load_b(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (ptrs_aligned) ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;

        /* Load activations for kb (wait completes kb's B first if needed), then prefetch kb+1 B! */
        issue_load_a(kb);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (ptrs_aligned) {
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
        }
#endif
        __syncthreads();

        /* Pre-decode scales/mins/d/dmin for current B tile BEFORE launching next B prefetch. */
        if (tid < BN) {
            const BlockQ4_K& b = sm_b[cur][tid];
            sm_d[tid]    = ult::f16_to_f32(b.d);
            sm_dmin[tid] = ult::f16_to_f32(b.dmin);
            const uint8_t* sc = b.scales;
            const uint32_t s0 = *reinterpret_cast<const uint32_t*>(sc + 0);
            const uint32_t s1 = *reinterpret_cast<const uint32_t*>(sc + 4);
            const uint32_t s2 = *reinterpret_cast<const uint32_t*>(sc + 8);
            const uint32_t d03 = s0 & 0x3F3F3F3Fu;
            const uint32_t m03 = s1 & 0x3F3F3F3Fu;
            const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
            const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
            *reinterpret_cast<uint32_t*>(&sm_sc[tid][0]) = d03;
            *reinterpret_cast<uint32_t*>(&sm_sc[tid][4]) = d47;
            *reinterpret_cast<uint32_t*>(&sm_mn[tid][0]) = m03;
            *reinterpret_cast<uint32_t*>(&sm_mn[tid][4]) = m47;
        }
        /* Overlap cp.async fetch of NEXT weight tile (kb + 1) with the 32 MMAs on cur! */
        if (kb + 1 < nb_k256 && ptrs_aligned) {
            issue_load_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        __syncthreads();

        /* 4 chunks of 64 weights (2 sub-blocks of 32 each: low & high nibbles) */
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int sb0 = 2 * c;
            const int sb1 = sb0 + 1;

            const BlockQ8_1& a0_lo = sm_a[row0_local][sb0];
            const BlockQ8_1& a1_lo = sm_a[row1_local][sb0];
            const uint32_t* a0_lo_u = reinterpret_cast<const uint32_t*>(a0_lo.qs);
            const uint32_t* a1_lo_u = reinterpret_cast<const uint32_t*>(a1_lo.qs);
            uint32_t fa0[4] = {
                a0_lo_u[tid_in_grp], a1_lo_u[tid_in_grp],
                a0_lo_u[tid_in_grp + 4], a1_lo_u[tid_in_grp + 4]
            };
            const float da0_lo = ult::f16_to_f32(a0_lo.d_f16);
            const float sa0_lo = ult::f16_to_f32(a0_lo.s_f16);
            const float da1_lo = ult::f16_to_f32(a1_lo.d_f16);
            const float sa1_lo = ult::f16_to_f32(a1_lo.s_f16);

            const BlockQ8_1& a0_hi = sm_a[row0_local][sb1];
            const BlockQ8_1& a1_hi = sm_a[row1_local][sb1];
            const uint32_t* a0_hi_u = reinterpret_cast<const uint32_t*>(a0_hi.qs);
            const uint32_t* a1_hi_u = reinterpret_cast<const uint32_t*>(a1_hi.qs);
            uint32_t fa1[4] = {
                a0_hi_u[tid_in_grp], a1_hi_u[tid_in_grp],
                a0_hi_u[tid_in_grp + 4], a1_hi_u[tid_in_grp + 4]
            };
            const float da0_hi = ult::f16_to_f32(a0_hi.d_f16);
            const float sa0_hi = ult::f16_to_f32(a0_hi.s_f16);
            const float da1_hi = ult::f16_to_f32(a1_hi.d_f16);
            const float sa1_hi = ult::f16_to_f32(a1_hi.s_f16);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base = warp_n * 32 + nt * 8;
                const int n_b_row     = n_tile_base + group_id;
                const uint32_t* qs_u  = reinterpret_cast<const uint32_t*>(sm_b[cur][n_b_row].qs + c * 32);
                const uint32_t raw0   = qs_u[tid_in_grp];
                const uint32_t raw1   = qs_u[tid_in_grp + 4];

                uint32_t fb_lo[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
                uint32_t fb_hi[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };

                int32_t d_lo[4], d_hi[4];
                safe_mma_m16n8k32_s8(d_lo, fa0, fb_lo, c_zero);
                safe_mma_m16n8k32_s8(d_hi, fa1, fb_hi, c_zero);

                const int col0 = n_tile_base + tid_in_grp * 2;
                const int col1 = col0 + 1;
                const float dw0  = sm_d[col0];
                const float mnw0 = sm_dmin[col0];
                const float dw1  = sm_d[col1];
                const float mnw1 = sm_dmin[col1];

                const float sc0_lo = static_cast<float>(sm_sc[col0][sb0]);
                const float sc1_lo = static_cast<float>(sm_sc[col1][sb0]);
                const float mn0_lo = static_cast<float>(sm_mn[col0][sb0]);
                const float mn1_lo = static_cast<float>(sm_mn[col1][sb0]);

                const float sc0_hi = static_cast<float>(sm_sc[col0][sb1]);
                const float sc1_hi = static_cast<float>(sm_sc[col1][sb1]);
                const float mn0_hi = static_cast<float>(sm_mn[col0][sb1]);
                const float mn1_hi = static_cast<float>(sm_mn[col1][sb1]);

                acc[nt][0] = fmaf(dw0, fmaf(sc0_lo * da0_lo, static_cast<float>(d_lo[0]),
                                            sc0_hi * da0_hi * static_cast<float>(d_hi[0])),
                                  fmaf(-mnw0, fmaf(mn0_lo, sa0_lo, mn0_hi * sa0_hi), acc[nt][0]));
                acc[nt][1] = fmaf(dw1, fmaf(sc1_lo * da0_lo, static_cast<float>(d_lo[1]),
                                            sc1_hi * da0_hi * static_cast<float>(d_hi[1])),
                                  fmaf(-mnw1, fmaf(mn1_lo, sa0_lo, mn1_hi * sa0_hi), acc[nt][1]));
                acc[nt][2] = fmaf(dw0, fmaf(sc0_lo * da1_lo, static_cast<float>(d_lo[2]),
                                            sc0_hi * da1_hi * static_cast<float>(d_hi[2])),
                                  fmaf(-mnw0, fmaf(mn0_lo, sa1_lo, mn0_hi * sa1_hi), acc[nt][2]));
                acc[nt][3] = fmaf(dw1, fmaf(sc1_lo * da1_lo, static_cast<float>(d_lo[3]),
                                            sc1_hi * da1_hi * static_cast<float>(d_hi[3])),
                                  fmaf(-mnw1, fmaf(mn1_lo, sa1_lo, mn1_hi * sa1_hi), acc[nt][3]));
            }
        }
        __syncthreads();
        if (kb + 1 < nb_k256 && !ptrs_aligned) {
            issue_load_b(nxt, kb + 1);
            __syncthreads();
        }
    }

    const int out_m0 = bm_base + row0_local;
    const int out_m1 = bm_base + row1_local;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int out_n0 = bn_base + warp_n * 32 + nt * 8 + tid_in_grp * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            const int64_t o0 = static_cast<int64_t>(out_m0) * N + out_n0;
            if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o0) & 3u) == 0u)) {
                const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][0])) |
                                    (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][1])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + o0) = pk;
            } else {
                if (out_n0 < N) out_bf16[o0] = ult::f32_to_bf16(acc[nt][0]);
                if (out_n1 < N) out_bf16[o0 + 1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            const int64_t o1 = static_cast<int64_t>(out_m1) * N + out_n0;
            if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o1) & 3u) == 0u)) {
                const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][2])) |
                                    (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][3])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + o1) = pk;
            } else {
                if (out_n0 < N) out_bf16[o1] = ult::f32_to_bf16(acc[nt][2]);
                if (out_n1 < N) out_bf16[o1 + 1] = ult::f32_to_bf16(acc[nt][3]);
            }
        }
    }
}

/* =========================================================================
 * Kernel 2: Direct-Quantized INT8 Tensor-Core Prefill GEMM (Q6_K_SoA x Q8_1)
 *   - Uses Ampere mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 matching
 *     Q6_K's exact 16-element signed int8 scale granularity!
 *   - Template BM in {32, 64}, BN = 64, BK = 256 (1 BlockQ6_K per K-step).
 *   - BM=64: SMEM = 18.0 + 8.0 + 4.0 + 1.0 + 0.125 = 31.1 KiB <= 48 KiB.
 * ========================================================================= */
template <int BM>
__global__ __launch_bounds__(BM * 4, 2)
void prefill_tc_q6k_soa_kernel(
    const BlockQ8_1* __restrict__ activations,
    const uint8_t*   __restrict__ weights_soa,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K,
    size_t                        row_stride
) {
    constexpr int BN       = 64;
    constexpr int NTHREADS = BM * 4;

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
    const int nb_k256 = K >> 8;

    __shared__ alignas(16) BlockQ8_1 sm_a[BM][8];
    __shared__ alignas(16) uint8_t   sm_ql[BN][128];
    __shared__ alignas(16) uint8_t   sm_qh[BN][64];
    __shared__ alignas(16) int8_t    sm_sc[BN][16];
    __shared__ float                 sm_d[BN];

    const bool a_aligned = ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u);

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;
    const int32_t c_zero[4] = {0, 0, 0, 0};

    constexpr int kAChunksPerRow = 18;
    const size_t qh_plane_off = static_cast<size_t>(nb_k256) * 128u;
    const size_t sc_plane_off = static_cast<size_t>(nb_k256) * 192u;
    const size_t d_plane_off  = static_cast<size_t>(nb_k256) * 208u;

    for (int kb = 0; kb < nb_k256; ++kb) {
        if (a_aligned) {
            constexpr int kTotalA = BM * kAChunksPerRow;
            for (int c = tid; c < kTotalA; c += NTHREADS) {
                const int r  = c / kAChunksPerRow;
                const int ch = c - r * kAChunksPerRow;
                const int gm = bm_base + r;
                uint8_t* dst = reinterpret_cast<uint8_t*>(sm_a[r]) + ch * 16;
                if (gm < M) {
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(
                        activations + static_cast<int64_t>(gm) * nb_k32 + static_cast<int64_t>(kb) * 8) + ch * 16;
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
            for (int idx = tid; idx < BM * 8; idx += NTHREADS) {
                const int r  = idx >> 3;
                const int sb = idx & 7;
                const int gm = bm_base + r;
                if (gm < M) {
                    sm_a[r][sb] = activations[static_cast<int64_t>(gm) * nb_k32 + static_cast<int64_t>(kb) * 8 + sb];
                } else {
                    sm_a[r][sb] = BlockQ8_1{};
                }
            }
        }

        /* Cooperative 16B cp.async for Q6_K_SoA ql (64x8), qh (64x4), sc (64x1) planes */
        for (int c = tid; c < BN * 8; c += NTHREADS) {
            const int r  = c >> 3;
            const int ch = c & 7;
            const int gn = bn_base + r;
            uint8_t* dst = sm_ql[r] + ch * 16;
            if (gn < N) {
                const uint8_t* src = weights_soa + static_cast<size_t>(gn) * row_stride + static_cast<size_t>(kb) * 128u + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int c = tid; c < BN * 4; c += NTHREADS) {
            const int r  = c >> 2;
            const int ch = c & 3;
            const int gn = bn_base + r;
            uint8_t* dst = sm_qh[r] + ch * 16;
            if (gn < N) {
                const uint8_t* src = weights_soa + static_cast<size_t>(gn) * row_stride + qh_plane_off + static_cast<size_t>(kb) * 64u + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BN) {
            const int gn = bn_base + tid;
            if (gn < N) {
                const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                const uint8_t* sc_src = row_p + sc_plane_off + static_cast<size_t>(kb) * 16u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(sm_sc[tid], sc_src);
#else
                *reinterpret_cast<uint4*>(sm_sc[tid]) = *reinterpret_cast<const uint4*>(sc_src);
#endif
                const uint16_t* d_src = reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb;
                sm_d[tid] = ult::f16_to_f32(__ldg(d_src));
            } else {
                *reinterpret_cast<uint4*>(sm_sc[tid]) = make_uint4(0u, 0u, 0u, 0u);
                sm_d[tid] = 0.0f;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
        ult::ptx::cp_async_wait_all();
#endif
        __syncthreads();

        /* 2 halves x 4 qgroups x 2 sub16 = 16 exact INT8 Tensor-Core m16n8k16 MMAs */
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int qgrp = 0; qgrp < 4; ++qgrp) {
                const int sb       = half * 4 + qgrp;
                const int ql_shift = (qgrp >= 2) ? 4 : 0;
                const int qh_shift = qgrp * 2;
                const int ql_base  = half * 64 + (qgrp & 1) * 32;
                const int qh_base  = half * 32;

                const BlockQ8_1& a0 = sm_a[row0_local][sb];
                const BlockQ8_1& a1 = sm_a[row1_local][sb];
                const float da0 = ult::f16_to_f32(a0.d_f16);
                const float da1 = ult::f16_to_f32(a1.d_f16);
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);

#pragma unroll
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    uint32_t fa[2] = {
                        a0_u[sub16 * 4 + tid_in_grp],
                        a1_u[sub16 * 4 + tid_in_grp]
                    };
                    const int sc_idx = half * 8 + qgrp * 2 + sub16;
                    const int bo     = sub16 * 16 + tid_in_grp * 4;

#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int n_tile_base = warp_n * 32 + nt * 8;
                        const int n_b_row     = n_tile_base + group_id;
                        const uint32_t ql_v = *reinterpret_cast<const uint32_t*>(sm_ql[n_b_row] + ql_base + bo);
                        const uint32_t qh_v = *reinterpret_cast<const uint32_t*>(sm_qh[n_b_row] + qh_base + bo);
                        const uint32_t q6_u = ((ql_v >> ql_shift) & 0x0F0F0F0Fu) |
                                              (((qh_v >> qh_shift) & 0x03030303u) << 4);
                        uint32_t fb[1] = { static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(q6_u)) };

                        int32_t d_i32[4];
                        safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);

                        const int col0 = n_tile_base + tid_in_grp * 2;
                        const int col1 = col0 + 1;
                        const float ws0 = sm_d[col0] * static_cast<float>(sm_sc[col0][sc_idx]);
                        const float ws1 = sm_d[col1] * static_cast<float>(sm_sc[col1][sc_idx]);

                        acc[nt][0] = fmaf(da0 * ws0, static_cast<float>(d_i32[0]), acc[nt][0]);
                        acc[nt][1] = fmaf(da0 * ws1, static_cast<float>(d_i32[1]), acc[nt][1]);
                        acc[nt][2] = fmaf(da1 * ws0, static_cast<float>(d_i32[2]), acc[nt][2]);
                        acc[nt][3] = fmaf(da1 * ws1, static_cast<float>(d_i32[3]), acc[nt][3]);
                    }
                }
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
            const int64_t o0 = static_cast<int64_t>(out_m0) * N + out_n0;
            if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o0) & 3u) == 0u)) {
                const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][0])) |
                                    (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][1])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + o0) = pk;
            } else {
                if (out_n0 < N) out_bf16[o0] = ult::f32_to_bf16(acc[nt][0]);
                if (out_n1 < N) out_bf16[o0 + 1] = ult::f32_to_bf16(acc[nt][1]);
            }
        }
        if (out_m1 < M) {
            const int64_t o1 = static_cast<int64_t>(out_m1) * N + out_n0;
            if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o1) & 3u) == 0u)) {
                const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][2])) |
                                    (static_cast<uint32_t>(ult::f32_to_bf16(acc[nt][3])) << 16);
                *reinterpret_cast<uint32_t*>(out_bf16 + o1) = pk;
            } else {
                if (out_n0 < N) out_bf16[o1] = ult::f32_to_bf16(acc[nt][2]);
                if (out_n1 < N) out_bf16[o1 + 1] = ult::f32_to_bf16(acc[nt][3]);
            }
        }
    }
}

inline ult_status_t err_to_status(cudaError_t err) {
    if (err == cudaSuccess) return ULT_OK;
    if (err == cudaErrorMemoryAllocation) return ULT_ERR_OOM;
    return ULT_ERR_CUDA;
}

inline bool is_ampere_or_newer() {
    static int cached_dev = -1;
    static bool cached_ok = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != cached_dev) {
        int major = 0;
        cached_ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (major >= 8);
        cached_dev = dev;
    }
    return cached_ok;
}

} /* namespace */

} /* namespace ult::quant::tc */

extern "C" {

ULT_API ult_status_t ult_prefill_tc_q4k(
    const BlockQ8_1* activations,
    const BlockQ4_K* weights,
    uint16_t*        out_bf16,
    int              M,
    int              N,
    int              K,
    void*            stream
) {
    if (!activations || !weights || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
    if (M <= 32) {
        const unsigned int gy = static_cast<unsigned int>((M + 31) / 32);
        ult::quant::tc::prefill_tc_q4k_kernel<32><<<dim3(gx, gy, 1u), 128, 0, st>>>(
            activations, weights, out_bf16, M, N, K);
    } else {
        const unsigned int gy = static_cast<unsigned int>((M + 63) / 64);
        ult::quant::tc::prefill_tc_q4k_kernel<64><<<dim3(gx, gy, 1u), 256, 0, st>>>(
            activations, weights, out_bf16, M, N, K);
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q6k_soa(
    const BlockQ8_1* activations,
    const uint8_t*   weights_soa,
    uint16_t*        out_bf16,
    int              M,
    int              N,
    int              K,
    void*            stream
) {
    if (!activations || !weights_soa || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(K);
    if (row_stride == 0) return ULT_ERR_INVALID_ARG;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
    if (M <= 32) {
        const unsigned int gy = static_cast<unsigned int>((M + 31) / 32);
        ult::quant::tc::prefill_tc_q6k_soa_kernel<32><<<dim3(gx, gy, 1u), 128, 0, st>>>(
            activations, weights_soa, out_bf16, M, N, K, row_stride);
    } else {
        const unsigned int gy = static_cast<unsigned int>((M + 63) / 64);
        ult::quant::tc::prefill_tc_q6k_soa_kernel<64><<<dim3(gx, gy, 1u), 256, 0, st>>>(
            activations, weights_soa, out_bf16, M, N, K, row_stride);
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

} /* extern "C" */
