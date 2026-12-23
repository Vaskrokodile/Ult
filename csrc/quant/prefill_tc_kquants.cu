#include "ult/quant/prefill_tc_kquants.cuh"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ult::quant::tc {

namespace {

/* Zero-bank-conflict padded activation row: 8 * 36 = 288 B -> +16 B = 304 B (76 words).
 * 76 % 32 == 12 -> group_id 0..7 hit all 32 distinct banks with 0 conflicts & 16B alignment. */
struct alignas(16) SmemARow {
    BlockQ8_1 blk[8];
    uint32_t  pad[4];
};
static_assert(sizeof(SmemARow) == 304u, "SmemARow must be 304 bytes (16B aligned, bank-free)");

__device__ __forceinline__ void swizzle_cta_2d(int gx, int gy, int& out_bx, int& out_by) {
    if (gy <= 1 || gx <= 8) {
        out_bx = static_cast<int>(blockIdx.x);
        out_by = static_cast<int>(blockIdx.y);
        return;
    }
    constexpr int kSwz = 8;
    const int lin        = static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x);
    const int group_size = kSwz * gy;
    const int gid        = lin / group_size;
    const int n0         = gid * kSwz;
    const int gw         = min(kSwz, gx - n0);
    const int in_g       = lin - gid * group_size;
    out_by = in_g / gw;
    out_bx = n0 + (in_g - out_by * gw);
}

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

template <int BM, bool Aligned16>
__device__ __forceinline__ void load_a_tile_q8(
    SmemARow*        sm_a,
    const BlockQ8_1* activations,
    int              bm_base,
    int              kb_idx,
    int              M,
    int              nb_k32,
    int              tid
) {
    constexpr int NTHREADS       = BM * 4;
    constexpr int kAChunksPerRow = 18; /* 8 * 36 B = 288 B = 18 * 16 B */
    if constexpr (Aligned16) {
        constexpr int kTotalA = BM * kAChunksPerRow;
        for (int c = tid; c < kTotalA; c += NTHREADS) {
            const int r  = c / kAChunksPerRow;
            const int ch = c - r * kAChunksPerRow;
            const int gm = bm_base + r;
            uint8_t* dst = reinterpret_cast<uint8_t*>(sm_a[r].blk) + ch * 16;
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
        /* 100% alignment-safe byte-strided fallback (BlockQ8_1 is packed align=1; avoids struct temp -> STACK:0). */
        constexpr int kARowBytes = 8 * static_cast<int>(sizeof(BlockQ8_1)); /* 288 B */
        constexpr int kATotalBytes = BM * kARowBytes;
        for (int idx = tid; idx < kATotalBytes; idx += NTHREADS) {
            const int r   = idx / kARowBytes;
            const int off = idx - r * kARowBytes;
            const int gm  = bm_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_a[r].blk) + off;
            if (gm < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(gm) * nb_k32 + static_cast<int64_t>(kb_idx) * 8) + off;
                *dst = *src;
            } else {
                *dst = 0u;
            }
        }
    }
}

template <int BM, bool Aligned16>
__device__ __forceinline__ void load_b_tile_q4k(
    BlockQ4_K*       sm_b_slot,
    const BlockQ4_K* weights,
    int              bn_base,
    int              kb_idx,
    int              N,
    int              nb_k256,
    int              tid
) {
    constexpr int BN             = 64;
    constexpr int NTHREADS       = BM * 4;
    constexpr int kBChunksPerRow = 9; /* 144 B = 9 * 16 B */
    if constexpr (Aligned16) {
        constexpr int kTotalB = BN * kBChunksPerRow;
        for (int c = tid; c < kTotalB; c += NTHREADS) {
            const int r  = c / kBChunksPerRow;
            const int ch = c - r * kBChunksPerRow;
            const int gn = bn_base + r;
            uint8_t* dst = reinterpret_cast<uint8_t*>(&sm_b_slot[r]) + ch * 16;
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
        /* 100% alignment-safe byte-strided fallback (BlockQ4_K is packed align=1; avoids 144B struct temp -> STACK:0). */
        constexpr int kBRowBytes   = static_cast<int>(sizeof(BlockQ4_K)); /* 144 B */
        constexpr int kBTotalBytes = BN * kBRowBytes;
        for (int idx = tid; idx < kBTotalBytes; idx += NTHREADS) {
            const int r   = idx / kBRowBytes;
            const int off = idx - r * kBRowBytes;
            const int gn  = bn_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(&sm_b_slot[r]) + off;
            if (gn < N) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    weights + static_cast<int64_t>(gn) * nb_k256 + kb_idx) + off;
                *dst = *src;
            } else {
                *dst = 0u;
            }
        }
    }
}

template <int BM>
__device__ __forceinline__ void prescale_q4k_tile(
    const BlockQ4_K* sm_b_cur,
    float            (&sm_wsc)[8][64],
    float            (&sm_wmn)[8][64],
    int              tid
) {
    /* Bank-free parallel prescale: every warp reads distinct r in [0..31] or [32..63]! */
    const int r = tid & 63;
    const BlockQ4_K& b = sm_b_cur[r];
    const float dw   = ult::f16_to_f32(b.d);
    const float nmnw = -ult::f16_to_f32(b.dmin);
    const uint8_t* sc = b.scales;
    const uint32_t s0 = *reinterpret_cast<const uint32_t*>(sc + 0);
    const uint32_t s1 = *reinterpret_cast<const uint32_t*>(sc + 4);
    const uint32_t s2 = *reinterpret_cast<const uint32_t*>(sc + 8);
    const uint32_t d03 = s0 & 0x3F3F3F3Fu;
    const uint32_t m03 = s1 & 0x3F3F3F3Fu;
    const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
    if constexpr (BM == 64) {
        const int j = tid >> 6; /* 0..3 across 256 threads */
        sm_wsc[j][r]     = dw   * static_cast<float>((d03 >> (j * 8)) & 0xFFu);
        sm_wmn[j][r]     = nmnw * static_cast<float>((m03 >> (j * 8)) & 0xFFu);
        sm_wsc[j + 4][r] = dw   * static_cast<float>((d47 >> (j * 8)) & 0xFFu);
        sm_wmn[j + 4][r] = nmnw * static_cast<float>((m47 >> (j * 8)) & 0xFFu);
    } else {
        const int half = tid >> 6; /* 0..1 across 128 threads */
        const int j0 = half * 2;
        const int j1 = j0 + 1;
        sm_wsc[j0][r]     = dw   * static_cast<float>((d03 >> (j0 * 8)) & 0xFFu);
        sm_wmn[j0][r]     = nmnw * static_cast<float>((m03 >> (j0 * 8)) & 0xFFu);
        sm_wsc[j0 + 4][r] = dw   * static_cast<float>((d47 >> (j0 * 8)) & 0xFFu);
        sm_wmn[j0 + 4][r] = nmnw * static_cast<float>((m47 >> (j0 * 8)) & 0xFFu);
        sm_wsc[j1][r]     = dw   * static_cast<float>((d03 >> (j1 * 8)) & 0xFFu);
        sm_wmn[j1][r]     = nmnw * static_cast<float>((m03 >> (j1 * 8)) & 0xFFu);
        sm_wsc[j1 + 4][r] = dw   * static_cast<float>((d47 >> (j1 * 8)) & 0xFFu);
        sm_wmn[j1 + 4][r] = nmnw * static_cast<float>((m47 >> (j1 * 8)) & 0xFFu);
    }
}

/* Sequential lo/hi inner compute for one Q4_K super-block tile (keeps regs <= 112, STACK:0). */
__device__ __forceinline__ void compute_q4k_tile_mma(
    const SmemARow*  sm_a,
    const BlockQ4_K* sm_b_cur,
    const float      (&sm_wsc)[8][64],
    const float      (&sm_wmn)[8][64],
    float            (&acc)[4][4],
    int              row0_local,
    int              row1_local,
    int              warp_n,
    int              group_id,
    int              tid_in_grp
) {
    const int32_t c_zero[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int sb0 = 2 * c;
        const int sb1 = sb0 + 1;

        const BlockQ8_1& a0_lo = sm_a[row0_local].blk[sb0];
        const BlockQ8_1& a1_lo = sm_a[row1_local].blk[sb0];
        const uint32_t* a0_lo_u = reinterpret_cast<const uint32_t*>(a0_lo.qs);
        const uint32_t* a1_lo_u = reinterpret_cast<const uint32_t*>(a1_lo.qs);
        const uint32_t fa0[4] = {
            a0_lo_u[tid_in_grp], a1_lo_u[tid_in_grp],
            a0_lo_u[tid_in_grp + 4], a1_lo_u[tid_in_grp + 4]
        };
        const __half2 ds0_lo = *reinterpret_cast<const __half2*>(&a0_lo.d_f16);
        const __half2 ds1_lo = *reinterpret_cast<const __half2*>(&a1_lo.d_f16);
        const float da0_lo = __low2float(ds0_lo);
        const float sa0_lo = __high2float(ds0_lo);
        const float da1_lo = __low2float(ds1_lo);
        const float sa1_lo = __high2float(ds1_lo);

        const BlockQ8_1& a0_hi = sm_a[row0_local].blk[sb1];
        const BlockQ8_1& a1_hi = sm_a[row1_local].blk[sb1];
        const uint32_t* a0_hi_u = reinterpret_cast<const uint32_t*>(a0_hi.qs);
        const uint32_t* a1_hi_u = reinterpret_cast<const uint32_t*>(a1_hi.qs);
        const uint32_t fa1[4] = {
            a0_hi_u[tid_in_grp], a1_hi_u[tid_in_grp],
            a0_hi_u[tid_in_grp + 4], a1_hi_u[tid_in_grp + 4]
        };
        const __half2 ds0_hi = *reinterpret_cast<const __half2*>(&a0_hi.d_f16);
        const __half2 ds1_hi = *reinterpret_cast<const __half2*>(&a1_hi.d_f16);
        const float da0_hi = __low2float(ds0_hi);
        const float sa0_hi = __high2float(ds0_hi);
        const float da1_hi = __low2float(ds1_hi);
        const float sa1_hi = __high2float(ds1_hi);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base = warp_n * 32 + nt * 8;
            const int n_b_row     = n_tile_base + group_id;
            const uint32_t* qs_u  = reinterpret_cast<const uint32_t*>(sm_b_cur[n_b_row].qs + c * 32);
            const uint32_t raw0   = qs_u[tid_in_grp];
            const uint32_t raw1   = qs_u[tid_in_grp + 4];
            const int col0        = n_tile_base + tid_in_grp * 2;

            {
                const uint32_t fb[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, fa0, fb, c_zero);
                const float2 wsc = *reinterpret_cast<const float2*>(&sm_wsc[sb0][col0]);
                const float2 wmn = *reinterpret_cast<const float2*>(&sm_wmn[sb0][col0]);
                acc[nt][0] = fmaf(wmn.x, sa0_lo, acc[nt][0]);
                acc[nt][1] = fmaf(wmn.y, sa0_lo, acc[nt][1]);
                acc[nt][2] = fmaf(wmn.x, sa1_lo, acc[nt][2]);
                acc[nt][3] = fmaf(wmn.y, sa1_lo, acc[nt][3]);
                acc[nt][0] = fmaf(wsc.x * da0_lo, static_cast<float>(d_i32[0]), acc[nt][0]);
                acc[nt][1] = fmaf(wsc.y * da0_lo, static_cast<float>(d_i32[1]), acc[nt][1]);
                acc[nt][2] = fmaf(wsc.x * da1_lo, static_cast<float>(d_i32[2]), acc[nt][2]);
                acc[nt][3] = fmaf(wsc.y * da1_lo, static_cast<float>(d_i32[3]), acc[nt][3]);
            }
            {
                const uint32_t fb[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };
                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, fa1, fb, c_zero);
                const float2 wsc = *reinterpret_cast<const float2*>(&sm_wsc[sb1][col0]);
                const float2 wmn = *reinterpret_cast<const float2*>(&sm_wmn[sb1][col0]);
                acc[nt][0] = fmaf(wmn.x, sa0_hi, acc[nt][0]);
                acc[nt][1] = fmaf(wmn.y, sa0_hi, acc[nt][1]);
                acc[nt][2] = fmaf(wmn.x, sa1_hi, acc[nt][2]);
                acc[nt][3] = fmaf(wmn.y, sa1_hi, acc[nt][3]);
                acc[nt][0] = fmaf(wsc.x * da0_hi, static_cast<float>(d_i32[0]), acc[nt][0]);
                acc[nt][1] = fmaf(wsc.y * da0_hi, static_cast<float>(d_i32[1]), acc[nt][1]);
                acc[nt][2] = fmaf(wsc.x * da1_hi, static_cast<float>(d_i32[2]), acc[nt][2]);
                acc[nt][3] = fmaf(wsc.y * da1_hi, static_cast<float>(d_i32[3]), acc[nt][3]);
            }
        }
    }
}

__device__ __forceinline__ void store_epilogue_bf16(
    const float (&acc)[4][4],
    uint16_t*   out_bf16,
    int         bm_base,
    int         bn_base,
    int         row0_local,
    int         row1_local,
    int         warp_n,
    int         tid_in_grp,
    int         M,
    int         N
) {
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
 * Kernel 1: Direct-Quantized INT8 Tensor-Core Prefill GEMM V2 (Q4_K x Q8_1)
 *   - BM=64: 256 threads (4x2 warps), SMEM = 19,456 + 18,432 + 4,096 = 41,984 B (41.0 KiB, 2 blk/SM)
 *   - BM=32: 128 threads (2x2 warps), SMEM =  9,728 + 18,432 + 4,096 = 32,256 B (31.5 KiB, 3 blk/SM)
 *   - 2-stage cp.async double-buffered weights + pre-scaled sm_wsc/sm_wmn + 304B bank-free sm_a
 *   - 2D L2 CTA swizzle (strip width 8 N-tiles, M-tiles inner)
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(BM * 4, (BM == 64) ? 2 : 3)
void prefill_tc_q4k_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BN = 64;
    int bx = 0, by = 0;
    swizzle_cta_2d(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base = by * BM;
    const int bn_base = bx * BN;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id >> 1;
    const int warp_n  = warp_id & 1;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32  = K >> 5;
    const int nb_k256 = K >> 8;

    __shared__ alignas(16) SmemARow  sm_a[BM];
    __shared__ alignas(16) BlockQ4_K sm_b[2][BN];
    __shared__ alignas(16) float     sm_wsc[8][BN];
    __shared__ alignas(16) float     sm_wmn[8][BN];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    if (nb_k256 > 0) {
        load_b_tile_q4k<BM, Aligned16>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Aligned16) ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        load_a_tile_q8<BM, Aligned16>(sm_a, activations, bm_base, kb, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Aligned16) {
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
        }
#endif
        __syncthreads();

        prescale_q4k_tile<BM>(sm_b[cur], sm_wsc, sm_wmn, tid);
        if constexpr (Aligned16) {
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<BM, true>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
        }
        __syncthreads();

        compute_q4k_tile_mma(sm_a, sm_b[cur], sm_wsc, sm_wmn, acc,
                             row0_local, row1_local, warp_n, group_id, tid_in_grp);
        __syncthreads();
        if constexpr (!Aligned16) {
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<BM, false>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
                __syncthreads();
            }
        }
    }
    store_epilogue_bf16(acc, out_bf16, bm_base, bn_base, row0_local, row1_local, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 2: Block-Partitioned Fused INT8 TC Q4_K QKV (+ optional Gate)
 *   - 0 extra SMEM / 0 extra regs over V2 Q4_K kernel (41.0 KiB, 2 blk/SM)
 *   - Folds small wgate CTAs into QKV grid and keeps activations L2-hot.
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(BM * 4, (BM == 64) ? 2 : 3)
void prefill_tc_q4k_qkv_gate_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const BlockQ4_K* __restrict__ wv_opt,
    const BlockQ4_K* __restrict__ wgate_opt,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v_opt,
    uint16_t*        __restrict__ out_gate_opt,
    int                           M,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           K,
    int                           tiles_q,
    int                           tiles_k,
    int                           tiles_v
) {
    constexpr int BN = 64;
    int bx = 0, by = 0;
    swizzle_cta_2d(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base = by * BM;

    const BlockQ4_K* weights  = wq;
    uint16_t*        out_bf16 = out_q;
    int              bn_base  = bx * BN;
    int              N        = dim_q;
    if (bx >= tiles_q) {
        const int r0 = bx - tiles_q;
        if (r0 < tiles_k) {
            weights = wk; out_bf16 = out_k; bn_base = r0 * BN; N = dim_kv;
        } else {
            const int r1 = r0 - tiles_k;
            if (wv_opt && r1 < tiles_v) {
                weights = wv_opt; out_bf16 = out_v_opt; bn_base = r1 * BN; N = dim_kv;
            } else {
                const int r2 = r1 - (wv_opt ? tiles_v : 0);
                if (!wgate_opt) return;
                weights = wgate_opt; out_bf16 = out_gate_opt; bn_base = r2 * BN; N = dim_gate;
            }
        }
    }

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 1;
    const int warp_n     = warp_id & 1;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    __shared__ alignas(16) SmemARow  sm_a[BM];
    __shared__ alignas(16) BlockQ4_K sm_b[2][BN];
    __shared__ alignas(16) float     sm_wsc[8][BN];
    __shared__ alignas(16) float     sm_wmn[8][BN];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    if (nb_k256 > 0) {
        load_b_tile_q4k<BM, Aligned16>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Aligned16) ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        load_a_tile_q8<BM, Aligned16>(sm_a, activations, bm_base, kb, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Aligned16) {
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
        }
#endif
        __syncthreads();

        prescale_q4k_tile<BM>(sm_b[cur], sm_wsc, sm_wmn, tid);
        if constexpr (Aligned16) {
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<BM, true>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
        }
        __syncthreads();

        compute_q4k_tile_mma(sm_a, sm_b[cur], sm_wsc, sm_wmn, acc,
                             row0_local, row1_local, warp_n, group_id, tid_in_grp);
        __syncthreads();
        if constexpr (!Aligned16) {
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<BM, false>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
                __syncthreads();
            }
        }
    }
    store_epilogue_bf16(acc, out_bf16, bm_base, bn_base, row0_local, row1_local, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 3: Fused INT8 TC Q4_K Gate + Up -> SiLU(Gate)*Up -> BlockQ8_1
 *   - BN = 64 aligns identically with 2 BlockQ8_1 blocks per row (64 = 2 * 32).
 *   - Ping-pongs sm_b[2][64] between w_gate and w_up sharing sm_a ONCE!
 *   - Zero-extra-SMEM union stages float[BM][65] epilogue inside dead sm_a.
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(BM * 4, (BM == 64) ? 2 : 3)
void prefill_tc_q4k_swiglu_q8_1_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    BlockQ8_1*       __restrict__ out_q8,
    int                           M,
    int                           I,
    int                           K
) {
    constexpr int BN       = 64;
    constexpr int NTHREADS = BM * 4;
    constexpr int NWARPS   = NTHREADS / 32;

    int bx = 0, by = 0;
    swizzle_cta_2d(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base    = by * BM;
    const int bn_base    = bx * BN;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 1;
    const int warp_n     = warp_id & 1;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    __shared__ union {
        alignas(16) SmemARow sm_a[BM];
        alignas(16) float    sm_out[BM][65];
    } smem_u;
    __shared__ alignas(16) BlockQ4_K sm_b[2][BN];
    __shared__ alignas(16) float     sm_wsc[8][BN];
    __shared__ alignas(16) float     sm_wmn[8][BN];

    float acc_g[4][4], acc_u[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc_g[nt][0] = 0.0f; acc_g[nt][1] = 0.0f; acc_g[nt][2] = 0.0f; acc_g[nt][3] = 0.0f;
        acc_u[nt][0] = 0.0f; acc_u[nt][1] = 0.0f; acc_u[nt][2] = 0.0f; acc_u[nt][3] = 0.0f;
    }
    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k<BM, true>(sm_b[0], w_gate, bn_base, 0, I, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        if constexpr (Aligned16) {
            load_a_tile_q8<BM, true>(smem_u.sm_a, activations, bm_base, kb, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            load_b_tile_q4k<BM, true>(sm_b[1], w_up, bn_base, kb, I, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>(); /* w_gate(kb) + A(kb) ready; w_up(kb) overlaps! */
#endif
            __syncthreads();

            prescale_q4k_tile<BM>(sm_b[0], sm_wsc, sm_wmn, tid);
            __syncthreads();
            compute_q4k_tile_mma(smem_u.sm_a, sm_b[0], sm_wsc, sm_wmn, acc_g,
                                 row0_local, row1_local, warp_n, group_id, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all(); /* w_up(kb) ready; sm_b[0] free! */
#endif
            __syncthreads();

            prescale_q4k_tile<BM>(sm_b[1], sm_wsc, sm_wmn, tid);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<BM, true>(sm_b[0], w_gate, bn_base, kb + 1, I, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();
            compute_q4k_tile_mma(smem_u.sm_a, sm_b[1], sm_wsc, sm_wmn, acc_u,
                                 row0_local, row1_local, warp_n, group_id, tid_in_grp);
            __syncthreads();
        } else {
            load_a_tile_q8<BM, false>(smem_u.sm_a, activations, bm_base, kb, M, nb_k32, tid);
            load_b_tile_q4k<BM, false>(sm_b[0], w_gate, bn_base, kb, I, nb_k256, tid);
            load_b_tile_q4k<BM, false>(sm_b[1], w_up,   bn_base, kb, I, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile<BM>(sm_b[0], sm_wsc, sm_wmn, tid);
            __syncthreads();
            compute_q4k_tile_mma(smem_u.sm_a, sm_b[0], sm_wsc, sm_wmn, acc_g,
                                 row0_local, row1_local, warp_n, group_id, tid_in_grp);
            __syncthreads();
            prescale_q4k_tile<BM>(sm_b[1], sm_wsc, sm_wmn, tid);
            __syncthreads();
            compute_q4k_tile_mma(smem_u.sm_a, sm_b[1], sm_wsc, sm_wmn, acc_u,
                                 row0_local, row1_local, warp_n, group_id, tid_in_grp);
            __syncthreads();
        }
    }

    /* Zero-extra-SMEM union epilogue: BF16-parity SiLU*Mul -> sm_out -> warp_quantize_q8_1. */
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col0 = warp_n * 32 + nt * 8 + tid_in_grp * 2;
        const int col1 = col0 + 1;
        const float g0 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_g[nt][0])));
        const float u0 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_u[nt][0])));
        const float g1 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_g[nt][1])));
        const float u1 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_u[nt][1])));
        const float g2 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_g[nt][2])));
        const float u2 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_u[nt][2])));
        const float g3 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_g[nt][3])));
        const float u3 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(acc_u[nt][3])));
        smem_u.sm_out[row0_local][col0] = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g0) * u0));
        smem_u.sm_out[row0_local][col1] = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g1) * u1));
        smem_u.sm_out[row1_local][col0] = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g2) * u2));
        smem_u.sm_out[row1_local][col1] = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g3) * u3));
    }
    __syncthreads();

    const int n_q8_i   = I >> 5;
    const int q8_base  = bn_base >> 5;
    const bool has_sb0 = (bn_base + 32 <= I);
    const bool has_sb1 = (bn_base + 64 <= I);
    for (int r = warp_id; r < BM; r += NWARPS) {
        const int gm = bm_base + r;
        if (gm < M) {
            BlockQ8_1* dst_row = out_q8 + static_cast<int64_t>(gm) * n_q8_i + q8_base;
            if (has_sb0) ult::quant::warp_quantize_q8_1(smem_u.sm_out[r][lane],      lane, dst_row + 0);
            if (has_sb1) ult::quant::warp_quantize_q8_1(smem_u.sm_out[r][lane + 32], lane, dst_row + 1);
        }
    }
}

/* =========================================================================
 * Kernel 4: Direct-Quantized INT8 TC Prefill GEMM V2 (Q6_K_SoA x Q8_1)
 *   - 2-stage cp.async double-buffered XOR-swizzled sm_ql & packed-pair sm_qh
 *   - Zero bank conflicts, zero extra SMEM bytes (48,128 B = 47.0 KiB, 2 blk/SM)
 *   - Pre-scaled sm_wsc[16][64] computed once per kb_idx
 * ========================================================================= */
template <int BM, bool Aligned16>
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

    int bx = 0, by = 0;
    swizzle_cta_2d(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base    = by * BM;
    const int bn_base    = bx * BN;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 1;
    const int warp_n     = warp_id & 1;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    __shared__ alignas(16) SmemARow sm_a[BM];
    __shared__ alignas(16) uint8_t  sm_ql[2][BN][128];
    __shared__ alignas(16) uint8_t  sm_qh[2][BN / 2][128];
    __shared__ alignas(16) float    sm_wsc[16][BN];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    const int row0_local = warp_m * 16 + group_id;
    const int row1_local = row0_local + 8;
    const int32_t c_zero[4] = {0, 0, 0, 0};

    const size_t qh_plane_off = static_cast<size_t>(nb_k256) * 128u;
    const size_t sc_plane_off = static_cast<size_t>(nb_k256) * 192u;
    const size_t d_plane_off  = static_cast<size_t>(nb_k256) * 208u;

    auto issue_load_q6_b = [&](int buf_idx, int kb_idx) {
        for (int c = tid; c < BN * 8; c += NTHREADS) {
            const int r       = c >> 3;
            const int ch      = c & 7;
            const int ch_swiz = ch ^ (r & 7);
            const int gn      = bn_base + r;
            uint8_t* dst      = sm_ql[buf_idx][r] + ch_swiz * 16;
            if (gn < N) {
                const uint8_t* src = weights_soa + static_cast<size_t>(gn) * row_stride +
                                     static_cast<size_t>(kb_idx) * 128u + ch * 16;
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
            const int r       = c >> 2;
            const int ch      = c & 3;
            const int p       = r >> 1;
            const int c8_swiz = (((r & 1) << 2) | ch) ^ (p & 3);
            const int gn      = bn_base + r;
            uint8_t* dst      = sm_qh[buf_idx][p] + c8_swiz * 16;
            if (gn < N) {
                const uint8_t* src = weights_soa + static_cast<size_t>(gn) * row_stride +
                                     qh_plane_off + static_cast<size_t>(kb_idx) * 64u + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (nb_k256 > 0) {
        issue_load_q6_b(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        load_a_tile_q8<BM, Aligned16>(sm_a, activations, bm_base, kb, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
        ult::ptx::cp_async_wait_all();
#endif
        __syncthreads();

        /* Bank-free parallel Q6_K scale staging across all NTHREADS (4x/2x more parallelism!). */
        {
            const int r  = tid & 63;
            const int g  = tid >> 6;
            const int gn = bn_base + r;
            if constexpr (BM == 64) {
                const int s0 = g * 4;
                if (gn < N) {
                    const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                    const uint32_t sc_u = __ldg(reinterpret_cast<const uint32_t*>(row_p + sc_plane_off + static_cast<size_t>(kb) * 16u + s0));
                    const float d_val   = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb));
                    const int8_t* sb    = reinterpret_cast<const int8_t*>(&sc_u);
#pragma unroll
                    for (int s = 0; s < 4; ++s) sm_wsc[s0 + s][r] = d_val * static_cast<float>(sb[s]);
                } else {
#pragma unroll
                    for (int s = 0; s < 4; ++s) sm_wsc[s0 + s][r] = 0.0f;
                }
            } else {
                const int s0 = g * 8;
                if (gn < N) {
                    const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                    const uint2 sc_u2 = __ldg(reinterpret_cast<const uint2*>(row_p + sc_plane_off + static_cast<size_t>(kb) * 16u + s0));
                    const float d_val = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb));
                    const int8_t* sb  = reinterpret_cast<const int8_t*>(&sc_u2);
#pragma unroll
                    for (int s = 0; s < 8; ++s) sm_wsc[s0 + s][r] = d_val * static_cast<float>(sb[s]);
                } else {
#pragma unroll
                    for (int s = 0; s < 8; ++s) sm_wsc[s0 + s][r] = 0.0f;
                }
            }
        }
        if (kb + 1 < nb_k256) {
            issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        __syncthreads();

#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
#pragma unroll 1
            for (int qgrp = 0; qgrp < 4; ++qgrp) {
                const int sb       = half * 4 + qgrp;
                const int ql_shift = (qgrp >= 2) ? 4 : 0;
                const int qh_shift = qgrp * 2;
                const int ql_base  = half * 64 + (qgrp & 1) * 32;
                const int qh_base  = half * 32;

                const BlockQ8_1& a0 = sm_a[row0_local].blk[sb];
                const BlockQ8_1& a1 = sm_a[row1_local].blk[sb];
                const float da0 = __low2float(*reinterpret_cast<const __half2*>(&a0.d_f16));
                const float da1 = __low2float(*reinterpret_cast<const __half2*>(&a1.d_f16));
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);

#pragma unroll
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    const uint32_t fa[2] = {
                        a0_u[sub16 * 4 + tid_in_grp],
                        a1_u[sub16 * 4 + tid_in_grp]
                    };
                    const int sc_idx  = half * 8 + qgrp * 2 + sub16;
                    const int bo      = sub16 * 16 + tid_in_grp * 4;
                    const int ql_off  = ql_base + bo;
                    const int ql_ch   = ql_off >> 4;
                    const int ql_in16 = ql_off & 15;
                    const int qh_off  = qh_base + bo;
                    const int qh_ch   = qh_off >> 4;
                    const int qh_in16 = qh_off & 15;

#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int n_tile_base = warp_n * 32 + nt * 8;
                        const int n_b_row     = n_tile_base + group_id;
                        const int ql_swiz     = ql_ch ^ (n_b_row & 7);
                        const int p           = n_b_row >> 1;
                        const int qh_swiz     = (((n_b_row & 1) << 2) | qh_ch) ^ (p & 3);
                        const uint32_t ql_v   = *reinterpret_cast<const uint32_t*>(sm_ql[cur][n_b_row] + (ql_swiz << 4) + ql_in16);
                        const uint32_t qh_v   = *reinterpret_cast<const uint32_t*>(sm_qh[cur][p]       + (qh_swiz << 4) + qh_in16);
                        const uint32_t q6_u   = ((ql_v >> ql_shift) & 0x0F0F0F0Fu) |
                                                (((qh_v >> qh_shift) & 0x03030303u) << 4);
                        const uint32_t fb[1]  = { static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(q6_u)) };

                        int32_t d_i32[4];
                        safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);

                        const int col0   = n_tile_base + tid_in_grp * 2;
                        const float2 wsc = *reinterpret_cast<const float2*>(&sm_wsc[sc_idx][col0]);
                        acc[nt][0] = fmaf(da0 * wsc.x, static_cast<float>(d_i32[0]), acc[nt][0]);
                        acc[nt][1] = fmaf(da0 * wsc.y, static_cast<float>(d_i32[1]), acc[nt][1]);
                        acc[nt][2] = fmaf(da1 * wsc.x, static_cast<float>(d_i32[2]), acc[nt][2]);
                        acc[nt][3] = fmaf(da1 * wsc.y, static_cast<float>(d_i32[3]), acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    store_epilogue_bf16(acc, out_bf16, bm_base, bn_base, row0_local, row1_local, warp_n, tid_in_grp, M, N);
}

inline ult_status_t err_to_status(cudaError_t err) {
    if (err == cudaSuccess) return ULT_OK;
    if (err == cudaErrorMemoryAllocation) return ULT_ERR_OOM;
    return ULT_ERR_CUDA;
}

inline bool is_ampere_or_newer() {
    thread_local int  cached_dev = -1;
    thread_local bool cached_ok  = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != cached_dev) {
        int major = 0;
        cached_ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (major >= 8);
        cached_dev = dev;
    }
    return cached_ok;
}

inline bool grid_y_valid(int64_t gy) {
    return gy > 0 && gy <= 65535;
}

inline int64_t ceil_div_i64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline bool use_bm32(int M, int64_t N) {
    if (M <= 32) return true;
    const int64_t tiles64 = ceil_div_i64(N, 64) * ceil_div_i64(static_cast<int64_t>(M), 64);
    return tiles64 <= 72;
}

/* Unlock 100 KiB SMEM carveout on sm_86 so 41-48 KiB TC CTAs hit 2-3 CTAs/SM! */
template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once_tc(KernelFn fn) {
    thread_local int cached_dev = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (dev != cached_dev) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
        cached_dev = dev;
    }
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
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(activations) | reinterpret_cast<uintptr_t>(weights)) & 15u) == 0u);
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 64);
    const unsigned int gx = static_cast<unsigned int>(gx64);
    if (ult::quant::tc::use_bm32(M, N)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<1>(ult::quant::tc::prefill_tc_q4k_kernel<32, true>);
            ult::quant::tc::prefill_tc_q4k_kernel<32, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<2>(ult::quant::tc::prefill_tc_q4k_kernel<32, false>);
            ult::quant::tc::prefill_tc_q4k_kernel<32, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights, out_bf16, M, N, K);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<3>(ult::quant::tc::prefill_tc_q4k_kernel<64, true>);
            ult::quant::tc::prefill_tc_q4k_kernel<64, true><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<4>(ult::quant::tc::prefill_tc_q4k_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_kernel<64, false><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, weights, out_bf16, M, N, K);
        }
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
    const bool a_aligned16 = ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u);
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 64);
    const unsigned int gx = static_cast<unsigned int>(gx64);
    if (ult::quant::tc::use_bm32(M, N)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (a_aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<5>(ult::quant::tc::prefill_tc_q6k_soa_kernel<32, true>);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<32, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<6>(ult::quant::tc::prefill_tc_q6k_soa_kernel<32, false>);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<32, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (a_aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<7>(ult::quant::tc::prefill_tc_q6k_soa_kernel<64, true>);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, true><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<8>(ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false>);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q4k_swiglu_q8_1(
    const BlockQ8_1* activations,
    const BlockQ4_K* w_gate,
    const BlockQ4_K* w_up,
    BlockQ8_1*       out_q8,
    int              M,
    int              I,
    int              K,
    void*            stream
) {
    if (!activations || !w_gate || !w_up || !out_q8) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || I <= 0 || (I & 31) != 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(activations) |
                              reinterpret_cast<uintptr_t>(w_gate) |
                              reinterpret_cast<uintptr_t>(w_up)) & 15u) == 0u);
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(I), 64);
    const unsigned int gx = static_cast<unsigned int>(gx64);
    if (ult::quant::tc::use_bm32(M, I)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<9>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, true>);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<10>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, false>);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<11>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, true>);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, true><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<12>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false><<<dim3(gx, gy, 1u), 256, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q4k_qkv_gate(
    const BlockQ8_1* activations,
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const BlockQ4_K* wv_opt,
    const BlockQ4_K* wgate_opt,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v_opt,
    uint16_t*        out_gate_opt,
    int              M,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    void*            stream
) {
    if (!activations || !wq || !wk || !out_q || !out_k) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || dim_q <= 0 || dim_kv <= 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (wv_opt && !out_v_opt) return ULT_ERR_INVALID_ARG;
    if (wgate_opt && (!out_gate_opt || dim_gate <= 0)) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const int64_t tq64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_q), 64);
    const int64_t tk64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 64);
    const int64_t tv64 = wv_opt ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 64) : 0;
    const int64_t tg64 = wgate_opt ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_gate), 64) : 0;
    const int64_t total_tiles64 = tq64 + tk64 + tv64 + tg64;
    if (total_tiles64 <= 0 || total_tiles64 > 0x7fffffffLL) return ULT_ERR_INVALID_ARG;
    const int tiles_q = static_cast<int>(tq64);
    const int tiles_k = static_cast<int>(tk64);
    const int tiles_v = static_cast<int>(tv64);
    const unsigned int total_tiles = static_cast<unsigned int>(total_tiles64);

    const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(activations) |
                             reinterpret_cast<uintptr_t>(wq) |
                             reinterpret_cast<uintptr_t>(wk) |
                             reinterpret_cast<uintptr_t>(wv_opt) |
                             reinterpret_cast<uintptr_t>(wgate_opt);
    const bool aligned16 = ((ptr_or & 15u) == 0u);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int64_t total_n = total_tiles64 * 64;
    if (ult::quant::tc::use_bm32(M, total_n)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<13>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, true>);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, true><<<dim3(total_tiles, gy, 1u), 128, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<14>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, false>);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, false><<<dim3(total_tiles, gy, 1u), 128, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<15>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, true>);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, true><<<dim3(total_tiles, gy, 1u), 256, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<16>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false><<<dim3(total_tiles, gy, 1u), 256, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

} /* extern "C" */
