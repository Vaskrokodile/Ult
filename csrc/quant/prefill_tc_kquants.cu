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

/* Wave 17 (Prefill V3): Zero-padding K=128 half-super-block activation row.
 * 4 * 36 = 144 B = 36 words -> 144 % 16 == 0 and 36 % 32 == 4 -> 0 bank conflicts
 * across group_id 0..7 & tid_in_grp 0..3 with ZERO padding bytes!
 * 2-stage sm_a[2][64] = 18,432 B (SHRINKS 1,024 B vs V2's 19,456 B single stage!). */
struct alignas(16) SmemAHalfRow {
    BlockQ8_1 blk[4];
};
static_assert(sizeof(SmemAHalfRow) == 144u, "SmemAHalfRow must be 144 bytes (16B aligned, bank-free, 0 padding)");

template <int kSwz = 8>
__device__ __forceinline__ void swizzle_lin_2d(int lin, int gx, int gy, int& out_bx, int& out_by) {
    if (gy <= 1 || gx <= kSwz) {
        out_by = lin / gx;
        out_bx = lin - out_by * gx;
        return;
    }
    const int group_size = kSwz * gy;
    const int gid        = lin / group_size;
    const int n0         = gid * kSwz;
    const int gw         = min(kSwz, gx - n0);
    const int in_g       = lin - gid * group_size;
    const int row_in_g   = in_g / gw;
    out_bx = n0 + (in_g - row_in_g * gw);
    out_by = (gid & 1) ? (gy - 1 - row_in_g) : row_in_g;
}

template <int kSwz = 8>
__device__ __forceinline__ void swizzle_cta_2d(int gx, int gy, int& out_bx, int& out_by) {
    swizzle_lin_2d<kSwz>(static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x),
                         gx, gy, out_bx, out_by);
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

__device__ __forceinline__ void safe_mma_m16n8k8_f16(
    float (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::mma_m16n8k8_f16(d, a, b, c);
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

/* Load one K=128 half (4 BlockQ8_1 = 144 B/row) with L1-cached cp.async.ca.L2::256B.
 * Wave 34: Div9-free precomputed (r0, ch0) + CTA-uniform full_rows fast path. */
template <int BM, bool Aligned16, int NTHREADS = 128, bool UseStepU32 = true>
__device__ __forceinline__ void load_a_half_q8_pre(
    SmemAHalfRow*    sm_a_slot,
    const BlockQ8_1* activations,
    int              bm_base,
    int              kb_idx,
    int              half_idx,
    int              M,
    int              nb_k32,
    int              tid,
    int              r0,
    int              ch0,
    bool             full_rows
) {
    constexpr int kAChunksPerRow = 9; /* 4 * 36 B = 144 B = 9 * 16 B */
    const int sb_off             = kb_idx * 8 + half_idx * 4;
    if constexpr (Aligned16) {
        constexpr int kTotalA    = BM * kAChunksPerRow;
        constexpr int kFullIters = kTotalA / NTHREADS;
        constexpr int kRem       = kTotalA - kFullIters * NTHREADS;
        constexpr int kRStep     = NTHREADS / kAChunksPerRow;
        constexpr int kChStep    = NTHREADS % kAChunksPerRow;
        uint8_t* dst_base        = reinterpret_cast<uint8_t*>(sm_a_slot) + tid * 16;
        const int64_t row_stride_b = static_cast<int64_t>(nb_k32) * static_cast<int64_t>(sizeof(BlockQ8_1));
        const uint8_t* src_base  = reinterpret_cast<const uint8_t*>(
            activations + static_cast<int64_t>(bm_base) * nb_k32 + sb_off);
        if (full_rows) {
            if constexpr (UseStepU32) {
                const uint32_t row_stride_u32 = static_cast<uint32_t>(nb_k32) * static_cast<uint32_t>(sizeof(BlockQ8_1));
                const uint32_t step_nw = static_cast<uint32_t>(kRStep) * row_stride_u32 + static_cast<uint32_t>(kChStep * 16);
                const uint32_t step_w  = static_cast<uint32_t>(kRStep + 1) * row_stride_u32 - static_cast<uint32_t>((kAChunksPerRow - kChStep) * 16);
                uint32_t off = static_cast<uint32_t>(r0) * row_stride_u32 + static_cast<uint32_t>(ch0 * 16);
                int ch = ch0;
#pragma unroll
                for (int s = 0; s < kFullIters; ++s) {
                    uint8_t* dst       = dst_base + (s * NTHREADS) * 16;
                    const uint8_t* src = src_base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    ch += kChStep;
                    if (ch >= kAChunksPerRow) { ch -= kAChunksPerRow; off += step_w; }
                    else                      { off += step_nw; }
                }
                if constexpr (kRem > 0) {
                    if (tid < kRem) {
                        uint8_t* dst       = dst_base + (kFullIters * NTHREADS) * 16;
                        const uint8_t* src = src_base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    }
                }
            } else {
                int r = r0, ch = ch0;
#pragma unroll
                for (int s = 0; s < kFullIters; ++s) {
                    uint8_t* dst       = dst_base + (s * NTHREADS) * 16;
                    const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    ch += kChStep;
                    if (ch >= kAChunksPerRow) { ch -= kAChunksPerRow; r += kRStep + 1; }
                    else                      { r += kRStep; }
                }
                if constexpr (kRem > 0) {
                    if (tid < kRem) {
                        uint8_t* dst       = dst_base + (kFullIters * NTHREADS) * 16;
                        const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    }
                }
            }
        } else {
            int r = r0, ch = ch0;
#pragma unroll 1
            for (int s = 0; s < kFullIters + ((kRem > 0) ? 1 : 0); ++s) {
                if (s < kFullIters || tid < kRem) {
                    const int gm = bm_base + r;
                    uint8_t* dst = dst_base + (s * NTHREADS) * 16;
                    if (gm < M) {
                        const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    ch += kChStep;
                    if (ch >= kAChunksPerRow) { ch -= kAChunksPerRow; r += kRStep + 1; }
                    else                      { r += kRStep; }
                }
            }
        }
    } else {
        constexpr int kARowBytes   = 4 * static_cast<int>(sizeof(BlockQ8_1)); /* 144 B */
        constexpr int kATotalBytes = BM * kARowBytes;
        for (int idx = tid; idx < kATotalBytes; idx += NTHREADS) {
            const int r   = idx / kARowBytes;
            const int off = idx - r * kARowBytes;
            const int gm  = bm_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_a_slot[r].blk) + off;
            if (gm < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(gm) * nb_k32 + sb_off) + off;
                *dst = *src;
            } else {
                *dst = 0u;
            }
        }
    }
}

template <int BM, bool Aligned16, int NTHREADS = 128>
__device__ __forceinline__ void load_a_half_q8(
    SmemAHalfRow*    sm_a_slot,
    const BlockQ8_1* activations,
    int              bm_base,
    int              kb_idx,
    int              half_idx,
    int              M,
    int              nb_k32,
    int              tid
) {
    constexpr int kAChunksPerRow = 9; /* 4 * 36 B = 144 B = 9 * 16 B */
    const int sb_off             = kb_idx * 8 + half_idx * 4;
    if constexpr (Aligned16) {
        constexpr int kTotalA = BM * kAChunksPerRow;
        for (int c = tid; c < kTotalA; c += NTHREADS) {
            const int r  = c / kAChunksPerRow;
            const int ch = c - r * kAChunksPerRow;
            const int gm = bm_base + r;
            uint8_t* dst = reinterpret_cast<uint8_t*>(sm_a_slot[r].blk) + ch * 16;
            if (gm < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(gm) * nb_k32 + sb_off) + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_ca_16_l2_256(dst, src);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        constexpr int kARowBytes   = 4 * static_cast<int>(sizeof(BlockQ8_1)); /* 144 B */
        constexpr int kATotalBytes = BM * kARowBytes;
        for (int idx = tid; idx < kATotalBytes; idx += NTHREADS) {
            const int r   = idx / kARowBytes;
            const int off = idx - r * kARowBytes;
            const int gm  = bm_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_a_slot[r].blk) + off;
            if (gm < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(gm) * nb_k32 + sb_off) + off;
                *dst = *src;
            } else {
                *dst = 0u;
            }
        }
    }
}

template <bool Aligned16, int BN = 64, int NTHREADS = 128, bool UseStepU32 = true>
__device__ __forceinline__ void load_b_tile_q4k_pre(
    BlockQ4_K*       sm_b_slot,
    const BlockQ4_K* weights,
    int              bn_base,
    int              kb_idx,
    int              N,
    int              nb_k256,
    int              tid,
    int              r0,
    int              ch0,
    bool             full_rows
) {
    constexpr int kBChunksPerRow = 9; /* 144 B = 9 * 16 B */
    if constexpr (Aligned16) {
        constexpr int kTotalB    = BN * kBChunksPerRow;
        constexpr int kFullIters = kTotalB / NTHREADS;
        constexpr int kRem       = kTotalB - kFullIters * NTHREADS;
        constexpr int kRStep     = NTHREADS / kBChunksPerRow;
        constexpr int kChStep    = NTHREADS % kBChunksPerRow;
        uint8_t* dst_base        = reinterpret_cast<uint8_t*>(sm_b_slot) + tid * 16;
        const int64_t row_stride_b = static_cast<int64_t>(nb_k256) * static_cast<int64_t>(sizeof(BlockQ4_K));
        const uint8_t* src_base  = reinterpret_cast<const uint8_t*>(
            weights + static_cast<int64_t>(bn_base) * nb_k256 + kb_idx);
        if (full_rows) {
            if constexpr (UseStepU32) {
                const uint32_t row_stride_u32 = static_cast<uint32_t>(nb_k256) * static_cast<uint32_t>(sizeof(BlockQ4_K));
                const uint32_t step_nw = static_cast<uint32_t>(kRStep) * row_stride_u32 + static_cast<uint32_t>(kChStep * 16);
                const uint32_t step_w  = static_cast<uint32_t>(kRStep + 1) * row_stride_u32 - static_cast<uint32_t>((kBChunksPerRow - kChStep) * 16);
                uint32_t off = static_cast<uint32_t>(r0) * row_stride_u32 + static_cast<uint32_t>(ch0 * 16);
                int ch = ch0;
#pragma unroll
                for (int s = 0; s < kFullIters; ++s) {
                    uint8_t* dst       = dst_base + (s * NTHREADS) * 16;
                    const uint8_t* src = src_base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    ch += kChStep;
                    if (ch >= kBChunksPerRow) { ch -= kBChunksPerRow; off += step_w; }
                    else                      { off += step_nw; }
                }
                if constexpr (kRem > 0) {
                    if (tid < kRem) {
                        uint8_t* dst       = dst_base + (kFullIters * NTHREADS) * 16;
                        const uint8_t* src = src_base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    }
                }
            } else {
                int r = r0, ch = ch0;
#pragma unroll
                for (int s = 0; s < kFullIters; ++s) {
                    uint8_t* dst       = dst_base + (s * NTHREADS) * 16;
                    const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    ch += kChStep;
                    if (ch >= kBChunksPerRow) { ch -= kBChunksPerRow; r += kRStep + 1; }
                    else                      { r += kRStep; }
                }
                if constexpr (kRem > 0) {
                    if (tid < kRem) {
                        uint8_t* dst       = dst_base + (kFullIters * NTHREADS) * 16;
                        const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    }
                }
            }
        } else {
            int r = r0, ch = ch0;
#pragma unroll 1
            for (int s = 0; s < kFullIters + ((kRem > 0) ? 1 : 0); ++s) {
                if (s < kFullIters || tid < kRem) {
                    const int gn = bn_base + r;
                    uint8_t* dst = dst_base + (s * NTHREADS) * 16;
                    if (gn < N) {
                        const uint8_t* src = src_base + static_cast<int64_t>(r) * row_stride_b + ch * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src);
#else
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    ch += kChStep;
                    if (ch >= kBChunksPerRow) { ch -= kBChunksPerRow; r += kRStep + 1; }
                    else                      { r += kRStep; }
                }
            }
        }
    } else {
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

template <bool Aligned16, int BN = 64, int NTHREADS = 128>
__device__ __forceinline__ void load_b_tile_q4k(
    BlockQ4_K*       sm_b_slot,
    const BlockQ4_K* weights,
    int              bn_base,
    int              kb_idx,
    int              N,
    int              nb_k256,
    int              tid
) {
    const int r0  = tid / 9;
    const int ch0 = tid - r0 * 9;
    load_b_tile_q4k_pre<Aligned16, BN, NTHREADS>(
        sm_b_slot, weights, bn_base, kb_idx, N, nb_k256, tid, r0, ch0, (bn_base + BN <= N));
}

/* Wave 30 (Prefill V8): Exact integer-m HMMA.1688.F32 bias fold prescale.
 * Packs {wsc_even, wsc_odd} into float2 sm_ws, converts 6-bit integer m in [0..63]
 * to 0-ULP exact IEEE FP16 half2 via 0x6400 magic into sm_m_h2, and stores -dmin
 * in FP32 in sm_ndmin (zero FP16 underflow!). Always runs on 128 threads (BN=64). */
__device__ __forceinline__ void prescale_q4k_tile_f2_hmma(
    const BlockQ4_K* sm_b_cur,
    float2           (&sm_ws)[8][32],
    uint32_t         (&sm_m_h2)[64][4],
    float2           (&sm_ndmin)[32],
    int              tid
) {
    const int r    = tid & 63;
    const int half = tid >> 6;
    const uint4 hdr    = *reinterpret_cast<const uint4*>(&sm_b_cur[r]);
    const float dw     = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float nmnw   = -ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0  = hdr.y;
    const uint32_t s1  = hdr.z;
    const uint32_t s2  = hdr.w;
    const uint32_t d03 = s0 & 0x3F3F3F3Fu;
    const uint32_t m03 = s1 & 0x3F3F3F3Fu;
    const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = half * 2 + k;
        /* Wave 51C: 0-ULP exact 0x4B000000 magic byte_perm replaces XU-pipe I2F for u8 in [0..255]. */
        const float sc_lo     = dw * (__uint_as_float(__byte_perm(d03, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f);
        const float sc_lo_odd = __shfl_down_sync(0xffffffffu, sc_lo, 1);
        if ((r & 1) == 0) {
            sm_ws[j][r >> 1] = make_float2(sc_lo, sc_lo_odd);
        }
        const float sc_hi     = dw * (__uint_as_float(__byte_perm(d47, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f);
        const float sc_hi_odd = __shfl_down_sync(0xffffffffu, sc_hi, 1);
        if ((r & 1) == 0) {
            sm_ws[j + 4][r >> 1] = make_float2(sc_hi, sc_hi_odd);
        }
    }

    constexpr uint32_t kFp16Magic1024 = 0x64006400u;
    const __half2 h1024 = *reinterpret_cast<const __half2*>(&kFp16Magic1024);
    if (half == 0) {
        const uint32_t p01 = __byte_perm(m03, kFp16Magic1024, 0x5150u);
        const uint32_t p23 = __byte_perm(m03, kFp16Magic1024, 0x5352u);
        const __half2 h01  = __hsub2(*reinterpret_cast<const __half2*>(&p01), h1024);
        const __half2 h23  = __hsub2(*reinterpret_cast<const __half2*>(&p23), h1024);
        sm_m_h2[r][0] = *reinterpret_cast<const uint32_t*>(&h01);
        sm_m_h2[r][1] = *reinterpret_cast<const uint32_t*>(&h23);
        const float nmnw_odd = __shfl_down_sync(0xffffffffu, nmnw, 1);
        if ((r & 1) == 0) sm_ndmin[r >> 1] = make_float2(nmnw, nmnw_odd);
    } else {
        const uint32_t p45 = __byte_perm(m47, kFp16Magic1024, 0x5150u);
        const uint32_t p67 = __byte_perm(m47, kFp16Magic1024, 0x5352u);
        const __half2 h45  = __hsub2(*reinterpret_cast<const __half2*>(&p45), h1024);
        const __half2 h67  = __hsub2(*reinterpret_cast<const __half2*>(&p67), h1024);
        sm_m_h2[r][2] = *reinterpret_cast<const uint32_t*>(&h45);
        sm_m_h2[r][3] = *reinterpret_cast<const uint32_t*>(&h67);
    }
}

/* Wave 30 (Prefill V8): 256-thread HMMA.1688 bias fold prescale for BN=128.
 * Wave 59A: Template UseFmaMagic=true strictly for prefill_tc_q4k_128x128_kernel (REG 187->184, 7/10 wins);
 * keep SwiGLU/QKV+Gate on false to preserve REG:243/234. */
template <bool UseFmaMagic = false>
__device__ __forceinline__ void prescale_q4k_tile_f2_hmma_bn128_t256(
    const BlockQ4_K* sm_b_cur,
    float2           (&sm_ws)[8][64],
    uint32_t         (&sm_m_h2)[128][4],
    float2           (&sm_ndmin)[64],
    int              tid
) {
    const int r    = tid & 127;
    const int half = tid >> 7; /* 0..1 across 256 threads; warp-uniform */
    const uint4 hdr    = *reinterpret_cast<const uint4*>(&sm_b_cur[r]);
    const float dw     = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float neg_dw_magic = UseFmaMagic ? (dw * -8388608.0f) : 0.0f;
    const float nmnw   = -ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0  = hdr.y;
    const uint32_t s1  = hdr.z;
    const uint32_t s2  = hdr.w;
    const uint32_t d03 = s0 & 0x3F3F3F3Fu;
    const uint32_t m03 = s1 & 0x3F3F3F3Fu;
    const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = half * 2 + k;
        const float sc_lo = UseFmaMagic
            ? fmaf(dw, __uint_as_float(__byte_perm(d03, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))), neg_dw_magic)
            : (dw * (__uint_as_float(__byte_perm(d03, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f));
        const float sc_lo_odd = __shfl_down_sync(0xffffffffu, sc_lo, 1);
        if ((r & 1) == 0) {
            sm_ws[j][r >> 1] = make_float2(sc_lo, sc_lo_odd);
        }
        const float sc_hi = UseFmaMagic
            ? fmaf(dw, __uint_as_float(__byte_perm(d47, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))), neg_dw_magic)
            : (dw * (__uint_as_float(__byte_perm(d47, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f));
        const float sc_hi_odd = __shfl_down_sync(0xffffffffu, sc_hi, 1);
        if ((r & 1) == 0) {
            sm_ws[j + 4][r >> 1] = make_float2(sc_hi, sc_hi_odd);
        }
    }

    constexpr uint32_t kFp16Magic1024 = 0x64006400u;
    const __half2 h1024 = *reinterpret_cast<const __half2*>(&kFp16Magic1024);
    if (half == 0) {
        const uint32_t p01 = __byte_perm(m03, kFp16Magic1024, 0x5150u);
        const uint32_t p23 = __byte_perm(m03, kFp16Magic1024, 0x5352u);
        const __half2 h01  = __hsub2(*reinterpret_cast<const __half2*>(&p01), h1024);
        const __half2 h23  = __hsub2(*reinterpret_cast<const __half2*>(&p23), h1024);
        sm_m_h2[r][0] = *reinterpret_cast<const uint32_t*>(&h01);
        sm_m_h2[r][1] = *reinterpret_cast<const uint32_t*>(&h23);
        const float nmnw_odd = __shfl_down_sync(0xffffffffu, nmnw, 1);
        if ((r & 1) == 0) sm_ndmin[r >> 1] = make_float2(nmnw, nmnw_odd);
    } else {
        const uint32_t p45 = __byte_perm(m47, kFp16Magic1024, 0x5150u);
        const uint32_t p67 = __byte_perm(m47, kFp16Magic1024, 0x5352u);
        const __half2 h45  = __hsub2(*reinterpret_cast<const __half2*>(&p45), h1024);
        const __half2 h67  = __hsub2(*reinterpret_cast<const __half2*>(&p67), h1024);
        sm_m_h2[r][2] = *reinterpret_cast<const uint32_t*>(&h45);
        sm_m_h2[r][3] = *reinterpret_cast<const uint32_t*>(&h67);
    }
}

template <int kMTiles>
__device__ __forceinline__ void load_q8_s_f16_half(
    const SmemAHalfRow* sm_a_half,
    uint32_t            (&sa_frag)[kMTiles][2],
    int                 row0_base,
    int                 half_slot,
    int                 tid_in_grp
) {
    if ((tid_in_grp >> 1) == half_slot) {
        const int sb_base = (tid_in_grp & 1) * 2;
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int r0 = row0_base + mt * 16;
            const int r1 = r0 + 8;
            sa_frag[mt][0] = static_cast<uint32_t>(sm_a_half[r0].blk[sb_base].s_f16) |
                             (static_cast<uint32_t>(sm_a_half[r0].blk[sb_base + 1].s_f16) << 16);
            sa_frag[mt][1] = static_cast<uint32_t>(sm_a_half[r1].blk[sb_base].s_f16) |
                             (static_cast<uint32_t>(sm_a_half[r1].blk[sb_base + 1].s_f16) << 16);
        }
    }
}

/* Wave 34: Promoted shared helpers live in ult/quant/q8_1.cuh and ult/quant/ggml_vecdotq.cuh. */

template <int kMTiles, int BN>
__device__ __forceinline__ void apply_q4k_hmma_bias(
    const uint32_t (&sa_frag)[kMTiles][2],
    const uint32_t (&sm_m_h2)[BN][4],
    const float2   (&sm_ndmin)[BN / 2],
    float          (&acc)[kMTiles][4][4],
    int            warp_n,
    int            group_id,
    int            tid_in_grp
) {
    const float zero4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_tile_base = warp_n * 32 + nt * 8;
        const uint32_t fb_m[1] = { sm_m_h2[n_tile_base + group_id][tid_in_grp] };
        const float2 ndm = sm_ndmin[(n_tile_base >> 1) + tid_in_grp];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            float bias[4];
            safe_mma_m16n8k8_f16(bias, sa_frag[mt], fb_m, zero4);
            acc[mt][nt][0] = fmaf(ndm.x, bias[0], acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(ndm.y, bias[1], acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(ndm.x, bias[2], acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(ndm.y, bias[3], acc[mt][nt][3]);
        }
    }
}

/* Synchronous uint4 __ldg helper for single-stage sm_a[1][BM] so Q6_K_SoA BM=32
 * never interferes with in-flight cp.async B(kb+1) groups. */
template <int BM, bool Aligned16>
__device__ __forceinline__ void load_a_half_q8_sync(
    SmemAHalfRow*    sm_a_slot,
    const BlockQ8_1* activations,
    int              bm_base,
    int              kb_idx,
    int              half_idx,
    int              M,
    int              nb_k32,
    int              tid
) {
    constexpr int NTHREADS       = 128;
    constexpr int kAChunksPerRow = 9; /* 4 * 36 B = 144 B = 9 * 16 B */
    const int sb_off             = kb_idx * 8 + half_idx * 4;
    if constexpr (Aligned16) {
        constexpr int kTotalA = BM * kAChunksPerRow;
        for (int c = tid; c < kTotalA; c += NTHREADS) {
            const int r  = c / kAChunksPerRow;
            const int ch = c - r * kAChunksPerRow;
            const int gm = bm_base + r;
            uint4* dst   = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm_a_slot[r].blk) + ch * 16);
            if (gm < M) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint8_t*>(
                        activations + static_cast<int64_t>(gm) * nb_k32 + sb_off) + ch * 16);
                *dst = __ldg(src);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        constexpr int kARowBytes   = 4 * static_cast<int>(sizeof(BlockQ8_1)); /* 144 B */
        constexpr int kATotalBytes = BM * kARowBytes;
        for (int idx = tid; idx < kATotalBytes; idx += NTHREADS) {
            const int r   = idx / kARowBytes;
            const int off = idx - r * kARowBytes;
            const int gm  = bm_base + r;
            uint8_t* dst  = reinterpret_cast<uint8_t*>(sm_a_slot[r].blk) + off;
            if (gm < M) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(
                    activations + static_cast<int64_t>(gm) * nb_k32 + sb_off) + off;
                *dst = *src;
            } else {
                *dst = 0u;
            }
        }
    }
}


__device__ __forceinline__ float fast_silu_prefill_f32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /* Wave 46A: silu(x) = 0.5*x*(1 + tanh(0.5*x)) — 1 MUFU.TANH vs EX2+RCP (2x fewer SFU ops). */
    const float hx = 0.5f * x;
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hx));
    return fmaf(hx, th, hx);
#else
    return ult::silu_exact(x);
#endif
}

/* 32x32 (kMTiles=2) or 16x32 (kMTiles=1) warp tile for one K=128 half (2 chunks).
 * Wave 19: Exact 0x4B400000 C-magic + FP16-exact FMA fold eliminates all XU-pipe
 * I2FP.F32.S32 conversions and inner-loop ws*da FMULs with 0-ULP exactness. */
template <int kMTiles>
__device__ __forceinline__ void compute_q4k_half_mma_cloc(
    const SmemAHalfRow* sm_a_cur,
    const BlockQ4_K*    sm_b_cur,
    const float2        (&sm_ws)[8][32],
    float               (&acc)[kMTiles][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx,
    int                 c_loc
) {
    constexpr int32_t kMagicI32 = 0x4B400000; /* 12582912.0f = 3 * 2^22 */
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};

    const int c       = half_idx * 2 + c_loc;
    const int sb0_loc = c_loc * 2;
    const int sb1_loc = sb0_loc + 1;
    const int sb0     = 2 * c;
    const int sb1     = sb0 + 1;

    uint32_t fa0[kMTiles][4], fa1[kMTiles][4];
    float da0_lo[kMTiles], da1_lo[kMTiles];
    float da0_hi[kMTiles], da1_hi[kMTiles];
    float b0_lo[kMTiles], b1_lo[kMTiles], b0_hi[kMTiles], b1_hi[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = row0_base + mt * 16;
        const int r1 = r0 + 8;

        const BlockQ8_1& a0_lo = sm_a_cur[r0].blk[sb0_loc];
        const BlockQ8_1& a1_lo = sm_a_cur[r1].blk[sb0_loc];
        const uint32_t* a0_lo_u = reinterpret_cast<const uint32_t*>(a0_lo.qs);
        const uint32_t* a1_lo_u = reinterpret_cast<const uint32_t*>(a1_lo.qs);
        fa0[mt][0] = a0_lo_u[tid_in_grp];
        fa0[mt][1] = a1_lo_u[tid_in_grp];
        fa0[mt][2] = a0_lo_u[tid_in_grp + 4];
        fa0[mt][3] = a1_lo_u[tid_in_grp + 4];
        da0_lo[mt] = ult::f16_to_f32(a0_lo.d_f16);
        da1_lo[mt] = ult::f16_to_f32(a1_lo.d_f16);
        b0_lo[mt]  = kNegMagic * da0_lo[mt];
        b1_lo[mt]  = kNegMagic * da1_lo[mt];

        const BlockQ8_1& a0_hi = sm_a_cur[r0].blk[sb1_loc];
        const BlockQ8_1& a1_hi = sm_a_cur[r1].blk[sb1_loc];
        const uint32_t* a0_hi_u = reinterpret_cast<const uint32_t*>(a0_hi.qs);
        const uint32_t* a1_hi_u = reinterpret_cast<const uint32_t*>(a1_hi.qs);
        fa1[mt][0] = a0_hi_u[tid_in_grp];
        fa1[mt][1] = a1_hi_u[tid_in_grp];
        fa1[mt][2] = a0_hi_u[tid_in_grp + 4];
        fa1[mt][3] = a1_hi_u[tid_in_grp + 4];
        da0_hi[mt] = ult::f16_to_f32(a0_hi.d_f16);
        da1_hi[mt] = ult::f16_to_f32(a1_hi.d_f16);
        b0_hi[mt]  = kNegMagic * da0_hi[mt];
        b1_hi[mt]  = kNegMagic * da1_hi[mt];
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_tile_base = warp_n * 32 + nt * 8;
        const int n_b_row     = n_tile_base + group_id;
        const uint32_t* qs_u  = reinterpret_cast<const uint32_t*>(sm_b_cur[n_b_row].qs + c * 32);
        const uint32_t raw0   = qs_u[tid_in_grp];
        const uint32_t raw1   = qs_u[tid_in_grp + 4];
        const int pair_col    = (n_tile_base >> 1) + tid_in_grp;

        const uint32_t fb_lo[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
        const float2 ws_lo      = sm_ws[sb0][pair_col];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int32_t d_i32[4];
            safe_mma_m16n8k32_s8(d_i32, fa0[mt], fb_lo, c_magic);
            const float df0 = fmaf(__int_as_float(d_i32[0]), da0_lo[mt], b0_lo[mt]);
            const float df1 = fmaf(__int_as_float(d_i32[1]), da0_lo[mt], b0_lo[mt]);
            const float df2 = fmaf(__int_as_float(d_i32[2]), da1_lo[mt], b1_lo[mt]);
            const float df3 = fmaf(__int_as_float(d_i32[3]), da1_lo[mt], b1_lo[mt]);
            acc[mt][nt][0] = fmaf(ws_lo.x, df0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(ws_lo.y, df1, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(ws_lo.x, df2, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(ws_lo.y, df3, acc[mt][nt][3]);
        }

        const uint32_t fb_hi[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };
        const float2 ws_hi      = sm_ws[sb1][pair_col];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int32_t d_i32[4];
            safe_mma_m16n8k32_s8(d_i32, fa1[mt], fb_hi, c_magic);
            const float df0 = fmaf(__int_as_float(d_i32[0]), da0_hi[mt], b0_hi[mt]);
            const float df1 = fmaf(__int_as_float(d_i32[1]), da0_hi[mt], b0_hi[mt]);
            const float df2 = fmaf(__int_as_float(d_i32[2]), da1_hi[mt], b1_hi[mt]);
            const float df3 = fmaf(__int_as_float(d_i32[3]), da1_hi[mt], b1_hi[mt]);
            acc[mt][nt][0] = fmaf(ws_hi.x, df0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(ws_hi.y, df1, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(ws_hi.x, df2, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(ws_hi.y, df3, acc[mt][nt][3]);
        }
    }
}

template <int kMTiles, bool UnrollCLoc = true>
__device__ __forceinline__ void compute_q4k_half_mma(
    const SmemAHalfRow* sm_a_cur,
    const BlockQ4_K*    sm_b_cur,
    const float2        (&sm_ws)[8][32],
    float               (&acc)[kMTiles][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx
) {
    if constexpr (UnrollCLoc) {
#pragma unroll
        for (int c_loc = 0; c_loc < 2; ++c_loc) {
            compute_q4k_half_mma_cloc<kMTiles>(sm_a_cur, sm_b_cur, sm_ws, acc,
                                               row0_base, warp_n, group_id, tid_in_grp, half_idx, c_loc);
        }
    } else {
#pragma unroll 1
        for (int c_loc = 0; c_loc < 2; ++c_loc) {
            compute_q4k_half_mma_cloc<kMTiles>(sm_a_cur, sm_b_cur, sm_ws, acc,
                                               row0_base, warp_n, group_id, tid_in_grp, half_idx, c_loc);
        }
    }
}

template <int kMTiles>
__device__ __forceinline__ void store_epilogue_bf16(
    const float (&acc)[kMTiles][4][4],
    uint16_t*   out_bf16,
    int         bm_base,
    int         bn_base,
    int         row0_base,
    int         warp_n,
    int         tid_in_grp,
    int         M,
    int         N
) {
    const bool aligned_even_n = ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u) && ((N & 1) == 0);
    const int last_m          = bm_base + row0_base + (kMTiles - 1) * 16 + 8;
    const int last_n1         = bn_base + warp_n * 32 + 31;
    if (aligned_even_n && (last_m < M) && (last_n1 < N)) {
        const int col_base = bn_base + warp_n * 32 + tid_in_grp * 2;
        uint32_t* out_u32  = reinterpret_cast<uint32_t*>(out_bf16);
        const int64_t n2   = static_cast<int64_t>(N >> 1);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int64_t m0 = static_cast<int64_t>(bm_base + row0_base + mt * 16);
            uint32_t* r0     = out_u32 + m0 * n2 + (col_base >> 1);
            uint32_t* r1     = r0 + static_cast<int64_t>(8) * n2;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                r0[nt * 4] = ult::ptx::cvt_rn_bf16x2_f32(acc[mt][nt][0], acc[mt][nt][1]);
                r1[nt * 4] = ult::ptx::cvt_rn_bf16x2_f32(acc[mt][nt][2], acc[mt][nt][3]);
#else
                r0[nt * 4] = static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][0])) |
                             (static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][1])) << 16);
                r1[nt * 4] = static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][2])) |
                             (static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][3])) << 16);
#endif
            }
        }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int out_m0 = bm_base + row0_base + mt * 16;
        const int out_m1 = out_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int out_n0 = bn_base + warp_n * 32 + nt * 8 + tid_in_grp * 2;
            const int out_n1 = out_n0 + 1;
            if (out_m0 < M) {
                const int64_t o0 = static_cast<int64_t>(out_m0) * N + out_n0;
                if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o0) & 3u) == 0u)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t pk = ult::ptx::cvt_rn_bf16x2_f32(acc[mt][nt][0], acc[mt][nt][1]);
#else
                    const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][0])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][1])) << 16);
#endif
                    *reinterpret_cast<uint32_t*>(out_bf16 + o0) = pk;
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    if (out_n0 < N) out_bf16[o0]     = ult::ptx::cvt_rn_bf16_f32(acc[mt][nt][0]);
                    if (out_n1 < N) out_bf16[o0 + 1] = ult::ptx::cvt_rn_bf16_f32(acc[mt][nt][1]);
#else
                    if (out_n0 < N) out_bf16[o0]     = ult::f32_to_bf16(acc[mt][nt][0]);
                    if (out_n1 < N) out_bf16[o0 + 1] = ult::f32_to_bf16(acc[mt][nt][1]);
#endif
                }
            }
            if (out_m1 < M) {
                const int64_t o1 = static_cast<int64_t>(out_m1) * N + out_n0;
                if (out_n1 < N && ((reinterpret_cast<uintptr_t>(out_bf16 + o1) & 3u) == 0u)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t pk = ult::ptx::cvt_rn_bf16x2_f32(acc[mt][nt][2], acc[mt][nt][3]);
#else
                    const uint32_t pk = static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][2])) |
                                        (static_cast<uint32_t>(ult::f32_to_bf16(acc[mt][nt][3])) << 16);
#endif
                    *reinterpret_cast<uint32_t*>(out_bf16 + o1) = pk;
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    if (out_n0 < N) out_bf16[o1]     = ult::ptx::cvt_rn_bf16_f32(acc[mt][nt][2]);
                    if (out_n1 < N) out_bf16[o1 + 1] = ult::ptx::cvt_rn_bf16_f32(acc[mt][nt][3]);
#else
                    if (out_n0 < N) out_bf16[o1]     = ult::f32_to_bf16(acc[mt][nt][2]);
                    if (out_n1 < N) out_bf16[o1 + 1] = ult::f32_to_bf16(acc[mt][nt][3]);
#endif
                }
            }
        }
    }
}

/* =========================================================================
 * Kernel 1: Prefill V3 INT8 TC GEMM (Q4_K x Q8_1)
 *   - 128 threads (2x2 warps), 32x32 warp tile (BM=64) / 16x32 (BM=32)
 *   - 2-stage zero-padding 144B sm_a[2][BM] + cp.async.ca.L2::256B
 *   - Packed float4 sm_ws[8][32] (4,096 B)
 *   - BM=64 SMEM = 18,432 + 18,432 + 4,096 = 40,960 B (2 blk/SM in 100K, 255 regs/t!)
 *   - BM=32 SMEM =  9,216 + 18,432 + 4,096 = 31,744 B (3 blk/SM in 100K)
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(128, (BM == 64) ? 2 : 3)
void prefill_tc_q4k_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BN      = 64;
    constexpr int kMTiles = (BM == 64) ? 2 : 1;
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

    constexpr int kPStages = (BM == 32) ? 1 : 2;
    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * kPStages * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * kPStages * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[kPStages][8][32]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[kPStages][64][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[kPStages][32]>(smem_dyn + kOffNdmin);

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;
    const int r0_ld     = tid / 9;
    const int ch0_ld    = tid - r0_ld * 9;
    const bool full_m   = (bm_base + BM <= M);
    const bool full_n   = (bn_base + BN <= N);

    if constexpr (Aligned16 && kPStages == 2) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, 128>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, 128>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, 128>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, 128>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, 128>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
            }
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
        }
    } else if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, 128>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, 128>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, 128>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            prescale_q4k_tile_f2_hmma(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, 128>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, 128>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            load_a_half_q8<BM, false>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}


/* Wave 26: Register-lean 64x32 warp tile (kMTiles=4) for Q4_K 128x128 kernel.
 * Splits low-nibble and high-nibble passes while caching raw B words to stay << 255 regs/t (STACK:0). */
template <bool SplitMt2 = false>
__device__ __forceinline__ void compute_q4k_half_mma_cloc_m4(
    const SmemAHalfRow* sm_a_cur,
    const BlockQ4_K*    sm_b_cur,
    const float2        (&sm_ws)[8][64],
    float               (&acc)[4][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx,
    int                 c_loc
) {
    constexpr int32_t kMagicI32 = 0x4B400000; /* 12582912.0f = 3 * 2^22 */
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};

    const int c       = half_idx * 2 + c_loc;
    const int sb0_loc = c_loc * 2;
    const int sb1_loc = sb0_loc + 1;
    const int sb0     = 2 * c;
    const int sb1     = sb0 + 1;

    uint32_t raw0[4], raw1[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_b_row    = warp_n * 32 + nt * 8 + group_id;
        const uint32_t* qs_u = reinterpret_cast<const uint32_t*>(sm_b_cur[n_b_row].qs + c * 32);
        raw0[nt] = qs_u[tid_in_grp];
        raw1[nt] = qs_u[tid_in_grp + 4];
    }

    if constexpr (SplitMt2) {
        /* Wave 54: Split mt into two compile-time halves {0,1} and {2,3} to halve live A-fragment
         * + scale regs (32 -> 16) WITHOUT dynamically indexing acc[][][] (zero STACK spill!). */
        auto run_pass_lo = [&](int mt_base) {
            uint32_t fa[2][4];
            float da0[2], da1[2], b0[2], b1[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = row0_base + (mt_base + m) * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb0_loc];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb0_loc];
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa[m][0] = a0_u[tid_in_grp];
                fa[m][1] = a1_u[tid_in_grp];
                fa[m][2] = a0_u[tid_in_grp + 4];
                fa[m][3] = a1_u[tid_in_grp + 4];
                da0[m] = ult::f16_to_f32(a0.d_f16);
                da1[m] = ult::f16_to_f32(a1.d_f16);
                b0[m]  = kNegMagic * da0[m];
                b1[m]  = kNegMagic * da1[m];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base   = warp_n * 32 + nt * 8;
                const int pair_col      = (n_tile_base >> 1) + tid_in_grp;
                const uint32_t fb_lo[2] = { raw0[nt] & 0x0F0F0F0Fu, raw1[nt] & 0x0F0F0F0Fu };
                const float2 ws_lo      = sm_ws[sb0][pair_col];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int32_t d_i32[4];
                    safe_mma_m16n8k32_s8(d_i32, fa[m], fb_lo, c_magic);
                    const float df0 = fmaf(__int_as_float(d_i32[0]), da0[m], b0[m]);
                    const float df1 = fmaf(__int_as_float(d_i32[1]), da0[m], b0[m]);
                    const float df2 = fmaf(__int_as_float(d_i32[2]), da1[m], b1[m]);
                    const float df3 = fmaf(__int_as_float(d_i32[3]), da1[m], b1[m]);
                    acc[mt_base + m][nt][0] = fmaf(ws_lo.x, df0, acc[mt_base + m][nt][0]);
                    acc[mt_base + m][nt][1] = fmaf(ws_lo.y, df1, acc[mt_base + m][nt][1]);
                    acc[mt_base + m][nt][2] = fmaf(ws_lo.x, df2, acc[mt_base + m][nt][2]);
                    acc[mt_base + m][nt][3] = fmaf(ws_lo.y, df3, acc[mt_base + m][nt][3]);
                }
            }
        };
        auto run_pass_hi = [&](int mt_base) {
            uint32_t fa[2][4];
            float da0[2], da1[2], b0[2], b1[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = row0_base + (mt_base + m) * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb1_loc];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb1_loc];
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa[m][0] = a0_u[tid_in_grp];
                fa[m][1] = a1_u[tid_in_grp];
                fa[m][2] = a0_u[tid_in_grp + 4];
                fa[m][3] = a1_u[tid_in_grp + 4];
                da0[m] = ult::f16_to_f32(a0.d_f16);
                da1[m] = ult::f16_to_f32(a1.d_f16);
                b0[m]  = kNegMagic * da0[m];
                b1[m]  = kNegMagic * da1[m];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base   = warp_n * 32 + nt * 8;
                const int pair_col      = (n_tile_base >> 1) + tid_in_grp;
                const uint32_t fb_hi[2] = { (raw0[nt] >> 4) & 0x0F0F0F0Fu, (raw1[nt] >> 4) & 0x0F0F0F0Fu };
                const float2 ws_hi      = sm_ws[sb1][pair_col];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int32_t d_i32[4];
                    safe_mma_m16n8k32_s8(d_i32, fa[m], fb_hi, c_magic);
                    const float df0 = fmaf(__int_as_float(d_i32[0]), da0[m], b0[m]);
                    const float df1 = fmaf(__int_as_float(d_i32[1]), da0[m], b0[m]);
                    const float df2 = fmaf(__int_as_float(d_i32[2]), da1[m], b1[m]);
                    const float df3 = fmaf(__int_as_float(d_i32[3]), da1[m], b1[m]);
                    acc[mt_base + m][nt][0] = fmaf(ws_hi.x, df0, acc[mt_base + m][nt][0]);
                    acc[mt_base + m][nt][1] = fmaf(ws_hi.y, df1, acc[mt_base + m][nt][1]);
                    acc[mt_base + m][nt][2] = fmaf(ws_hi.x, df2, acc[mt_base + m][nt][2]);
                    acc[mt_base + m][nt][3] = fmaf(ws_hi.y, df3, acc[mt_base + m][nt][3]);
                }
            }
        };
        run_pass_lo(0);
        run_pass_lo(2);
        run_pass_hi(0);
        run_pass_hi(2);
    } else {

    /* Pass 1: low nibbles (sb0_loc / sb0). */
    {
        uint32_t fa[4][4];
        float da0[4], da1[4], b0[4], b1[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int r0 = row0_base + mt * 16;
            const int r1 = r0 + 8;
            const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb0_loc];
            const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb0_loc];
            const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
            const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
            fa[mt][0] = a0_u[tid_in_grp];
            fa[mt][1] = a1_u[tid_in_grp];
            fa[mt][2] = a0_u[tid_in_grp + 4];
            fa[mt][3] = a1_u[tid_in_grp + 4];
            da0[mt] = ult::f16_to_f32(a0.d_f16);
            da1[mt] = ult::f16_to_f32(a1.d_f16);
            b0[mt]  = kNegMagic * da0[mt];
            b1[mt]  = kNegMagic * da1[mt];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base   = warp_n * 32 + nt * 8;
            const int pair_col      = (n_tile_base >> 1) + tid_in_grp;
            const uint32_t fb_lo[2] = { raw0[nt] & 0x0F0F0F0Fu, raw1[nt] & 0x0F0F0F0Fu };
            const float2 ws_lo      = sm_ws[sb0][pair_col];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, fa[mt], fb_lo, c_magic);
                const float df0 = fmaf(__int_as_float(d_i32[0]), da0[mt], b0[mt]);
                const float df1 = fmaf(__int_as_float(d_i32[1]), da0[mt], b0[mt]);
                const float df2 = fmaf(__int_as_float(d_i32[2]), da1[mt], b1[mt]);
                const float df3 = fmaf(__int_as_float(d_i32[3]), da1[mt], b1[mt]);
                acc[mt][nt][0] = fmaf(ws_lo.x, df0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(ws_lo.y, df1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(ws_lo.x, df2, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(ws_lo.y, df3, acc[mt][nt][3]);
            }
        }
    }

    /* Pass 2: high nibbles (sb1_loc / sb1). */
    {
        uint32_t fa[4][4];
        float da0[4], da1[4], b0[4], b1[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int r0 = row0_base + mt * 16;
            const int r1 = r0 + 8;
            const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb1_loc];
            const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb1_loc];
            const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
            const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
            fa[mt][0] = a0_u[tid_in_grp];
            fa[mt][1] = a1_u[tid_in_grp];
            fa[mt][2] = a0_u[tid_in_grp + 4];
            fa[mt][3] = a1_u[tid_in_grp + 4];
            da0[mt] = ult::f16_to_f32(a0.d_f16);
            da1[mt] = ult::f16_to_f32(a1.d_f16);
            b0[mt]  = kNegMagic * da0[mt];
            b1[mt]  = kNegMagic * da1[mt];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base   = warp_n * 32 + nt * 8;
            const int pair_col      = (n_tile_base >> 1) + tid_in_grp;
            const uint32_t fb_hi[2] = { (raw0[nt] >> 4) & 0x0F0F0F0Fu, (raw1[nt] >> 4) & 0x0F0F0F0Fu };
            const float2 ws_hi      = sm_ws[sb1][pair_col];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                int32_t d_i32[4];
                safe_mma_m16n8k32_s8(d_i32, fa[mt], fb_hi, c_magic);
                const float df0 = fmaf(__int_as_float(d_i32[0]), da0[mt], b0[mt]);
                const float df1 = fmaf(__int_as_float(d_i32[1]), da0[mt], b0[mt]);
                const float df2 = fmaf(__int_as_float(d_i32[2]), da1[mt], b1[mt]);
                const float df3 = fmaf(__int_as_float(d_i32[3]), da1[mt], b1[mt]);
                acc[mt][nt][0] = fmaf(ws_hi.x, df0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(ws_hi.y, df1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(ws_hi.x, df2, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(ws_hi.y, df3, acc[mt][nt][3]);
            }
        }
    }
    } /* end else (!SplitMt2) */
}

/* Wave 45B: Piggyback helpers for dim_gate <= 16 inside qkv_gate_128x128 (bx == 0).
 * 8-warp 128x16 mapping: 32x8 per warp = 8 FP32 acc_g regs/thread, 0 idle warps. */
__device__ __forceinline__ void prescale_q4k_bn16_t16(
    const BlockQ4_K* sm_bg_cur,
    float2           (&sm_wsg)[8][8],
    uint32_t         (&sm_mg_h2)[16][4],
    float2           (&sm_ndming)[8],
    int              tid
) {
    if (tid >= 16) return;
    const int r       = tid;
    const uint4 hdr    = *reinterpret_cast<const uint4*>(&sm_bg_cur[r]);
    const float dw     = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float nmnw   = -ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0  = hdr.y;
    const uint32_t s1  = hdr.z;
    const uint32_t s2  = hdr.w;
    const uint32_t d03 = s0 & 0x3F3F3F3Fu;
    const uint32_t m03 = s1 & 0x3F3F3F3Fu;
    const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        /* Wave 52C: 0-ULP exact 0x4B000000 magic byte_perm replaces XU-pipe I2F. */
        const float sc_lo     = dw * (__uint_as_float(__byte_perm(d03, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f);
        const float sc_lo_odd = __shfl_down_sync(0x0000FFFFu, sc_lo, 1);
        if ((r & 1) == 0) sm_wsg[j][r >> 1] = make_float2(sc_lo, sc_lo_odd);
        const float sc_hi     = dw * (__uint_as_float(__byte_perm(d47, 0x4B000000u, 0x7650u + static_cast<uint32_t>(j))) - 8388608.0f);
        const float sc_hi_odd = __shfl_down_sync(0x0000FFFFu, sc_hi, 1);
        if ((r & 1) == 0) sm_wsg[j + 4][r >> 1] = make_float2(sc_hi, sc_hi_odd);
    }
    constexpr uint32_t kFp16Magic1024 = 0x64006400u;
    const __half2 h1024 = *reinterpret_cast<const __half2*>(&kFp16Magic1024);
    const uint32_t p01 = __byte_perm(m03, kFp16Magic1024, 0x5150u);
    const uint32_t p23 = __byte_perm(m03, kFp16Magic1024, 0x5352u);
    const uint32_t p45 = __byte_perm(m47, kFp16Magic1024, 0x5150u);
    const uint32_t p67 = __byte_perm(m47, kFp16Magic1024, 0x5352u);
    const __half2 h01  = __hsub2(*reinterpret_cast<const __half2*>(&p01), h1024);
    const __half2 h23  = __hsub2(*reinterpret_cast<const __half2*>(&p23), h1024);
    const __half2 h45  = __hsub2(*reinterpret_cast<const __half2*>(&p45), h1024);
    const __half2 h67  = __hsub2(*reinterpret_cast<const __half2*>(&p67), h1024);
    sm_mg_h2[r][0] = *reinterpret_cast<const uint32_t*>(&h01);
    sm_mg_h2[r][1] = *reinterpret_cast<const uint32_t*>(&h23);
    sm_mg_h2[r][2] = *reinterpret_cast<const uint32_t*>(&h45);
    sm_mg_h2[r][3] = *reinterpret_cast<const uint32_t*>(&h67);
    const float nmnw_odd = __shfl_down_sync(0x0000FFFFu, nmnw, 1);
    if ((r & 1) == 0) sm_ndming[r >> 1] = make_float2(nmnw, nmnw_odd);
}

__device__ __forceinline__ void apply_q4k_hmma_bias_g16(
    const uint32_t (&sag_frag)[2][2],
    const uint32_t (&sm_mg_h2)[16][4],
    const float2   (&sm_ndming)[8],
    float          (&acc_g)[2][4],
    int            gn_w,
    int            group_id,
    int            tid_in_grp
) {
    const float zero4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t fb_m[1] = { sm_mg_h2[gn_w + group_id][tid_in_grp] };
    const float2 ndm = sm_ndming[(gn_w >> 1) + tid_in_grp];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        float bias[4];
        safe_mma_m16n8k8_f16(bias, sag_frag[mt], fb_m, zero4);
        acc_g[mt][0] = fmaf(ndm.x, bias[0], acc_g[mt][0]);
        acc_g[mt][1] = fmaf(ndm.y, bias[1], acc_g[mt][1]);
        acc_g[mt][2] = fmaf(ndm.x, bias[2], acc_g[mt][2]);
        acc_g[mt][3] = fmaf(ndm.y, bias[3], acc_g[mt][3]);
    }
}

__device__ __forceinline__ void compute_q4k_half_mma_g16(
    const SmemAHalfRow* sm_a_cur,
    const BlockQ4_K*    sm_bg_cur,
    const float2        (&sm_wsg)[8][8],
    float               (&acc_g)[2][4],
    int                 grow0_base,
    int                 gn_w,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx
) {
    constexpr int32_t kMagicI32 = 0x4B400000;
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};
    const int pair_col = (gn_w >> 1) + tid_in_grp;
#pragma unroll
    for (int c_loc = 0; c_loc < 2; ++c_loc) {
        const int c       = half_idx * 2 + c_loc;
        const int sb0_loc = c_loc * 2;
        const int sb1_loc = sb0_loc + 1;
        const int sb0     = 2 * c;
        const int sb1     = sb0 + 1;
        const uint32_t* qs_u = reinterpret_cast<const uint32_t*>(sm_bg_cur[gn_w + group_id].qs + c * 32);
        const uint32_t raw0  = qs_u[tid_in_grp];
        const uint32_t raw1  = qs_u[tid_in_grp + 4];
        const uint32_t fb_lo[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
        const uint32_t fb_hi[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };
        const float2 ws_lo = sm_wsg[sb0][pair_col];
        const float2 ws_hi = sm_wsg[sb1][pair_col];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = grow0_base + mt * 16;
            const int r1 = r0 + 8;
            {
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb0_loc];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb0_loc];
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
                const uint32_t fa[4] = { a0_u[tid_in_grp], a1_u[tid_in_grp],
                                         a0_u[tid_in_grp + 4], a1_u[tid_in_grp + 4] };
                const float da0 = ult::f16_to_f32(a0.d_f16);
                const float da1 = ult::f16_to_f32(a1.d_f16);
                int32_t d[4];
                safe_mma_m16n8k32_s8(d, fa, fb_lo, c_magic);
                acc_g[mt][0] = fmaf(ws_lo.x, fmaf(__int_as_float(d[0]), da0, kNegMagic * da0), acc_g[mt][0]);
                acc_g[mt][1] = fmaf(ws_lo.y, fmaf(__int_as_float(d[1]), da0, kNegMagic * da0), acc_g[mt][1]);
                acc_g[mt][2] = fmaf(ws_lo.x, fmaf(__int_as_float(d[2]), da1, kNegMagic * da1), acc_g[mt][2]);
                acc_g[mt][3] = fmaf(ws_lo.y, fmaf(__int_as_float(d[3]), da1, kNegMagic * da1), acc_g[mt][3]);
            }
            {
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[sb1_loc];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[sb1_loc];
                const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
                const uint32_t fa[4] = { a0_u[tid_in_grp], a1_u[tid_in_grp],
                                         a0_u[tid_in_grp + 4], a1_u[tid_in_grp + 4] };
                const float da0 = ult::f16_to_f32(a0.d_f16);
                const float da1 = ult::f16_to_f32(a1.d_f16);
                int32_t d[4];
                safe_mma_m16n8k32_s8(d, fa, fb_hi, c_magic);
                acc_g[mt][0] = fmaf(ws_hi.x, fmaf(__int_as_float(d[0]), da0, kNegMagic * da0), acc_g[mt][0]);
                acc_g[mt][1] = fmaf(ws_hi.y, fmaf(__int_as_float(d[1]), da0, kNegMagic * da0), acc_g[mt][1]);
                acc_g[mt][2] = fmaf(ws_hi.x, fmaf(__int_as_float(d[2]), da1, kNegMagic * da1), acc_g[mt][2]);
                acc_g[mt][3] = fmaf(ws_hi.y, fmaf(__int_as_float(d[3]), da1, kNegMagic * da1), acc_g[mt][3]);
            }
        }
    }
}

__device__ __forceinline__ void store_epilogue_bf16_g16(
    const float (&acc_g)[2][4],
    uint16_t*   out_gate,
    int         bm_base,
    int         grow0_base,
    int         gn_w,
    int         tid_in_grp,
    int         M,
    int         dim_gate
) {
    const int c0 = gn_w + tid_in_grp * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = bm_base + grow0_base + mt * 16;
        const int r1 = r0 + 8;
        if (r0 < M) {
            if (c0 < dim_gate) out_gate[static_cast<int64_t>(r0) * dim_gate + c0] = ult::f32_to_bf16(acc_g[mt][0]);
            if (c1 < dim_gate) out_gate[static_cast<int64_t>(r0) * dim_gate + c1] = ult::f32_to_bf16(acc_g[mt][1]);
        }
        if (r1 < M) {
            if (c0 < dim_gate) out_gate[static_cast<int64_t>(r1) * dim_gate + c0] = ult::f32_to_bf16(acc_g[mt][2]);
            if (c1 < dim_gate) out_gate[static_cast<int64_t>(r1) * dim_gate + c1] = ult::f32_to_bf16(acc_g[mt][3]);
        }
    }
}

template <bool UnrollCLoc = true, bool SplitMt2 = false>
__device__ __forceinline__ void compute_q4k_half_mma_m4(
    const SmemAHalfRow* sm_a_cur,
    const BlockQ4_K*    sm_b_cur,
    const float2        (&sm_ws)[8][64],
    float               (&acc)[4][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx
) {
    if constexpr (UnrollCLoc) {
#pragma unroll
        for (int c_loc = 0; c_loc < 2; ++c_loc) {
            compute_q4k_half_mma_cloc_m4<SplitMt2>(sm_a_cur, sm_b_cur, sm_ws, acc,
                                                   row0_base, warp_n, group_id, tid_in_grp, half_idx, c_loc);
        }
    } else {
#pragma unroll 1
        for (int c_loc = 0; c_loc < 2; ++c_loc) {
            compute_q4k_half_mma_cloc_m4<SplitMt2>(sm_a_cur, sm_b_cur, sm_ws, acc,
                                                   row0_base, warp_n, group_id, tid_in_grp, half_idx, c_loc);
        }
    }
}

/* =========================================================================
 * Kernel 1B: Prefill V6 128x128 INT8 TC GEMM (Q4_K x Q8_1)
 *   - 256 threads (2x4 warps), 64x32 warp tile, 1 CTA/SM -> 255 regs/t budget
 *   - Halves BOTH A and B DRAM traffic vs BM=64, BN=64
 *   - SMEM = 36,864 + 36,864 + 8,192 = 81,920 B (<= 102,400 B carveout)
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_128x128_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;
    int bx = 0, by = 0;
    swizzle_cta_2d<8>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base    = by * BM;
    const int bn_base    = bx * BN;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2; /* 0..1 */
    const int warp_n     = warp_id & 3;  /* 0..3 */
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * 64 + group_id;
    const int r0_ld     = tid / 9;
    const int ch0_ld    = tid - r0_ld * 9;
    const bool full_m   = (bm_base + BM <= M);
    const bool full_n   = (bn_base + BN <= N);

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS, false>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256<true>(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS, false>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sa_frag[4][2];
            load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma_bn128_t256<true>(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
            }
            load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256<true>(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
            uint32_t sa_frag[4][2];
            load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
            load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 0);
            apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }
    store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* Wave 42: Path A (persistent grid = num_sms) Tail-Stream-K epilogue.
 * Tail (k_start > 0) writes partial to slot = p - 1, all 256t __threadfence(),
 * __syncthreads(), tid==0 st_release_gpu_u32(flag, 1).
 * Head (k_end < nb_k256) waits tid==0 ld_acquire_gpu_u32(flag) on slot = p,
 * resets flag to 0u, __syncthreads(), merges via __ldcg, and stores BF16. */
__device__ __forceinline__ void sk_tail_publish(
    const float (&acc)[4][4][4],
    float*       sk_partial,
    uint32_t*    sk_flags,
    int          slot,
    int          tid
) {
    float4* dst = reinterpret_cast<float4*>(
        sk_partial + static_cast<size_t>(slot) * (128u * 128u));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dst[(mt * 4 + nt) * 256 + tid] =
                make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::st_release_gpu_u32(&sk_flags[slot], 1u);
#else
        __threadfence();
        atomicExch(&sk_flags[slot], 1u);
#endif
    }
    __syncthreads();
}

__device__ __forceinline__ void sk_head_wait_merge_and_store(
    float      (&acc)[4][4][4],
    float*       sk_partial,
    uint32_t*    sk_flags,
    uint16_t*    out_bf16,
    int          slot,
    int          bm_base,
    int          bn_base,
    int          row0_base,
    int          warp_n,
    int          tid_in_grp,
    int          tid,
    int          M,
    int          N
) {
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        while (ult::ptx::ld_acquire_gpu_u32(&sk_flags[slot]) == 0u) {}
        ult::ptx::st_release_gpu_u32(&sk_flags[slot], 0u);
#else
        while (atomicAdd(&sk_flags[slot], 0u) == 0u) {}
        atomicExch(&sk_flags[slot], 0u);
#endif
    }
    __syncthreads();
    const float4* src = reinterpret_cast<const float4*>(
        sk_partial + static_cast<size_t>(slot) * (128u * 128u));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 pv = __ldcg(&src[(mt * 4 + nt) * 256 + tid]);
            acc[mt][nt][0] += pv.x;
            acc[mt][nt][1] += pv.y;
            acc[mt][nt][2] += pv.z;
            acc[mt][nt][3] += pv.w;
        }
    }
    store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
    __syncthreads();
}

/* Wave 50B: Tight-packed multi-split Stream-K head merge (R*(n_splits-1) <= 32 slots).
 * Head holds fragment s=0 (writes nothing); waits/resets flags base_slot+(s-1) for s=1..n_splits-1. */
__device__ __forceinline__ void sk_head_wait_merge_multi_and_store(
    float      (&acc)[4][4][4],
    float*       sk_partial,
    uint32_t*    sk_flags,
    uint16_t*    out_bf16,
    int          base_slot,
    int          n_splits,
    int          bm_base,
    int          bn_base,
    int          row0_base,
    int          warp_n,
    int          tid_in_grp,
    int          tid,
    int          M,
    int          N
) {
    for (int s = 1; s < n_splits; ++s) {
        const int slot = base_slot + (s - 1);
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            while (ult::ptx::ld_acquire_gpu_u32(&sk_flags[slot]) == 0u) {}
            ult::ptx::st_release_gpu_u32(&sk_flags[slot], 0u);
#else
            while (atomicAdd(&sk_flags[slot], 0u) == 0u) {}
            atomicExch(&sk_flags[slot], 0u);
#endif
        }
        __syncthreads();
        const float4* src = reinterpret_cast<const float4*>(
            sk_partial + static_cast<size_t>(slot) * (128u * 128u));
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float4 pv = __ldcg(&src[(mt * 4 + nt) * 256 + tid]);
                acc[mt][nt][0] += pv.x;
                acc[mt][nt][1] += pv.y;
                acc[mt][nt][2] += pv.z;
                acc[mt][nt][3] += pv.w;
            }
        }
    }
    store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
    __syncthreads();
}

/* =========================================================================
 * Kernel 1B-SK (Wave 42): Persistent Hybrid DP + Tail-Stream-K Q4_K 128x128
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_128x128_sk_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    float*           __restrict__ sk_partial,
    uint32_t*        __restrict__ sk_flags,
    int                           M,
    int                           N,
    int                           K,
    int                           gx,
    int                           gy,
    int                           num_sms
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;

    const int p          = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2;
    const int warp_n     = warp_id & 3;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;
    const int row0_base  = warp_m * 64 + group_id;
    const int r0_ld      = tid / 9;
    const int ch0_ld     = tid - r0_ld * 9;

    const int total_tiles = gx * gy;
    const int dp_waves    = (total_tiles / num_sms) - 1;
    const int dp_tiles    = dp_waves * num_sms;
    const int R           = total_tiles - dp_tiles;
    const int W           = R * nb_k256;
    const int q_sm        = W / num_sms;
    const int r_sm        = W - q_sm * num_sms;
    int w_cur             = p * q_sm + min(p, r_sm);
    const int w_lim       = (p + 1) * q_sm + min(p + 1, r_sm);

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    for (int iter = 0; ; ++iter) {
        int lin = 0, k_start = 0, k_end = nb_k256;
        if (iter < dp_waves) {
            lin = iter * num_sms + p;
        } else {
            if (w_cur >= w_lim) break;
            const int t_rel = w_cur / nb_k256;
            lin     = dp_tiles + t_rel;
            k_start = w_cur - t_rel * nb_k256;
            k_end   = min(nb_k256, w_lim - t_rel * nb_k256);
        }
        int bx = 0, by = 0;
        swizzle_lin_2d<8>(lin, gx, gy, bx, by);
        const int bm_base = by * BM;
        const int bn_base = bx * BN;
        const bool full_m = (bm_base + BM <= M);
        const bool full_n = (bn_base + BN <= N);

        float acc[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        if constexpr (Aligned16) {
            if (k_start < k_end) {
                const int c0 = k_start & 1;
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[c0], weights, bn_base, k_start, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, k_start, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[c0], sm_ws[c0], sm_m_h2[c0], sm_ndmin[c0], tid);
                __syncthreads();
            }
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = kb & 1;
                const int nxt = cur ^ 1;
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
                if (kb + 1 < k_end) {
                    load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();

                if (kb + 1 < k_end) {
                    load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                    prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
                }
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
            }
        } else {
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = kb & 1;
                load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
                load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
                load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
                __syncthreads();
            }
        }

        if (iter < dp_waves) {
            store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
        } else {
            const int ks_end = w_cur - (w_cur % nb_k256);
            const bool is_tail = (w_cur != ks_end);
            const bool is_head = (k_end != nb_k256);
            if (is_tail) {
                if (is_head) return; /* Unreachable when R >= num_sms */
                sk_tail_publish(acc, sk_partial, sk_flags, p - 1, tid);
            } else if (is_head) {
                sk_head_wait_merge_and_store(acc, sk_partial, sk_flags, out_bf16, p,
                                             bm_base, bn_base, row0_base, warp_n, tid_in_grp, tid, M, N);
            } else {
                store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
            }
            w_cur = ks_end + k_end;
        }
    }
}

/* =========================================================================
 * Kernel 1B-SK-REM (Wave 50B): Balanced n_splits-Way Pure-Remainder
 *   Persistent Stream-K Q4_K 128x128 with tight slot packing (R*(ns-1) <= 32).
 *   Unlocks K=1024 shapes (LFM2 wo/conv_out M=4096 R=4 ns=4; conv_in R=12 ns=2).
 * ========================================================================= */
static inline int choose_pure_rem_splits(int R, int nb_k256, int num_sms) {
    if (R <= 0 || nb_k256 < 2 || num_sms < 2) return 0;
    /* Wave 50B isolated A/B: R=12, nb_k256=4 (K=1024) ns=2 regressed 0.9887x (1/5);
     * R=4 ns=4 (1.0370x), R=8 ns=3 (1.0140x 4/5), and K=2048 R=12 ns=2 (1.0191x 5/5) all win.
     * Wave 56A: Pick smallest ns tying min ceil(nb_k256 / ns) within R*(ns-1) <= 32
     * (trims (R=4, nbK=8) 7->4 = -50% merge traffic & spin-waits: 1.5 MiB -> 768 KiB). */
    if (nb_k256 <= 4 && R > 8) return 0;
    int ns_max = num_sms / R;
    if (ns_max > nb_k256) ns_max = nb_k256;
    int best_ns = 0;
    int best_ceil = nb_k256 + 1;
    for (int ns = 2; ns <= ns_max; ++ns) {
        if (R * (ns - 1) > 32) break;
        const int c = (nb_k256 + ns - 1) / ns;
        if (c < best_ceil) {
            best_ceil = c;
            best_ns = ns;
        }
    }
    return best_ns;
}

template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_128x128_sk_rem_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ weights,
    uint16_t*        __restrict__ out_bf16,
    float*           __restrict__ sk_partial,
    uint32_t*        __restrict__ sk_flags,
    int                           M,
    int                           N,
    int                           K,
    int                           gx,
    int                           gy,
    int                           num_sms,
    int                           n_splits
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;
    const int p            = static_cast<int>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp_id      = tid >> 5;
    const int lane         = tid & 31;
    const int warp_m       = warp_id >> 2;
    const int warp_n       = warp_id & 3;
    const int group_id     = lane >> 2;
    const int tid_in_grp   = lane & 3;
    const int nb_k32       = K >> 5;
    const int nb_k256      = K >> 8;
    const int row0_base    = warp_m * 64 + group_id;
    const int r0_ld        = tid / 9;
    const int ch0_ld       = tid - r0_ld * 9;

    const int total_tiles  = gx * gy;
    const int dp_waves     = total_tiles / num_sms;
    const int dp_tiles     = dp_waves * num_sms;
    const int R            = total_tiles - dp_tiles;
    const int W            = R * n_splits;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    for (int iter = 0; iter <= dp_waves; ++iter) {
        int lin = 0, k_start = 0, k_end = nb_k256;
        int t_rel = 0, split_id = 0;
        if (iter < dp_waves) {
            lin = iter * num_sms + p;
        } else {
            if (p >= W) break;
            t_rel    = p / n_splits;
            split_id = p - t_rel * n_splits;
            const int q   = nb_k256 / n_splits;
            const int rem = nb_k256 - q * n_splits;
            k_start  = split_id * q + min(split_id, rem);
            k_end    = k_start + q + ((split_id < rem) ? 1 : 0);
            lin      = dp_tiles + t_rel;
        }
        int bx = 0, by = 0;
        swizzle_lin_2d<8>(lin, gx, gy, bx, by);
        const int bm_base = by * BM;
        const int bn_base = bx * BN;
        const bool full_m = (bm_base + BM <= M);
        const bool full_n = (bn_base + BN <= N);

        float acc[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        if constexpr (Aligned16) {
            if (k_start < k_end) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], weights, bn_base, k_start, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, k_start, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
            }
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = (kb - k_start) & 1;
                const int nxt = cur ^ 1;
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
                if (kb + 1 < k_end) {
                    load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                if (kb + 1 < k_end) {
                    load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                    prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
                }
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
            }
        } else {
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = (kb - k_start) & 1;
                load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
                load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
                load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
                __syncthreads();
            }
        }

        if (iter < dp_waves) {
            store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
        } else {
            const int base_slot = t_rel * (n_splits - 1);
            if (split_id > 0) {
                sk_tail_publish(acc, sk_partial, sk_flags, base_slot + (split_id - 1), tid);
            } else {
                sk_head_wait_merge_multi_and_store(acc, sk_partial, sk_flags, out_bf16, base_slot, n_splits,
                                                   bm_base, bn_base, row0_base, warp_n, tid_in_grp, tid, M, N);
            }
        }
    }
}

/* =========================================================================
 * Kernel 2: Prefill V8 Block-Partitioned Fused INT8 TC Q4_K QKV (+ Gate)
 *   - Supports BM=32/64 (128t, 2x2 warps, 3/2 CTAs/SM) with HMMA.1688 bias fold
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(128, (BM == 64) ? 2 : 3)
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
    constexpr int BN       = 64;
    constexpr int NTHREADS = 128;
    constexpr int kMTiles  = (BM == 32) ? 1 : 2;
    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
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

    constexpr int kPStages = (BM == 32) ? 1 : 2;
    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * kPStages * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * kPStages * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[kPStages][8][32]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[kPStages][64][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[kPStages][32]>(smem_dyn + kOffNdmin);

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;
    const int r0_ld     = tid / 9;
    const int ch0_ld    = tid - r0_ld * 9;
    const bool full_m   = (bm_base + BM <= M);
    const bool full_n   = (bn_base + BN <= N);

    if constexpr (Aligned16 && kPStages == 2) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
            }
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
        }
    } else if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            prescale_q4k_tile_f2_hmma(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
            uint32_t sa_frag[kMTiles][2];
            load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
            load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 2B: Prefill V8 128x128 Block-Partitioned Fused Q4_K QKV (+ Gate)
 *   - 256 threads (2x4 warps), 64x32 warp tile, 1 CTA/SM, 80,384 B SMEM
 *   - Halves BOTH A and B DRAM traffic vs BM=64, BN=64 (168-200 CTAs on LFM3)
 * ========================================================================= */
template <bool Aligned16, bool PiggyGate16 = false>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_qkv_gate_128x128_kernel(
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
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;
    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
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
                if constexpr (PiggyGate16) {
                    return;
                } else {
                    if (!wgate_opt) return;
                    weights = wgate_opt; out_bf16 = out_gate_opt; bn_base = r2 * BN; N = dim_gate;
                }
            }
        }
    }

    const bool do_gate16 = PiggyGate16 && (bx == 0);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2; /* 0..1 */
    const int warp_n     = warp_id & 3;  /* 0..3 */
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB      = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs     = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2    = kOffWs + sizeof(float2) * 2 * 8 * (BN / 2);
    constexpr size_t kOffNdmin  = kOffMH2 + sizeof(uint32_t) * 2 * BN * 4;
    constexpr size_t kOffBG     = kOffNdmin + sizeof(float2) * 2 * (BN / 2); /* 87,040 B */
    constexpr size_t kOffWsg    = kOffBG + sizeof(BlockQ4_K) * 2 * 16;       /* 91,648 B */
    constexpr size_t kOffMGh2   = kOffWsg + sizeof(float2) * 2 * 8 * 8;      /* 92,672 B */
    constexpr size_t kOffNdming = kOffMGh2 + sizeof(uint32_t) * 2 * 16 * 4;  /* 93,184 B */
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    float acc_g[2][4];
    if constexpr (PiggyGate16) {
        acc_g[0][0] = 0.0f; acc_g[0][1] = 0.0f; acc_g[0][2] = 0.0f; acc_g[0][3] = 0.0f;
        acc_g[1][0] = 0.0f; acc_g[1][1] = 0.0f; acc_g[1][2] = 0.0f; acc_g[1][3] = 0.0f;
    }
    const int gm_w       = (warp_id >> 1) * 32;
    const int gn_w       = (warp_id & 1) * 8;
    const int grow0_base = gm_w + group_id;
    const int row0_base  = warp_m * 64 + group_id;
    const int r0_ld      = tid / 9;
    const int ch0_ld     = tid - r0_ld * 9;
    const bool full_m    = (bm_base + BM <= M);
    const bool full_n    = (bn_base + BN <= N);
    const bool full_g    = (dim_gate == 16);

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    load_b_tile_q4k_pre<true, 16, NTHREADS>(sm_bg[0], wgate_opt, 0, 0, dim_gate, nb_k256, tid, r0_ld, ch0_ld, full_g);
                }
            }
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg     = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    auto& sm_wsg    = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                    auto& sm_mg_h2  = *reinterpret_cast<uint32_t(*)[2][16][4]>(smem_dyn + kOffMGh2);
                    auto& sm_ndming = *reinterpret_cast<float2(*)[2][8]>(smem_dyn + kOffNdming);
                    prescale_q4k_bn16_t16(sm_bg[0], sm_wsg[0], sm_mg_h2[0], sm_ndming[0], tid);
                }
            }
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                if constexpr (PiggyGate16) {
                    if (do_gate16) {
                        auto& sm_bg = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                        load_b_tile_q4k_pre<true, 16, NTHREADS>(sm_bg[nxt], wgate_opt, 0, kb + 1, dim_gate, nb_k256, tid, r0_ld, ch0_ld, full_g);
                    }
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 0);
            uint32_t sag_frag[2][2];
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg  = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    auto& sm_wsg = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                    compute_q4k_half_mma_g16(sm_a[0], sm_bg[cur], sm_wsg[cur], acc_g,
                                             grow0_base, gn_w, group_id, tid_in_grp, 0);
                    load_q8_s_f16_half<2>(sm_a[0], sag_frag, grow0_base, 0, tid_in_grp);
                }
            }
            uint32_t sa_frag[4][2];
            load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
                if constexpr (PiggyGate16) {
                    if (do_gate16) {
                        auto& sm_bg     = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                        auto& sm_wsg    = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                        auto& sm_mg_h2  = *reinterpret_cast<uint32_t(*)[2][16][4]>(smem_dyn + kOffMGh2);
                        auto& sm_ndming = *reinterpret_cast<float2(*)[2][8]>(smem_dyn + kOffNdming);
                        prescale_q4k_bn16_t16(sm_bg[nxt], sm_wsg[nxt], sm_mg_h2[nxt], sm_ndming[nxt], tid);
                    }
                }
            }
            load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 1);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg     = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    auto& sm_wsg    = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                    auto& sm_mg_h2  = *reinterpret_cast<uint32_t(*)[2][16][4]>(smem_dyn + kOffMGh2);
                    auto& sm_ndming = *reinterpret_cast<float2(*)[2][8]>(smem_dyn + kOffNdming);
                    load_q8_s_f16_half<2>(sm_a[1], sag_frag, grow0_base, 1, tid_in_grp);
                    apply_q4k_hmma_bias_g16(sag_frag, sm_mg_h2[cur], sm_ndming[cur], acc_g, gn_w, group_id, tid_in_grp);
                    compute_q4k_half_mma_g16(sm_a[1], sm_bg[cur], sm_wsg[cur], acc_g,
                                             grow0_base, gn_w, group_id, tid_in_grp, 1);
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    load_b_tile_q4k<false, 16, NTHREADS>(sm_bg[cur], wgate_opt, 0, kb, dim_gate, nb_k256, tid);
                }
            }
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg     = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    auto& sm_wsg    = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                    auto& sm_mg_h2  = *reinterpret_cast<uint32_t(*)[2][16][4]>(smem_dyn + kOffMGh2);
                    auto& sm_ndming = *reinterpret_cast<float2(*)[2][8]>(smem_dyn + kOffNdming);
                    prescale_q4k_bn16_t16(sm_bg[cur], sm_wsg[0], sm_mg_h2[0], sm_ndming[0], tid);
                }
            }
            __syncthreads();
            uint32_t sa_frag[4][2];
            load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
            load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 0);
            apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
            compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                    row0_base, warp_n, group_id, tid_in_grp, 1);
            if constexpr (PiggyGate16) {
                if (do_gate16) {
                    auto& sm_bg     = *reinterpret_cast<BlockQ4_K(*)[2][16]>(smem_dyn + kOffBG);
                    auto& sm_wsg    = *reinterpret_cast<float2(*)[2][8][8]>(smem_dyn + kOffWsg);
                    auto& sm_mg_h2  = *reinterpret_cast<uint32_t(*)[2][16][4]>(smem_dyn + kOffMGh2);
                    auto& sm_ndming = *reinterpret_cast<float2(*)[2][8]>(smem_dyn + kOffNdming);
                    uint32_t sag_frag[2][2];
                    load_q8_s_f16_half<2>(sm_a[0], sag_frag, grow0_base, 0, tid_in_grp);
                    load_q8_s_f16_half<2>(sm_a[1], sag_frag, grow0_base, 1, tid_in_grp);
                    compute_q4k_half_mma_g16(sm_a[0], sm_bg[cur], sm_wsg[0], acc_g,
                                             grow0_base, gn_w, group_id, tid_in_grp, 0);
                    apply_q4k_hmma_bias_g16(sag_frag, sm_mg_h2[0], sm_ndming[0], acc_g, gn_w, group_id, tid_in_grp);
                    compute_q4k_half_mma_g16(sm_a[1], sm_bg[cur], sm_wsg[0], acc_g,
                                             grow0_base, gn_w, group_id, tid_in_grp, 1);
                }
            }
            __syncthreads();
        }
    }
    store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
    if constexpr (PiggyGate16) {
        if (do_gate16) {
            store_epilogue_bf16_g16(acc_g, out_gate_opt, bm_base, grow0_base, gn_w, tid_in_grp, M, dim_gate);
        }
    }
}

/* =========================================================================
 * Kernel 2B-SK (Wave 48D): Pure-Remainder Multi-Split Persistent Stream-K
 *   for Q4_K QKV(+Gate) 128x128 (e.g., LFM2 pp2048: 256 tiles, P=28, R=4,
 *   nb_k256=4 -> W=16 fragments <= 28 SMs <= 32 workspace slots, 1.0 MiB L2).
 *   SAFE for middle fragments (k_start in [1..nb_k256-1]): non-head CTAs
 *   publish to slot p and return; head CTA (k_start==0) merges s=1..nb_k256-1.
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_qkv_gate_128x128_sk_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const BlockQ4_K* __restrict__ wv_opt,
    const BlockQ4_K* __restrict__ wgate_opt,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v_opt,
    uint16_t*        __restrict__ out_gate_opt,
    float*           __restrict__ sk_partial,
    uint32_t*        __restrict__ sk_flags,
    int                           M,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           K,
    int                           tiles_q,
    int                           tiles_k,
    int                           tiles_v,
    int                           gx,
    int                           gy,
    int                           num_sms,
    int                           n_splits
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;
    const int p            = static_cast<int>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp_id      = tid >> 5;
    const int lane         = tid & 31;
    const int warp_m       = warp_id >> 2;
    const int warp_n       = warp_id & 3;
    const int group_id     = lane >> 2;
    const int tid_in_grp   = lane & 3;
    const int nb_k32       = K >> 5;
    const int nb_k256      = K >> 8;
    const int row0_base    = warp_m * 64 + group_id;
    const int r0_ld        = tid / 9;
    const int ch0_ld       = tid - r0_ld * 9;

    const int total_tiles  = gx * gy;
    const int dp_waves     = total_tiles / num_sms;
    const int dp_tiles     = dp_waves * num_sms;
    const int R            = total_tiles - dp_tiles;
    const int W            = R * n_splits;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * (BN / 2);
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * BN * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    for (int iter = 0; iter <= dp_waves; ++iter) {
        int lin = 0, k_start = 0, k_end = nb_k256;
        int t_rel = 0, split_id = 0;
        if (iter < dp_waves) {
            lin = iter * num_sms + p;
        } else {
            if (p >= W) break;
            t_rel    = p / n_splits;
            split_id = p - t_rel * n_splits;
            const int q   = nb_k256 / n_splits;
            const int rem = nb_k256 - q * n_splits;
            k_start  = split_id * q + min(split_id, rem);
            k_end    = k_start + q + ((split_id < rem) ? 1 : 0);
            lin      = dp_tiles + t_rel;
        }
        int bx = 0, by = 0;
        swizzle_lin_2d<4>(lin, gx, gy, bx, by);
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
                    if (!wgate_opt) continue;
                    weights = wgate_opt; out_bf16 = out_gate_opt; bn_base = r2 * BN; N = dim_gate;
                }
            }
        }
        const bool full_m = (bm_base + BM <= M);
        const bool full_n = (bn_base + BN <= N);

        float acc[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        if constexpr (Aligned16) {
            if (k_start < k_end) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], weights, bn_base, k_start, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, k_start, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
            }
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = (kb - k_start) & 1;
                const int nxt = cur ^ 1;
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
                if (kb + 1 < k_end) {
                    load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid, r0_ld, ch0_ld, full_n);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                if (kb + 1 < k_end) {
                    load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                    prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[nxt], sm_ws[nxt], sm_m_h2[nxt], sm_ndmin[nxt], tid);
                }
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[cur], sm_ndmin[cur], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[cur], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
            }
        } else {
            for (int kb = k_start; kb < k_end; ++kb) {
                const int cur = (kb - k_start) & 1;
                load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
                load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
                load_b_tile_q4k<false, BN, NTHREADS>(sm_b[cur], weights, bn_base, kb, N, nb_k256, tid);
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[cur], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[0], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 0);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc, warp_n, group_id, tid_in_grp);
                compute_q4k_half_mma_m4(sm_a[1], sm_b[cur], sm_ws[0], acc,
                                        row0_base, warp_n, group_id, tid_in_grp, 1);
                __syncthreads();
            }
        }

        if (iter < dp_waves) {
            store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
        } else {
            const int base_slot = t_rel * (n_splits - 1);
            if (split_id > 0) {
                sk_tail_publish(acc, sk_partial, sk_flags, base_slot + (split_id - 1), tid);
            } else {
                sk_head_wait_merge_multi_and_store(acc, sk_partial, sk_flags, out_bf16, base_slot, n_splits,
                                                   bm_base, bn_base, row0_base, warp_n, tid_in_grp, tid, M, N);
            }
        }
    }
}


/* =========================================================================
 * Kernel 3: Prefill V6 Fused INT8 TC Q4_K Gate + Up -> SiLU(Gate)*Up -> BlockQ8_1
 *   - Supports BM=32/64 (128t, 2x2 warps, 2 CTAs/SM) and BM=128 (256t, 4x2 warps, 1 CTA/SM)
 *   - BM=128 halves w_gate + w_up DRAM traffic vs BM=64 (63,488 B <= 102,400 B)
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 1 : 2)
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
    constexpr int NTHREADS = (BM == 128) ? 256 : 128;
    constexpr int kMTiles  = (BM == 32) ? 1 : 2;

    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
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

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    /* Wave 34: Register-direct subwarp4 epilogue removes sm_out[BM][65] alias & epilogue barrier! */
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * 32;
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * 64 * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][32]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][64][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][32]>(smem_dyn + kOffNdmin);

    float acc_g[kMTiles][4][4], acc_u[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc_g[mt][nt][0] = 0.0f; acc_g[mt][nt][1] = 0.0f; acc_g[mt][nt][2] = 0.0f; acc_g[mt][nt][3] = 0.0f;
            acc_u[mt][nt][0] = 0.0f; acc_u[mt][nt][1] = 0.0f; acc_u[mt][nt][2] = 0.0f; acc_u[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;
    const int r0_ld     = tid / 9;
    const int ch0_ld    = tid - r0_ld * 9;
    const bool full_m   = (bm_base + BM <= M);
    const bool full_n   = (bn_base + BN <= I);

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], w_gate, bn_base, 0, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            /* G1: prefetch w_up(kb) + A(kb, 1) overlapped with w_gate(kb) half=0. */
            load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[1], w_up, bn_base, kb, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 1: w_up(kb) + A(kb, 1) ready; both sm_a[0..1] resident */

            /* Overlap prescale(w_up) -> sm_ws[1]/sm_m_h2[1]/sm_ndmin[1] with compute(w_gate, half=1). */
            prescale_q4k_tile_f2_hmma(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads(); /* Bar 2: sm_ws[1]/sm_m_h2[1]/sm_ndmin[1] ready; both sm_a[0..1] still resident */

            /* G2a: hoist w_gate(kb+1) prefetch BEFORE fused dual bias (+20% overlap!). */
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], w_gate, bn_base, kb + 1, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            /* Wave 34: Fused dual bias shares 1x sa_frag load (-16 LDS/kb). */
            {
                uint32_t sa_frag[kMTiles][2];
                load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
            }
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 3: w_gate(kb+1) ready; sm_a[0] free */

            /* G2b: overlap A(kb+1, 0) + prescale(w_gate(kb+1)) with w_up half=1. */
            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            }
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 4: A(kb+1, 0) + sm_ws[0] ready; sm_a[1], sm_b[1], sm_ws[1] free */
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[0], w_gate, bn_base, kb, I, nb_k256, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[1], w_up,   bn_base, kb, I, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f2_hmma(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            prescale_q4k_tile_f2_hmma(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
            __syncthreads();
            {
                uint32_t sa_frag[kMTiles][2];
                load_q8_s_f16_half<kMTiles>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<kMTiles>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                apply_q4k_hmma_bias<kMTiles, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
            }
            compute_q4k_half_mma<kMTiles, false>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles, false>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            compute_q4k_half_mma<kMTiles, false>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles, false>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }

    const int n_q8_i  = I >> 5;
    const int sb_col  = (bn_base >> 5) + warp_n;
    const bool has_sb = (bn_base + warp_n * 32 + 32 <= I);
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = bm_base + row0_base + mt * 16;
        const int r1 = r0 + 8;
        float v0[8], v1[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            v0[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][0]) * acc_u[mt][nt][0];
            v0[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][1]) * acc_u[mt][nt][1];
            v1[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][2]) * acc_u[mt][nt][2];
            v1[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][3]) * acc_u[mt][nt][3];
        }
        ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
            v0, tid_in_grp, (r0 < M) && has_sb,
            out_q8 + static_cast<int64_t>(r0) * n_q8_i + sb_col);
        ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
            v1, tid_in_grp, (r1 < M) && has_sb,
            out_q8 + static_cast<int64_t>(r1) * n_q8_i + sb_col);
    }
}

/* =========================================================================
 * Kernel 3B: Prefill V6 Fused 128x128 INT8 TC Q4_K SwiGLU -> BlockQ8_1
 *   - 256 threads (2x4 warps), 64x32 warp tile, 1 CTA/SM -> 255 regs/t budget
 *   - Halves BOTH A and (w_gate + w_up) DRAM traffic vs BM=64, BN=64
 *   - SMEM = 36,864 (sm_a / sm_out[64][129] union) + 36,864 + 16,384 = 90,112 B
 *   - Two-phase bank-free epilogue handles rows [0..63] then [64..127]
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_swiglu_128x128_q8_1_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    BlockQ8_1*       __restrict__ out_q8,
    int                           M,
    int                           I,
    int                           K
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;

    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base    = by * BM;
    const int bn_base    = bx * BN;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2; /* 0..1 */
    const int warp_n     = warp_id & 3;  /* 0..3 */
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    /* Wave 33 P2: Register-direct subwarp4 epilogue removes sm_out[64][129] alias & 2 barriers! */
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * 64;
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * 128 * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    float acc_g[4][4][4], acc_u[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc_g[mt][nt][0] = 0.0f; acc_g[mt][nt][1] = 0.0f; acc_g[mt][nt][2] = 0.0f; acc_g[mt][nt][3] = 0.0f;
            acc_u[mt][nt][0] = 0.0f; acc_u[mt][nt][1] = 0.0f; acc_u[mt][nt][2] = 0.0f; acc_u[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * 64 + group_id;
    const int r0_ld     = tid / 9;
    const int ch0_ld    = tid - r0_ld * 9;
    const bool full_m   = (bm_base + BM <= M);
    const bool full_n   = (bn_base + BN <= I);

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k_pre<true, BN, NTHREADS, false>(sm_b[0], w_gate, bn_base, 0, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            load_b_tile_q4k_pre<true, BN, NTHREADS, false>(sm_b[1], w_up, bn_base, kb, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma_m4<true>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 1: w_up(kb) + A(kb, 1) ready; both sm_a[0..1] resident */

            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
            compute_q4k_half_mma_m4<true>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads(); /* Bar 2: sm_ws[1]/sm_m_h2[1]/sm_ndmin[1] ready; both sm_a[0..1] still resident */

            /* Wave 34: Hoist w_gate(kb+1) prefetch BEFORE fused dual bias (+20% overlap!). */
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k_pre<true, BN, NTHREADS, false>(sm_b[0], w_gate, bn_base, kb + 1, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            /* Wave 33 P2: Fused dual bias shares 1x sa_frag load (-16 LDS/kb). */
            {
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
            }
            compute_q4k_half_mma_m4<true>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 3: w_gate(kb+1) ready; sm_a[0] free */

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            }
            compute_q4k_half_mma_m4<true>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 4 */
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[0], w_gate, bn_base, kb, I, nb_k256, tid);
            load_b_tile_q4k<false, BN, NTHREADS>(sm_b[1], w_up,   bn_base, kb, I, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
            prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
            __syncthreads();
            {
                uint32_t sa_frag[4][2];
                load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
            }
            compute_q4k_half_mma_m4<false>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                           row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma_m4<false>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                           row0_base, warp_n, group_id, tid_in_grp, 1);
            compute_q4k_half_mma_m4<false>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                           row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma_m4<false>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                           row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }

    const int n_q8_i  = I >> 5;
    const int sb_col  = (bn_base >> 5) + warp_n;
    const bool has_sb = (bn_base + warp_n * 32 + 32 <= I);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = bm_base + warp_m * 64 + mt * 16 + group_id;
        {
            float v0[8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                v0[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][0]) * acc_u[mt][nt][0];
                v0[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][1]) * acc_u[mt][nt][1];
            }
            ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                v0, tid_in_grp, (r0 < M) && has_sb,
                out_q8 + static_cast<int64_t>(r0) * n_q8_i + sb_col);
        }
        const int r1 = r0 + 8;
        {
            float v1[8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                v1[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][2]) * acc_u[mt][nt][2];
                v1[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][3]) * acc_u[mt][nt][3];
            }
            ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                v1, tid_in_grp, (r1 < M) && has_sb,
                out_q8 + static_cast<int64_t>(r1) * n_q8_i + sb_col);
        }
    }
}

/* =========================================================================
 * Wave 54A: Pure-Remainder Multi-Split Stream-K SwiGLU 128x128 (Q4_K Gate+Up -> Q8_1)
 *   - Uses SplitMt2=true + serialized v0/v1 epilogue for STACK:0 headroom.
 *   - Single-flag dual-partial slot packing in existing 2 MiB d_sk_partial_ (32 slots):
 *       pair   = t_rel * (n_splits - 1) + (split_id - 1)   (0 <= pair < 16)
 *       slot_g = 2 * pair,  slot_u = 2 * pair + 1          (0 <= slot < 32)
 *     1 __threadfence() + 1 release/acquire flag (sk_flags[pair]) per non-head split.
 * ========================================================================= */
static inline int choose_swiglu_rem_splits(int R, int nb_k256, int num_sms) {
    if (R <= 0 || nb_k256 < 2 || num_sms < 2) return 0;
    /* Wave 54A isolated A/B: R=8, nb_k256=4 (K=1024, lfm2_sw_m1024) ns=2 regressed 0.9856x (1/5);
     * all 5 other shapes (R=4/nbK=4 ns=4, R=4/nbK=8 ns=4, R=8/nbK=8 ns=3, R=12/nbK=8 ns=2) won 4/5-5/5. */
    if (nb_k256 <= 4 && R > 4) return 0;
    int ns_max = num_sms / R;
    if (ns_max > nb_k256) ns_max = nb_k256;
    const int ns_slot = 1 + (16 / R);
    if (ns_max > ns_slot) ns_max = ns_slot;
    if (ns_max < 2) return 0;
    int best_ns = 0;
    int best_ceil = nb_k256 + 1;
    for (int ns = 2; ns <= ns_max; ++ns) {
        const int c = (nb_k256 + ns - 1) / ns;
        if (c < best_ceil) {
            best_ceil = c;
            best_ns = ns;
        }
    }
    return best_ns;
}

__device__ __forceinline__ void store_swiglu_128x128_q8_1_epilogue(
    const float (&acc_g)[4][4][4],
    const float (&acc_u)[4][4][4],
    BlockQ8_1*   out_q8,
    int          bm_base,
    int          bn_base,
    int          warp_m,
    int          warp_n,
    int          group_id,
    int          tid_in_grp,
    int          M,
    int          I
) {
    const int n_q8_i  = I >> 5;
    const int sb_col  = (bn_base >> 5) + warp_n;
    const bool has_sb = (bn_base + warp_n * 32 + 32 <= I);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = bm_base + warp_m * 64 + mt * 16 + group_id;
        {
            float v0[8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                v0[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][0]) * acc_u[mt][nt][0];
                v0[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][1]) * acc_u[mt][nt][1];
            }
            ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                v0, tid_in_grp, (r0 < M) && has_sb,
                out_q8 + static_cast<int64_t>(r0) * n_q8_i + sb_col);
        }
        const int r1 = r0 + 8;
        {
            float v1[8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                v1[nt * 2 + 0] = fast_silu_prefill_f32(acc_g[mt][nt][2]) * acc_u[mt][nt][2];
                v1[nt * 2 + 1] = fast_silu_prefill_f32(acc_g[mt][nt][3]) * acc_u[mt][nt][3];
            }
            ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                v1, tid_in_grp, (r1 < M) && has_sb,
                out_q8 + static_cast<int64_t>(r1) * n_q8_i + sb_col);
        }
    }
}

__device__ __forceinline__ void sk_tail_publish_dual(
    const float (&acc_g)[4][4][4],
    const float (&acc_u)[4][4][4],
    float*       sk_partial,
    uint32_t*    sk_flags,
    int          pair,
    int          tid
) {
    float4* dst_g = reinterpret_cast<float4*>(
        sk_partial + static_cast<size_t>(2 * pair) * (128u * 128u));
    float4* dst_u = reinterpret_cast<float4*>(
        sk_partial + static_cast<size_t>(2 * pair + 1) * (128u * 128u));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int idx = (mt * 4 + nt) * 256 + tid;
            dst_g[idx] = make_float4(acc_g[mt][nt][0], acc_g[mt][nt][1], acc_g[mt][nt][2], acc_g[mt][nt][3]);
            dst_u[idx] = make_float4(acc_u[mt][nt][0], acc_u[mt][nt][1], acc_u[mt][nt][2], acc_u[mt][nt][3]);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::st_release_gpu_u32(&sk_flags[pair], 1u);
#else
        __threadfence();
        atomicExch(&sk_flags[pair], 1u);
#endif
    }
    __syncthreads();
}

__device__ __forceinline__ void sk_head_wait_merge_dual_and_store(
    float      (&acc_g)[4][4][4],
    float      (&acc_u)[4][4][4],
    float*       sk_partial,
    uint32_t*    sk_flags,
    BlockQ8_1*   out_q8,
    int          base_pair,
    int          n_splits,
    int          bm_base,
    int          bn_base,
    int          warp_m,
    int          warp_n,
    int          group_id,
    int          tid_in_grp,
    int          tid,
    int          M,
    int          I
) {
    for (int s = 1; s < n_splits; ++s) {
        const int pair = base_pair + (s - 1);
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            while (ult::ptx::ld_acquire_gpu_u32(&sk_flags[pair]) == 0u) {}
            ult::ptx::st_release_gpu_u32(&sk_flags[pair], 0u);
#else
            while (atomicAdd(&sk_flags[pair], 0u) == 0u) {}
            atomicExch(&sk_flags[pair], 0u);
#endif
        }
        __syncthreads();
        const float4* src_g = reinterpret_cast<const float4*>(
            sk_partial + static_cast<size_t>(2 * pair) * (128u * 128u));
        const float4* src_u = reinterpret_cast<const float4*>(
            sk_partial + static_cast<size_t>(2 * pair + 1) * (128u * 128u));
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int idx = (mt * 4 + nt) * 256 + tid;
                const float4 pg = __ldcg(&src_g[idx]);
                const float4 pu = __ldcg(&src_u[idx]);
                acc_g[mt][nt][0] += pg.x;
                acc_g[mt][nt][1] += pg.y;
                acc_g[mt][nt][2] += pg.z;
                acc_g[mt][nt][3] += pg.w;
                acc_u[mt][nt][0] += pu.x;
                acc_u[mt][nt][1] += pu.y;
                acc_u[mt][nt][2] += pu.z;
                acc_u[mt][nt][3] += pu.w;
            }
        }
    }
    store_swiglu_128x128_q8_1_epilogue(acc_g, acc_u, out_q8, bm_base, bn_base,
                                       warp_m, warp_n, group_id, tid_in_grp, M, I);
    __syncthreads();
}

template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q4k_swiglu_128x128_q8_1_sk_rem_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    BlockQ8_1*       __restrict__ out_q8,
    float*           __restrict__ sk_partial,
    uint32_t*        __restrict__ sk_flags,
    int                           M,
    int                           I,
    int                           K,
    int                           gx,
    int                           gy,
    int                           num_sms,
    int                           n_splits
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;
    const int p            = static_cast<int>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp_id      = tid >> 5;
    const int lane         = tid & 31;
    const int warp_m       = warp_id >> 2;
    const int warp_n       = warp_id & 3;
    const int group_id     = lane >> 2;
    const int tid_in_grp   = lane & 3;
    const int nb_k32       = K >> 5;
    const int nb_k256      = K >> 8;
    const int row0_base    = warp_m * 64 + group_id;
    const int r0_ld        = tid / 9;
    const int ch0_ld       = tid - r0_ld * 9;

    const int total_tiles  = gx * gy;
    const int dp_waves     = total_tiles / num_sms;
    const int dp_tiles     = dp_waves * num_sms;
    const int R            = total_tiles - dp_tiles;
    const int W            = R * n_splits;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffB     = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffWs    = kOffB + sizeof(BlockQ4_K) * 2 * BN;
    constexpr size_t kOffMH2   = kOffWs + sizeof(float2) * 2 * 8 * 64;
    constexpr size_t kOffNdmin = kOffMH2 + sizeof(uint32_t) * 2 * 128 * 4;
    auto& sm_a     = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_b     = *reinterpret_cast<BlockQ4_K(*)[2][BN]>(smem_dyn + kOffB);
    auto& sm_ws    = *reinterpret_cast<float2(*)[2][8][64]>(smem_dyn + kOffWs);
    auto& sm_m_h2  = *reinterpret_cast<uint32_t(*)[2][128][4]>(smem_dyn + kOffMH2);
    auto& sm_ndmin = *reinterpret_cast<float2(*)[2][64]>(smem_dyn + kOffNdmin);

    for (int iter = 0; iter <= dp_waves; ++iter) {
        int lin = 0, k_start = 0, k_end = nb_k256;
        int t_rel = 0, split_id = 0;
        if (iter < dp_waves) {
            lin = iter * num_sms + p;
        } else {
            if (p >= W) break;
            t_rel    = p / n_splits;
            split_id = p - t_rel * n_splits;
            const int q   = nb_k256 / n_splits;
            const int rem = nb_k256 - q * n_splits;
            k_start  = split_id * q + min(split_id, rem);
            k_end    = k_start + q + ((split_id < rem) ? 1 : 0);
            lin      = dp_tiles + t_rel;
        }
        int bx = 0, by = 0;
        swizzle_lin_2d<4>(lin, gx, gy, bx, by);
        const int bm_base = by * BM;
        const int bn_base = bx * BN;
        const bool full_m = (bm_base + BM <= M);
        const bool full_n = (bn_base + BN <= I);

        float acc_g[4][4][4], acc_u[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc_g[mt][nt][0] = 0.0f; acc_g[mt][nt][1] = 0.0f; acc_g[mt][nt][2] = 0.0f; acc_g[mt][nt][3] = 0.0f;
                acc_u[mt][nt][0] = 0.0f; acc_u[mt][nt][1] = 0.0f; acc_u[mt][nt][2] = 0.0f; acc_u[mt][nt][3] = 0.0f;
            }
        }

        if constexpr (Aligned16) {
            if (k_start < k_end) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], w_gate, bn_base, k_start, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, k_start, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                __syncthreads();
            }
            for (int kb = k_start; kb < k_end; ++kb) {
                load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[1], w_up, bn_base, kb, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                compute_q4k_half_mma_m4<true, true>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                                    row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();

                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
                compute_q4k_half_mma_m4<true, true>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                                    row0_base, warp_n, group_id, tid_in_grp, 1);
                __syncthreads();

                if (kb + 1 < k_end) {
                    load_b_tile_q4k_pre<true, BN, NTHREADS>(sm_b[0], w_gate, bn_base, kb + 1, I, nb_k256, tid, r0_ld, ch0_ld, full_n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                }
                {
                    uint32_t sa_frag[4][2];
                    load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                    load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                    apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                    apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
                }
                compute_q4k_half_mma_m4<true, true>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                                    row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();

                if (kb + 1 < k_end) {
                    load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                    prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                }
                compute_q4k_half_mma_m4<true, true>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                                    row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();
            }
        } else {
            for (int kb = k_start; kb < k_end; ++kb) {
                load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
                load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
                load_b_tile_q4k<false, BN, NTHREADS>(sm_b[0], w_gate, bn_base, kb, I, nb_k256, tid);
                load_b_tile_q4k<false, BN, NTHREADS>(sm_b[1], w_up,   bn_base, kb, I, nb_k256, tid);
                __syncthreads();
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[0], sm_ws[0], sm_m_h2[0], sm_ndmin[0], tid);
                prescale_q4k_tile_f2_hmma_bn128_t256(sm_b[1], sm_ws[1], sm_m_h2[1], sm_ndmin[1], tid);
                __syncthreads();
                {
                    uint32_t sa_frag[4][2];
                    load_q8_s_f16_half<4>(sm_a[0], sa_frag, row0_base, 0, tid_in_grp);
                    load_q8_s_f16_half<4>(sm_a[1], sa_frag, row0_base, 1, tid_in_grp);
                    apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[0], sm_ndmin[0], acc_g, warp_n, group_id, tid_in_grp);
                    apply_q4k_hmma_bias<4, BN>(sa_frag, sm_m_h2[1], sm_ndmin[1], acc_u, warp_n, group_id, tid_in_grp);
                }
                compute_q4k_half_mma_m4<false, true>(sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                                     row0_base, warp_n, group_id, tid_in_grp, 0);
                compute_q4k_half_mma_m4<false, true>(sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                                     row0_base, warp_n, group_id, tid_in_grp, 1);
                compute_q4k_half_mma_m4<false, true>(sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                                     row0_base, warp_n, group_id, tid_in_grp, 0);
                compute_q4k_half_mma_m4<false, true>(sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                                     row0_base, warp_n, group_id, tid_in_grp, 1);
                __syncthreads();
            }
        }

        if (iter < dp_waves) {
            store_swiglu_128x128_q8_1_epilogue(acc_g, acc_u, out_q8, bm_base, bn_base,
                                               warp_m, warp_n, group_id, tid_in_grp, M, I);
        } else {
            const int base_pair = t_rel * (n_splits - 1);
            if (split_id > 0) {
                sk_tail_publish_dual(acc_g, acc_u, sk_partial, sk_flags, base_pair + (split_id - 1), tid);
            } else {
                sk_head_wait_merge_dual_and_store(acc_g, acc_u, sk_partial, sk_flags, out_q8,
                                                  base_pair, n_splits, bm_base, bn_base,
                                                  warp_m, warp_n, group_id, tid_in_grp, tid, M, I);
            }
        }
    }
}

/* =========================================================================
 * Kernel 4: Prefill V6 ql/qh-Reuse + Compile-Time Unrolled + Packed sm_sc4
 *   INT32 Scale-Folded INT8 TC GEMM (Q6_K_SoA x Q8_1)
 *   - 4x fewer sm_qh loads, 2x fewer sm_ql loads, 4x fewer sm_sc LDS (1 LDS.32)
 *   - Compile-time HalfIdx/pair constants eliminate dynamic IMAD/SHF
 *   - Supports BM=32 (128t, 3 blk/SM), BM=64 (128t, 2 blk/SM), BM=128 (256t, 1 blk/SM)
 * ========================================================================= */
/* Wave 30 (Prefill V8): Exact 0x4B400000 pre-scale C-magic + packed float4 sm_ws.
 * Eliminates ALL 256 XU-pipe I2FP.F32.S32, ALL 1,024 scale IMADs, and kb_acc (-64 regs!).
 * |d0|, |d1| <= 16*32*127 = 65,024 << 2^22 -> 0-ULP exact before multiplying by dw*sc! */
template <int kMTiles, int HalfIdx>
__device__ __forceinline__ void compute_q6k_half_mma_reuse(
    const SmemAHalfRow* sm_a_cur,
    const uint8_t       (&sm_ql_cur)[64][128],
    const uint8_t       (&sm_qh_cur)[32][128],
    const float4        (&sm_ws)[8][32],
    float               (&acc)[kMTiles][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp
) {
    constexpr int32_t kMagicI32 = 0x4B400000; /* 12582912.0f = 3 * 2^22 */
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};

    const int bo0     = tid_in_grp * 4;
    const int bo1     = 16 + tid_in_grp * 4;
    const int qh_base = HalfIdx * 32;
    const int qh_ch0  = (qh_base + bo0) >> 4;
    const int qh_in0  = (qh_base + bo0) & 15;
    const int qh_ch1  = (qh_base + bo1) >> 4;
    const int qh_in1  = (qh_base + bo1) & 15;

    /* Step A: Load qh ONCE across all 4 qgrp (4x fewer sm_qh LDS.32). */
    uint32_t qh0_c[4], qh1_c[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_b_row  = warp_n * 32 + nt * 8 + group_id;
        const int p        = n_b_row >> 1;
        const int qh_swiz0 = (((n_b_row & 1) << 2) | qh_ch0) ^ (p & 3);
        const int qh_swiz1 = (((n_b_row & 1) << 2) | qh_ch1) ^ (p & 3);
        qh0_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz0 << 4) + qh_in0);
        qh1_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz1 << 4) + qh_in1);
    }

    /* Step B: Process (qgrp=pair, qgrp=pair+2) sharing the exact same sm_ql words (2x fewer sm_ql LDS.32). */
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int ql_base  = HalfIdx * 64 + pair * 32;
        const int ql_ch0   = (ql_base + bo0) >> 4;
        const int ql_in0   = (ql_base + bo0) & 15;
        const int ql_ch1   = (ql_base + bo1) >> 4;
        const int ql_in1   = (ql_base + bo1) & 15;
        const int sg_a     = HalfIdx * 4 + pair;
        const int sg_b     = HalfIdx * 4 + pair + 2;

        float da0_a[kMTiles], da1_a[kMTiles], b0_a[kMTiles], b1_a[kMTiles];
        uint32_t fa0_a[kMTiles][2], fa1_a[kMTiles][2];
        float da0_b[kMTiles], da1_b[kMTiles], b0_b[kMTiles], b1_b[kMTiles];
        uint32_t fa0_b[kMTiles][2], fa1_b[kMTiles][2];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int r0 = row0_base + mt * 16;
            const int r1 = r0 + 8;
            const BlockQ8_1& a0a = sm_a_cur[r0].blk[pair];
            const BlockQ8_1& a1a = sm_a_cur[r1].blk[pair];
            da0_a[mt] = ult::f16_to_f32(a0a.d_f16);
            da1_a[mt] = ult::f16_to_f32(a1a.d_f16);
            b0_a[mt]  = kNegMagic * da0_a[mt];
            b1_a[mt]  = kNegMagic * da1_a[mt];
            const uint32_t* a0au = reinterpret_cast<const uint32_t*>(a0a.qs);
            const uint32_t* a1au = reinterpret_cast<const uint32_t*>(a1a.qs);
            fa0_a[mt][0] = a0au[tid_in_grp];
            fa0_a[mt][1] = a1au[tid_in_grp];
            fa1_a[mt][0] = a0au[4 + tid_in_grp];
            fa1_a[mt][1] = a1au[4 + tid_in_grp];

            const BlockQ8_1& a0b = sm_a_cur[r0].blk[pair + 2];
            const BlockQ8_1& a1b = sm_a_cur[r1].blk[pair + 2];
            da0_b[mt] = ult::f16_to_f32(a0b.d_f16);
            da1_b[mt] = ult::f16_to_f32(a1b.d_f16);
            b0_b[mt]  = kNegMagic * da0_b[mt];
            b1_b[mt]  = kNegMagic * da1_b[mt];
            const uint32_t* a0bu = reinterpret_cast<const uint32_t*>(a0b.qs);
            const uint32_t* a1bu = reinterpret_cast<const uint32_t*>(a1b.qs);
            fa0_b[mt][0] = a0bu[tid_in_grp];
            fa0_b[mt][1] = a1bu[tid_in_grp];
            fa1_b[mt][0] = a0bu[4 + tid_in_grp];
            fa1_b[mt][1] = a1bu[4 + tid_in_grp];
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base = warp_n * 32 + nt * 8;
            const int n_b_row     = n_tile_base + group_id;
            const int pair_col    = (n_tile_base >> 1) + tid_in_grp;

            const int ql_swiz0 = ql_ch0 ^ (n_b_row & 7);
            const int ql_swiz1 = ql_ch1 ^ (n_b_row & 7);
            const uint32_t ql0_v = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz0 << 4) + ql_in0);
            const uint32_t ql1_v = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz1 << 4) + ql_in1);
            const uint32_t qh0_v = qh0_c[nt];
            const uint32_t qh1_v = qh1_c[nt];

            /* qgrp_a: low nibble (ql_shift=0), Wave 33/34 IADD3 + shift fold */
            const uint32_t fb0_a[1] = { (pair == 0)
                ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v, qh0_v)
                : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql0_v, qh0_v) };
            const uint32_t fb1_a[1] = { (pair == 0)
                ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql1_v, qh1_v)
                : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v, qh1_v) };
            const float4 ws_a = sm_ws[sg_a][pair_col];

#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                int32_t d0[4], d1[4];
                safe_mma_m16n8k16_s8(d0, fa0_a[mt], fb0_a, c_magic);
                safe_mma_m16n8k16_s8(d1, fa1_a[mt], fb1_a, c_magic);
                const float df00 = fmaf(__int_as_float(d0[0]), da0_a[mt], b0_a[mt]);
                const float df01 = fmaf(__int_as_float(d0[1]), da0_a[mt], b0_a[mt]);
                const float df02 = fmaf(__int_as_float(d0[2]), da1_a[mt], b1_a[mt]);
                const float df03 = fmaf(__int_as_float(d0[3]), da1_a[mt], b1_a[mt]);
                const float df10 = fmaf(__int_as_float(d1[0]), da0_a[mt], b0_a[mt]);
                const float df11 = fmaf(__int_as_float(d1[1]), da0_a[mt], b0_a[mt]);
                const float df12 = fmaf(__int_as_float(d1[2]), da1_a[mt], b1_a[mt]);
                const float df13 = fmaf(__int_as_float(d1[3]), da1_a[mt], b1_a[mt]);
                acc[mt][nt][0] = fmaf(ws_a.x, df00, fmaf(ws_a.z, df10, acc[mt][nt][0]));
                acc[mt][nt][1] = fmaf(ws_a.y, df01, fmaf(ws_a.w, df11, acc[mt][nt][1]));
                acc[mt][nt][2] = fmaf(ws_a.x, df02, fmaf(ws_a.z, df12, acc[mt][nt][2]));
                acc[mt][nt][3] = fmaf(ws_a.y, df03, fmaf(ws_a.w, df13, acc[mt][nt][3]));
            }

            /* qgrp_b: high nibble (ql_shift=4), Wave 33/34 IADD3 + shift fold */
            const uint32_t fb0_b[1] = { (pair == 0)
                ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v, qh0_v)
                : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql0_v, qh0_v) };
            const uint32_t fb1_b[1] = { (pair == 0)
                ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql1_v, qh1_v)
                : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v, qh1_v) };
            const float4 ws_b = sm_ws[sg_b][pair_col];

#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                int32_t d0[4], d1[4];
                safe_mma_m16n8k16_s8(d0, fa0_b[mt], fb0_b, c_magic);
                safe_mma_m16n8k16_s8(d1, fa1_b[mt], fb1_b, c_magic);
                const float df00 = fmaf(__int_as_float(d0[0]), da0_b[mt], b0_b[mt]);
                const float df01 = fmaf(__int_as_float(d0[1]), da0_b[mt], b0_b[mt]);
                const float df02 = fmaf(__int_as_float(d0[2]), da1_b[mt], b1_b[mt]);
                const float df03 = fmaf(__int_as_float(d0[3]), da1_b[mt], b1_b[mt]);
                const float df10 = fmaf(__int_as_float(d1[0]), da0_b[mt], b0_b[mt]);
                const float df11 = fmaf(__int_as_float(d1[1]), da0_b[mt], b0_b[mt]);
                const float df12 = fmaf(__int_as_float(d1[2]), da1_b[mt], b1_b[mt]);
                const float df13 = fmaf(__int_as_float(d1[3]), da1_b[mt], b1_b[mt]);
                acc[mt][nt][0] = fmaf(ws_b.x, df00, fmaf(ws_b.z, df10, acc[mt][nt][0]));
                acc[mt][nt][1] = fmaf(ws_b.y, df01, fmaf(ws_b.w, df11, acc[mt][nt][1]));
                acc[mt][nt][2] = fmaf(ws_b.x, df02, fmaf(ws_b.z, df12, acc[mt][nt][2]));
                acc[mt][nt][3] = fmaf(ws_b.y, df03, fmaf(ws_b.w, df13, acc[mt][nt][3]));
            }
        }
    }
}

template <int BM, bool Aligned16>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 1 : ((BM == 64) ? 2 : 3))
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
    constexpr int NTHREADS = (BM == 128) ? 256 : 128;
    constexpr int kMTiles  = (BM == 32) ? 1 : 2;
    constexpr int kAStages = (BM == 32) ? 1 : 2; /* BM=32: 30,464 B (3 CTAs/SM); BM=128: 62,720 B (1 CTA/SM) */

    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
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

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffQl = sizeof(SmemAHalfRow) * kAStages * BM;
    constexpr size_t kOffQh = kOffQl + sizeof(uint8_t) * 2 * BN * 128;
    constexpr size_t kOffWs = kOffQh + sizeof(uint8_t) * 2 * (BN / 2) * 128;
    auto& sm_a  = *reinterpret_cast<SmemAHalfRow(*)[kAStages][BM]>(smem_dyn);
    auto& sm_ql = *reinterpret_cast<uint8_t(*)[2][BN][128]>(smem_dyn + kOffQl);
    auto& sm_qh = *reinterpret_cast<uint8_t(*)[2][BN / 2][128]>(smem_dyn + kOffQh);
    auto& sm_ws = *reinterpret_cast<float4(*)[8][32]>(smem_dyn + kOffWs);

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;
    const int r0_ld     = (kAStages == 2 && Aligned16) ? (tid / 9) : 0;
    const int ch0_ld    = (kAStages == 2 && Aligned16) ? (tid - r0_ld * 9) : 0;
    const bool full_m   = (kAStages == 2 && Aligned16) ? (bm_base + BM <= M) : false;
    const bool full_n   = (Aligned16 && BN == 64 && NTHREADS == 128) ? (bn_base + BN <= N) : false;

    const uint32_t qh_plane_off = static_cast<uint32_t>(nb_k256) * 128u;
    const uint32_t sc_plane_off = static_cast<uint32_t>(nb_k256) * 192u;
    const uint32_t d_plane_off  = static_cast<uint32_t>(nb_k256) * 208u;

    auto issue_load_q6_b = [&](int buf_idx, int kb_idx) {
        if constexpr (Aligned16 && BN == 64 && NTHREADS == 128) {
            if (full_n) {
                const int r0_ql   = tid >> 3;
                const int ch_ql   = tid & 7;
                const int ch_swiz = ch_ql ^ (r0_ql & 7);
                const size_t row_step_16 = static_cast<size_t>(16) * row_stride;
                const uint8_t* src_ql = weights_soa + static_cast<size_t>(bn_base + r0_ql) * row_stride +
                                        static_cast<size_t>(kb_idx) * 128u + ch_ql * 16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint8_t* dst = sm_ql[buf_idx][r0_ql + i * 16] + ch_swiz * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src_ql);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src_ql);
#endif
                    src_ql += row_step_16;
                }
                const int r0_qh   = tid >> 2;
                const int ch_qh   = tid & 3;
                const int p0_qh   = r0_qh >> 1;
                const int c8_swiz = (((r0_qh & 1) << 2) | ch_qh) ^ (p0_qh & 3);
                const size_t row_step_32 = static_cast<size_t>(32) * row_stride;
                const uint8_t* src_qh = weights_soa + static_cast<size_t>(bn_base + r0_qh) * row_stride +
                                        qh_plane_off + static_cast<size_t>(kb_idx) * 64u + ch_qh * 16;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint8_t* dst = sm_qh[buf_idx][p0_qh + i * 16] + c8_swiz * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src_qh);
#else
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src_qh);
#endif
                    src_qh += row_step_32;
                }
                return;
            }
        }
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

    auto stage_q6_scales_packed = [&](int kb_idx) {
        const int r  = tid & 63;
        const int g  = tid >> 6;
        const int gn = bn_base + r;
        if constexpr (NTHREADS == 128) {
            const int s0 = g * 8;
            uint2 sc_u2 = make_uint2(0u, 0u);
            float dw    = 0.0f;
            if (gn < N) {
                const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                sc_u2 = __ldg(reinterpret_cast<const uint2*>(row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u + s0));
                dw    = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx));
            }
            const uint32_t sc_x0 = sc_u2.x ^ 0x80808080u;
            const uint32_t sc_x1 = sc_u2.y ^ 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wx = (k < 2) ? sc_x0 : sc_x1;
                const uint32_t bi = static_cast<uint32_t>((k & 1) * 2);
                const float w0  = dw * (__uint_as_float(__byte_perm(wx, 0x4B000000u, 0x7650u + bi)) - 8388736.0f);
                const float w1  = dw * (__uint_as_float(__byte_perm(wx, 0x4B000000u, 0x7651u + bi)) - 8388736.0f);
                const float w0o = __shfl_down_sync(0xffffffffu, w0, 1);
                const float w1o = __shfl_down_sync(0xffffffffu, w1, 1);
                if ((r & 1) == 0) {
                    sm_ws[g * 4 + k][r >> 1] = make_float4(w0, w0o, w1, w1o);
                }
            }
        } else {
            const int s0 = g * 4;
            uint32_t sc_u1 = 0u;
            float dw       = 0.0f;
            if (gn < N) {
                const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                sc_u1 = __ldg(reinterpret_cast<const uint32_t*>(row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u + s0));
                dw    = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx));
            }
            const uint32_t sc_x = sc_u1 ^ 0x80808080u;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t bi = static_cast<uint32_t>(k * 2);
                const float w0  = dw * (__uint_as_float(__byte_perm(sc_x, 0x4B000000u, 0x7650u + bi)) - 8388736.0f);
                const float w1  = dw * (__uint_as_float(__byte_perm(sc_x, 0x4B000000u, 0x7651u + bi)) - 8388736.0f);
                const float w0o = __shfl_down_sync(0xffffffffu, w0, 1);
                const float w1o = __shfl_down_sync(0xffffffffu, w1, 1);
                if ((r & 1) == 0) {
                    sm_ws[g * 2 + k][r >> 1] = make_float4(w0, w0o, w1, w1o);
                }
            }
        }
    };

    if (nb_k256 > 0) {
        issue_load_q6_b(0, 0);
        if constexpr (kAStages == 2 && Aligned16) {
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if constexpr (kAStages == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            load_a_half_q8_sync<BM, Aligned16>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            stage_q6_scales_packed(kb);
            __syncthreads();
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse<kMTiles, 0>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
            load_a_half_q8_sync<BM, Aligned16>(sm_a[0], activations, bm_base, kb, 1, M, nb_k32, tid);
            __syncthreads();
            compute_q6k_half_mma_reuse<kMTiles, 1>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
        } else if constexpr (Aligned16) {
            load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            stage_q6_scales_packed(kb);
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            compute_q6k_half_mma_reuse<kMTiles, 0>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse<kMTiles, 1>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            stage_q6_scales_packed(kb);
            __syncthreads();
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse<kMTiles, 0>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
            compute_q6k_half_mma_reuse<kMTiles, 1>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_ws, acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* Wave 30 (Prefill V8): 0-ULP 0x4B400000 pre-scale C-magic 64x32 warp tile for Q6_K_SoA 128x128.
 * Frees kb_acc (-64 regs) and eliminates ALL XU-pipe I2FP.F32.S32 & scale IMADs! */
template <int HalfIdx>
__device__ __forceinline__ void compute_q6k_half_mma_reuse_m4(
    const SmemAHalfRow* sm_a_cur,
    const uint8_t       (&sm_ql_cur)[128][128],
    const uint8_t       (&sm_qh_cur)[64][128],
    const float4        (&sm_ws)[8][64],
    float               (&acc)[4][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp
) {
    constexpr int32_t kMagicI32 = 0x4B400000; /* 12582912.0f = 3 * 2^22 */
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};

    const int bo0     = tid_in_grp * 4;
    const int bo1     = 16 + tid_in_grp * 4;
    const int qh_base = HalfIdx * 32;
    const int qh_ch0  = (qh_base + bo0) >> 4;
    const int qh_in0  = (qh_base + bo0) & 15;
    const int qh_ch1  = (qh_base + bo1) >> 4;
    const int qh_in1  = (qh_base + bo1) & 15;

    /* Load qh ONCE across all 4 qgrp (4x fewer sm_qh LDS.32). */
    uint32_t qh0_c[4], qh1_c[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_b_row  = warp_n * 32 + nt * 8 + group_id;
        const int p        = n_b_row >> 1;
        const int qh_swiz0 = (((n_b_row & 1) << 2) | qh_ch0) ^ (p & 3);
        const int qh_swiz1 = (((n_b_row & 1) << 2) | qh_ch1) ^ (p & 3);
        qh0_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz0 << 4) + qh_in0);
        qh1_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz1 << 4) + qh_in1);
    }

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int ql_base = HalfIdx * 64 + pair * 32;
        const int ql_ch0  = (ql_base + bo0) >> 4;
        const int ql_in0  = (ql_base + bo0) & 15;
        const int ql_ch1  = (ql_base + bo1) >> 4;
        const int ql_in1  = (ql_base + bo1) & 15;
        const int sg_a    = HalfIdx * 4 + pair;
        const int sg_b    = HalfIdx * 4 + pair + 2;

        uint32_t ql0_v[4], ql1_v[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_b_row  = warp_n * 32 + nt * 8 + group_id;
            const int ql_swiz0 = ql_ch0 ^ (n_b_row & 7);
            const int ql_swiz1 = ql_ch1 ^ (n_b_row & 7);
            ql0_v[nt] = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz0 << 4) + ql_in0);
            ql1_v[nt] = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz1 << 4) + ql_in1);
        }

        /* Pass A: qgrp_a = pair (low nibble). */
        {
            float da0[4], da1[4], b0[4], b1[4];
            uint32_t fa0[4][2], fa1[4][2];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int r0 = row0_base + mt * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[pair];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[pair];
                da0[mt] = ult::f16_to_f32(a0.d_f16);
                da1[mt] = ult::f16_to_f32(a1.d_f16);
                b0[mt]  = kNegMagic * da0[mt];
                b1[mt]  = kNegMagic * da1[mt];
                const uint32_t* a0u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa0[mt][0] = a0u[tid_in_grp];
                fa0[mt][1] = a1u[tid_in_grp];
                fa1[mt][0] = a0u[4 + tid_in_grp];
                fa1[mt][1] = a1u[4 + tid_in_grp];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base = warp_n * 32 + nt * 8;
                const int pair_col    = (n_tile_base >> 1) + tid_in_grp;
                const uint32_t fb0[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v[nt], qh0_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql0_v[nt], qh0_c[nt]) };
                const uint32_t fb1[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql1_v[nt], qh1_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v[nt], qh1_c[nt]) };
                const float4 ws = sm_ws[sg_a][pair_col];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int32_t d0[4], d1[4];
                    safe_mma_m16n8k16_s8(d0, fa0[mt], fb0, c_magic);
                    safe_mma_m16n8k16_s8(d1, fa1[mt], fb1, c_magic);
                    const float df00 = fmaf(__int_as_float(d0[0]), da0[mt], b0[mt]);
                    const float df01 = fmaf(__int_as_float(d0[1]), da0[mt], b0[mt]);
                    const float df02 = fmaf(__int_as_float(d0[2]), da1[mt], b1[mt]);
                    const float df03 = fmaf(__int_as_float(d0[3]), da1[mt], b1[mt]);
                    const float df10 = fmaf(__int_as_float(d1[0]), da0[mt], b0[mt]);
                    const float df11 = fmaf(__int_as_float(d1[1]), da0[mt], b0[mt]);
                    const float df12 = fmaf(__int_as_float(d1[2]), da1[mt], b1[mt]);
                    const float df13 = fmaf(__int_as_float(d1[3]), da1[mt], b1[mt]);
                    acc[mt][nt][0] = fmaf(ws.x, df00, fmaf(ws.z, df10, acc[mt][nt][0]));
                    acc[mt][nt][1] = fmaf(ws.y, df01, fmaf(ws.w, df11, acc[mt][nt][1]));
                    acc[mt][nt][2] = fmaf(ws.x, df02, fmaf(ws.z, df12, acc[mt][nt][2]));
                    acc[mt][nt][3] = fmaf(ws.y, df03, fmaf(ws.w, df13, acc[mt][nt][3]));
                }
            }
        }

        /* Pass B: qgrp_b = pair + 2 (high nibble). */
        {
            float da0[4], da1[4], b0[4], b1[4];
            uint32_t fa0[4][2], fa1[4][2];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int r0 = row0_base + mt * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[pair + 2];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[pair + 2];
                da0[mt] = ult::f16_to_f32(a0.d_f16);
                da1[mt] = ult::f16_to_f32(a1.d_f16);
                b0[mt]  = kNegMagic * da0[mt];
                b1[mt]  = kNegMagic * da1[mt];
                const uint32_t* a0u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa0[mt][0] = a0u[tid_in_grp];
                fa0[mt][1] = a1u[tid_in_grp];
                fa1[mt][0] = a0u[4 + tid_in_grp];
                fa1[mt][1] = a1u[4 + tid_in_grp];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_tile_base = warp_n * 32 + nt * 8;
                const int pair_col    = (n_tile_base >> 1) + tid_in_grp;
                const uint32_t fb0[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v[nt], qh0_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql0_v[nt], qh0_c[nt]) };
                const uint32_t fb1[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql1_v[nt], qh1_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v[nt], qh1_c[nt]) };
                const float4 ws = sm_ws[sg_b][pair_col];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int32_t d0[4], d1[4];
                    safe_mma_m16n8k16_s8(d0, fa0[mt], fb0, c_magic);
                    safe_mma_m16n8k16_s8(d1, fa1[mt], fb1, c_magic);
                    const float df00 = fmaf(__int_as_float(d0[0]), da0[mt], b0[mt]);
                    const float df01 = fmaf(__int_as_float(d0[1]), da0[mt], b0[mt]);
                    const float df02 = fmaf(__int_as_float(d0[2]), da1[mt], b1[mt]);
                    const float df03 = fmaf(__int_as_float(d0[3]), da1[mt], b1[mt]);
                    const float df10 = fmaf(__int_as_float(d1[0]), da0[mt], b0[mt]);
                    const float df11 = fmaf(__int_as_float(d1[1]), da0[mt], b0[mt]);
                    const float df12 = fmaf(__int_as_float(d1[2]), da1[mt], b1[mt]);
                    const float df13 = fmaf(__int_as_float(d1[3]), da1[mt], b1[mt]);
                    acc[mt][nt][0] = fmaf(ws.x, df00, fmaf(ws.z, df10, acc[mt][nt][0]));
                    acc[mt][nt][1] = fmaf(ws.y, df01, fmaf(ws.w, df11, acc[mt][nt][1]));
                    acc[mt][nt][2] = fmaf(ws.x, df02, fmaf(ws.z, df12, acc[mt][nt][2]));
                    acc[mt][nt][3] = fmaf(ws.y, df03, fmaf(ws.w, df13, acc[mt][nt][3]));
                }
            }
        }
    }
}

/* =========================================================================
/* Wave 38: Double-buffered raw cp.async scales (sm_sc[2][128][16] + sm_d[2][128])
 * with 0-I2F 0x4B400000 magic unpack => 90,624 B SMEM, removes sync prescale barrier (BAR: 4->3). */
template <int HalfIdx>
__device__ __forceinline__ void compute_q6k_half_mma_reuse_m4_raw(
    const SmemAHalfRow* sm_a_cur,
    const uint8_t       (&sm_ql_cur)[128][128],
    const uint8_t       (&sm_qh_cur)[64][128],
    const int8_t        (&sm_sc_cur)[128][16],
    const uint16_t      (&sm_d_cur)[128],
    float               (&acc)[4][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp
) {
    constexpr int32_t kMagicI32 = 0x4B400000; /* 12582912.0f = 3 * 2^22 */
    constexpr float   kNegMagic = -12582912.0f;
    const int32_t c_magic[4] = {kMagicI32, kMagicI32, kMagicI32, kMagicI32};
    auto u8_to_s8_f32 = [](uint32_t u_xor80, int byte_idx) -> float {
        /* u_xor80 bytes hold (int8_t(s) ^ 0x80) = (s + 128) in [0..255].
         * __byte_perm(u, 0x4B000000u, 0x7650 + byte_idx) = 2^23 + (s + 128) = 8388736.0f + s.
         * Subtracting 8388736.0f recovers s with 0-ULP exactness for all 256 int8 values.
         * DO NOT fold -8388736.0f into fmaf with d0_c[nt] (that causes +/-0.75*d rounding error). */
        return __uint_as_float(__byte_perm(u_xor80, 0x4B000000u, 0x7650u + static_cast<uint32_t>(byte_idx))) - 8388736.0f;
    };

    const int bo0     = tid_in_grp * 4;
    const int bo1     = 16 + tid_in_grp * 4;
    const int qh_base = HalfIdx * 32;
    const int qh_ch0  = (qh_base + bo0) >> 4;
    const int qh_in0  = (qh_base + bo0) & 15;
    const int qh_ch1  = (qh_base + bo1) >> 4;
    const int qh_in1  = (qh_base + bo1) & 15;

    uint32_t qh0_c[4], qh1_c[4];
    float d0_c[4], d1_c[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int n_tile_base = warp_n * 32 + nt * 8;
        const int n_b_row     = n_tile_base + group_id;
        const int p           = n_b_row >> 1;
        const int qh_swiz0    = (((n_b_row & 1) << 2) | qh_ch0) ^ (p & 3);
        const int qh_swiz1    = (((n_b_row & 1) << 2) | qh_ch1) ^ (p & 3);
        qh0_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz0 << 4) + qh_in0);
        qh1_c[nt] = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p] + (qh_swiz1 << 4) + qh_in1);
        const int c0 = n_tile_base + tid_in_grp * 2;
        d0_c[nt] = ult::f16_to_f32(sm_d_cur[c0]);
        d1_c[nt] = ult::f16_to_f32(sm_d_cur[c0 + 1]);
    }

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int ql_base = HalfIdx * 64 + pair * 32;
        const int ql_ch0  = (ql_base + bo0) >> 4;
        const int ql_in0  = (ql_base + bo0) & 15;
        const int ql_ch1  = (ql_base + bo1) >> 4;
        const int ql_in1  = (ql_base + bo1) & 15;

        uint32_t ql0_v[4], ql1_v[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_b_row  = warp_n * 32 + nt * 8 + group_id;
            const int ql_swiz0 = ql_ch0 ^ (n_b_row & 7);
            const int ql_swiz1 = ql_ch1 ^ (n_b_row & 7);
            ql0_v[nt] = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz0 << 4) + ql_in0);
            ql1_v[nt] = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz1 << 4) + ql_in1);
        }

        /* Pass A: qgrp_a = pair (low nibble). */
        {
            float da0[4], da1[4], b0[4], b1[4];
            uint32_t fa0[4][2], fa1[4][2];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int r0 = row0_base + mt * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[pair];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[pair];
                da0[mt] = ult::f16_to_f32(a0.d_f16);
                da1[mt] = ult::f16_to_f32(a1.d_f16);
                b0[mt]  = kNegMagic * da0[mt];
                b1[mt]  = kNegMagic * da1[mt];
                const uint32_t* a0u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa0[mt][0] = a0u[tid_in_grp];
                fa0[mt][1] = a1u[tid_in_grp];
                fa1[mt][0] = a0u[4 + tid_in_grp];
                fa1[mt][1] = a1u[4 + tid_in_grp];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = warp_n * 32 + nt * 8 + tid_in_grp * 2;
                const int sc_off_a = HalfIdx * 8;
                const uint32_t u0 = (*reinterpret_cast<const uint32_t*>(&sm_sc_cur[c0][sc_off_a])) ^ 0x80808080u;
                const uint32_t u1 = (*reinterpret_cast<const uint32_t*>(&sm_sc_cur[c0 + 1][sc_off_a])) ^ 0x80808080u;
                const float wx = d0_c[nt] * u8_to_s8_f32(u0, pair * 2);
                const float wy = d1_c[nt] * u8_to_s8_f32(u1, pair * 2);
                const float wz = d0_c[nt] * u8_to_s8_f32(u0, pair * 2 + 1);
                const float ww = d1_c[nt] * u8_to_s8_f32(u1, pair * 2 + 1);
                const uint32_t fb0[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v[nt], qh0_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql0_v[nt], qh0_c[nt]) };
                const uint32_t fb1[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql1_v[nt], qh1_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v[nt], qh1_c[nt]) };
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int32_t d0[4], d1[4];
                    safe_mma_m16n8k16_s8(d0, fa0[mt], fb0, c_magic);
                    safe_mma_m16n8k16_s8(d1, fa1[mt], fb1, c_magic);
                    const float df00 = fmaf(__int_as_float(d0[0]), da0[mt], b0[mt]);
                    const float df01 = fmaf(__int_as_float(d0[1]), da0[mt], b0[mt]);
                    const float df02 = fmaf(__int_as_float(d0[2]), da1[mt], b1[mt]);
                    const float df03 = fmaf(__int_as_float(d0[3]), da1[mt], b1[mt]);
                    const float df10 = fmaf(__int_as_float(d1[0]), da0[mt], b0[mt]);
                    const float df11 = fmaf(__int_as_float(d1[1]), da0[mt], b0[mt]);
                    const float df12 = fmaf(__int_as_float(d1[2]), da1[mt], b1[mt]);
                    const float df13 = fmaf(__int_as_float(d1[3]), da1[mt], b1[mt]);
                    acc[mt][nt][0] = fmaf(wx, df00, fmaf(wz, df10, acc[mt][nt][0]));
                    acc[mt][nt][1] = fmaf(wy, df01, fmaf(ww, df11, acc[mt][nt][1]));
                    acc[mt][nt][2] = fmaf(wx, df02, fmaf(wz, df12, acc[mt][nt][2]));
                    acc[mt][nt][3] = fmaf(wy, df03, fmaf(ww, df13, acc[mt][nt][3]));
                }
            }
        }

        /* Pass B: qgrp_b = pair + 2 (high nibble). */
        {
            float da0[4], da1[4], b0[4], b1[4];
            uint32_t fa0[4][2], fa1[4][2];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int r0 = row0_base + mt * 16;
                const int r1 = r0 + 8;
                const BlockQ8_1& a0 = sm_a_cur[r0].blk[pair + 2];
                const BlockQ8_1& a1 = sm_a_cur[r1].blk[pair + 2];
                da0[mt] = ult::f16_to_f32(a0.d_f16);
                da1[mt] = ult::f16_to_f32(a1.d_f16);
                b0[mt]  = kNegMagic * da0[mt];
                b1[mt]  = kNegMagic * da1[mt];
                const uint32_t* a0u = reinterpret_cast<const uint32_t*>(a0.qs);
                const uint32_t* a1u = reinterpret_cast<const uint32_t*>(a1.qs);
                fa0[mt][0] = a0u[tid_in_grp];
                fa0[mt][1] = a1u[tid_in_grp];
                fa1[mt][0] = a0u[4 + tid_in_grp];
                fa1[mt][1] = a1u[4 + tid_in_grp];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = warp_n * 32 + nt * 8 + tid_in_grp * 2;
                const int sc_off_b = HalfIdx * 8 + 4;
                const uint32_t u0 = (*reinterpret_cast<const uint32_t*>(&sm_sc_cur[c0][sc_off_b])) ^ 0x80808080u;
                const uint32_t u1 = (*reinterpret_cast<const uint32_t*>(&sm_sc_cur[c0 + 1][sc_off_b])) ^ 0x80808080u;
                const float wx = d0_c[nt] * u8_to_s8_f32(u0, pair * 2);
                const float wy = d1_c[nt] * u8_to_s8_f32(u1, pair * 2);
                const float wz = d0_c[nt] * u8_to_s8_f32(u0, pair * 2 + 1);
                const float ww = d1_c[nt] * u8_to_s8_f32(u1, pair * 2 + 1);
                const uint32_t fb0[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v[nt], qh0_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql0_v[nt], qh0_c[nt]) };
                const uint32_t fb1[1] = { (pair == 0)
                    ? ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql1_v[nt], qh1_c[nt])
                    : ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v[nt], qh1_c[nt]) };
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int32_t d0[4], d1[4];
                    safe_mma_m16n8k16_s8(d0, fa0[mt], fb0, c_magic);
                    safe_mma_m16n8k16_s8(d1, fa1[mt], fb1, c_magic);
                    const float df00 = fmaf(__int_as_float(d0[0]), da0[mt], b0[mt]);
                    const float df01 = fmaf(__int_as_float(d0[1]), da0[mt], b0[mt]);
                    const float df02 = fmaf(__int_as_float(d0[2]), da1[mt], b1[mt]);
                    const float df03 = fmaf(__int_as_float(d0[3]), da1[mt], b1[mt]);
                    const float df10 = fmaf(__int_as_float(d1[0]), da0[mt], b0[mt]);
                    const float df11 = fmaf(__int_as_float(d1[1]), da0[mt], b0[mt]);
                    const float df12 = fmaf(__int_as_float(d1[2]), da1[mt], b1[mt]);
                    const float df13 = fmaf(__int_as_float(d1[3]), da1[mt], b1[mt]);
                    acc[mt][nt][0] = fmaf(wx, df00, fmaf(wz, df10, acc[mt][nt][0]));
                    acc[mt][nt][1] = fmaf(wy, df01, fmaf(ww, df11, acc[mt][nt][1]));
                    acc[mt][nt][2] = fmaf(wx, df02, fmaf(wz, df12, acc[mt][nt][2]));
                    acc[mt][nt][3] = fmaf(wy, df03, fmaf(ww, df13, acc[mt][nt][3]));
                }
            }
        }
    }
}

/* =========================================================================
 * Kernel 4B: Prefill V7/W38 128x128 INT8 TC GEMM (Q6_K_SoA x Q8_1)
 *   - 256 threads (2x4 warps), 64x32 warp tile, 1 CTA/SM -> 255 regs/t budget
 *   - Double-buffered raw cp.async sm_sc[2][128][16] + sm_d[2][128]
 *   - SMEM = 36,864 + 32,768 + 16,384 + 4,096 + 512 = 90,624 B (<= 101,376 B)
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q6k_soa_128x128_kernel(
    const BlockQ8_1* __restrict__ activations,
    const uint8_t*   __restrict__ weights_soa,
    uint16_t*        __restrict__ out_bf16,
    int                           M,
    int                           N,
    int                           K,
    size_t                        row_stride
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;

    int bx = 0, by = 0;
    swizzle_cta_2d<4>(static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), bx, by);
    const int bm_base    = by * BM;
    const int bn_base    = bx * BN;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2; /* 0..1 */
    const int warp_n     = warp_id & 3;  /* 0..3 */
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffQl = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffQh = kOffQl + sizeof(uint8_t) * 2 * BN * 128;
    constexpr size_t kOffSc = kOffQh + sizeof(uint8_t) * 2 * (BN / 2) * 128;
    constexpr size_t kOffD  = kOffSc + sizeof(int8_t) * 2 * BN * 16;
    auto& sm_a  = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_ql = *reinterpret_cast<uint8_t(*)[2][BN][128]>(smem_dyn + kOffQl);
    auto& sm_qh = *reinterpret_cast<uint8_t(*)[2][BN / 2][128]>(smem_dyn + kOffQh);
    auto& sm_sc = *reinterpret_cast<int8_t(*)[2][BN][16]>(smem_dyn + kOffSc);
    auto& sm_d  = *reinterpret_cast<uint16_t(*)[2][BN]>(smem_dyn + kOffD);

    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * 64 + group_id;
    const int r0_ld     = Aligned16 ? (tid / 9) : 0;
    const int ch0_ld    = Aligned16 ? (tid - r0_ld * 9) : 0;
    const bool full_m   = Aligned16 ? (bm_base + BM <= M) : false;
    const bool full_n   = Aligned16 ? (bn_base + BN <= N) : false;

    /* Wave 58E: Plane offsets as uint32_t inside lambda (frees live regs vs size_t) + CTA-uniform full_n fast path (Aligned16 only). */
    auto issue_load_q6_b = [&](int buf_idx, int kb_idx, bool load_d = true) {
        const uint32_t qh_plane_off = static_cast<uint32_t>(nb_k256) * 128u;
        const uint32_t sc_plane_off = static_cast<uint32_t>(nb_k256) * 192u;
        const uint32_t d_plane_off  = static_cast<uint32_t>(nb_k256) * 208u;
        if (Aligned16 && full_n) {
            const int r0_ql   = tid >> 3;
            const int ch_ql   = tid & 7;
            const int ch_swiz = ch_ql ^ (r0_ql & 7);
            const size_t row_step_32 = static_cast<size_t>(32) * row_stride;
            const uint8_t* src_ql = weights_soa + static_cast<size_t>(bn_base + r0_ql) * row_stride +
                                    static_cast<size_t>(kb_idx) * 128u + ch_ql * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i, src_ql += row_step_32) {
                uint8_t* dst = sm_ql[buf_idx][r0_ql + i * 32] + ch_swiz * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src_ql);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src_ql);
#endif
            }
            const int r0_qh   = tid >> 2;
            const int ch_qh   = tid & 3;
            const int p0_qh   = r0_qh >> 1;
            const int c8_swiz = (((r0_qh & 1) << 2) | ch_qh) ^ (p0_qh & 3);
            const size_t row_step_64 = static_cast<size_t>(64) * row_stride;
            const uint8_t* src_qh = weights_soa + static_cast<size_t>(bn_base + r0_qh) * row_stride +
                                    qh_plane_off + static_cast<size_t>(kb_idx) * 64u + ch_qh * 16;
#pragma unroll
            for (int i = 0; i < 2; ++i, src_qh += row_step_64) {
                uint8_t* dst = sm_qh[buf_idx][p0_qh + i * 32] + c8_swiz * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst, src_qh);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src_qh);
#endif
            }
            if (tid < BN) {
                const int gn = bn_base + tid;
                int8_t* dst_sc = sm_sc[buf_idx][tid];
                const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                const uint8_t* src_sc = row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_cg_16_l2_256(dst_sc, src_sc);
#else
                *reinterpret_cast<uint4*>(dst_sc) = *reinterpret_cast<const uint4*>(src_sc);
#endif
                if (load_d) {
                    sm_d[buf_idx][tid] = __ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx);
                }
            }
        } else {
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
            if (tid < BN) {
                const int gn = bn_base + tid;
                int8_t* dst_sc = sm_sc[buf_idx][tid];
                if (gn < N) {
                    const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                    const uint8_t* src_sc = row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst_sc, src_sc);
#else
                    *reinterpret_cast<uint4*>(dst_sc) = *reinterpret_cast<const uint4*>(src_sc);
#endif
                    if (load_d) {
                        sm_d[buf_idx][tid] = __ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst_sc) = make_uint4(0u, 0u, 0u, 0u);
                    if (load_d) {
                        sm_d[buf_idx][tid] = 0u;
                    }
                }
            }
        }
    };

    if (nb_k256 > 0) {
        issue_load_q6_b(0, 0);
        if constexpr (Aligned16) {
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
#endif
    }

    for (int kb = 0; kb < nb_k256; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if constexpr (Aligned16) {
            load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            uint16_t d_nxt = 0u;
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1, false);
                if (tid < BN) {
                    const int gn = bn_base + tid;
                    if (full_n || gn < N) {
                        const uint32_t d_plane_off = static_cast<uint32_t>(nb_k256) * 208u;
                        const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                        d_nxt = __ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + (kb + 1));
                    }
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse_m4_raw<0>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                row0_base, warp_n, group_id, tid_in_grp);
            if (kb + 1 < nb_k256 && tid < BN) {
                sm_d[nxt][tid] = d_nxt;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse_m4_raw<1>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            __syncthreads();
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_reuse_m4_raw<0>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                row0_base, warp_n, group_id, tid_in_grp);
            compute_q6k_half_mma_reuse_m4_raw<1>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                row0_base, warp_n, group_id, tid_in_grp);
            __syncthreads();
        }
    }
    store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 4B-SK (Wave 42): Persistent Hybrid DP + Tail-Stream-K Q6_K_SoA 128x128
 *   Single unified K-loop keeps sk_partial/sk_flags/slot outside K-loop live range
 *   so REG stays <= 255 with STACK:0, LOCAL:0!
 * ========================================================================= */
template <bool Aligned16>
__global__ __launch_bounds__(256, 1)
void prefill_tc_q6k_soa_128x128_sk_kernel(
    const BlockQ8_1* __restrict__ activations,
    const uint8_t*   __restrict__ weights_soa,
    uint16_t*        __restrict__ out_bf16,
    float*           __restrict__ sk_partial,
    uint32_t*        __restrict__ sk_flags,
    int                           M,
    int                           N,
    int                           K,
    size_t                        row_stride,
    int                           gx,
    int                           gy,
    int                           num_sms
) {
    constexpr int BM       = 128;
    constexpr int BN       = 128;
    constexpr int NTHREADS = 256;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id >> 2;
    const int warp_n     = warp_id & 3;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int nb_k32     = K >> 5;
    const int nb_k256    = K >> 8;
    const int row0_base  = warp_m * 64 + group_id;
    const int r0_ld      = Aligned16 ? (tid / 9) : 0;
    const int ch0_ld     = Aligned16 ? (tid - r0_ld * 9) : 0;

    const int total_tiles = gx * gy;
    const int dp_waves    = (total_tiles / num_sms) - 1;
    const int R           = total_tiles - dp_waves * num_sms;
    const int W           = R * nb_k256;
    const int p_idx0      = static_cast<int>(blockIdx.x);
    const int q_sm        = W / num_sms;
    const int r_sm        = W - q_sm * num_sms;
    int w_cur             = p_idx0 * q_sm + min(p_idx0, r_sm);
    const int w_lim       = (p_idx0 + 1) * q_sm + min(p_idx0 + 1, r_sm);

    extern __shared__ alignas(16) uint8_t smem_dyn[];
    constexpr size_t kOffQl = sizeof(SmemAHalfRow) * 2 * BM;
    constexpr size_t kOffQh = kOffQl + sizeof(uint8_t) * 2 * BN * 128;
    constexpr size_t kOffSc = kOffQh + sizeof(uint8_t) * 2 * (BN / 2) * 128;
    constexpr size_t kOffD  = kOffSc + sizeof(int8_t) * 2 * BN * 16;
    auto& sm_a  = *reinterpret_cast<SmemAHalfRow(*)[2][BM]>(smem_dyn);
    auto& sm_ql = *reinterpret_cast<uint8_t(*)[2][BN][128]>(smem_dyn + kOffQl);
    auto& sm_qh = *reinterpret_cast<uint8_t(*)[2][BN / 2][128]>(smem_dyn + kOffQh);
    auto& sm_sc = *reinterpret_cast<int8_t(*)[2][BN][16]>(smem_dyn + kOffSc);
    auto& sm_d  = *reinterpret_cast<uint16_t(*)[2][BN]>(smem_dyn + kOffD);

    for (int iter = 0; ; ++iter) {
        int lin = 0, k_start = 0, k_end = nb_k256;
        if (iter < dp_waves) {
            lin = iter * num_sms + static_cast<int>(blockIdx.x);
        } else {
            if (w_cur >= w_lim) break;
            const int t_rel = w_cur / nb_k256;
            lin     = dp_waves * num_sms + t_rel;
            k_start = w_cur - t_rel * nb_k256;
            k_end   = min(nb_k256, w_lim - t_rel * nb_k256);
        }
        int bx = 0, by = 0;
        swizzle_lin_2d<4>(lin, gx, gy, bx, by);
        const int bm_base = by * BM;
        const int bn_base = bx * BN;
        const bool full_m = Aligned16 ? (bm_base + BM <= M) : false;
        auto issue_load_q6_b = [&](int buf_idx, int kb_idx) {
            const uint32_t qh_plane_off = static_cast<uint32_t>(nb_k256) * 128u;
            const uint32_t sc_plane_off = static_cast<uint32_t>(nb_k256) * 192u;
            const uint32_t d_plane_off  = static_cast<uint32_t>(nb_k256) * 208u;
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
            if (tid < BN) {
                const int gn = bn_base + tid;
                int8_t* dst_sc = sm_sc[buf_idx][tid];
                if (gn < N) {
                    const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
                    const uint8_t* src_sc = row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst_sc, src_sc);
#else
                    *reinterpret_cast<uint4*>(dst_sc) = *reinterpret_cast<const uint4*>(src_sc);
#endif
                    sm_d[buf_idx][tid] = __ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx);
                } else {
                    *reinterpret_cast<uint4*>(dst_sc) = make_uint4(0u, 0u, 0u, 0u);
                    sm_d[buf_idx][tid] = 0u;
                }
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        if (k_start < k_end) {
            issue_load_q6_b(k_start & 1, k_start);
            if constexpr (Aligned16) {
                load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, k_start, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }

        for (int kb = k_start; kb < k_end; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if constexpr (Aligned16) {
                load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
                ult::ptx::cp_async_wait_group<1>();
#endif
                __syncthreads();

                if (kb + 1 < k_end) {
                    issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                }
                compute_q6k_half_mma_reuse_m4_raw<0>(
                    sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                    row0_base, warp_n, group_id, tid_in_grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (kb + 1 < k_end) ult::ptx::cp_async_wait_group<1>();
                else                ult::ptx::cp_async_wait_all();
#endif
                __syncthreads();

                if (kb + 1 < k_end) {
                    load_a_half_q8_pre<BM, true, NTHREADS, false>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid, r0_ld, ch0_ld, full_m);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                }
                compute_q6k_half_mma_reuse_m4_raw<1>(
                    sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                    row0_base, warp_n, group_id, tid_in_grp);
                __syncthreads();
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
                load_a_half_q8<BM, false, NTHREADS>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
                load_a_half_q8<BM, false, NTHREADS>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
                __syncthreads();
                if (kb + 1 < k_end) {
                    issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_commit();
#endif
                }
                compute_q6k_half_mma_reuse_m4_raw<0>(
                    sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                    row0_base, warp_n, group_id, tid_in_grp);
                compute_q6k_half_mma_reuse_m4_raw<1>(
                    sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc[cur], sm_d[cur], acc,
                    row0_base, warp_n, group_id, tid_in_grp);
                __syncthreads();
            }
        }

        if (iter < dp_waves) {
            store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
        } else {
            const int p_idx = static_cast<int>(blockIdx.x);
            const int ks_end = w_cur - (w_cur % nb_k256);
            const bool is_tail = (w_cur != ks_end);
            const bool is_head = (k_end != nb_k256);
            if (is_tail) {
                if (is_head) return; /* Unreachable when R >= num_sms */
                sk_tail_publish(acc, sk_partial, sk_flags, p_idx - 1, tid);
            } else if (is_head) {
                sk_head_wait_merge_and_store(acc, sk_partial, sk_flags, out_bf16, p_idx,
                                             bm_base, bn_base, row0_base, warp_n, tid_in_grp, tid, M, N);
            } else {
                store_epilogue_bf16<4>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
            }
            w_cur = ks_end + k_end;
        }
    }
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

inline int device_sm_count() {
    thread_local int cached_dev = -1;
    thread_local int cached_sms = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev != cached_dev) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        cached_sms = sms;
        cached_dev = dev;
    }
    return cached_sms;
}

inline bool grid_y_valid(int64_t gy) {
    return gy > 0 && gy <= 65535;
}

inline int64_t ceil_div_i64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

/* Wave 23: Wave-exact 1-wave BM=32 dispatch on RTX 3060 (28 SMs).
 * 3-CTA/SM kernels (q4k, qkv_gate, q6k_soa): 2 * tiles64 <= 84 <=> tiles64 <= 42.
 * 2-CTA/SM SwiGLU: 2 * tiles64 <= 56 <=> tiles64 <= 28. */
inline bool use_bm32(int M, int64_t N) {
    if (M <= 32) return true;
    const int64_t tiles64 = ceil_div_i64(N, 64) * ceil_div_i64(static_cast<int64_t>(M), 64);
    return tiles64 <= 42;
}

inline bool use_bm32_q6k(int M, int64_t N) {
    if (M <= 32) return true;
    const int64_t tiles64 = ceil_div_i64(N, 64) * ceil_div_i64(static_cast<int64_t>(M), 64);
    return tiles64 <= 42;
}

inline bool use_bm32_swiglu(int M, int64_t I) {
    if (M <= 32) return true;
    const int64_t tiles64 = ceil_div_i64(I, 64) * ceil_div_i64(static_cast<int64_t>(M), 64);
    return tiles64 <= 28;
}

inline bool use_bm128_q4k(int M, int64_t N, int K) {
    return (M >= 128) && (N >= 128) && (K >= 1024) &&
           (ceil_div_i64(N, 128) * ceil_div_i64(static_cast<int64_t>(M), 128) >= 112);
}

inline bool use_bm128_swiglu(int M, int64_t I) {
    return (M >= 128) && (I >= 128) &&
           (ceil_div_i64(I, 128) * ceil_div_i64(static_cast<int64_t>(M), 128) >= 112);
}

inline bool use_bm128_q6k(int M, int64_t N, int K) {
    return (M >= 128) && (N >= 128) && (K >= 2048) &&
           (ceil_div_i64(N, 128) * ceil_div_i64(static_cast<int64_t>(M), 128) >= 112);
}

inline constexpr size_t q4k_smem_bytes(int BM, int BN) {
    const size_t p_stages = (BM == 32) ? 1u : 2u;
    return sizeof(SmemAHalfRow) * 2 * static_cast<size_t>(BM) +
           sizeof(BlockQ4_K) * 2 * static_cast<size_t>(BN) +
           p_stages * (sizeof(float2) * 8 * static_cast<size_t>(BN / 2) +
                       sizeof(uint32_t) * static_cast<size_t>(BN) * 4u +
                       sizeof(float2) * static_cast<size_t>(BN / 2));
}

inline constexpr size_t swiglu_smem_bytes(int BM) {
    return sizeof(SmemAHalfRow) * 2 * static_cast<size_t>(BM) +
           sizeof(BlockQ4_K) * 2 * 64u +
           2u * (sizeof(float2) * 8u * 32u + sizeof(uint32_t) * 64u * 4u + sizeof(float2) * 32u);
}

inline constexpr size_t swiglu_128x128_smem_bytes() {
    return sizeof(SmemAHalfRow) * 2 * 128u +
           sizeof(BlockQ4_K) * 2 * 128u +
           2u * (sizeof(float2) * 8u * 64u + sizeof(uint32_t) * 128u * 4u + sizeof(float2) * 64u);
}

inline constexpr size_t qkvg_128x128_piggy_gate16_extra_smem_bytes() {
    /* Wave 45B: 4,608 (sm_bg[2][16]) + 1,024 (sm_wsg) + 512 (sm_mg_h2) + 128 (sm_ndming) = 6,272 B */
    return sizeof(BlockQ4_K) * 2u * 16u +
           2u * (sizeof(float2) * 8u * 8u + sizeof(uint32_t) * 16u * 4u + sizeof(float2) * 8u);
}

inline constexpr size_t q6k_soa_smem_bytes(int BM) {
    const size_t a_stages = (BM == 32) ? 1u : 2u;
    return sizeof(SmemAHalfRow) * a_stages * static_cast<size_t>(BM) +
           2u * 64u * 128u + 2u * 32u * 128u + 8u * 32u * sizeof(float4);
}

inline constexpr size_t q6k_soa_128x128_smem_bytes() {
    return sizeof(SmemAHalfRow) * 2u * 128u +
           2u * 128u * 128u + 2u * 64u * 128u +
           2u * 128u * 16u + 2u * 128u * sizeof(uint16_t);
}

/* Unlock 100 KiB SMEM carveout on sm_86 so 31-82 KiB TC CTAs hit 1-3 CTAs/SM! */
template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once_tc(KernelFn fn, size_t dyn_smem_bytes = 0) {
    thread_local int cached_dev = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (dev != cached_dev) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        if (dyn_smem_bytes > 49152u) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(dyn_smem_bytes));
        }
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
    if (ult::quant::tc::use_bm32(M, N)) {
        const unsigned int gx = static_cast<unsigned int>(ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 64));
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(32, 64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<1>(ult::quant::tc::prefill_tc_q4k_kernel<32, true>, sm);
            ult::quant::tc::prefill_tc_q4k_kernel<32, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<2>(ult::quant::tc::prefill_tc_q4k_kernel<32, false>, sm);
            ult::quant::tc::prefill_tc_q4k_kernel<32, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights, out_bf16, M, N, K);
        }
    } else if (ult::quant::tc::use_bm128_q4k(M, N, K)) {
        const unsigned int gx = static_cast<unsigned int>(ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 128));
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(128, 128);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<17>(ult::quant::tc::prefill_tc_q4k_128x128_kernel<true>, sm);
            ult::quant::tc::prefill_tc_q4k_128x128_kernel<true><<<dim3(gx, gy, 1u), 256, sm, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<18>(ult::quant::tc::prefill_tc_q4k_128x128_kernel<false>, sm);
            ult::quant::tc::prefill_tc_q4k_128x128_kernel<false><<<dim3(gx, gy, 1u), 256, sm, st>>>(activations, weights, out_bf16, M, N, K);
        }
    } else {
        const unsigned int gx = static_cast<unsigned int>(ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 64));
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(64, 64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<3>(ult::quant::tc::prefill_tc_q4k_kernel<64, true>, sm);
            ult::quant::tc::prefill_tc_q4k_kernel<64, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<4>(ult::quant::tc::prefill_tc_q4k_kernel<64, false>, sm);
            ult::quant::tc::prefill_tc_q4k_kernel<64, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights, out_bf16, M, N, K);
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
    if (ult::quant::tc::use_bm32_q6k(M, N)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q6k_soa_smem_bytes(32);
        if (a_aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<5>(ult::quant::tc::prefill_tc_q6k_soa_kernel<32, true>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<32, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<6>(ult::quant::tc::prefill_tc_q6k_soa_kernel<32, false>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<32, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        }
    } else if (ult::quant::tc::use_bm128_q6k(M, N, K)) {
        const unsigned int gx128 = static_cast<unsigned int>(ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 128));
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q6k_soa_128x128_smem_bytes();
        if (a_aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<21>(ult::quant::tc::prefill_tc_q6k_soa_128x128_kernel<true>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_128x128_kernel<true><<<dim3(gx128, gy, 1u), 256, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<22>(ult::quant::tc::prefill_tc_q6k_soa_128x128_kernel<false>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_128x128_kernel<false><<<dim3(gx128, gy, 1u), 256, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q6k_soa_smem_bytes(64);
        if (a_aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<7>(ult::quant::tc::prefill_tc_q6k_soa_kernel<64, true>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<8>(ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false>, sm);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q4k_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* weights,
    uint16_t*        out_bf16,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              N,
    int              K,
    void*            stream
) {
    if (!activations || !weights || !out_bf16 || !sk_partial || !sk_flags) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (((reinterpret_cast<uintptr_t>(sk_partial) & 15u) != 0u)) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const int dev_sms = ult::quant::tc::device_sm_count();
    if (num_sms == 0) num_sms = (dev_sms > 32) ? 32 : dev_sms;
    if (num_sms < 2 || num_sms > 32 || num_sms > dev_sms || !ult::quant::tc::use_bm128_q4k(M, N, K)) {
        return ult_prefill_tc_q4k(activations, weights, out_bf16, M, N, K, stream);
    }
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 128);
    const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
    if (!ult::quant::tc::grid_y_valid(gy64) || gx64 <= 0 || gx64 > 65535) return ULT_ERR_INVALID_ARG;
    const int64_t total_tiles = gx64 * gy64;
    if (total_tiles <= num_sms || (total_tiles % num_sms) == 0 || total_tiles > 2000000000LL) {
        return ult_prefill_tc_q4k(activations, weights, out_bf16, M, N, K, stream);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(activations) | reinterpret_cast<uintptr_t>(weights)) & 15u) == 0u);
    const size_t sm = ult::quant::tc::q4k_smem_bytes(128, 128);
    if (K == 1024 || (K == 2048 && total_tiles >= 512)) {
        const int R_rem = static_cast<int>(total_tiles % num_sms);
        const int ns = ult::quant::tc::choose_pure_rem_splits(R_rem, K >> 8, num_sms);
        if (ns < 2) {
            return ult_prefill_tc_q4k(activations, weights, out_bf16, M, N, K, stream);
        }
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<32>(ult::quant::tc::prefill_tc_q4k_128x128_sk_rem_kernel<true>, sm);
            ult::quant::tc::prefill_tc_q4k_128x128_sk_rem_kernel<true><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
                activations, weights, out_bf16, sk_partial, sk_flags, M, N, K,
                static_cast<int>(gx64), static_cast<int>(gy64), num_sms, ns);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<33>(ult::quant::tc::prefill_tc_q4k_128x128_sk_rem_kernel<false>, sm);
            ult::quant::tc::prefill_tc_q4k_128x128_sk_rem_kernel<false><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
                activations, weights, out_bf16, sk_partial, sk_flags, M, N, K,
                static_cast<int>(gx64), static_cast<int>(gy64), num_sms, ns);
        }
        return ult::quant::tc::err_to_status(cudaGetLastError());
    }
    if (aligned16) {
        ult::quant::tc::enable_max_smem_carveout_once_tc<25>(ult::quant::tc::prefill_tc_q4k_128x128_sk_kernel<true>, sm);
        ult::quant::tc::prefill_tc_q4k_128x128_sk_kernel<true><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
            activations, weights, out_bf16, sk_partial, sk_flags, M, N, K,
            static_cast<int>(gx64), static_cast<int>(gy64), num_sms);
    } else {
        ult::quant::tc::enable_max_smem_carveout_once_tc<26>(ult::quant::tc::prefill_tc_q4k_128x128_sk_kernel<false>, sm);
        ult::quant::tc::prefill_tc_q4k_128x128_sk_kernel<false><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
            activations, weights, out_bf16, sk_partial, sk_flags, M, N, K,
            static_cast<int>(gx64), static_cast<int>(gy64), num_sms);
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q6k_soa_sk(
    const BlockQ8_1* activations,
    const uint8_t*   weights_soa,
    uint16_t*        out_bf16,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              N,
    int              K,
    void*            stream
) {
    if (!activations || !weights_soa || !out_bf16 || !sk_partial || !sk_flags) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (((reinterpret_cast<uintptr_t>(weights_soa) | reinterpret_cast<uintptr_t>(sk_partial)) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const int dev_sms = ult::quant::tc::device_sm_count();
    if (num_sms == 0) num_sms = (dev_sms > 32) ? 32 : dev_sms;
    if (num_sms < 2 || num_sms > 32 || num_sms > dev_sms || !ult::quant::tc::use_bm128_q6k(M, N, K)) {
        return ult_prefill_tc_q6k_soa(activations, weights_soa, out_bf16, M, N, K, stream);
    }
    const size_t row_stride = ult_quant_q6k_soa_row_stride(K);
    if (row_stride == 0) return ULT_ERR_INVALID_ARG;
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(N), 128);
    const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
    if (!ult::quant::tc::grid_y_valid(gy64) || gx64 <= 0 || gx64 > 65535) return ULT_ERR_INVALID_ARG;
    const int64_t total_tiles = gx64 * gy64;
    if (total_tiles <= num_sms || (total_tiles % num_sms) == 0 || total_tiles > 2000000000LL) {
        return ult_prefill_tc_q6k_soa(activations, weights_soa, out_bf16, M, N, K, stream);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool a_aligned16 = ((reinterpret_cast<uintptr_t>(activations) & 15u) == 0u);
    if (!a_aligned16) {
        return ult_prefill_tc_q6k_soa(activations, weights_soa, out_bf16, M, N, K, stream);
    }
    const size_t sm = ult::quant::tc::q6k_soa_128x128_smem_bytes();
    ult::quant::tc::enable_max_smem_carveout_once_tc<27>(ult::quant::tc::prefill_tc_q6k_soa_128x128_sk_kernel<true>, sm);
    ult::quant::tc::prefill_tc_q6k_soa_128x128_sk_kernel<true><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
        activations, weights_soa, out_bf16, sk_partial, sk_flags, M, N, K, row_stride,
        static_cast<int>(gx64), static_cast<int>(gy64), num_sms);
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
    if (ult::quant::tc::use_bm32_swiglu(M, I)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::swiglu_smem_bytes(32);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<9>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, true>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<10>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, false>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<32, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        }
    } else if (ult::quant::tc::use_bm128_swiglu(M, I)) {
        const unsigned int gx128 = static_cast<unsigned int>(ult::quant::tc::ceil_div_i64(static_cast<int64_t>(I), 128));
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::swiglu_128x128_smem_bytes();
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<19>(ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_kernel<true>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_kernel<true><<<dim3(gx128, gy, 1u), 256, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<20>(ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_kernel<false>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_kernel<false><<<dim3(gx128, gy, 1u), 256, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::swiglu_smem_bytes(64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<11>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, true>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, true><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<12>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false>, sm);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false><<<dim3(gx, gy, 1u), 128, sm, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q4k_swiglu_q8_1_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* w_gate,
    const BlockQ4_K* w_up,
    BlockQ8_1*       out_q8,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              I,
    int              K,
    void*            stream
) {
    if (!activations || !w_gate || !w_up || !out_q8 || !sk_partial || !sk_flags) return ULT_ERR_INVALID_ARG;
    if (M <= 0 || I <= 0 || (I & 31) != 0 || K <= 0 || (K & 255) != 0) return ULT_ERR_INVALID_ARG;
    if (((reinterpret_cast<uintptr_t>(sk_partial) & 15u) != 0u)) return ULT_ERR_INVALID_ARG;
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const int dev_sms = ult::quant::tc::device_sm_count();
    if (num_sms == 0) num_sms = (dev_sms > 32) ? 32 : dev_sms;
    if (num_sms < 2 || num_sms > 32 || num_sms > dev_sms || !ult::quant::tc::use_bm128_swiglu(M, I)) {
        return ult_prefill_tc_q4k_swiglu_q8_1(activations, w_gate, w_up, out_q8, M, I, K, stream);
    }
    const int64_t gx64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(I), 128);
    const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
    if (!ult::quant::tc::grid_y_valid(gy64) || gx64 <= 0 || gx64 > 65535) return ULT_ERR_INVALID_ARG;
    const int64_t total_tiles = gx64 * gy64;
    if (total_tiles <= num_sms || (total_tiles % num_sms) == 0 || total_tiles > 2000000000LL) {
        return ult_prefill_tc_q4k_swiglu_q8_1(activations, w_gate, w_up, out_q8, M, I, K, stream);
    }
    const int R_rem = static_cast<int>(total_tiles % num_sms);
    const int ns = ult::quant::tc::choose_swiglu_rem_splits(R_rem, K >> 8, num_sms);
    if (ns < 2) {
        return ult_prefill_tc_q4k_swiglu_q8_1(activations, w_gate, w_up, out_q8, M, I, K, stream);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(activations) |
                              reinterpret_cast<uintptr_t>(w_gate) |
                              reinterpret_cast<uintptr_t>(w_up)) & 15u) == 0u);
    if (!aligned16) {
        return ult_prefill_tc_q4k_swiglu_q8_1(activations, w_gate, w_up, out_q8, M, I, K, stream);
    }
    const size_t sm = ult::quant::tc::swiglu_128x128_smem_bytes();
    ult::quant::tc::enable_max_smem_carveout_once_tc<34>(ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_sk_rem_kernel<true>, sm);
    ult::quant::tc::prefill_tc_q4k_swiglu_128x128_q8_1_sk_rem_kernel<true><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
        activations, w_gate, w_up, out_q8, sk_partial, sk_flags, M, I, K,
        static_cast<int>(gx64), static_cast<int>(gy64), num_sms, ns);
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
    const int64_t tq128 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_q), 128);
    const int64_t tk128 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 128);
    const int64_t tv128 = wv_opt ? tk128 : 0;
    const bool piggy_gate16 = (wgate_opt != nullptr) && (dim_gate > 0) && (dim_gate <= 16) && (tq128 >= 1);
    const int64_t tg128 = (wgate_opt && !piggy_gate16) ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_gate), 128) : 0;
    const int64_t total_tiles128 = tq128 + tk128 + tv128 + tg128;
    if (ult::quant::tc::use_bm32(M, total_n)) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 32);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(32, 64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<13>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, true>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, true><<<dim3(total_tiles, gy, 1u), 128, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<14>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, false>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<32, false><<<dim3(total_tiles, gy, 1u), 128, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        }
    } else if (M >= 128 && K >= 1024 && total_tiles128 * ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128) >= 112) {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const unsigned int tt128 = static_cast<unsigned int>(total_tiles128);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(128, 128) +
                          (piggy_gate16 ? ult::quant::tc::qkvg_128x128_piggy_gate16_extra_smem_bytes() : 0u);
        if (piggy_gate16) {
            if (aligned16) {
                ult::quant::tc::enable_max_smem_carveout_once_tc<28>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<true, true>, sm);
                ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<true, true><<<dim3(tt128, gy, 1u), 256, sm, st>>>(
                    activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                    M, dim_q, dim_kv, dim_gate, K,
                    static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128));
            } else {
                ult::quant::tc::enable_max_smem_carveout_once_tc<29>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<false, true>, sm);
                ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<false, true><<<dim3(tt128, gy, 1u), 256, sm, st>>>(
                    activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                    M, dim_q, dim_kv, dim_gate, K,
                    static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128));
            }
        } else if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<23>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<true, false>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<true, false><<<dim3(tt128, gy, 1u), 256, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K,
                static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128));
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<24>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<false, false>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_kernel<false, false><<<dim3(tt128, gy, 1u), 256, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K,
                static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128));
        }
    } else {
        const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 64);
        if (!ult::quant::tc::grid_y_valid(gy64)) return ULT_ERR_INVALID_ARG;
        const unsigned int gy = static_cast<unsigned int>(gy64);
        const size_t sm = ult::quant::tc::q4k_smem_bytes(64, 64);
        if (aligned16) {
            ult::quant::tc::enable_max_smem_carveout_once_tc<15>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, true>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, true><<<dim3(total_tiles, gy, 1u), 128, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<16>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false>, sm);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false><<<dim3(total_tiles, gy, 1u), 128, sm, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

ULT_API ult_status_t ult_prefill_tc_q4k_qkv_gate_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const BlockQ4_K* wv_opt,
    const BlockQ4_K* wgate_opt,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v_opt,
    uint16_t*        out_gate_opt,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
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
    if (!sk_partial || !sk_flags || ((reinterpret_cast<uintptr_t>(sk_partial) & 15u) != 0u)) {
        return ult_prefill_tc_q4k_qkv_gate(activations, wq, wk, wv_opt, wgate_opt,
                                           out_q, out_k, out_v_opt, out_gate_opt,
                                           M, dim_q, dim_kv, dim_gate, K, stream);
    }
    if (!ult::quant::tc::is_ampere_or_newer()) return ULT_ERR_UNSUPPORTED;
    const int dev_sms = ult::quant::tc::device_sm_count();
    if (num_sms == 0) num_sms = (dev_sms > 32) ? 32 : dev_sms;
    const int64_t tq128 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_q), 128);
    const int64_t tk128 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 128);
    const int64_t tv128 = wv_opt ? tk128 : 0;
    const bool piggy_gate16 = (wgate_opt != nullptr) && (dim_gate > 0) && (dim_gate <= 16) && (tq128 >= 1);
    const int64_t tg128 = (wgate_opt && !piggy_gate16) ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_gate), 128) : 0;
    const int64_t gx64 = tq128 + tk128 + tv128 + tg128;
    const int64_t gy64 = ult::quant::tc::ceil_div_i64(static_cast<int64_t>(M), 128);
    const int64_t total_tiles = gx64 * gy64;
    const int64_t nb_k256 = static_cast<int64_t>(K >> 8);
    const int64_t R = (num_sms > 0) ? (total_tiles % num_sms) : 0;
    const int64_t total_n64 = (ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_q), 64) +
                               ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 64) +
                               (wv_opt ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_kv), 64) : 0) +
                               (wgate_opt ? ult::quant::tc::ceil_div_i64(static_cast<int64_t>(dim_gate), 64) : 0)) * 64;
    const int ns = ult::quant::tc::choose_pure_rem_splits(static_cast<int>(R), static_cast<int>(nb_k256), num_sms);
    if (piggy_gate16 || ult::quant::tc::use_bm32(M, total_n64) ||
        num_sms < 2 || num_sms > 32 || num_sms > dev_sms ||
        M < 128 || K < 1024 || nb_k256 < 2 || total_tiles < 112 || total_tiles < num_sms ||
        !ult::quant::tc::grid_y_valid(gy64) || gx64 <= 0 || gx64 > 65535 || total_tiles > 2000000000LL ||
        ns < 2) {
        return ult_prefill_tc_q4k_qkv_gate(activations, wq, wk, wv_opt, wgate_opt,
                                           out_q, out_k, out_v_opt, out_gate_opt,
                                           M, dim_q, dim_kv, dim_gate, K, stream);
    }
    const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(activations) |
                             reinterpret_cast<uintptr_t>(wq) |
                             reinterpret_cast<uintptr_t>(wk) |
                             reinterpret_cast<uintptr_t>(wv_opt) |
                             reinterpret_cast<uintptr_t>(wgate_opt);
    const bool aligned16 = ((ptr_or & 15u) == 0u);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t sm = ult::quant::tc::q4k_smem_bytes(128, 128);
    if (aligned16) {
        ult::quant::tc::enable_max_smem_carveout_once_tc<30>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_sk_kernel<true>, sm);
        ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_sk_kernel<true><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
            activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
            sk_partial, sk_flags, M, dim_q, dim_kv, dim_gate, K,
            static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128),
            static_cast<int>(gx64), static_cast<int>(gy64), num_sms, ns);
    } else {
        ult::quant::tc::enable_max_smem_carveout_once_tc<31>(ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_sk_kernel<false>, sm);
        ult::quant::tc::prefill_tc_q4k_qkv_gate_128x128_sk_kernel<false><<<static_cast<unsigned int>(num_sms), 256, sm, st>>>(
            activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
            sk_partial, sk_flags, M, dim_q, dim_kv, dim_gate, K,
            static_cast<int>(tq128), static_cast<int>(tk128), static_cast<int>(tv128),
            static_cast<int>(gx64), static_cast<int>(gy64), num_sms, ns);
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

} /* extern "C" */
