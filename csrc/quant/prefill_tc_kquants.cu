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
__device__ __forceinline__ void swizzle_cta_2d(int gx, int gy, int& out_bx, int& out_by) {
    if (gy <= 1 || gx <= kSwz) {
        out_bx = static_cast<int>(blockIdx.x);
        out_by = static_cast<int>(blockIdx.y);
        return;
    }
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

/* Load one K=128 half (4 BlockQ8_1 = 144 B/row) with L1-cached cp.async.ca.L2::256B. */
template <int BM, bool Aligned16>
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
    constexpr int NTHREADS       = 128;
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

template <bool Aligned16>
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
    constexpr int NTHREADS       = 128;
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

/* Packed float4 prescale: {wsc_even, wsc_odd, wmn_even, wmn_odd} -> 1 LDS.128 per col-pair!
 * Always runs on 128 threads (r in 0..63, half in 0..1). */
__device__ __forceinline__ void prescale_q4k_tile_f4(
    const BlockQ4_K* sm_b_cur,
    float4           (&sm_ws)[8][32],
    int              tid
) {
    const int r    = tid & 63;
    const int half = tid >> 6;
    const BlockQ4_K& b = sm_b_cur[r];
    const float dw     = ult::f16_to_f32(b.d);
    const float nmnw   = -ult::f16_to_f32(b.dmin);
    const uint8_t* sc  = b.scales;
    const uint32_t s0  = *reinterpret_cast<const uint32_t*>(sc + 0);
    const uint32_t s1  = *reinterpret_cast<const uint32_t*>(sc + 4);
    const uint32_t s2  = *reinterpret_cast<const uint32_t*>(sc + 8);
    const uint32_t d03 = s0 & 0x3F3F3F3Fu;
    const uint32_t m03 = s1 & 0x3F3F3F3Fu;
    const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = half * 2 + k;
        const float sc_lo = dw   * static_cast<float>((d03 >> (j * 8)) & 0xFFu);
        const float mn_lo = nmnw * static_cast<float>((m03 >> (j * 8)) & 0xFFu);
        const float sc_lo_odd = __shfl_down_sync(0xffffffffu, sc_lo, 1);
        const float mn_lo_odd = __shfl_down_sync(0xffffffffu, mn_lo, 1);
        if ((r & 1) == 0) {
            sm_ws[j][r >> 1] = make_float4(sc_lo, sc_lo_odd, mn_lo, mn_lo_odd);
        }
        const float sc_hi = dw   * static_cast<float>((d47 >> (j * 8)) & 0xFFu);
        const float mn_hi = nmnw * static_cast<float>((m47 >> (j * 8)) & 0xFFu);
        const float sc_hi_odd = __shfl_down_sync(0xffffffffu, sc_hi, 1);
        const float mn_hi_odd = __shfl_down_sync(0xffffffffu, mn_hi, 1);
        if ((r & 1) == 0) {
            sm_ws[j + 4][r >> 1] = make_float4(sc_hi, sc_hi_odd, mn_hi, mn_hi_odd);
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
    const float neg_x_log2e = -x * 1.4426950408889634f;
    if (neg_x_log2e > 88.0f) return 0.0f;
    return x * ult::ptx::rcp_approx_ftz_f32(1.0f + ult::ptx::ex2_approx_ftz_f32(neg_x_log2e));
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
    const float4        (&sm_ws)[8][32],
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
    float da0_lo[kMTiles], sa0_lo[kMTiles], da1_lo[kMTiles], sa1_lo[kMTiles];
    float da0_hi[kMTiles], sa0_hi[kMTiles], da1_hi[kMTiles], sa1_hi[kMTiles];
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
        const __half2 ds0_lo = *reinterpret_cast<const __half2*>(&a0_lo.d_f16);
        const __half2 ds1_lo = *reinterpret_cast<const __half2*>(&a1_lo.d_f16);
        da0_lo[mt] = __low2float(ds0_lo);
        sa0_lo[mt] = __high2float(ds0_lo);
        da1_lo[mt] = __low2float(ds1_lo);
        sa1_lo[mt] = __high2float(ds1_lo);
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
        const __half2 ds0_hi = *reinterpret_cast<const __half2*>(&a0_hi.d_f16);
        const __half2 ds1_hi = *reinterpret_cast<const __half2*>(&a1_hi.d_f16);
        da0_hi[mt] = __low2float(ds0_hi);
        sa0_hi[mt] = __high2float(ds0_hi);
        da1_hi[mt] = __low2float(ds1_hi);
        sa1_hi[mt] = __high2float(ds1_hi);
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
        const float4 ws_lo      = sm_ws[sb0][pair_col];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int32_t d_i32[4];
            safe_mma_m16n8k32_s8(d_i32, fa0[mt], fb_lo, c_magic);
            acc[mt][nt][0] = fmaf(ws_lo.z, sa0_lo[mt], acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(ws_lo.w, sa0_lo[mt], acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(ws_lo.z, sa1_lo[mt], acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(ws_lo.w, sa1_lo[mt], acc[mt][nt][3]);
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
        const float4 ws_hi      = sm_ws[sb1][pair_col];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int32_t d_i32[4];
            safe_mma_m16n8k32_s8(d_i32, fa1[mt], fb_hi, c_magic);
            acc[mt][nt][0] = fmaf(ws_hi.z, sa0_hi[mt], acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(ws_hi.w, sa0_hi[mt], acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(ws_hi.z, sa1_hi[mt], acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(ws_hi.w, sa1_hi[mt], acc[mt][nt][3]);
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
    const float4        (&sm_ws)[8][32],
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

    __shared__ alignas(16) SmemAHalfRow sm_a[2][BM];
    __shared__ alignas(16) BlockQ4_K    sm_b[2][BN];
    __shared__ alignas(16) float4       sm_ws[8][32];

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k<true>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid);
            load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8<BM, true>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            prescale_q4k_tile_f4(sm_b[cur], sm_ws, tid);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<true>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws, acc,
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
            prescale_q4k_tile_f4(sm_b[cur], sm_ws, tid);
            __syncthreads();
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 2: Prefill V3 Block-Partitioned Fused INT8 TC Q4_K QKV (+ Gate)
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
    constexpr int BN      = 64;
    constexpr int kMTiles = (BM == 64) ? 2 : 1;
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

    __shared__ alignas(16) SmemAHalfRow sm_a[2][BM];
    __shared__ alignas(16) BlockQ4_K    sm_b[2][BN];
    __shared__ alignas(16) float4       sm_ws[8][32];

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k<true>(sm_b[0], weights, bn_base, 0, N, nb_k256, tid);
            load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            load_a_half_q8<BM, true>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            prescale_q4k_tile_f4(sm_b[cur], sm_ws, tid);
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<true>(sm_b[nxt], weights, bn_base, kb + 1, N, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws, acc,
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
            prescale_q4k_tile_f4(sm_b[cur], sm_ws, tid);
            __syncthreads();
            compute_q4k_half_mma<kMTiles>(sm_a[0], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles>(sm_a[1], sm_b[cur], sm_ws, acc,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
}

/* =========================================================================
 * Kernel 3: Prefill V3 Fused INT8 TC Q4_K Gate + Up -> SiLU(Gate)*Up -> BlockQ8_1
 *   - 128 threads, 2 CTAs/SM -> 255 regs/thread budget (STACK:0!)
 *   - Dual float4 sm_ws[2][8][32] overlaps prescale(w_up) with compute(w_gate, half=1)
 *   - BM=64 SMEM = 18,432 + 18,432 + 8,192 = 45,056 B (2 blk/SM in 100K!)
 *   - BM=32 SMEM =  9,216 + 18,432 + 8,192 = 35,840 B (2 blk/SM in 100K!)
 * ========================================================================= */
template <int BM, bool Aligned16>
__global__ __launch_bounds__(128, 2)
void prefill_tc_q4k_swiglu_q8_1_kernel(
    const BlockQ8_1* __restrict__ activations,
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    BlockQ8_1*       __restrict__ out_q8,
    int                           M,
    int                           I,
    int                           K
) {
    constexpr int BN      = 64;
    constexpr int NWARPS  = 4;
    constexpr int kMTiles = (BM == 64) ? 2 : 1;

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

    __shared__ union {
        alignas(16) SmemAHalfRow sm_a[2][BM];
        alignas(16) float        sm_out[BM][65];
    } smem_u;
    __shared__ alignas(16) BlockQ4_K sm_b[2][BN];
    __shared__ alignas(16) float4    sm_ws[2][8][32];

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

    if constexpr (Aligned16) {
        if (nb_k256 > 0) {
            load_b_tile_q4k<true>(sm_b[0], w_gate, bn_base, 0, I, nb_k256, tid);
            load_a_half_q8<BM, true>(smem_u.sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            prescale_q4k_tile_f4(sm_b[0], sm_ws[0], tid);
            __syncthreads();
        }
        for (int kb = 0; kb < nb_k256; ++kb) {
            /* G1: prefetch w_up(kb) + A(kb, 1) overlapped with w_gate(kb) half=0. */
            load_b_tile_q4k<true>(sm_b[1], w_up, bn_base, kb, I, nb_k256, tid);
            load_a_half_q8<BM, true>(smem_u.sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
#endif
            compute_q4k_half_mma<kMTiles>(smem_u.sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 1: w_up(kb) + A(kb, 1) ready; sm_a[0] free */

            /* Overlap prescale(w_up) -> sm_ws[1] with compute(w_gate, half=1). */
            prescale_q4k_tile_f4(sm_b[1], sm_ws[1], tid);
            compute_q4k_half_mma<kMTiles>(smem_u.sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads(); /* Bar 2: sm_ws[1] ready; sm_b[0] + sm_ws[0] free */

            /* G2a: prefetch w_gate(kb+1) overlapped with w_up half=0. */
            if (kb + 1 < nb_k256) {
                load_b_tile_q4k<true>(sm_b[0], w_gate, bn_base, kb + 1, I, nb_k256, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q4k_half_mma<kMTiles>(smem_u.sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 3: w_gate(kb+1) ready; sm_a[0] free */

            /* G2b: overlap A(kb+1, 0) + prescale(w_gate(kb+1)) with w_up half=1. */
            if (kb + 1 < nb_k256) {
                load_a_half_q8<BM, true>(smem_u.sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                prescale_q4k_tile_f4(sm_b[0], sm_ws[0], tid);
            }
            compute_q4k_half_mma<kMTiles>(smem_u.sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_all();
#endif
            __syncthreads(); /* Bar 4: A(kb+1, 0) + sm_ws[0] ready; sm_a[1], sm_b[1], sm_ws[1] free */
        }
    } else {
        for (int kb = 0; kb < nb_k256; ++kb) {
            load_a_half_q8<BM, false>(smem_u.sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false>(smem_u.sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            load_b_tile_q4k<false>(sm_b[0], w_gate, bn_base, kb, I, nb_k256, tid);
            load_b_tile_q4k<false>(sm_b[1], w_up,   bn_base, kb, I, nb_k256, tid);
            __syncthreads();
            prescale_q4k_tile_f4(sm_b[0], sm_ws[0], tid);
            prescale_q4k_tile_f4(sm_b[1], sm_ws[1], tid);
            __syncthreads();
            compute_q4k_half_mma<kMTiles, false>(smem_u.sm_a[0], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles, false>(smem_u.sm_a[1], sm_b[0], sm_ws[0], acc_g,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            compute_q4k_half_mma<kMTiles, false>(smem_u.sm_a[0], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q4k_half_mma<kMTiles, false>(smem_u.sm_a[1], sm_b[1], sm_ws[1], acc_u,
                                          row0_base, warp_n, group_id, tid_in_grp, 1);
            __syncthreads();
        }
    }

    /* Wave 19: Call-free hardware-BF16 SiLU*Mul -> sm_out -> warp_quantize_q8_1_prefill. */
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = row0_base + mt * 16;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = warp_n * 32 + nt * 8 + tid_in_grp * 2;
            const int col1 = col0 + 1;
            const float g0 = ult::finite_or_zero(acc_g[mt][nt][0]);
            const float u0 = ult::finite_or_zero(acc_u[mt][nt][0]);
            const float g1 = ult::finite_or_zero(acc_g[mt][nt][1]);
            const float u1 = ult::finite_or_zero(acc_u[mt][nt][1]);
            const float g2 = ult::finite_or_zero(acc_g[mt][nt][2]);
            const float u2 = ult::finite_or_zero(acc_u[mt][nt][2]);
            const float g3 = ult::finite_or_zero(acc_g[mt][nt][3]);
            const float u3 = ult::finite_or_zero(acc_u[mt][nt][3]);
            smem_u.sm_out[r0][col0] = fast_silu_prefill_f32(g0) * u0;
            smem_u.sm_out[r0][col1] = fast_silu_prefill_f32(g1) * u1;
            smem_u.sm_out[r1][col0] = fast_silu_prefill_f32(g2) * u2;
            smem_u.sm_out[r1][col1] = fast_silu_prefill_f32(g3) * u3;
        }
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
            if (has_sb0) ult::quant::warp_quantize_q8_1_prefill(smem_u.sm_out[r][lane],      lane, dst_row + 0);
            if (has_sb1) ult::quant::warp_quantize_q8_1_prefill(smem_u.sm_out[r][lane + 32], lane, dst_row + 1);
        }
    }
}

/* =========================================================================
 * Kernel 4: Prefill V3 INT32 Scale-Folded INT8 TC GEMM (Q6_K_SoA x Q8_1)
 *   - 128 threads (2x2 warps), 32x32 warp tile (BM=64) / 16x32 (BM=32), 2 blk/SM
 *   - int8_t sm_sc[16][64] (1,024 B) + float sm_dw[64] (256 B) vs 4,096 B FP32!
 *   - Folds sc0*d0 + sc1*d1 in INT32 (max 16.77M << 2^31-1, 0 overflow!)
 *   - Hoists dw out of qgrp=0..3 & half=0..1 -> 2x fewer I2F/FFMA, 16x fewer FMUL!
 *   - BM=64 SMEM = 18,432 + 16,384 + 8,192 + 1,024 + 256 = 44,288 B (2 blk/SM in 100K!)
 * ========================================================================= */
template <int kMTiles>
__device__ __forceinline__ void compute_q6k_half_mma_folded(
    const SmemAHalfRow* sm_a_cur,
    const uint8_t       (&sm_ql_cur)[64][128],
    const uint8_t       (&sm_qh_cur)[32][128],
    const int8_t        (&sm_sc)[16][64],
    float               (&kb_acc)[kMTiles][4][4],
    int                 row0_base,
    int                 warp_n,
    int                 group_id,
    int                 tid_in_grp,
    int                 half_idx
) {
    const int32_t c_zero[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int qgrp = 0; qgrp < 4; ++qgrp) {
        const int ql_shift = (qgrp >= 2) ? 4 : 0;
        const int qh_shift = qgrp * 2;
        const int ql_base  = half_idx * 64 + (qgrp & 1) * 32;
        const int qh_base  = half_idx * 32;
        const int sc0_idx  = half_idx * 8 + qgrp * 2;
        const int sc1_idx  = sc0_idx + 1;

        float da0[kMTiles], da1[kMTiles];
        uint32_t fa0[kMTiles][2], fa1[kMTiles][2];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int r0 = row0_base + mt * 16;
            const int r1 = r0 + 8;
            const BlockQ8_1& a0 = sm_a_cur[r0].blk[qgrp];
            const BlockQ8_1& a1 = sm_a_cur[r1].blk[qgrp];
            da0[mt] = __low2float(*reinterpret_cast<const __half2*>(&a0.d_f16));
            da1[mt] = __low2float(*reinterpret_cast<const __half2*>(&a1.d_f16));
            const uint32_t* a0_u = reinterpret_cast<const uint32_t*>(a0.qs);
            const uint32_t* a1_u = reinterpret_cast<const uint32_t*>(a1.qs);
            fa0[mt][0] = a0_u[tid_in_grp];
            fa0[mt][1] = a1_u[tid_in_grp];
            fa1[mt][0] = a0_u[4 + tid_in_grp];
            fa1[mt][1] = a1_u[4 + tid_in_grp];
        }

        const int bo0     = tid_in_grp * 4;
        const int ql_off0 = ql_base + bo0;
        const int ql_ch0  = ql_off0 >> 4;
        const int ql_in0  = ql_off0 & 15;
        const int qh_off0 = qh_base + bo0;
        const int qh_ch0  = qh_off0 >> 4;
        const int qh_in0  = qh_off0 & 15;

        const int bo1     = 16 + tid_in_grp * 4;
        const int ql_off1 = ql_base + bo1;
        const int ql_ch1  = ql_off1 >> 4;
        const int ql_in1  = ql_off1 & 15;
        const int qh_off1 = qh_base + bo1;
        const int qh_ch1  = qh_off1 >> 4;
        const int qh_in1  = qh_off1 & 15;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_tile_base = warp_n * 32 + nt * 8;
            const int n_b_row     = n_tile_base + group_id;
            const int p           = n_b_row >> 1;
            const int col0        = n_tile_base + tid_in_grp * 2;

            const int ql_swiz0 = ql_ch0 ^ (n_b_row & 7);
            const int qh_swiz0 = (((n_b_row & 1) << 2) | qh_ch0) ^ (p & 3);
            const uint32_t ql0_v = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz0 << 4) + ql_in0);
            const uint32_t qh0_v = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p]       + (qh_swiz0 << 4) + qh_in0);
            const uint32_t fb0[1] = { static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(
                ((ql0_v >> ql_shift) & 0x0F0F0F0Fu) | (((qh0_v >> qh_shift) & 0x03030303u) << 4))) };

            const int ql_swiz1 = ql_ch1 ^ (n_b_row & 7);
            const int qh_swiz1 = (((n_b_row & 1) << 2) | qh_ch1) ^ (p & 3);
            const uint32_t ql1_v = *reinterpret_cast<const uint32_t*>(sm_ql_cur[n_b_row] + (ql_swiz1 << 4) + ql_in1);
            const uint32_t qh1_v = *reinterpret_cast<const uint32_t*>(sm_qh_cur[p]       + (qh_swiz1 << 4) + qh_in1);
            const uint32_t fb1[1] = { static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(
                ((ql1_v >> ql_shift) & 0x0F0F0F0Fu) | (((qh1_v >> qh_shift) & 0x03030303u) << 4))) };

            const int32_t sc0_e = static_cast<int32_t>(sm_sc[sc0_idx][col0 + 0]);
            const int32_t sc0_o = static_cast<int32_t>(sm_sc[sc0_idx][col0 + 1]);
            const int32_t sc1_e = static_cast<int32_t>(sm_sc[sc1_idx][col0 + 0]);
            const int32_t sc1_o = static_cast<int32_t>(sm_sc[sc1_idx][col0 + 1]);

#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                int32_t d0[4], d1[4];
                safe_mma_m16n8k16_s8(d0, fa0[mt], fb0, c_zero);
                safe_mma_m16n8k16_s8(d1, fa1[mt], fb1, c_zero);
                const int32_t f0 = sc0_e * d0[0] + sc1_e * d1[0];
                const int32_t f1 = sc0_o * d0[1] + sc1_o * d1[1];
                const int32_t f2 = sc0_e * d0[2] + sc1_e * d1[2];
                const int32_t f3 = sc0_o * d0[3] + sc1_o * d1[3];
                kb_acc[mt][nt][0] = fmaf(da0[mt], static_cast<float>(f0), kb_acc[mt][nt][0]);
                kb_acc[mt][nt][1] = fmaf(da0[mt], static_cast<float>(f1), kb_acc[mt][nt][1]);
                kb_acc[mt][nt][2] = fmaf(da1[mt], static_cast<float>(f2), kb_acc[mt][nt][2]);
                kb_acc[mt][nt][3] = fmaf(da1[mt], static_cast<float>(f3), kb_acc[mt][nt][3]);
            }
        }
    }
}

template <int BM, bool Aligned16>
__global__ __launch_bounds__(128, (BM == 64) ? 2 : 3)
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
    constexpr int NTHREADS = 128;
    constexpr int kMTiles  = (BM == 64) ? 2 : 1;
    constexpr int kAStages = (BM == 32) ? 1 : 2; /* Wave 19: 30,464 B -> 3 CTAs/SM (84 slots)! */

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

    __shared__ alignas(16) SmemAHalfRow sm_a[kAStages][BM];
    __shared__ alignas(16) uint8_t      sm_ql[2][BN][128];
    __shared__ alignas(16) uint8_t      sm_qh[2][BN / 2][128];
    __shared__ alignas(16) int8_t       sm_sc[16][BN];
    __shared__ alignas(16) float        sm_dw[BN];

    float acc[kMTiles][4][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }
    const int row0_base = warp_m * (kMTiles * 16) + group_id;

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

    auto stage_q6_scales = [&](int kb_idx) {
        const int r  = tid & 63;
        const int g  = tid >> 6; /* 0..1 across 128 threads */
        const int gn = bn_base + r;
        const int s0 = g * 8;
        if (gn < N) {
            const uint8_t* row_p = weights_soa + static_cast<size_t>(gn) * row_stride;
            const uint2 sc_u2 = __ldg(reinterpret_cast<const uint2*>(row_p + sc_plane_off + static_cast<size_t>(kb_idx) * 16u + s0));
            const int8_t* sb  = reinterpret_cast<const int8_t*>(&sc_u2);
#pragma unroll
            for (int s = 0; s < 8; ++s) sm_sc[s0 + s][r] = sb[s];
            if (g == 0) {
                sm_dw[r] = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_p + d_plane_off) + kb_idx));
            }
        } else {
#pragma unroll
            for (int s = 0; s < 8; ++s) sm_sc[s0 + s][r] = static_cast<int8_t>(0);
            if (g == 0) sm_dw[r] = 0.0f;
        }
    };

    if (nb_k256 > 0) {
        issue_load_q6_b(0, 0);
        if constexpr (kAStages == 2 && Aligned16) {
            load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, 0, 0, M, nb_k32, tid);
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
            stage_q6_scales(kb);
            __syncthreads();
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            float kb_acc[kMTiles][4][4];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    kb_acc[mt][nt][0] = 0.0f; kb_acc[mt][nt][1] = 0.0f;
                    kb_acc[mt][nt][2] = 0.0f; kb_acc[mt][nt][3] = 0.0f;
                }
            }
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 0);
            __syncthreads();
            load_a_half_q8_sync<BM, Aligned16>(sm_a[0], activations, bm_base, kb, 1, M, nb_k32, tid);
            __syncthreads();
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 1);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0  = warp_n * 32 + nt * 8 + tid_in_grp * 2;
                const float2 dw = *reinterpret_cast<const float2*>(&sm_dw[col0]);
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    acc[mt][nt][0] = fmaf(dw.x, kb_acc[mt][nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw.y, kb_acc[mt][nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw.x, kb_acc[mt][nt][2], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw.y, kb_acc[mt][nt][3], acc[mt][nt][3]);
                }
            }
            __syncthreads();
        } else if constexpr (Aligned16) {
            load_a_half_q8<BM, true>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            __syncthreads();

            stage_q6_scales(kb);
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            __syncthreads();

            float kb_acc[kMTiles][4][4];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    kb_acc[mt][nt][0] = 0.0f; kb_acc[mt][nt][1] = 0.0f;
                    kb_acc[mt][nt][2] = 0.0f; kb_acc[mt][nt][3] = 0.0f;
                }
            }
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (kb + 1 < nb_k256) ult::ptx::cp_async_wait_group<1>();
            else                  ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();

            if (kb + 1 < nb_k256) {
                load_a_half_q8<BM, true>(sm_a[0], activations, bm_base, kb + 1, 0, M, nb_k32, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 1);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0  = warp_n * 32 + nt * 8 + tid_in_grp * 2;
                const float2 dw = *reinterpret_cast<const float2*>(&sm_dw[col0]);
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    acc[mt][nt][0] = fmaf(dw.x, kb_acc[mt][nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw.y, kb_acc[mt][nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw.x, kb_acc[mt][nt][2], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw.y, kb_acc[mt][nt][3], acc[mt][nt][3]);
                }
            }
            __syncthreads();
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            load_a_half_q8<BM, false>(sm_a[0], activations, bm_base, kb, 0, M, nb_k32, tid);
            load_a_half_q8<BM, false>(sm_a[1], activations, bm_base, kb, 1, M, nb_k32, tid);
            stage_q6_scales(kb);
            __syncthreads();
            if (kb + 1 < nb_k256) {
                issue_load_q6_b(nxt, kb + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            float kb_acc[kMTiles][4][4];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    kb_acc[mt][nt][0] = 0.0f; kb_acc[mt][nt][1] = 0.0f;
                    kb_acc[mt][nt][2] = 0.0f; kb_acc[mt][nt][3] = 0.0f;
                }
            }
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[0], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 0);
            compute_q6k_half_mma_folded<kMTiles>(
                sm_a[1], sm_ql[cur], sm_qh[cur], sm_sc, kb_acc,
                row0_base, warp_n, group_id, tid_in_grp, 1);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0  = warp_n * 32 + nt * 8 + tid_in_grp * 2;
                const float2 dw = *reinterpret_cast<const float2*>(&sm_dw[col0]);
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    acc[mt][nt][0] = fmaf(dw.x, kb_acc[mt][nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw.y, kb_acc[mt][nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw.x, kb_acc[mt][nt][2], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw.y, kb_acc[mt][nt][3], acc[mt][nt][3]);
                }
            }
            __syncthreads();
        }
    }
    store_epilogue_bf16<kMTiles>(acc, out_bf16, bm_base, bn_base, row0_base, warp_n, tid_in_grp, M, N);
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

/* Unlock 100 KiB SMEM carveout on sm_86 so 31-45 KiB TC CTAs hit 2-3 CTAs/SM! */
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
            ult::quant::tc::prefill_tc_q4k_kernel<64, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights, out_bf16, M, N, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<4>(ult::quant::tc::prefill_tc_q4k_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_kernel<64, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights, out_bf16, M, N, K);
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
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<8>(ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false>);
            ult::quant::tc::prefill_tc_q6k_soa_kernel<64, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, weights_soa, out_bf16, M, N, K, row_stride);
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
    if (ult::quant::tc::use_bm32_swiglu(M, I)) {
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
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, true><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<12>(ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_swiglu_q8_1_kernel<64, false><<<dim3(gx, gy, 1u), 128, 0, st>>>(activations, w_gate, w_up, out_q8, M, I, K);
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
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, true><<<dim3(total_tiles, gy, 1u), 128, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        } else {
            ult::quant::tc::enable_max_smem_carveout_once_tc<16>(ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false>);
            ult::quant::tc::prefill_tc_q4k_qkv_gate_kernel<64, false><<<dim3(total_tiles, gy, 1u), 128, 0, st>>>(
                activations, wq, wk, wv_opt, wgate_opt, out_q, out_k, out_v_opt, out_gate_opt,
                M, dim_q, dim_kv, dim_gate, K, tiles_q, tiles_k, tiles_v);
        }
    }
    return ult::quant::tc::err_to_status(cudaGetLastError());
}

} /* extern "C" */
