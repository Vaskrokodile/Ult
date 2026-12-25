#ifndef ULT_QUANT_TCB_M16_CUH
#define ULT_QUANT_TCB_M16_CUH

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#if defined(__CUDACC__)

namespace ult::quant::tcb {

__device__ __forceinline__ uint4 ldg_u4_stream(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::ldg_u4_cs(ptr);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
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
    d[0] = d[1] = d[2] = d[3] = 0;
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
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

/* Warp-private XOR-swizzled Q4_K 8-row super-block tile (1,152 B/warp, 100% bank-free read). */
struct alignas(16) TcbQ4kWarpSmem {
    uint4 qs[8][8]; /* 1,024 B: row r, uint4 u stored at qs[r][u ^ r] */
    uint4 hdr[8];   /*   128 B: row r header {d, dmin, scales[12]} */
};

/* Warp-private XOR-swizzled Q6_K_SoA 8-row super-block tile (1,680 B/warp, 100% bank-free read). */
struct alignas(16) TcbQ6kWarpSmem {
    uint4    ql[8][8]; /* 1,024 B: row r, uint4 u stored at ql[r][u ^ r] */
    uint4    qh[8][4]; /*   512 B: row r, 64 B qh */
    uint4    sc[8];    /*   128 B: row r, 16 int8 scales */
    uint16_t d[8];     /*    16 B: row r, f16 d */
};

__device__ __forceinline__ void unpack_q4k_hdr_u4(
    const uint4& hdr,
    float& d, float& dmin,
    uint32_t& d03, uint32_t& m03, uint32_t& d47, uint32_t& m47
) {
    d    = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    dmin = ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    d03 = s0 & 0x3F3F3F3Fu;
    m03 = s1 & 0x3F3F3F3Fu;
    d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

/* Direct L1-cached BlockQ8_1 pair loader for Q4_K mma.sync.m16n8k32 (0 B sm_a!). */
__device__ __forceinline__ void load_q8_pair_m16(
    const BlockQ8_1* __restrict__ activations,
    int                           n_q8,
    int                           q8_off0,
    int                           group_id,
    int                           tid_in_grp,
    int                           M,
    uint32_t                      (&fa0)[4],
    uint32_t                      (&fa1)[4],
    float&                        da0_lo,
    float&                        sa0_lo,
    float&                        da1_lo,
    float&                        sa1_lo,
    float&                        da0_hi,
    float&                        sa0_hi,
    float&                        da1_hi,
    float&                        sa1_hi
) {
    const int m0 = group_id;
    const int m1 = group_id + 8;
    if (m0 < M) {
        const BlockQ8_1* a0_lo = activations + static_cast<size_t>(m0) * static_cast<size_t>(n_q8) + q8_off0;
        const BlockQ8_1* a0_hi = a0_lo + 1;
        const uint32_t* p0l = reinterpret_cast<const uint32_t*>(a0_lo->qs);
        const uint32_t* p0h = reinterpret_cast<const uint32_t*>(a0_hi->qs);
        fa0[0] = __ldg(p0l + tid_in_grp);
        fa0[2] = __ldg(p0l + tid_in_grp + 4);
        fa1[0] = __ldg(p0h + tid_in_grp);
        fa1[2] = __ldg(p0h + tid_in_grp + 4);
        const __half2 ds0l = __ldg(reinterpret_cast<const __half2*>(&a0_lo->d_f16));
        const __half2 ds0h = __ldg(reinterpret_cast<const __half2*>(&a0_hi->d_f16));
        da0_lo = __low2float(ds0l);
        sa0_lo = __high2float(ds0l);
        da0_hi = __low2float(ds0h);
        sa0_hi = __high2float(ds0h);
    } else {
        fa0[0] = 0u; fa0[2] = 0u;
        fa1[0] = 0u; fa1[2] = 0u;
        da0_lo = 0.0f; sa0_lo = 0.0f;
        da0_hi = 0.0f; sa0_hi = 0.0f;
    }
    if (m1 < M) {
        const BlockQ8_1* a1_lo = activations + static_cast<size_t>(m1) * static_cast<size_t>(n_q8) + q8_off0;
        const BlockQ8_1* a1_hi = a1_lo + 1;
        const uint32_t* p1l = reinterpret_cast<const uint32_t*>(a1_lo->qs);
        const uint32_t* p1h = reinterpret_cast<const uint32_t*>(a1_hi->qs);
        fa0[1] = __ldg(p1l + tid_in_grp);
        fa0[3] = __ldg(p1l + tid_in_grp + 4);
        fa1[1] = __ldg(p1h + tid_in_grp);
        fa1[3] = __ldg(p1h + tid_in_grp + 4);
        const __half2 ds1l = __ldg(reinterpret_cast<const __half2*>(&a1_lo->d_f16));
        const __half2 ds1h = __ldg(reinterpret_cast<const __half2*>(&a1_hi->d_f16));
        da1_lo = __low2float(ds1l);
        sa1_lo = __high2float(ds1l);
        da1_hi = __low2float(ds1h);
        sa1_hi = __high2float(ds1h);
    } else {
        fa0[1] = 0u; fa0[3] = 0u;
        fa1[1] = 0u; fa1[3] = 0u;
        da1_lo = 0.0f; sa1_lo = 0.0f;
        da1_hi = 0.0f; sa1_hi = 0.0f;
    }
}

/* 1x coalesced 128-byte LDG.E.128 load of 8 Q4_K rows into warp-private XOR-swizzled SMEM.
 * Wave 35: Template StreamW=false uses L1/L2 cached __ldg for small K<=1024 weights (< 3 MiB L2). */
template <bool StreamW = true>
__device__ __forceinline__ uint4 ldg_u4_q4k_mode(const void* ptr) {
    if constexpr (StreamW) {
        return ldg_u4_stream(ptr);
    } else {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    }
}

template <bool StreamW = true>
__device__ __forceinline__ void load_q4k_tile8_warp(
    TcbQ4kWarpSmem&               sm,
    const BlockQ4_K* __restrict__ weights,
    int                           out_features,
    int                           n_blocks,
    int                           n_base,
    int                           b,
    int                           lane
) {
    const int r0 = lane >> 3; /* 0..3 */
    const int u  = lane & 7;  /* 0..7 */
    const int gr0 = n_base + r0;
    const int gr1 = gr0 + 4;
    if (gr0 < out_features) {
        const BlockQ4_K* blk = weights + static_cast<int64_t>(gr0) * static_cast<int64_t>(n_blocks) + b;
        sm.qs[r0][u ^ r0] = ldg_u4_q4k_mode<StreamW>(blk->qs + u * 16);
    } else {
        sm.qs[r0][u ^ r0] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (gr1 < out_features) {
        const BlockQ4_K* blk = weights + static_cast<int64_t>(gr1) * static_cast<int64_t>(n_blocks) + b;
        sm.qs[r0 + 4][u ^ (r0 + 4)] = ldg_u4_q4k_mode<StreamW>(blk->qs + u * 16);
    } else {
        sm.qs[r0 + 4][u ^ (r0 + 4)] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane < 8) {
        const int gr = n_base + lane;
        if (gr < out_features) {
            sm.hdr[lane] = ldg_u4_q4k_mode<StreamW>(weights + static_cast<int64_t>(gr) * static_cast<int64_t>(n_blocks) + b);
        } else {
            sm.hdr[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncwarp();
}

/* Wave 35: Bank-free SMEM staging of M<=16 BlockQ8_1 activations directly in
 * mma.sync.m16n8k32.s8 A-fragment layout (1x LDS.128 per qb, 1x LDS.64 broadcast for d/s). */
template <int kMaxQ8, int kThreads>
__device__ __forceinline__ void stage_q8_m16_tcb_k32(
    const BlockQ8_1* __restrict__ activations,
    int                           n_q8,
    int                           num_tokens,
    int                           tid,
    uint4                         (&s_a_qs)[kMaxQ8][32],
    uint2                         (&s_a_ds)[kMaxQ8][8]
) {
    for (int idx = tid; idx < n_q8 * 32; idx += kThreads) {
        const int qb = idx >> 5;
        const int ln = idx & 31;
        const int g  = ln >> 2;
        const int t  = ln & 3;
        uint32_t q00 = 0u, q02 = 0u, q10 = 0u, q12 = 0u;
        if (g < num_tokens) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(
                activations[static_cast<size_t>(g) * static_cast<size_t>(n_q8) + qb].qs);
            q00 = __ldg(p0 + t);
            q02 = __ldg(p0 + t + 4);
        }
        if (g + 8 < num_tokens) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(
                activations[static_cast<size_t>(g + 8) * static_cast<size_t>(n_q8) + qb].qs);
            q10 = __ldg(p1 + t);
            q12 = __ldg(p1 + t + 4);
        }
        s_a_qs[qb][ln] = make_uint4(q00, q10, q02, q12);
    }
    for (int idx = tid; idx < n_q8 * 8; idx += kThreads) {
        const int qb = idx >> 3;
        const int g  = idx & 7;
        const uint32_t ds0 = (g < num_tokens)
            ? __ldg(reinterpret_cast<const uint32_t*>(
                &activations[static_cast<size_t>(g) * static_cast<size_t>(n_q8) + qb].d_f16))
            : 0u;
        const uint32_t ds1 = (g + 8 < num_tokens)
            ? __ldg(reinterpret_cast<const uint32_t*>(
                &activations[static_cast<size_t>(g + 8) * static_cast<size_t>(n_q8) + qb].d_f16))
            : 0u;
        s_a_ds[qb][g] = make_uint2(ds0, ds1);
    }
}

/* Wave 27: Zero-I2F magic conversions for Q4_K TC-B MMA epilogue.
 * 0x4B400000 (1.5 * 2^23 = 12,582,912.0f) is 0-ULP bit-exact for all |x| <= 2^22 (4,194,303).
 * Q4_K MMA dot |dt| <= 32 * 128 * 15 = 61,440 << 2^22.
 * 0x4B000000 (2^23 = 8,388,608.0f) is 0-ULP bit-exact for all u in [0..63]. */
__device__ __forceinline__ float i32_to_f32_magic(int32_t x) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(x)) - 12582912.0f;
}

__device__ __forceinline__ float u6_to_f32_magic(uint32_t u) {
    return __uint_as_float(0x4B000000u | u) - 8388608.0f;
}

/* Wave 29: 0-ULP bit-exact Q6_K zero-I2F fused-FMA magic (s_v in [-128..127], |d_i32| <= 65,536 < 2^22).
 * neg_fs_c = -(fs * 12582912.0f) is exact (|3*s_v| <= 384 < 2^9); |s_v * d_i32| <= 2^23 < 2^24. */
__device__ __forceinline__ float q6k_s8_to_f32_magic(int32_t s_v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(s_v)) - 12582912.0f;
}

__device__ __forceinline__ float q6k_mul_i32_magic(float fs, float neg_fs_c, int32_t d_i32) {
    return fmaf(fs, __uint_as_float(0x4B400000u + static_cast<uint32_t>(d_i32)), neg_fs_c);
}

__device__ __forceinline__ int32_t q6k_sc_u4_get(const uint4& sc4, int idx) {
    const uint32_t w = (idx < 4) ? sc4.x : ((idx < 8) ? sc4.y : ((idx < 12) ? sc4.z : sc4.w));
    return static_cast<int32_t>(static_cast<int8_t>((w >> ((idx & 3) * 8)) & 0xFFu));
}

/* Wave 43C: Zero-IADD3 Wave-40 scale unpack (^ 0x80808080 + __byte_perm - 8388736.0f). */
__device__ __forceinline__ float q6k_sc_u4_get_f32(const uint4& sc4, int idx) {
    const uint32_t w = (idx < 4) ? sc4.x : ((idx < 8) ? sc4.y : ((idx < 12) ? sc4.z : sc4.w));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t u = w ^ 0x80808080u;
    return __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u + static_cast<uint32_t>(idx & 3))) - 8388736.0f;
#else
    return q6k_s8_to_f32_magic(static_cast<int32_t>(static_cast<int8_t>((w >> ((idx & 3) * 8)) & 0xFFu)));
#endif
}

/* Evaluates ALL 4 chunks c=0..3 from 1x-loaded TcbQ4kWarpSmem (bit-exact vs B=1 DP4A!). */
__device__ __forceinline__ void q4k_tile8_mma_4c(
    const TcbQ4kWarpSmem&         sm,
    const BlockQ8_1* __restrict__ activations,
    int                           n_q8,
    int                           b,
    int                           M,
    int                           out_features,
    int                           n_base,
    int                           group_id,
    int                           tid_in_grp,
    bool                          is_first,
    float                         (&acc)[4][4]
) {
    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const bool ok0 = (n_base + c0_loc < out_features);
    const bool ok1 = (n_base + c1_loc < out_features);

    float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;
    uint32_t d0_03 = 0u, m0_03 = 0u, d0_47 = 0u, m0_47 = 0u;
    uint32_t d1_03 = 0u, m1_03 = 0u, d1_47 = 0u, m1_47 = 0u;
    if (ok0) unpack_q4k_hdr_u4(sm.hdr[c0_loc], d0, dm0, d0_03, m0_03, d0_47, m0_47);
    if (ok1) unpack_q4k_hdr_u4(sm.hdr[c1_loc], d1, dm1, d1_03, m1_03, d1_47, m1_47);

    const int32_t c_zero[4] = {0, 0, 0, 0};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t fa0[4], fa1[4];
        float da0_lo, sa0_lo, da1_lo, sa1_lo, da0_hi, sa0_hi, da1_hi, sa1_hi;
        load_q8_pair_m16(activations, n_q8, (b << 3) + 2 * c, group_id, tid_in_grp, M,
                         fa0, fa1, da0_lo, sa0_lo, da1_lo, sa1_lo, da0_hi, sa0_hi, da1_hi, sa1_hi);
        const uint32_t raw0 = reinterpret_cast<const uint32_t*>(&sm.qs[group_id][(2 * c) ^ group_id])[tid_in_grp];
        const uint32_t raw1 = reinterpret_cast<const uint32_t*>(&sm.qs[group_id][(2 * c + 1) ^ group_id])[tid_in_grp];
        const uint32_t fb_lo[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
        const uint32_t fb_hi[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };
        int32_t dt0[4], dt1[4];
        safe_mma_m16n8k32_s8(dt0, fa0, fb_lo, c_zero);
        safe_mma_m16n8k32_s8(dt1, fa1, fb_hi, c_zero);

        const int sh0 = (c & 1) * 16;
        const int sh1 = sh0 + 8;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ok0) {
            const uint32_t dp = (c < 2) ? d0_03 : d0_47;
            const uint32_t mp = (c < 2) ? m0_03 : m0_47;
            const float sc0 = u6_to_f32_magic((dp >> sh0) & 0x3Fu);
            const float sc1 = u6_to_f32_magic((dp >> sh1) & 0x3Fu);
            const float mn0 = u6_to_f32_magic((mp >> sh0) & 0x3Fu);
            const float mn1 = u6_to_f32_magic((mp >> sh1) & 0x3Fu);
            v0 = fmaf(d0, fmaf(sc0 * da0_lo, i32_to_f32_magic(dt0[0]), sc1 * da0_hi * i32_to_f32_magic(dt1[0])),
                      -dm0 * fmaf(mn0, sa0_lo, mn1 * sa0_hi));
            v2 = fmaf(d0, fmaf(sc0 * da1_lo, i32_to_f32_magic(dt0[2]), sc1 * da1_hi * i32_to_f32_magic(dt1[2])),
                      -dm0 * fmaf(mn0, sa1_lo, mn1 * sa1_hi));
        }
        if (ok1) {
            const uint32_t dp = (c < 2) ? d1_03 : d1_47;
            const uint32_t mp = (c < 2) ? m1_03 : m1_47;
            const float sc0 = u6_to_f32_magic((dp >> sh0) & 0x3Fu);
            const float sc1 = u6_to_f32_magic((dp >> sh1) & 0x3Fu);
            const float mn0 = u6_to_f32_magic((mp >> sh0) & 0x3Fu);
            const float mn1 = u6_to_f32_magic((mp >> sh1) & 0x3Fu);
            v1 = fmaf(d1, fmaf(sc0 * da0_lo, i32_to_f32_magic(dt0[1]), sc1 * da0_hi * i32_to_f32_magic(dt1[1])),
                      -dm1 * fmaf(mn0, sa0_lo, mn1 * sa0_hi));
            v3 = fmaf(d1, fmaf(sc0 * da1_lo, i32_to_f32_magic(dt0[3]), sc1 * da1_hi * i32_to_f32_magic(dt1[3])),
                      -dm1 * fmaf(mn0, sa1_lo, mn1 * sa1_hi));
        }
        if (is_first) {
            acc[c][0] = v0; acc[c][1] = v1; acc[c][2] = v2; acc[c][3] = v3;
        } else {
            acc[c][0] += v0; acc[c][1] += v1; acc[c][2] += v2; acc[c][3] += v3;
        }
    }
}

/* Wave 35: SMEM-staged Q4_K TC-B 4-chunk evaluator (2x LDS.128 + 2x LDS.64 broadcast per chunk).
 * Identical FP32 math & zero-I2F magic as q4k_tile8_mma_4c => 0-ULP bit-exact vs B=1! */
template <int kMaxQ8>
__device__ __forceinline__ void q4k_tile8_mma_4c_smem(
    const TcbQ4kWarpSmem& sm,
    const uint4           (&s_a_qs)[kMaxQ8][32],
    const uint2           (&s_a_ds)[kMaxQ8][8],
    int                   b,
    int                   out_features,
    int                   n_base,
    int                   group_id,
    int                   tid_in_grp,
    int                   lane,
    bool                  is_first,
    float                 (&acc)[4][4]
) {
    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const bool ok0 = (n_base + c0_loc < out_features);
    const bool ok1 = (n_base + c1_loc < out_features);

    float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;
    uint32_t d0_03 = 0u, m0_03 = 0u, d0_47 = 0u, m0_47 = 0u;
    uint32_t d1_03 = 0u, m1_03 = 0u, d1_47 = 0u, m1_47 = 0u;
    if (ok0) unpack_q4k_hdr_u4(sm.hdr[c0_loc], d0, dm0, d0_03, m0_03, d0_47, m0_47);
    if (ok1) unpack_q4k_hdr_u4(sm.hdr[c1_loc], d1, dm1, d1_03, m1_03, d1_47, m1_47);

    const int32_t c_zero[4] = {0, 0, 0, 0};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int qb_lo = (b << 3) + 2 * c;
        const int qb_hi = qb_lo + 1;
        const uint4 aq0 = s_a_qs[qb_lo][lane];
        const uint4 aq1 = s_a_qs[qb_hi][lane];
        const uint32_t fa0[4] = { aq0.x, aq0.y, aq0.z, aq0.w };
        const uint32_t fa1[4] = { aq1.x, aq1.y, aq1.z, aq1.w };
        const uint2 dsu_lo = s_a_ds[qb_lo][group_id];
        const uint2 dsu_hi = s_a_ds[qb_hi][group_id];
        const float2 f0l = __half22float2(*reinterpret_cast<const __half2*>(&dsu_lo.x));
        const float2 f1l = __half22float2(*reinterpret_cast<const __half2*>(&dsu_lo.y));
        const float2 f0h = __half22float2(*reinterpret_cast<const __half2*>(&dsu_hi.x));
        const float2 f1h = __half22float2(*reinterpret_cast<const __half2*>(&dsu_hi.y));

        const uint32_t raw0 = reinterpret_cast<const uint32_t*>(&sm.qs[group_id][(2 * c) ^ group_id])[tid_in_grp];
        const uint32_t raw1 = reinterpret_cast<const uint32_t*>(&sm.qs[group_id][(2 * c + 1) ^ group_id])[tid_in_grp];
        const uint32_t fb_lo[2] = { raw0 & 0x0F0F0F0Fu, raw1 & 0x0F0F0F0Fu };
        const uint32_t fb_hi[2] = { (raw0 >> 4) & 0x0F0F0F0Fu, (raw1 >> 4) & 0x0F0F0F0Fu };
        int32_t dt0[4], dt1[4];
        safe_mma_m16n8k32_s8(dt0, fa0, fb_lo, c_zero);
        safe_mma_m16n8k32_s8(dt1, fa1, fb_hi, c_zero);

        const int sh0 = (c & 1) * 16;
        const int sh1 = sh0 + 8;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ok0) {
            const uint32_t dp = (c < 2) ? d0_03 : d0_47;
            const uint32_t mp = (c < 2) ? m0_03 : m0_47;
            const float sc0 = u6_to_f32_magic((dp >> sh0) & 0x3Fu);
            const float sc1 = u6_to_f32_magic((dp >> sh1) & 0x3Fu);
            const float mn0 = u6_to_f32_magic((mp >> sh0) & 0x3Fu);
            const float mn1 = u6_to_f32_magic((mp >> sh1) & 0x3Fu);
            v0 = fmaf(d0, fmaf(sc0 * f0l.x, i32_to_f32_magic(dt0[0]), sc1 * f0h.x * i32_to_f32_magic(dt1[0])),
                      -dm0 * fmaf(mn0, f0l.y, mn1 * f0h.y));
            v2 = fmaf(d0, fmaf(sc0 * f1l.x, i32_to_f32_magic(dt0[2]), sc1 * f1h.x * i32_to_f32_magic(dt1[2])),
                      -dm0 * fmaf(mn0, f1l.y, mn1 * f1h.y));
        }
        if (ok1) {
            const uint32_t dp = (c < 2) ? d1_03 : d1_47;
            const uint32_t mp = (c < 2) ? m1_03 : m1_47;
            const float sc0 = u6_to_f32_magic((dp >> sh0) & 0x3Fu);
            const float sc1 = u6_to_f32_magic((dp >> sh1) & 0x3Fu);
            const float mn0 = u6_to_f32_magic((mp >> sh0) & 0x3Fu);
            const float mn1 = u6_to_f32_magic((mp >> sh1) & 0x3Fu);
            v1 = fmaf(d1, fmaf(sc0 * f0l.x, i32_to_f32_magic(dt0[1]), sc1 * f0h.x * i32_to_f32_magic(dt1[1])),
                      -dm1 * fmaf(mn0, f0l.y, mn1 * f0h.y));
            v3 = fmaf(d1, fmaf(sc0 * f1l.x, i32_to_f32_magic(dt0[3]), sc1 * f1h.x * i32_to_f32_magic(dt1[3])),
                      -dm1 * fmaf(mn0, f1l.y, mn1 * f1h.y));
        }
        if (is_first) {
            acc[c][0] = v0; acc[c][1] = v1; acc[c][2] = v2; acc[c][3] = v3;
        } else {
            acc[c][0] += v0; acc[c][1] += v1; acc[c][2] += v2; acc[c][3] += v3;
        }
    }
}

/* 1x coalesced 128-byte LDG.E.128 load of 8 Q6_K_SoA rows into warp-private XOR-swizzled SMEM.
 * Wave 43A: StreamW=false keeps SmallK (<= 1 MiB) Q6_K_SoA weights L2-cached on sm_86. */
template <bool StreamW = true>
__device__ __forceinline__ void load_q6k_tile8_warp(
    TcbQ6kWarpSmem&               sm,
    const uint8_t*   __restrict__ weights_soa,
    size_t                        row_stride,
    int                           out_features,
    int                           n_blocks,
    int                           n_base,
    int                           b,
    int                           lane
) {
    const int r0 = lane >> 3; /* 0..3 */
    const int u  = lane & 7;  /* 0..7 */
    const int gr0 = n_base + r0;
    const int gr1 = gr0 + 4;
    if (gr0 < out_features) {
        const uint8_t* rp = weights_soa + static_cast<size_t>(gr0) * row_stride;
        sm.ql[r0][u ^ r0] = ldg_u4_q4k_mode<StreamW>(rp + b * 128 + u * 16);
    } else {
        sm.ql[r0][u ^ r0] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (gr1 < out_features) {
        const uint8_t* rp = weights_soa + static_cast<size_t>(gr1) * row_stride;
        sm.ql[r0 + 4][u ^ (r0 + 4)] = ldg_u4_q4k_mode<StreamW>(rp + b * 128 + u * 16);
    } else {
        sm.ql[r0 + 4][u ^ (r0 + 4)] = make_uint4(0u, 0u, 0u, 0u);
    }
    const int r_qh = lane >> 2; /* 0..7 */
    const int u_qh = lane & 3;  /* 0..3 */
    const int gr_qh = n_base + r_qh;
    if (gr_qh < out_features) {
        const uint8_t* rp = weights_soa + static_cast<size_t>(gr_qh) * row_stride;
        sm.qh[r_qh][u_qh ^ (r_qh >> 1)] = ldg_u4_q4k_mode<StreamW>(rp + n_blocks * 128 + b * 64 + u_qh * 16);
    } else {
        sm.qh[r_qh][u_qh ^ (r_qh >> 1)] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane < 8) {
        const int gr = n_base + lane;
        if (gr < out_features) {
            const uint8_t* rp = weights_soa + static_cast<size_t>(gr) * row_stride;
            sm.sc[lane] = ldg_u4_q4k_mode<StreamW>(rp + n_blocks * 192 + b * 16);
            sm.d[lane]  = __ldg(reinterpret_cast<const uint16_t*>(rp + n_blocks * 208) + b);
        } else {
            sm.sc[lane] = make_uint4(0u, 0u, 0u, 0u);
            sm.d[lane]  = 0u;
        }
    }
    __syncwarp();
}

/* Evaluates ALL 4 chunks c=0..3 from 1x-loaded TcbQ6kWarpSmem (bit-exact vs B=1 DP4A!). */
__device__ __forceinline__ void q6k_tile8_mma_4c(
    const TcbQ6kWarpSmem&         sm,
    const BlockQ8_1* __restrict__ activations,
    int                           n_q8,
    int                           b,
    int                           M,
    int                           out_features,
    int                           n_base,
    int                           group_id,
    int                           tid_in_grp,
    bool                          is_first,
    float                         (&acc)[4][4]
) {
    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const bool ok0 = (n_base + c0_loc < out_features);
    const bool ok1 = (n_base + c1_loc < out_features);
    const float db0 = ok0 ? ult::f16_to_f32(sm.d[c0_loc]) : 0.0f;
    const float db1 = ok1 ? ult::f16_to_f32(sm.d[c1_loc]) : 0.0f;
    const uint4 sc0_u4 = ok0 ? sm.sc[c0_loc] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 sc1_u4 = ok1 ? sm.sc[c1_loc] : make_uint4(0u, 0u, 0u, 0u);
    const int m0 = group_id;
    const int m1 = group_id + 8;
    const int32_t c_zero[4] = {0, 0, 0, 0};

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int n   = c >> 1;
        const int sub = c & 1;
        const int qb  = (b << 3) + n * 4;
        const uint32_t ql0_v = reinterpret_cast<const uint32_t*>(&sm.ql[group_id][(n * 4 + sub) ^ group_id])[tid_in_grp];
        const uint32_t ql1_v = reinterpret_cast<const uint32_t*>(&sm.ql[group_id][(n * 4 + 2 + sub) ^ group_id])[tid_in_grp];
        const uint32_t qh_v  = reinterpret_cast<const uint32_t*>(&sm.qh[group_id][(n * 2 + sub) ^ (group_id >> 1)])[tid_in_grp];
        const int sc_off = n * 8 + sub;
        float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t fa[2] = {0u, 0u};
            float da0 = 0.0f, da1 = 0.0f;
            if (m0 < M) {
                const BlockQ8_1* a0 = activations + static_cast<size_t>(m0) * static_cast<size_t>(n_q8) + qb + g;
                fa[0] = __ldg(reinterpret_cast<const uint32_t*>(a0->qs) + sub * 4 + tid_in_grp);
                da0   = ult::f16_to_f32(__ldg(&a0->d_f16));
            }
            if (m1 < M) {
                const BlockQ8_1* a1 = activations + static_cast<size_t>(m1) * static_cast<size_t>(n_q8) + qb + g;
                fa[1] = __ldg(reinterpret_cast<const uint32_t*>(a1->qs) + sub * 4 + tid_in_grp);
                da1   = ult::f16_to_f32(__ldg(&a1->d_f16));
            }
            uint32_t q6_w;
            if (g == 0)      q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v, qh_v);
            else if (g == 1) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v, qh_v);
            else if (g == 2) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v, qh_v);
            else             q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v, qh_v);
            const uint32_t fb[1] = { q6_w };
            int32_t d_i32[4];
            safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);
            const float fs0 = q6k_sc_u4_get_f32(sc0_u4, sc_off + 2 * g);
            const float fs1 = q6k_sc_u4_get_f32(sc1_u4, sc_off + 2 * g);
            const float nfs0 = -(fs0 * 12582912.0f);
            const float nfs1 = -(fs1 * 12582912.0f);
            const float p0 = q6k_mul_i32_magic(fs0, nfs0, d_i32[0]);
            const float p1 = q6k_mul_i32_magic(fs1, nfs1, d_i32[1]);
            const float p2 = q6k_mul_i32_magic(fs0, nfs0, d_i32[2]);
            const float p3 = q6k_mul_i32_magic(fs1, nfs1, d_i32[3]);
            if (g == 0) {
                ss0 = da0 * p0;
                ss1 = da0 * p1;
                ss2 = da1 * p2;
                ss3 = da1 * p3;
            } else {
                ss0 = fmaf(da0, p0, ss0);
                ss1 = fmaf(da0, p1, ss1);
                ss2 = fmaf(da1, p2, ss2);
                ss3 = fmaf(da1, p3, ss3);
            }
        }
        if (is_first) {
            acc[c][0] = ok0 ? (db0 * ss0) : 0.0f;
            acc[c][1] = ok1 ? (db1 * ss1) : 0.0f;
            acc[c][2] = ok0 ? (db0 * ss2) : 0.0f;
            acc[c][3] = ok1 ? (db1 * ss3) : 0.0f;
        } else {
            if (ok0) { acc[c][0] = fmaf(db0, ss0, acc[c][0]); acc[c][2] = fmaf(db0, ss2, acc[c][2]); }
            if (ok1) { acc[c][1] = fmaf(db1, ss1, acc[c][1]); acc[c][3] = fmaf(db1, ss3, acc[c][3]); }
        }
    }
}

/* Wave 38: SMEM-staged Q6_K_SoA TC-B 4-chunk evaluator (reuses stage_q8_m16_tcb_k32 s_a_qs/s_a_ds).
 * Identical FP32 math & zero-I2F fused-FMA magic as q6k_tile8_mma_4c => 0-ULP bit-exact vs B=1! */
template <int kMaxQ8>
__device__ __forceinline__ void q6k_tile8_mma_4c_smem(
    const TcbQ6kWarpSmem& sm,
    const uint4           (&s_a_qs)[kMaxQ8][32],
    const uint2           (&s_a_ds)[kMaxQ8][8],
    int                   b,
    int                   out_features,
    int                   n_base,
    int                   group_id,
    int                   tid_in_grp,
    int                   lane,
    bool                  is_first,
    float                 (&acc)[4][4]
) {
    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const bool ok0 = (n_base + c0_loc < out_features);
    const bool ok1 = (n_base + c1_loc < out_features);
    const float db0 = ok0 ? ult::f16_to_f32(sm.d[c0_loc]) : 0.0f;
    const float db1 = ok1 ? ult::f16_to_f32(sm.d[c1_loc]) : 0.0f;
    const uint4 sc0_u4 = ok0 ? sm.sc[c0_loc] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 sc1_u4 = ok1 ? sm.sc[c1_loc] : make_uint4(0u, 0u, 0u, 0u);
    const int32_t c_zero[4] = {0, 0, 0, 0};

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int n   = c >> 1;
        const int sub = c & 1;
        const int qb  = (b << 3) + n * 4;
        const uint32_t ql0_v = reinterpret_cast<const uint32_t*>(&sm.ql[group_id][(n * 4 + sub) ^ group_id])[tid_in_grp];
        const uint32_t ql1_v = reinterpret_cast<const uint32_t*>(&sm.ql[group_id][(n * 4 + 2 + sub) ^ group_id])[tid_in_grp];
        const uint32_t qh_v  = reinterpret_cast<const uint32_t*>(&sm.qh[group_id][(n * 2 + sub) ^ (group_id >> 1)])[tid_in_grp];
        const int sc_off = n * 8 + sub;
        float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 aq = s_a_qs[qb + g][lane];
            const uint32_t fa[2] = { (sub == 0) ? aq.x : aq.z, (sub == 0) ? aq.y : aq.w };
            const uint2 dsu = s_a_ds[qb + g][group_id];
            const float da0 = __low2float(*reinterpret_cast<const __half2*>(&dsu.x));
            const float da1 = __low2float(*reinterpret_cast<const __half2*>(&dsu.y));
            uint32_t q6_w;
            if (g == 0)      q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v, qh_v);
            else if (g == 1) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v, qh_v);
            else if (g == 2) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v, qh_v);
            else             q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v, qh_v);
            const uint32_t fb[1] = { q6_w };
            int32_t d_i32[4];
            safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);
            const float fs0 = q6k_sc_u4_get_f32(sc0_u4, sc_off + 2 * g);
            const float fs1 = q6k_sc_u4_get_f32(sc1_u4, sc_off + 2 * g);
            const float nfs0 = -(fs0 * 12582912.0f);
            const float nfs1 = -(fs1 * 12582912.0f);
            const float p0 = q6k_mul_i32_magic(fs0, nfs0, d_i32[0]);
            const float p1 = q6k_mul_i32_magic(fs1, nfs1, d_i32[1]);
            const float p2 = q6k_mul_i32_magic(fs0, nfs0, d_i32[2]);
            const float p3 = q6k_mul_i32_magic(fs1, nfs1, d_i32[3]);
            if (g == 0) {
                ss0 = da0 * p0;
                ss1 = da0 * p1;
                ss2 = da1 * p2;
                ss3 = da1 * p3;
            } else {
                ss0 = fmaf(da0, p0, ss0);
                ss1 = fmaf(da0, p1, ss1);
                ss2 = fmaf(da1, p2, ss2);
                ss3 = fmaf(da1, p3, ss3);
            }
        }
        if (is_first) {
            acc[c][0] = ok0 ? (db0 * ss0) : 0.0f;
            acc[c][1] = ok1 ? (db1 * ss1) : 0.0f;
            acc[c][2] = ok0 ? (db0 * ss2) : 0.0f;
            acc[c][3] = ok1 ? (db1 * ss3) : 0.0f;
        } else {
            if (ok0) {
                acc[c][0] = __fadd_rn(acc[c][0], __fmul_rn(db0, ss0));
                acc[c][2] = __fadd_rn(acc[c][2], __fmul_rn(db0, ss2));
            }
            if (ok1) {
                acc[c][1] = __fadd_rn(acc[c][1], __fmul_rn(db1, ss1));
                acc[c][3] = __fadd_rn(acc[c][3], __fmul_rn(db1, ss3));
            }
        }
    }
}

/* Stores all 4 chunks c=0..3 for one 16x8 tile into s_red[wid][4][16][8] (1 barrier total!). */
__device__ __forceinline__ void store_warp_tile8_4c(
    float        (&s_red_w)[4][16][8],
    const float  (&acc)[4][4],
    int          group_id,
    int          tid_in_grp
) {
    const int m0 = group_id;
    const int m1 = group_id + 8;
    const int n0 = tid_in_grp * 2;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        s_red_w[c][m0][n0 + 0] = acc[c][0];
        s_red_w[c][m0][n0 + 1] = acc[c][1];
        s_red_w[c][m1][n0 + 0] = acc[c][2];
        s_red_w[c][m1][n0 + 1] = acc[c][3];
    }
}

/* Exact B=1 XOR-butterfly reduction: warp-first (w), then chunk (c) over s_red[kWarps][4][16][8]. */
template <int kWarps>
__device__ __forceinline__ float reduce_wc_exact_tile8(
    const float s_red[kWarps][4][16][8],
    int         m,
    int         n
) {
    static_assert(kWarps == 4 || kWarps == 8, "kWarps must be 4 or 8");
    float rc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if constexpr (kWarps == 4) {
            rc[c] = (s_red[0][c][m][n] + s_red[2][c][m][n]) +
                    (s_red[1][c][m][n] + s_red[3][c][m][n]);
        } else {
            const float p0 = s_red[0][c][m][n] + s_red[4][c][m][n];
            const float p2 = s_red[2][c][m][n] + s_red[6][c][m][n];
            const float p1 = s_red[1][c][m][n] + s_red[5][c][m][n];
            const float p3 = s_red[3][c][m][n] + s_red[7][c][m][n];
            rc[c] = (p0 + p2) + (p1 + p3);
        }
    }
    return (rc[0] + rc[2]) + (rc[1] + rc[3]);
}

} /* namespace ult::quant::tcb */

#endif /* defined(__CUDACC__) */

#endif /* ULT_QUANT_TCB_M16_CUH */
