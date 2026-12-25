#include "ult/core/ult_ptx.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/quant/tcb_m16.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kGemvWarpsPerCta = 4;
constexpr int kGemvThreads     = kGemvWarpsPerCta * 32;
constexpr int kW2SmemQ8Tile    = 256; /* 256 BlockQ8_1_Pre = 10,240 B = K_tile 8192 */
constexpr int kQ8SmemMaxBlks    = 256; /* 256 BlockQ8_1 SoA = 10,240 B = K <= 8192 (4 CTAs/SM in 48 KiB!) */
constexpr int kQ8SmemMaxBlks128 = 128; /* 128 BlockQ8_1     =  4,608 B = K <= 4096 (for M=4 & LM-head) */
constexpr int kMaxLmHeadCtas   = 256;

/* Enable max SMEM carveout (100 KiB on sm_86) once per device per distinct kernel Tag!
 * Unique <Tag> prevents template-type aliasing across kernels sharing the same function signature. */
template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once(KernelFn fn) {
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

/* Branchless IEEE-754 FP32 -> BF16-rounded FP32 (bit-exact match to bf16_to_f32(f32_to_bf16(x))
 * for all finite, +/-0, and +/-Inf values; maps NaN -> -FLT_MAX for argmax tie-break safety). */
__device__ __forceinline__ float f32_to_bf16_f32_argmax(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return isnan(x) ? -FLT_MAX : ult::bf16_to_f32(ult::f32_to_bf16(x));
#else
    const uint32_t u = __float_as_uint(x);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bf = (u + 0x00007FFFu + lsb) >> 16;
    return isnan(x) ? -FLT_MAX : __uint_as_float(bf << 16);
#endif
}

/* Dynamic SM count query (cached per device, fallback 28 on RTX 3060). */
inline int gpu_sm_count_for_device() {
    thread_local int cached_dev = -1;
    thread_local int cached_sms = 28;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 28;
    }
    if (dev != cached_dev) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            (void)cudaGetLastError();
            return 28;
        }
        cached_sms = sms;
        cached_dev = dev;
    }
    return cached_sms;
}

/* Dynamic SM-aligned CTA count for single-token LM-head argmax (Wave 18: 224 = 28*8 on RTX 3060,
 * 2x occupancy at REG<=64, 0% tail, <= kMaxLmHeadCtas=256). */
inline int lm_head_ctas_for_device() {
    const int sms = gpu_sm_count_for_device();
    int ctas = sms * 8;
    if (ctas < 32) ctas = 32;
    if (ctas > kMaxLmHeadCtas) ctas = kMaxLmHeadCtas;
    return ctas;
}

/* Batch M=4/8/16 LM-head argmax CTA count (preserves caller >= M * 128 buffer contract). */
inline int lm_head_batch_ctas_for_device() {
    const int sms = gpu_sm_count_for_device();
    int ctas = sms * 4;
    if (ctas < 32) ctas = 32;
    if (ctas > 128) ctas = 128;
    return ctas;
}

/* Zero-padding SoA SMEM BlockQ8_1 layout (exact 40 B/blk: 32 B qs + 8 B (d,s)). */
template <int N>
struct alignas(16) SmemQ8SoA {
    int32_t qs[N][8];
    float2  ds[N];
};

template <int N>
__device__ __forceinline__ void stage_q8_1_soa_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8SoA<N>&                 dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst.qs[i][k] = __ldg(s32 + k);
        }
        dst.ds[i] = make_float2(
            ult::f16_to_f32(__ldg(&src[i].d_f16)),
            ult::f16_to_f32(__ldg(&src[i].s_f16)));
    }
}

/* Zero-conflict bijective swizzled SMEM BlockQ8_1 layout (exact 40 B/blk, ZERO padding, ZERO bank conflicts!).
 *   N == 64 (512 int32): bank = ((q>>1)&31) ^ ((xi>>2)&1) -> 32/32 distinct banks for BOTH Q4_K and Q6_K!
 *   N == 32 (256 int32): bank = (((q>>2)&7)<<2) | (((xi>>2)&1)<<1) | (((xi>>1)&1)^((q>>1)&1)) -> 32/32 distinct banks! */
__device__ __forceinline__ int swiz_q8_64(int q, int xi) {
    return ((xi & 3) << 7) | ((q & 1) << 6) | ((xi & 4) << 3) | (((q >> 1) & 31) ^ ((xi >> 2) & 1));
}
using ult::quant::swiz_ds_64;
using ult::quant::swiz_ds_32;
using ult::quant::SmemQ8Int4Swiz64;
using ult::quant::SmemQ8Int4Swiz32;
__device__ __forceinline__ int swiz_q8_32(int q, int xi) {
    return ((xi & 1) << 7) | ((q & 3) << 5) | (((q >> 2) & 7) << 2) |
           (((xi >> 2) & 1) << 1) | (((xi >> 1) & 1) ^ ((q >> 1) & 1));
}

template <int N>
struct alignas(16) SmemQ8Swiz {
    static_assert(N == 32 || N == 64, "SmemQ8Swiz supports N in {32, 64}");
    int32_t qs[N * 8];
    float   d[N];
    float   s[N];
    __device__ __forceinline__ int32_t load_q(int q, int xi) const {
        if constexpr (N == 64) return qs[swiz_q8_64(q, xi)];
        else                   return qs[swiz_q8_32(q, xi)];
    }
    __device__ __forceinline__ float load_d(int q) const {
        if constexpr (N == 64) return d[swiz_ds_64(q)];
        else                   return d[q];
    }
    __device__ __forceinline__ float load_s(int q) const {
        if constexpr (N == 64) return s[swiz_ds_64(q)];
        else                   return s[q];
    }
};

template <int N>
__device__ __forceinline__ void stage_q8_1_swiz_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Swiz<N>&                dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (N == 64) dst.qs[swiz_q8_64(i, k)] = __ldg(s32 + k);
            else                   dst.qs[swiz_q8_32(i, k)] = __ldg(s32 + k);
        }
        const int dsi = (N == 64) ? swiz_ds_64(i) : i;
        dst.d[dsi] = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst.s[dsi] = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

/* Shared SmemQ8Int4Swiz64 lives in ult/quant/ggml_vecdotq.cuh. */
/* Alignment-safe global loads (BlockQ8_1 is 36 B -> qs is 4B-aligned, NOT 16B-aligned) + STS.128! */
__device__ __forceinline__ void stage_q8_1_int4_swiz_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64&             dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src[i].qs);
        const int idx = swiz_ds_64(i);
        dst.qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
        dst.qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        dst.d[idx] = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst.s[idx] = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

__device__ __forceinline__ void stage_q8_1_int4_swiz_smem_batch(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64              dst[8],
    int                           n_q8,
    int                           num_tokens,
    int                           tid
) {
    const int total = num_tokens * n_q8;
    for (int i = tid; i < total; i += kGemvThreads) {
        const int m = i / n_q8;
        const int q = i - m * n_q8;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src[i].qs);
        const int idx = swiz_ds_64(q);
        dst[m].qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
        dst[m].qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        dst[m].d[idx] = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst[m].s[idx] = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

/* Compact SMEM BlockQ8_1 representation (40 B: pre-converted FP32 d, s + 8 x int32 qs). */
struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float   d;
    float   s;
};

__device__ __forceinline__ void stage_q8_1_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8_1*        __restrict__ dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst[i].qs[k] = __ldg(s32 + k);
        }
        dst[i].d = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst[i].s = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

/* Shared helper: dot one BlockQ4_K chunk (64 weights = 2x32B) against two SmemQ8_1/global Q8_1 blocks
 * using 128-bit ldg_u4 (qs + c*32 is provably 16B-aligned since sizeof(BlockQ4_K)=144, offsetof(qs)=16). */
__device__ __forceinline__ float q4k_chunk64_u4_dot(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    float                         d,
    float                         dmin,
    const int32_t*                x0_u32,
    const int32_t*                x1_u32,
    float                         dx0,
    float                         sx0,
    float                         dx1,
    float                         sx1
) {
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_exact(qs_ptr + 16);

    int32_t dot0 = 0;
    int32_t dot1 = 0;
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), x0_u32[0], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), x1_u32[0], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), x0_u32[1], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), x1_u32[1], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), x0_u32[2], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), x1_u32[2], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), x0_u32[3], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), x1_u32[3], dot1);

    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), x0_u32[4], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), x1_u32[4], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), x0_u32[5], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), x1_u32[5], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), x0_u32[6], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), x1_u32[6], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), x0_u32[7], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), x1_u32[7], dot1);

    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* Vectorized LDS.128 bank-free Q4_K chunk64 dot (bit-exact match to q4k_chunk64_u4_dot). */
__device__ __forceinline__ float q4k_chunk64_u4_dot_swiz(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    float                         d,
    float                         dmin,
    const uint4&                  x0a,
    const uint4&                  x0b,
    const uint4&                  x1a,
    const uint4&                  x1b,
    float                         dx0,
    float                         sx0,
    float                         dx1,
    float                         sx1
) {
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_exact(qs_ptr + 16);

    int32_t dot0 = 0;
    int32_t dot1 = 0;
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dot1);

    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dot1);

    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* Wave 12: Single LDG.128 header (d, dmin, scales[12]) + LDS.128 bank-free Q4_K chunk64 dot. */
__device__ __forceinline__ float q4k_chunk64_u4_dot_swiz_hdr(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    const uint4&                  x0a,
    const uint4&                  x0b,
    const uint4&                  x1a,
    const uint4&                  x1b,
    float                         dx0,
    float                         sx0,
    float                         dx1,
    float                         sx1
) {
    float d = 0.0f, dmin = 0.0f;
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::q4k_load_header_u4(blk, d, dmin, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_exact(qs_ptr + 16);

    int32_t dot0 = 0;
    int32_t dot1 = 0;
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dot1);

    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dot1);

    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* Wave 18: Streaming LDG.128.CS variant of q4k_chunk64_u4_dot_swiz_hdr (evicts one-shot weights from L2). */
__device__ __forceinline__ float q4k_chunk64_u4_dot_swiz_hdr_cs(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    const uint4&                  x0a,
    const uint4&                  x0b,
    const uint4&                  x1a,
    const uint4&                  x1b,
    float                         dx0,
    float                         sx0,
    float                         dx1,
    float                         sx1
) {
    float d = 0.0f, dmin = 0.0f;
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::q4k_load_header_u4_cs(blk, d, dmin, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_cs_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_cs_exact(qs_ptr + 16);

    int32_t dot0 = 0;
    int32_t dot1 = 0;
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dot1);

    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dot1);

    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* =========================================================================
 * Wave 11/12/18: Persistent SM-Aligned Streaming Q4_K GEMV Kernel (1 warp/row)
 *   - Bank-free SmemQ8Int4Swiz64 + LDS.128 + single LDG.128.CS header & qs
 *   - SmemBlks=192 (7,680 B) fits 6 CTAs/SM in default 48 KiB SMEM (168 CTAs on 28 SMs)
 *   - SmemBlks=256 (10,240 B) fits 4 CTAs/SM in default 48 KiB SMEM (112 CTAs on 28 SMs)
 * ========================================================================= */
template <int SmemBlks>
__global__ __launch_bounds__(kGemvThreads, (SmemBlks == 256) ? 4 : 6) void gemv_q4k_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    constexpr bool UseSmem = (SmemBlks > 0);
    constexpr int  NumChunks = UseSmem ? ((SmemBlks + 63) / 64) : 1;
    __shared__ SmemQ8Int4Swiz64 s_q8[NumChunks];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;

    if constexpr (UseSmem) {
        ult::quant::stage_q8_1_int4_swiz_chunks<NumChunks, kGemvThreads>(activations, s_q8, n_blocks << 3, tid);
        __syncthreads();
    }

    for (int row = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
         row < out_features; row += stride) {
        float acc = 0.0f;
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ4_K* row_w = weights + row_off;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            if constexpr (UseSmem) {
                const int ch = b >> 3;
                const int q0 = ((b & 7) << 3) + (2 * c + 0);
                const int q1 = q0 + 1;
                const auto& sc = s_q8[ch];
                const uint4 x0a = sc.load_q4(q0, 0);
                const uint4 x0b = sc.load_q4(q0, 1);
                const uint4 x1a = sc.load_q4(q1, 0);
                const uint4 x1b = sc.load_q4(q1, 1);
                acc += q4k_chunk64_u4_dot_swiz_hdr_cs(
                    blk, c, x0a, x0b, x1a, x1b,
                    sc.load_d(q0), sc.load_s(q0), sc.load_d(q1), sc.load_s(q1));
            } else {
                const float d    = ult::f16_to_f32(__ldg(&blk->d));
                const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
                const int q8_i0 = (b << 3) + (2 * c + 0);
                const int q8_i1 = (b << 3) + (2 * c + 1);
                const BlockQ8_1* bq0 = activations + q8_i0;
                const BlockQ8_1* bq1 = activations + q8_i1;
                acc += q4k_chunk64_u4_dot(
                    blk, c, d, dmin,
                    reinterpret_cast<const int32_t*>(bq0->qs),
                    reinterpret_cast<const int32_t*>(bq1->qs),
                    ult::f16_to_f32(__ldg(&bq0->d_f16)), ult::f16_to_f32(__ldg(&bq0->s_f16)),
                    ult::f16_to_f32(__ldg(&bq1->d_f16)), ult::f16_to_f32(__ldg(&bq1->s_f16)));
            }
        }

        const float sum = ult::warp_reduce_sum(acc);
        if (lane == 0) {
            out_bf16[row] = ult::f32_to_bf16(sum);
        }
    }
}

/* =========================================================================
 * Q4_K Small-K (n_blocks <= 4, e.g. LFM2 K=1024) 16-Lane Dual-Row Zero-SMEM
 *   - Wave 10/11: 8 sub-warps/CTA (2 rows/warp), LDG.128, 4-shuffle subwarp16_reduce_sum!
 *   - 0 B activation SMEM, 0 __syncthreads(), 0 LDS! 8 CTAs/SM launch bounds!
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q4k_smallk_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 4;
    const int sl     = tid & 15;
    const int b_lane = sl >> 2;
    const int c      = sl & 3;
    const int stride = static_cast<int>(gridDim.x) * 8;

    uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
    if (b_lane < n_blocks) {
        const BlockQ8_1* bq0 = activations + (b_lane << 3) + (2 * c + 0);
        const BlockQ8_1* bq1 = bq0 + 1;
        x0a = ult::quant::ldg_q8_half4(bq0, 0);
        x0b = ult::quant::ldg_q8_half4(bq0, 1);
        x1a = ult::quant::ldg_q8_half4(bq1, 0);
        x1b = ult::quant::ldg_q8_half4(bq1, 1);
        dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
    }

    for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride) {
        const int row = row_base + sub_id;
        float acc = 0.0f;
        if (row < out_features && b_lane < n_blocks) {
            const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
            acc = q4k_chunk64_u4_dot_swiz_hdr(blk, c, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
        }
        const float sum = ult::subwarp16_reduce_sum(acc);
        if (sl == 0 && row < out_features) {
            out_bf16[row] = ult::f32_to_bf16(sum);
        }
    }
}

/* =========================================================================
 * Q4_K K<=2048 (5 <= n_blocks <= 8, e.g. LFM3 K=2048) Zero-SMEM Register-Pinned
 *   - Wave 12: 2-rows/warp (8 rows/CTA), single LDG.128 header, 8 CTAs/SM!
 * ========================================================================= */
template <bool StreamCs = false>
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q4k_k2048_reg_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;
    const int stride  = static_cast<int>(gridDim.x) * (kGemvWarpsPerCta * 2);

    uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
    if (b_lane < n_blocks) {
        const BlockQ8_1* bq0 = activations + (b_lane << 3) + (2 * c + 0);
        const BlockQ8_1* bq1 = bq0 + 1;
        x0a = ult::quant::ldg_q8_half4(bq0, 0);
        x0b = ult::quant::ldg_q8_half4(bq0, 1);
        x1a = ult::quant::ldg_q8_half4(bq1, 0);
        x1b = ult::quant::ldg_q8_half4(bq1, 1);
        dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
    }

    for (int row0 = static_cast<int>(blockIdx.x) * (kGemvWarpsPerCta * 2) + warp_id * 2;
         row0 < out_features; row0 += stride) {
        const int row1 = row0 + 1;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (b_lane < n_blocks) {
            const BlockQ4_K* blk0 = weights + static_cast<int64_t>(row0) * n_blocks + b_lane;
            if constexpr (StreamCs) {
                acc0 = q4k_chunk64_u4_dot_swiz_hdr_cs(blk0, c, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
            } else {
                acc0 = q4k_chunk64_u4_dot_swiz_hdr(blk0, c, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
            }
            if (row1 < out_features) {
                const BlockQ4_K* blk1 = blk0 + n_blocks;
                if constexpr (StreamCs) {
                    acc1 = q4k_chunk64_u4_dot_swiz_hdr_cs(blk1, c, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                } else {
                    acc1 = q4k_chunk64_u4_dot_swiz_hdr(blk1, c, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                }
            }
        }
        const float sum0 = ult::warp_reduce_sum(acc0);
        if (lane == 0) out_bf16[row0] = ult::f32_to_bf16(sum0);
        if (row1 < out_features) {
            const float sum1 = ult::warp_reduce_sum(acc1);
            if (lane == 0) out_bf16[row1] = ult::f32_to_bf16(sum1);
        }
    }
}

/* =========================================================================
 * Wave 8: Q4_K M=1..4 Persistent Bank-Free SmemQ8Int4Swiz{32,64}[4] (full 64 KiB L1!)
 *   - SmallK == true  (n_blocks <= 4): SmemQ8Int4Swiz32[4] (5,120 B, 8 CTAs/SM), exact B=1 smallk FP order.
 *   - SmallK == false (5 <= n_blocks <= 8): SmemQ8Int4Swiz64[4] (10,240 B, 6 CTAs/SM), exact B=1 k2048 FP order.
 * ========================================================================= */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 8 : 6) void gemv_q4k_m4_smem_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[4];
    const int tid     = static_cast<int>(threadIdx.x);
    const int n_q8    = n_blocks << 3;
    const size_t n_out = static_cast<size_t>(out_features);

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    if constexpr (SmallK) {
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b_lane = sl >> 2;
        const int c      = sl & 3;
        const int shift0 = (c & 1) * 16;
        const int stride = static_cast<int>(gridDim.x) * 8;
        for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride) {
            const int row = row_base + sub_id;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (row < out_features && b_lane < n_blocks) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
                const float d    = ult::f16_to_f32(__ldg(&blk->d));
                const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
                const uint32_t d_pack = (c < 2) ? d03 : d47;
                const uint32_t m_pack = (c < 2) ? m03 : m47;
                const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
                const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, (shift0 + 8));
                const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
                const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, (shift0 + 8));
                const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
                const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
                const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
                const int i0 = (b_lane << 3) + (2 * c + 0);
                const int i1 = i0 + 1;
                auto do_tok = [&](int m, float& acc) {
                    uint4 xa = s_q8[m].load_q4(i0, 0);
                    int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                    dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                    xa = s_q8[m].load_q4(i0, 1);
                    dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                    dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                    uint4 xb = s_q8[m].load_q4(i1, 0);
                    int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                    dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                    xb = s_q8[m].load_q4(i1, 1);
                    dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                    dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                    const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                             sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                    const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                    acc = fmaf(d, sum_d, -dmin * sum_m);
                };
                do_tok(0, acc0);
                if (num_tokens > 1) do_tok(1, acc1);
                if (num_tokens > 2) do_tok(2, acc2);
                if (num_tokens > 3) do_tok(3, acc3);
            }
            const float r = ult::subwarp16_reduce_sum_4_exact(acc0, acc1, acc2, acc3, sl);
            if ((sl & 3) == 0 && row < out_features) {
                const int m = sl >> 2;
                if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int bid     = static_cast<int>(blockIdx.x);
        const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;
        const int b_lane  = lane >> 2;
        const int c       = lane & 3;
        const int shift0  = (c & 1) * 16;
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < out_features; row += stride) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (b_lane < n_blocks) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
                const float d    = ult::f16_to_f32(__ldg(&blk->d));
                const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
                const uint32_t d_pack = (c < 2) ? d03 : d47;
                const uint32_t m_pack = (c < 2) ? m03 : m47;
                const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
                const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, (shift0 + 8));
                const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
                const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, (shift0 + 8));
                const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
                const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
                const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
                const int i0 = (b_lane << 3) + (2 * c + 0);
                const int i1 = i0 + 1;
                auto do_tok = [&](int m, float& acc) {
                    uint4 xa = s_q8[m].load_q4(i0, 0);
                    int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                    dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                    xa = s_q8[m].load_q4(i0, 1);
                    dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                    dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                    uint4 xb = s_q8[m].load_q4(i1, 0);
                    int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                    dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                    xb = s_q8[m].load_q4(i1, 1);
                    dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                    dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                    const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                             sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                    const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                    acc = fmaf(d, sum_d, -dmin * sum_m);
                };
                do_tok(0, acc0);
                if (num_tokens > 1) do_tok(1, acc1);
                if (num_tokens > 2) do_tok(2, acc2);
                if (num_tokens > 3) do_tok(3, acc3);
            }
            const float r = ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
            if ((lane & 7) == 0) {
                const int m = lane >> 3;
                if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* Wave 10: 128-Thread 2-Rows/Warp (8 rows/CTA) Q4_K M=1..4 K-Tiled (for out_features < 2048). */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q4k_m4_ktiled_128t_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[4];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * (kGemvWarpsPerCta * 2) + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;
    const int shift0  = (c & 1) * 16;
    const int shift1  = shift0 + 8;
    const BlockQ4_K* row0_w = (row0 < out_features)
        ? (weights + static_cast<int64_t>(row0) * static_cast<int64_t>(n_blocks)) : nullptr;
    const BlockQ4_K* row1_w = (row1 < out_features)
        ? (weights + static_cast<int64_t>(row1) * static_cast<int64_t>(n_blocks)) : nullptr;

    auto eval_row = [&](const BlockQ4_K* blk, int q0, int q1,
                        float& a0, float& a1, float& a2, float& a3) {
        float d = 0.f, dmin = 0.f;
        uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
        ult::quant::q4k_load_header_u4(blk, d, dmin, d03, m03, d47, m47);
        const uint32_t d_pack = (c < 2) ? d03 : d47;
        const uint32_t m_pack = (c < 2) ? m03 : m47;
        const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
        const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
        const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
        const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);
        const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
        const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
        const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
        auto do_tok = [&](int m, float& acc) {
            uint4 xa = s_q8[m].load_q4(q0, 0);
            int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
            dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
            dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
            dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
            xa = s_q8[m].load_q4(q0, 1);
            dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
            dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
            dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
            dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
            uint4 xb = s_q8[m].load_q4(q1, 0);
            int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
            dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
            dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
            dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
            xb = s_q8[m].load_q4(q1, 1);
            dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
            dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
            dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
            dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
            const float sum_d = fmaf(sc0 * s_q8[m].load_d(q0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                     sc1 * s_q8[m].load_d(q1) * ult::quant::q4k_i32_to_f32_magic(dt1));
            const float sum_m = fmaf(mn0, s_q8[m].load_s(q0), mn1 * s_q8[m].load_s(q1));
            acc += fmaf(d, sum_d, -dmin * sum_m);
        };
        do_tok(0, a0);
        if (num_tokens > 1) do_tok(1, a1);
        if (num_tokens > 2) do_tok(2, a2);
        if (num_tokens > 3) do_tok(3, a3);
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;
    for (int k0 = 0; k0 < n_blocks; k0 += 8) {
        const int tile_b = (n_blocks - k0 > 8) ? 8 : (n_blocks - k0);
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(
            activations, s_q8, n_q8, k0 << 3, tile_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = k0 + b_lane;
        if (b < n_blocks) {
            const int q0 = (b_lane << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            if (row0_w != nullptr) eval_row(row0_w + b, q0, q1, acc0, acc1, acc2, acc3);
            if (row1_w != nullptr) eval_row(row1_w + b, q0, q1, bcc0, bcc1, bcc2, bcc3);
        }
        if (k0 + 8 < n_blocks) __syncthreads();
    }

    const int64_t n = static_cast<int64_t>(out_features);
    const float r0 = ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
    if ((lane & 7) == 0 && row0 < out_features) {
        const int m = lane >> 3;
        if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_4_exact(bcc0, bcc1, bcc2, bcc3, lane);
        if ((lane & 7) == 0) {
            const int m = lane >> 3;
            if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row1] = ult::f32_to_bf16(r1);
        }
    }
}

/* =========================================================================
 * Wave 11: 256-Thread 2-Rows/Warp (16 rows/CTA) Q4_K M=1..4 K-Tiled
 *   - Shared LDS.128 across row0 & row1 (50% less SMEM traffic!)
 *   - Zero-division stage_q8_batch_int4_swiz_tile_256 + default 64 KiB L1!
 *   - 3 CTAs/SM = 24 warps/SM (used for out_features >= 2048, bit-exact vs B=1!).
 * ========================================================================= */
__global__ __launch_bounds__(256, 3) void gemv_q4k_m4_ktiled_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[4];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * 16 + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;
    const int shift0  = (c & 1) * 16;
    const int shift1  = shift0 + 8;
    const BlockQ4_K* row0_w = (row0 < out_features)
        ? (weights + static_cast<int64_t>(row0) * static_cast<int64_t>(n_blocks)) : nullptr;
    const BlockQ4_K* row1_w = (row1 < out_features)
        ? (weights + static_cast<int64_t>(row1) * static_cast<int64_t>(n_blocks)) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;
    for (int k0 = 0; k0 < n_blocks; k0 += 8) {
        const int tile_b = (n_blocks - k0 > 8) ? 8 : (n_blocks - k0);
        ult::quant::stage_q8_batch_int4_swiz_tile_256<4>(
            activations, s_q8, n_q8, k0 << 3, tile_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = k0 + b_lane;
        if (b < n_blocks && row0_w != nullptr) {
            const int q0 = (b_lane << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            const bool has1 = (row1_w != nullptr);
            const BlockQ4_K* blk0 = row0_w + b;
            float d0 = 0.f, dm0 = 0.f;
            uint32_t d03_0 = 0u, m03_0 = 0u, d47_0 = 0u, m47_0 = 0u;
            ult::quant::q4k_load_header_u4_cs(blk0, d0, dm0, d03_0, m03_0, d47_0, m47_0);
            const uint32_t dp0 = (c < 2) ? d03_0 : d47_0, mp0 = (c < 2) ? m03_0 : m47_0;
            const float sc00 = ult::quant::q4k_u8_to_f32_shift(dp0, shift0), sc01 = ult::quant::q4k_u8_to_f32_shift(dp0, shift1);
            const float mn00 = ult::quant::q4k_u8_to_f32_shift(mp0, shift0), mn01 = ult::quant::q4k_u8_to_f32_shift(mp0, shift1);
            const uint4 v00 = ult::quant::ldg_u4_cs_exact(blk0->qs + c * 32);
            const uint4 v01 = ult::quant::ldg_u4_cs_exact(blk0->qs + c * 32 + 16);

            float d1 = 0.f, dm1 = 0.f, sc10 = 0.f, sc11 = 0.f, mn10 = 0.f, mn11 = 0.f;
            uint4 v10 = make_uint4(0u, 0u, 0u, 0u), v11 = make_uint4(0u, 0u, 0u, 0u);
            if (has1) {
                const BlockQ4_K* blk1 = row1_w + b;
                uint32_t d03_1 = 0u, m03_1 = 0u, d47_1 = 0u, m47_1 = 0u;
                ult::quant::q4k_load_header_u4_cs(blk1, d1, dm1, d03_1, m03_1, d47_1, m47_1);
                const uint32_t dp1 = (c < 2) ? d03_1 : d47_1, mp1 = (c < 2) ? m03_1 : m47_1;
                sc10 = ult::quant::q4k_u8_to_f32_shift(dp1, shift0); sc11 = ult::quant::q4k_u8_to_f32_shift(dp1, shift1);
                mn10 = ult::quant::q4k_u8_to_f32_shift(mp1, shift0); mn11 = ult::quant::q4k_u8_to_f32_shift(mp1, shift1);
                v10 = ult::quant::ldg_u4_cs_exact(blk1->qs + c * 32);
                v11 = ult::quant::ldg_u4_cs_exact(blk1->qs + c * 32 + 16);
            }
            auto do_tok = [&](int m, float& a, float& bb) {
                int32_t dt0a = 0, dt1a = 0, dt0b = 0, dt1b = 0;
                uint4 xa = s_q8[m].load_q4(q0, 0);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0a);
                if (has1) {
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0b);
                }
                xa = s_q8[m].load_q4(q0, 1);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0a);
                if (has1) {
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0b);
                }
                uint4 xb = s_q8[m].load_q4(q1, 0);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1a);
                if (has1) {
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1b);
                }
                xb = s_q8[m].load_q4(q1, 1);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1a);
                if (has1) {
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1b);
                }
                const float dx0 = s_q8[m].load_d(q0), dx1 = s_q8[m].load_d(q1);
                const float sx0 = s_q8[m].load_s(q0), sx1 = s_q8[m].load_s(q1);
                a += fmaf(d0, fmaf(sc00 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0a), sc01 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1a)),
                          -dm0 * fmaf(mn00, sx0, mn01 * sx1));
                if (has1) {
                    bb += fmaf(d1, fmaf(sc10 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0b), sc11 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1b)),
                               -dm1 * fmaf(mn10, sx0, mn11 * sx1));
                }
            };
            do_tok(0, acc0, bcc0);
            if (num_tokens > 1) do_tok(1, acc1, bcc1);
            if (num_tokens > 2) do_tok(2, acc2, bcc2);
            if (num_tokens > 3) do_tok(3, acc3, bcc3);
        }
        if (k0 + 8 < n_blocks) __syncthreads();
    }

    const int64_t n = static_cast<int64_t>(out_features);
    const float r0 = ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
    if ((lane & 7) == 0 && row0 < out_features) {
        const int m = lane >> 3;
        if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_4_exact(bcc0, bcc1, bcc2, bcc3, lane);
        if ((lane & 7) == 0) {
            const int m = lane >> 3;
            if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row1] = ult::f32_to_bf16(r1);
        }
    }
}

/* =========================================================================
 * Q5_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q5k_kernel(
    const BlockQ5_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ5_K* row_w = weights + row_off;
        const int b_lane   = lane >> 2;
        const int c        = lane & 3;
        const int shift0   = (c & 1) * 16;
        const int shift1   = shift0 + 8;
        const int h_shift0 = 2 * c;
        const int h_shift1 = 2 * c + 1;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ5_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = activations + (b << 3) + (2 * c + 1);
            const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
            const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
            const uint8_t* qs_ptr = blk->qs + c * 32;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v  = ult::quant::load_u32_a4(qs_ptr + k * 4);
                const uint32_t qh = ult::quant::load_u32_a4(blk->qh + k * 4);
                const uint32_t h0 = ((qh >> h_shift0) & 0x01010101u) << 4;
                const uint32_t h1 = ((qh >> h_shift1) & 0x01010101u) << 4;
                dot0 = ult::quant::dp4a(static_cast<int32_t>((v & 0x0F0F0F0Fu) | h0), __ldg(x0_u32 + k), dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>(((v >> 4) & 0x0F0F0F0Fu) | h1), __ldg(x1_u32 + k), dot1);
            }

            const float dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16));
            const float sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
            const float dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16));
            const float sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));

            const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                                     sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
            const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
            acc = fmaf(d, sum_d, fmaf(-dmin, sum_m, acc));
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * Q6_K_SoA Helper: dot 1/4 of a super-block (n in {0,1}, sub in {0,1})
 * Uses 3x 128-bit ldg_u4 (ql0, ql1, qh read ONCE!), __vsubss4, SMEM Q8_1.
 * ========================================================================= */
__device__ __forceinline__ float q6k_soa_sub_u4_dot(
    const uint8_t*  __restrict__ ql_row,
    const uint8_t*  __restrict__ qh_row,
    const int8_t*   __restrict__ sc_row,
    const uint16_t* __restrict__ d_row,
    const SmemQ8_1*              s_q8,
    int                          b,
    int                          n,
    int                          sub
) {
    const int byte_off = sub * 16;
    const int x_off    = sub * 4;

    const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + byte_off);
    const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
    const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + byte_off);

    const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
    const int q8_base = (b << 3) + n * 4;

    auto step_k = [](uint32_t l0, uint32_t l1, uint32_t h0,
                     const int32_t* x0, const int32_t* x1, const int32_t* x2, const int32_t* x3,
                     int k, int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3) {
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[k], d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[k], d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[k], d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[k], d3);
    };

    const int32_t* x0 = s_q8[q8_base + 0].qs + x_off;
    const int32_t* x1 = s_q8[q8_base + 1].qs + x_off;
    const int32_t* x2 = s_q8[q8_base + 2].qs + x_off;
    const int32_t* x3 = s_q8[q8_base + 3].qs + x_off;

    int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
    step_k(ql0.x, ql1.x, qh.x, x0, x1, x2, x3, 0, dot0, dot1, dot2, dot3);
    step_k(ql0.y, ql1.y, qh.y, x0, x1, x2, x3, 1, dot0, dot1, dot2, dot3);
    step_k(ql0.z, ql1.z, qh.z, x0, x1, x2, x3, 2, dot0, dot1, dot2, dot3);
    step_k(ql0.w, ql1.w, qh.w, x0, x1, x2, x3, 3, dot0, dot1, dot2, dot3);

    float sub_sum = s_q8[q8_base + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * dot0);
    sub_sum = fmaf(s_q8[q8_base + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * dot1), sub_sum);
    sub_sum = fmaf(s_q8[q8_base + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * dot2), sub_sum);
    sub_sum = fmaf(s_q8[q8_base + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * dot3), sub_sum);
    return ult::f16_to_f32(__ldg(d_row + b)) * sub_sum;
}

__device__ __forceinline__ float q6k_soa_row_dot_u4(
    const uint8_t*  __restrict__ row_ptr,
    const SmemQ8_1*              s_q8,
    int                          n_blocks,
    int                          lane
) {
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    const int b_lane = lane >> 2;
    const int n      = (lane >> 1) & 1;
    const int sub    = lane & 1;
    float acc = 0.0f;
    for (int b = b_lane; b < n_blocks; b += 8) {
        acc += q6k_soa_sub_u4_dot(ql_row, qh_row, sc_row, d_row, s_q8, b, n, sub);
    }
    return ult::warp_reduce_sum(acc);
}

/* 8-lane-per-block full-warp dot for Q6_K_SoA when n_blocks <= 4 (K=1024, 0% dead lanes!). */
__device__ __forceinline__ float q6k_soa_row_dot_smallk(
    const uint8_t*  __restrict__ row_ptr,
    const SmemQ8_1*              s_q8,
    int                          n_blocks,
    int                          lane
) {
    const int b   = lane >> 3;       /* 0..3 */
    const int n   = (lane >> 2) & 1; /* 0..1 */
    const int sub = (lane >> 1) & 1; /* 0..1 */
    const int hi8 = lane & 1;        /* 0..1 (8 bytes = 2 uint32) */

    float acc = 0.0f;
    if (b < n_blocks) {
        const uint8_t*  ql_row = row_ptr;
        const uint8_t*  qh_row = row_ptr + n_blocks * 128;
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        const int byte_off = sub * 16 + hi8 * 8;
        const int x_off    = sub * 4  + hi8 * 2;

        const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + byte_off));
        const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + byte_off));
        const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64  + n * 32 + byte_off));

        const int q8_base = (b << 3) + n * 4;
        const int32_t* x0 = s_q8[q8_base + 0].qs + x_off;
        const int32_t* x1 = s_q8[q8_base + 1].qs + x_off;
        const int32_t* x2 = s_q8[q8_base + 2].qs + x_off;
        const int32_t* x3 = s_q8[q8_base + 3].qs + x_off;

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        uint32_t l0 = ql0.x, l1 = ql1.x, h0 = qh.x;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[0], d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[0], d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[0], d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[0], d3);

        l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[1], d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[1], d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[1], d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[1], d3);

        const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
        float sub_sum = s_q8[q8_base + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * d0);
        sub_sum = fmaf(s_q8[q8_base + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * d1), sub_sum);
        sub_sum = fmaf(s_q8[q8_base + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * d2), sub_sum);
        sub_sum = fmaf(s_q8[q8_base + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * d3), sub_sum);
        acc = ult::f16_to_f32(__ldg(d_row + b)) * sub_sum;
    }
    return ult::warp_reduce_sum(acc);
}

/* Wave 6: 8-lane-per-block full-warp dot for Q6_K_SoA on SmemQ8Int4Swiz64 (LDS.64 1x bank-free!). */
__device__ __forceinline__ float q6k_soa_row_dot_smallk_swiz(
    const uint8_t*          __restrict__ row_ptr,
    const SmemQ8Int4Swiz64&              s_q8,
    int                                  n_blocks,
    int                                  lane
) {
    const int b   = lane >> 3;
    const int n   = (lane >> 2) & 1;
    const int sub = (lane >> 1) & 1;
    const int hi8 = lane & 1;
    float acc = 0.0f;
    if (b < n_blocks) {
        const uint8_t*  ql_row = row_ptr;
        const uint8_t*  qh_row = row_ptr + n_blocks * 128;
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
        const int byte_off = sub * 16 + hi8 * 8;
        const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + byte_off));
        const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + byte_off));
        const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64  + n * 32 + byte_off));
        const int qb = (b << 3) + n * 4;
        const uint2 x0 = s_q8.load_q2(qb + 0, sub, hi8);
        const uint2 x1 = s_q8.load_q2(qb + 1, sub, hi8);
        const uint2 x2 = s_q8.load_q2(qb + 2, sub, hi8);
        const uint2 x3 = s_q8.load_q2(qb + 3, sub, hi8);
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        uint32_t l0 = ql0.x, l1 = ql1.x, h0 = qh.x;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
        l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
        const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
        float ss = s_q8.load_d(qb + 0) * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * d0);
        ss = fmaf(s_q8.load_d(qb + 1), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * d1), ss);
        ss = fmaf(s_q8.load_d(qb + 2), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * d2), ss);
        ss = fmaf(s_q8.load_d(qb + 3), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * d3), ss);
        acc = ult::f16_to_f32(__ldg(d_row + b)) * ss;
    }
    return ult::warp_reduce_sum(acc);
}

/* Wave 6: 4-lane-per-block dot for Q6_K_SoA on SmemQ8Int4Swiz64 chunks (LDS.128 1x bank-free!). */
template <int NumChunks>
__device__ __forceinline__ float q6k_soa_row_dot_u4_swiz(
    const uint8_t*          __restrict__ row_ptr,
    const SmemQ8Int4Swiz64               (&s_q8)[NumChunks],
    int                                  n_blocks,
    int                                  lane
) {
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    const int b_lane   = lane >> 2;
    const int n        = (lane >> 1) & 1;
    const int sub      = lane & 1;
    const int byte_off = sub * 16;
    float acc = 0.0f;
    for (int b = b_lane; b < n_blocks; b += 8) {
        const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + byte_off);
        const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
        const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64  + n * 32 + byte_off);
        int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
        ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
        const int ch = (NumChunks == 1) ? 0 : (b >> 3);
        const int qb = (((NumChunks == 1) ? b : (b & 7)) << 3) + n * 4;
        const auto& sc = s_q8[ch];
        const uint4 x0 = sc.load_q4(qb + 0, sub);
        const uint4 x1 = sc.load_q4(qb + 1, sub);
        const uint4 x2 = sc.load_q4(qb + 2, sub);
        const uint4 x3 = sc.load_q4(qb + 3, sub);
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        uint32_t l0, l1, h0;
        l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
        l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
        l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
        l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
        d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
        d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
        d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
        d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
        float ss = sc.load_d(qb + 0) * static_cast<float>(sc0 * d0);
        ss = fmaf(sc.load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
        ss = fmaf(sc.load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
        ss = fmaf(sc.load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
        acc = fmaf(ult::f16_to_f32(__ldg(d_row + b)), ss, acc);
    }
    return ult::warp_reduce_sum(acc);
}

/* Wave 10/11: 16-lane dual-row zero-SMEM register-pinned Q6_K_SoA for K<=1024 (8 CTAs/SM). */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q6k_soa_k1024_reg_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 4;
    const int sl     = tid & 15;
    const int b      = sl >> 2;
    const int n      = (sl >> 1) & 1;
    const int sub    = sl & 1;
    const int stride = static_cast<int>(gridDim.x) * 8;

    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x2 = make_uint4(0u, 0u, 0u, 0u), x3 = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f, dx3 = 0.0f;
    if (b < n_blocks) {
        const BlockQ8_1* bq = activations + (b << 3) + n * 4;
        x0 = ult::quant::ldg_q8_half4(bq + 0, sub);
        x1 = ult::quant::ldg_q8_half4(bq + 1, sub);
        x2 = ult::quant::ldg_q8_half4(bq + 2, sub);
        x3 = ult::quant::ldg_q8_half4(bq + 3, sub);
        dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
        dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
        dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));
    }

    const int byte_off = sub * 16;
    /* Wave 59D: Hoist uint32_t planar offsets + single advancing row_ptr (0-ULP exact, stays REG<=64). */
    const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + byte_off);
    const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + byte_off);
    const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192);
    const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
    const size_t   row_step = static_cast<size_t>(stride) * row_stride;
    const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(static_cast<int>(blockIdx.x) * 8 + sub_id) * row_stride;
    for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride, row_ptr += row_step) {
        const int row = row_base + sub_id;
        float acc = 0.0f;
        if (row < out_features && b < n_blocks) {
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(row_ptr + ql0_off);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(row_ptr + ql0_off + 32u);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(row_ptr + qh_off);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0, l1, h0;
            l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
            l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
            l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), b, n, sub, sc0, sc1, sc2, sc3);
            float ss = dx0 * static_cast<float>(sc0 * d0);
            ss = fmaf(dx1, static_cast<float>(sc1 * d1), ss);
            ss = fmaf(dx2, static_cast<float>(sc2 * d2), ss);
            ss = fmaf(dx3, static_cast<float>(sc3 * d3), ss);
            acc = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off))) * ss;
        }
        const float sum = ult::subwarp16_reduce_sum(acc);
        if (sl == 0 && row < out_features) out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* Wave 6/33: Zero-SMEM Register-Pinned Q6_K_SoA for K<=2048 (8 CTAs/SM, .cs streaming weights). */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q6k_soa_k2048_reg_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int b       = lane >> 2;
    const int n       = (lane >> 1) & 1;
    const int sub     = lane & 1;
    const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;

    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x2 = make_uint4(0u, 0u, 0u, 0u), x3 = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f, dx3 = 0.0f;
    if (b < n_blocks) {
        const BlockQ8_1* bq = activations + (b << 3) + n * 4;
        x0 = ult::quant::ldg_q8_half4(bq + 0, sub);
        x1 = ult::quant::ldg_q8_half4(bq + 1, sub);
        x2 = ult::quant::ldg_q8_half4(bq + 2, sub);
        x3 = ult::quant::ldg_q8_half4(bq + 3, sub);
        dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
        dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
        dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));
    }

    const int byte_off = sub * 16;
    for (int row = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id; row < out_features; row += stride) {
        float acc = 0.0f;
        if (b < n_blocks) {
            const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
            const uint8_t*  ql_row  = row_ptr;
            const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
            const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
            const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + byte_off);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64  + n * 32 + byte_off);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0, l1, h0;
            l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
            l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
            l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
            float ss = dx0 * static_cast<float>(sc0 * d0);
            ss = fmaf(dx1, static_cast<float>(sc1 * d1), ss);
            ss = fmaf(dx2, static_cast<float>(sc2 * d2), ss);
            ss = fmaf(dx3, static_cast<float>(sc3 * d3), ss);
            acc = ult::f16_to_f32(__ldg(d_row + b)) * ss;
        }
        const float sum = ult::warp_reduce_sum(acc);
        if (lane == 0) out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* 4-tier SMEM sizing: SmemBlks=128 (2 chunks), 192 (3 chunks, 7,680 B = 6 CTAs/SM default!), 256 (4 chunks, 4 CTAs/SM default!). */
template <int SmemBlks>
__global__ __launch_bounds__(kGemvThreads, (SmemBlks == 256) ? 4 : 6) void gemv_q6k_soa_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    constexpr int NumChunks = (SmemBlks + 63) / 64;
    __shared__ SmemQ8Int4Swiz64 s_q8[NumChunks];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;

    ult::quant::stage_q8_1_int4_swiz_chunks<NumChunks, kGemvThreads>(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    for (int row = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
         row < out_features; row += stride) {
        const uint8_t* row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const float sum = (SmemBlks == 32)
            ? q6k_soa_row_dot_smallk_swiz(row_ptr, s_q8[0], n_blocks, lane)
            : q6k_soa_row_dot_u4_swiz<NumChunks>(row_ptr, s_q8, n_blocks, lane);
        if (lane == 0) out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* Fallback for K > 8192 (no SMEM overflow). */
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_q6k_soa_global_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const uint8_t*  ql_row  = row_ptr;
        const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
        const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        const int b_lane   = lane >> 2;
        const int n        = (lane >> 1) & 1;
        const int sub      = lane & 1;
        const int byte_off = sub * 16;
        const int x_off    = sub * 4;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + byte_off);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64  + n * 32 + byte_off);
            const BlockQ8_1* bq = activations + (b << 3) + n * 4;
            const int32_t* x0 = reinterpret_cast<const int32_t*>(bq[0].qs) + x_off;
            const int32_t* x1 = reinterpret_cast<const int32_t*>(bq[1].qs) + x_off;
            const int32_t* x2 = reinterpret_cast<const int32_t*>(bq[2].qs) + x_off;
            const int32_t* x3 = reinterpret_cast<const int32_t*>(bq[3].qs) + x_off;

            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0, l1, h0;
            l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[0], d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[0], d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[0], d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[0], d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[1], d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[1], d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[1], d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[1], d3);
            l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[2], d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[2], d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[2], d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[2], d3);
            l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
            d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), x0[3], d0);
            d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), x1[3], d1);
            d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), x2[3], d2);
            d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), x3[3], d3);

            const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
            float sub_sum = ult::f16_to_f32(bq[0].d_f16) * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * d0);
            sub_sum = fmaf(ult::f16_to_f32(bq[1].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * d1), sub_sum);
            sub_sum = fmaf(ult::f16_to_f32(bq[2].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * d2), sub_sum);
            sub_sum = fmaf(ult::f16_to_f32(bq[3].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * d3), sub_sum);
            acc = fmaf(ult::f16_to_f32(__ldg(d_row + b)), sub_sum, acc);
        }
    }
    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) out_bf16[row] = ult::f32_to_bf16(sum);
}

/* Fused Q6_K_SoA LM-Head + Stage-1 Argmax (SM-aligned CTAs x 4 warps).
 *   Mode == 0 (n_blocks <= 4,  K <= 1024): Zero-SMEM Register-Pinned (12 regs, 32 B SMEM!)
 *   Mode == 1 (5..8 blocks,    K <= 2048): Zero-SMEM Register-Pinned (20 regs, 32 B SMEM!)
 *   Mode == 2 (9..16 blocks,   K <= 4096): SmemQ8Int4Swiz64[2] + u4 (LDS.128 1x bank-free!) */
template <int Mode, bool FusedStage2 = false>
__global__ __launch_bounds__(kGemvThreads, (Mode == 2) ? 4 : 8) void gemv_q6k_soa_argmax_stage1_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    float*           __restrict__ part_val,
    int32_t*         __restrict__ part_idx,
    int                           vocab_size,
    int                           n_blocks,
    size_t                        row_stride,
    uint32_t*        __restrict__ d_lm_done = nullptr,
    int32_t*         __restrict__ out_tok = nullptr,
    int32_t*         __restrict__ d_pos = nullptr,
    int32_t*         __restrict__ d_tok_in_chain = nullptr,
    int32_t*         __restrict__ d_gen_ring = nullptr,
    int32_t*         __restrict__ d_gen_idx = nullptr,
    int                           gen_ring_cap = 0
) {
    __shared__ float            s_v[8];
    __shared__ int32_t          s_i[8];
    __shared__ int              s_is_last;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int bid     = static_cast<int>(blockIdx.x);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    const int stride = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;

    if constexpr (Mode == 0) {
        const int sub_id  = tid >> 4;
        const int sl      = tid & 15;
        const int b       = sl >> 2;
        const int n       = (sl >> 1) & 1;
        const int sub     = sl & 1;
        const int stride8 = static_cast<int>(gridDim.x) * 8;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2 = make_uint4(0u, 0u, 0u, 0u), x3 = make_uint4(0u, 0u, 0u, 0u);
        float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f, dx3 = 0.0f;
        if (b < n_blocks) {
            const BlockQ8_1* bq = activations + (b << 3) + n * 4;
            x0 = ult::quant::ldg_q8_half4(bq + 0, sub);
            x1 = ult::quant::ldg_q8_half4(bq + 1, sub);
            x2 = ult::quant::ldg_q8_half4(bq + 2, sub);
            x3 = ult::quant::ldg_q8_half4(bq + 3, sub);
            dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
            dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
            dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
            dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));
        }
        const int byte_off = sub * 16;
        /* Wave 59D: Hoist uint32_t planar offsets + single advancing row_ptr (0-ULP exact, stays REG<=64). */
        const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + byte_off);
        const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + byte_off);
        const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192);
        const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   row_step = static_cast<size_t>(stride8) * row_stride;
        const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(bid * 8 + sub_id) * row_stride;
        for (int row_base = bid * 8; row_base < vocab_size; row_base += stride8, row_ptr += row_step) {
            const int row = row_base + sub_id;
            float acc = 0.0f;
            if (row < vocab_size && b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_cs_exact(row_ptr + ql0_off);
                const uint4 ql1 = ult::quant::ldg_u4_cs_exact(row_ptr + ql0_off + 32u);
                const uint4 qh  = ult::quant::ldg_u4_cs_exact(row_ptr + qh_off);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t l0, l1, h0;
                l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
                l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
                l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
                l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), b, n, sub, sc0, sc1, sc2, sc3);
                float ss = dx0 * static_cast<float>(sc0 * d0);
                ss = fmaf(dx1, static_cast<float>(sc1 * d1), ss);
                ss = fmaf(dx2, static_cast<float>(sc2 * d2), ss);
                ss = fmaf(dx3, static_cast<float>(sc3 * d3), ss);
                acc = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off))) * ss;
            }
            const float raw = ult::subwarp16_reduce_sum(acc);
            if (sl == 0 && row < vocab_size) {
                if (out_bf16 != nullptr) out_bf16[row] = ult::f32_to_bf16(raw);
                const float v = f32_to_bf16_f32_argmax(raw);
                if (v > best_v || (v == best_v && row < best_i)) { best_v = v; best_i = row; }
            }
        }
        if (sl == 0) {
            s_v[sub_id] = best_v;
            s_i[sub_id] = best_i;
        }
    } else if constexpr (Mode == 1) {
        const int b   = lane >> 2;
        const int n   = (lane >> 1) & 1;
        const int sub = lane & 1;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2 = make_uint4(0u, 0u, 0u, 0u), x3 = make_uint4(0u, 0u, 0u, 0u);
        float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f, dx3 = 0.0f;
        if (b < n_blocks) {
            const BlockQ8_1* bq = activations + (b << 3) + n * 4;
            x0 = ult::quant::ldg_q8_half4(bq + 0, sub);
            x1 = ult::quant::ldg_q8_half4(bq + 1, sub);
            x2 = ult::quant::ldg_q8_half4(bq + 2, sub);
            x3 = ult::quant::ldg_q8_half4(bq + 3, sub);
            dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
            dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
            dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
            dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));
        }
        const int byte_off = sub * 16;
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < vocab_size; row += stride) {
            float acc = 0.0f;
            if (b < n_blocks) {
                const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
                const uint8_t*  ql_row  = row_ptr;
                const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
                const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
                const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
                const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + byte_off);
                const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
                const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64  + n * 32 + byte_off);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t l0, l1, h0;
                l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
                l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
                l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
                l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
                float ss = dx0 * static_cast<float>(sc0 * d0);
                ss = fmaf(dx1, static_cast<float>(sc1 * d1), ss);
                ss = fmaf(dx2, static_cast<float>(sc2 * d2), ss);
                ss = fmaf(dx3, static_cast<float>(sc3 * d3), ss);
                acc = ult::f16_to_f32(__ldg(d_row + b)) * ss;
            }
            const float raw = ult::warp_reduce_sum(acc);
            if (lane == 0) {
                if (out_bf16 != nullptr) out_bf16[row] = ult::f32_to_bf16(raw);
                const float v = f32_to_bf16_f32_argmax(raw);
                if (v > best_v || (v == best_v && row < best_i)) { best_v = v; best_i = row; }
            }
        }
    } else {
        __shared__ SmemQ8Int4Swiz64 s_q8[2];
        ult::quant::stage_q8_1_int4_swiz_chunks<2, kGemvThreads>(activations, s_q8, n_blocks << 3, tid);
        __syncthreads();
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < vocab_size; row += stride) {
            const uint8_t* row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
            const float raw = q6k_soa_row_dot_u4_swiz<2>(row_ptr, s_q8, n_blocks, lane);
            if (lane == 0) {
                if (out_bf16 != nullptr) out_bf16[row] = ult::f32_to_bf16(raw);
                const float v = f32_to_bf16_f32_argmax(raw);
                if (v > best_v || (v == best_v && row < best_i)) { best_v = v; best_i = row; }
            }
        }
    }

    if constexpr (Mode != 0) {
        if (lane == 0) {
            s_v[warp_id] = best_v;
            s_i[warp_id] = best_i;
        }
    }
    __syncthreads();

    if (tid == 0) {
        constexpr int kParts = (Mode == 0) ? 8 : kGemvWarpsPerCta;
        float   bv = s_v[0];
        int32_t bi = s_i[0];
#pragma unroll
        for (int w = 1; w < kParts; ++w) {
            const float   wv = s_v[w];
            const int32_t wi = s_i[w];
            if (wv > bv || (wv == bv && wi < bi)) {
                bv = wv;
                bi = wi;
            }
        }
        part_val[bid] = bv;
        part_idx[bid] = bi;
        if constexpr (FusedStage2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t old = ult::ptx::atom_add_acq_rel_gpu_u32(d_lm_done, 1u);
#else
            __threadfence();
            const uint32_t old = atomicAdd(d_lm_done, 1u);
#endif
            const bool last = (old == static_cast<uint32_t>(gridDim.x - 1));
            s_is_last = last ? 1 : 0;
            if (last) *d_lm_done = 0u;
        }
    }
    if constexpr (FusedStage2) {
        __syncthreads();
        if (!s_is_last) return;
        if (warp_id == 0) {
            const int n_parts = static_cast<int>(gridDim.x);
            float   wv = -FLT_MAX;
            int32_t wi = 0;
            for (int p = lane; p < n_parts; p += 32) {
                const float   pv = __ldcg(&part_val[p]);
                const int32_t pi = __ldcg(&part_idx[p]);
                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                if (wi < 0) wi = 0;
                if (out_tok != nullptr) *out_tok = wi;
                if (d_tok_in_chain != nullptr) *d_tok_in_chain = wi;
                if (d_gen_ring != nullptr && d_gen_idx != nullptr) {
                    const int g = *d_gen_idx;
                    if (g >= 0 && g < gen_ring_cap) {
                        d_gen_ring[g] = wi;
                        *d_gen_idx = g + 1;
                    }
                }
                if (d_pos != nullptr) *d_pos = (*d_pos) + 1;
            }
        }
    }
}

/* =========================================================================
 * Q6_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 * Refactored into two tight nibble pairs with __launch_bounds__(128, 8) to
 * keep register usage <= 64 regs/thread (2x occupancy vs 108-reg version).
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q6k_kernel(
    const BlockQ6_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ6_K* row_w = weights + row_off;
        const int b_lane   = lane >> 2;      /* 0..7 blocks per warp step */
        const int n        = (lane >> 1) & 1; /* 0 or 1 half (128 weights) */
        const int sub      = lane & 1;        /* 0 or 1 (low-16 / high-16) */
        const int byte_off = sub * 16;
        const int x_off    = sub * 4;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ6_K* blk     = row_w + b;
            const uint8_t*   ql_base = blk->ql + n * 64 + byte_off;
            const uint8_t*   qh_base = blk->qh + n * 32 + byte_off;
            const int8_t*    sc_base = blk->scales + n * 8 + sub;
            const BlockQ8_1* bq      = activations + (b << 3) + n * 4;

            /* Pair A: bq[0] (ql0 low + qh bits 0..1) and bq[2] (ql0 high + qh bits 4..5) */
            int32_t dot0 = 0;
            int32_t dot2 = 0;
            {
                const int32_t* x0 = reinterpret_cast<const int32_t*>(bq[0].qs) + x_off;
                const int32_t* x2 = reinterpret_cast<const int32_t*>(bq[2].qs) + x_off;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ql0 = ult::quant::load_u32_a2(ql_base + k * 4);
                    const uint32_t qh0 = ult::quant::load_u32_a2(qh_base + k * 4);
                    dot0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0, qh0)), __ldg(x0 + k), dot0);
                    dot2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0, qh0)), __ldg(x2 + k), dot2);
                }
            }

            float sub_sum =
                ult::f16_to_f32(__ldg(&bq[0].d_f16)) * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * dot0);
            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[2].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * dot2),
                sub_sum);

            /* Pair B: bq[1] (ql1 low + qh bits 2..3) and bq[3] (ql1 high + qh bits 6..7) */
            int32_t dot1 = 0;
            int32_t dot3 = 0;
            {
                const int32_t* x1 = reinterpret_cast<const int32_t*>(bq[1].qs) + x_off;
                const int32_t* x3 = reinterpret_cast<const int32_t*>(bq[3].qs) + x_off;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ql1 = ult::quant::load_u32_a2(ql_base + 32 + k * 4);
                    const uint32_t qh0 = ult::quant::load_u32_a2(qh_base + k * 4);
                    dot1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1, qh0)), __ldg(x1 + k), dot1);
                    dot3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1, qh0)), __ldg(x3 + k), dot3);
                }
            }

            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[1].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * dot1),
                sub_sum);
            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[3].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * dot3),
                sub_sum);

            const float d = ult::f16_to_f32(__ldg(&blk->d));
            acc = fmaf(d, sub_sum, acc);
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * IQ2_S GEMV Kernel (1 warp = 1 output row, 8 lanes/block -> 4 blocks/step)
 * Caches the 8 KiB iq2s_grid[1024] LUT in __shared__ once per CTA so every
 * random grid lookup is a single-cycle SMEM hit instead of L1/global thrash.
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_iq2_s_kernel(
    const BlockIQ2_S* __restrict__ weights,
    const BlockQ8_1* __restrict__  activations,
    const uint64_t* __restrict__   iq2s_grid,
    uint16_t* __restrict__         out_bf16,
    int                            out_features,
    int                            n_blocks
) {
    __shared__ uint64_t s_grid[1024];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    /* Cooperative 128-thread load of 8 KiB iq2s_grid into SMEM */
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_grid[i * kGemvThreads + tid] = __ldg(iq2s_grid + i * kGemvThreads + tid);
    }
    __syncthreads();

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockIQ2_S* row_w = weights + row_off;
        const int b_lane = lane >> 3; /* 0..3 blocks per warp step */
        const int ib     = lane & 7;  /* 0..7 sub-block of 32 weights */

        for (int b = b_lane; b < n_blocks; b += 4) {
            const BlockIQ2_S* blk = row_w + b;
            const float d_eff = ult::f16_to_f32(__ldg(&blk->d)) * 0.125f;
            const uint32_t qs32  = ult::quant::load_u32_a2(blk->qs + 4 * ib);
            const uint32_t sgn32 = ult::quant::load_u32_a2(blk->qs + 32 + 4 * ib);
            const uint32_t qh_b  = static_cast<uint32_t>(__ldg(blk->qh + ib));
            const uint32_t sc_b  = static_cast<uint32_t>(__ldg(blk->scales + ib));

            const int32_t ls0 = 2 * static_cast<int32_t>(sc_b & 0xFu) + 1;
            const int32_t ls1 = 2 * static_cast<int32_t>(sc_b >> 4) + 1;

            const BlockQ8_1* bq = activations + (b << 3) + ib;
            const int32_t* x_u32 = reinterpret_cast<const int32_t*>(bq->qs);
            const float dx = ult::f16_to_f32(__ldg(&bq->d_f16));

            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx  = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                const uint64_t g64  = s_grid[idx];
                const uint32_t g_lo = static_cast<uint32_t>(g64 & 0xFFFFFFFFull);
                const uint32_t g_hi = static_cast<uint32_t>(g64 >> 32);
                const uint32_t sb_l = (sgn32 >> (8 * l)) & 0xFFu;

                const int32_t w0 = ult::quant::apply_signs_i8x4(g_lo, sb_l & 0xFu);
                const int32_t w1 = ult::quant::apply_signs_i8x4(g_hi, sb_l >> 4);

                if (l < 2) {
                    sumi0 = ult::quant::dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi0);
                    sumi0 = ult::quant::dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi0);
                } else {
                    sumi1 = ult::quant::dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi1);
                    sumi1 = ult::quant::dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi1);
                }
            }

            acc = fmaf(dx * d_eff, static_cast<float>(sumi0 * ls0 + sumi1 * ls1), acc);
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * W2_G128 v3 GEMV Kernel with pre-scaled SMEM BlockQ8_1_Pre
 *   - __launch_bounds__(128, 8) forces <= 64 regs/thread (8 blocks/SM).
 *   - Dedicated 8-lane sub-warp fast path for small K <= 1024 (e.g. MoE K=512).
 *   - Fused Gate+Up+exact IEEE SwiGLU variant reads s_x once.
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_kernel(
    const BlockW2_G128* __restrict__ weights,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[kW2SmemQ8Tile];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_g128 << 2;

    const BlockW2_G128* row_w =
        (row < out_features)
            ? (weights + static_cast<int64_t>(row) * static_cast<int64_t>(n_g128))
            : nullptr;

    float acc = 0.0f;

    constexpr int kTileG128 = kW2SmemQ8Tile >> 2; /* 64 BlockW2_G128 per SMEM tile */
    for (int g_base = 0; g_base < n_g128; g_base += kTileG128) {
        const int q8_base = g_base << 2;
        const int tile_q8 = ((n_q8 - q8_base) < kW2SmemQ8Tile) ? (n_q8 - q8_base) : kW2SmemQ8Tile;
        const int tile_g128 = tile_q8 >> 2;

        for (int i = tid; i < tile_q8; i += kGemvThreads) {
            ult::quant::stage_q8_1_pre(activations[q8_base + i], s_x[i]);
        }
        __syncthreads();

        if (row < out_features) {
            for (int g = lane; g < tile_g128; g += 32) {
                acc += ult::quant::vecdot_w2_g128_pre(row_w + g_base + g, s_x + (g << 2));
            }
        }
        __syncthreads();
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* 8-lane sub-warp W2_G128 v3 kernel for small K <= 1024 (4 rows/warp = 16 rows/CTA) */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_smallk_kernel(
    const BlockW2_G128* __restrict__ weights,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[32]; /* up to K = 1024 -> 32 BlockQ8_1_Pre */

    const int tid    = static_cast<int>(threadIdx.x);
    const int n_q8   = n_g128 << 2;
    if (tid < n_q8) {
        ult::quant::stage_q8_1_pre(activations[tid], s_x[tid]);
    }
    __syncthreads();

    const int sub_warp = tid >> 3; /* 0..15 rows per CTA */
    const int slane    = tid & 7;  /* 0..7 lanes per row */
    const int row      = static_cast<int>(blockIdx.x) * 16 + sub_warp;

    float acc = 0.0f;
    if (row < out_features && slane < n_g128) {
        const BlockW2_G128* row_w = weights + static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);
        acc = ult::quant::vecdot_w2_g128_pre(row_w + slane, s_x + (slane << 2));
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);

    if (slane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(acc);
    }
}

/* Fused W2_G128 v3 Gate + Up + exact IEEE SwiGLU GEMV (reads s_x once!) */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_swiglu_kernel(
    const BlockW2_G128* __restrict__ w_gate,
    const BlockW2_G128* __restrict__ w_up,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[kW2SmemQ8Tile];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_g128 << 2;

    const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);
    const BlockW2_G128* gate_w = (row < out_features) ? (w_gate + row_off) : nullptr;
    const BlockW2_G128* up_w   = (row < out_features) ? (w_up + row_off)   : nullptr;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    constexpr int kTileG128 = kW2SmemQ8Tile >> 2;
    for (int g_base = 0; g_base < n_g128; g_base += kTileG128) {
        const int q8_base   = g_base << 2;
        const int tile_q8   = ((n_q8 - q8_base) < kW2SmemQ8Tile) ? (n_q8 - q8_base) : kW2SmemQ8Tile;
        const int tile_g128 = tile_q8 >> 2;

        for (int i = tid; i < tile_q8; i += kGemvThreads) {
            ult::quant::stage_q8_1_pre(activations[q8_base + i], s_x[i]);
        }
        __syncthreads();

        if (row < out_features) {
            for (int g = lane; g < tile_g128; g += 32) {
                g_acc += ult::quant::vecdot_w2_g128_pre(gate_w + g_base + g, s_x + (g << 2));
            }
            for (int g = lane; g < tile_g128; g += 32) {
                u_acc += ult::quant::vecdot_w2_g128_pre(up_w + g_base + g, s_x + (g << 2));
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

ULT_API ult_status_t ult_quant_gemv_q4k(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int sms = gpu_sm_count_for_device();
    const int64_t persist_gx = (grid_x64 > sms * 8) ? static_cast<int64_t>(sms * 8) : grid_x64;
    const dim3 gx_persist(static_cast<unsigned int>(persist_gx), 1u, 1u);
    const dim3 gx_full(static_cast<unsigned int>(grid_x64), 1u, 1u);
    const dim3 bt(static_cast<unsigned int>(kGemvThreads), 1u, 1u);

    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        const int64_t launch_gx8 = (grid_x8 < static_cast<int64_t>(sms * 8)) ? grid_x8 : static_cast<int64_t>(sms * 8);
        gemv_q4k_smallk_kernel<<<dim3(static_cast<unsigned int>(launch_gx8), 1u, 1u), bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    } else if (n_blocks <= 8) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        const int64_t launch_gx8 = (grid_x8 <= sms * 16) ? grid_x8 : static_cast<int64_t>(sms * 12);
        gemv_q4k_k2048_reg_kernel<false><<<dim3(static_cast<unsigned int>(launch_gx8), 1u, 1u), bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    } else if (n_blocks <= (kQ8SmemMaxBlks128 >> 3)) {
        const int64_t gx6 = (grid_x64 < static_cast<int64_t>(sms * 6)) ? grid_x64 : static_cast<int64_t>(sms * 6);
        gemv_q4k_kernel<128><<<dim3(static_cast<unsigned int>(gx6), 1u, 1u), bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    } else if (n_blocks <= 24) {
        const int64_t gx6 = (grid_x64 < static_cast<int64_t>(sms * 6)) ? grid_x64 : static_cast<int64_t>(sms * 6);
        gemv_q4k_kernel<192><<<dim3(static_cast<unsigned int>(gx6), 1u, 1u), bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    } else if (n_blocks <= (kQ8SmemMaxBlks >> 3)) {
        const int64_t gx4 = (grid_x64 < static_cast<int64_t>(sms * 4)) ? grid_x64 : static_cast<int64_t>(sms * 4);
        gemv_q4k_kernel<256><<<dim3(static_cast<unsigned int>(gx4), 1u, 1u), bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    } else {
        gemv_q4k_kernel<0><<<gx_full, bt, 0, cuda_stream>>>(weights, activations, out_bf16, out_features, n_blocks);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q5k(
    const BlockQ5_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_q5k_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                      dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                      0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k(
    const BlockQ6_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_q6k_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                      dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                      0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_iq2_s(
    const BlockIQ2_S* weights,
    const BlockQ8_1*  activations,
    const uint64_t*   iq2s_grid,
    uint16_t*         out_bf16,
    int               out_features,
    int               in_features,
    void*             stream
) {
    if (weights == nullptr || activations == nullptr || iq2s_grid == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_iq2_s_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                        0, cuda_stream>>>(
        weights, activations, iq2s_grid, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_w2_g128(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_g128 = in_features >> 7;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_g128 <= 8) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + 15) / 16;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int grid_x = static_cast<int>(grid_x64);
        gemv_w2_g128_v3_smallk_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                        0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_g128);
    } else {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int grid_x = static_cast<int>(grid_x64);
        gemv_w2_g128_v3_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                 dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                 0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_g128);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_w2_g128_swiglu(
    const BlockW2_G128* w_gate,
    const BlockW2_G128* w_up,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
) {
    if (w_gate == nullptr || w_up == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_g128 = in_features >> 7;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_w2_g128_v3_swiglu_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                    dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                    0, cuda_stream>>>(
        w_gate, w_up, activations, out_bf16, out_features, n_g128);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q4k_m4(
    const BlockQ4_K* weights,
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
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens < 1 || num_tokens > 4) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        const int64_t persist_gx8 = (grid_x8 > sms * 8) ? static_cast<int64_t>(sms * 8) : grid_x8;
        gemv_q4k_m4_smem_kernel<true><<<dim3(static_cast<unsigned int>(persist_gx8), 1u, 1u),
                                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                        0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    } else if (n_blocks <= 8) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int persist_cap = sms * 6;
        const int grid_x = (grid_x64 < persist_cap) ? static_cast<int>(grid_x64) : persist_cap;
        gemv_q4k_m4_smem_kernel<false><<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                         dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                         0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    } else if (out_features >= 2048) {
        const int64_t grid_x16 = (static_cast<int64_t>(out_features) + 15) / 16;
        if (grid_x16 <= 0 || grid_x16 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_m4_ktiled_kernel<<<dim3(static_cast<unsigned int>(grid_x16), 1u, 1u),
                                    dim3(256u, 1u, 1u),
                                    0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    } else {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + (kGemvWarpsPerCta * 2) - 1) / (kGemvWarpsPerCta * 2);
        if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_m4_ktiled_128t_kernel<<<dim3(static_cast<unsigned int>(grid_x8), 1u, 1u),
                                         dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                         0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API size_t ult_quant_q6k_soa_row_stride(int in_features) {
    if (in_features <= 0 || (in_features % 256) != 0) return 0;
    const size_t nb = static_cast<size_t>(in_features >> 8);
    return (nb * 210u + 15u) & ~static_cast<size_t>(15u);
}

ULT_API ult_status_t ult_quant_repack_q6k_to_soa(
    const BlockQ6_K* src,
    uint8_t*         dst_soa,
    int              out_features,
    int              in_features
) {
    if (src == nullptr || dst_soa == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;

    const int    n_blocks = in_features >> 8;
    const size_t nb       = static_cast<size_t>(n_blocks);
    const size_t stride   = (nb * 210u + 15u) & ~static_cast<size_t>(15u);

    for (int r = 0; r < out_features; ++r) {
        const BlockQ6_K* s_row = src + static_cast<size_t>(r) * nb;
        uint8_t*         d_row = dst_soa + static_cast<size_t>(r) * stride;
        uint8_t*         ql_d  = d_row;
        uint8_t*         qh_d  = d_row + nb * 128u;
        int8_t*          sc_d  = reinterpret_cast<int8_t*>(d_row + nb * 192u);
        uint16_t*        d_d   = reinterpret_cast<uint16_t*>(d_row + nb * 208u);
        for (int b = 0; b < n_blocks; ++b) {
            std::memcpy(ql_d + static_cast<size_t>(b) * 128u, s_row[b].ql, 128u);
            std::memcpy(qh_d + static_cast<size_t>(b) * 64u,  s_row[b].qh, 64u);
            std::memcpy(sc_d + static_cast<size_t>(b) * 16u,  s_row[b].scales, 16u);
            d_d[b] = s_row[b].d;
        }
        /* Zero trailing alignment padding bytes for deterministic memory. */
        if (stride > nb * 210u) {
            std::memset(d_row + nb * 210u, 0, stride - nb * 210u);
        }
    }
    return ULT_OK;
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || out_bf16 == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int    n_blocks   = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int64_t grid_x64  = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    const int sms = gpu_sm_count_for_device();
    const int64_t persist_gx = (grid_x64 > sms * 8) ? static_cast<int64_t>(sms * 8) : grid_x64;
    const dim3 gx_persist(static_cast<unsigned int>(persist_gx), 1u, 1u);
    const dim3 gx_full(static_cast<unsigned int>(grid_x64), 1u, 1u);
    const dim3 bt(static_cast<unsigned int>(kGemvThreads), 1u, 1u);
    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        const int64_t launch_gx8 = (grid_x8 < static_cast<int64_t>(sms * 8)) ? grid_x8 : static_cast<int64_t>(sms * 8);
        gemv_q6k_soa_k1024_reg_kernel<<<dim3(static_cast<unsigned int>(launch_gx8), 1u, 1u), bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else if (n_blocks <= 8) {
        gemv_q6k_soa_k2048_reg_kernel<<<gx_persist, bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else if (n_blocks <= (kQ8SmemMaxBlks128 >> 3)) {
        const int64_t gx6 = (grid_x64 < static_cast<int64_t>(sms * 6)) ? grid_x64 : static_cast<int64_t>(sms * 6);
        gemv_q6k_soa_kernel<128><<<dim3(static_cast<unsigned int>(gx6), 1u, 1u), bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else if (n_blocks <= 24) {
        const int64_t gx6 = (grid_x64 < static_cast<int64_t>(sms * 6)) ? grid_x64 : static_cast<int64_t>(sms * 6);
        gemv_q6k_soa_kernel<192><<<dim3(static_cast<unsigned int>(gx6), 1u, 1u), bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else if (n_blocks <= (kQ8SmemMaxBlks >> 3)) {
        const int64_t gx4 = (grid_x64 < static_cast<int64_t>(sms * 4)) ? grid_x64 : static_cast<int64_t>(sms * 4);
        gemv_q6k_soa_kernel<256><<<dim3(static_cast<unsigned int>(gx4), 1u, 1u), bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else {
        gemv_q6k_soa_global_kernel<<<gx_full, bt, 0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API int ult_quant_lm_head_ctas(void) {
    return lm_head_ctas_for_device();
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_stage1(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    float*           part_val,
    int32_t*         part_idx,
    int              vocab_size,
    int              in_features,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || part_val == nullptr || part_idx == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (vocab_size <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int n_blocks = in_features >> 8;
    if (n_blocks > (kQ8SmemMaxBlks128 >> 3)) return ULT_ERR_UNSUPPORTED;

    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const int n_ctas = lm_head_ctas_for_device();

    if (n_blocks <= 4) {
        gemv_q6k_soa_argmax_stage1_kernel<0, false><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                               dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                               0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride);
    } else if (n_blocks <= 8) {
        gemv_q6k_soa_argmax_stage1_kernel<1, false><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                               dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                               0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride);
    } else {
        gemv_q6k_soa_argmax_stage1_kernel<2, false><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                               dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                               0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_fused(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    float*           part_val,
    int32_t*         part_idx,
    uint32_t*        d_lm_done,
    int32_t*         out_tok,
    int32_t*         d_pos,
    int32_t*         d_tok_in_chain,
    int32_t*         d_gen_ring,
    int32_t*         d_gen_idx,
    int              gen_ring_cap,
    int              vocab_size,
    int              in_features,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || part_val == nullptr || part_idx == nullptr ||
        d_lm_done == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (vocab_size <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int n_blocks = in_features >> 8;
    if (n_blocks > (kQ8SmemMaxBlks128 >> 3)) return ULT_ERR_UNSUPPORTED;

    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const int n_ctas = lm_head_ctas_for_device();

    if (n_blocks <= 4) {
        gemv_q6k_soa_argmax_stage1_kernel<0, true><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                              dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                              0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride,
            d_lm_done, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap);
    } else if (n_blocks <= 8) {
        gemv_q6k_soa_argmax_stage1_kernel<1, true><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                              dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                              0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride,
            d_lm_done, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap);
    } else {
        gemv_q6k_soa_argmax_stage1_kernel<2, true><<<dim3(static_cast<unsigned int>(n_ctas), 1u, 1u),
                                              dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                              0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride,
            d_lm_done, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */

namespace ult::quant::detail {

/* Wave 8: Persistent Bank-Free Q6_K_SoA M=1..4 GEMV using SmemQ8Int4Swiz{32,64}[4] (full 64 KiB L1!). */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 8 : 6) void gemv_q6k_soa_m4_smem_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[4];

    const int tid     = static_cast<int>(threadIdx.x);
    const int n_q8    = n_blocks << 3;
    const size_t n_out = static_cast<size_t>(out_features);

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    if constexpr (SmallK) {
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b      = sl >> 2;
        const int n      = (sl >> 1) & 1;
        const int sub    = sl & 1;
        const int bo     = sub * 16;
        const int qb     = (b << 3) + n * 4;
        const int stride = static_cast<int>(gridDim.x) * 8;
        const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + bo);
        const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
        const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
        const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   row_step = static_cast<size_t>(stride) * row_stride;
        const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(static_cast<int>(blockIdx.x) * 8 + sub_id) * row_stride;
        for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride, row_ptr += row_step) {
            const int row = row_base + sub_id;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (row < out_features && b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(row_ptr + ql0_off);
                const uint4 ql1 = ult::quant::ldg_u4_exact(row_ptr + ql0_off + 32u);
                const uint4 qh  = ult::quant::ldg_u4_exact(row_ptr + qh_off);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), 0, 0, sub, sc0, sc1, sc2, sc3);
                const float db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off)));

                const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
                const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
                const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
                const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
                const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
                const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
                const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
                const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
                const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
                const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
                const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
                const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
                const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
                const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
                const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
                const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));

                auto do_tok = [&](int m, float& a) {
                    uint4 x = s_q8[m].load_q4(qb + 0, sub);
                    int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                    float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                    x = s_q8[m].load_q4(qb + 1, sub);
                    d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                    x = s_q8[m].load_q4(qb + 2, sub);
                    d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                    x = s_q8[m].load_q4(qb + 3, sub);
                    d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                    a = db * ss;
                };
                do_tok(0, acc0);
                if (num_tokens > 1) do_tok(1, acc1);
                if (num_tokens > 2) do_tok(2, acc2);
                if (num_tokens > 3) do_tok(3, acc3);
            }
            const float r = ult::subwarp16_reduce_sum_4_exact(acc0, acc1, acc2, acc3, sl);
            if ((sl & 3) == 0 && row < out_features) {
                const int m = sl >> 2;
                if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int bid     = static_cast<int>(blockIdx.x);
        const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;
        const int b       = lane >> 2;
        const int n       = (lane >> 1) & 1;
        const int sub     = lane & 1;
        const int bo      = sub * 16;
        const int qb      = (b << 3) + n * 4;
        const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + bo);
        const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
        const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
        const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   row_step = static_cast<size_t>(stride) * row_stride;
        const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(bid * kGemvWarpsPerCta + warp_id) * row_stride;
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < out_features; row += stride, row_ptr += row_step) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(row_ptr + ql0_off);
                const uint4 ql1 = ult::quant::ldg_u4_exact(row_ptr + ql0_off + 32u);
                const uint4 qh  = ult::quant::ldg_u4_exact(row_ptr + qh_off);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), 0, 0, sub, sc0, sc1, sc2, sc3);
                const float db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off)));
                int32_t d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
                auto accum_word = [&](uint32_t l0, uint32_t l1, uint32_t h0, auto pick) {
                    const int32_t w0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0));
                    const int32_t w1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0));
                    const int32_t w2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0));
                    const int32_t w3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0));
                    for (int m = 0; m < 4; ++m) {
                        if (m < num_tokens) {
                            d0[m] = ult::quant::dp4a(w0, static_cast<int32_t>(pick(s_q8[m].load_q4(qb + 0, sub))), d0[m]);
                            d1[m] = ult::quant::dp4a(w1, static_cast<int32_t>(pick(s_q8[m].load_q4(qb + 1, sub))), d1[m]);
                            d2[m] = ult::quant::dp4a(w2, static_cast<int32_t>(pick(s_q8[m].load_q4(qb + 2, sub))), d2[m]);
                            d3[m] = ult::quant::dp4a(w3, static_cast<int32_t>(pick(s_q8[m].load_q4(qb + 3, sub))), d3[m]);
                        }
                    }
                };
                accum_word(ql0.x, ql1.x, qh.x, [](uint4 v) { return v.x; });
                accum_word(ql0.y, ql1.y, qh.y, [](uint4 v) { return v.y; });
                accum_word(ql0.z, ql1.z, qh.z, [](uint4 v) { return v.z; });
                accum_word(ql0.w, ql1.w, qh.w, [](uint4 v) { return v.w; });
                auto fin_tok = [&](int m, float& a) {
                    float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d0[m]);
                    ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d1[m]), ss);
                    ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d2[m]), ss);
                    ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d3[m]), ss);
                    a = db * ss;
                };
                fin_tok(0, acc0);
                if (num_tokens > 1) fin_tok(1, acc1);
                if (num_tokens > 2) fin_tok(2, acc2);
                if (num_tokens > 3) fin_tok(3, acc3);
            }
            const float r = ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
            if ((lane & 7) == 0) {
                const int m = lane >> 3;
                if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* Wave 11: 8B-aligned Q6_K_SoA uint2 scale load (1 LDG.64 vs 4 LDG.S8) & g-outer unpack helper. */
__device__ __forceinline__ void q6k_soa_load_sc4_u2(
    const int8_t* __restrict__ sc_row,
    int b, int n_half, int sub,
    int32_t& sc0, int32_t& sc1, int32_t& sc2, int32_t& sc3
) {
    const uint2 sc_u2 = __ldg(reinterpret_cast<const uint2*>(sc_row + b * 16 + n_half * 8));
    const uint32_t sx = sub ? (sc_u2.x >> 8) : sc_u2.x;
    const uint32_t sy = sub ? (sc_u2.y >> 8) : sc_u2.y;
    sc0 = static_cast<int32_t>(static_cast<int8_t>(sx));
    sc1 = static_cast<int32_t>(static_cast<int8_t>(sx >> 16));
    sc2 = static_cast<int32_t>(static_cast<int8_t>(sy));
    sc3 = static_cast<int32_t>(static_cast<int8_t>(sy >> 16));
}

__device__ __forceinline__ void q6k_unpack_qb_group(
    const uint4& ql0, const uint4& ql1, const uint4& qh, int g,
    int32_t& wg0, int32_t& wg1, int32_t& wg2, int32_t& wg3
) {
    switch (g) {
        case 0:
            wg0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
            wg1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
            wg2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
            wg3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
            break;
        case 1:
            wg0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
            wg1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
            wg2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
            wg3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
            break;
        case 2:
            wg0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
            wg1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
            wg2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
            wg3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
            break;
        default:
            wg0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
            wg1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
            wg2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
            wg3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
            break;
    }
}

/* Wave 10 (restored for Q6_K): 128-Thread 2-Rows/Warp (8 rows/CTA) K-Tiled Q6_K_SoA M=1..4 GEMV.
 * Hoists 16 q6_sub32_i8x4 weights once per tile + streaming x0..x3 (1 uint4 live at a time!). */
template <bool StreamW>
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_soa_m4_ktiled_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[4];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * (kGemvWarpsPerCta * 2) + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int n       = (lane >> 1) & 1;
    const int sub     = lane & 1;
    const int bo      = sub * 16;

    const uint8_t* row0_ptr = (row0 < out_features) ? (weights_soa + static_cast<size_t>(row0) * row_stride) : nullptr;
    const uint8_t* row1_ptr = (row1 < out_features) ? (weights_soa + static_cast<size_t>(row1) * row_stride) : nullptr;

    auto eval_row = [&](const uint8_t* rp, int b, int qb,
                        float& a0, float& a1, float& a2, float& a3) {
        const uint8_t*  ql_row = rp;
        const uint8_t*  qh_row = rp + n_blocks * 128;
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(rp + n_blocks * 192);
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(rp + n_blocks * 208);
        const uint4 ql0 = StreamW ? ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo)
                                  : ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
        const uint4 ql1 = StreamW ? ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo)
                                  : ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
        const uint4 qh  = StreamW ? ult::quant::ldg_u4_cs_exact(qh_row + b * 64  + n * 32 + bo)
                                  : ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + bo);
        int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
        ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
        const float db = ult::f16_to_f32(__ldg(d_row + b));

        const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
        const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
        const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
        const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
        const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
        const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
        const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
        const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
        const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
        const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
        const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
        const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
        const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
        const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
        const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
        const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));

        auto do_tok = [&](int m, float& a) {
            uint4 x = s_q8[m].load_q4(qb + 0, sub);
            int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
            float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
            x = s_q8[m].load_q4(qb + 1, sub);
            d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
            x = s_q8[m].load_q4(qb + 2, sub);
            d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
            x = s_q8[m].load_q4(qb + 3, sub);
            d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
            a = fmaf(db, ss, a);
        };
        do_tok(0, a0);
        if (num_tokens > 1) do_tok(1, a1);
        if (num_tokens > 2) do_tok(2, a2);
        if (num_tokens > 3) do_tok(3, a3);
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;
    for (int k0 = 0; k0 < n_blocks; k0 += 8) {
        const int tile_b = (n_blocks - k0 > 8) ? 8 : (n_blocks - k0);
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(
            activations, s_q8, n_q8, k0 << 3, tile_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = k0 + b_lane;
        if (b < n_blocks) {
            const int qb = (b_lane << 3) + n * 4;
            if (row0_ptr != nullptr) eval_row(row0_ptr, b, qb, acc0, acc1, acc2, acc3);
            if (row1_ptr != nullptr) eval_row(row1_ptr, b, qb, bcc0, bcc1, bcc2, bcc3);
        }
        if (k0 + 8 < n_blocks) __syncthreads();
    }

    const size_t n_out = static_cast<size_t>(out_features);
    const float r0 = ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
    if ((lane & 7) == 0 && row0 < out_features) {
        const int m = lane >> 3;
        if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_4_exact(bcc0, bcc1, bcc2, bcc3, lane);
        if ((lane & 7) == 0) {
            const int m = lane >> 3;
            if (m < num_tokens) out_bf16[static_cast<size_t>(m) * n_out + row1] = ult::f32_to_bf16(r1);
        }
    }
}


} /* namespace ult::quant::detail */

extern "C" {

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m4(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || out_bf16 == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 4) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int    n_blocks   = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int64_t grid_x64  = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        const int64_t persist_gx8 = (grid_x8 > sms * 8) ? static_cast<int64_t>(sms * 8) : grid_x8;
        gemv_q6k_soa_m4_smem_kernel<true><<<dim3(static_cast<unsigned int>(persist_gx8), 1u, 1u),
                                            dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                            0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    } else if (n_blocks <= 8) {
        const int persist_cap = sms * 6;
        const int grid_x = (grid_x64 < persist_cap) ? static_cast<int>(grid_x64) : persist_cap;
        gemv_q6k_soa_m4_smem_kernel<false><<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                             dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                             0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    } else {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + (kGemvWarpsPerCta * 2) - 1) / (kGemvWarpsPerCta * 2);
        if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        if (out_features >= 2048) {
            gemv_q6k_soa_m4_ktiled_kernel<true><<<dim3(static_cast<unsigned int>(grid_x8), 1u, 1u),
                                                  dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                                  0, cuda_stream>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        } else {
            gemv_q6k_soa_m4_ktiled_kernel<false><<<dim3(static_cast<unsigned int>(grid_x8), 1u, 1u),
                                                   dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                                   0, cuda_stream>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        }
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */

namespace ult::quant::detail {

/* =========================================================================
 * v0.2.1 Multi-Token M<=8 Q4_K / Q6_K_SoA GEMVs & Fused M<=8 LM-Head Argmax
 *   - Reads weights ONCE across up to 8 tokens (register-safe 4+4 tiling -> STACK:0!)
 *   - Fused argmax batch eliminates [8, 128000] BF16 logits HBM round-trip (4 MiB saved/step!)
 * ========================================================================= */
/* Zero-padding SoA SMEM:
 *   MaxM=4, SmallK=false (LFM3 M=4): 10,368 B -> 4 CTAs/SM
 *   MaxM=8, SmallK=false (LFM3 M=8): 20,736 B -> 2 CTAs/SM (2x occupancy vs 24,832 B!)
 *   MaxM=4, SmallK=true  (LFM2 M=4):  5,248 B -> 6 CTAs/SM
 *   MaxM=8, SmallK=true  (LFM2 M=8): 10,496 B -> 4 CTAs/SM */
/* =========================================================================
 * Wave 9: 256-Thread (8 Warps/CTA = 32 Warps/SM!) Fused Q6_K_SoA Batch LM-Head Argmax Stage-1.
 *   - ZERO SMEM reads/writes inside the vocab loop (lane-owned register argmax!)
 *   - Transposed butterfly warp reduction (40->9 shuffles M=8, 20->6 M=4, bit-exact!)
 *   - Streaming x0..x3 (1 uint4 live at a time) + hoisted 16 unpacked weights!
 *   - SmallK == true  (LFM2 K=1024): SmemQ8Int4Swiz32 (LDS.64, full 64 KiB L1!)
 *       MaxM=4: 5,376 B, MaxM=8: 10,752 B (4 CTAs/SM default 64 KiB SMEM)
 *   - SmallK == false (LFM3 K=2048): SmemQ8Int4Swiz64 (LDS.128)
 *       MaxM=4: 10,496 B (4 CTAs/SM default), MaxM=8: 20,992 B (4 CTAs/SM w/ 100 KiB carveout)
 * ========================================================================= */
constexpr int kArgmaxWarps   = 8;
constexpr int kArgmaxThreads = kArgmaxWarps * 32;

template <bool SmallK, int MaxM, bool FusedStage2 = false>
__global__ __launch_bounds__(kArgmaxThreads, (MaxM == 16) ? (SmallK ? 4 : 2) : ((SmallK || MaxM == 4) ? 4 : 3)) void gemv_q6k_soa_argmax_batch_stage1_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    float*           __restrict__ part_val, /* [M, n_ctas] */
    int32_t*         __restrict__ part_idx, /* [M, n_ctas] */
    int                           vocab_size,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens,
    int                           n_ctas,
    uint32_t*        __restrict__ d_lm_done = nullptr,
    int32_t*         __restrict__ out_toks = nullptr
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT    s_q8[MaxM];
    __shared__ float    s_bv[MaxM][SmallK ? 16 : kArgmaxWarps];
    __shared__ int32_t  s_bi[MaxM][SmallK ? 16 : kArgmaxWarps];
    __shared__ int      s_is_last;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_q8    = n_blocks << 3;
    const int bid     = static_cast<int>(blockIdx.x);

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<MaxM, kArgmaxThreads>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile_256<MaxM>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    /* Lane-owned register argmax: ZERO SMEM reads/writes inside the vocab loop! */
    float   my_bv = -FLT_MAX;
    int32_t my_bi = 0;

    if constexpr (SmallK && MaxM == 16) {
        /* Wave 13: 16 sub-warps/CTA, g-outer quarter-unpack (<=64 regs, 4 CTAs/SM in 100K!),
         * 1x weight read across M=9..16, 1-to-1 lane-owned argmax (ZERO SMEM in loop!). */
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b      = sl >> 2;
        const int n      = (sl >> 1) & 1;
        const int sub    = sl & 1;
        const int bo     = sub * 16;
        const int qb     = (b << 3) + n * 4;
        for (int row_base = bid * 16; row_base < vocab_size; row_base += n_ctas * 16) {
            const int row = row_base + sub_id;
            const bool valid_row = (row < vocab_size);
            uint4 ql0 = make_uint4(0u, 0u, 0u, 0u), ql1 = make_uint4(0u, 0u, 0u, 0u), qh = make_uint4(0u, 0u, 0u, 0u);
            int32_t sc[4] = {0, 0, 0, 0};
            float db = 0.0f;
            if (valid_row && b < n_blocks) {
                const uint8_t* rp = weights_soa + static_cast<size_t>(row) * row_stride;
                ql0 = ult::quant::ldg_u4_exact(rp + b * 128 + n * 64 + bo);
                ql1 = ult::quant::ldg_u4_exact(rp + b * 128 + n * 64 + 32 + bo);
                qh  = ult::quant::ldg_u4_exact(rp + n_blocks * 128 + b * 64 + n * 32 + bo);
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(rp + n_blocks * 192), b, n, sub, sc[0], sc[1], sc[2], sc[3]);
                db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rp + n_blocks * 208) + b));
            }
            float v_pass[2] = {0.f, 0.f};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float ss[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (valid_row && b < n_blocks) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        int32_t w0, w1, w2, w3;
                        q6k_unpack_qb_group(ql0, ql1, qh, g, w0, w1, w2, w3);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int m = p * 8 + j;
                            if (m < num_tokens) {
                                const uint4 x = s_q8[m].load_q4(qb + g, sub);
                                int32_t d = ult::quant::dp4a(w0, static_cast<int32_t>(x.x), 0);
                                d = ult::quant::dp4a(w1, static_cast<int32_t>(x.y), d);
                                d = ult::quant::dp4a(w2, static_cast<int32_t>(x.z), d);
                                d = ult::quant::dp4a(w3, static_cast<int32_t>(x.w), d);
                                const float dx = s_q8[m].load_d(qb + g);
                                ss[j] = (g == 0) ? (dx * static_cast<float>(sc[0] * d))
                                                 : fmaf(dx, static_cast<float>(sc[g] * d), ss[j]);
                            }
                        }
                    }
                }
                v_pass[p] = ult::subwarp16_reduce_sum_8_exact(
                    db * ss[0], db * ss[1], db * ss[2], db * ss[3],
                    db * ss[4], db * ss[5], db * ss[6], db * ss[7], sl);
            }
            if (valid_row) {
                const float v_raw = (sl & 1) ? v_pass[1] : v_pass[0];
                const float vf = f32_to_bf16_f32_argmax(v_raw);
                if (vf > my_bv || (vf == my_bv && row < my_bi)) { my_bv = vf; my_bi = row; }
            }
        }
        const int m = ((sl & 1) << 3) | (sl >> 1);
        s_bv[m][sub_id] = my_bv;
        s_bi[m][sub_id] = my_bi;
    } else if constexpr (SmallK) {
        /* Wave 10: 16 sub-warps/CTA = 16 rows/CTA-iter, 1x bank-free LDS.128 on SmemQ8Int4Swiz32!
         * Loop on row_base so ALL 32 lanes stay converged for subwarp16 collective shuffles. */
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b      = sl >> 2;
        const int n      = (sl >> 1) & 1;
        const int sub    = sl & 1;
        const int bo     = sub * 16;
        const int qb     = (b << 3) + n * 4;
        for (int row_base = bid * 16; row_base < vocab_size; row_base += n_ctas * 16) {
            const int row = row_base + sub_id;
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            float db = 0.0f;
            int32_t w0_0 = 0, w1_0 = 0, w2_0 = 0, w3_0 = 0;
            int32_t w0_1 = 0, w1_1 = 0, w2_1 = 0, w3_1 = 0;
            int32_t w0_2 = 0, w1_2 = 0, w2_2 = 0, w3_2 = 0;
            int32_t w0_3 = 0, w1_3 = 0, w2_3 = 0, w3_3 = 0;
            const bool valid_row = (row < vocab_size);
            if (valid_row && b < n_blocks) {
                const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
                const uint8_t*  ql_row  = row_ptr;
                const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
                const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
                const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
                const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
                const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
                const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + bo);
                ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
                db = ult::f16_to_f32(__ldg(d_row + b));
                w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
                w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
                w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
                w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
                w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
                w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
                w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
                w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
                w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
                w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
                w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
                w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
                w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
                w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
                w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
                w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
            }
            auto dot_m = [&](int m) -> float {
                if (!valid_row || b >= n_blocks || m >= num_tokens) return 0.0f;
                uint4 x = s_q8[m].load_q4(qb + 0, sub);
                int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                x = s_q8[m].load_q4(qb + 1, sub);
                d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                x = s_q8[m].load_q4(qb + 2, sub);
                d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                x = s_q8[m].load_q4(qb + 3, sub);
                d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                return db * ss;
            };
            const float a0 = dot_m(0), a1 = dot_m(1), a2 = dot_m(2), a3 = dot_m(3);
            float v_raw;
            if constexpr (MaxM == 4) {
                v_raw = ult::subwarp16_reduce_sum_4_exact(a0, a1, a2, a3, sl);
            } else {
                const float a4 = dot_m(4), a5 = dot_m(5), a6 = dot_m(6), a7 = dot_m(7);
                v_raw = ult::subwarp16_reduce_sum_8_exact(a0, a1, a2, a3, a4, a5, a6, a7, sl);
            }
            if (valid_row) {
                const float vf = f32_to_bf16_f32_argmax(v_raw);
                if (vf > my_bv || (vf == my_bv && row < my_bi)) {
                    my_bv = vf;
                    my_bi = row;
                }
            }
        }
        if constexpr (MaxM == 4) {
            if ((sl & 3) == 0) {
                const int m = sl >> 2;
                s_bv[m][sub_id] = my_bv;
                s_bi[m][sub_id] = my_bi;
            }
        } else {
            if ((sl & 1) == 0) {
                const int m = sl >> 1;
                s_bv[m][sub_id] = my_bv;
                s_bi[m][sub_id] = my_bi;
            }
        }
    } else if constexpr (MaxM == 16) {
        /* Wave 13: 256t (8 warps), 2-rows/warp, p=0..1 outer pass + g=0..3 quarter-unpack
         * (SMEM = 41,984 B, 2 CTAs/SM in 100K, 128 regs/t ceiling, 1x weight read!). */
        const int b = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16;
        const int qb = (b << 3) + n * 4;
        const int step = n_ctas * kArgmaxWarps;
        for (int row_a = bid * kArgmaxWarps + warp_id; row_a < vocab_size; row_a += step * 2) {
            const int row_b = row_a + step;
            const bool has_b = (row_b < vocab_size);
            uint4 ql0A = make_uint4(0u, 0u, 0u, 0u), ql1A = make_uint4(0u, 0u, 0u, 0u), qhA = make_uint4(0u, 0u, 0u, 0u);
            uint4 ql0B = make_uint4(0u, 0u, 0u, 0u), ql1B = make_uint4(0u, 0u, 0u, 0u), qhB = make_uint4(0u, 0u, 0u, 0u);
            int32_t scA[4] = {0, 0, 0, 0}, scB[4] = {0, 0, 0, 0};
            float dbA = 0.f, dbB = 0.f;
            if (b < n_blocks) {
                const uint8_t* rpA = weights_soa + static_cast<size_t>(row_a) * row_stride;
                ql0A = ult::quant::ldg_u4_cs_exact(rpA + b * 128 + n * 64 + bo);
                ql1A = ult::quant::ldg_u4_cs_exact(rpA + b * 128 + n * 64 + 32 + bo);
                qhA  = ult::quant::ldg_u4_cs_exact(rpA + n_blocks * 128 + b * 64 + n * 32 + bo);
                q6k_soa_load_sc4_u2(reinterpret_cast<const int8_t*>(rpA + n_blocks * 192), b, n, sub, scA[0], scA[1], scA[2], scA[3]);
                dbA = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rpA + n_blocks * 208) + b));
                if (has_b) {
                    const uint8_t* rpB = weights_soa + static_cast<size_t>(row_b) * row_stride;
                    ql0B = ult::quant::ldg_u4_cs_exact(rpB + b * 128 + n * 64 + bo);
                    ql1B = ult::quant::ldg_u4_cs_exact(rpB + b * 128 + n * 64 + 32 + bo);
                    qhB  = ult::quant::ldg_u4_cs_exact(rpB + n_blocks * 128 + b * 64 + n * 32 + bo);
                    q6k_soa_load_sc4_u2(reinterpret_cast<const int8_t*>(rpB + n_blocks * 192), b, n, sub, scB[0], scB[1], scB[2], scB[3]);
                    dbB = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rpB + n_blocks * 208) + b));
                }
            }
            float vA_pass[2] = {0.f, 0.f};
            float vB_pass[2] = {0.f, 0.f};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float ssA[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float ssB[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (b < n_blocks) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        int32_t wA0, wA1, wA2, wA3, wB0 = 0, wB1 = 0, wB2 = 0, wB3 = 0;
                        q6k_unpack_qb_group(ql0A, ql1A, qhA, g, wA0, wA1, wA2, wA3);
                        if (has_b) q6k_unpack_qb_group(ql0B, ql1B, qhB, g, wB0, wB1, wB2, wB3);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int m = p * 8 + j;
                            if (m < num_tokens) {
                                const uint4 x = s_q8[m].load_q4(qb + g, sub);
                                const float dx = s_q8[m].load_d(qb + g);
                                int32_t dA = ult::quant::dp4a(wA0, static_cast<int32_t>(x.x), 0);
                                dA = ult::quant::dp4a(wA1, static_cast<int32_t>(x.y), dA);
                                dA = ult::quant::dp4a(wA2, static_cast<int32_t>(x.z), dA);
                                dA = ult::quant::dp4a(wA3, static_cast<int32_t>(x.w), dA);
                                ssA[j] = (g == 0) ? (dx * static_cast<float>(scA[0] * dA))
                                                  : fmaf(dx, static_cast<float>(scA[g] * dA), ssA[j]);
                                if (has_b) {
                                    int32_t dB = ult::quant::dp4a(wB0, static_cast<int32_t>(x.x), 0);
                                    dB = ult::quant::dp4a(wB1, static_cast<int32_t>(x.y), dB);
                                    dB = ult::quant::dp4a(wB2, static_cast<int32_t>(x.z), dB);
                                    dB = ult::quant::dp4a(wB3, static_cast<int32_t>(x.w), dB);
                                    ssB[j] = (g == 0) ? (dx * static_cast<float>(scB[0] * dB))
                                                      : fmaf(dx, static_cast<float>(scB[g] * dB), ssB[j]);
                                }
                            }
                        }
                    }
                }
                vA_pass[p] = ult::warp_reduce_sum_8_exact(
                    dbA * ssA[0], dbA * ssA[1], dbA * ssA[2], dbA * ssA[3],
                    dbA * ssA[4], dbA * ssA[5], dbA * ssA[6], dbA * ssA[7], lane);
                if (has_b) {
                    vB_pass[p] = ult::warp_reduce_sum_8_exact(
                        dbB * ssB[0], dbB * ssB[1], dbB * ssB[2], dbB * ssB[3],
                        dbB * ssB[4], dbB * ssB[5], dbB * ssB[6], dbB * ssB[7], lane);
                }
            }
            const float vfA = f32_to_bf16_f32_argmax((lane & 1) ? vA_pass[1] : vA_pass[0]);
            if (vfA > my_bv || (vfA == my_bv && row_a < my_bi)) { my_bv = vfA; my_bi = row_a; }
            if (has_b) {
                const float vfB = f32_to_bf16_f32_argmax((lane & 1) ? vB_pass[1] : vB_pass[0]);
                if (vfB > my_bv || (vfB == my_bv && row_b < my_bi)) { my_bv = vfB; my_bi = row_b; }
            }
        }
        if ((lane & 2) == 0) {
            const int m = ((lane & 1) << 3) | (lane >> 2);
            s_bv[m][warp_id] = my_bv;
            s_bi[m][warp_id] = my_bi;
        }
    } else if constexpr (MaxM == 8) {
        /* Wave 11: g-outer quarter-unpacked 2-rows/warp with shared LDS.128 & uint2 scale load!
         * Halves SMEM traffic, fits 3 CTAs/SM = 24 warps/SM inside DEFAULT 64 KiB SMEM (full L1!). */
        const int b = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16;
        const int qb = (b << 3) + n * 4;
        const int step = n_ctas * kArgmaxWarps;
        const uint32_t ql0_off    = static_cast<uint32_t>(b * 128 + n * 64 + bo);
        const uint32_t qh_off     = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
        const uint32_t sc_off     = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
        const uint32_t d_off      = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   step_bytes = static_cast<size_t>(step) * row_stride;
        const uint8_t* rpA        = weights_soa + static_cast<size_t>(bid * kArgmaxWarps + warp_id) * row_stride;
        for (int row_a = bid * kArgmaxWarps + warp_id; row_a < vocab_size; row_a += step * 2, rpA += step_bytes * 2u) {
            const int row_b = row_a + step;
            const bool has_b = (row_b < vocab_size);
            float ssA[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float ssB[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float dbA = 0.f, dbB = 0.f;
            if (b < n_blocks) {
                const uint4 ql0A = ult::quant::ldg_u4_exact(rpA + ql0_off);
                const uint4 ql1A = ult::quant::ldg_u4_exact(rpA + ql0_off + 32u);
                const uint4 qhA  = ult::quant::ldg_u4_exact(rpA + qh_off);
                int32_t scA[4];
                q6k_soa_load_sc4_u2(reinterpret_cast<const int8_t*>(rpA + sc_off), 0, 0, sub, scA[0], scA[1], scA[2], scA[3]);
                dbA = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rpA + d_off)));

                uint4 ql0B = make_uint4(0u, 0u, 0u, 0u), ql1B = make_uint4(0u, 0u, 0u, 0u), qhB = make_uint4(0u, 0u, 0u, 0u);
                int32_t scB[4] = {0, 0, 0, 0};
                if (has_b) {
                    const uint8_t* rpB = rpA + step_bytes;
                    ql0B = ult::quant::ldg_u4_exact(rpB + ql0_off);
                    ql1B = ult::quant::ldg_u4_exact(rpB + ql0_off + 32u);
                    qhB  = ult::quant::ldg_u4_exact(rpB + qh_off);
                    q6k_soa_load_sc4_u2(reinterpret_cast<const int8_t*>(rpB + sc_off), 0, 0, sub, scB[0], scB[1], scB[2], scB[3]);
                    dbB = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rpB + d_off)));
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    int32_t wA0, wA1, wA2, wA3, wB0 = 0, wB1 = 0, wB2 = 0, wB3 = 0;
                    q6k_unpack_qb_group(ql0A, ql1A, qhA, g, wA0, wA1, wA2, wA3);
                    if (has_b) q6k_unpack_qb_group(ql0B, ql1B, qhB, g, wB0, wB1, wB2, wB3);
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < num_tokens) {
                            const uint4 x = s_q8[m].load_q4(qb + g, sub);
                            const float dx = s_q8[m].load_d(qb + g);
                            int32_t dA = ult::quant::dp4a(wA0, static_cast<int32_t>(x.x), 0);
                            dA = ult::quant::dp4a(wA1, static_cast<int32_t>(x.y), dA);
                            dA = ult::quant::dp4a(wA2, static_cast<int32_t>(x.z), dA);
                            dA = ult::quant::dp4a(wA3, static_cast<int32_t>(x.w), dA);
                            ssA[m] = (g == 0) ? (dx * static_cast<float>(scA[0] * dA))
                                              : fmaf(dx, static_cast<float>(scA[g] * dA), ssA[m]);
                            if (has_b) {
                                int32_t dB = ult::quant::dp4a(wB0, static_cast<int32_t>(x.x), 0);
                                dB = ult::quant::dp4a(wB1, static_cast<int32_t>(x.y), dB);
                                dB = ult::quant::dp4a(wB2, static_cast<int32_t>(x.z), dB);
                                dB = ult::quant::dp4a(wB3, static_cast<int32_t>(x.w), dB);
                                ssB[m] = (g == 0) ? (dx * static_cast<float>(scB[0] * dB))
                                                  : fmaf(dx, static_cast<float>(scB[g] * dB), ssB[m]);
                            }
                        }
                    }
                }
            }
            const float vA_raw = ult::warp_reduce_sum_8_exact(
                dbA * ssA[0], dbA * ssA[1], dbA * ssA[2], dbA * ssA[3],
                dbA * ssA[4], dbA * ssA[5], dbA * ssA[6], dbA * ssA[7], lane);
            const float vfA = f32_to_bf16_f32_argmax(vA_raw);
            if (vfA > my_bv || (vfA == my_bv && row_a < my_bi)) {
                my_bv = vfA; my_bi = row_a;
            }
            if (has_b) {
                const float vB_raw = ult::warp_reduce_sum_8_exact(
                    dbB * ssB[0], dbB * ssB[1], dbB * ssB[2], dbB * ssB[3],
                    dbB * ssB[4], dbB * ssB[5], dbB * ssB[6], dbB * ssB[7], lane);
                const float vfB = f32_to_bf16_f32_argmax(vB_raw);
                if (vfB > my_bv || (vfB == my_bv && row_b < my_bi)) {
                    my_bv = vfB; my_bi = row_b;
                }
            }
        }
        if ((lane & 3) == 0) {
            const int m = lane >> 2;
            s_bv[m][warp_id] = my_bv;
            s_bi[m][warp_id] = my_bi;
        }
    } else {
        for (int row = bid * kArgmaxWarps + warp_id; row < vocab_size; row += n_ctas * kArgmaxWarps) {
            const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
            const uint8_t*  ql_row  = row_ptr;
            const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
            const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
            const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

            const int b = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
            const int bo = sub * 16;
            const int qb = (b << 3) + n * 4;
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            float db = 0.0f;
            int32_t w0_0 = 0, w1_0 = 0, w2_0 = 0, w3_0 = 0;
            int32_t w0_1 = 0, w1_1 = 0, w2_1 = 0, w3_1 = 0;
            int32_t w0_2 = 0, w1_2 = 0, w2_2 = 0, w3_2 = 0;
            int32_t w0_3 = 0, w1_3 = 0, w2_3 = 0, w3_3 = 0;
            if (b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
                const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
                const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + bo);
                q6k_soa_load_sc4_u2(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
                db = ult::f16_to_f32(__ldg(d_row + b));
                w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
                w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
                w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
                w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
                w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
                w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
                w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
                w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
                w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
                w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
                w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
                w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
                w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
                w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
                w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
                w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
            }
            auto dot_m = [&](int m) -> float {
                if (b >= n_blocks || m >= num_tokens) return 0.0f;
                uint4 x = s_q8[m].load_q4(qb + 0, sub);
                int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                x = s_q8[m].load_q4(qb + 1, sub);
                d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                x = s_q8[m].load_q4(qb + 2, sub);
                d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                x = s_q8[m].load_q4(qb + 3, sub);
                d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                return db * ss;
            };
            const float a0 = dot_m(0), a1 = dot_m(1), a2 = dot_m(2), a3 = dot_m(3);
            const float v_raw = ult::warp_reduce_sum_4_exact(a0, a1, a2, a3, lane);
            const float vf = f32_to_bf16_f32_argmax(v_raw);
            if (vf > my_bv || (vf == my_bv && row < my_bi)) {
                my_bv = vf; my_bi = row;
            }
        }
        if ((lane & 7) == 0) {
            const int m = lane >> 3;
            s_bv[m][warp_id] = my_bv;
            s_bi[m][warp_id] = my_bi;
        }
    }
    __syncthreads();

    if (tid < num_tokens) {
        constexpr int kSlots = SmallK ? 16 : kArgmaxWarps;
        float   best_v = s_bv[tid][0];
        int32_t best_i = s_bi[tid][0];
#pragma unroll
        for (int w = 1; w < kSlots; ++w) {
            const float   wv = s_bv[tid][w];
            const int32_t wi = s_bi[tid][w];
            if (wv > best_v || (wv == best_v && wi < best_i)) { best_v = wv; best_i = wi; }
        }
        part_val[static_cast<size_t>(tid) * n_ctas + bid] = best_v;
        part_idx[static_cast<size_t>(tid) * n_ctas + bid] = best_i;
    }
    if constexpr (FusedStage2) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t old = ult::ptx::atom_add_acq_rel_gpu_u32(d_lm_done, 1u);
#else
            const uint32_t old = atomicAdd(d_lm_done, 1u);
#endif
            const bool last = (old == static_cast<uint32_t>(gridDim.x - 1));
            s_is_last = last ? 1 : 0;
            if (last) *d_lm_done = 0u;
        }
        __syncthreads();
        if (!s_is_last) return;
        if (warp_id < num_tokens) {
            const float*   pv_row = part_val + static_cast<size_t>(warp_id) * n_ctas;
            const int32_t* pi_row = part_idx + static_cast<size_t>(warp_id) * n_ctas;
            float   wv = -FLT_MAX;
            int32_t wi = 0;
            for (int p = lane; p < n_ctas; p += 32) {
                const float   pv = __ldcg(&pv_row[p]);
                const int32_t pi = __ldcg(&pi_row[p]);
                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) out_toks[warp_id] = (wi < 0) ? 0 : wi;
        }
    }
}

/* =========================================================================
 * Wave 29 (v0.2.30): Warp-Independent Zero-Barrier Persistent TC-B Q6_K_SoA
 *   - 8 independent warps/CTA (each warp owns an 8-row tile across ALL b)
 *   - ZERO __syncthreads() inside the vocab loop (only 2 barriers total!)
 *   - Bank-free LDS.64 packed A staging (0 runtime m<num_tokens branches)
 *   - Bank-free qh swizzle + 1x LDS.128 sc + 0-ULP 0x4B400000 fused-FMA magic
 *   - Exact B=1 XOR-butterfly b order: {0,4,2,6,1,5,3,7} (or {0,2,1,3} SmallK)
 * ========================================================================= */
template <bool SmallK, int MaxM, bool FusedStage2 = false>
__global__ __launch_bounds__(256, (!SmallK && MaxM == 16) ? 2 : 3)
void gemv_q6k_soa_argmax_tcb_warp_stage1_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    float*           __restrict__ part_val,
    int32_t*         __restrict__ part_idx,
    int                           vocab_size,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens,
    int                           n_ctas,
    uint32_t*        __restrict__ d_lm_done = nullptr,
    int32_t*         __restrict__ out_toks = nullptr
) {
    static_assert(MaxM == 8 || MaxM == 16, "TC-B warp argmax supports MaxM in {8, 16}");
    constexpr int kMaxQ8   = SmallK ? 32 : 64;
    constexpr int kOutCols = (MaxM == 16) ? 4 : 2;
    using AQsElem = std::conditional_t<MaxM == 16, uint2, uint32_t>;
    using ADElem  = std::conditional_t<MaxM == 16, uint32_t, float>;

    __shared__ AQsElem s_a_qs[kMaxQ8][2][32];
    __shared__ ADElem  s_a_d[kMaxQ8][8];
    __shared__ union {
        ult::quant::tcb::TcbQ6kWarpSmem w[8]; /* 8 * 1,680 = 13,440 B */
        struct {
            float   bv[MaxM][8];
            int32_t bi[MaxM][8];
            int     is_last;
        } red;
    } u_smem;

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int bid        = static_cast<int>(blockIdx.x);
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_q8       = n_blocks << 3;

    /* Cooperative activation staging (m >= num_tokens zero-padded -> 0 loop branches). */
    for (int idx = tid; idx < n_q8 * 64; idx += 256) {
        const int qb  = idx >> 6;
        const int rem = idx & 63;
        const int sub = rem >> 5;
        const int ln  = rem & 31;
        const int g   = ln >> 2;
        const int t   = ln & 3;
        const uint32_t q0 = (g < num_tokens)
            ? __ldg(reinterpret_cast<const uint32_t*>(activations[static_cast<size_t>(g) * n_q8 + qb].qs) + sub * 4 + t)
            : 0u;
        if constexpr (MaxM == 16) {
            const uint32_t q1 = (g + 8 < num_tokens)
                ? __ldg(reinterpret_cast<const uint32_t*>(activations[static_cast<size_t>(g + 8) * n_q8 + qb].qs) + sub * 4 + t)
                : 0u;
            s_a_qs[qb][sub][ln] = make_uint2(q0, q1);
        } else {
            s_a_qs[qb][sub][ln] = q0;
        }
    }
    for (int idx = tid; idx < n_q8 * 8; idx += 256) {
        const int qb = idx >> 3;
        const int g  = idx & 7;
        const uint16_t d0 = (g < num_tokens) ? __ldg(&activations[static_cast<size_t>(g) * n_q8 + qb].d_f16) : 0u;
        if constexpr (MaxM == 16) {
            const uint16_t d1 = (g + 8 < num_tokens) ? __ldg(&activations[static_cast<size_t>(g + 8) * n_q8 + qb].d_f16) : 0u;
            s_a_d[qb][g] = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
        } else {
            s_a_d[qb][g] = ult::f16_to_f32(d0);
        }
    }
    __syncthreads();

    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const int32_t c_zero[4] = {0, 0, 0, 0};
    ult::quant::tcb::TcbQ6kWarpSmem& sm = u_smem.w[wid];

    float   my_bv0 = -FLT_MAX, my_bv1 = -FLT_MAX;
    int32_t my_bi0 = 0x7fffffff, my_bi1 = 0x7fffffff;
    const int step = n_ctas * 64;

    for (int n_base = (bid * 8 + wid) * 8; n_base < vocab_size; n_base += step) {
        const bool ok0 = (n_base + c0_loc < vocab_size);
        const bool ok1 = (n_base + c1_loc < vocab_size);

        auto eval_b = [&](int b, float (&dst)[4][kOutCols], bool accum) {
            if (b >= n_blocks) {
                if (!accum) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < kOutCols; ++k) dst[c][k] = 0.0f;
                    }
                }
                return;
            }
            ult::quant::tcb::load_q6k_tile8_warp(sm, weights_soa, row_stride, vocab_size, n_blocks, n_base, b, lane);
            const float db0 = ok0 ? ult::f16_to_f32(sm.d[c0_loc]) : 0.0f;
            const float db1 = ok1 ? ult::f16_to_f32(sm.d[c1_loc]) : 0.0f;
            const uint4 sc0_u4 = ok0 ? sm.sc[c0_loc] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 sc1_u4 = ok1 ? sm.sc[c1_loc] : make_uint4(0u, 0u, 0u, 0u);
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
                    uint32_t fa[2];
                    float da0, da1 = 0.0f;
                    if constexpr (MaxM == 16) {
                        const uint2 aq = s_a_qs[qb + g][sub][lane];
                        fa[0] = aq.x; fa[1] = aq.y;
                        const uint32_t adh = s_a_d[qb + g][group_id];
                        const float2 df = __half22float2(*reinterpret_cast<const __half2*>(&adh));
                        da0 = df.x; da1 = df.y;
                    } else {
                        fa[0] = s_a_qs[qb + g][sub][lane];
                        fa[1] = 0u;
                        da0 = s_a_d[qb + g][group_id];
                    }
                    uint32_t q6_w;
                    if (g == 0)      q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v, qh_v);
                    else if (g == 1) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v, qh_v);
                    else if (g == 2) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v, qh_v);
                    else             q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v, qh_v);
                    const uint32_t fb[1] = { q6_w };
                    int32_t d_i32[4];
                    ult::quant::tcb::safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);
                    const float fs0  = ult::quant::tcb::q6k_sc_u4_get_f32(sc0_u4, sc_off + 2 * g);
                    const float fs1  = ult::quant::tcb::q6k_sc_u4_get_f32(sc1_u4, sc_off + 2 * g);
                    const float nfs0 = -(fs0 * 12582912.0f);
                    const float nfs1 = -(fs1 * 12582912.0f);
                    const float p0 = ult::quant::tcb::q6k_mul_i32_magic(fs0, nfs0, d_i32[0]);
                    const float p1 = ult::quant::tcb::q6k_mul_i32_magic(fs1, nfs1, d_i32[1]);
                    if (g == 0) {
                        ss0 = da0 * p0; ss1 = da0 * p1;
                    } else {
                        ss0 = fmaf(da0, p0, ss0); ss1 = fmaf(da0, p1, ss1);
                    }
                    if constexpr (MaxM == 16) {
                        const float p2 = ult::quant::tcb::q6k_mul_i32_magic(fs0, nfs0, d_i32[2]);
                        const float p3 = ult::quant::tcb::q6k_mul_i32_magic(fs1, nfs1, d_i32[3]);
                        if (g == 0) {
                            ss2 = da1 * p2; ss3 = da1 * p3;
                        } else {
                            ss2 = fmaf(da1, p2, ss2); ss3 = fmaf(da1, p3, ss3);
                        }
                    }
                }
                const float v0 = ok0 ? (db0 * ss0) : 0.0f;
                const float v1 = ok1 ? (db1 * ss1) : 0.0f;
                if (!accum) {
                    dst[c][0] = v0; dst[c][1] = v1;
                    if constexpr (MaxM == 16) {
                        dst[c][2] = ok0 ? (db0 * ss2) : 0.0f;
                        dst[c][3] = ok1 ? (db1 * ss3) : 0.0f;
                    }
                } else {
                    dst[c][0] += v0; dst[c][1] += v1;
                    if constexpr (MaxM == 16) {
                        dst[c][2] += ok0 ? (db0 * ss2) : 0.0f;
                        dst[c][3] += ok1 ? (db1 * ss3) : 0.0f;
                    }
                }
            }
        };

        float acc0[4][kOutCols];
        if constexpr (SmallK) {
            float acc1[4][kOutCols];
            eval_b(0, acc0, false);
            eval_b(2, acc0, true);
            eval_b(1, acc1, false);
            eval_b(3, acc1, true);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < kOutCols; ++k) acc0[c][k] += acc1[c][k];
            }
        } else {
            float acc1[4][kOutCols], acc2[4][kOutCols];
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                if (s < 2)      eval_b((s == 0) ? 0 : 4, acc0, s == 1);
                else if (s < 4) eval_b((s == 2) ? 2 : 6, acc1, s == 3);
                else if (s < 6) eval_b((s == 4) ? 1 : 5, acc1, s == 5);
                else            eval_b((s == 6) ? 3 : 7, acc2, s == 7);
                if (s == 3) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < kOutCols; ++k) acc0[c][k] += acc1[c][k];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < kOutCols; ++k) {
                    acc1[c][k] += acc2[c][k];
                    acc0[c][k] += acc1[c][k];
                }
            }
        }

        if (ok0) {
            const float v0 = f32_to_bf16_f32_argmax((acc0[0][0] + acc0[2][0]) + (acc0[1][0] + acc0[3][0]));
            const int32_t r0 = n_base + c0_loc;
            if (v0 > my_bv0 || (v0 == my_bv0 && r0 < my_bi0)) { my_bv0 = v0; my_bi0 = r0; }
            if constexpr (MaxM == 16) {
                const float v2 = f32_to_bf16_f32_argmax((acc0[0][2] + acc0[2][2]) + (acc0[1][2] + acc0[3][2]));
                if (v2 > my_bv1 || (v2 == my_bv1 && r0 < my_bi1)) { my_bv1 = v2; my_bi1 = r0; }
            }
        }
        if (ok1) {
            const float v1 = f32_to_bf16_f32_argmax((acc0[0][1] + acc0[2][1]) + (acc0[1][1] + acc0[3][1]));
            const int32_t r1 = n_base + c1_loc;
            if (v1 > my_bv0 || (v1 == my_bv0 && r1 < my_bi0)) { my_bv0 = v1; my_bi0 = r1; }
            if constexpr (MaxM == 16) {
                const float v3 = f32_to_bf16_f32_argmax((acc0[0][3] + acc0[2][3]) + (acc0[1][3] + acc0[3][3]));
                if (v3 > my_bv1 || (v3 == my_bv1 && r1 < my_bi1)) { my_bv1 = v3; my_bi1 = r1; }
            }
        }
    }

    /* Reduce across the 4 tid_in_grp lanes inside each warp (0 SMEM!). */
#pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        const float   ov0 = __shfl_xor_sync(0xffffffffu, my_bv0, off);
        const int32_t oi0 = __shfl_xor_sync(0xffffffffu, my_bi0, off);
        if (ov0 > my_bv0 || (ov0 == my_bv0 && oi0 < my_bi0)) { my_bv0 = ov0; my_bi0 = oi0; }
        if constexpr (MaxM == 16) {
            const float   ov1 = __shfl_xor_sync(0xffffffffu, my_bv1, off);
            const int32_t oi1 = __shfl_xor_sync(0xffffffffu, my_bi1, off);
            if (ov1 > my_bv1 || (ov1 == my_bv1 && oi1 < my_bi1)) { my_bv1 = ov1; my_bi1 = oi1; }
        }
    }
    __syncthreads();
    if (tid_in_grp == 0) {
        u_smem.red.bv[group_id][wid] = my_bv0;
        u_smem.red.bi[group_id][wid] = my_bi0;
        if constexpr (MaxM == 16) {
            u_smem.red.bv[group_id + 8][wid] = my_bv1;
            u_smem.red.bi[group_id + 8][wid] = my_bi1;
        }
    }
    __syncthreads();
    if (tid < num_tokens) {
        float   best_v = u_smem.red.bv[tid][0];
        int32_t best_i = u_smem.red.bi[tid][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   wv = u_smem.red.bv[tid][w];
            const int32_t wi = u_smem.red.bi[tid][w];
            if (wv > best_v || (wv == best_v && wi < best_i)) { best_v = wv; best_i = wi; }
        }
        part_val[static_cast<size_t>(tid) * n_ctas + bid] = best_v;
        part_idx[static_cast<size_t>(tid) * n_ctas + bid] = best_i;
    }
    if constexpr (FusedStage2) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t old = ult::ptx::atom_add_acq_rel_gpu_u32(d_lm_done, 1u);
#else
            const uint32_t old = atomicAdd(d_lm_done, 1u);
#endif
            const bool last = (old == static_cast<uint32_t>(gridDim.x - 1));
            u_smem.red.is_last = last ? 1 : 0;
            if (last) *d_lm_done = 0u;
        }
        __syncthreads();
        if (!u_smem.red.is_last) return;
        /* 8 warps reduce tokens m = wid and m = wid + 8 (for MaxM == 16). */
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int m = wid + pass * 8;
            if (m < num_tokens) {
                const float*   pv_row = part_val + static_cast<size_t>(m) * n_ctas;
                const int32_t* pi_row = part_idx + static_cast<size_t>(m) * n_ctas;
                float   wv = -FLT_MAX;
                int32_t wi = 0;
                for (int p = lane; p < n_ctas; p += 32) {
                    const float   pv = __ldcg(&pv_row[p]);
                    const int32_t pi = __ldcg(&pi_row[p]);
                    if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                }
                if (lane == 0) out_toks[m] = (wi < 0) ? 0 : wi;
            }
        }
    }
}

/* Wave 29: Warp-Independent Zero-Barrier Persistent TC-B Q6_K_SoA M=16 GEMV (K <= 2048). */
template <bool SmallK>
__global__ __launch_bounds__(256, SmallK ? 3 : 2)
void gemv_q6k_soa_m16_tcb_warp_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    constexpr int kMaxQ8 = SmallK ? 32 : 64;
    __shared__ uint2    s_a_qs[kMaxQ8][2][32];
    __shared__ uint32_t s_a_d[kMaxQ8][8];
    __shared__ ult::quant::tcb::TcbQ6kWarpSmem s_w[8];

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int bid        = static_cast<int>(blockIdx.x);
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_q8       = n_blocks << 3;

    for (int idx = tid; idx < n_q8 * 64; idx += 256) {
        const int qb  = idx >> 6;
        const int rem = idx & 63;
        const int sub = rem >> 5;
        const int ln  = rem & 31;
        const int g   = ln >> 2;
        const int t   = ln & 3;
        const uint32_t q0 = (g < num_tokens)
            ? __ldg(reinterpret_cast<const uint32_t*>(activations[static_cast<size_t>(g) * n_q8 + qb].qs) + sub * 4 + t)
            : 0u;
        const uint32_t q1 = (g + 8 < num_tokens)
            ? __ldg(reinterpret_cast<const uint32_t*>(activations[static_cast<size_t>(g + 8) * n_q8 + qb].qs) + sub * 4 + t)
            : 0u;
        s_a_qs[qb][sub][ln] = make_uint2(q0, q1);
    }
    for (int idx = tid; idx < n_q8 * 8; idx += 256) {
        const int qb = idx >> 3;
        const int g  = idx & 7;
        const uint16_t d0 = (g < num_tokens) ? __ldg(&activations[static_cast<size_t>(g) * n_q8 + qb].d_f16) : 0u;
        const uint16_t d1 = (g + 8 < num_tokens) ? __ldg(&activations[static_cast<size_t>(g + 8) * n_q8 + qb].d_f16) : 0u;
        s_a_d[qb][g] = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
    }
    __syncthreads();

    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    const int32_t c_zero[4] = {0, 0, 0, 0};
    ult::quant::tcb::TcbQ6kWarpSmem& sm = s_w[wid];
    const bool out_aligned4 = (((out_features & 1) == 0) && ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u));
    const int step = static_cast<int>(gridDim.x) * 64;

    const int n_start = SmallK ? ((bid * 8 + wid) * 8) : ((wid * static_cast<int>(gridDim.x) + bid) * 8);
    for (int n_base = n_start; n_base < out_features; n_base += step) {
        const bool ok0 = (n_base + c0_loc < out_features);
        const bool ok1 = (n_base + c1_loc < out_features);

        auto eval_b = [&](int b, float (&dst)[4][4], bool accum) {
            if (b >= n_blocks) {
                if (!accum) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dst[c][0] = 0.0f; dst[c][1] = 0.0f; dst[c][2] = 0.0f; dst[c][3] = 0.0f;
                    }
                }
                return;
            }
            ult::quant::tcb::load_q6k_tile8_warp<!SmallK>(sm, weights_soa, row_stride, out_features, n_blocks, n_base, b, lane);
            const float db0 = ok0 ? ult::f16_to_f32(sm.d[c0_loc]) : 0.0f;
            const float db1 = ok1 ? ult::f16_to_f32(sm.d[c1_loc]) : 0.0f;
            const uint4 sc0_u4 = ok0 ? sm.sc[c0_loc] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 sc1_u4 = ok1 ? sm.sc[c1_loc] : make_uint4(0u, 0u, 0u, 0u);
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
                    const uint2 aq = s_a_qs[qb + g][sub][lane];
                    const uint32_t fa[2] = { aq.x, aq.y };
                    const uint32_t adh = s_a_d[qb + g][group_id];
                    const float2 df = __half22float2(*reinterpret_cast<const __half2*>(&adh));
                    uint32_t q6_w;
                    if (g == 0)      q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0_v, qh_v);
                    else if (g == 1) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1_v, qh_v);
                    else if (g == 2) q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0_v, qh_v);
                    else             q6_w = ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1_v, qh_v);
                    const uint32_t fb[1] = { q6_w };
                    int32_t d_i32[4];
                    ult::quant::tcb::safe_mma_m16n8k16_s8(d_i32, fa, fb, c_zero);
                    const float fs0  = ult::quant::tcb::q6k_sc_u4_get_f32(sc0_u4, sc_off + 2 * g);
                    const float fs1  = ult::quant::tcb::q6k_sc_u4_get_f32(sc1_u4, sc_off + 2 * g);
                    const float nfs0 = -(fs0 * 12582912.0f);
                    const float nfs1 = -(fs1 * 12582912.0f);
                    const float p0 = ult::quant::tcb::q6k_mul_i32_magic(fs0, nfs0, d_i32[0]);
                    const float p1 = ult::quant::tcb::q6k_mul_i32_magic(fs1, nfs1, d_i32[1]);
                    const float p2 = ult::quant::tcb::q6k_mul_i32_magic(fs0, nfs0, d_i32[2]);
                    const float p3 = ult::quant::tcb::q6k_mul_i32_magic(fs1, nfs1, d_i32[3]);
                    if (g == 0) {
                        ss0 = df.x * p0; ss1 = df.x * p1; ss2 = df.y * p2; ss3 = df.y * p3;
                    } else {
                        ss0 = fmaf(df.x, p0, ss0); ss1 = fmaf(df.x, p1, ss1);
                        ss2 = fmaf(df.y, p2, ss2); ss3 = fmaf(df.y, p3, ss3);
                    }
                }
                const float v0 = ok0 ? (db0 * ss0) : 0.0f;
                const float v1 = ok1 ? (db1 * ss1) : 0.0f;
                const float v2 = ok0 ? (db0 * ss2) : 0.0f;
                const float v3 = ok1 ? (db1 * ss3) : 0.0f;
                if (!accum) {
                    dst[c][0] = v0; dst[c][1] = v1; dst[c][2] = v2; dst[c][3] = v3;
                } else {
                    dst[c][0] += v0; dst[c][1] += v1; dst[c][2] += v2; dst[c][3] += v3;
                }
            }
        };

        float acc0[4][4];
        if constexpr (SmallK) {
            float acc1[4][4];
            eval_b(0, acc0, false); eval_b(2, acc0, true);
            eval_b(1, acc1, false); eval_b(3, acc1, true);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
            }
        } else {
            float acc1[4][4], acc2[4][4];
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                if (s < 2)      eval_b((s == 0) ? 0 : 4, acc0, s == 1);
                else if (s < 4) eval_b((s == 2) ? 2 : 6, acc1, s == 3);
                else if (s < 6) eval_b((s == 4) ? 1 : 5, acc1, s == 5);
                else            eval_b((s == 6) ? 3 : 7, acc2, s == 7);
                if (s == 3) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc1[c][k] += acc2[c][k];
                    acc0[c][k] += acc1[c][k];
                }
            }
        }

        const int m0 = group_id;
        const int m1 = group_id + 8;
        auto store_tok = [&](int m, float a, float b) {
            if (m >= num_tokens) return;
            uint16_t* row_p = out_bf16 + static_cast<size_t>(m) * out_features + n_base + c0_loc;
            if (ok1 && out_aligned4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                *reinterpret_cast<uint32_t*>(row_p) = ult::ptx::cvt_rn_bf16x2_f32(a, b);
#else
                row_p[0] = ult::f32_to_bf16(a);
                row_p[1] = ult::f32_to_bf16(b);
#endif
            } else {
                if (ok0) row_p[0] = ult::f32_to_bf16(a);
                if (ok1) row_p[1] = ult::f32_to_bf16(b);
            }
        };
        store_tok(m0, (acc0[0][0] + acc0[2][0]) + (acc0[1][0] + acc0[3][0]),
                      (acc0[0][1] + acc0[2][1]) + (acc0[1][1] + acc0[3][1]));
        store_tok(m1, (acc0[0][2] + acc0[2][2]) + (acc0[1][2] + acc0[3][2]),
                      (acc0[0][3] + acc0[2][3]) + (acc0[1][3] + acc0[3][3]));
    }
}

__global__ __launch_bounds__(32, 1) void argmax_batch_stage2_kernel(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t*       __restrict__ out_toks,
    int                         n_parts
) {
    const int m   = static_cast<int>(blockIdx.x);
    const int lid = static_cast<int>(threadIdx.x);
    const float*   pv = part_val + static_cast<size_t>(m) * n_parts;
    const int32_t* pi = part_idx + static_cast<size_t>(m) * n_parts;

    float   wv = -FLT_MAX;
    int32_t wi = 0;
    for (int p = lid; p < n_parts; p += 32) {
        const float   v = pv[p];
        const int32_t i = pi[p];
        if (v > wv || (v == wv && i < wi)) { wv = v; wi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lid == 0) out_toks[m] = (wi < 0) ? 0 : wi;
}

/* Wave 8: Persistent Single-Weight-Read M in [1..8] Q4_K GEMV (K <= 2048):
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[8] (10,240 B, 6 CTAs/SM default 64 KiB L1, LDS.128!)
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[8] (20,480 B, 4 CTAs/SM w/ carveout, LDS.128!) */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 6 : 4) void gemv_q4k_m8_smem_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[8];
    const int tid     = static_cast<int>(threadIdx.x);
    const int n_q8    = n_blocks << 3;
    const int64_t n   = static_cast<int64_t>(out_features);
    const int m0 = (num_tokens > 4) ? 4 : num_tokens;
    const int m1 = (num_tokens > 4) ? (num_tokens - 4) : 0;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    if constexpr (SmallK) {
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b_lane = sl >> 2;
        const int c      = sl & 3;
        const int sh0    = (c & 1) * 16;
        const int stride = static_cast<int>(gridDim.x) * 8;
        for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride) {
            const int row = row_base + sub_id;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (row < out_features && b_lane < n_blocks) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
                const float d    = ult::f16_to_f32(__ldg(&blk->d));
                const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
                const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
                const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
                const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
                const uint4 v0 = ult::quant::ldg_u4_exact(blk->qs + c * 32);
                const uint4 v1 = ult::quant::ldg_u4_exact(blk->qs + c * 32 + 16);
                const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
                const int i0 = (b_lane << 3) + (2 * c + 0);
                const int i1 = i0 + 1;
                auto eval_t = [&](int m, float& acc) {
                    uint4 xa = s_q8[m].load_q4(i0, 0);
                    int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                    dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                    xa = s_q8[m].load_q4(i0, 1);
                    dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                    dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                    uint4 xb = s_q8[m].load_q4(i1, 0);
                    int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                    dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                    xb = s_q8[m].load_q4(i1, 1);
                    dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                    dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                    const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                             sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                    const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                    acc = fmaf(d, sum_d, -dmin * sum_m);
                };
                eval_t(0, a0);
                if (m0 > 1) eval_t(1, a1);
                if (m0 > 2) eval_t(2, a2);
                if (m0 > 3) eval_t(3, a3);
                if (m1 > 0) eval_t(4, b0);
                if (m1 > 1) eval_t(5, b1);
                if (m1 > 2) eval_t(6, b2);
                if (m1 > 3) eval_t(7, b3);
            }
            const float r = ult::subwarp16_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, sl);
            if ((sl & 1) == 0 && row < out_features) {
                const int m = sl >> 1;
                if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row] = ult::f32_to_bf16(r);
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int bid     = static_cast<int>(blockIdx.x);
        const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;
        const int b_lane  = lane >> 2, c = lane & 3, sh0 = (c & 1) * 16;
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < out_features; row += stride) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (b_lane < n_blocks) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
                const float d    = ult::f16_to_f32(__ldg(&blk->d));
                const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
                const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
                const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
                const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
                const uint4 v0 = ult::quant::ldg_u4_exact(blk->qs + c * 32);
                const uint4 v1 = ult::quant::ldg_u4_exact(blk->qs + c * 32 + 16);
                const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
                const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
                const int i0 = (b_lane << 3) + (2 * c + 0);
                const int i1 = i0 + 1;
                auto eval_t = [&](int m, float& acc) {
                    uint4 xa = s_q8[m].load_q4(i0, 0);
                    int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                    dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                    xa = s_q8[m].load_q4(i0, 1);
                    dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                    dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                    dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                    dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                    uint4 xb = s_q8[m].load_q4(i1, 0);
                    int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                    dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                    xb = s_q8[m].load_q4(i1, 1);
                    dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                    dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                    dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                    dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                    const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                             sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                    const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                    acc = fmaf(d, sum_d, -dmin * sum_m);
                };
                eval_t(0, a0);
                if (m0 > 1) eval_t(1, a1);
                if (m0 > 2) eval_t(2, a2);
                if (m0 > 3) eval_t(3, a3);
                if (m1 > 0) eval_t(4, b0);
                if (m1 > 1) eval_t(5, b1);
                if (m1 > 2) eval_t(6, b2);
                if (m1 > 3) eval_t(7, b3);
            }
            const float r = ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, lane);
            if ((lane & 3) == 0) {
                const int m = lane >> 2;
                if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* Wave 11: 256-Thread 2-Rows/Warp (16 rows/CTA) K-Tiled Q4_K M=1..8 GEMV (20,480 B SMEM, full 64 KiB L1!).
 * Shared LDS.128 across row0 & row1 + zero-division 256t stager + 3 CTAs/SM = 24 warps/SM! */
/* Wave 10: 128-Thread 2-Rows/Warp (8 rows/CTA) K-Tiled M in [1..8] Q4_K GEMV (for out_features < 2048). */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q4k_m8_ktiled_128t_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[8];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * (kGemvWarpsPerCta * 2) + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;
    const int sh0     = (c & 1) * 16;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0_a = 0.f, b1_a = 0.f, b2_a = 0.f, b3_a = 0.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0_a = 0.f, d1_a = 0.f, d2_a = 0.f, d3_a = 0.f;
    const int m0 = (num_tokens > 4) ? 4 : num_tokens;
    const int m1 = (num_tokens > 4) ? (num_tokens - 4) : 0;
    const BlockQ4_K* row0_w = (row0 < out_features) ? (weights + static_cast<int64_t>(row0) * n_blocks) : nullptr;
    const BlockQ4_K* row1_w = (row1 < out_features) ? (weights + static_cast<int64_t>(row1) * n_blocks) : nullptr;

    auto eval_row = [&](const BlockQ4_K* blk, int i0, int i1,
                        float& r0, float& r1, float& r2, float& r3,
                        float& s0, float& s1, float& s2, float& s3) {
        const float d    = ult::f16_to_f32(__ldg(&blk->d));
        const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
        uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
        ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
        const uint32_t dp = (c < 2) ? d03 : d47;
        const uint32_t mp = (c < 2) ? m03 : m47;
        const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
        const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
        const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
        const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
        const uint4 v0 = ult::quant::ldg_u4_exact(blk->qs + c * 32);
        const uint4 v1 = ult::quant::ldg_u4_exact(blk->qs + c * 32 + 16);
        const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
        const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
        auto eval_t = [&](int m, float& acc) {
            uint4 xa = s_q8[m].load_q4(i0, 0);
            int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
            dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
            dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
            dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
            xa = s_q8[m].load_q4(i0, 1);
            dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
            dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
            dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
            dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
            uint4 xb = s_q8[m].load_q4(i1, 0);
            int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
            dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
            dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
            dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
            xb = s_q8[m].load_q4(i1, 1);
            dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
            dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
            dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
            dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
            const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
            const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
            const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                                     sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
            const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
            acc += fmaf(d, sum_d, -dmin * sum_m);
        };
        eval_t(0, r0);
        if (m0 > 1) eval_t(1, r1);
        if (m0 > 2) eval_t(2, r2);
        if (m0 > 3) eval_t(3, r3);
        if (m1 > 0) eval_t(4, s0);
        if (m1 > 1) eval_t(5, s1);
        if (m1 > 2) eval_t(6, s2);
        if (m1 > 3) eval_t(7, s3);
    };

    for (int tile_b = 0; tile_b < n_blocks; tile_b += 8) {
        const int rem_b = ((n_blocks - tile_b) > 8) ? 8 : (n_blocks - tile_b);
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, tile_b << 3, rem_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = tile_b + b_lane;
        if (b < n_blocks) {
            const int i0 = (b_lane << 3) + (2 * c + 0);
            const int i1 = i0 + 1;
            if (row0_w != nullptr) eval_row(row0_w + b, i0, i1, a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a);
            if (row1_w != nullptr) eval_row(row1_w + b, i0, i1, c0, c1, c2, c3, d0_a, d1_a, d2_a, d3_a);
        }
        if (tile_b + 8 < n_blocks) __syncthreads();
    }

    const int64_t n = static_cast<int64_t>(out_features);
    const float r0 = ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a, lane);
    if ((lane & 3) == 0 && row0 < out_features) {
        const int m = lane >> 2;
        if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_8_exact(c0, c1, c2, c3, d0_a, d1_a, d2_a, d3_a, lane);
        if ((lane & 3) == 0) {
            const int m = lane >> 2;
            if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row1] = ult::f32_to_bf16(r1);
        }
    }
}

__global__ __launch_bounds__(256, 2) void gemv_q4k_m8_ktiled_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[8];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * 16 + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int c       = lane & 3;
    const int sh0     = (c & 1) * 16;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0_a = 0.f, b1_a = 0.f, b2_a = 0.f, b3_a = 0.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0_a = 0.f, d1_a = 0.f, d2_a = 0.f, d3_a = 0.f;
    const BlockQ4_K* row0_w = (row0 < out_features) ? (weights + static_cast<int64_t>(row0) * n_blocks) : nullptr;
    const BlockQ4_K* row1_w = (row1 < out_features) ? (weights + static_cast<int64_t>(row1) * n_blocks) : nullptr;

    for (int tile_b = 0; tile_b < n_blocks; tile_b += 8) {
        const int rem_b = ((n_blocks - tile_b) > 8) ? 8 : (n_blocks - tile_b);
        ult::quant::stage_q8_batch_int4_swiz_tile_256<8>(
            activations, s_q8, n_q8, tile_b << 3, rem_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = tile_b + b_lane;
        if (b < n_blocks && row0_w != nullptr) {
            const int i0 = (b_lane << 3) + (2 * c + 0);
            const int i1 = i0 + 1;
            const bool has1 = (row1_w != nullptr);
            const BlockQ4_K* blk0 = row0_w + b;
            const float d0 = ult::f16_to_f32(__ldg(&blk0->d)), dm0 = ult::f16_to_f32(__ldg(&blk0->dmin));
            uint32_t d03_0 = 0u, m03_0 = 0u, d47_0 = 0u, m47_0 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk0->scales, d03_0, m03_0, d47_0, m47_0);
            const uint32_t dp0 = (c < 2) ? d03_0 : d47_0, mp0 = (c < 2) ? m03_0 : m47_0;
            const float sc00 = ult::quant::q4k_u8_to_f32_shift(dp0, sh0), sc01 = ult::quant::q4k_u8_to_f32_shift(dp0, (sh0 + 8));
            const float mn00 = ult::quant::q4k_u8_to_f32_shift(mp0, sh0), mn01 = ult::quant::q4k_u8_to_f32_shift(mp0, (sh0 + 8));
            const uint4 v00 = ult::quant::ldg_u4_exact(blk0->qs + c * 32);
            const uint4 v01 = ult::quant::ldg_u4_exact(blk0->qs + c * 32 + 16);

            float d1 = 0.f, dm1 = 0.f, sc10 = 0.f, sc11 = 0.f, mn10 = 0.f, mn11 = 0.f;
            uint4 v10 = make_uint4(0u, 0u, 0u, 0u), v11 = make_uint4(0u, 0u, 0u, 0u);
            if (has1) {
                const BlockQ4_K* blk1 = row1_w + b;
                d1 = ult::f16_to_f32(__ldg(&blk1->d)); dm1 = ult::f16_to_f32(__ldg(&blk1->dmin));
                uint32_t d03_1 = 0u, m03_1 = 0u, d47_1 = 0u, m47_1 = 0u;
                ult::quant::get_scales_mins_k4_branchless(blk1->scales, d03_1, m03_1, d47_1, m47_1);
                const uint32_t dp1 = (c < 2) ? d03_1 : d47_1, mp1 = (c < 2) ? m03_1 : m47_1;
                sc10 = ult::quant::q4k_u8_to_f32_shift(dp1, sh0); sc11 = ult::quant::q4k_u8_to_f32_shift(dp1, (sh0 + 8));
                mn10 = ult::quant::q4k_u8_to_f32_shift(mp1, sh0); mn11 = ult::quant::q4k_u8_to_f32_shift(mp1, (sh0 + 8));
                v10 = ult::quant::ldg_u4_exact(blk1->qs + c * 32);
                v11 = ult::quant::ldg_u4_exact(blk1->qs + c * 32 + 16);
            }
            auto eval_t = [&](int m, float& ra, float& rb) {
                int32_t dt0a = 0, dt1a = 0, dt0b = 0, dt1b = 0;
                uint4 xa = s_q8[m].load_q4(i0, 0);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v00.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0a);
                if (has1) {
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v10.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0b);
                }
                xa = s_q8[m].load_q4(i0, 1);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0a);
                dt0a = ult::quant::dp4a(static_cast<int32_t>(v01.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0a);
                if (has1) {
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0b);
                    dt0b = ult::quant::dp4a(static_cast<int32_t>(v11.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0b);
                }
                uint4 xb = s_q8[m].load_q4(i1, 0);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v00.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1a);
                if (has1) {
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v10.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1b);
                }
                xb = s_q8[m].load_q4(i1, 1);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1a);
                dt1a = ult::quant::dp4a(static_cast<int32_t>((v01.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1a);
                if (has1) {
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1b);
                    dt1b = ult::quant::dp4a(static_cast<int32_t>((v11.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1b);
                }
                const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                ra += fmaf(d0, fmaf(sc00 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0a), sc01 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1a)),
                           -dm0 * fmaf(mn00, sx0, mn01 * sx1));
                if (has1) {
                    rb += fmaf(d1, fmaf(sc10 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0b), sc11 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1b)),
                               -dm1 * fmaf(mn10, sx0, mn11 * sx1));
                }
            };
            eval_t(0, a0, c0);
            if (num_tokens > 1) eval_t(1, a1, c1);
            if (num_tokens > 2) eval_t(2, a2, c2);
            if (num_tokens > 3) eval_t(3, a3, c3);
            if (num_tokens > 4) eval_t(4, b0_a, d0_a);
            if (num_tokens > 5) eval_t(5, b1_a, d1_a);
            if (num_tokens > 6) eval_t(6, b2_a, d2_a);
            if (num_tokens > 7) eval_t(7, b3_a, d3_a);
        }
        if (tile_b + 8 < n_blocks) __syncthreads();
    }

    const int64_t n = static_cast<int64_t>(out_features);
    const float r0 = ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a, lane);
    if ((lane & 3) == 0 && row0 < out_features) {
        const int m = lane >> 2;
        if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_8_exact(c0, c1, c2, c3, d0_a, d1_a, d2_a, d3_a, lane);
        if ((lane & 3) == 0) {
            const int m = lane >> 2;
            if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row1] = ult::f32_to_bf16(r1);
        }
    }
}

/* Wave 10 (restored for Q6_K): 128-Thread 2-Rows/Warp (8 rows/CTA) K-Tiled M in [1..8] Q6_K_SoA GEMV. */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_soa_m8_ktiled_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    __shared__ SmemQ8Int4Swiz64 s_q8[8];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = static_cast<int>(blockIdx.x) * (kGemvWarpsPerCta * 2) + warp_id * 2;
    const int row1    = row0 + 1;
    const int n_q8    = n_blocks << 3;
    const int b_lane  = lane >> 2;
    const int n_half  = (lane >> 1) & 1;
    const int sub     = lane & 1;
    const int bo      = sub * 16;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0_a = 0.f, b1_a = 0.f, b2_a = 0.f, b3_a = 0.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0_a = 0.f, d1_a = 0.f, d2_a = 0.f, d3_a = 0.f;
    const int m0 = (num_tokens > 4) ? 4 : num_tokens;
    const int m1 = (num_tokens > 4) ? (num_tokens - 4) : 0;
    const uint8_t* row0_ptr = (row0 < out_features) ? (weights_soa + static_cast<size_t>(row0) * row_stride) : nullptr;
    const uint8_t* row1_ptr = (row1 < out_features) ? (weights_soa + static_cast<size_t>(row1) * row_stride) : nullptr;

    auto eval_row = [&](const uint8_t* rp, int b, int qb,
                        float& r0, float& r1, float& r2, float& r3,
                        float& s0, float& s1, float& s2, float& s3) {
        const uint8_t*  ql_row = rp;
        const uint8_t*  qh_row = rp + n_blocks * 128;
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(rp + n_blocks * 192);
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(rp + n_blocks * 208);
        const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n_half * 64 + bo);
        const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n_half * 64 + 32 + bo);
        const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64 + n_half * 32 + bo);
        int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
        ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n_half, sub, sc0, sc1, sc2, sc3);
        const float db = ult::f16_to_f32(__ldg(d_row + b));
        const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
        const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
        const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
        const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
        const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
        const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
        const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
        const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
        const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
        const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
        const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
        const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
        const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
        const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
        const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
        const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
        auto eval_t = [&](int m, float& acc) {
            uint4 x = s_q8[m].load_q4(qb + 0, sub);
            int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
            float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
            x = s_q8[m].load_q4(qb + 1, sub);
            d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
            x = s_q8[m].load_q4(qb + 2, sub);
            d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
            x = s_q8[m].load_q4(qb + 3, sub);
            d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
            d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
            d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
            d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
            ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
            acc = fmaf(db, ss, acc);
        };
        eval_t(0, r0);
        if (m0 > 1) eval_t(1, r1);
        if (m0 > 2) eval_t(2, r2);
        if (m0 > 3) eval_t(3, r3);
        if (m1 > 0) eval_t(4, s0);
        if (m1 > 1) eval_t(5, s1);
        if (m1 > 2) eval_t(6, s2);
        if (m1 > 3) eval_t(7, s3);
    };

    for (int tile_b = 0; tile_b < n_blocks; tile_b += 8) {
        const int rem_b = ((n_blocks - tile_b) > 8) ? 8 : (n_blocks - tile_b);
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, tile_b << 3, rem_b << 3, num_tokens, tid);
        __syncthreads();

        const int b = tile_b + b_lane;
        if (b < n_blocks) {
            const int qb = (b_lane << 3) + n_half * 4;
            if (row0_ptr != nullptr) eval_row(row0_ptr, b, qb, a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a);
            if (row1_ptr != nullptr) eval_row(row1_ptr, b, qb, c0, c1, c2, c3, d0_a, d1_a, d2_a, d3_a);
        }
        if (tile_b + 8 < n_blocks) __syncthreads();
    }

    const int64_t n = static_cast<int64_t>(out_features);
    const float r0 = ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0_a, b1_a, b2_a, b3_a, lane);
    if ((lane & 3) == 0 && row0 < out_features) {
        const int m = lane >> 2;
        if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row0] = ult::f32_to_bf16(r0);
    }
    if (row1 < out_features) {
        const float r1 = ult::warp_reduce_sum_8_exact(c0, c1, c2, c3, d0_a, d1_a, d2_a, d3_a, lane);
        if ((lane & 3) == 0) {
            const int m = lane >> 2;
            if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row1] = ult::f32_to_bf16(r1);
        }
    }
}

/* Wave 8: Persistent Single-Weight-Read M in [1..8] Q6_K_SoA GEMV (K <= 2048):
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[8] (10,240 B, 6 CTAs/SM default 64 KiB L1, LDS.64!)
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[8] (20,480 B, 4 CTAs/SM w/ carveout, hoisted w0..w15!) */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 6 : 4) void gemv_q6k_soa_m8_smem_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[8];
    const int tid     = static_cast<int>(threadIdx.x);
    const int n_q8    = n_blocks << 3;
    const int64_t n_out = static_cast<int64_t>(out_features);
    const int m0 = (num_tokens > 4) ? 4 : num_tokens;
    const int m1 = (num_tokens > 4) ? (num_tokens - 4) : 0;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(
            activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    if constexpr (SmallK) {
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b      = sl >> 2;
        const int n      = (sl >> 1) & 1;
        const int sub    = sl & 1;
        const int bo     = sub * 16;
        const int qb     = (b << 3) + n * 4;
        const int stride = static_cast<int>(gridDim.x) * 8;
        const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + bo);
        const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
        const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
        const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   row_step = static_cast<size_t>(stride) * row_stride;
        const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(static_cast<int>(blockIdx.x) * 8 + sub_id) * row_stride;
        for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride, row_ptr += row_step) {
            const int row = row_base + sub_id;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (row < out_features && b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(row_ptr + ql0_off);
                const uint4 ql1 = ult::quant::ldg_u4_exact(row_ptr + ql0_off + 32u);
                const uint4 qh  = ult::quant::ldg_u4_exact(row_ptr + qh_off);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), 0, 0, sub, sc0, sc1, sc2, sc3);
                const float db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off)));
                const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
                const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
                const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
                const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
                const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
                const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
                const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
                const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
                const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
                const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
                const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
                const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
                const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
                const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
                const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
                const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
                auto eval_t = [&](int m, float& acc) {
                    uint4 x = s_q8[m].load_q4(qb + 0, sub);
                    int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                    float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                    x = s_q8[m].load_q4(qb + 1, sub);
                    d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                    x = s_q8[m].load_q4(qb + 2, sub);
                    d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                    x = s_q8[m].load_q4(qb + 3, sub);
                    d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                    acc = db * ss;
                };
                eval_t(0, a0);
                if (m0 > 1) eval_t(1, a1);
                if (m0 > 2) eval_t(2, a2);
                if (m0 > 3) eval_t(3, a3);
                if (m1 > 0) eval_t(4, b0);
                if (m1 > 1) eval_t(5, b1);
                if (m1 > 2) eval_t(6, b2);
                if (m1 > 3) eval_t(7, b3);
            }
            const float r = ult::subwarp16_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, sl);
            if ((sl & 1) == 0 && row < out_features) {
                const int m = sl >> 1;
                if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int bid     = static_cast<int>(blockIdx.x);
        const int stride  = static_cast<int>(gridDim.x) * kGemvWarpsPerCta;
        const int b = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16, qb = (b << 3) + n * 4;
        const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + bo);
        const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
        const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
        const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
        const size_t   row_step = static_cast<size_t>(stride) * row_stride;
        const uint8_t* row_ptr  = weights_soa + static_cast<size_t>(bid * kGemvWarpsPerCta + warp_id) * row_stride;
        for (int row = bid * kGemvWarpsPerCta + warp_id; row < out_features; row += stride, row_ptr += row_step) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (b < n_blocks) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(row_ptr + ql0_off);
                const uint4 ql1 = ult::quant::ldg_u4_exact(row_ptr + ql0_off + 32u);
                const uint4 qh  = ult::quant::ldg_u4_exact(row_ptr + qh_off);
                int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
                ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(row_ptr + sc_off), 0, 0, sub, sc0, sc1, sc2, sc3);
                const float db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + d_off)));
                const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
                const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
                const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
                const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
                const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
                const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
                const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
                const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
                const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
                const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
                const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
                const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
                const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
                const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
                const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
                const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
                auto eval_t = [&](int m, float& acc) {
                    uint4 x = s_q8[m].load_q4(qb + 0, sub);
                    int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                    float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                    x = s_q8[m].load_q4(qb + 1, sub);
                    d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                    x = s_q8[m].load_q4(qb + 2, sub);
                    d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                    x = s_q8[m].load_q4(qb + 3, sub);
                    d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                    d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                    d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                    d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                    ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                    acc = db * ss;
                };
                eval_t(0, a0);
                if (m0 > 1) eval_t(1, a1);
                if (m0 > 2) eval_t(2, a2);
                if (m0 > 3) eval_t(3, a3);
                if (m1 > 0) eval_t(4, b0);
                if (m1 > 1) eval_t(5, b1);
                if (m1 > 2) eval_t(6, b2);
                if (m1 > 3) eval_t(7, b3);
            }
            const float r = ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, lane);
            if ((lane & 3) == 0) {
                const int m = lane >> 2;
                if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n_out + row] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* Wave 35: Warp-Independent Zero-Barrier Persistent s_a_qs-Staged TC-B Q4_K M=16 GEMV (K <= 2048).
 *   - SmallK == true  (K <= 1024): 128t, 4 warps, 32 rows/CTA, 23,040 B SMEM => 4 CTAs/SM (92,160 B <= 101,376 B).
 *   - SmallK == false (K <= 2048): 256t, 8 warps, 64 rows/CTA, 46,080 B SMEM => 2 CTAs/SM (92,160 B <= 101,376 B). */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 2)
void gemv_q4k_m16_tcb_warp_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    constexpr int kWarps   = SmallK ? 4 : 8;
    constexpr int kThreads = kWarps * 32;
    constexpr int kMaxQ8   = SmallK ? 32 : 64;
    __shared__ uint4 s_a_qs[kMaxQ8][32];
    __shared__ uint2 s_a_ds[kMaxQ8][8];
    __shared__ ult::quant::tcb::TcbQ4kWarpSmem s_w[kWarps];

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int bid        = static_cast<int>(blockIdx.x);
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_q8       = n_blocks << 3;

    ult::quant::tcb::stage_q8_m16_tcb_k32<kMaxQ8, kThreads>(
        activations, n_q8, num_tokens, tid, s_a_qs, s_a_ds);
    __syncthreads();

    const int c0_loc = tid_in_grp * 2;
    const int c1_loc = c0_loc + 1;
    ult::quant::tcb::TcbQ4kWarpSmem& sm = s_w[wid];
    const bool out_aligned4 = (((out_features & 1) == 0) && ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u));
    const int step = static_cast<int>(gridDim.x) * (kWarps * 8);

    const int n_start = SmallK ? ((bid * kWarps + wid) * 8) : ((wid * static_cast<int>(gridDim.x) + bid) * 8);
    for (int n_base = n_start; n_base < out_features; n_base += step) {
        const bool ok0 = (n_base + c0_loc < out_features);
        const bool ok1 = (n_base + c1_loc < out_features);

        auto eval_b = [&](int b, float (&dst)[4][4], bool is_first) {
            if (b >= n_blocks) {
                if (is_first) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dst[c][0] = 0.0f; dst[c][1] = 0.0f; dst[c][2] = 0.0f; dst[c][3] = 0.0f;
                    }
                }
                return;
            }
            ult::quant::tcb::load_q4k_tile8_warp<!SmallK>(sm, weights, out_features, n_blocks, n_base, b, lane);
            ult::quant::tcb::q4k_tile8_mma_4c_smem<kMaxQ8>(
                sm, s_a_qs, s_a_ds, b, out_features, n_base, group_id, tid_in_grp, lane, is_first, dst);
        };

        float acc0[4][4];
        if constexpr (SmallK) {
            float acc1[4][4];
            eval_b(0, acc0, true); eval_b(2, acc0, false);
            eval_b(1, acc1, true); eval_b(3, acc1, false);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
            }
        } else {
            float acc1[4][4], acc2[4][4];
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                if (s < 2)      eval_b((s == 0) ? 0 : 4, acc0, s == 0);
                else if (s < 4) eval_b((s == 2) ? 2 : 6, acc1, s == 2);
                else if (s < 6) eval_b((s == 4) ? 1 : 5, acc1, s == 4);
                else            eval_b((s == 6) ? 3 : 7, acc2, s == 6);
                if (s == 3) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc1[c][k] += acc2[c][k];
                    acc0[c][k] += acc1[c][k];
                }
            }
        }

        const int m0 = group_id;
        const int m1 = group_id + 8;
        auto store_tok = [&](int m, float a, float b) {
            if (m >= num_tokens) return;
            uint16_t* row_p = out_bf16 + static_cast<size_t>(m) * out_features + n_base + c0_loc;
            if (ok1 && out_aligned4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                *reinterpret_cast<uint32_t*>(row_p) = ult::ptx::cvt_rn_bf16x2_f32(a, b);
#else
                row_p[0] = ult::f32_to_bf16(a);
                row_p[1] = ult::f32_to_bf16(b);
#endif
            } else {
                if (ok0) row_p[0] = ult::f32_to_bf16(a);
                if (ok1) row_p[1] = ult::f32_to_bf16(b);
            }
        };
        store_tok(m0, (acc0[0][0] + acc0[2][0]) + (acc0[1][0] + acc0[3][0]),
                      (acc0[0][1] + acc0[2][1]) + (acc0[1][1] + acc0[3][1]));
        store_tok(m1, (acc0[0][2] + acc0[2][2]) + (acc0[1][2] + acc0[3][2]),
                      (acc0[0][3] + acc0[2][3]) + (acc0[1][3] + acc0[3][3]));
    }
}

/* =========================================================================
 * Wave 13: Bit-Exact M in [1..16] Q4_K / Q6_K_SoA GEMV Kernels (1x weight read!)
 *   - SmallK (K <= 1024): 128t (8 sub-warps), SmemQ8Int4Swiz32[16] (20,480 B, 4 CTAs/SM in 100K)
 *   - K <= 2048:          256t (8 warps), SmemQ8Int4Swiz64[16] (40,960 B, 2 CTAs/SM in 100K)
 *   - K > 2048 K-tiled:   256t (8 warps, 1 row/warp), tile_b += 8 (EXACT B=1 FP32 lane order!)
 * ========================================================================= */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? kGemvThreads : 256, SmallK ? 4 : 2) void gemv_q4k_m16_smem_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[16];
    const int tid  = static_cast<int>(threadIdx.x);
    const int n_q8 = n_blocks << 3;
    const int64_t n = static_cast<int64_t>(out_features);
    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<16, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile_256<16>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    const int sub_id = SmallK ? (tid >> 4) : (tid >> 5);
    const int sl     = SmallK ? (tid & 15) : (tid & 31);
    const int b_lane = sl >> 2;
    const int c      = sl & 3;
    const int sh0    = (c & 1) * 16;
    const int stride = static_cast<int>(gridDim.x) * 8;
    for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride) {
        const int row = row_base + sub_id;
        float d = 0.f, dmin = 0.f, sc0 = 0.f, sc1 = 0.f, mn0 = 0.f, mn1 = 0.f;
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        int32_t q0l_x = 0, q0l_y = 0, q0l_z = 0, q0l_w = 0;
        int32_t q1l_x = 0, q1l_y = 0, q1l_z = 0, q1l_w = 0;
        int32_t q0h_x = 0, q0h_y = 0, q0h_z = 0, q0h_w = 0;
        int32_t q1h_x = 0, q1h_y = 0, q1h_z = 0, q1h_w = 0;
        const bool valid = (row < out_features && b_lane < n_blocks);
        if (valid) {
            const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            if constexpr (SmallK) {
                ult::quant::q4k_load_header_u4(blk, d, dmin, d03, m03, d47, m47);
                v0 = ult::quant::ldg_u4_exact(blk->qs + c * 32);
                v1 = ult::quant::ldg_u4_exact(blk->qs + c * 32 + 16);
            } else {
                ult::quant::q4k_load_header_u4_cs(blk, d, dmin, d03, m03, d47, m47);
                v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
                v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
            }
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            /* Hoist nibble masks once across all 16 tokens (zero LOP3/SHF in inner loop). */
            q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu);
            q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu);
            q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu);
            q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu);
            q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu);
            q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu);
            q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu);
            q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu);
            q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
            q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
            q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
            q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
            q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
            q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
            q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
            q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
        }
        const int i0 = (b_lane << 3) + (2 * c + 0);
        const int i1 = i0 + 1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (valid) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int m = p * 8 + j;
                    if (m < num_tokens) {
                        uint4 xa = s_q8[m].load_q4(i0, 0);
                        int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                        dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                        dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                        dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                        xa = s_q8[m].load_q4(i0, 1);
                        dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                        dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                        dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                        dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                        uint4 xb = s_q8[m].load_q4(i1, 0);
                        int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                        dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                        dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                        dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                        xb = s_q8[m].load_q4(i1, 1);
                        dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                        dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                        dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                        dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                        const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                                 sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                        const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                        a[j] = fmaf(d, sum_d, -dmin * sum_m);
                    }
                }
            }
            if constexpr (SmallK) {
                const float r = ult::subwarp16_reduce_sum_8_exact(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], sl);
                if ((sl & 1) == 0 && row < out_features) {
                    const int m = p * 8 + (sl >> 1);
                    if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row] = ult::f32_to_bf16(r);
                }
            } else {
                const float r = ult::warp_reduce_sum_8_exact(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], sl);
                if ((sl & 3) == 0 && row < out_features) {
                    const int m = p * 8 + (sl >> 2);
                    if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n + row] = ult::f32_to_bf16(r);
                }
            }
        }
    }
}

template <bool SmallK>
__global__ __launch_bounds__(SmallK ? kGemvThreads : 256, SmallK ? 4 : 2) void gemv_q6k_soa_m16_smem_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[16];
    const int tid  = static_cast<int>(threadIdx.x);
    const int n_q8 = n_blocks << 3;
    const int64_t n_out = static_cast<int64_t>(out_features);
    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<16, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile_256<16>(activations, s_q8, n_q8, 0, n_q8, num_tokens, tid);
    }
    __syncthreads();

    const int sub_id = SmallK ? (tid >> 4) : (tid >> 5);
    const int sl     = SmallK ? (tid & 15) : (tid & 31);
    const int b      = sl >> 2;
    const int n      = (sl >> 1) & 1;
    const int sub    = sl & 1;
    const int bo     = sub * 16;
    const int qb     = (b << 3) + n * 4;
    const int stride = static_cast<int>(gridDim.x) * 8;
    const uint32_t ql0_off  = static_cast<uint32_t>(b * 128 + n * 64 + bo);
    const uint32_t qh_off   = static_cast<uint32_t>(n_blocks * 128 + b * 64 + n * 32 + bo);
    const uint32_t sc_off   = static_cast<uint32_t>(n_blocks * 192 + b * 16 + n * 8);
    const uint32_t d_off    = static_cast<uint32_t>(n_blocks * 208 + b * 2);
    const size_t   row_step = static_cast<size_t>(stride) * row_stride;
    const uint8_t* rp       = weights_soa + static_cast<size_t>(static_cast<int>(blockIdx.x) * 8 + sub_id) * row_stride;
    for (int row_base = static_cast<int>(blockIdx.x) * 8; row_base < out_features; row_base += stride, rp += row_step) {
        const int row = row_base + sub_id;
        const bool valid = (row < out_features && b < n_blocks);
        uint4 ql0 = make_uint4(0u, 0u, 0u, 0u), ql1 = make_uint4(0u, 0u, 0u, 0u), qh = make_uint4(0u, 0u, 0u, 0u);
        int32_t sc[4] = {0, 0, 0, 0};
        float db = 0.f;
        if (valid) {
            ql0 = ult::quant::ldg_u4_exact(rp + ql0_off);
            ql1 = ult::quant::ldg_u4_exact(rp + ql0_off + 32u);
            qh  = ult::quant::ldg_u4_exact(rp + qh_off);
            ult::quant::q6k_soa_load_sc4_u2_shared(reinterpret_cast<const int8_t*>(rp + sc_off), 0, 0, sub, sc[0], sc[1], sc[2], sc[3]);
            db = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rp + d_off)));
        }
        /* 1x Q6_K unpack across all 16 tokens (g-outer). */
        float ss[16] = {0.f};
        if (valid) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int32_t w0, w1, w2, w3;
                q6k_unpack_qb_group(ql0, ql1, qh, g, w0, w1, w2, w3);
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m < num_tokens) {
                        const uint4 x = s_q8[m].load_q4(qb + g, sub);
                        int32_t d = ult::quant::dp4a(w0, static_cast<int32_t>(x.x), 0);
                        d = ult::quant::dp4a(w1, static_cast<int32_t>(x.y), d);
                        d = ult::quant::dp4a(w2, static_cast<int32_t>(x.z), d);
                        d = ult::quant::dp4a(w3, static_cast<int32_t>(x.w), d);
                        const float dx = s_q8[m].load_d(qb + g);
                        ss[m] = (g == 0) ? (dx * static_cast<float>(sc[0] * d))
                                         : fmaf(dx, static_cast<float>(sc[g] * d), ss[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float* sp = ss + p * 8;
            if constexpr (SmallK) {
                const float r = ult::subwarp16_reduce_sum_8_exact(
                    db * sp[0], db * sp[1], db * sp[2], db * sp[3],
                    db * sp[4], db * sp[5], db * sp[6], db * sp[7], sl);
                if ((sl & 1) == 0 && row < out_features) {
                    const int m = p * 8 + (sl >> 1);
                    if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n_out + row] = ult::f32_to_bf16(r);
                }
            } else {
                const float r = ult::warp_reduce_sum_8_exact(
                    db * sp[0], db * sp[1], db * sp[2], db * sp[3],
                    db * sp[4], db * sp[5], db * sp[6], db * sp[7], sl);
                if ((sl & 3) == 0 && row < out_features) {
                    const int m = p * 8 + (sl >> 2);
                    if (m < num_tokens) out_bf16[static_cast<int64_t>(m) * n_out + row] = ult::f32_to_bf16(r);
                }
            }
        }
    }
}

/* =========================================================================
 * Wave 16 v2: b-Outer Coalesced ldg_u4_cs + XOR-Swizzled Warp-Private SMEM
 *   - 1x coalesced 128-byte LDG.E.128.CS per superblock (zero header reloads!)
 *   - 0 B sm_a, activations 100% L1-pinned, NO 100 KiB SMEM carveout!
 *   - 2 barriers TOTAL per 8-row tile, exact B=1 warp-first then c reduction!
 * ========================================================================= */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 3)
void gemv_q4k_tcb_m16_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    constexpr int kWarps = SmallK ? 4 : 8;
    __shared__ union {
        ult::quant::tcb::TcbQ4kWarpSmem w[kWarps];
        float                           s_red[kWarps][4][16][8];
    } u;

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_base     = static_cast<int>(blockIdx.x) * 8;
    const int n_q8       = n_blocks << 3;

    float acc[4][4] = {{0.f}};
    for (int b = wid; b < n_blocks; b += kWarps) {
        ult::quant::tcb::load_q4k_tile8_warp(u.w[wid], weights, out_features, n_blocks, n_base, b, lane);
        ult::quant::tcb::q4k_tile8_mma_4c(
            u.w[wid], activations, n_q8, b, num_tokens, out_features, n_base,
            group_id, tid_in_grp, (b == wid), acc);
    }
    __syncthreads();
    ult::quant::tcb::store_warp_tile8_4c(u.s_red[wid], acc, group_id, tid_in_grp);
    __syncthreads();
    if (tid < 128) {
        const int m   = tid >> 3;
        const int n   = tid & 7;
        const int row = n_base + n;
        if (m < num_tokens && row < out_features) {
            out_bf16[static_cast<int64_t>(m) * out_features + row] =
                ult::f32_to_bf16(ult::quant::tcb::reduce_wc_exact_tile8<kWarps>(u.s_red, m, n));
        }
    }
}

template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 3)
void gemv_q6k_soa_tcb_m16_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    constexpr int kWarps = SmallK ? 4 : 8;
    __shared__ union {
        ult::quant::tcb::TcbQ6kWarpSmem w[kWarps];
        float                           s_red[kWarps][4][16][8];
    } u;

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_base     = static_cast<int>(blockIdx.x) * 8;
    const int n_q8       = n_blocks << 3;

    float acc[4][4] = {{0.f}};
    for (int b = wid; b < n_blocks; b += kWarps) {
        ult::quant::tcb::load_q6k_tile8_warp(u.w[wid], weights_soa, row_stride, out_features, n_blocks, n_base, b, lane);
        ult::quant::tcb::q6k_tile8_mma_4c(
            u.w[wid], activations, n_q8, b, num_tokens, out_features, n_base,
            group_id, tid_in_grp, (b == wid), acc);
    }
    __syncthreads();
    ult::quant::tcb::store_warp_tile8_4c(u.s_red[wid], acc, group_id, tid_in_grp);
    __syncthreads();
    if (tid < 128) {
        const int m   = tid >> 3;
        const int n   = tid & 7;
        const int row = n_base + n;
        if (m < num_tokens && row < out_features) {
            out_bf16[static_cast<int64_t>(m) * out_features + row] =
                ult::f32_to_bf16(ult::quant::tcb::reduce_wc_exact_tile8<kWarps>(u.s_red, m, n));
        }
    }
}

} /* namespace ult::quant::detail */

extern "C" {

ULT_API ult_status_t ult_quant_gemv_q4k_m8(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (!weights || !activations || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 8) return ULT_ERR_INVALID_ARG;
    if (num_tokens <= 4) {
        return ult_quant_gemv_q4k_m4(weights, activations, out_bf16, out_features, in_features, num_tokens, stream);
    }
    const int n_blocks = in_features >> 8;
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int persist_cap = sms * 6;
        const int grid_x = (grid_x8 < persist_cap) ? static_cast<int>(grid_x8) : persist_cap;
        gemv_q4k_m8_smem_kernel<true><<<static_cast<unsigned int>(grid_x), kGemvThreads, 0, cs>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        return cuda_err_to_ult_status(cudaGetLastError());
    }
    if (n_blocks <= 8) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int persist_cap = sms * 4;
        const int grid_x = (grid_x64 < persist_cap) ? static_cast<int>(grid_x64) : persist_cap;
        enable_max_smem_carveout_once<1>(gemv_q4k_m8_smem_kernel<false>);
        gemv_q4k_m8_smem_kernel<false><<<static_cast<unsigned int>(grid_x), kGemvThreads, 0, cs>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        return cuda_err_to_ult_status(cudaGetLastError());
    }
    if (out_features >= 2048) {
        const int64_t grid_x16 = (static_cast<int64_t>(out_features) + 15) / 16;
        if (grid_x16 <= 0 || grid_x16 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_m8_ktiled_kernel<<<static_cast<unsigned int>(grid_x16), 256u, 0, cs>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    } else {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + (kGemvWarpsPerCta * 2) - 1) / (kGemvWarpsPerCta * 2);
        if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        enable_max_smem_carveout_once<2>(gemv_q4k_m8_ktiled_128t_kernel);
        gemv_q4k_m8_ktiled_128t_kernel<<<static_cast<unsigned int>(grid_x8), kGemvThreads, 0, cs>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    }
    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m8(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (!weights_soa || !activations || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 8) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    if (num_tokens <= 4) {
        return ult_quant_gemv_q6k_soa_m4(weights_soa, activations, out_bf16, out_features, in_features, num_tokens, stream);
    }
    const int n_blocks = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_blocks <= 4) {
        const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
        if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int persist_cap = sms * 6;
        const int grid_x = (grid_x8 < persist_cap) ? static_cast<int>(grid_x8) : persist_cap;
        gemv_q6k_soa_m8_smem_kernel<true><<<static_cast<unsigned int>(grid_x), kGemvThreads, 0, cs>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        return cuda_err_to_ult_status(cudaGetLastError());
    }
    if (n_blocks <= 8) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int persist_cap = sms * 4;
        const int grid_x = (grid_x64 < persist_cap) ? static_cast<int>(grid_x64) : persist_cap;
        enable_max_smem_carveout_once<3>(gemv_q6k_soa_m8_smem_kernel<false>);
        gemv_q6k_soa_m8_smem_kernel<false><<<static_cast<unsigned int>(grid_x), kGemvThreads, 0, cs>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        return cuda_err_to_ult_status(cudaGetLastError());
    }
    const int64_t grid_x8 = (static_cast<int64_t>(out_features) + (kGemvWarpsPerCta * 2) - 1) / (kGemvWarpsPerCta * 2);
    if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    enable_max_smem_carveout_once<4>(gemv_q6k_soa_m8_ktiled_kernel);
    gemv_q6k_soa_m8_ktiled_kernel<<<static_cast<unsigned int>(grid_x8), kGemvThreads, 0, cs>>>(
        weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q4k_m16(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (!weights || !activations || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 16) return ULT_ERR_INVALID_ARG;
    if (num_tokens <= 8) {
        return ult_quant_gemv_q4k_m8(weights, activations, out_bf16, out_features, in_features, num_tokens, stream);
    }
    const int n_blocks = in_features >> 8;
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
    if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    if (n_blocks <= 4) {
        if (out_features > 1024) {
            const int cap = sms * 4;
            const int raw_gx = static_cast<int>((grid_x8 + 3) / 4);
            const int gx = (raw_gx < cap) ? raw_gx : cap;
            enable_max_smem_carveout_once<33>(gemv_q4k_m16_tcb_warp_kernel<true>);
            gemv_q4k_m16_tcb_warp_kernel<true><<<static_cast<unsigned int>(gx), 128u, 0, cs>>>(
                weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        } else {
            const int cap = sms * 4;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<20>(gemv_q4k_m16_smem_kernel<true>);
            gemv_q4k_m16_smem_kernel<true><<<static_cast<unsigned int>(gx), kGemvThreads, 0, cs>>>(
                weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        }
    } else if (n_blocks <= 8) {
        if (out_features >= 1024) {
            const int cap = sms * 2;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<34>(gemv_q4k_m16_tcb_warp_kernel<false>);
            gemv_q4k_m16_tcb_warp_kernel<false><<<static_cast<unsigned int>(gx), 256u, 0, cs>>>(
                weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        } else {
            const int cap = sms * 2;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<21>(gemv_q4k_m16_smem_kernel<false>);
            gemv_q4k_m16_smem_kernel<false><<<static_cast<unsigned int>(gx), 256u, 0, cs>>>(
                weights, activations, out_bf16, out_features, n_blocks, num_tokens);
        }
    } else {
        gemv_q4k_tcb_m16_kernel<false><<<static_cast<unsigned int>(grid_x8), 256u, 0, cs>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    }
    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m16(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (!weights_soa || !activations || !out_bf16) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 16) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    if (num_tokens <= 8) {
        return ult_quant_gemv_q6k_soa_m8(weights_soa, activations, out_bf16, out_features, in_features, num_tokens, stream);
    }
    const int n_blocks = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int sms = gpu_sm_count_for_device();
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t grid_x8 = (static_cast<int64_t>(out_features) + 7) / 8;
    if (grid_x8 <= 0 || grid_x8 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    if (n_blocks <= 4) {
        if (out_features >= 1024) {
            const int cap = sms * 3;
            const int raw_gx = static_cast<int>((grid_x8 + 7) / 8);
            const int gx = (raw_gx < cap) ? raw_gx : cap;
            enable_max_smem_carveout_once<28>(gemv_q6k_soa_m16_tcb_warp_kernel<true>);
            gemv_q6k_soa_m16_tcb_warp_kernel<true><<<static_cast<unsigned int>(gx), 256u, 0, cs>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        } else {
            const int cap = sms * 4;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<23>(gemv_q6k_soa_m16_smem_kernel<true>);
            gemv_q6k_soa_m16_smem_kernel<true><<<static_cast<unsigned int>(gx), kGemvThreads, 0, cs>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        }
    } else if (n_blocks <= 8) {
        if (out_features >= 1024) {
            const int cap = sms * 2;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<29>(gemv_q6k_soa_m16_tcb_warp_kernel<false>);
            gemv_q6k_soa_m16_tcb_warp_kernel<false><<<static_cast<unsigned int>(gx), 256u, 0, cs>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        } else {
            const int cap = sms * 2;
            const int gx = (grid_x8 < cap) ? static_cast<int>(grid_x8) : cap;
            enable_max_smem_carveout_once<24>(gemv_q6k_soa_m16_smem_kernel<false>);
            gemv_q6k_soa_m16_smem_kernel<false><<<static_cast<unsigned int>(gx), 256u, 0, cs>>>(
                weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
        }
    } else {
        gemv_q6k_soa_tcb_m16_kernel<false><<<static_cast<unsigned int>(grid_x8), 256u, 0, cs>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    }
    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_batch(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    float*           part_val,
    int32_t*         part_idx,
    int32_t*         out_toks,
    int              vocab_size,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (!weights_soa || !activations || !part_val || !part_idx || !out_toks) return ULT_ERR_INVALID_ARG;
    if (vocab_size <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 16) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    const int n_blocks = in_features >> 8;
    if (n_blocks > 8) return ULT_ERR_UNSUPPORTED;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const int n_ctas = lm_head_batch_ctas_for_device();
    if (n_blocks <= 4) {
        if (num_tokens <= 4) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<true, 4><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas);
        } else if (num_tokens <= 8) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<true, 8><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas);
        } else {
            const int sms = gpu_sm_count_for_device();
            const int n_ctas16 = (sms * 3 <= 128) ? (sms * 3) : 128;
            enable_max_smem_carveout_once<30>(gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<true, 16>);
            gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<true, 16><<<n_ctas16, 256u, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas16);
            argmax_batch_stage2_kernel<<<num_tokens, 32, 0, cuda_stream>>>(part_val, part_idx, out_toks, n_ctas16);
            return cuda_err_to_ult_status(cudaGetLastError());
        }
    } else {
        if (num_tokens <= 4) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<false, 4><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas);
        } else if (num_tokens <= 8) {
            const int sms = gpu_sm_count_for_device();
            const int n_ctas8 = (sms * 3 <= 128) ? (sms * 3) : 128;
            gemv_q6k_soa_argmax_batch_stage1_kernel<false, 8><<<n_ctas8, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas8);
            argmax_batch_stage2_kernel<<<num_tokens, 32, 0, cuda_stream>>>(part_val, part_idx, out_toks, n_ctas8);
            return cuda_err_to_ult_status(cudaGetLastError());
        } else {
            const int sms = gpu_sm_count_for_device();
            const int n_ctas16 = (sms * 2 <= 128) ? (sms * 2) : 128;
            enable_max_smem_carveout_once<32>(gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<false, 16>);
            gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<false, 16><<<n_ctas16, 256u, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas16);
            argmax_batch_stage2_kernel<<<num_tokens, 32, 0, cuda_stream>>>(part_val, part_idx, out_toks, n_ctas16);
            return cuda_err_to_ult_status(cudaGetLastError());
        }
    }
    argmax_batch_stage2_kernel<<<num_tokens, 32, 0, cuda_stream>>>(part_val, part_idx, out_toks, n_ctas);
    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_batch_fused(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    float*           part_val,
    int32_t*         part_idx,
    int32_t*         out_toks,
    int              vocab_size,
    int              in_features,
    int              num_tokens,
    uint32_t*        d_lm_done,
    void*            stream
) {
    if (!d_lm_done) {
        return ult_quant_gemv_q6k_soa_argmax_batch(
            weights_soa, activations, part_val, part_idx, out_toks,
            vocab_size, in_features, num_tokens, stream);
    }
    if (!weights_soa || !activations || !part_val || !part_idx || !out_toks) return ULT_ERR_INVALID_ARG;
    if (vocab_size <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 16) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;
    const int n_blocks = in_features >> 8;
    if (n_blocks > 8) return ULT_ERR_UNSUPPORTED;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const int sms = gpu_sm_count_for_device();
    const int n_ctas = lm_head_batch_ctas_for_device();
    if (n_blocks <= 4) {
        if (num_tokens <= 4) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<true, 4, true><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas,
                d_lm_done, out_toks);
        } else if (num_tokens <= 8) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<true, 8, true><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas,
                d_lm_done, out_toks);
        } else {
            const int n_ctas16 = (sms * 3 <= 128) ? (sms * 3) : 128;
            enable_max_smem_carveout_once<35>(gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<true, 16, true>);
            gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<true, 16, true><<<n_ctas16, 256u, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas16,
                d_lm_done, out_toks);
        }
    } else {
        if (num_tokens <= 4) {
            gemv_q6k_soa_argmax_batch_stage1_kernel<false, 4, true><<<n_ctas, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas,
                d_lm_done, out_toks);
        } else if (num_tokens <= 8) {
            const int n_ctas8 = (sms * 3 <= 128) ? (sms * 3) : 128;
            gemv_q6k_soa_argmax_batch_stage1_kernel<false, 8, true><<<n_ctas8, kArgmaxThreads, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas8,
                d_lm_done, out_toks);
        } else {
            const int n_ctas16 = (sms * 2 <= 128) ? (sms * 2) : 128;
            enable_max_smem_carveout_once<36>(gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<false, 16, true>);
            gemv_q6k_soa_argmax_tcb_warp_stage1_kernel<false, 16, true><<<n_ctas16, 256u, 0, cuda_stream>>>(
                weights_soa, activations, part_val, part_idx, vocab_size, n_blocks, row_stride, num_tokens, n_ctas16,
                d_lm_done, out_toks);
        }
    }
    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
