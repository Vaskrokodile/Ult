#ifndef ULT_QUANT_GGML_VECDOTQ_CUH
#define ULT_QUANT_GGML_VECDOTQ_CUH

#include <cstddef>
#include <cstdint>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"
#include "ult/ult_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Q4_K and W2_G128 are declared in ult/ult_c_api.h; declare additional Phase 2 quant GEMVs here. */

ULT_API ult_status_t ult_quant_gemv_q5k(
    const BlockQ5_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
);

ULT_API ult_status_t ult_quant_gemv_q6k(
    const BlockQ6_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
);

ULT_API ult_status_t ult_quant_gemv_iq2_s(
    const BlockIQ2_S* weights,
    const BlockQ8_1*  activations,
    const uint64_t*   iq2s_grid,
    uint16_t*         out_bf16,
    int               out_features,
    int               in_features,
    void*             stream
);

/* Fused W2_G128 v3 Gate + Up + exact IEEE SwiGLU GEMV (reads BlockQ8_1_Pre once). */
ULT_API ult_status_t ult_quant_gemv_w2_g128_swiglu(
    const BlockW2_G128* w_gate,
    const BlockW2_G128* w_up,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
);

/* Multi-token (M in [1..4]) Q4_K GEMV reading each BlockQ4_K weight once across M tokens.
 *   activations [num_tokens, in_features / 32] BlockQ8_1
 *   out_bf16    [num_tokens, out_features]     BF16
 */
ULT_API ult_status_t ult_quant_gemv_q4k_m4(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

/* Planar 16B-aligned Q6_K_SoA layout helpers (proven in Formal.QuantVecdotEquiv):
 * Per row of nb = in_features/256 super-blocks:
 *   ql[128*nb] @ 0 | qh[64*nb] @ 128*nb | scales[16*nb] @ 192*nb | d_f16[nb] @ 208*nb
 *   row_stride = (210*nb + 15) & ~15  (always 16B aligned, < 1% overhead).
 */
ULT_API size_t ult_quant_q6k_soa_row_stride(int in_features);

ULT_API ult_status_t ult_quant_repack_q6k_to_soa(
    const BlockQ6_K* src,
    uint8_t*         dst_soa,
    int              out_features,
    int              in_features
);

ULT_API ult_status_t ult_quant_gemv_q6k_soa(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
);

/* Multi-token (M in [1..4]) Q6_K_SoA GEMV reading each planar row once across M tokens.
 *   activations [num_tokens, in_features / 32] BlockQ8_1
 *   out_bf16    [num_tokens, out_features]     BF16
 */
ULT_API ult_status_t ult_quant_gemv_q6k_soa_m4(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

/* Returns the dynamic SM-aligned CTA count used by LM-head argmax Stage 1 (<= kMaxLmHeadBlocks=256). */
ULT_API int ult_quant_lm_head_ctas(void);

/* Fused Q6_K_SoA LM-Head + Stage-1 Argmax (dynamic SM-aligned CTAs -> partial max/idx pairs).
 * Writes out_bf16[row] when out_bf16 != nullptr; eliminates separate argmax stage-1 launch
 * and 256 KiB HBM re-read on greedy decode.
 * IMPORTANT: part_val and part_idx MUST have length >= ult_quant_lm_head_ctas() (up to 256).
 */
ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_stage1(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    float*           part_val,
    int32_t*         part_idx,
    int              vocab_size,
    int              in_features,
    void*            stream
);

/* Wave 37B: Single-launch fused Q6_K_SoA LM-Head + Argmax Stage 1 & Atomic-Last-CTA Stage 2.
 * d_lm_done MUST be zero-initialized once and is self-reset to 0u by the last CTA. */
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
);

/* Multi-token (M in [1..8]) Q4_K / Q6_K_SoA GEMV reading each weight row once (2-tile register-safe). */
ULT_API ult_status_t ult_quant_gemv_q4k_m8(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m8(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

/* Multi-token (M in [1..16]) Q4_K / Q6_K_SoA GEMV reading each weight row once (2-pass register-safe). */
ULT_API ult_status_t ult_quant_gemv_q4k_m16(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m16(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

/* Fused Multi-Token (M in [1..16]) Q6_K_SoA LM-Head + Argmax (ZERO HBM logits write!).
 * Reads the entire LM-head weight table ONCE across all M tokens and writes out_toks[0..M-1].
 * Requires part_val / part_idx workspace of size >= M * 128. */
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
);

/* Wave 46B: Atomic-last-CTA fused Stage 2 for M in [9..16] (eliminates Stage 2 launch + sync).
 * Falls back cleanly to ult_quant_gemv_q6k_soa_argmax_batch when d_lm_done == nullptr or num_tokens <= 8. */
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
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__CUDACC__)

namespace ult {
namespace quant {

/* =========================================================================
 * Alignment-safe read-only global load helpers for packed GGUF blocks
 * ========================================================================= */

__device__ __forceinline__ uint32_t load_u32_a4(const uint8_t* ptr) {
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
}

/* Safe 32-bit load for 2-byte aligned GGUF blocks (BlockQ6_K=210B, BlockIQ2_S=82B). */
__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    const uint32_t lo = static_cast<uint32_t>(__ldg(p16 + 0));
    const uint32_t hi = static_cast<uint32_t>(__ldg(p16 + 1));
    return lo | (hi << 16);
}

/* Safe 128-bit load: uses ld.global.nc.v4.u32 when 16B-aligned, else 4x coalesced 32-bit loads. */
__device__ __forceinline__ uint4 load_u4_a4(const uint8_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return ult::ptx::ldg_u4(ptr);
#else
        return *reinterpret_cast<const uint4*>(ptr);
#endif
    }
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
    return make_uint4(
        __ldg(p32 + 0),
        __ldg(p32 + 1),
        __ldg(p32 + 2),
        __ldg(p32 + 3)
    );
}

/* Unconditional 128-bit read-only global load for Lean-proven 16B-aligned pointers (zero branch). */
__device__ __forceinline__ uint4 ldg_u4_exact(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::ldg_u4(ptr);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

/* Wave 18: Unconditional 128-bit streaming read-only load (ld.global.cs.nc.v4.u32) to prevent
 * L2 thrashing on large one-shot B=1 weight tables (3-110 MB) while keeping activations hot. */
__device__ __forceinline__ uint4 ldg_u4_cs_exact(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::ldg_u4_cs(ptr);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ int32_t dp4a(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::dp4a_s32(a, b, c);
#else
    return __dp4a(a, b, c);
#endif
}

/* =========================================================================
 * 1. Branchless Q4_K / Q5_K 6-bit scale & min unpack (Strata / vecdotq.cuh)
 *    Packs 8 scales into (d03, d47) and 8 mins into (m03, m47) with 0 branches.
 * ========================================================================= */
__device__ __forceinline__ void get_scales_mins_k4_branchless(
    const uint8_t* __restrict__ sc,
    uint32_t& d03,
    uint32_t& m03,
    uint32_t& d47,
    uint32_t& m47
) {
    const uint32_t s0 = load_u32_a4(sc + 0);
    const uint32_t s1 = load_u32_a4(sc + 4);
    const uint32_t s2 = load_u32_a4(sc + 8);
    d03 = s0 & 0x3F3F3F3Fu;
    m03 = s1 & 0x3F3F3F3Fu;
    d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

/* Wave 12: 1x 128-bit LDG.E.128.CONSTANT replacing 5 scalar/32-bit loads for BlockQ4_K header
 * ({d:2, dmin:2, scales[12]} = 16 B; BlockQ4_K is 144 B = 16B-aligned). */
__device__ __forceinline__ void q4k_load_header_u4(
    const BlockQ4_K* __restrict__ blk,
    float& d, float& dmin,
    uint32_t& d03, uint32_t& m03, uint32_t& d47, uint32_t& m47
) {
    const uint4 hdr = ldg_u4_exact(blk);
    d    = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    dmin = ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    d03 = s0 & 0x3F3F3F3Fu;
    m03 = s1 & 0x3F3F3F3Fu;
    d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

/* Wave 18: Streaming LDG.128.CS variant of q4k_load_header_u4 (identical unpack & bit-exact math). */
__device__ __forceinline__ void q4k_load_header_u4_cs(
    const BlockQ4_K* __restrict__ blk,
    float& d, float& dmin,
    uint32_t& d03, uint32_t& m03, uint32_t& d47, uint32_t& m47
) {
    const uint4 hdr = ldg_u4_cs_exact(blk);
    d    = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    dmin = ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    d03 = s0 & 0x3F3F3F3Fu;
    m03 = s1 & 0x3F3F3F3Fu;
    d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

/* Wave 12: 8B-aligned uint2 scale load for Q6_K_SoA (proven in q6k_soa_sc_u2_align8). */
__device__ __forceinline__ void q6k_soa_load_sc4_u2_shared(
    const int8_t* __restrict__ sc_row,
    int b, int n_half, int sub,
    int32_t& s0, int32_t& s1, int32_t& s2, int32_t& s3
) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(sc_row + b * 16 + n_half * 8));
    if (sub == 0) {
        s0 = static_cast<int32_t>(static_cast<int8_t>(u.x & 0xFFu));
        s1 = static_cast<int32_t>(static_cast<int8_t>((u.x >> 16) & 0xFFu));
        s2 = static_cast<int32_t>(static_cast<int8_t>(u.y & 0xFFu));
        s3 = static_cast<int32_t>(static_cast<int8_t>((u.y >> 16) & 0xFFu));
    } else {
        s0 = static_cast<int32_t>(static_cast<int8_t>((u.x >> 8) & 0xFFu));
        s1 = static_cast<int32_t>(static_cast<int8_t>((u.x >> 24) & 0xFFu));
        s2 = static_cast<int32_t>(static_cast<int8_t>((u.y >> 8) & 0xFFu));
        s3 = static_cast<int32_t>(static_cast<int8_t>((u.y >> 24) & 0xFFu));
    }
}

/* Wave 53A: Shared 0-ULP exact IEEE-754 magic conversions for Q4_K / Q5_K / W2_G128.
 * - u8 in [0..255]: 0x4B000000 (2^23 = 8,388,608.0f) via byte_perm replaces XU I2F.
 * - single-block dot |x| <= 2^22 (Q4_K <= 61,440, Q5_K <= 126,976, W2_G128 <= 12,288):
 *   0x4B400000 (1.5 * 2^23 = 12,582,912.0f) replaces XU I2F. NEVER use on Q6_K sc0*d0! */
__device__ __forceinline__ float q4k_u8_to_f32_shift(uint32_t pack, int shift_bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__byte_perm(pack, 0x4B000000u, 0x7650u + static_cast<uint32_t>(shift_bits >> 3))) - 8388608.0f;
#else
    return static_cast<float>((pack >> shift_bits) & 0xFFu);
#endif
}

__device__ __forceinline__ float q4k_i32_to_f32_magic(int32_t x) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(x)) - 12582912.0f;
}

/* =========================================================================
 * 2. Q4_K x Q8_1 exact block dot product (256 weights = 8 x BlockQ8_1)
 * ========================================================================= */
__device__ __forceinline__ float vecdot_q4_k_q8_1(
    const BlockQ4_K* __restrict__ blk,
    const BlockQ8_1* __restrict__ x_q8
) {
    const float d    = ult::f16_to_f32(__ldg(&blk->d));
    const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

    float sum_d = 0.0f;
    float sum_m = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t d_pack = (c < 2) ? d03 : d47;
        const uint32_t m_pack = (c < 2) ? m03 : m47;
        const int shift0 = (c & 1) * 16;
        const int shift1 = shift0 + 8;

        const float sc0 = q4k_u8_to_f32_shift(d_pack, shift0);
        const float sc1 = q4k_u8_to_f32_shift(d_pack, shift1);
        const float mn0 = q4k_u8_to_f32_shift(m_pack, shift0);
        const float mn1 = q4k_u8_to_f32_shift(m_pack, shift1);

        const BlockQ8_1* bq0 = x_q8 + (2 * c + 0);
        const BlockQ8_1* bq1 = x_q8 + (2 * c + 1);
        const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
        const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
        const uint8_t* qs_ptr = blk->qs + c * 32;

        int32_t dot0 = 0;
        int32_t dot1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t v = load_u32_a4(qs_ptr + k * 4);
            const int32_t q_lo = static_cast<int32_t>(v & 0x0F0F0F0Fu);
            const int32_t q_hi = static_cast<int32_t>((v >> 4) & 0x0F0F0F0Fu);
            /* Use coherent regular loads for x_q8 (safe if mutated inside a persistent kernel). */
            dot0 = dp4a(q_lo, x0_u32[k], dot0);
            dot1 = dp4a(q_hi, x1_u32[k], dot1);
        }

        const float dx0 = ult::f16_to_f32(bq0->d_f16);
        const float sx0 = ult::f16_to_f32(bq0->s_f16);
        const float dx1 = ult::f16_to_f32(bq1->d_f16);
        const float sx1 = ult::f16_to_f32(bq1->s_f16);

        sum_d = fmaf(sc0 * dx0, q4k_i32_to_f32_magic(dot0), sum_d);
        sum_d = fmaf(sc1 * dx1, q4k_i32_to_f32_magic(dot1), sum_d);
        sum_m = fmaf(mn0, sx0, sum_m);
        sum_m = fmaf(mn1, sx1, sum_m);
    }

    return fmaf(d, sum_d, -dmin * sum_m);
}

/* =========================================================================
 * 3. Q5_K x Q8_1 exact block dot product (256 weights = 8 x BlockQ8_1)
 * ========================================================================= */
__device__ __forceinline__ float vecdot_q5_k_q8_1(
    const BlockQ5_K* __restrict__ blk,
    const BlockQ8_1* __restrict__ x_q8
) {
    const float d    = ult::f16_to_f32(__ldg(&blk->d));
    const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

    float sum_d = 0.0f;
    float sum_m = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t d_pack = (c < 2) ? d03 : d47;
        const uint32_t m_pack = (c < 2) ? m03 : m47;
        const int shift0 = (c & 1) * 16;
        const int shift1 = shift0 + 8;

        const float sc0 = q4k_u8_to_f32_shift(d_pack, shift0);
        const float sc1 = q4k_u8_to_f32_shift(d_pack, shift1);
        const float mn0 = q4k_u8_to_f32_shift(m_pack, shift0);
        const float mn1 = q4k_u8_to_f32_shift(m_pack, shift1);

        const BlockQ8_1* bq0 = x_q8 + (2 * c + 0);
        const BlockQ8_1* bq1 = x_q8 + (2 * c + 1);
        const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
        const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
        const uint8_t* qs_ptr = blk->qs + c * 32;
        const int h_shift0 = 2 * c;
        const int h_shift1 = 2 * c + 1;

        int32_t dot0 = 0;
        int32_t dot1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t v  = load_u32_a4(qs_ptr + k * 4);
            const uint32_t qh = load_u32_a4(blk->qh + k * 4);
            const uint32_t h0 = ((qh >> h_shift0) & 0x01010101u) << 4;
            const uint32_t h1 = ((qh >> h_shift1) & 0x01010101u) << 4;
            const int32_t q_lo = static_cast<int32_t>((v & 0x0F0F0F0Fu) | h0);
            const int32_t q_hi = static_cast<int32_t>(((v >> 4) & 0x0F0F0F0Fu) | h1);
            dot0 = dp4a(q_lo, __ldg(x0_u32 + k), dot0);
            dot1 = dp4a(q_hi, __ldg(x1_u32 + k), dot1);
        }

        const float dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16));
        const float sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        const float dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16));
        const float sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));

        sum_d = fmaf(sc0 * dx0, q4k_i32_to_f32_magic(dot0), sum_d);
        sum_d = fmaf(sc1 * dx1, q4k_i32_to_f32_magic(dot1), sum_d);
        sum_m = fmaf(mn0, sx0, sum_m);
        sum_m = fmaf(mn1, sx1, sum_m);
    }

    return fmaf(d, sum_d, -dmin * sum_m);
}

/* =========================================================================
 * 4. Q6_K x Q8_1 exact block dot product (256 weights = 8 x BlockQ8_1)
 *    Uses zero-carry ((w + 0x60606060u) ^ 0x80808080u) to convert [0..63]
 *    into signed [-32..+31] across 4 lanes in 2 ALU ops + __dp4a.
 * ========================================================================= */
__device__ __forceinline__ int32_t q6_sub32_i8x4(uint32_t w) {
    /* Exact 2-insn (IADD3 + LOP3) zero-carry signed subtract for bytes in [0..63]:
     * b + 0x60 in [0x60..0x9F] (no cross-lane carry); XOR 0x80 maps [0..31]->[-32..-1], [32..63]->[0..31]. */
    return static_cast<int32_t>((w + 0x60606060u) ^ 0x80808080u);
}

/* Wave 33/34: Disjoint IADD3 + shift fold for Q6_K_SoA unpack (0-ULP identical to q6_sub32_i8x4). */
template <int Pair, bool HighNib>
__device__ __forceinline__ uint32_t q6_unpack_iadd3_sub32_i8x4(uint32_t ql, uint32_t qh) {
    const uint32_t ql_m = HighNib ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
    uint32_t qh_m;
    if constexpr (!HighNib && Pair == 0)      qh_m = (qh << 4) & 0x30303030u;
    else if constexpr (!HighNib && Pair == 1) qh_m = (qh << 2) & 0x30303030u;
    else if constexpr (HighNib && Pair == 0)  qh_m = qh & 0x30303030u;
    else                                      qh_m = (qh >> 2) & 0x30303030u;
    return (ql_m + qh_m + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ float vecdot_q6_k_q8_1(
    const BlockQ6_K* __restrict__ blk,
    const BlockQ8_1* __restrict__ x_q8
) {
    const float d = ult::f16_to_f32(__ldg(&blk->d));
    float sum = 0.0f;

#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql_base = blk->ql + n * 64;
        const uint8_t* qh_base = blk->qh + n * 32;
        const int8_t*  sc_base = blk->scales + n * 8;
        const BlockQ8_1* bq = x_q8 + n * 4;

        const float dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
        const float dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
        const float dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
        const float dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));

        const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq[0].qs);
        const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq[1].qs);
        const int32_t* x2_u32 = reinterpret_cast<const int32_t*>(bq[2].qs);
        const int32_t* x3_u32 = reinterpret_cast<const int32_t*>(bq[3].qs);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int byte_off = sub * 16;
            const int x_off = sub * 4;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
            int32_t dot2 = 0;
            int32_t dot3 = 0;

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql0 = load_u32_a2(ql_base + byte_off + k * 4);
                const uint32_t ql1 = load_u32_a2(ql_base + 32 + byte_off + k * 4);
                const uint32_t qh0 = load_u32_a2(qh_base + byte_off + k * 4);

                const uint32_t w0 = (ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
                const uint32_t w1 = (ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
                const uint32_t w2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
                const uint32_t w3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);

                dot0 = dp4a(q6_sub32_i8x4(w0), __ldg(x0_u32 + x_off + k), dot0);
                dot1 = dp4a(q6_sub32_i8x4(w1), __ldg(x1_u32 + x_off + k), dot1);
                dot2 = dp4a(q6_sub32_i8x4(w2), __ldg(x2_u32 + x_off + k), dot2);
                dot3 = dp4a(q6_sub32_i8x4(w3), __ldg(x3_u32 + x_off + k), dot3);
            }

            const int32_t sc0 = static_cast<int32_t>(__ldg(sc_base + 0 + sub));
            const int32_t sc1 = static_cast<int32_t>(__ldg(sc_base + 2 + sub));
            const int32_t sc2 = static_cast<int32_t>(__ldg(sc_base + 4 + sub));
            const int32_t sc3 = static_cast<int32_t>(__ldg(sc_base + 6 + sub));

            sum = fmaf(dx0, static_cast<float>(sc0 * dot0), sum);
            sum = fmaf(dx1, static_cast<float>(sc1 * dot1), sum);
            sum = fmaf(dx2, static_cast<float>(sc2 * dot2), sum);
            sum = fmaf(dx3, static_cast<float>(sc3 * dot3), sum);
        }
    }

    return d * sum;
}

/* =========================================================================
 * 5. IQ2_S x Q8_1 exact block dot product (256 weights = 8 x BlockQ8_1)
 *    Uses __vcmpne4 + __vsub4 branchless sign negation + pure-int32 scale fold
 *    (sumi0 * (2*ls0 + 1) + sumi1 * (2*ls1 + 1)) * (0.125f * d * dx).
 * ========================================================================= */
__device__ __forceinline__ int32_t apply_signs_i8x4(uint32_t g, uint32_t sign4) {
    const uint32_t sb_bytes = ((sign4 & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t mask = __vcmpne4(sb_bytes, 0u);
    return static_cast<int32_t>(__vsub4(g ^ mask, mask));
}

__device__ __forceinline__ float vecdot_iq2_s_q8_1(
    const BlockIQ2_S* __restrict__ blk,
    const BlockQ8_1* __restrict__  x_q8,
    const uint64_t* __restrict__   iq2s_grid
) {
    const float d_eff = ult::f16_to_f32(__ldg(&blk->d)) * 0.125f;
    float sum = 0.0f;

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qs32  = load_u32_a2(blk->qs + 4 * ib);
        const uint32_t sgn32 = load_u32_a2(blk->qs + 32 + 4 * ib);
        const uint32_t qh_b  = static_cast<uint32_t>(__ldg(blk->qh + ib));
        const uint32_t sc_b  = static_cast<uint32_t>(__ldg(blk->scales + ib));

        const int32_t ls0 = 2 * static_cast<int32_t>(sc_b & 0xFu) + 1;
        const int32_t ls1 = 2 * static_cast<int32_t>(sc_b >> 4) + 1;

        const BlockQ8_1* bq = x_q8 + ib;
        const int32_t* x_u32 = reinterpret_cast<const int32_t*>(bq->qs);
        const float dx = ult::f16_to_f32(__ldg(&bq->d_f16));

        int32_t sumi0 = 0;
        int32_t sumi1 = 0;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
            const uint64_t g64 = __ldg(iq2s_grid + idx);
            const uint32_t g_lo = static_cast<uint32_t>(g64 & 0xFFFFFFFFull);
            const uint32_t g_hi = static_cast<uint32_t>(g64 >> 32);
            const uint32_t sb_l = (sgn32 >> (8 * l)) & 0xFFu;

            const int32_t w0 = apply_signs_i8x4(g_lo, sb_l & 0xFu);
            const int32_t w1 = apply_signs_i8x4(g_hi, sb_l >> 4);

            if (l < 2) {
                sumi0 = dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi0);
                sumi0 = dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi0);
            } else {
                sumi1 = dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi1);
                sumi1 = dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi1);
            }
        }

        const int32_t folded = sumi0 * ls0 + sumi1 * ls1;
        sum = fmaf(dx * d_eff, static_cast<float>(folded), sum);
    }

    return sum;
}

/* =========================================================================
 * 6. W2_G128 v3 exact block dot product with pre-scaled SMEM BlockQ8_1_Pre
 *    BlockW2_G128 holds 128 2-bit weights (2 x 64 planar uint4) + (d_f16, m_f16).
 *    Dequant: w = d * (2 * q - 3) + m, where q in {0, 1, 2, 3}.
 *    With BlockQ8_1_Pre (d2 = 2*d_x, neg_s3 = -3*s_x):
 *      sum_{g64} w*x = d * (d2_0*dot0 + d2_1*dot1 + neg_s3_0 + neg_s3_1)
 *                    + m * (-(1/3) * (neg_s3_0 + neg_s3_1)).
 * ========================================================================= */
__device__ __forceinline__ float vecdot_w2_g64_pre(
    uint4                v,
    float                dw,
    float                mw,
    const BlockQ8_1_Pre& bq0,
    const BlockQ8_1_Pre& bq1
) {
    const int32_t* x0 = reinterpret_cast<const int32_t*>(bq0.qs);
    const int32_t* x1 = reinterpret_cast<const int32_t*>(bq1.qs);

    int32_t dot0 = 0;
    dot0 = dp4a(static_cast<int32_t>(v.x & 0x03030303u), x0[0], dot0);
    dot0 = dp4a(static_cast<int32_t>(v.y & 0x03030303u), x0[1], dot0);
    dot0 = dp4a(static_cast<int32_t>(v.z & 0x03030303u), x0[2], dot0);
    dot0 = dp4a(static_cast<int32_t>(v.w & 0x03030303u), x0[3], dot0);
    dot0 = dp4a(static_cast<int32_t>((v.x >> 2) & 0x03030303u), x0[4], dot0);
    dot0 = dp4a(static_cast<int32_t>((v.y >> 2) & 0x03030303u), x0[5], dot0);
    dot0 = dp4a(static_cast<int32_t>((v.z >> 2) & 0x03030303u), x0[6], dot0);
    dot0 = dp4a(static_cast<int32_t>((v.w >> 2) & 0x03030303u), x0[7], dot0);

    int32_t dot1 = 0;
    dot1 = dp4a(static_cast<int32_t>((v.x >> 4) & 0x03030303u), x1[0], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.y >> 4) & 0x03030303u), x1[1], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.z >> 4) & 0x03030303u), x1[2], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.w >> 4) & 0x03030303u), x1[3], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.x >> 6) & 0x03030303u), x1[4], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.y >> 6) & 0x03030303u), x1[5], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.z >> 6) & 0x03030303u), x1[6], dot1);
    dot1 = dp4a(static_cast<int32_t>((v.w >> 6) & 0x03030303u), x1[7], dot1);

    const float neg_s3_pair = bq0.neg_s3 + bq1.neg_s3;
    float res = dw * fmaf(bq0.d2, q4k_i32_to_f32_magic(dot0),
                          fmaf(bq1.d2, q4k_i32_to_f32_magic(dot1), neg_s3_pair));
    if (mw != 0.0f) {
        res = fmaf(mw, -neg_s3_pair * (1.0f / 3.0f), res);
    }
    return res;
}

__device__ __forceinline__ float vecdot_w2_g128_pre(
    const BlockW2_G128* __restrict__ blk,
    const BlockQ8_1_Pre* __restrict__ s_x4
) {
    const float dw = ult::f16_to_f32(__ldg(&blk->d_f16));
    const float mw = ult::f16_to_f32(__ldg(&blk->m_f16));
    const uint4 v0 = load_u4_a4(blk->qs + 0);
    const uint4 v1 = load_u4_a4(blk->qs + 16);
    return vecdot_w2_g64_pre(v0, dw, mw, s_x4[0], s_x4[1]) +
           vecdot_w2_g64_pre(v1, dw, mw, s_x4[2], s_x4[3]);
}

/* =========================================================================
 * Vectorized zero-conflict bijective SMEM layout for 64-block Q8_1 chunks
 * (exact 2,560 B/chunk = 40 B/blk, 0 padding bytes, 640 words/chunk = 0 mod 32).
 * (^ 5) involution on qs_hi gives 1x conflict-free LDS.128 / LDS.64 across:
 *   Q4_K (K=1024 and K>=2048) and Q6_K_SoA (K=1024 LDS.64 and K>=2048 LDS.128)!
 * ========================================================================= */
__device__ __forceinline__ int swiz_ds_64(int q) {
    return ((q & 1) << 5) | ((q >> 1) & 31);
}

struct alignas(16) SmemQ8Int4Swiz64 {
    uint4 qs_lo[64]; /* xi = 0..3 at swiz_ds_64(q)     */
    uint4 qs_hi[64]; /* xi = 4..7 at swiz_ds_64(q) ^ 5 */
    float d[64];     /* at swiz_ds_64(q)               */
    float s[64];     /* at swiz_ds_64(q)               */

    __device__ __forceinline__ uint4 load_q4(int q, int half) const {
        const int idx = swiz_ds_64(q);
        const uint4* base = half ? qs_hi : qs_lo;
        return base[half ? (idx ^ 5) : idx];
    }
    __device__ __forceinline__ uint2 load_q2(int q, int half, int hi8) const {
        const int idx = swiz_ds_64(q);
        const uint4* base = half ? qs_hi : qs_lo;
        const uint2* p = reinterpret_cast<const uint2*>(base + (half ? (idx ^ 5) : idx));
        return p[hi8];
    }
    __device__ __forceinline__ float load_d(int q) const { return d[swiz_ds_64(q)]; }
    __device__ __forceinline__ float load_s(int q) const { return s[swiz_ds_64(q)]; }
};

/* Alignment-safe 32-bit __ldg loaders for BlockQ8_1::qs (sizeof(BlockQ8_1)=36 -> 4B-aligned only!). */
__device__ __forceinline__ uint4 ldg_q8_half4(const BlockQ8_1* bq, int half) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(bq->qs) + (half << 2);
    return make_uint4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}
__device__ __forceinline__ uint2 ldg_q8_qtr2(const BlockQ8_1* bq, int sub, int hi8) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(bq->qs) + (sub << 2) + (hi8 << 1);
    return make_uint2(__ldg(p + 0), __ldg(p + 1));
}

/* Alignment-safe global loads (BlockQ8_1 is 36 B -> qs is 4B-aligned, NOT 16B-aligned) + STS.128! */
template <int NumChunks, int Threads = 128>
__device__ __forceinline__ void stage_q8_1_int4_swiz_chunks(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64              (&dst)[NumChunks],
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += Threads) {
        const int ch = i >> 6;
        const int q  = i & 63;
        const int idx = swiz_ds_64(q);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src[i].qs);
        dst[ch].qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
        dst[ch].qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        dst[ch].d[idx] = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst[ch].s[idx] = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

/* Wave 7: Batched tile staging into SmemQ8Int4Swiz64[MaxM] (tile_q8 <= 64, alignment-safe 32-bit __ldg + STS.128!). */
template <int MaxM, int Threads = 128>
__device__ __forceinline__ void stage_q8_batch_int4_swiz_tile(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64              dst[MaxM],
    int                           n_q8,
    int                           q8_off,
    int                           tile_q8,
    int                           M,
    int                           tid
) {
    const int total = M * tile_q8;
    for (int i = tid; i < total; i += Threads) {
        const int m = i / tile_q8;
        const int q = i - m * tile_q8;
        const BlockQ8_1& blk = src[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + q8_off + q];
        const int idx = swiz_ds_64(q);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        dst[m].qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
        dst[m].qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        dst[m].d[idx] = ult::f16_to_f32(__ldg(&blk.d_f16));
        dst[m].s[idx] = ult::f16_to_f32(__ldg(&blk.s_f16));
    }
}

/* Wave 11/13: Zero-division 256-thread stager for SmemQ8Int4Swiz64[MaxM] (tile_q8 <= 64).
 * Maps g = tid >> 6 (0..3), q = tid & 63 (0..63); unrolls m = bm + g for bm = 0, 4, ..., MaxM-1. */
template <int MaxM>
__device__ __forceinline__ void stage_q8_batch_int4_swiz_tile_256(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64              dst[MaxM],
    int                           n_q8,
    int                           q8_off,
    int                           tile_q8,
    int                           M,
    int                           tid
) {
    const int g = tid >> 6;
    const int q = tid & 63;
    if (q < tile_q8) {
        const int idx = swiz_ds_64(q);
#pragma unroll
        for (int bm = 0; bm < MaxM; bm += 4) {
            const int m = bm + g;
            if (m < M) {
                const BlockQ8_1& blk = src[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + q8_off + q];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst[m].qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
                dst[m].qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
                dst[m].d[idx] = ult::f16_to_f32(__ldg(&blk.d_f16));
                dst[m].s[idx] = ult::f16_to_f32(__ldg(&blk.s_f16));
            }
        }
    }
}

/* =========================================================================
 * Wave 8: Compact vectorized zero-conflict bijective SMEM layout for 32-block
 * Q8_1 chunks (K <= 1024; exact 1,280 B/chunk = 320 words = 0 mod 32).
 * (^ 5) involution on qs_hi gives 1x conflict-free LDS.128 (Q4_K quarter-warp)
 * and LDS.64 (Q6_K_SoA half-warp), fitting 6-8 CTAs/SM in default 64 KiB SMEM
 * WITH FULL 64 KiB Ampere L1 data cache preserved!
 * ========================================================================= */
__device__ __forceinline__ int swiz_ds_32(int q) {
    return ((q & 1) << 4) | ((q >> 1) & 15);
}

struct alignas(16) SmemQ8Int4Swiz32 {
    uint4 qs_lo[32]; /* xi = 0..3 at swiz_ds_32(q)     */
    uint4 qs_hi[32]; /* xi = 4..7 at swiz_ds_32(q) ^ 5 */
    float d[32];     /* at swiz_ds_32(q)               */
    float s[32];     /* at swiz_ds_32(q)               */

    __device__ __forceinline__ uint4 load_q4(int q, int half) const {
        const int idx = swiz_ds_32(q);
        const uint4* base = half ? qs_hi : qs_lo;
        return base[half ? (idx ^ 5) : idx];
    }
    __device__ __forceinline__ uint2 load_q2(int q, int half, int hi8) const {
        const int idx = swiz_ds_32(q);
        const uint4* base = half ? qs_hi : qs_lo;
        const uint2* p = reinterpret_cast<const uint2*>(base + (half ? (idx ^ 5) : idx));
        return p[hi8];
    }
    __device__ __forceinline__ float load_d(int q) const { return d[swiz_ds_32(q)]; }
    __device__ __forceinline__ float load_s(int q) const { return s[swiz_ds_32(q)]; }
};

/* Wave 8: Batched tile staging into SmemQ8Int4Swiz32[MaxM] (tile_q8 <= 32, alignment-safe 32-bit __ldg + STS.128!). */
template <int MaxM, int Threads = 128>
__device__ __forceinline__ void stage_q8_batch_int4_swiz32_tile(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz32              dst[MaxM],
    int                           n_q8,
    int                           q8_off,
    int                           tile_q8,
    int                           M,
    int                           tid
) {
    const int total = M * tile_q8;
    for (int i = tid; i < total; i += Threads) {
        const int m = i / tile_q8;
        const int q = i - m * tile_q8;
        const BlockQ8_1& blk = src[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + q8_off + q];
        const int idx = swiz_ds_32(q);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        dst[m].qs_lo[idx]     = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
        dst[m].qs_hi[idx ^ 5] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        dst[m].d[idx] = ult::f16_to_f32(__ldg(&blk.d_f16));
        dst[m].s[idx] = ult::f16_to_f32(__ldg(&blk.s_f16));
    }
}

} /* namespace quant */
} /* namespace ult */

#endif /* defined(__CUDACC__) */

#endif /* ULT_QUANT_GGML_VECDOTQ_CUH */
