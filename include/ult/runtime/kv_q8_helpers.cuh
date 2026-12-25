#ifndef ULT_RUNTIME_KV_Q8_HELPERS_CUH
#define ULT_RUNTIME_KV_Q8_HELPERS_CUH

#include <cstdint>
#include <string>

#if defined(__CUDACC__)
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/q8_1.cuh"
#include <cuda_fp16.h>
#endif

namespace ult::runtime {

enum class KvCacheType : int {
    F16  = 0,
    Q8_0 = 1,
};

inline bool parse_kv_cache_type(const std::string& s, KvCacheType& out) {
    if (s == "f16") {
        out = KvCacheType::F16;
        return true;
    }
    if (s == "q8_0" || s == "q8") {
        out = KvCacheType::Q8_0;
        return true;
    }
    return false;
}

inline const char* kv_cache_type_name(KvCacheType t) {
    return (t == KvCacheType::Q8_0) ? "q8_0" : "f16";
}

#if defined(__CUDACC__)
namespace ops {

/* Wave 24: Warp-wide max(|x|) via Ampere redux.sync.max.u32 (0-ULP bit-exact for finite inputs). */
__device__ __forceinline__ float kv_q8_warp_max_abs(float v) {
    const float vf = ult::finite_or_zero(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(ult::ptx::redux_sync_max_u32(__float_as_uint(vf) & 0x7FFFFFFFu));
#else
    return ult::warp_reduce_max(fabsf(vf));
#endif
}

/* Wave 24: Round-up FP16 scale with 2^-14 normal floor (prevents 1e-8f underflow -> 0.0f in FP16).
 * Guarantees stored FP16 scale == quantization scale and |x * out_inv| <= 127.0f (zero clipping). */
__device__ __forceinline__ uint16_t kv_q8_quant_scale(float amax, float& out_inv) {
    if (!(amax > 0.0f)) {
        out_inv = 0.0f;
        return 0u;
    }
    const __half h = __float2half_ru(fmaxf(amax * (1.0f / 127.0f), 6.103515625e-5f));
    const float sc_rt = __half2float(h);
    out_inv = (sc_rt > 0.0f) ? (1.0f / sc_rt) : 0.0f;
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ int8_t kv_q8_pack_i8(float x, float inv_s) {
    return static_cast<int8_t>(ult::quant::clamp_q8(ult::finite_or_zero(x) * inv_s));
}

/* Wave 25: Constants for log2-space Q8_0 attention and FP16/FP32 magic conversions. */
inline constexpr float kKvQ8Log2e = 1.4426950408889634074f;
inline constexpr float kKvQ8Ln2   = 0.6931471805599453094f;

__device__ __forceinline__ float kv_q8_fast_ex2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::ex2_approx_ftz_f32(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ int32_t kv_q8_dp4a_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::dp4a_s32(a, b, c);
#else
    int32_t acc = c;
    acc += static_cast<int32_t>(static_cast<int8_t>(a & 0xFF)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFF));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8) & 0xFF));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16) & 0xFF));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24) & 0xFF));
    return acc;
#endif
}

__device__ __forceinline__ int32_t kv_q8_warp_reduce_sum_s32(int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::redux_sync_add_s32(v);
#else
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

__device__ __forceinline__ int32_t kv_q8_subwarp16_reduce_sum_s32(int32_t v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float kv_q8_subwarp16_max_abs(float v) {
    float a = fabsf(ult::finite_or_zero(v));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    return a;
}

/* Wave 25: Zero-I2F magic int32 -> float32 conversion.
 * 0x4B400000 = 12,582,912.0f (1.5 * 2^23). Exact 0-ULP for all |s| <= 2^22 (4,194,303),
 * and max |Q_i8 . K_i8| for HD<=128 is 128 * 127 * 128 = 2,080,768 < 2^22. */
__device__ __forceinline__ float kv_q8_i32_dot_to_f32(int32_t s) {
    constexpr float kMagicBias = 12582912.0f;
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(s)) - kMagicBias;
}

/* Extract 4 signed int8_t values from a packed uint32_t without multiplying by scale. */
__device__ __forceinline__ float4 kv_q8_unpack_f4_raw(uint32_t u) {
    return make_float4(
        static_cast<float>(static_cast<int8_t>( u        & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >>  8) & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu))
    );
}

/* Wave 25: Zero-I2F FP16-magic (0x6400) scaled int8x4 -> float4 unpack.
 * Flipping sign bit (u ^ 0x80808080) maps b in [-128,127] -> [0,255]; placing byte into
 * FP16 0x6400|byte gives exact value 1024 + (b + 128) = 1152 + b (11-bit exact).
 * With FP16 scale sc (11-bit exact), both (1152+b)*sc (<=22 bits) and -1152*sc (<=15 bits)
 * are exact in IEEE 754 FP32 (24 bits), so fmaf(h2f(0x6400|u), sc, -1152*sc) is 0-ULP
 * bit-exact to float(b)*sc for ALL b in [-128,127] and ALL finite FP16 sc, with 0 I2F. */
__device__ __forceinline__ float4 kv_q8_unpack_f4_scaled(uint32_t u, uint16_t sc_u16) {
    const float sc   = ult::f16_to_f32(sc_u16);
    const float bias = -1152.0f * sc;
    const uint32_t u_off = u ^ 0x80808080u;
    const uint32_t h01_bits = __byte_perm(u_off, 0x64006400u, 0x5150u);
    const uint32_t h23_bits = __byte_perm(u_off, 0x64006400u, 0x5352u);
    const __half2 h01 = *reinterpret_cast<const __half2*>(&h01_bits);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&h23_bits);
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(
        fmaf(f01.x, sc, bias),
        fmaf(f01.y, sc, bias),
        fmaf(f23.x, sc, bias),
        fmaf(f23.y, sc, bias)
    );
}

/* Wave 25: Zero-I2F FP16-magic (0x6400) unpack of 8 signed int8_t (uint2) * raw FP16 scale
 * into 4 packed half2 values (uint4) for FlashAttn TC. Uses __hsub2 + __hmul2 (0 I2F, 0 F2FP). */
__device__ __forceinline__ uint4 kv_q8_unpack_h2x4(uint32_t u0, uint32_t u1, uint16_t sc_u16) {
    const uint32_t h1152_bits = 0x64806480u; /* (1152.0h, 1152.0h) */
    const __half2 h1152 = *reinterpret_cast<const __half2*>(&h1152_bits);
    const __half sc_h = *reinterpret_cast<const __half*>(&sc_u16);
    const __half2 sc_h2 = __halves2half2(sc_h, sc_h);
    const uint32_t u0_off = u0 ^ 0x80808080u;
    const uint32_t u1_off = u1 ^ 0x80808080u;
    const uint32_t p0_bits = __byte_perm(u0_off, 0x64006400u, 0x5150u);
    const uint32_t p1_bits = __byte_perm(u0_off, 0x64006400u, 0x5352u);
    const uint32_t p2_bits = __byte_perm(u1_off, 0x64006400u, 0x5150u);
    const uint32_t p3_bits = __byte_perm(u1_off, 0x64006400u, 0x5352u);
    const __half2 o0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p0_bits), h1152), sc_h2);
    const __half2 o1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p1_bits), h1152), sc_h2);
    const __half2 o2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p2_bits), h1152), sc_h2);
    const __half2 o3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p3_bits), h1152), sc_h2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0),
        *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2),
        *reinterpret_cast<const uint32_t*>(&o3)
    );
}

/* Wave 49B: Unpack 16 signed int8_t (uint4) * raw FP16 scale into two uint4 (8 half2),
 * computing h1152 and sc_h2 ONCE per 16-byte chunk instead of twice. */
__device__ __forceinline__ void kv_q8_unpack_h2x8(
    uint4    r,
    uint16_t sc_u16,
    uint4&   out0,
    uint4&   out1
) {
    const uint32_t h1152_bits = 0x64806480u;
    const __half2 h1152 = *reinterpret_cast<const __half2*>(&h1152_bits);
    const __half sc_h = *reinterpret_cast<const __half*>(&sc_u16);
    const __half2 sc_h2 = __halves2half2(sc_h, sc_h);
    const uint32_t x_off = r.x ^ 0x80808080u;
    const uint32_t y_off = r.y ^ 0x80808080u;
    const uint32_t z_off = r.z ^ 0x80808080u;
    const uint32_t w_off = r.w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(x_off, 0x64006400u, 0x5150u);
    const uint32_t p1 = __byte_perm(x_off, 0x64006400u, 0x5352u);
    const uint32_t p2 = __byte_perm(y_off, 0x64006400u, 0x5150u);
    const uint32_t p3 = __byte_perm(y_off, 0x64006400u, 0x5352u);
    const uint32_t p4 = __byte_perm(z_off, 0x64006400u, 0x5150u);
    const uint32_t p5 = __byte_perm(z_off, 0x64006400u, 0x5352u);
    const uint32_t p6 = __byte_perm(w_off, 0x64006400u, 0x5150u);
    const uint32_t p7 = __byte_perm(w_off, 0x64006400u, 0x5352u);
    const __half2 o0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p0), h1152), sc_h2);
    const __half2 o1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p1), h1152), sc_h2);
    const __half2 o2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p2), h1152), sc_h2);
    const __half2 o3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p3), h1152), sc_h2);
    const __half2 o4 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p4), h1152), sc_h2);
    const __half2 o5 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p5), h1152), sc_h2);
    const __half2 o6 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p6), h1152), sc_h2);
    const __half2 o7 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p7), h1152), sc_h2);
    out0 = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0),
        *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2),
        *reinterpret_cast<const uint32_t*>(&o3));
    out1 = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o4),
        *reinterpret_cast<const uint32_t*>(&o5),
        *reinterpret_cast<const uint32_t*>(&o6),
        *reinterpret_cast<const uint32_t*>(&o7));
}

/* Wave 25: Per-head INT8 Q quantization in prologue with log2-folded FP32 scale.
 * HD==128 uses 32-lane warp (redux.sync.max.u32); HD==64 uses 16-lane sub-warp. */
template <int HD, bool UseLdg = true>
__device__ __forceinline__ void kv_q8_quantize_q_head_subwarp(
    const uint16_t* q_row_bf16,
    float           attn_scale,
    int             lane_grp,
    uint32_t*       out_q_i8_u32,
    float*          out_q_sc_log2
) {
    static_assert(HD == 64 || HD == 128, "kv_q8_quantize_q_head_subwarp supports HD in {64, 128}");
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_row_bf16 != nullptr) {
        const uint2* qp = reinterpret_cast<const uint2*>(q_row_bf16) + lane_grp;
        const uint2 qb = UseLdg ? __ldg(qp) : *qp;
        q0 = ult::bf16_to_f32(static_cast<uint16_t>(qb.x & 0xFFFFu));
        q1 = ult::bf16_to_f32(static_cast<uint16_t>(qb.x >> 16));
        q2 = ult::bf16_to_f32(static_cast<uint16_t>(qb.y & 0xFFFFu));
        q3 = ult::bf16_to_f32(static_cast<uint16_t>(qb.y >> 16));
    }
    const float loc = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
    const float amax = (HD == 128) ? kv_q8_warp_max_abs(loc) : kv_q8_subwarp16_max_abs(loc);
    const float inv_q = (amax > 0.0f) ? (127.0f / fmaxf(amax, 1e-30f)) : 0.0f;
    const float sc_log2 = (amax > 0.0f) ? ((amax * (1.0f / 127.0f)) * attn_scale * kKvQ8Log2e) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(kv_q8_pack_i8(q0, inv_q)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(kv_q8_pack_i8(q1, inv_q)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(kv_q8_pack_i8(q2, inv_q)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(kv_q8_pack_i8(q3, inv_q)));
    out_q_i8_u32[lane_grp] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane_grp == 0) {
        *out_q_sc_log2 = sc_log2;
    }
}

} /* namespace ops */
#endif /* __CUDACC__ */

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_KV_Q8_HELPERS_CUH */
