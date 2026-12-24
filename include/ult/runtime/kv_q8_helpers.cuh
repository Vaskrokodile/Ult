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

/* Extract 4 signed int8_t values from a packed uint32_t without multiplying by scale. */
__device__ __forceinline__ float4 kv_q8_unpack_f4_raw(uint32_t u) {
    return make_float4(
        static_cast<float>(static_cast<int8_t>( u        & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >>  8) & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu))
    );
}

/* Unpack 8 signed int8_t values (from uint2) * sc into 4 packed half2 values (uint4) for FlashAttn TC. */
__device__ __forceinline__ uint4 kv_q8_unpack_h2x4(uint32_t u0, uint32_t u1, float sc) {
    auto pk = [sc](uint32_t lo_b, uint32_t hi_b) -> uint32_t {
        const float f0 = static_cast<float>(static_cast<int8_t>(lo_b & 0xFFu)) * sc;
        const float f1 = static_cast<float>(static_cast<int8_t>(hi_b & 0xFFu)) * sc;
        const __half2 h2 = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };
    return make_uint4(
        pk(u0,       u0 >> 8),
        pk(u0 >> 16, u0 >> 24),
        pk(u1,       u1 >> 8),
        pk(u1 >> 16, u1 >> 24)
    );
}

} /* namespace ops */
#endif /* __CUDACC__ */

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_KV_Q8_HELPERS_CUH */
