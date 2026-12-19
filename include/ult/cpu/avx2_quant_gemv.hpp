#ifndef ULT_CPU_AVX2_QUANT_GEMV_HPP
#define ULT_CPU_AVX2_QUANT_GEMV_HPP

#include <cstdint>
#include "ult/core/ult_types.h"

namespace ult::cpu {

float f16_to_f32_host(uint16_t h);

void gemv_w2_g128_scalar(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features
);

void gemv_q4k_scalar(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features
);

void gemv_w2_g128_avx2(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features,
    int                 num_threads = 1
);

void gemv_q4k_avx2(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features,
    int              num_threads = 1
);

} /* namespace ult::cpu */

#endif /* ULT_CPU_AVX2_QUANT_GEMV_HPP */
