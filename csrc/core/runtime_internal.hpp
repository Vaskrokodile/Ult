#ifndef ULT_CORE_RUNTIME_INTERNAL_HPP
#define ULT_CORE_RUNTIME_INTERNAL_HPP

#include <cstdint>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

namespace ult::detail {

ult_status_t query_device_info(int device_id, ult_device_info_t* out_info);

ult_status_t launch_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t*       out,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
);

ult_status_t l2_pin_window(
    const void* ptr,
    size_t      bytes,
    float       hit_ratio,
    void*       stream
);

ult_status_t l2_reset_window(void* stream);

} /* namespace ult::detail */

#endif /* ULT_CORE_RUNTIME_INTERNAL_HPP */
