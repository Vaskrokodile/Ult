#include "ult/ult_c_api.h"
#include "runtime_internal.hpp"

extern "C" {

ULT_API const char* ult_status_str(ult_status_t status) {
    switch (status) {
        case ULT_OK:                  return "ULT_OK";
        case ULT_ERR_INVALID_ARG:     return "ULT_ERR_INVALID_ARG";
        case ULT_ERR_CUDA:            return "ULT_ERR_CUDA";
        case ULT_ERR_OOM:             return "ULT_ERR_OOM";
        case ULT_ERR_UNSUPPORTED:     return "ULT_ERR_UNSUPPORTED";
        case ULT_ERR_NOT_IMPLEMENTED: return "ULT_ERR_NOT_IMPLEMENTED";
        default:                      return "ULT_ERR_UNKNOWN";
    }
}

ULT_API const char* ult_version(void) {
    return "0.2.18";
}

ULT_API ult_status_t ult_device_info(
    int                device_id,
    ult_device_info_t* out_info
) {
    return ult::detail::query_device_info(device_id, out_info);
}

ULT_API ult_status_t ult_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t*       out,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
) {
    return ult::detail::launch_rmsnorm_bf16(
        x, weight, out, rows, hidden_dim, eps, stream);
}

ULT_API ult_status_t ult_l2_pin_window(
    const void* ptr,
    size_t      bytes,
    float       hit_ratio,
    void*       stream
) {
    return ult::detail::l2_pin_window(ptr, bytes, hit_ratio, stream);
}

ULT_API ult_status_t ult_l2_reset_window(void* stream) {
    return ult::detail::l2_reset_window(stream);
}

} /* extern "C" */
