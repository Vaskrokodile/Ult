#ifndef ULT_CORE_ULT_STATUS_H
#define ULT_CORE_ULT_STATUS_H

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(ULT_BUILDING_DLL)
#    define ULT_API __declspec(dllexport)
#  elif defined(ULT_STATIC)
#    define ULT_API
#  else
#    define ULT_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define ULT_API __attribute__((visibility("default")))
#  else
#    define ULT_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ult_status_t {
    ULT_OK = 0,
    ULT_ERR_INVALID_ARG = 1,
    ULT_ERR_CUDA = 2,
    ULT_ERR_OOM = 3,
    ULT_ERR_UNSUPPORTED = 4,
    ULT_ERR_NOT_IMPLEMENTED = 5
} ult_status_t;

ULT_API const char* ult_status_str(ult_status_t status);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_CORE_ULT_STATUS_H */
