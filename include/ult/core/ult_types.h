#ifndef ULT_CORE_ULT_TYPES_H
#define ULT_CORE_ULT_TYPES_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#  define ULT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#  define ULT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Quantization Block ABI Structs
 * Every struct size is strictly verified at compile time to match the
 * exact GGUF wire layout or SMEM pre-scaled layout.
 * ========================================================================= */

/* Naturally 4-byte aligned pre-scaled SMEM layout for W2_G128 v3 */
typedef struct BlockQ8_1_Pre {
    float  d2;
    float  neg_s3;
    int8_t qs[32];
} BlockQ8_1_Pre;
ULT_STATIC_ASSERT(sizeof(BlockQ8_1_Pre) == 40, "BlockQ8_1_Pre must be exactly 40 bytes");

/* Packed wire-format quantization blocks */
#pragma pack(push, 1)

typedef struct BlockQ8_1 {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t   qs[32];
} BlockQ8_1;

typedef struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} BlockQ4_K;

typedef struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
} BlockQ5_K;

typedef struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} BlockQ6_K;

typedef struct BlockIQ2_S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
} BlockIQ2_S;

typedef struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t  qs[96];
} BlockIQ3_XXS;

typedef struct BlockIQ3_S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
} BlockIQ3_S;

typedef struct BlockW2_G128 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t  qs[32];
} BlockW2_G128;

typedef struct BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[16];
} BlockQ4_1;

typedef struct BlockQ3_1_G64 {
    uint16_t d;
    uint16_t m;
    uint8_t  lo2[16];
    uint8_t  hi1[8];
} BlockQ3_1_G64;

#pragma pack(pop)

ULT_STATIC_ASSERT(sizeof(BlockQ8_1)     == 36,  "BlockQ8_1 must be exactly 36 bytes");
ULT_STATIC_ASSERT(sizeof(BlockQ4_K)     == 144, "BlockQ4_K must be exactly 144 bytes");
ULT_STATIC_ASSERT(sizeof(BlockQ5_K)     == 176, "BlockQ5_K must be exactly 176 bytes");
ULT_STATIC_ASSERT(sizeof(BlockQ6_K)     == 210, "BlockQ6_K must be exactly 210 bytes");
ULT_STATIC_ASSERT(sizeof(BlockIQ2_S)    == 82,  "BlockIQ2_S must be exactly 82 bytes");
ULT_STATIC_ASSERT(sizeof(BlockIQ3_XXS)  == 98,  "BlockIQ3_XXS must be exactly 98 bytes");
ULT_STATIC_ASSERT(sizeof(BlockIQ3_S)    == 110, "BlockIQ3_S must be exactly 110 bytes");
ULT_STATIC_ASSERT(sizeof(BlockW2_G128)  == 36,  "BlockW2_G128 must be exactly 36 bytes");
ULT_STATIC_ASSERT(sizeof(BlockQ4_1)     == 20,  "BlockQ4_1 must be exactly 20 bytes");
ULT_STATIC_ASSERT(sizeof(BlockQ3_1_G64) == 28,  "BlockQ3_1_G64 must be exactly 28 bytes");

typedef struct ult_device_info_t {
    int    device_id;
    int    sm_major;
    int    sm_minor;
    int    multiprocessor_count;
    int    warp_size;
    size_t total_global_mem;
    size_t shared_mem_per_block;
    char   name[256];
} ult_device_info_t;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_CORE_ULT_TYPES_H */
