#ifndef ULT_MEGAKERNEL_PERSISTENT_DECODE_CUH
#define ULT_MEGAKERNEL_PERSISTENT_DECODE_CUH

#include <cstddef>
#include <cstdint>

#include "ult/core/ult_status.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * In-Kernel Meta-Instruction Op-Queue ABI (HazyResearch Megakernel style)
 * Adapted cleanly for NVIDIA Ampere sm_86 cooperative persistent decode.
 * ========================================================================= */

typedef enum UltMegaOpType {
    ULT_MEGA_OP_END                 = 0u,
    ULT_MEGA_OP_RMSNORM             = 1u,
    ULT_MEGA_OP_W4A16_GEMV          = 2u,
    ULT_MEGA_OP_SHORTCONV_L7        = 3u,
    ULT_MEGA_OP_RESIDUAL_ADD        = 4u,
    ULT_MEGA_OP_SWIGLU_MLP          = 5u,
    ULT_MEGA_OP_W4A16_GEMV_RESIDUAL = 6u, /* dst[r] = resid[r] + scale * (W @ x)[r] (aux_ptr = resid) */
    ULT_MEGA_OP_RESIDUAL_RMSNORM    = 7u, /* h = a + b; dst = rmsnorm(h, src_c); if aux_ptr != null: *aux_ptr = h */
    ULT_MEGA_OP_Q4K_GEMV            = 8u, /* native GGUF BlockQ4_K GEMV (src_a = BlockQ8_1*, src_b = BlockQ4_K*) */
    ULT_MEGA_OP_Q4K_SWIGLU          = 9u, /* fused native Q4_K Gate+Up+SwiGLU (src_a = Q8_1*, src_b = gate, src_c = up) */
    /* 10u reserved */
    ULT_MEGA_OP_ARGMAX_BF16         = 11u /* dim_k = vocab, src_a = logits_bf16, dst = int32_t* out_tok */
} UltMegaOpType;

/* Per-op execution flags */
enum UltMegaOpFlags : uint32_t {
    ULT_MEGA_FLAG_NONE            = 0u,
    ULT_MEGA_FLAG_NO_SYNC_AFTER   = 1u << 0, /* Skip grid.sync() after this op */
    ULT_MEGA_FLAG_NO_STATE_UPDATE = 1u << 1  /* ShortConv: read ring buffer without mutating it */
};

/*
 * 64-byte Meta-Instruction descriptor (8-byte natural alignment, exact 1 L1/L2 cache line size).
 *
 * Operand mapping by op_type:
 *   ULT_MEGA_OP_RMSNORM:
 *     dim_k      = hidden_dim
 *     scalar_f32 = eps
 *     src_a      = const uint16_t* x_bf16        [dim_k]
 *     src_b      = const uint16_t* weight_bf16   [dim_k]
 *     dst        = uint16_t*       out_bf16      [dim_k]
 *
 *   ULT_MEGA_OP_W4A16_GEMV:
 *     dim_m      = out_features
 *     dim_k      = in_features (multiple of 32)
 *     aux_u32    = group_size (32)
 *     src_a      = const uint16_t* x_bf16        [dim_k]
 *     src_b      = const uint8_t*  w_q4_packed   [dim_m * (dim_k / 2)]
 *     src_c      = const uint16_t* scales_bf16   [dim_m * (dim_k / 32)]
 *     dst        = uint16_t*       out_bf16      [dim_m]
 *
 *   ULT_MEGA_OP_SHORTCONV_L7:
 *     dim_k      = hidden_dim
 *     aux_u32    = kernel_len (7)
 *     src_a      = const uint16_t* x_bf16        [dim_k]
 *     src_b      = const uint16_t* w_conv_bf16   [dim_k * 7] (tap 0 = current, tap 1..6 = t-1..t-6)
 *     dst        = uint16_t*       out_bf16      [dim_k]
 *     aux_ptr    = uint16_t*       state_ring    [6 * dim_k] (ring buffer indexed by position % 6)
 *
 *   ULT_MEGA_OP_RESIDUAL_ADD:
 *     dim_k      = hidden_dim
 *     scalar_f32 = scale (0.0f treated as 1.0f; computes a + scale * b)
 *     src_a      = const uint16_t* a_bf16        [dim_k]
 *     src_b      = const uint16_t* b_bf16        [dim_k]
 *     dst        = uint16_t*       out_bf16      [dim_k]
 *
 *   ULT_MEGA_OP_SWIGLU_MLP:
 *     dim_m      = intermediate_dim
 *     dim_k      = hidden_dim (multiple of 32)
 *     aux_u32    = group_size (32)
 *     src_a      = const uint16_t* x_bf16            [dim_k]
 *     src_b      = const uint8_t*  w_gate_up_packed  [dim_m * 2 * (dim_k / 2)] (interleaved [gate_r, up_r])
 *     src_c      = const uint16_t* scales_gate_up    [dim_m * 2 * (dim_k / 32)] (interleaved [sg_r, su_r])
 *     dst        = uint16_t*       out_bf16          [dim_m] (silu(W_gate @ x) * (W_up @ x))
 */
typedef struct UltMegaOp {
    uint32_t    op_type;
    uint32_t    flags;
    uint32_t    dim_m;
    uint32_t    dim_k;
    uint32_t    aux_u32;
    float       scalar_f32;
    const void* src_a;
    const void* src_b;
    const void* src_c;
    void*       dst;
    void*       aux_ptr;
} UltMegaOp;

/* Host-to-device decode launch descriptor passed as layer_params */
typedef struct UltMegaDecodeParams {
    const UltMegaOp* d_ops;
    int              num_ops;
    int              hidden_dim;
    int              reserved; /* 0 = pure W4A16 fast megakernel, 1 = mixed Q4_K + W4A16 megakernel */
} UltMegaDecodeParams;

/* Optional device scratch workspace passed as workspace */
typedef struct UltMegaWorkspace {
    float*   d_scratch_f32;
    uint32_t scratch_elems;
    uint32_t reserved;
} UltMegaWorkspace;

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__cplusplus)
static_assert(sizeof(UltMegaOp) == 64u, "UltMegaOp must be exactly 64 bytes");
static_assert(sizeof(UltMegaDecodeParams) == 24u, "UltMegaDecodeParams ABI size check");
#endif

namespace ult {
namespace megakernel {

/* =========================================================================
 * Paged Shared Memory Layout (Ampere sm_86: 2 x 16 KiB ping-pong pages)
 * Overlapped via cp.async.cg.shared.global so the next weight tile prefetches
 * into page[stage ^ 1] while the current tile computes from page[stage].
 * ========================================================================= */

static constexpr uint32_t kPageBytes       = 16384u; /* 16 KiB per SMEM page (v1 ref) */
static constexpr uint32_t kNumPages        = 2u;     /* 2-stage ping-pong (v1 ref) */
static constexpr uint32_t kPagedSmemBytes  = kPageBytes * kNumPages; /* 32 KiB (v1 ref) */
static constexpr uint32_t kBlockThreads    = 256u;   /* v1 ref: 8 warps/CTA */
static constexpr uint32_t kWarpsPerBlock   = kBlockThreads / 32u;
static constexpr uint32_t kV2BlockThreads  = 128u;   /* v2: 4 warps/CTA -> 2-3x higher occ */
static constexpr uint32_t kV2WarpsPerBlock = kV2BlockThreads / 32u;
static constexpr uint32_t kActCacheElems   = 8192u;  /* 16 KiB static FP16x2 act cache (1024 x uint4, covers dim_k<=8192!) */
static constexpr uint32_t kW4GroupSize     = 32u;    /* 32 int4 weights = 16 bytes = 1 LDG.E.128 */
static constexpr uint32_t kShortConvLen    = 7u;
static constexpr uint32_t kShortConvStateL = 6u;     /* L - 1 history slots in ring buffer */

struct alignas(16) UltMegaSmemPages {
    uint8_t page[kNumPages][kPageBytes];
};

static_assert(sizeof(UltMegaSmemPages) == kPagedSmemBytes,
              "UltMegaSmemPages must be exactly 2 x 16 KiB (32768 bytes)");

/* Query the exact cooperative grid block count for v2 (default) on device_id */
ULT_API ult_status_t query_cooperative_grid_blocks(
    int  device_id,
    int* out_grid_blocks,
    int* out_blocks_per_sm
);

/* Megakernel v2 launcher (barrier_mode: 0 = cg::grid.sync(), 1 = sense-reversing acq_rel GPU barrier).
 * When barrier_mode == 1, d_barrier_state must point to a valid 2-word zero-initialized
 * uint32_t device array {arrived_count, sense} = {0, 0} (8 bytes total).
 * The kernel reads initial sense at entry, so odd barrier counts & CUDAGraph replays are safe. */
ULT_API ult_status_t ult_megakernel_decode_step_v2(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    uint32_t*   d_barrier_state,
    int         barrier_mode,
    void*       stream
);

/* Preserved v1 reference launcher for apples-to-apples paired A/B benchmarks. */
ULT_API ult_status_t ult_megakernel_decode_step_v1_ref(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    void*       stream
);

} /* namespace megakernel */
} /* namespace ult */

#endif /* ULT_MEGAKERNEL_PERSISTENT_DECODE_CUH */
