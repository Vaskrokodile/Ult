#include "ult/megakernel/persistent_decode.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#  define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/w4a16_lop3.cuh"
#include "ult/ult_c_api.h"

namespace cg = cooperative_groups;

namespace ult {
namespace megakernel {
namespace {

/* =========================================================================
 * Shared Activation Staging & Marlin LOP3 Inner Product Helpers
 * ========================================================================= */

__device__ __forceinline__ uint4 load_bf16x8_as_xh2(const uint16_t* x_bf16) {
    /* Activations are mutated between ops within the same persistent kernel launch:
     * MUST use coherent regular global loads (NOT ld.global.nc / __ldg). */
    const uint4 xv = *reinterpret_cast<const uint4*>(x_bf16);
    const float x0 = ult::bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
    const float x1 = ult::bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
    const float x2 = ult::bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
    const float x3 = ult::bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
    const float x4 = ult::bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
    const float x5 = ult::bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
    const float x6 = ult::bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
    const float x7 = ult::bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));

    uint4 xh2;
    xh2.x = ult::quant::pack_f32_to_h2(x0, x4);
    xh2.y = ult::quant::pack_f32_to_h2(x1, x5);
    xh2.z = ult::quant::pack_f32_to_h2(x2, x6);
    xh2.w = ult::quant::pack_f32_to_h2(x3, x7);
    return xh2;
}

__device__ __forceinline__ float dot_w4_group32_lop3(
    const uint4&                 packed,
    const uint4* __restrict__    s_act_h2,
    const uint16_t* __restrict__ x_bf16,
    uint32_t                     group_idx,
    bool                         use_act_cache
) {
    uint32_t acc_h2 = 0u;
    if (use_act_cache) {
        const uint4* a = s_act_h2 + (group_idx << 2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.x, a[0], acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.y, a[1], acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.z, a[2], acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.w, a[3], acc_h2);
    } else {
        const uint16_t* a = x_bf16 + group_idx * kW4GroupSize;
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.x, load_bf16x8_as_xh2(a + 0),  acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.y, load_bf16x8_as_xh2(a + 8),  acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.z, load_bf16x8_as_xh2(a + 16), acc_h2);
        acc_h2 = ult::quant::dot_word8_lop3_h2(packed.w, load_bf16x8_as_xh2(a + 24), acc_h2);
    }
    return ult::quant::h2_sum_to_f32(acc_h2);
}

/* Lock-free sense-reversing acquire/release GPU-scope grid barrier.
 * Requires d_state[2] = {arrived_count, sense} initialized to {0, 0} once.
 * Kernel reads initial sense at entry, so odd barrier counts & CUDAGraph replays are 100% safe. */
__device__ __forceinline__ void grid_barrier_sense(
    uint32_t* __restrict__ d_state,
    uint32_t               num_blocks,
    uint32_t               tid,
    uint32_t&              my_sense
) {
    __syncthreads();
    my_sense ^= 1u;
    if (tid == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        /* acq_rel ensures the last arriver observes ALL prior CTA writes before resetting
         * arrived_count and releasing sense, establishing transitive GPU-scope happens-before. */
        const uint32_t old = ult::ptx::atom_add_acq_rel_gpu_u32(d_state + 0, 1u);
        if (old == (num_blocks - 1u)) {
            d_state[0] = 0u;
            ult::ptx::st_release_gpu_u32(d_state + 1, my_sense);
        } else {
            while (ult::ptx::ld_acquire_gpu_u32(d_state + 1) != my_sense) {
            }
        }
#else
        __threadfence();
        const uint32_t old = atomicAdd(d_state + 0, 1u);
        if (old == (num_blocks - 1u)) {
            d_state[0] = 0u;
            __threadfence();
            atomicExch(d_state + 1, my_sense);
        } else {
            while (atomicAdd(d_state + 1, 0u) != my_sense) {
            }
            __threadfence();
        }
#endif
    }
    __syncthreads();
}

/* =========================================================================
 * Megakernel v2 Operations (128 threads/CTA, 16 KiB static act cache,
 * ZERO dynamic SMEM weight staging, direct LDG.E.128 streaming + 2x unroll)
 * ========================================================================= */

template <uint32_t BlockThreads>
__device__ __forceinline__ void exec_rmsnorm_t(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            tid,
    float* __restrict__ s_reduce
) {
    if (bid != 0u) {
        return;
    }

    const uint32_t        dim_k = op.dim_k;
    const float           eps   = op.scalar_f32;
    const uint16_t* const x     = static_cast<const uint16_t*>(op.src_a);
    const uint16_t* const w     = static_cast<const uint16_t*>(op.src_b);
    uint16_t* const       out   = static_cast<uint16_t*>(op.dst);
    if (dim_k == 0u || x == nullptr || w == nullptr || out == nullptr) {
        return;
    }

    constexpr uint32_t kWarps = BlockThreads >> 5;
    float local_sq = 0.0f;
    for (uint32_t i = tid; i < dim_k; i += BlockThreads) {
        const float v = ult::bf16_to_f32(x[i]);
        local_sq = fmaf(v, v, local_sq);
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    const float warp_sq = ult::warp_reduce_sum(local_sq);
    if (lane_id == 0u) {
        s_reduce[warp_id] = warp_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float val = (lane_id < kWarps) ? s_reduce[lane_id] : 0.0f;
        val = ult::warp_reduce_sum(val);
        if (lane_id == 0u) {
            const float denom = val / static_cast<float>(dim_k) + eps;
            s_reduce[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_rms = s_reduce[0];
    for (uint32_t i = tid; i < dim_k; i += BlockThreads) {
        const float v = ult::bf16_to_f32(x[i]);
        const float g = ult::bf16_to_f32(w[i]);
        out[i] = ult::f32_to_bf16(v * inv_rms * g);
    }
    __syncthreads();
}

/* Fused h = a + scale*b; out_norm = rmsnorm(h, w); optionally write h -> aux_ptr.
 * Saves 1 full grid barrier + 1 HBM round-trip per sub-layer! */
template <uint32_t BlockThreads>
__device__ __forceinline__ void exec_residual_rmsnorm_t(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            tid,
    float* __restrict__ s_reduce
) {
    if (bid != 0u) {
        return;
    }

    const uint32_t        dim_k     = op.dim_k;
    const float           eps       = op.scalar_f32;
    const uint16_t* const a         = static_cast<const uint16_t*>(op.src_a);
    const uint16_t* const b         = static_cast<const uint16_t*>(op.src_b);
    const uint16_t* const w         = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       out_norm  = static_cast<uint16_t*>(op.dst);
    uint16_t* const       out_resid = static_cast<uint16_t*>(op.aux_ptr);
    if (dim_k == 0u || a == nullptr || b == nullptr || w == nullptr || out_norm == nullptr) {
        return;
    }

    constexpr uint32_t kWarps = BlockThreads >> 5;
    float local_sq = 0.0f;
    for (uint32_t i = tid; i < dim_k; i += BlockThreads) {
        const float h = ult::bf16_to_f32(a[i]) + ult::bf16_to_f32(b[i]);
        if (out_resid != nullptr) {
            out_resid[i] = ult::f32_to_bf16(h);
        }
        const float h_q = (out_resid != nullptr) ? ult::bf16_to_f32(out_resid[i]) : h;
        local_sq = fmaf(h_q, h_q, local_sq);
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    const float warp_sq = ult::warp_reduce_sum(local_sq);
    if (lane_id == 0u) {
        s_reduce[warp_id] = warp_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float val = (lane_id < kWarps) ? s_reduce[lane_id] : 0.0f;
        val = ult::warp_reduce_sum(val);
        if (lane_id == 0u) {
            const float denom = val / static_cast<float>(dim_k) + eps;
            s_reduce[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_rms = s_reduce[0];
    for (uint32_t i = tid; i < dim_k; i += BlockThreads) {
        const float h_q = (out_resid != nullptr)
                              ? ult::bf16_to_f32(out_resid[i])
                              : (ult::bf16_to_f32(a[i]) + ult::bf16_to_f32(b[i]));
        const float g = ult::bf16_to_f32(w[i]);
        out_norm[i] = ult::f32_to_bf16(h_q * inv_rms * g);
    }
    __syncthreads();
}

/* Direct LDG.E.128 streaming W4A16 GEMV (optional fused residual epilogue).
 * Zero inner-loop __syncthreads(), covers dim_k <= 8192 in 16 KiB static SMEM! */
template <bool FuseResidual>
__device__ __forceinline__ void exec_w4a16_gemv_v2(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            num_blocks,
    uint32_t            tid,
    uint4* __restrict__ s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % kW4GroupSize) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.src_c == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m)
                                    ? (row_begin + rows_per_block)
                                    : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const uint16_t* const x_bf16 = static_cast<const uint16_t*>(op.src_a);
    const uint8_t* const  w_q4   = static_cast<const uint8_t*>(op.src_b);
    const uint16_t* const scales = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       dst    = static_cast<uint16_t*>(op.dst);
    const uint16_t* const resid  = FuseResidual ? static_cast<const uint16_t*>(op.aux_ptr) : nullptr;
    const float           rscale = (FuseResidual && op.scalar_f32 != 0.0f) ? op.scalar_f32 : 1.0f;

    const bool use_act_cache = (dim_k <= kActCacheElems);
    if (use_act_cache) {
        const uint32_t num_xwords = dim_k >> 3;
        for (uint32_t w = tid; w < num_xwords; w += kV2BlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
        __syncthreads();
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t r = warp_id; r < block_rows; r += kV2WarpsPerBlock) {
        const uint32_t        global_row = row_begin + r;
        const uint4* const    row_q4_v4  = reinterpret_cast<const uint4*>(
            w_q4 + static_cast<size_t>(global_row) * row_bytes);
        const uint16_t* const row_scales = scales + static_cast<size_t>(global_row) * num_groups;

        float acc = 0.0f;
        uint32_t g = lane_id;
        for (; g + 32u < num_groups; g += 64u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 p0 = ult::ptx::ldg_u4(row_q4_v4 + g);
            const uint4 p1 = ult::ptx::ldg_u4(row_q4_v4 + g + 32u);
#else
            const uint4 p0 = row_q4_v4[g];
            const uint4 p1 = row_q4_v4[g + 32u];
#endif
            const float s0 = ult::bf16_to_f32(__ldg(row_scales + g));
            const float s1 = ult::bf16_to_f32(__ldg(row_scales + g + 32u));
            acc = fmaf(dot_w4_group32_lop3(p0, s_act_h2, x_bf16, g,       use_act_cache), s0, acc);
            acc = fmaf(dot_w4_group32_lop3(p1, s_act_h2, x_bf16, g + 32u, use_act_cache), s1, acc);
        }
        for (; g < num_groups; g += 32u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 p0 = ult::ptx::ldg_u4(row_q4_v4 + g);
#else
            const uint4 p0 = row_q4_v4[g];
#endif
            const float s0 = ult::bf16_to_f32(__ldg(row_scales + g));
            acc = fmaf(dot_w4_group32_lop3(p0, s_act_h2, x_bf16, g, use_act_cache), s0, acc);
        }

        acc = ult::warp_reduce_sum(acc);
        if (lane_id == 0u) {
            if constexpr (FuseResidual) {
                /* Coherent load: residual buffer may be mutated inside this persistent launch. */
                const float rv = (resid != nullptr) ? ult::bf16_to_f32(resid[global_row]) : 0.0f;
                dst[global_row] = ult::f32_to_bf16(fmaf(rscale, acc, rv));
            } else {
                dst[global_row] = ult::f32_to_bf16(acc);
            }
        }
    }
    if (use_act_cache) {
        __syncthreads();
    }
}

/* Direct LDG.E.128 streaming fused Gate + Up + exact IEEE SwiGLU. */
__device__ __forceinline__ void exec_swiglu_mlp_v2(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            num_blocks,
    uint32_t            tid,
    uint4* __restrict__ s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % kW4GroupSize) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.src_c == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t pair_bytes = row_bytes << 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m)
                                    ? (row_begin + rows_per_block)
                                    : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const uint16_t* const x_bf16 = static_cast<const uint16_t*>(op.src_a);
    const uint8_t* const  w_gu   = static_cast<const uint8_t*>(op.src_b);
    const uint16_t* const s_gu   = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       dst    = static_cast<uint16_t*>(op.dst);

    const bool use_act_cache = (dim_k <= kActCacheElems);
    if (use_act_cache) {
        const uint32_t num_xwords = dim_k >> 3;
        for (uint32_t w = tid; w < num_xwords; w += kV2BlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
        __syncthreads();
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t r = warp_id; r < block_rows; r += kV2WarpsPerBlock) {
        const uint32_t global_row = row_begin + r;
        const uint8_t* pair_base  = w_gu + static_cast<size_t>(global_row) * pair_bytes;
        const uint4*   gate_v4    = reinterpret_cast<const uint4*>(pair_base);
        const uint4*   up_v4      = reinterpret_cast<const uint4*>(pair_base + row_bytes);

        const size_t          scale_pair_base = static_cast<size_t>(global_row) * 2u * num_groups;
        const uint16_t* const gate_scales     = s_gu + scale_pair_base;
        const uint16_t* const up_scales       = s_gu + scale_pair_base + num_groups;

        float gate_acc = 0.0f;
        float up_acc   = 0.0f;
        for (uint32_t g = lane_id; g < num_groups; g += 32u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 gv = ult::ptx::ldg_u4(gate_v4 + g);
            const uint4 uv = ult::ptx::ldg_u4(up_v4 + g);
#else
            const uint4 gv = gate_v4[g];
            const uint4 uv = up_v4[g];
#endif
            const float g_dot = dot_w4_group32_lop3(gv, s_act_h2, x_bf16, g, use_act_cache);
            const float u_dot = dot_w4_group32_lop3(uv, s_act_h2, x_bf16, g, use_act_cache);
            gate_acc = fmaf(g_dot, ult::bf16_to_f32(__ldg(gate_scales + g)), gate_acc);
            up_acc   = fmaf(u_dot, ult::bf16_to_f32(__ldg(up_scales + g)),   up_acc);
        }

        gate_acc = ult::warp_reduce_sum(gate_acc);
        up_acc   = ult::warp_reduce_sum(up_acc);
        if (lane_id == 0u) {
            dst[global_row] = ult::f32_to_bf16(ult::silu_exact(gate_acc) * up_acc);
        }
    }
    if (use_act_cache) {
        __syncthreads();
    }
}

/* Native GGUF BlockQ4_K GEMV (compiled only into mixed_v2 kernel so W4A16 stays STACK:0 & <=64 regs!). */
__device__ __forceinline__ void exec_q4k_gemv_v2(
    const UltMegaOp& op,
    uint32_t         bid,
    uint32_t         num_blocks,
    uint32_t         tid
) {
    const uint32_t dim_m   = op.dim_m;
    const uint32_t dim_k   = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % 256u) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t n_super = dim_k >> 8; /* 256 weights per BlockQ4_K */

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m)
                                    ? (row_begin + rows_per_block)
                                    : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const BlockQ8_1* const x_q8  = static_cast<const BlockQ8_1*>(op.src_a);
    const BlockQ4_K* const w_q4k = static_cast<const BlockQ4_K*>(op.src_b);
    uint16_t* const        dst   = static_cast<uint16_t*>(op.dst);

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t r = warp_id; r < block_rows; r += kV2WarpsPerBlock) {
        const uint32_t         global_row = row_begin + r;
        const BlockQ4_K* const row_blk    = w_q4k + static_cast<size_t>(global_row) * n_super;
        float acc = 0.0f;
        for (uint32_t b = lane_id; b < n_super; b += 32u) {
            acc += ult::quant::vecdot_q4_k_q8_1(row_blk + b, x_q8 + (b << 3));
        }
        acc = ult::warp_reduce_sum(acc);
        if (lane_id == 0u) {
            dst[global_row] = ult::f32_to_bf16(acc);
        }
    }
}

/* Native GGUF BlockQ4_K fused Gate + Up + exact IEEE SwiGLU (mixed_v2 kernel only). */
__device__ __forceinline__ void exec_q4k_swiglu_v2(
    const UltMegaOp& op,
    uint32_t         bid,
    uint32_t         num_blocks,
    uint32_t         tid
) {
    const uint32_t dim_m   = op.dim_m;
    const uint32_t dim_k   = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % 256u) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.src_c == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t n_super = dim_k >> 8;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m)
                                    ? (row_begin + rows_per_block)
                                    : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const BlockQ8_1* const x_q8   = static_cast<const BlockQ8_1*>(op.src_a);
    const BlockQ4_K* const w_gate = static_cast<const BlockQ4_K*>(op.src_b);
    const BlockQ4_K* const w_up   = static_cast<const BlockQ4_K*>(op.src_c);
    uint16_t* const        dst    = static_cast<uint16_t*>(op.dst);

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    for (uint32_t r = warp_id; r < block_rows; r += kV2WarpsPerBlock) {
        const uint32_t         global_row = row_begin + r;
        const size_t           off        = static_cast<size_t>(global_row) * n_super;
        const BlockQ4_K* const g_blk      = w_gate + off;
        const BlockQ4_K* const u_blk      = w_up + off;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint32_t b = lane_id; b < n_super; b += 32u) {
            const BlockQ8_1* const xb = x_q8 + (b << 3);
            g_acc += ult::quant::vecdot_q4_k_q8_1(g_blk + b, xb);
            u_acc += ult::quant::vecdot_q4_k_q8_1(u_blk + b, xb);
        }
        g_acc = ult::warp_reduce_sum(g_acc);
        u_acc = ult::warp_reduce_sum(u_acc);
        if (lane_id == 0u) {
            dst[global_row] = ult::f32_to_bf16(ult::silu_exact(g_acc) * u_acc);
        }
    }
}

/* Deterministic lowest-index-wins BF16 greedy argmax directly in GPU block 0. */
template <uint32_t BlockThreads>
__device__ __forceinline__ void exec_argmax_bf16_t(
    const UltMegaOp&      op,
    uint32_t              bid,
    uint32_t              tid,
    float* __restrict__   s_vals,
    int32_t* __restrict__ s_idxs
) {
    if (bid != 0u) {
        return;
    }

    const uint32_t        vocab = op.dim_k;
    const uint16_t* const x     = static_cast<const uint16_t*>(op.src_a);
    int32_t* const        out   = static_cast<int32_t*>(op.dst);
    if (vocab == 0u || x == nullptr || out == nullptr) {
        return;
    }

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < vocab; i += BlockThreads) {
        const float v = ult::bf16_to_f32(x[i]);
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    constexpr uint32_t kWarps = BlockThreads >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane_id == 0u) {
        s_vals[warp_id] = best_v;
        s_idxs[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float   wv = (lane_id < kWarps) ? s_vals[lane_id] : -FLT_MAX;
        int32_t wi = (lane_id < kWarps) ? s_idxs[lane_id] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, offset);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane_id == 0u) {
            *out = wi;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void exec_shortconv_l7(
    const UltMegaOp& op,
    int              position,
    uint32_t         global_tid,
    uint32_t         global_stride
) {
    const uint32_t        dim_k      = op.dim_k;
    const uint16_t* const x_bf16     = static_cast<const uint16_t*>(op.src_a);
    const uint16_t* const w_conv     = static_cast<const uint16_t*>(op.src_b);
    uint16_t* const       dst_bf16   = static_cast<uint16_t*>(op.dst);
    uint16_t* const       state_ring = static_cast<uint16_t*>(op.aux_ptr);
    if (dim_k == 0u || x_bf16 == nullptr || w_conv == nullptr || dst_bf16 == nullptr || state_ring == nullptr) {
        return;
    }

    const uint32_t cur_slot    = static_cast<uint32_t>(position % static_cast<int>(kShortConvStateL));
    const bool     update_ring = ((op.flags & ULT_MEGA_FLAG_NO_STATE_UPDATE) == 0u);

    for (uint32_t c = global_tid; c < dim_k; c += global_stride) {
        const uint16_t x_bits = x_bf16[c];
        const float    x_val  = ult::bf16_to_f32(x_bits);
        const uint16_t* wc    = w_conv + static_cast<size_t>(c) * kShortConvLen;

        float acc = ult::bf16_to_f32(wc[0]) * x_val;
#pragma unroll
        for (uint32_t tap = 1u; tap < kShortConvLen; ++tap) {
            const uint32_t slot = (cur_slot + kShortConvStateL - tap) % kShortConvStateL;
            const float    hist = ult::bf16_to_f32(
                state_ring[static_cast<size_t>(slot) * dim_k + c]);
            acc = fmaf(ult::bf16_to_f32(wc[tap]), hist, acc);
        }

        dst_bf16[c] = ult::f32_to_bf16(acc);
        if (update_ring) {
            state_ring[static_cast<size_t>(cur_slot) * dim_k + c] = x_bits;
        }
    }
}

__device__ __forceinline__ void exec_residual_add(
    const UltMegaOp& op,
    uint32_t         global_tid,
    uint32_t         global_stride
) {
    const uint32_t        dim_k = op.dim_k;
    const uint16_t* const a     = static_cast<const uint16_t*>(op.src_a);
    const uint16_t* const b     = static_cast<const uint16_t*>(op.src_b);
    uint16_t* const       dst   = static_cast<uint16_t*>(op.dst);
    if (dim_k == 0u || a == nullptr || b == nullptr || dst == nullptr) {
        return;
    }
    const float           scale = (op.scalar_f32 == 0.0f) ? 1.0f : op.scalar_f32;

    for (uint32_t i = global_tid; i < dim_k; i += global_stride) {
        const float va = ult::bf16_to_f32(a[i]);
        const float vb = ult::bf16_to_f32(b[i]);
        dst[i] = ult::f32_to_bf16(fmaf(scale, vb, va));
    }
}

/* =========================================================================
 * Preserved v1 Reference Helpers (256 threads/CTA, 32 KiB cp.async SMEM)
 * Kept strictly for apples-to-apples paired A/B benchmarks!
 * ========================================================================= */

__device__ __forceinline__ void prefetch_bytes_async_v1(
    uint8_t* __restrict__       smem_dst,
    const uint8_t* __restrict__ gmem_src,
    uint32_t                    num_bytes,
    uint32_t                    tid
) {
    const uint32_t num_vec16 = num_bytes >> 4;
    for (uint32_t v = tid; v < num_vec16; v += kBlockThreads) {
        const size_t byte_off = static_cast<size_t>(v) << 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_cg_16_l2_256(smem_dst + byte_off, gmem_src + byte_off);
#else
        *reinterpret_cast<uint4*>(smem_dst + byte_off) =
            *reinterpret_cast<const uint4*>(gmem_src + byte_off);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::cp_async_commit();
#endif
}

__device__ __forceinline__ void exec_w4a16_gemv_v1(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            num_blocks,
    uint32_t            tid,
    UltMegaSmemPages*   pages,
    uint4* __restrict__ s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % kW4GroupSize) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.src_c == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m)
                                    ? (row_begin + rows_per_block)
                                    : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const uint16_t* const x_bf16 = static_cast<const uint16_t*>(op.src_a);
    const uint8_t* const  w_q4   = static_cast<const uint8_t*>(op.src_b);
    const uint16_t* const scales = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       dst    = static_cast<uint16_t*>(op.dst);

    const bool use_act_cache = (dim_k <= 4096u);
    if (use_act_cache) {
        const uint32_t num_xwords = dim_k >> 3;
        for (uint32_t w = tid; w < num_xwords; w += kBlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    if (row_bytes > kPageBytes) {
        __syncthreads();
        for (uint32_t r = warp_id; r < block_rows; r += kWarpsPerBlock) {
            const uint32_t        global_row = row_begin + r;
            const uint4* const    row_q4_v4  = reinterpret_cast<const uint4*>(
                w_q4 + static_cast<size_t>(global_row) * row_bytes);
            const uint16_t* const row_scales = scales + static_cast<size_t>(global_row) * num_groups;
            float acc = 0.0f;
            for (uint32_t g = lane_id; g < num_groups; g += 32u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint4 packed = ult::ptx::ldg_u4(row_q4_v4 + g);
#else
                const uint4 packed = row_q4_v4[g];
#endif
                acc = fmaf(dot_w4_group32_lop3(packed, s_act_h2, x_bf16, g, use_act_cache),
                           ult::bf16_to_f32(__ldg(row_scales + g)), acc);
            }
            acc = ult::warp_reduce_sum(acc);
            if (lane_id == 0u) dst[global_row] = ult::f32_to_bf16(acc);
        }
        if (use_act_cache) {
            __syncthreads();
        }
        return;
    }

    uint32_t tile_rows = (row_bytes > 0u) ? (kPageBytes / row_bytes) : 0u;
    if (tile_rows == 0u) return;
    if (tile_rows > kWarpsPerBlock) tile_rows = kWarpsPerBlock;
    const uint32_t num_tiles = (block_rows + tile_rows - 1u) / tile_rows;
    prefetch_bytes_async_v1(pages->page[0], w_q4 + static_cast<size_t>(row_begin) * row_bytes,
                            ((tile_rows < block_rows) ? tile_rows : block_rows) * row_bytes, tid);

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        const uint32_t stage        = tile & 1u;
        const uint32_t tile_row_off = tile * tile_rows;
        const uint32_t rows_in_tile =
            (tile_row_off + tile_rows <= block_rows) ? tile_rows : (block_rows - tile_row_off);
        if (tile + 1u < num_tiles) {
            const uint32_t next_off  = (tile + 1u) * tile_rows;
            const uint32_t next_rows =
                (next_off + tile_rows <= block_rows) ? tile_rows : (block_rows - next_off);
            prefetch_bytes_async_v1(pages->page[stage ^ 1u],
                                    w_q4 + static_cast<size_t>(row_begin + next_off) * row_bytes,
                                    next_rows * row_bytes, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_group<1>();
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
        }
        __syncthreads();
        const uint8_t* const page_ptr = pages->page[stage];
        for (uint32_t r = warp_id; r < rows_in_tile; r += kWarpsPerBlock) {
            const uint32_t        global_row = row_begin + tile_row_off + r;
            const uint4* const    row_q4_v4  = reinterpret_cast<const uint4*>(
                page_ptr + static_cast<size_t>(r) * row_bytes);
            const uint16_t* const row_scales = scales + static_cast<size_t>(global_row) * num_groups;
            float acc = 0.0f;
            for (uint32_t g = lane_id; g < num_groups; g += 32u) {
                acc = fmaf(dot_w4_group32_lop3(row_q4_v4[g], s_act_h2, x_bf16, g, use_act_cache),
                           ult::bf16_to_f32(__ldg(row_scales + g)), acc);
            }
            acc = ult::warp_reduce_sum(acc);
            if (lane_id == 0u) dst[global_row] = ult::f32_to_bf16(acc);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void exec_swiglu_mlp_v1(
    const UltMegaOp&    op,
    uint32_t            bid,
    uint32_t            num_blocks,
    uint32_t            tid,
    UltMegaSmemPages*   pages,
    uint4* __restrict__ s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    if (dim_m == 0u || dim_k == 0u || (dim_k % kW4GroupSize) != 0u ||
        op.src_a == nullptr || op.src_b == nullptr || op.src_c == nullptr || op.dst == nullptr) {
        return;
    }
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t pair_bytes = row_bytes << 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) return;
    const uint32_t row_end    = (row_begin + rows_per_block < dim_m) ? (row_begin + rows_per_block) : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const uint16_t* const x_bf16 = static_cast<const uint16_t*>(op.src_a);
    const uint8_t* const  w_gu   = static_cast<const uint8_t*>(op.src_b);
    const uint16_t* const s_gu   = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       dst    = static_cast<uint16_t*>(op.dst);

    const bool use_act_cache = (dim_k <= 4096u);
    if (use_act_cache) {
        const uint32_t num_xwords = dim_k >> 3;
        for (uint32_t w = tid; w < num_xwords; w += kBlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint32_t tile_pairs = (pair_bytes > 0u) ? (kPageBytes / pair_bytes) : 0u;
    if (tile_pairs == 0u) return;
    if (tile_pairs > kWarpsPerBlock) tile_pairs = kWarpsPerBlock;
    const uint32_t num_tiles = (block_rows + tile_pairs - 1u) / tile_pairs;
    prefetch_bytes_async_v1(pages->page[0], w_gu + static_cast<size_t>(row_begin) * pair_bytes,
                            ((tile_pairs < block_rows) ? tile_pairs : block_rows) * pair_bytes, tid);

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        const uint32_t stage         = tile & 1u;
        const uint32_t tile_pair_off = tile * tile_pairs;
        const uint32_t pairs_in_tile =
            (tile_pair_off + tile_pairs <= block_rows) ? tile_pairs : (block_rows - tile_pair_off);
        if (tile + 1u < num_tiles) {
            const uint32_t next_off   = (tile + 1u) * tile_pairs;
            const uint32_t next_pairs =
                (next_off + tile_pairs <= block_rows) ? tile_pairs : (block_rows - next_off);
            prefetch_bytes_async_v1(pages->page[stage ^ 1u],
                                    w_gu + static_cast<size_t>(row_begin + next_off) * pair_bytes,
                                    next_pairs * pair_bytes, tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_group<1>();
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
        }
        __syncthreads();
        const uint8_t* const page_ptr = pages->page[stage];
        for (uint32_t r = warp_id; r < pairs_in_tile; r += kWarpsPerBlock) {
            const uint32_t global_row = row_begin + tile_pair_off + r;
            const uint8_t* pair_base  = page_ptr + static_cast<size_t>(r) * pair_bytes;
            const uint4*   gate_v4    = reinterpret_cast<const uint4*>(pair_base);
            const uint4*   up_v4      = reinterpret_cast<const uint4*>(pair_base + row_bytes);
            const size_t   spb        = static_cast<size_t>(global_row) * 2u * num_groups;
            const uint16_t* const gs  = s_gu + spb;
            const uint16_t* const us  = s_gu + spb + num_groups;
            float ga = 0.0f, ua = 0.0f;
            for (uint32_t g = lane_id; g < num_groups; g += 32u) {
                ga = fmaf(dot_w4_group32_lop3(gate_v4[g], s_act_h2, x_bf16, g, use_act_cache),
                          ult::bf16_to_f32(__ldg(gs + g)), ga);
                ua = fmaf(dot_w4_group32_lop3(up_v4[g],   s_act_h2, x_bf16, g, use_act_cache),
                          ult::bf16_to_f32(__ldg(us + g)), ua);
            }
            ga = ult::warp_reduce_sum(ga);
            ua = ult::warp_reduce_sum(ua);
            if (lane_id == 0u) dst[global_row] = ult::f32_to_bf16(ult::silu_exact(ga) * ua);
        }
        __syncthreads();
    }
}

} /* namespace */

/* =========================================================================
 * Megakernel v2 Kernel (128 threads/CTA, 16 KiB static act cache, ZERO dyn SMEM)
 *   IncludeQ4K = false: pure W4A16/LFM3 ultra-lean kernel (STACK:0, LOCAL:0, tiny I-cache!)
 *   IncludeQ4K = true:  mixed Q4_K + W4A16 kernel (STACK:0, LOCAL:0)
 * ========================================================================= */
template <bool UseSenseBarrier, bool IncludeQ4K>
__global__ void __launch_bounds__(kV2BlockThreads, IncludeQ4K ? 4 : 6)
ult_persistent_decode_megakernel_v2(
    const UltMegaOp* __restrict__ d_ops,
    int                           num_ops,
    int                           position,
    uint32_t* __restrict__        d_barrier_state
) {
    __shared__ uint4   s_act_h2[kActCacheElems / 8u]; /* 16 KiB exact (1024 x uint4) */
    __shared__ float   s_reduce[16];
    __shared__ int32_t s_idxs[16];

    const cg::grid_group grid          = cg::this_grid();
    const uint32_t       bid           = blockIdx.x;
    const uint32_t       num_blocks    = gridDim.x;
    const uint32_t       tid           = threadIdx.x;
    const uint32_t       global_tid    = bid * kV2BlockThreads + tid;
    const uint32_t       global_stride = num_blocks * kV2BlockThreads;

    uint32_t my_sense = 0u;
    if constexpr (UseSenseBarrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        my_sense = ult::ptx::ld_acquire_gpu_u32(d_barrier_state + 1);
#else
        my_sense = atomicAdd(d_barrier_state + 1, 0u);
#endif
    }

    for (int pc = 0; pc < num_ops; ++pc) {
        const UltMegaOp op = d_ops[pc];
        if (op.op_type == ULT_MEGA_OP_END) {
            break;
        }

        switch (op.op_type) {
            case ULT_MEGA_OP_RMSNORM:
                exec_rmsnorm_t<kV2BlockThreads>(op, bid, tid, s_reduce);
                break;

            case ULT_MEGA_OP_W4A16_GEMV:
                exec_w4a16_gemv_v2<false>(op, bid, num_blocks, tid, s_act_h2);
                break;

            case ULT_MEGA_OP_W4A16_GEMV_RESIDUAL:
                exec_w4a16_gemv_v2<true>(op, bid, num_blocks, tid, s_act_h2);
                break;

            case ULT_MEGA_OP_SHORTCONV_L7:
                exec_shortconv_l7(op, position, global_tid, global_stride);
                break;

            case ULT_MEGA_OP_RESIDUAL_ADD:
                exec_residual_add(op, global_tid, global_stride);
                break;

            case ULT_MEGA_OP_RESIDUAL_RMSNORM:
                exec_residual_rmsnorm_t<kV2BlockThreads>(op, bid, tid, s_reduce);
                break;

            case ULT_MEGA_OP_SWIGLU_MLP:
                exec_swiglu_mlp_v2(op, bid, num_blocks, tid, s_act_h2);
                break;

            case ULT_MEGA_OP_Q4K_GEMV:
                if constexpr (IncludeQ4K) {
                    exec_q4k_gemv_v2(op, bid, num_blocks, tid);
                }
                break;

            case ULT_MEGA_OP_Q4K_SWIGLU:
                if constexpr (IncludeQ4K) {
                    exec_q4k_swiglu_v2(op, bid, num_blocks, tid);
                }
                break;

            case ULT_MEGA_OP_ARGMAX_BF16:
                exec_argmax_bf16_t<kV2BlockThreads>(op, bid, tid, s_reduce, s_idxs);
                break;

            default:
                break;
        }

        if ((op.flags & ULT_MEGA_FLAG_NO_SYNC_AFTER) == 0u) {
            if constexpr (UseSenseBarrier) {
                grid_barrier_sense(d_barrier_state, num_blocks, tid, my_sense);
            } else {
                grid.sync();
            }
        }
    }
}

/* =========================================================================
 * Preserved v1 Reference Kernel (256 threads/CTA, 32 KiB cp.async SMEM)
 * ========================================================================= */
__global__ void __launch_bounds__(kBlockThreads, 1)
ult_persistent_decode_megakernel_v1_ref(
    const UltMegaOp* __restrict__ d_ops,
    int                           num_ops,
    int                           position
) {
    extern __shared__ uint8_t raw_smem[];
    UltMegaSmemPages* const pages = reinterpret_cast<UltMegaSmemPages*>(raw_smem);
    __shared__ uint4 s_act_h2[4096u / 8u];
    __shared__ float s_reduce[32];

    const cg::grid_group grid          = cg::this_grid();
    const uint32_t       bid           = blockIdx.x;
    const uint32_t       num_blocks    = gridDim.x;
    const uint32_t       tid           = threadIdx.x;
    const uint32_t       global_tid    = bid * kBlockThreads + tid;
    const uint32_t       global_stride = num_blocks * kBlockThreads;

    for (int pc = 0; pc < num_ops; ++pc) {
        const UltMegaOp op = d_ops[pc];
        if (op.op_type == ULT_MEGA_OP_END) break;
        switch (op.op_type) {
            case ULT_MEGA_OP_RMSNORM:
                exec_rmsnorm_t<kBlockThreads>(op, bid, tid, s_reduce);
                break;
            case ULT_MEGA_OP_W4A16_GEMV:
                exec_w4a16_gemv_v1(op, bid, num_blocks, tid, pages, s_act_h2);
                break;
            case ULT_MEGA_OP_SHORTCONV_L7:
                exec_shortconv_l7(op, position, global_tid, global_stride);
                break;
            case ULT_MEGA_OP_RESIDUAL_ADD:
                exec_residual_add(op, global_tid, global_stride);
                break;
            case ULT_MEGA_OP_SWIGLU_MLP:
                exec_swiglu_mlp_v1(op, bid, num_blocks, tid, pages, s_act_h2);
                break;
            default:
                break;
        }
        if ((op.flags & ULT_MEGA_FLAG_NO_SYNC_AFTER) == 0u) {
            grid.sync();
        }
    }
}

static ult_status_t query_coop_for_kernel(
    const void* kernel_fn,
    int         block_threads,
    size_t      dyn_smem,
    int         device_id,
    int*        out_grid_blocks,
    int*        out_blocks_per_sm
) {
    if (out_grid_blocks == nullptr || out_blocks_per_sm == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || device_id < 0 || device_id >= dev_count) {
        return ULT_ERR_INVALID_ARG;
    }
    int coop_support = 0;
    if (cudaDeviceGetAttribute(&coop_support, cudaDevAttrCooperativeLaunch, device_id) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    if (coop_support == 0) {
        return ULT_ERR_UNSUPPORTED;
    }
    int num_sms = 0;
    if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess || num_sms <= 0) {
        return ULT_ERR_CUDA;
    }
    int max_blocks_per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, kernel_fn, block_threads, dyn_smem) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    if (max_blocks_per_sm <= 0) {
        return ULT_ERR_UNSUPPORTED;
    }
    *out_blocks_per_sm = max_blocks_per_sm;
    *out_grid_blocks   = num_sms * max_blocks_per_sm;
    return ULT_OK;
}

ULT_API ult_status_t query_cooperative_grid_blocks(
    int  device_id,
    int* out_grid_blocks,
    int* out_blocks_per_sm
) {
    return query_coop_for_kernel(
        reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v2<false, false>),
        static_cast<int>(kV2BlockThreads),
        0u,
        device_id,
        out_grid_blocks,
        out_blocks_per_sm);
}

ULT_API ult_status_t ult_megakernel_decode_step_v2(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    uint32_t*   d_barrier_counter,
    int         barrier_mode,
    void*       stream
) {
    (void)workspace;
    if (layer_params == nullptr || num_layers <= 0 || position < 0) {
        return ULT_ERR_INVALID_ARG;
    }
    const auto* params = static_cast<const UltMegaDecodeParams*>(layer_params);
    if (params->d_ops == nullptr || params->num_ops <= 0 || params->hidden_dim <= 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (barrier_mode != 0 && barrier_mode != 1) {
        return ULT_ERR_INVALID_ARG;
    }
    const bool use_sense = (barrier_mode == 1);
    const bool use_q4k   = ((params->reserved & 1) != 0);
    if (use_sense && d_barrier_counter == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }

    int device_id = 0;
    if (cudaGetDevice(&device_id) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    const int variant = (use_sense ? 1 : 0) | (use_q4k ? 2 : 0);
    const void* fn = nullptr;
    switch (variant) {
        case 0: fn = reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v2<false, false>); break;
        case 1: fn = reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v2<true,  false>); break;
        case 2: fn = reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v2<false, true>);  break;
        case 3: fn = reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v2<true,  true>);  break;
        default: return ULT_ERR_INVALID_ARG;
    }

    static std::atomic<int> cached_grid[4][16];
    int grid_blocks = 0;
    if (device_id >= 0 && device_id < 16) {
        grid_blocks = cached_grid[variant][device_id].load(std::memory_order_acquire);
    }
    if (grid_blocks <= 0) {
        int bpsm = 0;
        const ult_status_t qs = query_coop_for_kernel(
            fn, static_cast<int>(kV2BlockThreads), 0u, device_id, &grid_blocks, &bpsm);
        if (qs != ULT_OK) return qs;
        if (device_id >= 0 && device_id < 16) {
            cached_grid[variant][device_id].store(grid_blocks, std::memory_order_release);
        }
    }

    const UltMegaOp* d_ops_arg = params->d_ops;
    int              n_ops_arg = params->num_ops;
    int              pos_arg   = position;
    uint32_t*        bar_arg   = d_barrier_counter;

    void* kernel_args[] = {
        const_cast<void*>(static_cast<const void*>(&d_ops_arg)),
        static_cast<void*>(&n_ops_arg),
        static_cast<void*>(&pos_arg),
        static_cast<void*>(&bar_arg)
    };

    const cudaError_t err = cudaLaunchCooperativeKernel(
        fn,
        dim3(static_cast<unsigned int>(grid_blocks), 1u, 1u),
        dim3(kV2BlockThreads, 1u, 1u),
        kernel_args,
        0u,
        static_cast<cudaStream_t>(stream));
    return (err == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_megakernel_decode_step_v1_ref(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    void*       stream
) {
    (void)workspace;
    if (layer_params == nullptr || num_layers <= 0 || position < 0) {
        return ULT_ERR_INVALID_ARG;
    }
    const auto* params = static_cast<const UltMegaDecodeParams*>(layer_params);
    if (params->d_ops == nullptr || params->num_ops <= 0 || params->hidden_dim <= 0) {
        return ULT_ERR_INVALID_ARG;
    }
    int device_id = 0;
    if (cudaGetDevice(&device_id) != cudaSuccess) return ULT_ERR_CUDA;

    static std::atomic<int> cached_grid_v1[16];
    int grid_blocks = 0;
    if (device_id >= 0 && device_id < 16) {
        grid_blocks = cached_grid_v1[device_id].load(std::memory_order_acquire);
    }
    if (grid_blocks <= 0) {
        int bpsm = 0;
        const ult_status_t qs = query_coop_for_kernel(
            reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v1_ref),
            static_cast<int>(kBlockThreads),
            static_cast<size_t>(kPagedSmemBytes),
            device_id, &grid_blocks, &bpsm);
        if (qs != ULT_OK) return qs;
        if (device_id >= 0 && device_id < 16) {
            cached_grid_v1[device_id].store(grid_blocks, std::memory_order_release);
        }
    }

    const UltMegaOp* d_ops_arg = params->d_ops;
    int              n_ops_arg = params->num_ops;
    int              pos_arg   = position;
    void* kernel_args[] = {
        const_cast<void*>(static_cast<const void*>(&d_ops_arg)),
        static_cast<void*>(&n_ops_arg),
        static_cast<void*>(&pos_arg)
    };
    const cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(ult_persistent_decode_megakernel_v1_ref),
        dim3(static_cast<unsigned int>(grid_blocks), 1u, 1u),
        dim3(kBlockThreads, 1u, 1u),
        kernel_args,
        static_cast<size_t>(kPagedSmemBytes),
        static_cast<cudaStream_t>(stream));
    return (err == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* namespace megakernel */
} /* namespace ult */

extern "C" {

ULT_API ult_status_t ult_megakernel_decode_step(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    void*       stream
) {
    /* Default public C API routes to Megakernel v2 (cg::grid.sync() barrier, 8K act cache, zero dyn SMEM). */
    return ult::megakernel::ult_megakernel_decode_step_v2(
        layer_params, workspace, num_layers, position, nullptr, 0, stream);
}

} /* extern "C" */
