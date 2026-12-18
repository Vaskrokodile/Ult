#include "ult/megakernel/persistent_decode.cuh"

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
#include "ult/quant/w4a16_lop3.cuh"
#include "ult/ult_c_api.h"

namespace cg = cooperative_groups;

namespace ult {
namespace megakernel {
namespace {

__device__ __forceinline__ void prefetch_bytes_async(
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

__device__ __forceinline__ uint4 load_bf16x8_as_xh2(const uint16_t* __restrict__ x_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint4 xv = ult::ptx::ldg_u4(x_bf16);
#else
    const uint4 xv = *reinterpret_cast<const uint4*>(x_bf16);
#endif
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
    const uint4&                  packed,
    const uint4* __restrict__     s_act_h2,
    const uint16_t* __restrict__  x_bf16,
    uint32_t                      group_idx,
    bool                          use_act_cache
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

__device__ __forceinline__ void exec_rmsnorm(
    const UltMegaOp&         op,
    uint32_t                 bid,
    uint32_t                 tid,
    float* __restrict__      s_reduce
) {
    if (bid != 0u) {
        return;
    }

    const uint32_t        dim_k = op.dim_k;
    const float           eps   = op.scalar_f32;
    const uint16_t* const x     = static_cast<const uint16_t*>(op.src_a);
    const uint16_t* const w     = static_cast<const uint16_t*>(op.src_b);
    uint16_t* const       out   = static_cast<uint16_t*>(op.dst);

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < dim_k; i += kBlockThreads) {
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
        float val = (lane_id < kWarpsPerBlock) ? s_reduce[lane_id] : 0.0f;
        val = ult::warp_reduce_sum(val);
        if (lane_id == 0u) {
            s_reduce[0] = rsqrtf(val / static_cast<float>(dim_k) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_reduce[0];
    for (uint32_t i = tid; i < dim_k; i += kBlockThreads) {
        const float v = ult::bf16_to_f32(x[i]);
        const float g = ult::bf16_to_f32(w[i]);
        out[i] = ult::f32_to_bf16(v * inv_rms * g);
    }
}

__device__ __forceinline__ void exec_w4a16_gemv(
    const UltMegaOp&            op,
    uint32_t                    bid,
    uint32_t                    num_blocks,
    uint32_t                    tid,
    UltMegaSmemPages*           pages,
    uint4* __restrict__         s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t num_groups = dim_k / kW4GroupSize;

    const uint32_t rows_per_block = (dim_m + num_blocks - 1u) / num_blocks;
    const uint32_t row_begin      = bid * rows_per_block;
    if (row_begin >= dim_m) {
        return;
    }
    const uint32_t row_end   = (row_begin + rows_per_block < dim_m)
                                   ? (row_begin + rows_per_block)
                                   : dim_m;
    const uint32_t block_rows = row_end - row_begin;

    const uint16_t* const x_bf16 = static_cast<const uint16_t*>(op.src_a);
    const uint8_t* const  w_q4   = static_cast<const uint8_t*>(op.src_b);
    const uint16_t* const scales = static_cast<const uint16_t*>(op.src_c);
    uint16_t* const       dst    = static_cast<uint16_t*>(op.dst);

    const bool use_act_cache = (dim_k <= kActCacheElems);
    if (use_act_cache) {
        const uint32_t num_xwords = dim_k >> 3;
        for (uint32_t w = tid; w < num_xwords; w += kBlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    /* Defensive guard: if a single row exceeds kPageBytes (dim_k > 32768), stream directly from global */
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
                const float scale = ult::bf16_to_f32(__ldg(row_scales + g));
                const float g_dot = dot_w4_group32_lop3(packed, s_act_h2, x_bf16, g, use_act_cache);
                acc = fmaf(g_dot, scale, acc);
            }
            acc = ult::warp_reduce_sum(acc);
            if (lane_id == 0u) {
                dst[global_row] = ult::f32_to_bf16(acc);
            }
        }
        return;
    }

    uint32_t tile_rows = kPageBytes / row_bytes;
    if (tile_rows > kWarpsPerBlock) {
        tile_rows = kWarpsPerBlock;
    }

    const uint32_t num_tiles = (block_rows + tile_rows - 1u) / tile_rows;

    /* Prologue: async prefetch tile 0 into page 0 */
    {
        const uint32_t rows_t0 = (tile_rows < block_rows) ? tile_rows : block_rows;
        const size_t   g_off   = static_cast<size_t>(row_begin) * row_bytes;
        prefetch_bytes_async(pages->page[0], w_q4 + g_off, rows_t0 * row_bytes, tid);
    }

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        const uint32_t stage        = tile & 1u;
        const uint32_t tile_row_off = tile * tile_rows;
        const uint32_t rows_in_tile =
            (tile_row_off + tile_rows <= block_rows) ? tile_rows : (block_rows - tile_row_off);

        /* Overlap next tile prefetch into opposite SMEM page */
        if (tile + 1u < num_tiles) {
            const uint32_t next_off  = (tile + 1u) * tile_rows;
            const uint32_t next_rows =
                (next_off + tile_rows <= block_rows) ? tile_rows : (block_rows - next_off);
            const size_t g_next_off  = static_cast<size_t>(row_begin + next_off) * row_bytes;
            prefetch_bytes_async(
                pages->page[stage ^ 1u],
                w_q4 + g_next_off,
                next_rows * row_bytes,
                tid);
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
            const uint16_t* const row_scales =
                scales + static_cast<size_t>(global_row) * num_groups;

            float acc = 0.0f;
            for (uint32_t g = lane_id; g < num_groups; g += 32u) {
                const uint4 packed = row_q4_v4[g];
                const float scale  = ult::bf16_to_f32(__ldg(row_scales + g));
                const float g_dot  = dot_w4_group32_lop3(
                    packed, s_act_h2, x_bf16, g, use_act_cache);
                acc = fmaf(g_dot, scale, acc);
            }

            acc = ult::warp_reduce_sum(acc);
            if (lane_id == 0u) {
                dst[global_row] = ult::f32_to_bf16(acc);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void exec_swiglu_mlp(
    const UltMegaOp&            op,
    uint32_t                    bid,
    uint32_t                    num_blocks,
    uint32_t                    tid,
    UltMegaSmemPages*           pages,
    uint4* __restrict__         s_act_h2
) {
    const uint32_t dim_m      = op.dim_m;
    const uint32_t dim_k      = op.dim_k;
    const uint32_t row_bytes  = dim_k >> 1;
    const uint32_t pair_bytes = row_bytes << 1; /* gate + up interleaved */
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
        for (uint32_t w = tid; w < num_xwords; w += kBlockThreads) {
            s_act_h2[w] = load_bf16x8_as_xh2(x_bf16 + (w << 3));
        }
    }

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    /* Defensive guard: if a single gate+up pair exceeds kPageBytes (dim_k > 16384), stream from global */
    if (pair_bytes > kPageBytes) {
        __syncthreads();
        for (uint32_t r = warp_id; r < block_rows; r += kWarpsPerBlock) {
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
        return;
    }

    uint32_t tile_pairs = kPageBytes / pair_bytes;
    if (tile_pairs > kWarpsPerBlock) {
        tile_pairs = kWarpsPerBlock;
    }

    const uint32_t num_tiles = (block_rows + tile_pairs - 1u) / tile_pairs;

    /* Prologue: prefetch tile 0 into page 0 */
    {
        const uint32_t pairs_t0 = (tile_pairs < block_rows) ? tile_pairs : block_rows;
        const size_t   g_off    = static_cast<size_t>(row_begin) * pair_bytes;
        prefetch_bytes_async(pages->page[0], w_gu + g_off, pairs_t0 * pair_bytes, tid);
    }

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        const uint32_t stage         = tile & 1u;
        const uint32_t tile_pair_off = tile * tile_pairs;
        const uint32_t pairs_in_tile =
            (tile_pair_off + tile_pairs <= block_rows) ? tile_pairs : (block_rows - tile_pair_off);

        if (tile + 1u < num_tiles) {
            const uint32_t next_off   = (tile + 1u) * tile_pairs;
            const uint32_t next_pairs =
                (next_off + tile_pairs <= block_rows) ? tile_pairs : (block_rows - next_off);
            const size_t g_next_off   = static_cast<size_t>(row_begin + next_off) * pair_bytes;
            prefetch_bytes_async(
                pages->page[stage ^ 1u],
                w_gu + g_next_off,
                next_pairs * pair_bytes,
                tid);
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

            const size_t          scale_pair_base = static_cast<size_t>(global_row) * 2u * num_groups;
            const uint16_t* const gate_scales     = s_gu + scale_pair_base;
            const uint16_t* const up_scales       = s_gu + scale_pair_base + num_groups;

            float gate_acc = 0.0f;
            float up_acc   = 0.0f;
            for (uint32_t g = lane_id; g < num_groups; g += 32u) {
                const float g_dot = dot_w4_group32_lop3(
                    gate_v4[g], s_act_h2, x_bf16, g, use_act_cache);
                const float u_dot = dot_w4_group32_lop3(
                    up_v4[g], s_act_h2, x_bf16, g, use_act_cache);
                gate_acc = fmaf(g_dot, ult::bf16_to_f32(__ldg(gate_scales + g)), gate_acc);
                up_acc   = fmaf(u_dot, ult::bf16_to_f32(__ldg(up_scales + g)),   up_acc);
            }

            gate_acc = ult::warp_reduce_sum(gate_acc);
            up_acc   = ult::warp_reduce_sum(up_acc);
            if (lane_id == 0u) {
                dst[global_row] = ult::f32_to_bf16(ult::silu_exact(gate_acc) * up_acc);
            }
        }
        __syncthreads();
    }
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
    const float           scale = (op.scalar_f32 == 0.0f) ? 1.0f : op.scalar_f32;

    for (uint32_t i = global_tid; i < dim_k; i += global_stride) {
        const float va = ult::bf16_to_f32(a[i]);
        const float vb = ult::bf16_to_f32(b[i]);
        dst[i] = ult::f32_to_bf16(fmaf(scale, vb, va));
    }
}

} /* namespace */

/* =========================================================================
 * Single-Launch Persistent Cooperative Decode Megakernel (sm_86+)
 * ========================================================================= */
__global__ void __launch_bounds__(kBlockThreads, 1)
ult_persistent_decode_megakernel(
    const UltMegaOp* __restrict__ d_ops,
    int                           num_ops,
    int                           position
) {
    extern __shared__ uint8_t raw_smem[];
    UltMegaSmemPages* const pages = reinterpret_cast<UltMegaSmemPages*>(raw_smem);

    __shared__ uint4 s_act_h2[kActCacheElems / 8u];
    __shared__ float s_reduce[32];

    const cg::grid_group grid          = cg::this_grid();
    const uint32_t       bid           = blockIdx.x;
    const uint32_t       num_blocks    = gridDim.x;
    const uint32_t       tid           = threadIdx.x;
    const uint32_t       global_tid    = bid * kBlockThreads + tid;
    const uint32_t       global_stride = num_blocks * kBlockThreads;

    for (int pc = 0; pc < num_ops; ++pc) {
        const UltMegaOp op = d_ops[pc];
        if (op.op_type == ULT_MEGA_OP_END) {
            break;
        }

        switch (op.op_type) {
            case ULT_MEGA_OP_RMSNORM:
                exec_rmsnorm(op, bid, tid, s_reduce);
                break;

            case ULT_MEGA_OP_W4A16_GEMV:
                exec_w4a16_gemv(op, bid, num_blocks, tid, pages, s_act_h2);
                break;

            case ULT_MEGA_OP_SHORTCONV_L7:
                exec_shortconv_l7(op, position, global_tid, global_stride);
                break;

            case ULT_MEGA_OP_RESIDUAL_ADD:
                exec_residual_add(op, global_tid, global_stride);
                break;

            case ULT_MEGA_OP_SWIGLU_MLP:
                exec_swiglu_mlp(op, bid, num_blocks, tid, pages, s_act_h2);
                break;

            default:
                break;
        }

        if ((op.flags & ULT_MEGA_FLAG_NO_SYNC_AFTER) == 0u) {
            grid.sync();
        }
    }
}

ULT_API ult_status_t query_cooperative_grid_blocks(
    int  device_id,
    int* out_grid_blocks,
    int* out_blocks_per_sm
) {
    if (out_grid_blocks == nullptr || out_blocks_per_sm == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess ||
        device_id < 0 || device_id >= dev_count) {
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
    if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess ||
        num_sms <= 0) {
        return ULT_ERR_CUDA;
    }

    int max_blocks_per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm,
            ult_persistent_decode_megakernel,
            static_cast<int>(kBlockThreads),
            static_cast<size_t>(kPagedSmemBytes)) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    if (max_blocks_per_sm <= 0) {
        return ULT_ERR_UNSUPPORTED;
    }

    *out_blocks_per_sm = max_blocks_per_sm;
    *out_grid_blocks   = num_sms * max_blocks_per_sm;
    return ULT_OK;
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
    (void)workspace;

    if (layer_params == nullptr || num_layers <= 0 || position < 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const auto* params = static_cast<const UltMegaDecodeParams*>(layer_params);
    if (params->d_ops == nullptr || params->num_ops <= 0 || params->hidden_dim <= 0) {
        return ULT_ERR_INVALID_ARG;
    }

    int device_id = 0;
    if (cudaGetDevice(&device_id) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    static int cached_grid_blocks[16] = {0};
    int grid_blocks = 0;
    if (device_id >= 0 && device_id < 16 && cached_grid_blocks[device_id] > 0) {
        grid_blocks = cached_grid_blocks[device_id];
    } else {
        int blocks_per_sm = 0;
        const ult_status_t q_status = ult::megakernel::query_cooperative_grid_blocks(
            device_id, &grid_blocks, &blocks_per_sm);
        if (q_status != ULT_OK) {
            return q_status;
        }
        if (device_id >= 0 && device_id < 16) {
            cached_grid_blocks[device_id] = grid_blocks;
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

    const dim3 grid_dim(static_cast<unsigned int>(grid_blocks), 1u, 1u);
    const dim3 block_dim(ult::megakernel::kBlockThreads, 1u, 1u);
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    const cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(ult::megakernel::ult_persistent_decode_megakernel),
        grid_dim,
        block_dim,
        kernel_args,
        static_cast<size_t>(ult::megakernel::kPagedSmemBytes),
        cu_stream
    );
    if (err != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    return ULT_OK;
}

} /* extern "C" */
