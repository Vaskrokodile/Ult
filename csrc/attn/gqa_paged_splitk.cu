#include "ult/attn/gqa_splitk.cuh"
#include "ult/ult_c_api.h"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ult {
namespace attn {

__device__ __forceinline__ int32_t safe_dp4a_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::dp4a_s32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint4 safe_ldg_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ult::ptx::ldg_u4(ptr);
#else
    (void)ptr;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = ult::warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    float m = (tid < 8) ? smem[tid] : -1.0e38f;
    if (warp == 0) {
        m = ult::warp_reduce_max(m);
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    return smem[0];
}

/* Helper removed (unused) */

/* =========================================================================
 * Kernel 1: Non-Divergent RoPE + Symmetric INT8 Paged KV Cache Write
 * Grid: (num_q_heads + num_kv_heads), Block: (256)
 * ZERO divergent __syncthreads(): all 256 threads execute every barrier.
 * ========================================================================= */
__global__ void rope_kv_write_i8_kernel(
    const uint16_t* __restrict__ q_in_bf16,
    const uint16_t* __restrict__ k_in_bf16,
    const uint16_t* __restrict__ v_in_bf16,
    const float*    __restrict__ rope_cos,
    const float*    __restrict__ rope_sin,
    const int32_t*  __restrict__ block_table,
    uint16_t*       __restrict__ q_out_bf16,
    int8_t*         __restrict__ k_cache_i8,
    int8_t*         __restrict__ v_cache_i8,
    float*          __restrict__ k_scale_f32,
    float*          __restrict__ v_scale_f32,
    int                          num_q_heads,
    int                          num_kv_heads,
    int                          head_dim,
    int                          rope_dim,
    int                          page_size,
    int                          pos
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int d      = static_cast<int>(threadIdx.x);
    const int half_r = rope_dim >> 1;

    const int64_t rope_base = static_cast<int64_t>(pos) * static_cast<int64_t>(half_r);
    const float* cos_row = rope_cos + rope_base;
    const float* sin_row = rope_sin + rope_base;

    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const bool is_q  = (blk < num_q_heads);
    const int  kh    = blk - num_q_heads;
    const bool valid = (d < head_dim);

    /* Stage 1: Load Q or K into shared memory (no early return before __syncthreads!) */
    if (valid) {
        if (is_q) {
            const int64_t off = static_cast<int64_t>(blk) * head_dim + d;
            smem_vec[d] = ult::bf16_to_f32(q_in_bf16[off]);
        } else {
            const int64_t off = static_cast<int64_t>(kh) * head_dim + d;
            smem_vec[d] = ult::bf16_to_f32(k_in_bf16[off]);
        }
    } else {
        smem_vec[d] = 0.0f;
    }
    __syncthreads();

    /* Stage 2: Apply RoPE non-divergently across all threads */
    float rot_val = 0.0f;
    if (valid) {
        rot_val = smem_vec[d];
        if (d < rope_dim) {
            if (d < half_r) {
                rot_val = smem_vec[d] * cos_row[d] - smem_vec[d + half_r] * sin_row[d];
            } else {
                const int j = d - half_r;
                rot_val = smem_vec[j] * sin_row[j] + smem_vec[d] * cos_row[j];
            }
        }
    }

    /* Stage 3: Write Q directly OR quantize K & V into INT8 paged KV cache.
     * Notice block_reduce_max_256 runs unconditionally for ALL threads in the block! */
    const float k_amax = block_reduce_max_256(valid ? fabsf(rot_val) : 0.0f, smem_red);

    float v_val = 0.0f;
    if (!is_q && valid) {
        const int64_t v_off = static_cast<int64_t>(kh) * head_dim + d;
        v_val = ult::bf16_to_f32(v_in_bf16[v_off]);
    }
    const float v_amax = block_reduce_max_256((!is_q && valid) ? fabsf(v_val) : 0.0f, smem_red);

    if (is_q) {
        if (valid) {
            const int64_t off = static_cast<int64_t>(blk) * head_dim + d;
            q_out_bf16[off] = ult::f32_to_bf16(rot_val);
        }
    } else {
        const int64_t page_idx = static_cast<int64_t>(block_table[pos / page_size]);
        const int64_t page_off = static_cast<int64_t>(pos % page_size);
        const int64_t kv_slot  = (page_idx * static_cast<int64_t>(page_size) + page_off)
                                 * static_cast<int64_t>(num_kv_heads) + static_cast<int64_t>(kh);

        const float k_sc  = fmaxf(k_amax * (1.0f / 127.0f), 1.0e-8f);
        const float v_sc  = fmaxf(v_amax * (1.0f / 127.0f), 1.0e-8f);
        const float inv_k = 1.0f / k_sc;
        const float inv_v = 1.0f / v_sc;

        if (valid) {
            int kq = __float2int_rn(rot_val * inv_k);
            kq = (kq > 127) ? 127 : ((kq < -127) ? -127 : kq);
            int vq = __float2int_rn(v_val * inv_v);
            vq = (vq > 127) ? 127 : ((vq < -127) ? -127 : vq);

            const int64_t elem_off = kv_slot * static_cast<int64_t>(head_dim) + d;
            k_cache_i8[elem_off] = static_cast<int8_t>(kq);
            v_cache_i8[elem_off] = static_cast<int8_t>(vq);
        }
        if (d == 0) {
            k_scale_f32[kv_slot] = k_sc;
            v_scale_f32[kv_slot] = v_sc;
        }
    }
}

/* =========================================================================
 * Kernel 2A: GQA-Shared Split-KV LDG.E.128 + 4x __dp4a INT8 Paged Decode (Stage 1)
 *   - Grid:  (num_kv_heads, num_splits)
 *   - Block: (256) = 8 warps (each warp = 1 Q head; 4 sub-warps of 8 lanes)
 *   - Sub-warp of 8 lanes covers HEAD_DIM via HEAD_DIM/8 bytes/lane:
 *       HEAD_DIM=64  -> 2x int32 (2x dp4a)
 *       HEAD_DIM=128 -> 4x int32 = uint4 (4x dp4a)
 *       HEAD_DIM=256 -> 8x int32 = 2x uint4 (8x dp4a)
 *   - Lossless Softmax V-Skip: skips V dequant+FMA when (score - m_i) < -18.0f
 * ========================================================================= */
template <int HEAD_DIM>
__global__ void gqa_paged_splitk_stage1_i8_kernel(
    const uint16_t* __restrict__ q_bf16,
    const int8_t*   __restrict__ k_cache_i8,
    const int8_t*   __restrict__ v_cache_i8,
    const float*    __restrict__ k_scale_f32,
    const float*    __restrict__ v_scale_f32,
    const int32_t*  __restrict__ block_table,
    float*          __restrict__ partial_out,
    float*          __restrict__ partial_m,
    float*          __restrict__ partial_l,
    int                          num_q_heads,
    int                          num_kv_heads,
    int                          page_size,
    int                          seq_len,
    int                          num_splits,
    float                        scale
) {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256,
                  "HEAD_DIM must be 64, 128, or 256");

    constexpr int TILE_T      = 16;
    constexpr int WORDS_PER_D = HEAD_DIM / 4;     /* int32 words per token vector */
    constexpr int U4_PER_D    = HEAD_DIM / 16;    /* uint4 loads per token vector */
    constexpr int ELEMS_LANE  = HEAD_DIM / 8;     /* int8 elements per sub-warp lane */
    constexpr int WORDS_LANE  = ELEMS_LANE / 4;   /* int32 words per sub-warp lane */

    const int kh        = static_cast<int>(blockIdx.x);
    const int sp        = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;               /* 0..7 */
    const int lane      = tid & 31;               /* 0..31 */
    const int sw        = lane >> 3;              /* 0..3 (4 sub-warps per warp) */
    const int sl        = lane & 7;               /* 0..7 (8 lanes per sub-warp) */
    const int gqa_ratio = num_q_heads / num_kv_heads;

    const int chunk   = (seq_len + num_splits - 1) / num_splits;
    const int t_start = sp * chunk;
    const int t_end   = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

    __shared__ uint32_t sm_k[TILE_T][WORDS_PER_D];
    __shared__ uint32_t sm_v[TILE_T][WORDS_PER_D];
    __shared__ float    sm_ks[TILE_T];
    __shared__ float    sm_vs[TILE_T];
    __shared__ int32_t  sm_q_i32[8][WORDS_PER_D];
    __shared__ float    sm_q_sc[8];

    /* Loop over Q-head chunks of 8 in this GQA group */
    for (int q_base = 0; q_base < gqa_ratio; q_base += 8) {
        const int  q_local = q_base + warp_id;
        const bool q_valid = (q_local < gqa_ratio);
        const int  qh      = kh * gqa_ratio + (q_valid ? q_local : 0);

        /* Step 1: Quantize Q head to symmetric INT8 inside warp (all 32 lanes active) */
        float q_amax = 0.0f;
        float q_reg[HEAD_DIM / 32];
        #pragma unroll
        for (int i = 0; i < HEAD_DIM / 32; ++i) {
            const int d = lane + i * 32;
            const float v = q_valid
                ? ult::bf16_to_f32(q_bf16[static_cast<int64_t>(qh) * HEAD_DIM + d])
                : 0.0f;
            q_reg[i] = v;
            q_amax   = fmaxf(q_amax, fabsf(v));
        }
        q_amax = ult::warp_reduce_max(q_amax);
        const float q_sc   = fmaxf(q_amax * (1.0f / 127.0f), 1.0e-8f);
        const float inv_qs = 1.0f / q_sc;

        /* Pack quantized Q into sm_q_i32[warp_id][0..WORDS_PER_D-1] */
        #pragma unroll
        for (int i = 0; i < HEAD_DIM / 32; ++i) {
            const int d = lane + i * 32;
            int qi = __float2int_rn(q_reg[i] * inv_qs);
            qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            const unsigned int b0 = static_cast<unsigned int>(qi & 0xFF);
            const unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
            const unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
            if ((lane & 3) == 0) {
                sm_q_i32[warp_id][d >> 2] = static_cast<int32_t>(
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
        if (lane == 0) {
            sm_q_sc[warp_id] = q_sc * scale;
        }
        __syncthreads();

        /* Load this sub-warp lane's Q slice into registers ONCE */
        int32_t q_lane[WORDS_LANE];
        #pragma unroll
        for (int w = 0; w < WORDS_LANE; ++w) {
            q_lane[w] = sm_q_i32[warp_id][sl * WORDS_LANE + w];
        }
        const float q_eff_scale = sm_q_sc[warp_id];

        float m_i = -1.0e30f;
        float l_i = 0.0f;
        float acc[ELEMS_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_LANE; ++e) {
            acc[e] = 0.0f;
        }

        /* Step 2: Stream paged KV tiles via LDG.E.128 (ult::ptx::ldg_u4) */
        for (int t_tile = t_start; t_tile < t_end; t_tile += TILE_T) {
            const int tile_len = (t_tile + TILE_T < t_end) ? TILE_T : (t_end - t_tile);

            /* Cooperative LDG.E.128 load of K and V for TILE_T tokens */
            constexpr int TOTAL_U4 = TILE_T * U4_PER_D;
            for (int idx = tid; idx < TOTAL_U4 * 2; idx += 256) {
                const bool load_v = (idx >= TOTAL_U4);
                const int  lin    = load_v ? (idx - TOTAL_U4) : idx;
                const int  t_loc  = lin / U4_PER_D;
                const int  u4_i   = lin - t_loc * U4_PER_D;
                if (t_loc < tile_len) {
                    const int tok = t_tile + t_loc;
                    const int64_t page_id  = static_cast<int64_t>(block_table[tok / page_size]);
                    const int64_t page_off = static_cast<int64_t>(tok % page_size);
                    const int64_t kv_slot  = (page_id * static_cast<int64_t>(page_size) + page_off)
                                             * static_cast<int64_t>(num_kv_heads)
                                             + static_cast<int64_t>(kh);
                    const int64_t byte_off = kv_slot * static_cast<int64_t>(HEAD_DIM)
                                             + static_cast<int64_t>(u4_i) * 16;
                    if (!load_v) {
                        const uint4 kv = safe_ldg_u4(k_cache_i8 + byte_off);
                        sm_k[t_loc][u4_i * 4 + 0] = kv.x;
                        sm_k[t_loc][u4_i * 4 + 1] = kv.y;
                        sm_k[t_loc][u4_i * 4 + 2] = kv.z;
                        sm_k[t_loc][u4_i * 4 + 3] = kv.w;
                        if (u4_i == 0) {
                            sm_ks[t_loc] = __ldg(k_scale_f32 + kv_slot);
                        }
                    } else {
                        const uint4 vv = safe_ldg_u4(v_cache_i8 + byte_off);
                        sm_v[t_loc][u4_i * 4 + 0] = vv.x;
                        sm_v[t_loc][u4_i * 4 + 1] = vv.y;
                        sm_v[t_loc][u4_i * 4 + 2] = vv.z;
                        sm_v[t_loc][u4_i * 4 + 3] = vv.w;
                        if (u4_i == 0) {
                            sm_vs[t_loc] = __ldg(v_scale_f32 + kv_slot);
                        }
                    }
                }
            }
            __syncthreads();

            /* Step 3: 4x __dp4a Q.K + sub-warp-8 reduction + lossless V-skip */
            for (int t0 = 0; t0 < tile_len; t0 += 4) {
                const int  ti    = t0 + sw;
                const bool valid = q_valid && (ti < tile_len);

                int32_t dot = 0;
                if (valid) {
                    #pragma unroll
                    for (int w = 0; w < WORDS_LANE; ++w) {
                        const int32_t kw = static_cast<int32_t>(sm_k[ti][sl * WORDS_LANE + w]);
                        dot = safe_dp4a_s32(q_lane[w], kw, dot);
                    }
                }

                /* Unconditional full-mask sub-warp-8 reduction across all 32 lanes */
                const float part  = valid ? (static_cast<float>(dot) * q_eff_scale * sm_ks[ti]) : 0.0f;
                const float score = ult::subwarp8_reduce_sum(part);

                if (valid) {
                    /* Lossless Softmax V-Skip: exp(-18) < 1.53e-8 < 0.25 * FP32_EPS */
                    if (!(l_i > 0.0f && (score - m_i) < -18.0f)) {
                        const float m_new = fmaxf(m_i, score);
                        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                        const float p     = expf(score - m_new);
                        const float pv_sc = p * sm_vs[ti];

                        #pragma unroll
                        for (int w = 0; w < WORDS_LANE; ++w) {
                            const uint32_t vw = sm_v[ti][sl * WORDS_LANE + w];
                            const int8_t v0 = static_cast<int8_t>(vw & 0xFFu);
                            const int8_t v1 = static_cast<int8_t>((vw >> 8) & 0xFFu);
                            const int8_t v2 = static_cast<int8_t>((vw >> 16) & 0xFFu);
                            const int8_t v3 = static_cast<int8_t>((vw >> 24) & 0xFFu);
                            acc[w * 4 + 0] = fmaf(alpha, acc[w * 4 + 0], pv_sc * static_cast<float>(v0));
                            acc[w * 4 + 1] = fmaf(alpha, acc[w * 4 + 1], pv_sc * static_cast<float>(v1));
                            acc[w * 4 + 2] = fmaf(alpha, acc[w * 4 + 2], pv_sc * static_cast<float>(v2));
                            acc[w * 4 + 3] = fmaf(alpha, acc[w * 4 + 3], pv_sc * static_cast<float>(v3));
                        }

                        l_i = fmaf(alpha, l_i, p);
                        m_i = m_new;
                    }
                }
            }
            __syncthreads();
        }

        /* Step 4: Merge the 4 sub-warps (sw = 0..3) into sw == 0 using full-mask XOR shuffles */
        #pragma unroll
        for (int off = 16; off >= 8; off >>= 1) {
            const float o_m = __shfl_xor_sync(0xffffffffu, m_i, off);
            const float o_l = __shfl_xor_sync(0xffffffffu, l_i, off);
            const float m_new = fmaxf(m_i, o_m);
            const float w_self = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float w_oth  = (o_l > 0.0f) ? expf(o_m - m_new) : 0.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS_LANE; ++e) {
                const float o_a = __shfl_xor_sync(0xffffffffu, acc[e], off);
                acc[e] = acc[e] * w_self + o_a * w_oth;
            }
            l_i = l_i * w_self + o_l * w_oth;
            m_i = m_new;
        }

        /* Write split partial output from sub-warp 0 */
        if (q_valid && sw == 0) {
            const int64_t p_slot = static_cast<int64_t>(qh) * static_cast<int64_t>(num_splits)
                                   + static_cast<int64_t>(sp);
            float* dst = partial_out + p_slot * static_cast<int64_t>(HEAD_DIM) + sl * ELEMS_LANE;
            #pragma unroll
            for (int e = 0; e < ELEMS_LANE; ++e) {
                dst[e] = acc[e];
            }
            if (sl == 0) {
                partial_m[p_slot] = m_i;
                partial_l[p_slot] = l_i;
            }
        }
        __syncthreads();
    }
}

/* =========================================================================
 * Kernel 2B: Stage 2 Online Softmax Combine across num_splits -> BF16
 * Grid: (num_q_heads), Block: (256)
 * ========================================================================= */
__global__ void gqa_paged_splitk_stage2_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    uint16_t*    __restrict__ out_bf16,
    int                       head_dim,
    int                       num_splits
) {
    const int qh = static_cast<int>(blockIdx.x);
    const int d  = static_cast<int>(threadIdx.x);
    if (d >= head_dim) {
        return;
    }

    float m_max = -1.0e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const int64_t idx = static_cast<int64_t>(qh) * static_cast<int64_t>(num_splits) + sp;
        const float l = __ldg(partial_l + idx);
        if (l > 0.0f) {
            m_max = fmaxf(m_max, __ldg(partial_m + idx));
        }
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const int64_t idx = static_cast<int64_t>(qh) * static_cast<int64_t>(num_splits) + sp;
        const float l = __ldg(partial_l + idx);
        if (l > 0.0f) {
            const float w = expf(__ldg(partial_m + idx) - m_max);
            l_sum += l * w;
            acc = fmaf(__ldg(partial_out + idx * static_cast<int64_t>(head_dim) + d), w, acc);
        }
    }

    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    out_bf16[static_cast<int64_t>(qh) * static_cast<int64_t>(head_dim) + d] = ult::f32_to_bf16(val);
}

/* =========================================================================
 * Kernel 3A: 64-Token Super-Page Quest Envelope Builder
 * Grid: (num_super_pages, num_kv_heads), Block: (256)
 * Conservative floor(min)/ceil(max) quantization ensures exact upper bound.
 * ========================================================================= */
__global__ void quest_build_bounds_64_kernel(
    const int8_t*  __restrict__ k_cache_i8,
    const float*   __restrict__ k_scale_f32,
    const int32_t* __restrict__ block_table,
    int8_t*        __restrict__ k_min_i8,
    int8_t*        __restrict__ k_max_i8,
    float*         __restrict__ k_sp_scale_f32,
    int                         num_kv_heads,
    int                         head_dim,
    int                         page_size,
    int                         seq_len
) {
    const int sp = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(threadIdx.x);

    const int t0 = sp * 64;
    const int t1 = (t0 + 64 < seq_len) ? (t0 + 64) : seq_len;

    const bool valid = (d < head_dim) && (t0 < t1);
    float mn = 1.0e30f;
    float mx = -1.0e30f;

    if (valid) {
        for (int tok = t0; tok < t1; ++tok) {
            const int64_t page_id  = static_cast<int64_t>(block_table[tok / page_size]);
            const int64_t page_off = static_cast<int64_t>(tok % page_size);
            const int64_t kv_slot  = (page_id * static_cast<int64_t>(page_size) + page_off)
                                     * static_cast<int64_t>(num_kv_heads)
                                     + static_cast<int64_t>(kh);
            const float sc = __ldg(k_scale_f32 + kv_slot);
            const float kv = static_cast<float>(__ldg(
                k_cache_i8 + kv_slot * static_cast<int64_t>(head_dim) + d)) * sc;
            mn = fminf(mn, kv);
            mx = fmaxf(mx, kv);
        }
    } else {
        mn = 0.0f;
        mx = 0.0f;
    }

    __shared__ float smem_red[8];
    const float local_amax = valid ? fmaxf(fabsf(mn), fabsf(mx)) : 0.0f;
    const float amax       = block_reduce_max_256(local_amax, smem_red);
    const float sp_sc      = fmaxf(amax * (1.0f / 127.0f), 1.0e-8f);
    const float inv_sc     = 1.0f / sp_sc;

    const int64_t sp_slot = static_cast<int64_t>(sp) * static_cast<int64_t>(num_kv_heads)
                            + static_cast<int64_t>(kh);
    if (d < head_dim) {
        int qmin = static_cast<int>(floorf(mn * inv_sc));
        int qmax = static_cast<int>(ceilf(mx * inv_sc));
        qmin = (qmin > 127) ? 127 : ((qmin < -127) ? -127 : qmin);
        qmax = (qmax > 127) ? 127 : ((qmax < -127) ? -127 : qmax);
        const int64_t out_off = sp_slot * static_cast<int64_t>(head_dim) + d;
        k_min_i8[out_off] = static_cast<int8_t>(qmin);
        k_max_i8[out_off] = static_cast<int8_t>(qmax);
    }
    if (d == 0) {
        k_sp_scale_f32[sp_slot] = sp_sc;
    }
}

/* =========================================================================
 * Kernel 3B: 64-Token Super-Page Quest Scout Scoring
 *   score(q, sp) = s_q * s_k * [ dp4a(q_pos, k_max) + dp4a(q_neg, k_min) ]
 *   Grid: (num_kv_heads, (num_super_pages + 7) / 8), Block: (256) = 8 warps
 *   Each warp scores one super-page across all Q heads in the GQA group!
 * ========================================================================= */
__global__ void quest_scout_score_64_kernel(
    const uint16_t* __restrict__ q_bf16,
    const int8_t*   __restrict__ k_min_i8,
    const int8_t*   __restrict__ k_max_i8,
    const float*    __restrict__ k_sp_scale_f32,
    float*          __restrict__ sp_scores_out,
    int                          num_q_heads,
    int                          num_kv_heads,
    int                          head_dim,
    int                          num_super_pages
) {
    const int kh        = static_cast<int>(blockIdx.x);
    const int sp_base   = static_cast<int>(blockIdx.y) * 8;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int words_d   = head_dim >> 2;

    /* Stage quantized q_pos and q_neg for up to 16 Q heads in SMEM */
    __shared__ int32_t sm_qpos[16][64];
    __shared__ int32_t sm_qneg[16][64];
    __shared__ float   sm_qsc[16];
    __shared__ float   sm_red[8];

    const int n_qh = (gqa_ratio <= 16) ? gqa_ratio : 16;
    for (int ql = 0; ql < n_qh; ++ql) {
        const int qh = kh * gqa_ratio + ql;
        const bool valid_d = (tid < head_dim);
        const float qv = valid_d
            ? ult::bf16_to_f32(q_bf16[static_cast<int64_t>(qh) * head_dim + tid])
            : 0.0f;
        const float amax = block_reduce_max_256(fabsf(qv), sm_red);
        const float sc   = fmaxf(amax * (1.0f / 127.0f), 1.0e-8f);
        int qi = __float2int_rn(qv / sc);
        qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);

        const int qp = (qi > 0) ? qi : 0;
        const int qn = (qi < 0) ? qi : 0;

        const unsigned int bp0 = static_cast<unsigned int>(qp & 0xFF);
        const unsigned int bp1 = __shfl_down_sync(0xffffffffu, bp0, 1);
        const unsigned int bp2 = __shfl_down_sync(0xffffffffu, bp0, 2);
        const unsigned int bp3 = __shfl_down_sync(0xffffffffu, bp0, 3);

        const unsigned int bn0 = static_cast<unsigned int>(qn & 0xFF);
        const unsigned int bn1 = __shfl_down_sync(0xffffffffu, bn0, 1);
        const unsigned int bn2 = __shfl_down_sync(0xffffffffu, bn0, 2);
        const unsigned int bn3 = __shfl_down_sync(0xffffffffu, bn0, 3);

        if (valid_d && ((tid & 3) == 0)) {
            sm_qpos[ql][tid >> 2] = static_cast<int32_t>(bp0 | (bp1 << 8) | (bp2 << 16) | (bp3 << 24));
            sm_qneg[ql][tid >> 2] = static_cast<int32_t>(bn0 | (bn1 << 8) | (bn2 << 16) | (bn3 << 24));
        }
        if (tid == 0) {
            sm_qsc[ql] = sc;
        }
        __syncthreads();
    }

    const int sp = sp_base + warp_id;
    if (sp >= num_super_pages) {
        return;
    }

    const int64_t sp_slot  = static_cast<int64_t>(sp) * static_cast<int64_t>(num_kv_heads)
                             + static_cast<int64_t>(kh);
    const int32_t* kmin_w  = reinterpret_cast<const int32_t*>(
        k_min_i8 + sp_slot * static_cast<int64_t>(head_dim));
    const int32_t* kmax_w  = reinterpret_cast<const int32_t*>(
        k_max_i8 + sp_slot * static_cast<int64_t>(head_dim));
    const float k_sc = __ldg(k_sp_scale_f32 + sp_slot);

    float best_score = -1.0e38f;
    for (int ql = 0; ql < n_qh; ++ql) {
        int32_t acc = 0;
        for (int w = lane; w < words_d; w += 32) {
            const int32_t kmax4 = __ldg(kmax_w + w);
            const int32_t kmin4 = __ldg(kmin_w + w);
            acc = safe_dp4a_s32(sm_qpos[ql][w], kmax4, acc);
            acc = safe_dp4a_s32(sm_qneg[ql][w], kmin4, acc);
        }
        const float tot = ult::warp_reduce_sum(static_cast<float>(acc)) * sm_qsc[ql] * k_sc;
        if (lane == 0) {
            best_score = fmaxf(best_score, tot);
        }
    }

    if (lane == 0) {
        sp_scores_out[static_cast<int64_t>(kh) * static_cast<int64_t>(num_super_pages) + sp] = best_score;
    }
}

/* =========================================================================
 * Kernel 3C: Quest Top-K Super-Page Selection (guarantees latest super-page)
 * Grid: (num_kv_heads), Block: (256)
 * ========================================================================= */
__global__ void quest_select_topk_pages_kernel(
    const float* __restrict__ sp_scores,
    int32_t*     __restrict__ top_pages_out,
    int                       num_super_pages,
    int                       top_k_pages
) {
    const int kh   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = sp_scores + static_cast<int64_t>(kh) * static_cast<int64_t>(num_super_pages);
    int32_t*     out = top_pages_out + static_cast<int64_t>(kh) * static_cast<int64_t>(top_k_pages);

    const int k_eff = (top_k_pages < num_super_pages) ? top_k_pages : num_super_pages;

    if (num_super_pages <= top_k_pages) {
        for (int i = tid; i < num_super_pages; i += 256) {
            out[i] = i;
        }
        return;
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int32_t s_picked[256];

    /* Always reserve slot 0 for the most recent super-page */
    if (tid == 0) {
        s_picked[0] = num_super_pages - 1;
        out[0]      = num_super_pages - 1;
    }
    __syncthreads();

    /* Iterative parallel block-argmax for remaining (k_eff - 1) pages */
    const int max_picks = (k_eff <= 256) ? k_eff : 256;
    for (int k = 1; k < max_picks; ++k) {
        float   best_v = -1.0e38f;
        int32_t best_i = -1;

        for (int sp = tid; sp < num_super_pages - 1; sp += 256) {
            bool already = false;
            for (int p = 1; p < k; ++p) {
                if (s_picked[p] == sp) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                const float v = __ldg(row + sp);
                if (v > best_v || (v == best_v && (best_i < 0 || sp < best_i))) {
                    best_v = v;
                    best_i = sp;
                }
            }
        }

        /* Warp argmax */
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float   bv = (lane < 8) ? s_val[lane] : -1.0e38f;
            int32_t bi = (lane < 8) ? s_idx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_picked[k] = bi;
                out[k]      = bi;
            }
        }
        __syncthreads();
    }
}

/* =========================================================================
 * Kernel 4: Contiguous BF16 Flash-Decode Attention (C API ult_attn_decode_bf16)
 * Grid: (num_q_heads, batch_size), Block: (128) = 4 warps
 * Uses int64_t KV offsets safe past 128K.
 * ========================================================================= */
__global__ void attn_decode_bf16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t*       __restrict__ out,
    int                          num_q_heads,
    int                          num_kv_heads,
    int                          head_dim,
    int                          seq_len,
    float                        scale
) {
    const int qh        = static_cast<int>(blockIdx.x);
    const int b         = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kh        = qh / gqa_ratio;

    const int64_t q_base = (static_cast<int64_t>(b) * num_q_heads + qh) * head_dim;
    const int64_t kv_b   = static_cast<int64_t>(b) * seq_len * num_kv_heads;

    __shared__ float sm_q[256];
    __shared__ float sm_acc[4][256];
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];

    for (int d = tid; d < head_dim; d += 128) {
        sm_q[d] = ult::bf16_to_f32(q[q_base + d]) * scale;
    }
    __syncthreads();

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int n_iters = (head_dim + 31) >> 5;

    for (int t = warp; t < seq_len; t += 4) {
        const int64_t kv_off = (kv_b + static_cast<int64_t>(t) * num_kv_heads + kh) * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                dot = fmaf(sm_q[d], ult::bf16_to_f32(k_cache[kv_off + d]), dot);
            }
        }
        const float score = ult::warp_reduce_sum(dot);
        if (!(l_i > 0.0f && (score - m_i) < -18.0f)) {
            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p     = expf(score - m_new);
            for (int i = 0; i < n_iters; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    acc[i] = fmaf(alpha, acc[i], p * ult::bf16_to_f32(v_cache[kv_off + d]));
                }
            }
            l_i = fmaf(alpha, l_i, p);
            m_i = m_new;
        }
    }

    for (int i = 0; i < n_iters; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            sm_acc[warp][d] = acc[i];
        }
    }
    if (lane == 0) {
        sm_m[warp] = m_i;
        sm_l[warp] = l_i;
    }
    __syncthreads();

    for (int d = tid; d < head_dim; d += 128) {
        float m_max = -1.0e30f;
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                m_max = fmaxf(m_max, sm_m[w]);
            }
        }
        float l_sum = 0.0f;
        float o_val = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                const float wt = expf(sm_m[w] - m_max);
                l_sum += sm_l[w] * wt;
                o_val = fmaf(sm_acc[w][d], wt, o_val);
            }
        }
        const float res = (l_sum > 0.0f) ? (o_val / l_sum) : 0.0f;
        out[q_base + d] = ult::f32_to_bf16(res);
    }
}

} /* namespace attn */
} /* namespace ult */

extern "C" {

ULT_API ult_status_t ult_attn_rope_kv_write_i8(
    const uint16_t* q_in_bf16,
    const uint16_t* k_in_bf16,
    const uint16_t* v_in_bf16,
    const float*    rope_cos,
    const float*    rope_sin,
    const int32_t*  block_table,
    uint16_t*       q_out_bf16,
    int8_t*         k_cache_i8,
    int8_t*         v_cache_i8,
    float*          k_scale_f32,
    float*          v_scale_f32,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             rope_dim,
    int             page_size,
    int             pos,
    void*           stream
) {
    if (!q_in_bf16 || !k_in_bf16 || !v_in_bf16 || !rope_cos || !rope_sin || !block_table ||
        !q_out_bf16 || !k_cache_i8 || !v_cache_i8 || !k_scale_f32 || !v_scale_f32) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
        rope_dim < 0 || rope_dim > head_dim || (rope_dim & 1) != 0 ||
        page_size <= 0 || pos < 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads), 1u, 1u);
    const dim3 block(256u, 1u, 1u);

    ult::attn::rope_kv_write_i8_kernel<<<grid, block, 0, cu_stream>>>(
        q_in_bf16, k_in_bf16, v_in_bf16, rope_cos, rope_sin, block_table,
        q_out_bf16, k_cache_i8, v_cache_i8, k_scale_f32, v_scale_f32,
        num_q_heads, num_kv_heads, head_dim, rope_dim, page_size, pos);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_attn_gqa_paged_splitk_i8(
    const uint16_t* q_bf16,
    const int8_t*   k_cache_i8,
    const int8_t*   v_cache_i8,
    const float*    k_scale_f32,
    const float*    v_scale_f32,
    const int32_t*  block_table,
    float*          partial_out,
    float*          partial_m,
    float*          partial_l,
    uint16_t*       out_bf16,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             page_size,
    int             seq_len,
    int             num_splits,
    float           scale,
    void*           stream
) {
    if (!q_bf16 || !k_cache_i8 || !v_cache_i8 || !k_scale_f32 || !v_scale_f32 ||
        !block_table || !partial_out || !partial_m || !partial_l || !out_bf16) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        page_size <= 0 || seq_len <= 0 || num_splits <= 0 || !std::isfinite(scale)) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned int>(num_kv_heads),
                     static_cast<unsigned int>(num_splits), 1u);
    const dim3 block1(256u, 1u, 1u);

    if (head_dim == 64) {
        ult::attn::gqa_paged_splitk_stage1_i8_kernel<64><<<grid1, block1, 0, cu_stream>>>(
            q_bf16, k_cache_i8, v_cache_i8, k_scale_f32, v_scale_f32, block_table,
            partial_out, partial_m, partial_l,
            num_q_heads, num_kv_heads, page_size, seq_len, num_splits, scale);
    } else if (head_dim == 128) {
        ult::attn::gqa_paged_splitk_stage1_i8_kernel<128><<<grid1, block1, 0, cu_stream>>>(
            q_bf16, k_cache_i8, v_cache_i8, k_scale_f32, v_scale_f32, block_table,
            partial_out, partial_m, partial_l,
            num_q_heads, num_kv_heads, page_size, seq_len, num_splits, scale);
    } else if (head_dim == 256) {
        ult::attn::gqa_paged_splitk_stage1_i8_kernel<256><<<grid1, block1, 0, cu_stream>>>(
            q_bf16, k_cache_i8, v_cache_i8, k_scale_f32, v_scale_f32, block_table,
            partial_out, partial_m, partial_l,
            num_q_heads, num_kv_heads, page_size, seq_len, num_splits, scale);
    } else {
        return ULT_ERR_UNSUPPORTED;
    }

    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    const dim3 grid2(static_cast<unsigned int>(num_q_heads), 1u, 1u);
    const dim3 block2(256u, 1u, 1u);
    ult::attn::gqa_paged_splitk_stage2_kernel<<<grid2, block2, 0, cu_stream>>>(
        partial_out, partial_m, partial_l, out_bf16, head_dim, num_splits);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_attn_quest_build_bounds_64(
    const int8_t*  k_cache_i8,
    const float*   k_scale_f32,
    const int32_t* block_table,
    int8_t*        k_min_i8,
    int8_t*        k_max_i8,
    float*         k_sp_scale_f32,
    int            num_kv_heads,
    int            head_dim,
    int            page_size,
    int            seq_len,
    void*          stream
) {
    if (!k_cache_i8 || !k_scale_f32 || !block_table || !k_min_i8 || !k_max_i8 || !k_sp_scale_f32) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || page_size <= 0 || seq_len <= 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int num_super_pages = (seq_len + 63) / 64;
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_super_pages),
                    static_cast<unsigned int>(num_kv_heads), 1u);
    const dim3 block(256u, 1u, 1u);

    ult::attn::quest_build_bounds_64_kernel<<<grid, block, 0, cu_stream>>>(
        k_cache_i8, k_scale_f32, block_table, k_min_i8, k_max_i8, k_sp_scale_f32,
        num_kv_heads, head_dim, page_size, seq_len);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_attn_quest_scout_64(
    const uint16_t* q_bf16,
    const int8_t*   k_min_i8,
    const int8_t*   k_max_i8,
    const float*    k_sp_scale_f32,
    float*          sp_scores_out,
    int32_t*        top_pages_out,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             num_super_pages,
    int             top_k_pages,
    void*           stream
) {
    if (!q_bf16 || !k_min_i8 || !k_max_i8 || !k_sp_scale_f32 || !sp_scores_out || !top_pages_out) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || (head_dim & 3) != 0 ||
        num_super_pages <= 0 || top_k_pages <= 0 || top_k_pages > 256) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned int>(num_kv_heads),
                     static_cast<unsigned int>((num_super_pages + 7) / 8), 1u);
    const dim3 block1(256u, 1u, 1u);

    ult::attn::quest_scout_score_64_kernel<<<grid1, block1, 0, cu_stream>>>(
        q_bf16, k_min_i8, k_max_i8, k_sp_scale_f32, sp_scores_out,
        num_q_heads, num_kv_heads, head_dim, num_super_pages);

    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    const dim3 grid2(static_cast<unsigned int>(num_kv_heads), 1u, 1u);
    const dim3 block2(256u, 1u, 1u);
    ult::attn::quest_select_topk_pages_kernel<<<grid2, block2, 0, cu_stream>>>(
        sp_scores_out, top_pages_out, num_super_pages, top_k_pages);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_attn_decode_bf16(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    uint16_t*       out,
    int             batch_size,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             seq_len,
    float           scale,
    void*           stream
) {
    if (!q || !k_cache || !v_cache || !out) {
        return ULT_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || head_dim > 256 ||
        seq_len <= 0 || !std::isfinite(scale)) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_q_heads),
                    static_cast<unsigned int>(batch_size), 1u);
    const dim3 block(128u, 1u, 1u);

    ult::attn::attn_decode_bf16_kernel<<<grid, block, 0, cu_stream>>>(
        q, k_cache, v_cache, out, num_q_heads, num_kv_heads, head_dim, seq_len, scale);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* extern "C" */
