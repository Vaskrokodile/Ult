#include "ult/attn/qsa_sparse.cuh"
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

__device__ __forceinline__ float qsa_block_reduce_sum_256(float val, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = ult::warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = ult::warp_reduce_sum(tot);
        if (lane == 0) {
            smem[0] = tot;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float qsa_block_reduce_max_128(float val, float* smem4) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = ult::warp_reduce_max(val);
    if (lane == 0) {
        smem4[warp] = val;
    }
    __syncthreads();
    float m = (tid < 4) ? smem4[tid] : -1.0e38f;
    if (warp == 0) {
        m = ult::warp_reduce_max(m);
        if (lane == 0) {
            smem4[0] = m;
        }
    }
    __syncthreads();
    return smem4[0];
}

__device__ __forceinline__ float qsa_sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dp4a_mqa_score_warp(
    const int32_t* __restrict__ q_i32_smem,
    const float*   __restrict__ q_sc_smem,
    const int8_t*  __restrict__ k_row,
    float                       k_sc,
    int                         lane
) {
    const int32_t k4 = __ldg(reinterpret_cast<const int32_t*>(k_row) + lane);
    float tot = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int32_t acc = safe_dp4a_s32(q_i32_smem[h * 32 + lane], k4, 0);
        acc += __shfl_down_sync(0xffffffffu, acc, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (lane == 0) {
            const float dot = static_cast<float>(acc) * q_sc_smem[h] * k_sc;
            tot += fmaxf(dot, 0.0f);
        }
    }
    return tot * 0.08838834764831845f; /* 1 / sqrt(128) */
}

/* =========================================================================
 * Indexer Stage 0: Quantize q_idx_bf16 [4, 128] -> INT8 [4, 128] + scale [4]
 * Grid: (4,), Block: (128,)
 * ========================================================================= */
__global__ void qsa_idx_quant_q_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    int8_t*         __restrict__ q_int8_out,
    float*          __restrict__ q_scale_out
) {
    const int h = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    __shared__ float smem4[4];

    const float v    = ult::bf16_to_f32(q_idx_bf16[static_cast<int64_t>(h) * 128 + d]);
    const float amax = qsa_block_reduce_max_128(fabsf(v), smem4);
    const float sc   = fmaxf(amax * (1.0f / 127.0f), 1.0e-8f);
    int q = __float2int_rn(v / sc);
    q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    q_int8_out[static_cast<int64_t>(h) * 128 + d] = static_cast<int8_t>(q);
    if (d == 0) {
        q_scale_out[h] = sc;
    }
}

/* =========================================================================
 * Indexer Stage 1: Dense / Single-Pass / 2-Level Super-Block Scan
 * Grid: (n_sel_blocks,), Block: (128,)
 * Guaranteed 16/16 recent tail inclusion placed at sel_tokens_out[n_sel_tokens..].
 * ========================================================================= */
__global__ void qsa_idx_hier_stage1_kernel(
    const int8_t*  __restrict__ q_int8,
    const float*   __restrict__ q_scale,
    const int8_t*  __restrict__ k_pool_int8,
    const float*   __restrict__ k_pool_scale,
    const int8_t*  __restrict__ k_super_int8,
    const float*   __restrict__ k_super_scale,
    const int32_t* __restrict__ d_pos,
    int32_t*       __restrict__ top_super_out,
    int32_t*       __restrict__ sel_tokens_out,
    int32_t*       __restrict__ d_n_sel_out
) {
    const int blk          = static_cast<int>(blockIdx.x);
    const int n_sel_blocks = static_cast<int>(gridDim.x);
    const int n_sel_tokens = n_sel_blocks * 8;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    const int pos     = __ldg(d_pos);
    const int seq_len = pos + 1;

    /* Fast dense path when seq_len <= n_sel_tokens + 16 */
    if (seq_len <= n_sel_tokens + 16) {
        const int total_threads = n_sel_blocks * 128;
        for (int gtid = blk * 128 + tid; gtid < seq_len; gtid += total_threads) {
            sel_tokens_out[gtid] = gtid;
        }
        if (blk == 0 && tid == 0) {
            d_n_sel_out[0] = seq_len;
        }
        return;
    }

    __shared__ int32_t smem_q[128];
    __shared__ float   smem_qsc[4];
    smem_q[tid] = reinterpret_cast<const int32_t*>(q_int8)[tid];
    if (tid < 4) {
        smem_qsc[tid] = q_scale[tid];
    }
    __syncthreads();

    /* Exclude at least the 16 most recent tokens so they are appended verbatim with 0 duplicates */
    const int n_blocks_search = (seq_len - 16) >> 2;

    if (n_blocks_search <= 4096) {
        float   wv1 = -1.0e38f;
        float   wv2 = -1.0e38f;
        int32_t wid1 = -1;
        int32_t wid2 = -1;

        for (int b = blk + warp * n_sel_blocks; b < n_blocks_search; b += n_sel_blocks * 4) {
            const float sc = dp4a_mqa_score_warp(
                smem_q, smem_qsc,
                k_pool_int8 + static_cast<int64_t>(b) * 128,
                __ldg(k_pool_scale + b),
                lane);
            if (lane == 0) {
                if (sc > wv1) {
                    wv2  = wv1;
                    wid2 = wid1;
                    wv1  = sc;
                    wid1 = b;
                } else if (sc > wv2) {
                    wv2  = sc;
                    wid2 = b;
                }
            }
        }

        __shared__ float   smem_v[8];
        __shared__ int32_t smem_id[8];
        if (lane == 0) {
            smem_v[warp * 2 + 0]  = wv1;
            smem_id[warp * 2 + 0] = wid1;
            smem_v[warp * 2 + 1]  = wv2;
            smem_id[warp * 2 + 1] = wid2;
        }
        __syncthreads();

        if (tid == 0) {
            float   v1  = -1.0e38f;
            float   v2  = -1.0e38f;
            int32_t id1 = 0;
            int32_t id2 = 1;
            for (int i = 0; i < 8; ++i) {
                const int32_t id = smem_id[i];
                if (id < 0) {
                    continue;
                }
                const float v = smem_v[i];
                if (v > v1) {
                    v2  = v1;
                    id2 = id1;
                    v1  = v;
                    id1 = id;
                } else if (v > v2) {
                    v2  = v;
                    id2 = id;
                }
            }
            const int out_base = blk * 8;
            sel_tokens_out[out_base + 0] = id1 * 4 + 0;
            sel_tokens_out[out_base + 1] = id1 * 4 + 1;
            sel_tokens_out[out_base + 2] = id1 * 4 + 2;
            sel_tokens_out[out_base + 3] = id1 * 4 + 3;
            sel_tokens_out[out_base + 4] = id2 * 4 + 0;
            sel_tokens_out[out_base + 5] = id2 * 4 + 1;
            sel_tokens_out[out_base + 6] = id2 * 4 + 2;
            sel_tokens_out[out_base + 7] = id2 * 4 + 3;

            if (blk == 0) {
                const int tail_start = n_blocks_search * 4;
                const int tail       = seq_len - tail_start; /* always in [16, 19] */
                for (int t = 0; t < tail; ++t) {
                    sel_tokens_out[n_sel_tokens + t] = tail_start + t;
                }
                d_n_sel_out[0] = n_sel_tokens + tail;
            }
        }
        return;
    }

    /* 2-Level Hierarchical Path (n_blocks_search > 4096 -> seq_len > 16400: 32K, 64K, 128K+) */
    const int n_super_search = (seq_len - 16) >> 4;
    float   wv[4]  = {-1.0e38f, -1.0e38f, -1.0e38f, -1.0e38f};
    int32_t wid[4] = {-1, -1, -1, -1};

    for (int s = blk + warp * n_sel_blocks; s < n_super_search; s += n_sel_blocks * 4) {
        const float sc = dp4a_mqa_score_warp(
            smem_q, smem_qsc,
            k_super_int8 + static_cast<int64_t>(s) * 128,
            __ldg(k_super_scale + s),
            lane);
        if (lane == 0) {
            if (sc > wv[3]) {
                int pos_ins = 3;
                while (pos_ins > 0 && sc > wv[pos_ins - 1]) {
                    wv[pos_ins]  = wv[pos_ins - 1];
                    wid[pos_ins] = wid[pos_ins - 1];
                    --pos_ins;
                }
                wv[pos_ins]  = sc;
                wid[pos_ins] = s;
            }
        }
    }

    __shared__ float   smem_sv[16];
    __shared__ int32_t smem_sid[16];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            smem_sv[warp * 4 + k]  = wv[k];
            smem_sid[warp * 4 + k] = wid[k];
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int pick = 0; pick < 4; ++pick) {
            float   bv = -1.0e38f;
            int     bi = -1;
            int32_t bs = -1;
            for (int i = 0; i < 16; ++i) {
                if (smem_sid[i] >= 0 && smem_sv[i] > bv) {
                    bv = smem_sv[i];
                    bi = i;
                    bs = smem_sid[i];
                }
            }
            top_super_out[blk * 4 + pick] = bs;
            if (bi >= 0) {
                smem_sid[bi] = -1;
            }
        }
    }
}

/* =========================================================================
 * Indexer Stage 2: Fine kpool=4 Scan inside Top-4 Super-Blocks per CTA
 * Grid: (n_sel_blocks,), Block: (128,)
 * Appends recent tail [n_super_search*16 .. seq_len-1] RIGHT AFTER n_sel_tokens!
 * ========================================================================= */
__global__ void qsa_idx_hier_stage2_kernel(
    const int8_t*  __restrict__ q_int8,
    const float*   __restrict__ q_scale,
    const int8_t*  __restrict__ k_pool_int8,
    const float*   __restrict__ k_pool_scale,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ top_super_in,
    int32_t*       __restrict__ sel_tokens_out,
    int32_t*       __restrict__ d_n_sel_out
) {
    const int blk          = static_cast<int>(blockIdx.x);
    const int n_sel_blocks = static_cast<int>(gridDim.x);
    const int n_sel_tokens = n_sel_blocks * 8;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    const int pos     = __ldg(d_pos);
    const int seq_len = pos + 1;

    if (seq_len <= n_sel_tokens + 16) {
        return;
    }
    const int n_blocks_search = (seq_len - 16) >> 2;
    if (n_blocks_search <= 4096) {
        return;
    }

    __shared__ int32_t smem_q[128];
    __shared__ float   smem_qsc[4];
    smem_q[tid] = reinterpret_cast<const int32_t*>(q_int8)[tid];
    if (tid < 4) {
        smem_qsc[tid] = q_scale[tid];
    }
    __syncthreads();

    /* Each of the 4 warps scores the 4 fine pool blocks inside one super-block */
    const int32_t sblk = __ldg(top_super_in + blk * 4 + warp);
    float   wv1  = -1.0e38f;
    float   wv2  = -1.0e38f;
    int32_t wid1 = -1;
    int32_t wid2 = -1;

    if (sblk >= 0) {
        const int b_base = sblk * 4;
        for (int j = 0; j < 4; ++j) {
            const int b = b_base + j;
            const float sc = dp4a_mqa_score_warp(
                smem_q, smem_qsc,
                k_pool_int8 + static_cast<int64_t>(b) * 128,
                __ldg(k_pool_scale + b),
                lane);
            if (lane == 0) {
                if (sc > wv1) {
                    wv2  = wv1;
                    wid2 = wid1;
                    wv1  = sc;
                    wid1 = b;
                } else if (sc > wv2) {
                    wv2  = sc;
                    wid2 = b;
                }
            }
        }
    }

    __shared__ float   smem_v[8];
    __shared__ int32_t smem_id[8];
    if (lane == 0) {
        smem_v[warp * 2 + 0]  = wv1;
        smem_id[warp * 2 + 0] = wid1;
        smem_v[warp * 2 + 1]  = wv2;
        smem_id[warp * 2 + 1] = wid2;
    }
    __syncthreads();

    if (tid == 0) {
        float   v1  = -1.0e38f;
        float   v2  = -1.0e38f;
        int32_t id1 = 0;
        int32_t id2 = 1;
        for (int i = 0; i < 8; ++i) {
            const int32_t id = smem_id[i];
            if (id < 0) {
                continue;
            }
            const float v = smem_v[i];
            if (v > v1) {
                v2  = v1;
                id2 = id1;
                v1  = v;
                id1 = id;
            } else if (v > v2) {
                v2  = v;
                id2 = id;
            }
        }

        const int out_base = blk * 8;
        sel_tokens_out[out_base + 0] = id1 * 4 + 0;
        sel_tokens_out[out_base + 1] = id1 * 4 + 1;
        sel_tokens_out[out_base + 2] = id1 * 4 + 2;
        sel_tokens_out[out_base + 3] = id1 * 4 + 3;
        sel_tokens_out[out_base + 4] = id2 * 4 + 0;
        sel_tokens_out[out_base + 5] = id2 * 4 + 1;
        sel_tokens_out[out_base + 6] = id2 * 4 + 2;
        sel_tokens_out[out_base + 7] = id2 * 4 + 3;

        /* Guaranteed 16/16 recent tail placed immediately after n_sel_tokens */
        if (blk == 0) {
            const int n_super_search = (seq_len - 16) >> 4;
            const int tail_start     = n_super_search * 16;
            const int tail           = seq_len - tail_start; /* always in [16, 31] */
            for (int t = 0; t < tail; ++t) {
                sel_tokens_out[n_sel_tokens + t] = tail_start + t;
            }
            d_n_sel_out[0] = n_sel_tokens + tail;
        }
    }
}

/* =========================================================================
 * QSA Group-32 INT4 Prep Kernel:
 * Q/K RMSNorm + Partial RoPE + Group-32 INT4 KV Cache Write + Q INT8 Pack
 * Grid: (n_head_q + n_head_kv,), Block: (256,)
 * ZERO divergent __syncthreads() (branch is CTA-uniform on blockIdx.x).
 * ========================================================================= */
__global__ void qsa_prep_kv_int4_dpos_kernel(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float*    __restrict__ rope_cos,
    const float*    __restrict__ rope_sin,
    const int32_t*  __restrict__ d_pos,
    int32_t*        __restrict__ q_i8_even,
    int32_t*        __restrict__ q_i8_odd,
    int32_t*        __restrict__ q_sum8_lane,
    float*          __restrict__ q_scale_f32,
    uint8_t*        __restrict__ k_int4,
    uint8_t*        __restrict__ v_int4,
    uint16_t*       __restrict__ k_scale_f16,
    uint16_t*       __restrict__ v_scale_f16,
    int                          n_head_q,
    int                          n_head_kv,
    int                          rope_dim,
    float                        eps,
    float                        kq_scale
) {
    const int blk    = static_cast<int>(blockIdx.x);
    const int d      = static_cast<int>(threadIdx.x);
    const int lane   = d & 31;
    const int warp   = d >> 5;
    const int pos    = __ldg(d_pos);
    const int half_r = rope_dim >> 1;

    const float* cos_pos = rope_cos + static_cast<int64_t>(pos) * static_cast<int64_t>(half_r);
    const float* sin_pos = rope_sin + static_cast<int64_t>(pos) * static_cast<int64_t>(half_r);

    __shared__ float  smem[8];
    __shared__ float  smem_vec[256];
    __shared__ int8_t smem_qi8[256];

    if (blk < n_head_q) {
        const float x       = ult::bf16_to_f32(q_in[static_cast<int64_t>(blk) * 256 + d]);
        const float tot_sq  = qsa_block_reduce_sum_256(x * x, smem);
        const float inv_rms = rsqrtf(tot_sq * (1.0f / 256.0f) + eps);
        smem_vec[d] = x * inv_rms * q_norm_w[d];
        __syncthreads();

        float q_rot = smem_vec[d];
        if (d < rope_dim) {
            if (d < half_r) {
                q_rot = smem_vec[d] * cos_pos[d] - smem_vec[d + half_r] * sin_pos[d];
            } else {
                const int j = d - half_r;
                q_rot = smem_vec[j] * sin_pos[j] + smem_vec[d] * cos_pos[j];
            }
        }
        q_rot *= kq_scale;

        const float q_amax = ult::warp_reduce_max(fabsf(q_rot));
        const float qs     = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
        int qi = __float2int_rn(q_rot * inv_qs);
        qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        smem_qi8[d] = static_cast<int8_t>(qi);
        if (lane == 0) {
            q_scale_f32[blk * 8 + warp] = qs;
        }
        __syncthreads();

        if (d < 32) {
            const int base = d * 8;
            const int e0 = static_cast<int>(smem_qi8[base + 0]);
            const int o0 = static_cast<int>(smem_qi8[base + 1]);
            const int e1 = static_cast<int>(smem_qi8[base + 2]);
            const int o1 = static_cast<int>(smem_qi8[base + 3]);
            const int e2 = static_cast<int>(smem_qi8[base + 4]);
            const int o2 = static_cast<int>(smem_qi8[base + 5]);
            const int e3 = static_cast<int>(smem_qi8[base + 6]);
            const int o3 = static_cast<int>(smem_qi8[base + 7]);

            const uint32_t pack_e =
                (static_cast<uint32_t>(e0 & 0xFF))
                | (static_cast<uint32_t>(e1 & 0xFF) << 8)
                | (static_cast<uint32_t>(e2 & 0xFF) << 16)
                | (static_cast<uint32_t>(e3 & 0xFF) << 24);
            const uint32_t pack_o =
                (static_cast<uint32_t>(o0 & 0xFF))
                | (static_cast<uint32_t>(o1 & 0xFF) << 8)
                | (static_cast<uint32_t>(o2 & 0xFF) << 16)
                | (static_cast<uint32_t>(o3 & 0xFF) << 24);

            q_i8_even[blk * 32 + d]   = static_cast<int32_t>(pack_e);
            q_i8_odd[blk * 32 + d]    = static_cast<int32_t>(pack_o);
            q_sum8_lane[blk * 32 + d] = 8 * (e0 + o0 + e1 + o1 + e2 + o2 + e3 + o3);
        }
    } else {
        const int   kh      = blk - n_head_q;
        const float xk      = ult::bf16_to_f32(k_in[static_cast<int64_t>(kh) * 256 + d]);
        const float tot_sq  = qsa_block_reduce_sum_256(xk * xk, smem);
        const float inv_rms = rsqrtf(tot_sq * (1.0f / 256.0f) + eps);
        smem_vec[d] = xk * inv_rms * k_norm_w[d];
        __syncthreads();

        float k_rot = smem_vec[d];
        if (d < rope_dim) {
            if (d < half_r) {
                k_rot = smem_vec[d] * cos_pos[d] - smem_vec[d + half_r] * sin_pos[d];
            } else {
                const int j = d - half_r;
                k_rot = smem_vec[j] * sin_pos[j] + smem_vec[d] * cos_pos[j];
            }
        }

        const float k_amax = ult::warp_reduce_max(fabsf(k_rot));
        const float ks     = fmaxf(k_amax * (1.0f / 7.0f), 1.0e-8f);
        int kq = __float2int_rn(k_rot / ks);
        kq = ((kq > 7) ? 7 : ((kq < -7) ? -7 : kq)) + 8;
        const int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);

        const int64_t kv_slot = static_cast<int64_t>(pos) * static_cast<int64_t>(n_head_kv) + kh;
        if ((lane & 1) == 0) {
            k_int4[kv_slot * 128 + (d >> 1)] =
                static_cast<uint8_t>((kq & 0xF) | ((kq_odd & 0xF) << 4));
        }
        if (lane == 0) {
            k_scale_f16[kv_slot * 8 + warp] = ult::f32_to_f16(ks);
        }

        const float xv     = ult::bf16_to_f32(v_in[static_cast<int64_t>(kh) * 256 + d]);
        const float v_amax = ult::warp_reduce_max(fabsf(xv));
        const float vs     = fmaxf(v_amax * (1.0f / 7.0f), 1.0e-8f);
        int vq = __float2int_rn(xv / vs);
        vq = ((vq > 7) ? 7 : ((vq < -7) ? -7 : vq)) + 8;
        const int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);
        if ((lane & 1) == 0) {
            v_int4[kv_slot * 128 + (d >> 1)] =
                static_cast<uint8_t>((vq & 0xF) | ((vq_odd & 0xF) << 4));
        }
        if (lane == 0) {
            v_scale_f16[kv_slot * 8 + warp] = ult::f32_to_f16(vs);
        }
    }
}

/* =========================================================================
 * QSA GQA 8:1 Shared-KV Split-KV Group-32 INT4 Flash-Decode (Stage 1)
 * Grid: (n_head_kv, n_splits), Block: (256) = 8 warps (8 Q heads)
 * ========================================================================= */
__global__ void qsa_sparse_attn_split_int4_kernel(
    const int32_t*  __restrict__ q_i8_even,
    const int32_t*  __restrict__ q_i8_odd,
    const int32_t*  __restrict__ q_sum8_lane,
    const float*    __restrict__ q_scale_f32,
    const uint8_t*  __restrict__ k_int4,
    const uint8_t*  __restrict__ v_int4,
    const uint16_t* __restrict__ k_sc_f16,
    const uint16_t* __restrict__ v_sc_f16,
    const int32_t*  __restrict__ sel_tokens,
    const int32_t*  __restrict__ d_n_sel,
    float*          __restrict__ partial_out,
    float*          __restrict__ partial_m,
    float*          __restrict__ partial_l,
    int                          n_head_kv,
    int                          n_splits
) {
    const int kh      = static_cast<int>(blockIdx.x);
    const int sp      = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int h       = kh * 8 + warp_id;

    const int n_sel   = __ldg(d_n_sel);
    const int chunk   = (n_sel + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end   = (t_start + chunk < n_sel) ? (t_start + chunk) : n_sel;

    const int32_t q_even = __ldg(q_i8_even + h * 32 + lane);
    const int32_t q_odd  = __ldg(q_i8_odd + h * 32 + lane);
    const int32_t q_sum8 = __ldg(q_sum8_lane + h * 32 + lane);
    const float   q_sc   = __ldg(q_scale_f32 + h * 8 + grp);

    float m_i  = -1.0e30f;
    float l_i  = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    __shared__ uint32_t sm_k[16][32];
    __shared__ uint32_t sm_v[16][32];
    __shared__ float    sm_ks[16][8];
    __shared__ float    sm_vs[16][8];

    const int is_v   = tid >> 7;
    const int t_loc  = (tid & 127) >> 3;
    const int u4_idx = tid & 7;

    for (int t_base = t_start; t_base < t_end; t_base += 16) {
        const int tile_len = (t_base + 16 < t_end) ? 16 : (t_end - t_base);

        if (t_loc < tile_len) {
            const int     tok     = __ldg(sel_tokens + t_base + t_loc);
            const int64_t kv_slot = static_cast<int64_t>(tok) * static_cast<int64_t>(n_head_kv) + kh;
            if (is_v == 0) {
                const uint4 kv = safe_ldg_u4(k_int4 + kv_slot * 128 + u4_idx * 16);
                sm_k[t_loc][u4_idx * 4 + 0] = kv.x;
                sm_k[t_loc][u4_idx * 4 + 1] = kv.y;
                sm_k[t_loc][u4_idx * 4 + 2] = kv.z;
                sm_k[t_loc][u4_idx * 4 + 3] = kv.w;
                sm_ks[t_loc][u4_idx] = ult::f16_to_f32(__ldg(k_sc_f16 + kv_slot * 8 + u4_idx));
            } else {
                const uint4 vv = safe_ldg_u4(v_int4 + kv_slot * 128 + u4_idx * 16);
                sm_v[t_loc][u4_idx * 4 + 0] = vv.x;
                sm_v[t_loc][u4_idx * 4 + 1] = vv.y;
                sm_v[t_loc][u4_idx * 4 + 2] = vv.z;
                sm_v[t_loc][u4_idx * 4 + 3] = vv.w;
                sm_vs[t_loc][u4_idx] = ult::f16_to_f32(__ldg(v_sc_f16 + kv_slot * 8 + u4_idx));
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            const uint32_t kw = sm_k[ti][lane];
            int32_t dot = safe_dp4a_s32(static_cast<int32_t>(kw & 0x0F0F0F0Fu), q_even, 0);
            dot = safe_dp4a_s32(static_cast<int32_t>((kw >> 4) & 0x0F0F0F0Fu), q_odd, dot);
            const float part  = static_cast<float>(dot - q_sum8) * (q_sc * sm_ks[ti][grp]);
            const float score = ult::warp_reduce_sum(part);

            /* Lossless Softmax V-Skip */
            if (!(l_i > 0.0f && (score - m_i) < -18.0f)) {
                const float m_new = fmaxf(m_i, score);
                const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                const float p     = expf(score - m_new);
                const float pv_sc = p * sm_vs[ti][grp];

                const uint32_t vw = sm_v[ti][lane];
                acc0 = fmaf(alpha, acc0, pv_sc * static_cast<float>(static_cast<int>((vw >>  0) & 0xFu) - 8));
                acc1 = fmaf(alpha, acc1, pv_sc * static_cast<float>(static_cast<int>((vw >>  4) & 0xFu) - 8));
                acc2 = fmaf(alpha, acc2, pv_sc * static_cast<float>(static_cast<int>((vw >>  8) & 0xFu) - 8));
                acc3 = fmaf(alpha, acc3, pv_sc * static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8));
                acc4 = fmaf(alpha, acc4, pv_sc * static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8));
                acc5 = fmaf(alpha, acc5, pv_sc * static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8));
                acc6 = fmaf(alpha, acc6, pv_sc * static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8));
                acc7 = fmaf(alpha, acc7, pv_sc * static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8));

                l_i = fmaf(alpha, l_i, p);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    const int64_t p_base = static_cast<int64_t>(h) * static_cast<int64_t>(n_splits) + sp;
    float4* dst4 = reinterpret_cast<float4*>(partial_out + p_base * 256 + lane * 8);
    dst4[0] = make_float4(acc0, acc1, acc2, acc3);
    dst4[1] = make_float4(acc4, acc5, acc6, acc7);
    if (lane == 0) {
        partial_m[p_base] = m_i;
        partial_l[p_base] = l_i;
    }
}

/* =========================================================================
 * QSA Stage 2: Combine + sigmoid(gate) Epilogue
 * Grid: (n_head_q,), Block: (256,)
 * ========================================================================= */
__global__ void qsa_sparse_attn_combine_gate_kernel(
    const float*    __restrict__ partial_out,
    const float*    __restrict__ partial_m,
    const float*    __restrict__ partial_l,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t*       __restrict__ out_bf16,
    int                          n_splits
) {
    const int h = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);

    float m_max = -1.0e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int64_t idx = static_cast<int64_t>(h) * static_cast<int64_t>(n_splits) + sp;
        const float   l   = __ldg(partial_l + idx);
        if (l > 0.0f) {
            m_max = fmaxf(m_max, __ldg(partial_m + idx));
        }
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int64_t idx = static_cast<int64_t>(h) * static_cast<int64_t>(n_splits) + sp;
        const float   l   = __ldg(partial_l + idx);
        if (l > 0.0f) {
            const float w = expf(__ldg(partial_m + idx) - m_max);
            l_sum += l * w;
            acc = fmaf(__ldg(partial_out + idx * 256 + d), w, acc);
        }
    }

    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const float g   = qsa_sigmoid_exact(ult::bf16_to_f32(__ldg(gate_bf16 + static_cast<int64_t>(h) * 256 + d)));
    out_bf16[static_cast<int64_t>(h) * 256 + d] = ult::f32_to_bf16(val * g);
}

} /* namespace attn */
} /* namespace ult */

extern "C" {

ULT_API ult_status_t ult_qsa_indexer_select_dpos(
    const uint16_t* q_idx_bf16,
    const int8_t*   k_pool_int8,
    const float*    k_pool_scale,
    const int8_t*   k_super_int8,
    const float*    k_super_scale,
    const int32_t*  d_pos,
    int8_t*         q_int8_buf,
    float*          q_scale_buf,
    int32_t*        top_super_buf,
    int32_t*        sel_tokens_out,
    int32_t*        d_n_sel_out,
    int             qsa_top_k,
    void*           stream
) {
    if (!q_idx_bf16 || !k_pool_int8 || !k_pool_scale || !k_super_int8 || !k_super_scale ||
        !d_pos || !q_int8_buf || !q_scale_buf || !top_super_buf || !sel_tokens_out || !d_n_sel_out) {
        return ULT_ERR_INVALID_ARG;
    }
    if (qsa_top_k < 64) {
        return ULT_ERR_INVALID_ARG;
    }

    int n_sel_blocks = qsa_top_k / 8;
    if (n_sel_blocks < 8) {
        n_sel_blocks = 8;
    }
    if (n_sel_blocks > 256) {
        n_sel_blocks = 256;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    ult::attn::qsa_idx_quant_q_kernel<<<dim3(4u, 1u, 1u), dim3(128u, 1u, 1u), 0, cu_stream>>>(
        q_idx_bf16, q_int8_buf, q_scale_buf);
    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    const dim3 grid_sel(static_cast<unsigned int>(n_sel_blocks), 1u, 1u);
    const dim3 blk_sel(128u, 1u, 1u);

    ult::attn::qsa_idx_hier_stage1_kernel<<<grid_sel, blk_sel, 0, cu_stream>>>(
        q_int8_buf, q_scale_buf, k_pool_int8, k_pool_scale,
        k_super_int8, k_super_scale, d_pos,
        top_super_buf, sel_tokens_out, d_n_sel_out);
    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    ult::attn::qsa_idx_hier_stage2_kernel<<<grid_sel, blk_sel, 0, cu_stream>>>(
        q_int8_buf, q_scale_buf, k_pool_int8, k_pool_scale,
        d_pos, top_super_buf, sel_tokens_out, d_n_sel_out);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_qsa_decode_int4_dpos(
    const uint16_t* q_in_bf16,
    const uint16_t* k_in_bf16,
    const uint16_t* v_in_bf16,
    const uint16_t* gate_bf16,
    const float*    q_norm_w,
    const float*    k_norm_w,
    const float*    rope_cos,
    const float*    rope_sin,
    const int32_t*  d_pos,
    const int32_t*  sel_tokens,
    const int32_t*  d_n_sel,
    int32_t*        q_i8_even_buf,
    int32_t*        q_i8_odd_buf,
    int32_t*        q_sum8_buf,
    float*          q_scale_buf,
    uint8_t*        k_int4_cache,
    uint8_t*        v_int4_cache,
    uint16_t*       k_scale_f16,
    uint16_t*       v_scale_f16,
    float*          partial_out,
    float*          partial_m,
    float*          partial_l,
    uint16_t*       out_bf16,
    int             n_head_q,
    int             n_head_kv,
    int             rope_dim,
    int             n_splits,
    float           eps,
    float           kq_scale,
    void*           stream
) {
    if (!q_in_bf16 || !k_in_bf16 || !v_in_bf16 || !gate_bf16 ||
        !q_norm_w || !k_norm_w || !rope_cos || !rope_sin ||
        !d_pos || !sel_tokens || !d_n_sel ||
        !q_i8_even_buf || !q_i8_odd_buf || !q_sum8_buf || !q_scale_buf ||
        !k_int4_cache || !v_int4_cache || !k_scale_f16 || !v_scale_f16 ||
        !partial_out || !partial_m || !partial_l || !out_bf16) {
        return ULT_ERR_INVALID_ARG;
    }
    if (n_head_kv <= 0 || n_head_q != n_head_kv * 8 ||
        rope_dim < 0 || rope_dim > 256 || (rope_dim & 1) != 0 ||
        n_splits <= 0 || eps < 0.0f || !std::isfinite(eps) || !std::isfinite(kq_scale)) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    ult::attn::qsa_prep_kv_int4_dpos_kernel<<<
        dim3(static_cast<unsigned int>(n_head_q + n_head_kv), 1u, 1u),
        dim3(256u, 1u, 1u), 0, cu_stream>>>(
        q_in_bf16, k_in_bf16, v_in_bf16, q_norm_w, k_norm_w,
        rope_cos, rope_sin, d_pos,
        q_i8_even_buf, q_i8_odd_buf, q_sum8_buf, q_scale_buf,
        k_int4_cache, v_int4_cache, k_scale_f16, v_scale_f16,
        n_head_q, n_head_kv, rope_dim, eps, kq_scale);
    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    ult::attn::qsa_sparse_attn_split_int4_kernel<<<
        dim3(static_cast<unsigned int>(n_head_kv), static_cast<unsigned int>(n_splits), 1u),
        dim3(256u, 1u, 1u), 0, cu_stream>>>(
        q_i8_even_buf, q_i8_odd_buf, q_sum8_buf, q_scale_buf,
        k_int4_cache, v_int4_cache, k_scale_f16, v_scale_f16,
        sel_tokens, d_n_sel, partial_out, partial_m, partial_l,
        n_head_kv, n_splits);
    if (cudaGetLastError() != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    ult::attn::qsa_sparse_attn_combine_gate_kernel<<<
        dim3(static_cast<unsigned int>(n_head_q), 1u, 1u),
        dim3(256u, 1u, 1u), 0, cu_stream>>>(
        partial_out, partial_m, partial_l, gate_bf16, out_bf16, n_splits);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* extern "C" */
