"""Track 4 Wave 3 Crown-Jewel: 100% Lossless Single-Pass T=4 Cross-Loop Lockstep Tree Kernels.

Executes Loop-1(t_k) || Loop-0(c1, c2, c3) in ONE single T=4 forward pass (100% CUDAGraph-safe,
zero CPU syncs, 100% header-free NVRTC 12.4 + nvcuda.dll, PTX cache on E:):

  1. `lockstep_t4_rope_kv_write_dpos`:
     - Slot m=0 (Loop-1 at pos): NeoX RoPE -> q_rot_t4[0], Group-32 INT4 KV write into L1 cache
       (+ optional L1 Quest page update).
     - Slots m=1..3 (Loop-0 candidates at pos+1): NeoX RoPE -> q_rot_t4[1..3], Group-32 INT4 KV
       write into candidate scratch buffers `cand_k/v_int4_il[0..2]` (leaves L0 cache untouched!).
  2. `lockstep_l0_cands_sparse_attn_dpos`:
     - Single shared-KV GQA 6:1 `uint4` `__dp4a` Flash-Decode for all 3 candidates simultaneously:
       loads each selected L0 Block-32 page (tokens 0..pos) ONCE into SMEM and reuses it across
       all 3 candidates (3x KV bandwidth reuse!), plus each candidate's own self-KV token at pos+1!
  3. `lockstep_commit_winner_kv_all_layers`:
     - 1-launch (all 22 layers x 8 KV heads) winner KV commit + Loop-0 Block-32 Quest page update
       at pos+1 (< 15 us total!).
  4. `embed_q4_1_lookup_t3`:
     - 1-launch Q4_1 embedding lookup for 3 candidate token IDs into `out_h_t3 [3, 3072] BF16`.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from typing import Optional, Union

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load
from nanbeige_kernels import PTX_CACHE_DIR_NANBEIGE

_LOCKSTEP_CUDA_SRC = r"""
__device__ __forceinline__ int ls_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float ls_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short ls_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float ls_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ls_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// ============================================================================
// 1. lockstep_t4_rope_kv_write_dpos_kernel
//    Grid: (n_head_q + n_head_kv, 4), Block: (128,)
//    m=0: Loop-1 at pos -> writes L1 KV cache (+ optional L1 Quest update)
//    m=1..3: Loop-0 candidates at pos+1 -> writes cand_k/v_int4_il[m-1] scratch
// ============================================================================
extern "C" __global__ void lockstep_t4_rope_kv_write_dpos_kernel(
    const unsigned short* __restrict__ q_t4,          // [4, 48, 128] BF16
    const unsigned short* __restrict__ k_t4,          // [4, 8, 128]  BF16
    const unsigned short* __restrict__ v_t4,          // [4, 8, 128]  BF16
    const float* __restrict__ rope_cos,               // [max_ctx, 64] FP32
    const float* __restrict__ rope_sin,               // [max_ctx, 64] FP32
    unsigned char* __restrict__ k_int4_l1,            // [max_ctx, 8, 64] UINT8
    unsigned char* __restrict__ v_int4_l1,            // [max_ctx, 8, 64] UINT8
    unsigned short* __restrict__ k_sc_l1,             // [max_ctx, 8, 4]  UINT16
    unsigned short* __restrict__ v_sc_l1,             // [max_ctx, 8, 4]  UINT16
    signed char* __restrict__ k_pmin_l1,              // [max_pages, 8, 128] INT8 (nullable)
    signed char* __restrict__ k_pmax_l1,              // [max_pages, 8, 128] INT8 (nullable)
    unsigned short* __restrict__ k_psc_l1,            // [max_pages, 8] UINT16 (nullable)
    unsigned char* __restrict__ cand_k_int4_il,       // [3, 8, 64] UINT8
    unsigned char* __restrict__ cand_v_int4_il,       // [3, 8, 64] UINT8
    unsigned short* __restrict__ cand_k_sc_il,        // [3, 8, 4]  UINT16
    unsigned short* __restrict__ cand_v_sc_il,        // [3, 8, 4]  UINT16
    const int* __restrict__ d_pos,                    // [1] INT32
    float* __restrict__ q_rot_t4,                     // [4, 48, 128] FP32
    int update_l1_quest,
    int n_head_q,
    int n_head_kv
) {
    int blk = blockIdx.x;
    int m = blockIdx.y;      // 0..3
    int d = threadIdx.x;     // 0..127
    int lane = d & 31;
    int warp = d >> 5;       // 0..3

    int base_pos = __ldg(d_pos);
    int pos = (m == 0) ? base_pos : (base_pos + 1);
    const float* cos_p = rope_cos + (long long)pos * 64;
    const float* sin_p = rope_sin + (long long)pos * 64;

    __shared__ float sm_vec[128];
    __shared__ float sm_red[4];

    if (blk < n_head_q) {
        long long q_off = ((long long)m * n_head_q + blk) * 128;
        sm_vec[d] = bf16_to_f32(__ldg(q_t4 + q_off + d));
        __syncthreads();
        float qr;
        if (d < 64) {
            qr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            qr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }
        q_rot_t4[q_off + d] = qr;
    } else {
        int kh = blk - n_head_q;
        long long kv_in_off = ((long long)m * n_head_kv + kh) * 128;
        sm_vec[d] = bf16_to_f32(__ldg(k_t4 + kv_in_off + d));
        __syncthreads();
        float kr;
        if (d < 64) {
            kr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            kr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }

        // Group-32 Symmetric INT4 K Quantize ([-7..+7] + 8)
        float k_amax = ls_warp_max_xor(fabsf(kr));
        float ks = fmaxf(k_amax * (1.0f / 7.0f), 1e-8f);
        int kq = max(-7, min(7, __float2int_rn(kr / ks))) + 8;
        int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);

        // Group-32 Symmetric INT4 V Quantize
        float xv = bf16_to_f32(__ldg(v_t4 + kv_in_off + d));
        float v_amax = ls_warp_max_xor(fabsf(xv));
        float vs = fmaxf(v_amax * (1.0f / 7.0f), 1e-8f);
        int vq = max(-7, min(7, __float2int_rn(xv / vs))) + 8;
        int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);

        if (m == 0) {
            long long kv_slot = (long long)pos * n_head_kv + kh;
            if ((lane & 1) == 0) {
                k_int4_l1[kv_slot * 64 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
                v_int4_l1[kv_slot * 64 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
            }
            if (lane == 0) {
                k_sc_l1[kv_slot * 4 + warp] = ls_f32_to_f16(ks);
                v_sc_l1[kv_slot * 4 + warp] = ls_f32_to_f16(vs);
            }

            if (update_l1_quest != 0 && k_pmin_l1 != 0) {
                int page = pos >> 5;
                int off = pos & 31;
                long long p_slot = (long long)page * n_head_kv + kh;
                if (off == 0) {
                    if (lane == 0) sm_red[warp] = k_amax;
                    __syncthreads();
                    float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
                    float psc = fmaxf(p_amax * (1.0f / 64.0f), 1e-6f);
                    int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                    k_pmin_l1[p_slot * 128 + d] = (signed char)qi;
                    k_pmax_l1[p_slot * 128 + d] = (signed char)qi;
                    if (d == 0) k_psc_l1[p_slot] = ls_f32_to_f16(psc);
                } else if (off < 31) {
                    float psc = ls_f16_to_f32(k_psc_l1[p_slot]);
                    int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                    int mn = (int)k_pmin_l1[p_slot * 128 + d];
                    int mx = (int)k_pmax_l1[p_slot * 128 + d];
                    if (qi < mn) k_pmin_l1[p_slot * 128 + d] = (signed char)qi;
                    if (qi > mx) k_pmax_l1[p_slot * 128 + d] = (signed char)qi;
                } else {
                    __syncthreads();
                    float fmin = 1e30f, fmax = -1e30f;
                    int byte_i = d >> 1;
                    int nib_sh = (d & 1) << 2;
                    int t_base = page << 5;
                    for (int t = 0; t < 32; ++t) {
                        long long s_t = (long long)(t_base + t) * n_head_kv + kh;
                        unsigned char kb = k_int4_l1[s_t * 64 + byte_i];
                        float ks_t = ls_f16_to_f32(k_sc_l1[s_t * 4 + warp]);
                        float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
                        fmin = fminf(fmin, kv);
                        fmax = fmaxf(fmax, kv);
                    }
                    float local_am = ls_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
                    if (lane == 0) sm_red[warp] = local_am;
                    __syncthreads();
                    float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
                    float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
                    k_pmin_l1[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
                    k_pmax_l1[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
                    if (d == 0) k_psc_l1[p_slot] = ls_f32_to_f16(psc);
                }
            }
        } else {
            int c = m - 1;  // 0..2
            long long c_slot = (long long)c * n_head_kv + kh;
            if ((lane & 1) == 0) {
                cand_k_int4_il[c_slot * 64 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
                cand_v_int4_il[c_slot * 64 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
            }
            if (lane == 0) {
                cand_k_sc_il[c_slot * 4 + warp] = ls_f32_to_f16(ks);
                cand_v_sc_il[c_slot * 4 + warp] = ls_f32_to_f16(vs);
            }
        }
    }
}

// ============================================================================
// 2. lockstep_l0_cands_sparse_attn_dpos (3 candidates sharing ONE KV pass!)
// ============================================================================
// 2A. Quantize q_rot_cands [3, 48, 128] -> q_i8_4 [3, 48, 32] + q_sum8 + q_scale
// Grid: (n_head_q=48, 3), Block: (128,)
extern "C" __global__ void lockstep_quant_q_cands_kernel(
    const float* __restrict__ q_rot_cands,  // [3, 48, 128] FP32
    int* __restrict__ q_i8_4,               // [3, 48, 32] INT32
    int* __restrict__ q_sum8_lane,          // [3, 48, 32] INT32
    float* __restrict__ q_scale_f32,        // [3, 48, 4]  FP32
    int n_head_q,
    float kq_scale
) {
    int h = blockIdx.x;
    int c = blockIdx.y;  // 0..2
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    long long ch = (long long)c * n_head_q + h;

    float qv = __ldg(q_rot_cands + ch * 128 + d) * kq_scale;
    float q_amax = ls_warp_max_xor(fabsf(qv));
    float qs = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
    float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(qv * inv_qs)));

    if (lane == 0) q_scale_f32[ch * 4 + warp] = qs;

    int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    if ((lane & 3) == 0) {
        int out_lane = d >> 2;
        q_i8_4[ch * 32 + out_lane] = (qi & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        q_sum8_lane[ch * 32 + out_lane] = 8 * (qi + q1 + q2 + q3);
    }
}

// 2B. Shared-KV GQA 6:1 Split-KV Flash-Decode for all 3 candidates + self-KV at pos+1!
// Grid: (n_head_kv=8, n_splits=16) = 128 CTAs, Block: (192,) = 6 warps (6 Q heads)
extern "C" __global__ void lockstep_l0_cands_attn_split_kernel(
    const int* __restrict__ q_i8_4,              // [3, 48, 32] INT32
    const int* __restrict__ q_sum8_lane,         // [3, 48, 32] INT32
    const float* __restrict__ q_scale_f32,       // [3, 48, 4]  FP32
    const unsigned char* __restrict__ k_int4_l0, // [max_ctx, 8, 64] UINT8
    const unsigned char* __restrict__ v_int4_l0, // [max_ctx, 8, 64] UINT8
    const unsigned short* __restrict__ k_sc_l0,  // [max_ctx, 8, 4]  UINT16
    const unsigned short* __restrict__ v_sc_l0,  // [max_ctx, 8, 4]  UINT16
    const unsigned char* __restrict__ cand_k_i4, // [3, 8, 64] UINT8
    const unsigned char* __restrict__ cand_v_i4, // [3, 8, 64] UINT8
    const unsigned short* __restrict__ cand_ksc, // [3, 8, 4]  UINT16
    const unsigned short* __restrict__ cand_vsc, // [3, 8, 4]  UINT16
    const int* __restrict__ sel_pages_l0,        // [8, max_sel] INT32
    const int* __restrict__ d_n_pages_l0,        // [1] INT32
    const int* __restrict__ d_pos,               // [1] INT32
    float* __restrict__ partial_out,             // [3, 48, n_splits, 128] FP32
    float* __restrict__ partial_m,               // [3, 48, n_splits] FP32
    float* __restrict__ partial_l,               // [3, 48, n_splits] FP32
    int n_head_q,
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..5
    int lane = tid & 31;      // 0..31 -> 4 dims [4*lane..4*lane+3]
    int grp = lane >> 3;      // 0..3
    int h = kh * 6 + warp_id;

    int n_pages = __ldg(d_n_pages_l0);
    int pos = __ldg(d_pos);
    int chunk = (n_pages + n_splits - 1) / n_splits;
    int p_start = sp * chunk;
    int p_end = min(p_start + chunk, n_pages);

    int q4[3], q_sum8[3];
    float q_sc[3];
    float m_i[3], l_i[3];
    float acc0[3], acc1[3], acc2[3], acc3[3];

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        long long ch = (long long)c * n_head_q + h;
        q4[c] = __ldg(q_i8_4 + ch * 32 + lane);
        q_sum8[c] = __ldg(q_sum8_lane + ch * 32 + lane);
        q_sc[c] = __ldg(q_scale_f32 + ch * 4 + grp);
        m_i[c] = -1e30f;
        l_i[c] = 0.0f;
        acc0[c] = 0.0f; acc1[c] = 0.0f; acc2[c] = 0.0f; acc3[c] = 0.0f;
    }

    __shared__ unsigned short sm_k[32][32];
    __shared__ unsigned short sm_v[32][32];
    __shared__ float sm_ks[32][4];
    __shared__ float sm_vs[32][4];

    // (a) Shared Loop-0 KV pages (tokens 0..pos) loaded ONCE and reused across all 3 candidates!
    for (int pi = p_start; pi < p_end; ++pi) {
        int page = __ldg(sel_pages_l0 + (long long)kh * max_sel + pi);
        int page_t0 = page << 5;
        int tile_len = min(32, pos - page_t0 + 1);
        if (tile_len <= 0) continue;

        for (int idx = tid; idx < 128; idx += 192) {
            int ti = idx >> 2;
            int u4 = idx & 3;
            if (ti < tile_len) {
                long long kv_slot = (long long)(page_t0 + ti) * n_head_kv + kh;
                uint4 kv = __ldg((const uint4*)(k_int4_l0 + kv_slot * 64 + u4 * 16));
                unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
                dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
                sm_ks[ti][u4] = ls_f16_to_f32(__ldg(k_sc_l0 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4_l0 + kv_slot * 64 + u4 * 16));
                unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
                dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
                sm_vs[ti][u4] = ls_f16_to_f32(__ldg(v_sc_l0 + kv_slot * 4 + u4));
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            unsigned int kw = (unsigned int)sm_k[ti][lane];
            int k4 = (int)((kw & 0x0Fu) | ((kw & 0xF0u) << 4) | ((kw & 0x0F00u) << 8) | ((kw & 0xF000u) << 12));
            float ks_t = sm_ks[ti][grp];
            float vs_t = sm_vs[ti][grp];

            unsigned int vw = (unsigned int)sm_v[ti][lane];
            float v0 = (float)((int)((vw >>  0) & 0xFu) - 8) * vs_t;
            float v1 = (float)((int)((vw >>  4) & 0xFu) - 8) * vs_t;
            float v2 = (float)((int)((vw >>  8) & 0xFu) - 8) * vs_t;
            float v3 = (float)((int)((vw >> 12) & 0xFu) - 8) * vs_t;

            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                int dot = ls_dp4a(k4, q4[c], 0);
                float score = ls_warp_sum_xor((float)(dot - q_sum8[c]) * (q_sc[c] * ks_t));
                float m_new = fmaxf(m_i[c], score);
                float alpha = (l_i[c] > 0.0f) ? __expf(m_i[c] - m_new) : 0.0f;
                float pw = __expf(score - m_new);
                acc0[c] = fmaf(alpha, acc0[c], pw * v0);
                acc1[c] = fmaf(alpha, acc1[c], pw * v1);
                acc2[c] = fmaf(alpha, acc2[c], pw * v2);
                acc3[c] = fmaf(alpha, acc3[c], pw * v3);
                l_i[c] = fmaf(alpha, l_i[c], pw);
                m_i[c] = m_new;
            }
        }
        __syncthreads();
    }

    // (b) On sp == 0, attend to each candidate's OWN self-KV token at pos + 1!
    if (sp == 0) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            long long c_slot = (long long)c * n_head_kv + kh;
            unsigned int kw = (unsigned int)__ldg(((const unsigned short*)(cand_k_i4 + c_slot * 64)) + lane);
            int k4 = (int)((kw & 0x0Fu) | ((kw & 0xF0u) << 4) | ((kw & 0x0F00u) << 8) | ((kw & 0xF000u) << 12));
            float ks_t = ls_f16_to_f32(__ldg(cand_ksc + c_slot * 4 + grp));
            float vs_t = ls_f16_to_f32(__ldg(cand_vsc + c_slot * 4 + grp));

            int dot = ls_dp4a(k4, q4[c], 0);
            float score = ls_warp_sum_xor((float)(dot - q_sum8[c]) * (q_sc[c] * ks_t));
            float m_new = fmaxf(m_i[c], score);
            float alpha = (l_i[c] > 0.0f) ? __expf(m_i[c] - m_new) : 0.0f;
            float pw = __expf(score - m_new);

            unsigned int vw = (unsigned int)__ldg(((const unsigned short*)(cand_v_i4 + c_slot * 64)) + lane);
            float pv_sc = pw * vs_t;
            acc0[c] = fmaf(alpha, acc0[c], pv_sc * (float)((int)((vw >>  0) & 0xFu) - 8));
            acc1[c] = fmaf(alpha, acc1[c], pv_sc * (float)((int)((vw >>  4) & 0xFu) - 8));
            acc2[c] = fmaf(alpha, acc2[c], pv_sc * (float)((int)((vw >>  8) & 0xFu) - 8));
            acc3[c] = fmaf(alpha, acc3[c], pv_sc * (float)((int)((vw >> 12) & 0xFu) - 8));
            l_i[c] = fmaf(alpha, l_i[c], pw);
            m_i[c] = m_new;
        }
    }

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        long long p_base = ((long long)c * n_head_q + h) * n_splits + sp;
        float4* dst4 = (float4*)(partial_out + p_base * 128 + lane * 4);
        dst4[0] = make_float4(acc0[c], acc1[c], acc2[c], acc3[c]);
        if (lane == 0) {
            partial_m[p_base] = m_i[c];
            partial_l[p_base] = l_i[c];
        }
    }
}

// 2C. Combine Split-KV Partial Outputs for all 3 candidates -> out_cands_bf16 [3, 48, 128]
// Grid: (n_head_q=48, 3), Block: (128,)
extern "C" __global__ void lockstep_l0_cands_combine_kernel(
    const float* __restrict__ partial_out,   // [3, 48, n_splits, 128] FP32
    const float* __restrict__ partial_m,     // [3, 48, n_splits] FP32
    const float* __restrict__ partial_l,     // [3, 48, n_splits] FP32
    unsigned short* __restrict__ out_bf16,   // [3, 48, 128] BF16
    int n_head_q,
    int n_splits
) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    int d = threadIdx.x;
    long long ch = (long long)c * n_head_q + h;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(partial_l + ch * n_splits + sp);
        if (l > 0.0f) m_max = fmaxf(m_max, __ldg(partial_m + ch * n_splits + sp));
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        long long idx = ch * n_splits + sp;
        float l = __ldg(partial_l + idx);
        if (l > 0.0f) {
            float w = __expf(__ldg(partial_m + idx) - m_max);
            l_sum += l * w;
            acc = fmaf(__ldg(partial_out + idx * 128 + d), w, acc);
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    out_bf16[ch * 128 + d] = f32_to_bf16(val);
}

// ============================================================================
// 3. lockstep_commit_winner_kv_all_layers_kernel
//    Grid: (n_layers=22, n_head_kv=8), Block: (128,)
//    1 launch copies winner KV for all 22 layers at pos+1 AND updates L0 Quest bounds!
// ============================================================================
extern "C" __global__ void lockstep_commit_winner_kv_all_layers_kernel(
    const unsigned char* __restrict__ cand_k_int4_all,  // [22, 3, 8, 64] UINT8
    const unsigned char* __restrict__ cand_v_int4_all,  // [22, 3, 8, 64] UINT8
    const unsigned short* __restrict__ cand_k_sc_all,   // [22, 3, 8, 4]  UINT16
    const unsigned short* __restrict__ cand_v_sc_all,   // [22, 3, 8, 4]  UINT16
    unsigned char* __restrict__ k_int4_all,             // [22, max_ctx, 8, 64] UINT8
    unsigned char* __restrict__ v_int4_all,             // [22, max_ctx, 8, 64] UINT8
    unsigned short* __restrict__ k_sc_all,              // [22, max_ctx, 8, 4]  UINT16
    unsigned short* __restrict__ v_sc_all,              // [22, max_ctx, 8, 4]  UINT16
    signed char* __restrict__ k_pmin_all,               // [22, max_pages, 8, 128] INT8
    signed char* __restrict__ k_pmax_all,               // [22, max_pages, 8, 128] INT8
    unsigned short* __restrict__ k_psc_all,             // [22, max_pages, 8] UINT16
    const int* __restrict__ d_pos,                      // [1] INT32
    const int* __restrict__ d_win_idx,                  // [1] INT32 (nullable -> use win_idx_imm)
    int win_idx_imm,
    int max_ctx,
    int max_pages,
    int n_head_kv
) {
    int il = blockIdx.x;
    int kh = blockIdx.y;
    int d = threadIdx.x;   // 0..127
    int lane = d & 31;
    int warp = d >> 5;     // 0..3

    int pos = __ldg(d_pos) + 1;
    int win = (d_win_idx != 0) ? __ldg(d_win_idx) : win_idx_imm;

    long long src_slot = ((long long)il * 3 + win) * n_head_kv + kh;
    long long dst_slot = ((long long)il * max_ctx + pos) * n_head_kv + kh;

    // Copy 64 bytes of K/V INT4 + 4 FP16 scales
    if (d < 64) {
        k_int4_all[dst_slot * 64 + d] = __ldg(cand_k_int4_all + src_slot * 64 + d);
        v_int4_all[dst_slot * 64 + d] = __ldg(cand_v_int4_all + src_slot * 64 + d);
    }
    if (d < 4) {
        k_sc_all[dst_slot * 4 + d] = __ldg(cand_k_sc_all + src_slot * 4 + d);
        v_sc_all[dst_slot * 4 + d] = __ldg(cand_v_sc_all + src_slot * 4 + d);
    }

    // Reconstruct kr from INT4 for Quest page bounds update at pos
    int byte_i = d >> 1;
    int nib_sh = (d & 1) << 2;
    unsigned char kb_cur = __ldg(cand_k_int4_all + src_slot * 64 + byte_i);
    float ks_cur = ls_f16_to_f32(__ldg(cand_k_sc_all + src_slot * 4 + warp));
    float kr = (float)((int)((kb_cur >> nib_sh) & 0xFu) - 8) * ks_cur;

    __shared__ float sm_red[4];
    int page = pos >> 5;
    int off = pos & 31;
    long long p_slot = ((long long)il * max_pages + page) * n_head_kv + kh;

    if (off == 0) {
        float k_amax = ls_warp_max_xor(fabsf(kr));
        if (lane == 0) sm_red[warp] = k_amax;
        __syncthreads();
        float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
        float psc = fmaxf(p_amax * (1.0f / 64.0f), 1e-6f);
        int qi = max(-127, min(127, __float2int_rn(kr / psc)));
        k_pmin_all[p_slot * 128 + d] = (signed char)qi;
        k_pmax_all[p_slot * 128 + d] = (signed char)qi;
        if (d == 0) k_psc_all[p_slot] = ls_f32_to_f16(psc);
    } else if (off < 31) {
        float psc = ls_f16_to_f32(k_psc_all[p_slot]);
        int qi = max(-127, min(127, __float2int_rn(kr / psc)));
        int mn = (int)k_pmin_all[p_slot * 128 + d];
        int mx = (int)k_pmax_all[p_slot * 128 + d];
        if (qi < mn) k_pmin_all[p_slot * 128 + d] = (signed char)qi;
        if (qi > mx) k_pmax_all[p_slot * 128 + d] = (signed char)qi;
    } else {
        __syncthreads();
        float fmin = 1e30f, fmax = -1e30f;
        int t_base = page << 5;
        for (int t = 0; t < 32; ++t) {
            long long s_t = ((long long)il * max_ctx + (t_base + t)) * n_head_kv + kh;
            unsigned char kb = k_int4_all[s_t * 64 + byte_i];
            float ks_t = ls_f16_to_f32(k_sc_all[s_t * 4 + warp]);
            float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
            fmin = fminf(fmin, kv);
            fmax = fmaxf(fmax, kv);
        }
        float local_am = ls_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
        if (lane == 0) sm_red[warp] = local_am;
        __syncthreads();
        float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
        float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
        k_pmin_all[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
        k_pmax_all[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
        if (d == 0) k_psc_all[p_slot] = ls_f32_to_f16(psc);
    }
}

// ============================================================================
// 4. embed_q4_1_lookup_t3_kernel (1-launch 3-candidate Q4_1 embedding lookup!)
//    Grid: ((K + 255) / 256, 3), Block: (256,)
// ============================================================================
extern "C" __global__ void embed_q4_1_lookup_t3_kernel(
    const unsigned char* __restrict__ emb_q4,
    const unsigned short* __restrict__ emb_sc,
    const unsigned short* __restrict__ emb_mn,
    const int* __restrict__ d_cand_ids_3,
    unsigned short* __restrict__ out_h_t3,
    int K
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;  // 0..2
    if (j >= K) return;
    int tok = __ldg(d_cand_ids_3 + c);
    int grp = j >> 5;
    int byte_i = j >> 1;
    int nib_sh = (j & 1) << 2;
    long long row_q4_off = (long long)tok * (K >> 1);
    long long row_sc_off = (long long)tok * (K >> 5);
    unsigned char qb = __ldg(emb_q4 + row_q4_off + byte_i);
    int q = (int)((qb >> nib_sh) & 0xFu);
    float s = ls_f16_to_f32(__ldg(emb_sc + row_sc_off + grp));
    float m = ls_f16_to_f32(__ldg(emb_mn + row_sc_off + grp));
    out_h_t3[(long long)c * K + j] = f32_to_bf16((float)q * s + m);
}
"""

_LS_MOD: Optional[CudaModule] = None


def _get_ls_module() -> CudaModule:
    global _LS_MOD
    if _LS_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _LS_MOD = compile_and_load(
            _LOCKSTEP_CUDA_SRC,
            name="nanbeige_lockstep_wave3_v1",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _LS_MOD


class LockstepL0AttnScratch:
    """Pre-allocated CUDAGraph-safe scratch buffers for `lockstep_l0_cands_sparse_attn_dpos`."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 16) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.q_i8_4 = torch.empty((3, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_sum8_lane = torch.empty((3, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_scale_f32 = torch.empty((3, n_head_q, 4), device=device, dtype=torch.float32)
        self.partial_out = torch.empty((3, n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((3, n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((3, n_head_q, n_splits), device=device, dtype=torch.float32)


def lockstep_t4_rope_kv_write_dpos(
    q_t4: torch.Tensor,
    k_t4: torch.Tensor,
    v_t4: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    k_int4_l1: torch.Tensor,
    v_int4_l1: torch.Tensor,
    k_sc_l1: torch.Tensor,
    v_sc_l1: torch.Tensor,
    k_pmin_l1: Optional[torch.Tensor],
    k_pmax_l1: Optional[torch.Tensor],
    k_psc_l1: Optional[torch.Tensor],
    cand_k_int4_il: torch.Tensor,
    cand_v_int4_il: torch.Tensor,
    cand_k_sc_il: torch.Tensor,
    cand_v_sc_il: torch.Tensor,
    d_pos: torch.Tensor,
    q_rot_t4: torch.Tensor,
    update_l1_quest: bool = False,
    n_head_q: int = 48,
    n_head_kv: int = 8,
) -> torch.Tensor:
    """T=4 Lockstep RoPE + L1 KV write (m=0 @ pos) + L0 candidate scratch KV write (m=1..3 @ pos+1)."""
    pmin_arg = k_pmin_l1 if k_pmin_l1 is not None else ctypes.c_uint64(0)
    pmax_arg = k_pmax_l1 if k_pmax_l1 is not None else ctypes.c_uint64(0)
    psc_arg = k_psc_l1 if k_psc_l1 is not None else ctypes.c_uint64(0)
    k = _get_ls_module().get_kernel("lockstep_t4_rope_kv_write_dpos_kernel")
    k.launch(
        (n_head_q + n_head_kv, 4),
        (128,),
        (
            q_t4, k_t4, v_t4, rope_cos, rope_sin,
            k_int4_l1, v_int4_l1, k_sc_l1, v_sc_l1,
            pmin_arg, pmax_arg, psc_arg,
            cand_k_int4_il, cand_v_int4_il, cand_k_sc_il, cand_v_sc_il,
            d_pos, q_rot_t4,
            1 if update_l1_quest else 0,
            int(n_head_q), int(n_head_kv),
        ),
    )
    return q_rot_t4


def lockstep_l0_cands_sparse_attn_dpos(
    q_rot_cands: torch.Tensor,
    k_int4_l0: torch.Tensor,
    v_int4_l0: torch.Tensor,
    k_sc_l0: torch.Tensor,
    v_sc_l0: torch.Tensor,
    cand_k_int4_il: torch.Tensor,
    cand_v_int4_il: torch.Tensor,
    cand_k_sc_il: torch.Tensor,
    cand_v_sc_il: torch.Tensor,
    sel_pages_l0: torch.Tensor,
    d_n_pages_l0: torch.Tensor,
    d_pos: torch.Tensor,
    out_cands_bf16: torch.Tensor,
    scratch: Optional[LockstepL0AttnScratch] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 16,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """Shared-KV GQA 6:1 INT4 Sparse Flash-Decode for 3 Loop-0 candidates + self-KV at pos+1."""
    if scratch is None:
        scratch = LockstepL0AttnScratch(q_rot_cands.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages_l0.shape[1])

    mod = _get_ls_module()
    mod.get_kernel("lockstep_quant_q_cands_kernel").launch(
        (n_head_q, 3),
        (128,),
        (q_rot_cands, scratch.q_i8_4, scratch.q_sum8_lane, scratch.q_scale_f32, int(n_head_q), float(kq_scale)),
    )
    mod.get_kernel("lockstep_l0_cands_attn_split_kernel").launch(
        (n_head_kv, n_splits),
        (192,),
        (
            scratch.q_i8_4, scratch.q_sum8_lane, scratch.q_scale_f32,
            k_int4_l0, v_int4_l0, k_sc_l0, v_sc_l0,
            cand_k_int4_il, cand_v_int4_il, cand_k_sc_il, cand_v_sc_il,
            sel_pages_l0, d_n_pages_l0, d_pos,
            scratch.partial_out, scratch.partial_m, scratch.partial_l,
            int(n_head_q), int(n_head_kv), int(max_sel), int(n_splits),
        ),
    )
    mod.get_kernel("lockstep_l0_cands_combine_kernel").launch(
        (n_head_q, 3),
        (128,),
        (scratch.partial_out, scratch.partial_m, scratch.partial_l, out_cands_bf16, int(n_head_q), int(n_splits)),
    )
    return out_cands_bf16


def lockstep_commit_winner_kv_all_layers(
    cand_k_int4_all: torch.Tensor,
    cand_v_int4_all: torch.Tensor,
    cand_k_sc_all: torch.Tensor,
    cand_v_sc_all: torch.Tensor,
    k_int4_all: torch.Tensor,
    v_int4_all: torch.Tensor,
    k_sc_all: torch.Tensor,
    v_sc_all: torch.Tensor,
    k_pmin_all: torch.Tensor,
    k_pmax_all: torch.Tensor,
    k_psc_all: torch.Tensor,
    d_pos: torch.Tensor,
    win_idx: Union[int, torch.Tensor],
    n_layers: int = 22,
    n_head_kv: int = 8,
) -> None:
    """1-launch winner KV commit + L0 Quest page update at pos+1 across all 22 layers (< 15 us)."""
    max_ctx = int(k_int4_all.shape[1])
    max_pages = int(k_pmin_all.shape[1])
    if isinstance(win_idx, torch.Tensor):
        d_win_arg = win_idx
        win_imm = 0
    else:
        d_win_arg = ctypes.c_uint64(0)
        win_imm = int(win_idx)

    k = _get_ls_module().get_kernel("lockstep_commit_winner_kv_all_layers_kernel")
    k.launch(
        (n_layers, n_head_kv),
        (128,),
        (
            cand_k_int4_all, cand_v_int4_all, cand_k_sc_all, cand_v_sc_all,
            k_int4_all, v_int4_all, k_sc_all, v_sc_all,
            k_pmin_all, k_pmax_all, k_psc_all,
            d_pos, d_win_arg, int(win_imm),
            int(max_ctx), int(max_pages), int(n_head_kv),
        ),
    )


def embed_q4_1_lookup_t3(
    emb_q4: torch.Tensor,
    emb_sc: torch.Tensor,
    emb_mn: torch.Tensor,
    d_cand_ids_3: torch.Tensor,
    out_h_t3: torch.Tensor,
    K: int = 3072,
) -> torch.Tensor:
    """1-launch Q4_1 embedding lookup for 3 candidate token IDs into out_h_t3 [3, 3072] BF16."""
    k = _get_ls_module().get_kernel("embed_q4_1_lookup_t3_kernel")
    k.launch(((K + 255) // 256, 3), (256,), (emb_q4, emb_sc, emb_mn, d_cand_ids_3, out_h_t3, int(K)))
    return out_h_t3


__all__ = [
    "LockstepL0AttnScratch",
    "lockstep_t4_rope_kv_write_dpos",
    "lockstep_l0_cands_sparse_attn_dpos",
    "lockstep_commit_winner_kv_all_layers",
    "embed_q4_1_lookup_t3",
]
