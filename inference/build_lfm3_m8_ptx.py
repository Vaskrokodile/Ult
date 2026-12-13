"""100% CPU-Only NVRTC Compiler for 1-Read M=8 BitPlane-LOP3 FFN + C2F Megakernels
(`E:\\models\\lfm3_rust_bin\\lfm3_m8_verify.ptx`, 0 MB extra weights, ZERO atomicAdd!).

Kernels (all <= 35 KB static SMEM — zero dynamic SMEM attribute needed on sm_86!):
  1. `bp_w1_hi_lo_m8_kernel`:          33.8 KB SMEM, 1-Read W1_hi + union-sparse W1_lo across M=8
  2. `bp_w3_mul_m8_kernel`:            34.8 KB SMEM, 1-Read union-sparse W3 * gate across M=8
  3. `ktransposed_w2_m8_stage1_kernel`: 8.0 KB SMEM, 1-Read union-sparse W2_t across M=8 (ZERO atomicAdd!)
  4. `ktransposed_w2_m8_sandwich_epilogue_kernel`: deterministic 14-split sum + Sandwich RMSNorm + Res
  5. `c2f_proj_128_m8_kernel`:          4.0 KB SMEM, 1-Launch 1-Read V_proj across M=8
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import cuda_runtime

OUT_PTX = Path(r"E:\models\lfm3_rust_bin\lfm3_m8_verify.ptx")

_M8_CUDA_SRC = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned int pack_f32_to_h2(float a, float b) {
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return ((unsigned int)hb << 16) | (unsigned int)ha;
}

__device__ __forceinline__ float h2_sum_to_f32(unsigned int h2) {
    unsigned short lo = (unsigned short)(h2 & 0xFFFFu);
    unsigned short hi = (unsigned short)(h2 >> 16);
    float flo, fhi;
    asm("cvt.f32.f16 %0, %1;" : "=f"(flo) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(fhi) : "h"(hi));
    return flo + fhi;
}

__device__ __forceinline__ void unpack_uint4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

__device__ __forceinline__ uint4 pack_uint4_bf16(const float in[8]) {
    uint4 v;
    v.x = ((unsigned int)f32_to_bf16(in[1]) << 16) | (unsigned int)f32_to_bf16(in[0]);
    v.y = ((unsigned int)f32_to_bf16(in[3]) << 16) | (unsigned int)f32_to_bf16(in[2]);
    v.z = ((unsigned int)f32_to_bf16(in[5]) << 16) | (unsigned int)f32_to_bf16(in[4]);
    v.w = ((unsigned int)f32_to_bf16(in[7]) << 16) | (unsigned int)f32_to_bf16(in[6]);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float poly_silu(float x) {
    if (x >= 6.0f) return x;
    if (x <= -6.0f) return 0.0f;
    float x2 = x * x;
    float p = -7.682503877339818e-9f;
    p = fmaf(p, x2,  9.240384674468276e-7f);
    p = fmaf(p, x2, -4.465147209046669e-5f);
    p = fmaf(p, x2,  1.1429571580494403e-3f);
    p = fmaf(p, x2, -1.8061538787143873e-2f);
    p = fmaf(p, x2,  2.4745779063419157e-1f);
    float sig = fminf(fmaxf(fmaf(p, x, 0.5f), 0.0f), 1.0f);
    return x * sig;
}

__device__ __forceinline__ float exact_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void stage_x_q2_k2048(
    const float nf[8],
    int tid,
    uint4 sm_x[8][32],
    float sm_sx[32]
) {
    int chunk16 = tid >> 1;
    int g = chunk16 >> 2;
    int c = chunk16 & 3;
    int half = tid & 1;

    float s0 = half ? nf[0] : nf[4];
    float s1 = half ? nf[1] : nf[5];
    float s2 = half ? nf[2] : nf[6];
    float s3 = half ? nf[3] : nf[7];

    float r0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    float r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    float r2 = __shfl_xor_sync(0xffffffffu, s2, 1);
    float r3 = __shfl_xor_sync(0xffffffffu, s3, 1);

    if (half == 0) {
        sm_x[c * 2 + 0][g] = make_uint4(
            pack_f32_to_h2(nf[0], r0), pack_f32_to_h2(nf[1], r1),
            pack_f32_to_h2(nf[2], r2), pack_f32_to_h2(nf[3], r3)
        );
    } else {
        sm_x[c * 2 + 1][g] = make_uint4(
            pack_f32_to_h2(r0, nf[4]), pack_f32_to_h2(r1, nf[5]),
            pack_f32_to_h2(r2, nf[6]), pack_f32_to_h2(r3, nf[7])
        );
    }

    float sx = ((nf[0] + nf[1]) + (nf[2] + nf[3])) + ((nf[4] + nf[5]) + (nf[6] + nf[7]));
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    sx += __shfl_xor_sync(0xffffffffu, sx, 4);
    if ((tid & 7) == 0) sm_sx[tid >> 3] = sx;
}

__device__ __forceinline__ void stage_x_q4_k2048(
    const float nf[8],
    int tid,
    uint4 sm_x[2][4][32],
    float sm_sx[2][32]
) {
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = make_uint4(
        pack_f32_to_h2(nf[0], nf[4]), pack_f32_to_h2(nf[1], nf[5]),
        pack_f32_to_h2(nf[2], nf[6]), pack_f32_to_h2(nf[3], nf[7])
    );
    float sx4 = ((nf[0] + nf[1]) + (nf[2] + nf[3])) + ((nf[4] + nf[5]) + (nf[6] + nf[7]));
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 1);
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx4;
}

__device__ __forceinline__ void dot_word16_q2_m8_h2(
    unsigned int w2,
    const uint4 sm_x[8][8][32],
    int slot0,
    int slot1,
    int lane,
    unsigned int acc[8]
) {
    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M2 = 0x64026402u;
    unsigned int h, q;

    #define Q2_M8(SHIFT, SLOT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? w2 : (w2 >> (SHIFT))), "r"(MASK_LO), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[0]) : "r"(q), "r"(sm_x[0][SLOT][lane].COMP), "r"(acc[0])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[1]) : "r"(q), "r"(sm_x[1][SLOT][lane].COMP), "r"(acc[1])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[2]) : "r"(q), "r"(sm_x[2][SLOT][lane].COMP), "r"(acc[2])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[3]) : "r"(q), "r"(sm_x[3][SLOT][lane].COMP), "r"(acc[3])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[4]) : "r"(q), "r"(sm_x[4][SLOT][lane].COMP), "r"(acc[4])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[5]) : "r"(q), "r"(sm_x[5][SLOT][lane].COMP), "r"(acc[5])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[6]) : "r"(q), "r"(sm_x[6][SLOT][lane].COMP), "r"(acc[6])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[7]) : "r"(q), "r"(sm_x[7][SLOT][lane].COMP), "r"(acc[7])); \
    } while (0)

    Q2_M8( 0, slot0, x); Q2_M8( 2, slot0, y); Q2_M8( 4, slot0, z); Q2_M8( 6, slot0, w);
    Q2_M8( 8, slot1, x); Q2_M8(10, slot1, y); Q2_M8(12, slot1, z); Q2_M8(14, slot1, w);
    #undef Q2_M8
}

__device__ __forceinline__ void dot_word8_q4_m8_h2(
    unsigned int pk,
    const uint4 sm_x[8][2][4][32],
    int ch,
    int p_idx,
    int lane,
    unsigned int acc[8]
) {
    const unsigned int MASK    = 0x000F000Fu;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;
    unsigned int h, q;

    #define Q4_M8(SHIFT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? pk : (pk >> (SHIFT))), "r"(MASK), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M8)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[0]) : "r"(q), "r"(sm_x[0][ch][p_idx][lane].COMP), "r"(acc[0])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[1]) : "r"(q), "r"(sm_x[1][ch][p_idx][lane].COMP), "r"(acc[1])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[2]) : "r"(q), "r"(sm_x[2][ch][p_idx][lane].COMP), "r"(acc[2])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[3]) : "r"(q), "r"(sm_x[3][ch][p_idx][lane].COMP), "r"(acc[3])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[4]) : "r"(q), "r"(sm_x[4][ch][p_idx][lane].COMP), "r"(acc[4])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[5]) : "r"(q), "r"(sm_x[5][ch][p_idx][lane].COMP), "r"(acc[5])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[6]) : "r"(q), "r"(sm_x[6][ch][p_idx][lane].COMP), "r"(acc[6])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[7]) : "r"(q), "r"(sm_x[7][ch][p_idx][lane].COMP), "r"(acc[7])); \
    } while (0)

    Q4_M8(0, x); Q4_M8(4, y); Q4_M8(8, z); Q4_M8(12, w);
    #undef Q4_M8
}

// ============================================================================
// 1. 1-Read M=8 RMSNorm + BitPlane W1(hi + union-sparse lo) + SiLU (33.8 KB SMEM!)
//    Grid: (84, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void bp_w1_hi_lo_m8_kernel(
    const unsigned short* __restrict__ h_m8,      // [8, 2048] BF16
    const unsigned short* __restrict__ ffn_norm,  // [2048] BF16
    const unsigned int* __restrict__ w1_hi,       // [inter, 128] u32
    const unsigned int* __restrict__ w1_lo,       // [inter, 128] u32
    const unsigned short* __restrict__ w1_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w1_zr,     // [inter, 16] BF16
    unsigned short* __restrict__ h_norm_out,      // [8, 2048] BF16 (written by blk 0)
    unsigned short* __restrict__ gate_m8,         // [8, inter] BF16 (0 if gated off)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 sm_x_q2[8][8][32];   // 32,768 B
    __shared__ float sm_sx_q2[8][32];     // 1,024 B
    __shared__ float sm_red[8];

    float wf[8];
    unpack_uint4_bf16(((const uint4*)ffn_norm)[tid], wf);

    for (int t = 0; t < 8; ++t) {
        float xf[8];
        unpack_uint4_bf16(((const uint4*)(h_m8 + (long long)t * 2048))[tid], xf);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_red[warp_id] = ss;
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 8) ? sm_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sm_red[0] = rsqrtf(v / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms = sm_red[0];
        float nf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];
        if (blockIdx.x == 0) {
            ((uint4*)(h_norm_out + (long long)t * 2048))[tid] = pack_uint4_bf16(nf);
        }
        stage_x_q2_k2048(nf, tid, sm_x_q2[t], sm_sx_q2[t]);
    }
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    const int g_q2 = lane >> 1;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        uint4 hi = __ldg((const uint4*)(w1_hi + (long long)n * 128) + lane);
        float s1 = bf16_to_f32(__ldg(w1_sc + (long long)n * 16 + g_q2));
        float z1 = bf16_to_f32(__ldg(w1_zr + (long long)n * 16 + g_q2));

        unsigned int ah0[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        unsigned int ah1[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        dot_word16_q2_m8_h2(hi.x, sm_x_q2, 0, 1, lane, ah0);
        dot_word16_q2_m8_h2(hi.y, sm_x_q2, 2, 3, lane, ah0);
        dot_word16_q2_m8_h2(hi.z, sm_x_q2, 4, 5, lane, ah1);
        dot_word16_q2_m8_h2(hi.w, sm_x_q2, 6, 7, lane, ah1);

        float y_msb2[8];
        int active_mask = 0;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float part = s1 * fmaf(9.5f - z1, sm_sx_q2[t][lane], 4.0f * (h2_sum_to_f32(ah0[t]) + h2_sum_to_f32(ah1[t])));
            float ym = warp_reduce_sum(part);
            y_msb2[t] = ym;
            if (lane == 0) {
                float sv = use_poly ? poly_silu(ym) : exact_silu(ym);
                if (fabsf(sv) >= gate_thresh) active_mask |= (1 << t);
            }
        }
        active_mask = __shfl_sync(0xffffffffu, active_mask, 0);

        if (active_mask == 0) {
            if (lane < 8) gate_m8[(long long)lane * inter + n] = 0u;
            continue;
        }

        uint4 lo = __ldg((const uint4*)(w1_lo + (long long)n * 128) + lane);
        unsigned int al0[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        unsigned int al1[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        dot_word16_q2_m8_h2(lo.x, sm_x_q2, 0, 1, lane, al0);
        dot_word16_q2_m8_h2(lo.y, sm_x_q2, 2, 3, lane, al0);
        dot_word16_q2_m8_h2(lo.z, sm_x_q2, 4, 5, lane, al1);
        dot_word16_q2_m8_h2(lo.w, sm_x_q2, 6, 7, lane, al1);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if ((active_mask & (1 << t)) == 0) {
                if (lane == 0) gate_m8[(long long)t * inter + n] = 0u;
                continue;
            }
            float dlo = warp_reduce_sum(s1 * fmaf(0.5f, sm_sx_q2[t][lane], h2_sum_to_f32(al0[t]) + h2_sum_to_f32(al1[t])));
            if (lane == 0) {
                float y_ex = y_msb2[t] + dlo;
                float s_val = use_poly ? poly_silu(y_ex) : exact_silu(y_ex);
                gate_m8[(long long)t * inter + n] = f32_to_bf16(s_val);
            }
        }
    }
}

// ============================================================================
// 2. 1-Read M=8 Union-Sparse W3 * gate_m8 (34.8 KB SMEM!)
//    Grid: (84, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void bp_w3_mul_m8_kernel(
    const unsigned short* __restrict__ h_norm_m8, // [8, 2048] BF16
    const unsigned short* __restrict__ gate_m8,   // [8, inter] BF16 (0 if inactive)
    const unsigned int* __restrict__ w3_qw,       // [inter, 256] u32
    const unsigned short* __restrict__ w3_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w3_zr,     // [inter, 16] BF16
    unsigned short* __restrict__ act_m8,          // [8, inter] BF16
    int inter
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 sm_x_q4[8][2][4][32]; // 32,768 B
    __shared__ float sm_sx_q4[8][2][32];   // 2,048 B

    for (int t = 0; t < 8; ++t) {
        float nf[8];
        unpack_uint4_bf16(((const uint4*)(h_norm_m8 + (long long)t * 2048))[tid], nf);
        stage_x_q4_k2048(nf, tid, sm_x_q4[t], sm_sx_q4[t]);
    }
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    const int g0 = lane >> 2;
    const int g1 = (lane + 32) >> 2;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        unsigned short g_h[8];
        unsigned short any_g = 0u;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            g_h[t] = __ldg(gate_m8 + (long long)t * inter + n);
            any_g |= g_h[t];
        }
        if (any_g == 0u) {
            if (lane < 8) act_m8[(long long)lane * inter + n] = 0u;
            continue;
        }

        const uint4* qw3_r = (const uint4*)(w3_qw + (long long)n * 256);
        uint4 q3_0 = __ldg(qw3_r + lane);
        uint4 q3_1 = __ldg(qw3_r + lane + 32);
        float s3_0 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g0));
        float z3_0 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g0));
        float s3_1 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g1));
        float z3_1 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g1));

        unsigned int wh0[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        unsigned int wh1[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        dot_word8_q4_m8_h2(q3_0.x, sm_x_q4, 0, 0, lane, wh0);
        dot_word8_q4_m8_h2(q3_0.y, sm_x_q4, 0, 1, lane, wh0);
        dot_word8_q4_m8_h2(q3_0.z, sm_x_q4, 0, 2, lane, wh0);
        dot_word8_q4_m8_h2(q3_0.w, sm_x_q4, 0, 3, lane, wh0);

        dot_word8_q4_m8_h2(q3_1.x, sm_x_q4, 1, 0, lane, wh1);
        dot_word8_q4_m8_h2(q3_1.y, sm_x_q4, 1, 1, lane, wh1);
        dot_word8_q4_m8_h2(q3_1.z, sm_x_q4, 1, 2, lane, wh1);
        dot_word8_q4_m8_h2(q3_1.w, sm_x_q4, 1, 3, lane, wh1);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (g_h[t] == 0u) {
                if (lane == 0) act_m8[(long long)t * inter + n] = 0u;
                continue;
            }
            float u0 = s3_0 * fmaf(8.0f - z3_0, sm_sx_q4[t][0][lane], h2_sum_to_f32(wh0[t]));
            float u1 = fmaf(s3_1, fmaf(8.0f - z3_1, sm_sx_q4[t][1][lane], h2_sum_to_f32(wh1[t])), u0);
            float u_val = warp_reduce_sum(u1);
            if (lane == 0) {
                act_m8[(long long)t * inter + n] = f32_to_bf16(bf16_to_f32(g_h[t]) * u_val);
            }
        }
    }
}

// ============================================================================
// 3. 1-Read M=8 K-Transposed W2 Stage 1 (ZERO atomicAdd, Union-Sparsity Skip!)
//    Grid: (8, 14, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void ktransposed_w2_m8_stage1_kernel(
    const unsigned short* __restrict__ act_m8,        // [8, inter] BF16
    const unsigned int* __restrict__ qweight_w2_t,    // [inter, 256] u32
    const unsigned short* __restrict__ scales_w2_t,   // [inter, 16] BF16
    const unsigned short* __restrict__ zeros_w2_t,    // [inter, 16] BF16
    float* __restrict__ partial_out_m8,               // [14, 8, 2048] FP32
    int inter
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int word_col = bx * 32 + lane;
    const int grp_col = word_col >> 4;

    float acc[8][8];
    float bias_sum[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        bias_sum[t] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[t][c] = 0.0f;
    }

    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    const int k_start = by * 8 + warp_id;
    const int k_stride = gridDim.y * 8;

    for (int k = k_start; k < inter; k += k_stride) {
        unsigned short h[8];
        unsigned short any_h = 0u;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            h[t] = __ldg(act_m8 + (long long)t * inter + k);
            any_h |= h[t];
        }
        if (any_h == 0u) continue;

        unsigned int pk = __ldg(qweight_w2_t + (long long)k * 256 + word_col);
        float s = bf16_to_f32(__ldg(scales_w2_t + (long long)k * 16 + grp_col));
        float z = bf16_to_f32(__ldg(zeros_w2_t  + (long long)k * 16 + grp_col));

        unsigned int q04, q15, q26, q37, tmp;
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(tmp) : "r"(pk),       "r"(MASK), "r"(BIAS));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(tmp), "r"(BIAS_M8));
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(tmp) : "r"(pk >> 4),  "r"(MASK), "r"(BIAS));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(tmp), "r"(BIAS_M8));
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(tmp) : "r"(pk >> 8),  "r"(MASK), "r"(BIAS));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(tmp), "r"(BIAS_M8));
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(tmp) : "r"(pk >> 12), "r"(MASK), "r"(BIAS));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(tmp), "r"(BIAS_M8));

        float f0, f4, f1, f5, f2, f6, f3, f7;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((unsigned short)(q04 & 0xFFFFu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f4) : "h"((unsigned short)(q04 >> 16)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((unsigned short)(q15 & 0xFFFFu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f5) : "h"((unsigned short)(q15 >> 16)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"((unsigned short)(q26 & 0xFFFFu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f6) : "h"((unsigned short)(q26 >> 16)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"((unsigned short)(q37 & 0xFFFFu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f7) : "h"((unsigned short)(q37 >> 16)));

        float zm = 8.0f - z;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float a = bf16_to_f32(h[t]) * s;
            bias_sum[t] = fmaf(a, zm, bias_sum[t]);
            acc[t][0] = fmaf(a, f0, acc[t][0]);
            acc[t][1] = fmaf(a, f1, acc[t][1]);
            acc[t][2] = fmaf(a, f2, acc[t][2]);
            acc[t][3] = fmaf(a, f3, acc[t][3]);
            acc[t][4] = fmaf(a, f4, acc[t][4]);
            acc[t][5] = fmaf(a, f5, acc[t][5]);
            acc[t][6] = fmaf(a, f6, acc[t][6]);
            acc[t][7] = fmaf(a, f7, acc[t][7]);
        }
    }

    __shared__ float sm_out[8][256];
    int d0 = lane * 8;
    for (int t = 0; t < 8; ++t) {
        float bs = bias_sum[t];
        #pragma unroll
        for (int c = 0; c < 8; ++c) sm_out[warp_id][d0 + c] = acc[t][c] + bs;
        __syncthreads();
        float sum = sm_out[0][tid] + sm_out[1][tid] + sm_out[2][tid] + sm_out[3][tid]
                  + sm_out[4][tid] + sm_out[5][tid] + sm_out[6][tid] + sm_out[7][tid];
        partial_out_m8[((long long)by * 8 + t) * 2048 + bx * 256 + tid] = sum;
        __syncthreads();
    }
}

// ============================================================================
// 4. Deterministic 14-Split Sum + Sandwich RMSNorm + Residual (M=8)
//    Grid: (8, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void ktransposed_w2_m8_sandwich_epilogue_kernel(
    const float* __restrict__ partial_out_m8,         // [14, 8, 2048] FP32
    const unsigned short* __restrict__ post_ffn_norm, // [2048] BF16
    unsigned short* __restrict__ h_m8,                // [8, 2048] BF16
    int split_k,
    float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = tid * 8 + j;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s += partial_out_m8[((long long)sk * 8 + t) * 2048 + col];
        }
        vals[j] = s;
        ss = fmaf(s, s, ss);
    }

    __shared__ float sm_red[8];
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm_red[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sm_red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm_red[0] = rsqrtf(v / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = sm_red[0];

    float pw[8], res[8], out[8];
    unpack_uint4_bf16(((const uint4*)post_ffn_norm)[tid], pw);
    uint4* h_row = (uint4*)(h_m8 + (long long)t * 2048);
    unpack_uint4_bf16(h_row[tid], res);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = res[j] + vals[j] * inv_rms * pw[j];
    }
    h_row[tid] = pack_uint4_bf16(out);
}

// ============================================================================
// 5. 1-Launch, 1-Read M=8 C2F Rank-128 Projection (x_m8 [8,2048] @ V_proj [2048,128])
//    Grid: (16, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void c2f_proj_128_m8_kernel(
    const unsigned short* __restrict__ x_m8,      // [8, 2048] BF16
    const unsigned short* __restrict__ V_proj,    // [2048, 128] BF16 row-major
    unsigned short* __restrict__ q_out_m8,        // [8, 128] BF16
    float* __restrict__ q_partial_m8,             // [16, 8, 128] FP32
    int* __restrict__ done_cnt                    // [1] int32 (initialized to 0, self-resetting)
) {
    const int tid = threadIdx.x;
    const int bx = blockIdx.x;
    const int k0 = bx * 128;

    __shared__ float sm_x[8][128];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        sm_x[t][tid] = bf16_to_f32(x_m8[(long long)t * 2048 + k0 + tid]);
    }
    __syncthreads();

    const unsigned short* v_col = V_proj + (long long)k0 * 128 + tid;
    float acc[8] = {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float v = bf16_to_f32(__ldg(v_col + (long long)k * 128));
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = fmaf(sm_x[t][k], v, acc[t]);
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        q_partial_m8[(bx * 8 + t) * 128 + tid] = acc[t];
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        int prev = atomicAdd(done_cnt, 1);
        is_last = (prev == 15) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        volatile const float* qp_v = (volatile const float*)q_partial_m8;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                total += qp_v[(s * 8 + t) * 128 + tid];
            }
            q_out_m8[t * 128 + tid] = f32_to_bf16(total);
        }
        __syncthreads();
        if (tid == 0) done_cnt[0] = 0;
    }
}
"""


def main() -> None:
    ptx_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(_M8_CUDA_SRC, "lfm3_m8_verify_sm86_v1.cu")
    OUT_PTX.parent.mkdir(parents=True, exist_ok=True)
    OUT_PTX.write_bytes(ptx_bytes)
    print(f"[build_lfm3_m8_ptx] Compiled -> {OUT_PTX} ({len(ptx_bytes):,} bytes)")


if __name__ == "__main__":
    main()
