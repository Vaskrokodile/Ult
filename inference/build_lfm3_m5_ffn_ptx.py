"""100% CPU-Only NVRTC Compiler for 1-Read M=5 BitPlane-LOP3 FFN Megakernels
(`E:\\models\\lfm3_rust_bin\\lfm3_m5_ffn.ptx`).

0 MB extra weights, ZERO atomicAdd, 0-ULP bit-exact with `v8` B=1:
  1. `fused_norm_bp_w1_w3_swiglu_m5_kernel`:
     - Stages all 5 RMSNorm'd tokens into 42.9 KB static SMEM (`Q2` + `Q4` layouts)
     - Reads `bp.w1_hi` ONCE across all 5 tokens -> exact `v8` gate_thresh union-skip!
     - Reads `bp.w1_lo` + `bp.w3_qw` ONCE across all 5 tokens on union-active rows!
     - Writes `act_m5 [5, 7680]` BF16 (0x0000 on inactive neurons)
  2. `ktransposed_w2_m5_stage1_kernel`:
     - Grid (8, 14, 1), Block (256, 1, 1) — ZERO atomicAdd!
     - Skips any neuron `k` where all 5 tokens have `act_m5[t, k] == 0`
     - Reads `bp.w2_t_qw` ONCE across all 5 tokens, unpacks 8 nibbles ONCE via LOP3
     - Writes `partial_out_m5 [14, 5, 2048]` FP32
  3. `ktransposed_w2_m5_sandwich_epilogue_kernel`:
     - Grid (5, 1, 1), Block (256, 1, 1) — deterministic 14-split sum + Sandwich RMSNorm + Residual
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

OUT_PTX = Path(r"E:\models\lfm3_rust_bin\lfm3_m5_ffn.ptx")

_M5_FFN_CUDA_SRC = r"""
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

// 1-Unpack, 5-Token FMA for 16x 2-bit weights packed in `w2`
__device__ __forceinline__ void dot_word16_q2_m5_h2(
    unsigned int w2,
    const uint4 sm_x[5][8][32],
    int slot0,
    int slot1,
    int lane,
    unsigned int acc[5]
) {
    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M2 = 0x64026402u;
    unsigned int h, q;

    #define Q2_STEP(SHIFT, SLOT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? w2 : (w2 >> (SHIFT))), "r"(MASK_LO), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[0]) : "r"(q), "r"(sm_x[0][SLOT][lane].COMP), "r"(acc[0])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[1]) : "r"(q), "r"(sm_x[1][SLOT][lane].COMP), "r"(acc[1])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[2]) : "r"(q), "r"(sm_x[2][SLOT][lane].COMP), "r"(acc[2])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[3]) : "r"(q), "r"(sm_x[3][SLOT][lane].COMP), "r"(acc[3])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[4]) : "r"(q), "r"(sm_x[4][SLOT][lane].COMP), "r"(acc[4])); \
    } while (0)

    Q2_STEP( 0, slot0, x);
    Q2_STEP( 2, slot0, y);
    Q2_STEP( 4, slot0, z);
    Q2_STEP( 6, slot0, w);
    Q2_STEP( 8, slot1, x);
    Q2_STEP(10, slot1, y);
    Q2_STEP(12, slot1, z);
    Q2_STEP(14, slot1, w);
    #undef Q2_STEP
}

// 1-Unpack, 5-Token FMA for 8x 4-bit weights packed in `pk`
__device__ __forceinline__ void dot_word8_q4_m5_h2(
    unsigned int pk,
    const uint4 sm_x[5][2][4][32],
    int ch,
    int p_idx,
    int lane,
    unsigned int acc[5]
) {
    const unsigned int MASK    = 0x000F000Fu;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;
    unsigned int h, q;

    #define Q4_STEP(SHIFT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? pk : (pk >> (SHIFT))), "r"(MASK), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M8)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[0]) : "r"(q), "r"(sm_x[0][ch][p_idx][lane].COMP), "r"(acc[0])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[1]) : "r"(q), "r"(sm_x[1][ch][p_idx][lane].COMP), "r"(acc[1])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[2]) : "r"(q), "r"(sm_x[2][ch][p_idx][lane].COMP), "r"(acc[2])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[3]) : "r"(q), "r"(sm_x[3][ch][p_idx][lane].COMP), "r"(acc[3])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[4]) : "r"(q), "r"(sm_x[4][ch][p_idx][lane].COMP), "r"(acc[4])); \
    } while (0)

    Q4_STEP( 0, x);
    Q4_STEP( 4, y);
    Q4_STEP( 8, z);
    Q4_STEP(12, w);
    #undef Q4_STEP
}

// ============================================================================
// 1. 1-Read M=5 Fused RMSNorm + BitPlane W1(hi+lo) + W3 + (Poly)SwiGLU
//    Grid: (84, 1, 1), Block: (256, 1, 1), Static SMEM: 42,912 bytes
// ============================================================================
extern "C" __global__ void fused_norm_bp_w1_w3_swiglu_m5_kernel(
    const unsigned short* __restrict__ h_m5,      // [5, 2048] BF16
    const unsigned short* __restrict__ ffn_norm,  // [2048] BF16
    const unsigned int* __restrict__ w1_hi,       // [inter, 128] u32
    const unsigned int* __restrict__ w1_lo,       // [inter, 128] u32
    const unsigned short* __restrict__ w1_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w1_zr,     // [inter, 16] BF16
    const unsigned int* __restrict__ w3_qw,       // [inter, 256] u32
    const unsigned short* __restrict__ w3_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w3_zr,     // [inter, 16] BF16
    unsigned short* __restrict__ act_m5,          // [5, inter] BF16 (0 if gated off)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31

    __shared__ uint4 sm_x_q2[5][8][32];
    __shared__ float sm_sx_q2[5][32];
    __shared__ uint4 sm_x_q4[5][2][4][32];
    __shared__ float sm_sx_q4[5][2][32];
    __shared__ float sm_red[8];

    float wf[8];
    unpack_uint4_bf16(((const uint4*)ffn_norm)[tid], wf);

    // Stage all 5 RMSNorm'd tokens once into Q2 & Q4 SMEM
    for (int t = 0; t < 5; ++t) {
        float xf[8];
        unpack_uint4_bf16(((const uint4*)(h_m5 + (long long)t * 2048))[tid], xf);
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
        stage_x_q2_k2048(nf, tid, sm_x_q2[t], sm_sx_q2[t]);
        stage_x_q4_k2048(nf, tid, sm_x_q4[t], sm_sx_q4[t]);
    }
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    const int g_q2 = lane >> 1;
    const int g0 = lane >> 2;
    const int g1 = (lane + 32) >> 2;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        // 1. Read W1_hi ONCE for all 5 tokens
        uint4 hi = __ldg((const uint4*)(w1_hi + (long long)n * 128) + lane);
        float s1 = bf16_to_f32(__ldg(w1_sc + (long long)n * 16 + g_q2));
        float z1 = bf16_to_f32(__ldg(w1_zr + (long long)n * 16 + g_q2));

        unsigned int ah0[5] = {0u, 0u, 0u, 0u, 0u};
        unsigned int ah1[5] = {0u, 0u, 0u, 0u, 0u};
        dot_word16_q2_m5_h2(hi.x, sm_x_q2, 0, 1, lane, ah0);
        dot_word16_q2_m5_h2(hi.y, sm_x_q2, 2, 3, lane, ah0);
        dot_word16_q2_m5_h2(hi.z, sm_x_q2, 4, 5, lane, ah1);
        dot_word16_q2_m5_h2(hi.w, sm_x_q2, 6, 7, lane, ah1);

        float y_msb2[5];
        int active_mask = 0;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            float part = s1 * fmaf(9.5f - z1, sm_sx_q2[t][lane], 4.0f * (h2_sum_to_f32(ah0[t]) + h2_sum_to_f32(ah1[t])));
            float ym = warp_reduce_sum(part);
            y_msb2[t] = ym;
            if (lane == 0) {
                float sv = use_poly ? poly_silu(ym) : exact_silu(ym);
                if (fabsf(sv) >= gate_thresh) active_mask |= (1 << t);
            }
        }
        active_mask = __shfl_sync(0xffffffffu, active_mask, 0);

        // Union-sparsity skip: if ALL 5 tokens are inactive, skip W1_lo & W3 reads completely!
        if (active_mask == 0) {
            if (lane < 5) {
                act_m5[(long long)lane * inter + n] = 0u;
            }
            continue;
        }

        // 2. Read W1_lo + W3_qw ONCE for all 5 tokens
        uint4 lo = __ldg((const uint4*)(w1_lo + (long long)n * 128) + lane);
        const uint4* qw3_r = (const uint4*)(w3_qw + (long long)n * 256);
        uint4 q3_0 = __ldg(qw3_r + lane);
        uint4 q3_1 = __ldg(qw3_r + lane + 32);
        float s3_0 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g0));
        float z3_0 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g0));
        float s3_1 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g1));
        float z3_1 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g1));

        unsigned int al0[5] = {0u, 0u, 0u, 0u, 0u};
        unsigned int al1[5] = {0u, 0u, 0u, 0u, 0u};
        dot_word16_q2_m5_h2(lo.x, sm_x_q2, 0, 1, lane, al0);
        dot_word16_q2_m5_h2(lo.y, sm_x_q2, 2, 3, lane, al0);
        dot_word16_q2_m5_h2(lo.z, sm_x_q2, 4, 5, lane, al1);
        dot_word16_q2_m5_h2(lo.w, sm_x_q2, 6, 7, lane, al1);

        unsigned int wh0[5] = {0u, 0u, 0u, 0u, 0u};
        unsigned int wh1[5] = {0u, 0u, 0u, 0u, 0u};
        dot_word8_q4_m5_h2(q3_0.x, sm_x_q4, 0, 0, lane, wh0);
        dot_word8_q4_m5_h2(q3_0.y, sm_x_q4, 0, 1, lane, wh0);
        dot_word8_q4_m5_h2(q3_0.z, sm_x_q4, 0, 2, lane, wh0);
        dot_word8_q4_m5_h2(q3_0.w, sm_x_q4, 0, 3, lane, wh0);

        dot_word8_q4_m5_h2(q3_1.x, sm_x_q4, 1, 0, lane, wh1);
        dot_word8_q4_m5_h2(q3_1.y, sm_x_q4, 1, 1, lane, wh1);
        dot_word8_q4_m5_h2(q3_1.z, sm_x_q4, 1, 2, lane, wh1);
        dot_word8_q4_m5_h2(q3_1.w, sm_x_q4, 1, 3, lane, wh1);

        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            if ((active_mask & (1 << t)) == 0) {
                if (lane == 0) act_m5[(long long)t * inter + n] = 0u;
                continue;
            }
            float dlo = warp_reduce_sum(s1 * fmaf(0.5f, sm_sx_q2[t][lane], h2_sum_to_f32(al0[t]) + h2_sum_to_f32(al1[t])));
            float u0 = s3_0 * fmaf(8.0f - z3_0, sm_sx_q4[t][0][lane], h2_sum_to_f32(wh0[t]));
            float u1 = fmaf(s3_1, fmaf(8.0f - z3_1, sm_sx_q4[t][1][lane], h2_sum_to_f32(wh1[t])), u0);
            float u_val = warp_reduce_sum(u1);
            if (lane == 0) {
                float y_ex = y_msb2[t] + dlo;
                float s_val = use_poly ? poly_silu(y_ex) : exact_silu(y_ex);
                act_m5[(long long)t * inter + n] = f32_to_bf16(s_val * u_val);
            }
        }
    }
}

// ============================================================================
// 2. 1-Read M=5 K-Transposed W2 Stage 1 (ZERO atomicAdd, Union-Sparsity Skip!)
//    Grid: (8, 14, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void ktransposed_w2_m5_stage1_kernel(
    const unsigned short* __restrict__ act_m5,        // [5, inter] BF16
    const unsigned int* __restrict__ qweight_w2_t,    // [inter, 256] u32
    const unsigned short* __restrict__ scales_w2_t,   // [inter, 16] BF16
    const unsigned short* __restrict__ zeros_w2_t,    // [inter, 16] BF16
    float* __restrict__ partial_out_m5,               // [14, 5, 2048] FP32
    int inter
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;        // 0..7 -> cols [bx*256 .. bx*256+255]
    const int by = blockIdx.y;        // 0..13 -> Split-K
    const int word_col = bx * 32 + lane;
    const int grp_col = word_col >> 4;

    float acc[5][8];
    float bias_sum[5];
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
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
        unsigned short h0 = __ldg(act_m5 + (long long)0 * inter + k);
        unsigned short h1 = __ldg(act_m5 + (long long)1 * inter + k);
        unsigned short h2 = __ldg(act_m5 + (long long)2 * inter + k);
        unsigned short h3 = __ldg(act_m5 + (long long)3 * inter + k);
        unsigned short h4 = __ldg(act_m5 + (long long)4 * inter + k);
        if ((h0 | h1 | h2 | h3 | h4) == 0u) continue;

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

        float as[5];
        as[0] = bf16_to_f32(h0) * s;
        as[1] = bf16_to_f32(h1) * s;
        as[2] = bf16_to_f32(h2) * s;
        as[3] = bf16_to_f32(h3) * s;
        as[4] = bf16_to_f32(h4) * s;
        float zm = 8.0f - z;

        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            float a = as[t];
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
    for (int t = 0; t < 5; ++t) {
        float bs = bias_sum[t];
        #pragma unroll
        for (int c = 0; c < 8; ++c) sm_out[warp_id][d0 + c] = acc[t][c] + bs;
        __syncthreads();
        float sum = sm_out[0][tid] + sm_out[1][tid] + sm_out[2][tid] + sm_out[3][tid]
                  + sm_out[4][tid] + sm_out[5][tid] + sm_out[6][tid] + sm_out[7][tid];
        partial_out_m5[((long long)by * 5 + t) * 2048 + bx * 256 + tid] = sum;
        __syncthreads();
    }
}

// ============================================================================
// 3. Deterministic 14-Split Sum + Sandwich RMSNorm + Residual (M=5)
//    Grid: (5, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void ktransposed_w2_m5_sandwich_epilogue_kernel(
    const float* __restrict__ partial_out_m5,         // [14, 5, 2048] FP32
    const unsigned short* __restrict__ post_ffn_norm, // [2048] BF16
    unsigned short* __restrict__ h_m5,                // [5, 2048] BF16 (in-place residual + out)
    const unsigned short* __restrict__ next_op_norm,  // [2048] BF16 (nullable: 0 skips fused next norm)
    unsigned short* __restrict__ out_h_norm_m5,       // [5, 2048] BF16 (nullable)
    int split_k,
    float eps
) {
    const int t = blockIdx.x;       // 0..4
    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = tid * 8 + j;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s += partial_out_m5[((long long)sk * 5 + t) * 2048 + col];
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
    uint4* h_row = (uint4*)(h_m5 + (long long)t * 2048);
    unpack_uint4_bf16(h_row[tid], res);
    float ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = res[j] + vals[j] * inv_rms * pw[j];
        out[j] = o;
        ss2 = fmaf(o, o, ss2);
    }
    h_row[tid] = pack_uint4_bf16(out);

    // Fused Next-Layer Pre-Operator (or Final) RMSNorm directly from registers (zero HBM round-trip!)
    if (next_op_norm != 0 && out_h_norm_m5 != 0) {
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) sm_red[warp_id] = ss2;
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 8) ? sm_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sm_red[0] = rsqrtf(v / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms2 = sm_red[0];
        float nw[8], nout[8];
        unpack_uint4_bf16(((const uint4*)next_op_norm)[tid], nw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            nout[j] = out[j] * inv_rms2 * nw[j];
        }
        ((uint4*)(out_h_norm_m5 + (long long)t * 2048))[tid] = pack_uint4_bf16(nout);
    }
}

// ============================================================================
// 4. Deterministic M=1 BitPlane-LOP3 FFN (0-ULP BIT-EXACT with M=5, ZERO atomicAdd!)
//    Grid: (84, 1, 1), Block: (256, 1, 1), Static SMEM: 8,608 bytes
// ============================================================================
__device__ __forceinline__ unsigned int dot_word16_q2_m1_h2(
    unsigned int w2,
    const uint4 sm_x[8][32],
    int slot0,
    int slot1,
    int lane,
    unsigned int acc
) {
    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M2 = 0x64026402u;
    unsigned int h, q;
    #define Q2_M1(SHIFT, SLOT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? w2 : (w2 >> (SHIFT))), "r"(MASK_LO), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc) : "r"(q), "r"(sm_x[SLOT][lane].COMP), "r"(acc)); \
    } while (0)
    Q2_M1( 0, slot0, x); Q2_M1( 2, slot0, y); Q2_M1( 4, slot0, z); Q2_M1( 6, slot0, w);
    Q2_M1( 8, slot1, x); Q2_M1(10, slot1, y); Q2_M1(12, slot1, z); Q2_M1(14, slot1, w);
    #undef Q2_M1
    return acc;
}

__device__ __forceinline__ unsigned int dot_word8_q4_m1_h2(
    unsigned int pk,
    const uint4 sm_x[2][4][32],
    int ch,
    int p_idx,
    int lane,
    unsigned int acc
) {
    const unsigned int MASK    = 0x000F000Fu;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;
    unsigned int h, q;
    #define Q4_M1(SHIFT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? pk : (pk >> (SHIFT))), "r"(MASK), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M8)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc) : "r"(q), "r"(sm_x[ch][p_idx][lane].COMP), "r"(acc)); \
    } while (0)
    Q4_M1(0, x); Q4_M1(4, y); Q4_M1(8, z); Q4_M1(12, w);
    #undef Q4_M1
    return acc;
}

extern "C" __global__ void fused_norm_bp_w1_w3_swiglu_m1_kernel(
    const unsigned short* __restrict__ h_m1,      // [2048] BF16
    const unsigned short* __restrict__ ffn_norm,  // [2048] BF16
    const unsigned int* __restrict__ w1_hi,       // [inter, 128] u32
    const unsigned int* __restrict__ w1_lo,       // [inter, 128] u32
    const unsigned short* __restrict__ w1_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w1_zr,     // [inter, 16] BF16
    const unsigned int* __restrict__ w3_qw,       // [inter, 256] u32
    const unsigned short* __restrict__ w3_sc,     // [inter, 16] BF16
    const unsigned short* __restrict__ w3_zr,     // [inter, 16] BF16
    unsigned short* __restrict__ act_m1,          // [inter] BF16 (0 if gated off)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 sm_x_q2[8][32];
    __shared__ float sm_sx_q2[32];
    __shared__ uint4 sm_x_q4[2][4][32];
    __shared__ float sm_sx_q4[2][32];
    __shared__ float sm_red[8];

    float wf[8], xf[8], nf[8];
    unpack_uint4_bf16(((const uint4*)ffn_norm)[tid], wf);
    unpack_uint4_bf16(((const uint4*)h_m1)[tid], xf);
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
    #pragma unroll
    for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];
    stage_x_q2_k2048(nf, tid, sm_x_q2, sm_sx_q2);
    stage_x_q4_k2048(nf, tid, sm_x_q4, sm_sx_q4);
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    const int g_q2 = lane >> 1;
    const int g0 = lane >> 2;
    const int g1 = (lane + 32) >> 2;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        uint4 hi = __ldg((const uint4*)(w1_hi + (long long)n * 128) + lane);
        float s1 = bf16_to_f32(__ldg(w1_sc + (long long)n * 16 + g_q2));
        float z1 = bf16_to_f32(__ldg(w1_zr + (long long)n * 16 + g_q2));

        unsigned int ah0 = 0u, ah1 = 0u;
        ah0 = dot_word16_q2_m1_h2(hi.x, sm_x_q2, 0, 1, lane, ah0);
        ah0 = dot_word16_q2_m1_h2(hi.y, sm_x_q2, 2, 3, lane, ah0);
        ah1 = dot_word16_q2_m1_h2(hi.z, sm_x_q2, 4, 5, lane, ah1);
        ah1 = dot_word16_q2_m1_h2(hi.w, sm_x_q2, 6, 7, lane, ah1);

        float ym = warp_reduce_sum(s1 * fmaf(9.5f - z1, sm_sx_q2[lane], 4.0f * (h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1))));
        int active = 0;
        if (lane == 0) {
            float sv = use_poly ? poly_silu(ym) : exact_silu(ym);
            active = (fabsf(sv) >= gate_thresh) ? 1 : 0;
        }
        active = __shfl_sync(0xffffffffu, active, 0);
        if (!active) {
            if (lane == 0) act_m1[n] = 0u;
            continue;
        }

        uint4 lo = __ldg((const uint4*)(w1_lo + (long long)n * 128) + lane);
        const uint4* qw3_r = (const uint4*)(w3_qw + (long long)n * 256);
        uint4 q3_0 = __ldg(qw3_r + lane);
        uint4 q3_1 = __ldg(qw3_r + lane + 32);
        float s3_0 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g0));
        float z3_0 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g0));
        float s3_1 = bf16_to_f32(__ldg(w3_sc + (long long)n * 16 + g1));
        float z3_1 = bf16_to_f32(__ldg(w3_zr + (long long)n * 16 + g1));

        unsigned int al0 = 0u, al1 = 0u;
        al0 = dot_word16_q2_m1_h2(lo.x, sm_x_q2, 0, 1, lane, al0);
        al0 = dot_word16_q2_m1_h2(lo.y, sm_x_q2, 2, 3, lane, al0);
        al1 = dot_word16_q2_m1_h2(lo.z, sm_x_q2, 4, 5, lane, al1);
        al1 = dot_word16_q2_m1_h2(lo.w, sm_x_q2, 6, 7, lane, al1);

        unsigned int wh0 = 0u, wh1 = 0u;
        wh0 = dot_word8_q4_m1_h2(q3_0.x, sm_x_q4, 0, 0, lane, wh0);
        wh0 = dot_word8_q4_m1_h2(q3_0.y, sm_x_q4, 0, 1, lane, wh0);
        wh0 = dot_word8_q4_m1_h2(q3_0.z, sm_x_q4, 0, 2, lane, wh0);
        wh0 = dot_word8_q4_m1_h2(q3_0.w, sm_x_q4, 0, 3, lane, wh0);
        wh1 = dot_word8_q4_m1_h2(q3_1.x, sm_x_q4, 1, 0, lane, wh1);
        wh1 = dot_word8_q4_m1_h2(q3_1.y, sm_x_q4, 1, 1, lane, wh1);
        wh1 = dot_word8_q4_m1_h2(q3_1.z, sm_x_q4, 1, 2, lane, wh1);
        wh1 = dot_word8_q4_m1_h2(q3_1.w, sm_x_q4, 1, 3, lane, wh1);

        float dlo = warp_reduce_sum(s1 * fmaf(0.5f, sm_sx_q2[lane], h2_sum_to_f32(al0) + h2_sum_to_f32(al1)));
        float u0 = s3_0 * fmaf(8.0f - z3_0, sm_sx_q4[0][lane], h2_sum_to_f32(wh0));
        float u1 = fmaf(s3_1, fmaf(8.0f - z3_1, sm_sx_q4[1][lane], h2_sum_to_f32(wh1)), u0);
        float u_val = warp_reduce_sum(u1);
        if (lane == 0) {
            float y_ex = ym + dlo;
            float s_val = use_poly ? poly_silu(y_ex) : exact_silu(y_ex);
            act_m1[n] = f32_to_bf16(s_val * u_val);
        }
    }
}

extern "C" __global__ void ktransposed_w2_m1_stage1_kernel(
    const unsigned short* __restrict__ act_m1,        // [inter] BF16
    const unsigned int* __restrict__ qweight_w2_t,    // [inter, 256] u32
    const unsigned short* __restrict__ scales_w2_t,   // [inter, 16] BF16
    const unsigned short* __restrict__ zeros_w2_t,    // [inter, 16] BF16
    float* __restrict__ partial_out_m1,               // [14, 2048] FP32
    int inter
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int word_col = bx * 32 + lane;
    const int grp_col = word_col >> 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float bias_sum = 0.0f;

    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    const int k_start = by * 8 + warp_id;
    const int k_stride = gridDim.y * 8;

    for (int k = k_start; k < inter; k += k_stride) {
        unsigned short h0 = __ldg(act_m1 + k);
        if (h0 == 0u) continue;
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

        float a = bf16_to_f32(h0) * s;
        bias_sum = fmaf(a, 8.0f - z, bias_sum);
        acc0 = fmaf(a, f0, acc0); acc1 = fmaf(a, f1, acc1);
        acc2 = fmaf(a, f2, acc2); acc3 = fmaf(a, f3, acc3);
        acc4 = fmaf(a, f4, acc4); acc5 = fmaf(a, f5, acc5);
        acc6 = fmaf(a, f6, acc6); acc7 = fmaf(a, f7, acc7);
    }

    __shared__ float sm_out[8][256];
    int d0 = lane * 8;
    sm_out[warp_id][d0 + 0] = acc0 + bias_sum; sm_out[warp_id][d0 + 1] = acc1 + bias_sum;
    sm_out[warp_id][d0 + 2] = acc2 + bias_sum; sm_out[warp_id][d0 + 3] = acc3 + bias_sum;
    sm_out[warp_id][d0 + 4] = acc4 + bias_sum; sm_out[warp_id][d0 + 5] = acc5 + bias_sum;
    sm_out[warp_id][d0 + 6] = acc6 + bias_sum; sm_out[warp_id][d0 + 7] = acc7 + bias_sum;
    __syncthreads();
    float sum = sm_out[0][tid] + sm_out[1][tid] + sm_out[2][tid] + sm_out[3][tid]
              + sm_out[4][tid] + sm_out[5][tid] + sm_out[6][tid] + sm_out[7][tid];
    partial_out_m1[(long long)by * 2048 + bx * 256 + tid] = sum;
}

extern "C" __global__ void ktransposed_w2_m1_sandwich_epilogue_kernel(
    const float* __restrict__ partial_out_m1,         // [14, 2048] FP32
    const unsigned short* __restrict__ post_ffn_norm, // [2048] BF16
    unsigned short* __restrict__ h_m1,                // [2048] BF16 (in-place residual + out)
    int split_k,
    float eps
) {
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
            s += partial_out_m1[(long long)sk * 2048 + col];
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
    uint4* h_row = (uint4*)h_m1;
    unpack_uint4_bf16(h_row[tid], res);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = res[j] + vals[j] * inv_rms * pw[j];
    }
    h_row[tid] = pack_uint4_bf16(out);
}

// ============================================================================
// 5. 1-Launch, 1-Read M=5 C2F Rank-128 Projection (x_m5 [5,2048] @ V_proj [2048,128])
//    Grid: (16, 1, 1), Block: (128, 1, 1) — reads V_proj ONCE for all 5 tokens!
// ============================================================================
extern "C" __global__ void c2f_proj_128_m5_kernel(
    const unsigned short* __restrict__ x_m5,      // [5, 2048] BF16
    const unsigned short* __restrict__ V_proj,    // [2048, 128] BF16 row-major
    unsigned short* __restrict__ q_out_m5,        // [5, 128] BF16
    float* __restrict__ q_partial_m5,             // [16, 5, 128] FP32
    int* __restrict__ done_cnt                    // [1] int32 (initialized to 0, self-resetting)
) {
    const int tid = threadIdx.x;  // 0..127 -> output col r
    const int bx = blockIdx.x;    // 0..15  -> K slice [bx*128 .. bx*128+127]
    const int k0 = bx * 128;

    __shared__ float sm_x[5][128];
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        sm_x[t][tid] = bf16_to_f32(x_m5[(long long)t * 2048 + k0 + tid]);
    }
    __syncthreads();

    const unsigned short* v_col = V_proj + (long long)k0 * 128 + tid;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float v = bf16_to_f32(__ldg(v_col + (long long)k * 128));
        acc0 = fmaf(sm_x[0][k], v, acc0);
        acc1 = fmaf(sm_x[1][k], v, acc1);
        acc2 = fmaf(sm_x[2][k], v, acc2);
        acc3 = fmaf(sm_x[3][k], v, acc3);
        acc4 = fmaf(sm_x[4][k], v, acc4);
    }

    q_partial_m5[(bx * 5 + 0) * 128 + tid] = acc0;
    q_partial_m5[(bx * 5 + 1) * 128 + tid] = acc1;
    q_partial_m5[(bx * 5 + 2) * 128 + tid] = acc2;
    q_partial_m5[(bx * 5 + 3) * 128 + tid] = acc3;
    q_partial_m5[(bx * 5 + 4) * 128 + tid] = acc4;
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        int prev = atomicAdd(done_cnt, 1);
        is_last = (prev == 15) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        volatile const float* qp_v = (volatile const float*)q_partial_m5;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                total += qp_v[(s * 5 + t) * 128 + tid];
            }
            q_out_m5[t * 128 + tid] = f32_to_bf16(total);
        }
        __syncthreads();
        if (tid == 0) done_cnt[0] = 0;
    }
}

// ============================================================================
// 6. 1-Read M=5 Coarse SVD LM Head Top-2 (5x fewer U_qweight HBM reads!)
//    Grid: (256, 1, 1), Block: (256, 1, 1) — 0-ULP bit-exact with coarse_lm_head_r128_top2!
// ============================================================================
__device__ __forceinline__ void top2_insert_m5(
    float val, int idx, float& v1, int& i1, float& v2, int& i2
) {
    if (val > v1 || (val == v1 && idx < i1)) {
        v2 = v1; i2 = i1;
        v1 = val; i1 = idx;
    } else if (val > v2 || (val == v2 && idx < i2)) {
        v2 = val; i2 = idx;
    }
}

__device__ __forceinline__ void dot_word8_coarse_m5_h2(
    unsigned int pk,
    const uint4 sm_q[5][16],
    int slot,
    unsigned int acc[5]
) {
    const unsigned int MASK    = 0x000F000Fu;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;
    unsigned int h, q;
    #define C5_STEP(SHIFT, COMP) do { \
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"((SHIFT) == 0 ? pk : (pk >> (SHIFT))), "r"(MASK), "r"(BIAS)); \
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M8)); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[0]) : "r"(q), "r"(sm_q[0][slot].COMP), "r"(acc[0])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[1]) : "r"(q), "r"(sm_q[1][slot].COMP), "r"(acc[1])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[2]) : "r"(q), "r"(sm_q[2][slot].COMP), "r"(acc[2])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[3]) : "r"(q), "r"(sm_q[3][slot].COMP), "r"(acc[3])); \
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc[4]) : "r"(q), "r"(sm_q[4][slot].COMP), "r"(acc[4])); \
    } while (0)
    C5_STEP(0, x); C5_STEP(4, y); C5_STEP(8, z); C5_STEP(12, w);
    #undef C5_STEP
}

extern "C" __global__ void coarse_lm_head_r128_top2_m5_kernel(
    const unsigned short* __restrict__ q,          // (5, 128) BF16
    const unsigned int* __restrict__ U_qweight,    // (V, 16) int32
    const unsigned short* __restrict__ U_scales,   // (V, 1) BF16
    const unsigned short* __restrict__ U_zeros,    // (V, 1) BF16
    int* __restrict__ cand_ids,                    // (5, 512) int32
    const int* __restrict__ perm_ids,              // optional (V,) int32 (may be NULL)
    int V
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 sm_q[5][16];
    __shared__ float sm_sumq[5];

    if (tid < 16) {
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint4* q_vec = (const uint4*)(q + (long long)t * 128);
            float xf[8];
            unpack_uint4_bf16(q_vec[tid], xf);
            sm_q[t][tid] = make_uint4(
                pack_f32_to_h2(xf[0], xf[4]), pack_f32_to_h2(xf[1], xf[5]),
                pack_f32_to_h2(xf[2], xf[6]), pack_f32_to_h2(xf[3], xf[7])
            );
            float sq = ((xf[0] + xf[1]) + (xf[2] + xf[3])) + ((xf[4] + xf[5]) + (xf[6] + xf[7]));
            sq += __shfl_down_sync(0x0000FFFFu, sq, 8);
            sq += __shfl_down_sync(0x0000FFFFu, sq, 4);
            sq += __shfl_down_sync(0x0000FFFFu, sq, 2);
            sq += __shfl_down_sync(0x0000FFFFu, sq, 1);
            if (tid == 0) sm_sumq[t] = sq;
        }
    }
    __syncthreads();

    float sum_q[5];
    #pragma unroll
    for (int t = 0; t < 5; ++t) sum_q[t] = sm_sumq[t];

    int rows_per_block = (V + gridDim.x - 1) / gridDim.x;
    int v_start = blockIdx.x * rows_per_block;
    int v_end = v_start + rows_per_block;
    if (v_end > V) v_end = V;

    float v1[5], v2[5];
    int i1[5], i2[5];
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        v1[t] = -3.402823466e+38f;
        v2[t] = -3.402823466e+38f;
        i1[t] = 0;
        i2[t] = 0;
    }

    for (int v = v_start + tid; v < v_end; v += 256) {
        const uint4* u_row = (const uint4*)(U_qweight + (long long)v * 16);
        uint4 u0 = __ldg(u_row + 0);
        uint4 u1 = __ldg(u_row + 1);
        uint4 u2 = __ldg(u_row + 2);
        uint4 u3 = __ldg(u_row + 3);
        float s = bf16_to_f32(__ldg(U_scales + v));
        float z = bf16_to_f32(__ldg(U_zeros + v));

        unsigned int ah[5] = {0u, 0u, 0u, 0u, 0u};
        dot_word8_coarse_m5_h2(u0.x, sm_q,  0, ah);
        dot_word8_coarse_m5_h2(u0.y, sm_q,  1, ah);
        dot_word8_coarse_m5_h2(u0.z, sm_q,  2, ah);
        dot_word8_coarse_m5_h2(u0.w, sm_q,  3, ah);
        dot_word8_coarse_m5_h2(u1.x, sm_q,  4, ah);
        dot_word8_coarse_m5_h2(u1.y, sm_q,  5, ah);
        dot_word8_coarse_m5_h2(u1.z, sm_q,  6, ah);
        dot_word8_coarse_m5_h2(u1.w, sm_q,  7, ah);
        dot_word8_coarse_m5_h2(u2.x, sm_q,  8, ah);
        dot_word8_coarse_m5_h2(u2.y, sm_q,  9, ah);
        dot_word8_coarse_m5_h2(u2.z, sm_q, 10, ah);
        dot_word8_coarse_m5_h2(u2.w, sm_q, 11, ah);
        dot_word8_coarse_m5_h2(u3.x, sm_q, 12, ah);
        dot_word8_coarse_m5_h2(u3.y, sm_q, 13, ah);
        dot_word8_coarse_m5_h2(u3.z, sm_q, 14, ah);
        dot_word8_coarse_m5_h2(u3.w, sm_q, 15, ah);

        float zm = 8.0f - z;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            float score = s * fmaf(zm, sum_q[t], h2_sum_to_f32(ah[t]));
            top2_insert_m5(score, v, v1[t], i1[t], v2[t], i2[t]);
        }
    }

    __shared__ float sm_v1[8], sm_v2[8];
    __shared__ int   sm_i1[8], sm_i2[8];

    for (int t = 0; t < 5; ++t) {
        float tv1 = v1[t], tv2 = v2[t];
        int   ti1 = i1[t], ti2 = i2[t];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov1 = __shfl_down_sync(0xffffffffu, tv1, offset);
            int   oi1 = __shfl_down_sync(0xffffffffu, ti1, offset);
            float ov2 = __shfl_down_sync(0xffffffffu, tv2, offset);
            int   oi2 = __shfl_down_sync(0xffffffffu, ti2, offset);
            top2_insert_m5(ov1, oi1, tv1, ti1, tv2, ti2);
            top2_insert_m5(ov2, oi2, tv1, ti1, tv2, ti2);
        }
        if (lane == 0) {
            sm_v1[warp_id] = tv1; sm_i1[warp_id] = ti1;
            sm_v2[warp_id] = tv2; sm_i2[warp_id] = ti2;
        }
        __syncthreads();
        if (tid == 0) {
            float bv1 = sm_v1[0], bv2 = sm_v2[0];
            int   bi1 = sm_i1[0], bi2 = sm_i2[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                top2_insert_m5(sm_v1[w], sm_i1[w], bv1, bi1, bv2, bi2);
                top2_insert_m5(sm_v2[w], sm_i2[w], bv1, bi1, bv2, bi2);
            }
            if (perm_ids != 0) {
                bi1 = perm_ids[bi1];
                bi2 = perm_ids[bi2];
            }
            int out_base = (t * gridDim.x + blockIdx.x) * 2;
            cand_ids[out_base + 0] = bi1;
            cand_ids[out_base + 1] = bi2;
        }
        __syncthreads();
    }
}
"""


def main() -> None:
    ptx_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(_M5_FFN_CUDA_SRC, "lfm3_m5_ffn_sm86_v1.cu")
    OUT_PTX.parent.mkdir(parents=True, exist_ok=True)
    OUT_PTX.write_bytes(ptx_bytes)
    print(f"[build_lfm3_m5_ffn_ptx] Compiled -> {OUT_PTX} ({len(ptx_bytes):,} bytes)")


if __name__ == "__main__":
    main()
