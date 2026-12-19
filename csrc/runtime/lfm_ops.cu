#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

namespace {

/* Exact Q6_K row lookup directly into BF16 (0 F32 embedding copy!), bounds-checked against vocab_size. */
__global__ __launch_bounds__(128, 8)
void embed_lookup_q6k_kernel(
    const BlockQ6_K* __restrict__ embd,
    const int32_t*   __restrict__ d_tok,
    uint16_t*        __restrict__ out_bf16,
    int                           n_embd,
    int                           vocab_size
) {
    const int n_super = n_embd >> 8;
    int tok = *d_tok;
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const BlockQ6_K* row = embd + static_cast<size_t>(tok) * static_cast<size_t>(n_super);

    for (int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
         idx < n_embd; idx += static_cast<int>(gridDim.x) * 128) {
        const int sb = idx >> 8;
        const int j  = idx & 255;
        const BlockQ6_K& b = row[sb];
        const float d = ult::f16_to_f32(b.d);

        const int half = j >> 7;        /* 0 or 1 */
        const int r    = j & 127;       /* 0..127 */
        const int qgrp = r >> 5;        /* 0..3 */
        const int l    = r & 31;        /* 0..31 */
        const int ql_off = half * 64 + (qgrp & 1) * 32 + l;
        const int qh_off = half * 32 + l;
        const int ql_val = (qgrp < 2) ? (b.ql[ql_off] & 0x0F) : (b.ql[ql_off] >> 4);
        const int qh_val = (b.qh[qh_off] >> (qgrp * 2)) & 0x03;
        const int q      = (ql_val | (qh_val << 4)) - 32;
        const int sc_idx = half * 8 + qgrp * 2 + (l >> 4);
        out_bf16[idx] = ult::f32_to_bf16(d * static_cast<float>(b.scales[sc_idx]) * static_cast<float>(q));
    }
}

/* Fused (Optional Residual Add) + F32-weight RMSNorm + Q8_1 quantization in 1 launch!
 * a_bf16 and out_resid_bf16 intentionally omit __restrict__ because in-place aliasing is supported. */
template <bool FuseResidual>
__global__ __launch_bounds__(256, 4)
void rmsnorm_f32w_q8_1_kernel(
    const uint16_t*              a_bf16,
    const uint16_t* __restrict__ b_bf16,
    const float*    __restrict__ w_f32,
    uint16_t*                    out_resid_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          n_embd,
    float                        eps
) {
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    float sq = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = ult::finite_or_zero(ult::bf16_to_f32(a_bf16[i]));
        if constexpr (FuseResidual) {
            v = ult::finite_or_zero(v + ult::finite_or_zero(ult::bf16_to_f32(b_bf16[i])));
            const uint16_t vb = ult::f32_to_bf16(v);
            out_resid_bf16[i] = vb;
            v = ult::finite_or_zero(ult::bf16_to_f32(vb));
        }
        sq = fmaf(v, v, sq);
    }
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < 8) ? s_red[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = t / static_cast<float>(n_embd) + eps;
            s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    /* Quantize normalized vector directly into BlockQ8_1 (1 warp = 1 block of 32!). */
    const int n_q8 = n_embd >> 5;
    for (int blk = wid; blk < n_q8; blk += 8) {
        const int idx = (blk << 5) + lid;
        float h = FuseResidual ? ult::finite_or_zero(ult::bf16_to_f32(out_resid_bf16[idx]))
                               : ult::finite_or_zero(ult::bf16_to_f32(a_bf16[idx]));
        const float x = ult::finite_or_zero(h * inv_rms * ult::finite_or_zero(w_f32[idx]));
        float amax = fabsf(x);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d   = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   qi  = max(-127, min(127, __float2int_rn(x * inv)));
        out_q8[blk].qs[lid] = static_cast<int8_t>(qi);
        float sum_q = static_cast<float>(qi);
        sum_q = ult::warp_reduce_sum(sum_q);
        if (lid == 0) {
            out_q8[blk].d_f16 = ult::f32_to_f16(d);
            out_q8[blk].s_f16 = ult::f32_to_f16(d * sum_q);
        }
    }
}

/* F32-weight RMSNorm -> BF16 (used for post_attention_norm / post_ffw_norm in LFM3).
 * x_bf16 and out_bf16 omit __restrict__ to permit safe in-place normalization. */
__global__ __launch_bounds__(256, 4)
void rmsnorm_f32w_bf16_kernel(
    const uint16_t*              x_bf16,
    const float*    __restrict__ w_f32,
    uint16_t*                    out_bf16,
    int                          n_embd,
    float                        eps
) {
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    float sq = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float v = ult::finite_or_zero(ult::bf16_to_f32(x_bf16[i]));
        sq = fmaf(v, v, sq);
    }
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < 8) ? s_red[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = t / static_cast<float>(n_embd) + eps;
            s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int i = tid; i < n_embd; i += 256) {
        out_bf16[i] = ult::f32_to_bf16(
            ult::finite_or_zero(ult::bf16_to_f32(x_bf16[i])) * inv_rms * ult::finite_or_zero(w_f32[i]));
    }
}

/* Exact gated ShortConv (L=3 for LFM2, L=7 for LFM3) reading device d_pos.
 * in_proj output bcx [3*H] = [B_gate, C_gate, x_val].
 * state [H, L-1] holds previous (L-1) bx values in shift-register order. */
__global__ __launch_bounds__(256, 4)
void shortconv_gated_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv, /* [H, L] */
    float*          __restrict__ state,  /* [H, L-1] */
    uint16_t*       __restrict__ out_bf16,
    int                          H,
    int                          L
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= H || L <= 0) return;

    const float b_g = ult::bf16_to_f32(bcx[i]);
    const float c_g = ult::bf16_to_f32(bcx[H + i]);
    const float x_v = ult::bf16_to_f32(bcx[2 * H + i]);
    const float bx  = b_g * x_v;

    const int   hist_len = L - 1;
    float*      st       = state + static_cast<size_t>(i) * static_cast<size_t>(hist_len);
    const float* wc      = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);

    float acc = 0.0f;
    for (int t = 0; t < hist_len; ++t) {
        acc = fmaf(st[t], wc[t], acc);
    }
    acc = fmaf(bx, wc[hist_len], acc);

    /* Shift history left by 1 and push newest bx */
    for (int t = 0; t + 1 < hist_len; ++t) {
        st[t] = st[t + 1];
    }
    if (hist_len > 0) st[hist_len - 1] = bx;

    out_bf16[i] = ult::f32_to_bf16(c_g * acc);
}

/* Per-head F32-weight RMSNorm + NEOX RoPE on Q/K + KV write into FP16 cache at d_pos[0]. */
__global__ __launch_bounds__(32, 16)
void qk_norm_rope_kv_write_kernel(
    uint16_t*       __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    uint16_t*       __restrict__ k_cache_f16, /* [max_ctx, n_kv, head_dim] */
    uint16_t*       __restrict__ v_cache_f16,
    const int32_t*  __restrict__ d_pos,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    float                        eps,
    float                        rope_base
) {
    const int h   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = *d_pos;
    const int half = head_dim >> 1;

    if (h < n_q) {
        uint16_t* qh = q_bf16 + h * head_dim;
        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(qh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < half; i += 32) {
            const float x0 = ult::bf16_to_f32(qh[i]) * inv * q_norm_w[i];
            const float x1 = ult::bf16_to_f32(qh[i + half]) * inv * q_norm_w[i + half];
            const float inv_freq = powf(rope_base, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * inv_freq;
            float s, c;
            __sincosf(ang, &s, &c);
            qh[i]        = ult::f32_to_bf16(x0 * c - x1 * s);
            qh[i + half] = ult::f32_to_bf16(x0 * s + x1 * c);
        }
    } else {
        const int kv = h - n_q;
        if (kv >= n_kv) return;
        const uint16_t* kh = k_bf16 + kv * head_dim;
        const uint16_t* vh = v_bf16 + kv * head_dim;
        uint16_t* kd = k_cache_f16 + (static_cast<size_t>(pos) * n_kv + kv) * head_dim;
        uint16_t* vd = v_cache_f16 + (static_cast<size_t>(pos) * n_kv + kv) * head_dim;

        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(kh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < half; i += 32) {
            const float x0 = ult::bf16_to_f32(kh[i]) * inv * k_norm_w[i];
            const float x1 = ult::bf16_to_f32(kh[i + half]) * inv * k_norm_w[i + half];
            const float inv_freq = powf(rope_base, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * inv_freq;
            float s, c;
            __sincosf(ang, &s, &c);
            kd[i]        = ult::f32_to_f16(x0 * c - x1 * s);
            kd[i + half] = ult::f32_to_f16(x0 * s + x1 * c);
            vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(vh[i]));
            vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(vh[i + half]));
        }
    }
}

/* Exact GQA online-softmax decode reading FP16 KV cache up to d_pos[0] + 1.
 * 1 block per query head, 4 warps/block cooperating over sequence positions. */
__global__ __launch_bounds__(128, 6)
void gqa_decode_f16_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint16_t* __restrict__ attn_gate_bf16, /* optional [n_q] (LFM3) */
    uint16_t*       __restrict__ out_bf16,
    const int32_t*  __restrict__ d_pos,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    float                        scale
) {
    __shared__ float s_q[128];
    __shared__ float s_acc[4][128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int qh      = static_cast<int>(blockIdx.x);
    if (qh >= n_q || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || head_dim <= 0 || head_dim > 128) return;
    const int kvh     = qh / (n_q / n_kv);
    const int tid     = static_cast<int>(threadIdx.x);
    const int wid     = tid >> 5;
    const int lid     = tid & 31;
    const int seq_len = (*d_pos) + 1;

    for (int d = tid; d < head_dim; d += 128) {
        s_q[d] = ult::bf16_to_f32(q_bf16[qh * head_dim + d]) * scale;
    }
    __syncthreads();

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f; /* handles head_dim up to 128 */
    const int d0 = lid, d1 = lid + 32, d2 = lid + 64, d3 = lid + 96;

    for (int t = wid; t < seq_len; t += 4) {
        const uint16_t* kp = k_cache_f16 + (static_cast<size_t>(t) * n_kv + kvh) * head_dim;
        const uint16_t* vp = v_cache_f16 + (static_cast<size_t>(t) * n_kv + kvh) * head_dim;

        float dot = 0.0f;
        if (d0 < head_dim) dot = fmaf(s_q[d0], ult::f16_to_f32(kp[d0]), dot);
        if (d1 < head_dim) dot = fmaf(s_q[d1], ult::f16_to_f32(kp[d1]), dot);
        if (d2 < head_dim) dot = fmaf(s_q[d2], ult::f16_to_f32(kp[d2]), dot);
        if (d3 < head_dim) dot = fmaf(s_q[d3], ult::f16_to_f32(kp[d3]), dot);
        dot = ult::warp_reduce_sum(dot);

        const float m_new = fmaxf(m_val, dot);
        const float alpha = __expf(m_val - m_new);
        const float p     = __expf(dot - m_new);
        l_val = fmaf(l_val, alpha, p);
        m_val = m_new;
        if (d0 < head_dim) o0 = fmaf(o0, alpha, p * ult::f16_to_f32(vp[d0]));
        if (d1 < head_dim) o1 = fmaf(o1, alpha, p * ult::f16_to_f32(vp[d1]));
        if (d2 < head_dim) o2 = fmaf(o2, alpha, p * ult::f16_to_f32(vp[d2]));
        if (d3 < head_dim) o3 = fmaf(o3, alpha, p * ult::f16_to_f32(vp[d3]));
    }
    if (d0 < head_dim) s_acc[wid][d0] = o0;
    if (d1 < head_dim) s_acc[wid][d1] = o1;
    if (d2 < head_dim) s_acc[wid][d2] = o2;
    if (d3 < head_dim) s_acc[wid][d3] = o3;
    if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    __syncthreads();

    if (wid == 0) {
        float gm = s_m[0];
        for (int w = 1; w < 4; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float sc[4];
        for (int w = 0; w < 4; ++w) {
            sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
            gl += s_l[w] * sc[w];
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float gate = 1.0f;
        if (attn_gate_bf16 != nullptr) {
            const float gv = ult::bf16_to_f32(attn_gate_bf16[qh]);
            gate = 1.0f / (1.0f + __expf(-gv));
        }
        const float mult = inv_l * gate;
        for (int d = lid; d < head_dim; d += 32) {
            float v = 0.0f;
            for (int w = 0; w < 4; ++w) v = fmaf(s_acc[w][d], sc[w], v);
            out_bf16[qh * head_dim + d] = ult::f32_to_bf16(v * mult);
        }
    }
}

/* Fused 1-launch BlockQ4_K Gate + Up + exact IEEE SwiGLU GEMV (reads Q8_1 once!).
 * 4-lanes-per-block (b_lane = lid >> 2, c = lid & 3, b += 8) eliminates the
 * 75-87.5% warp-lane underutilization on LFM2 (n_blocks=4) and LFM3 (n_blocks=8).
 * Sequential gate-then-up passes keep __launch_bounds__(128, 6), STACK:0, LOCAL:0. */
__global__ __launch_bounds__(128, 6)
void gemv_q4k_swiglu_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lid = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wid;
    if (row >= out_features) return;

    const size_t off    = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int    b_lane = lid >> 2;
    const int    c      = lid & 3;
    const int    shift0 = (c & 1) * 16;
    const int    shift1 = shift0 + 8;

    auto dot_row = [&](const BlockQ4_K* row_w) -> float {
        float acc = 0.0f;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
            const float sc1 = static_cast<float>((d_pack >> shift1) & 0xFFu);
            const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
            const float mn1 = static_cast<float>((m_pack >> shift1) & 0xFFu);

            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = activations + (b << 3) + (2 * c + 1);
            const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
            const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
            const uint8_t* qs_ptr = blk->qs + c * 32;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = ult::quant::load_u32_a4(qs_ptr + k * 4);
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v & 0x0F0F0F0Fu), __ldg(x0_u32 + k), dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v >> 4) & 0x0F0F0F0Fu), __ldg(x1_u32 + k), dot1);
            }

            const float dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16));
            const float sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
            const float dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16));
            const float sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));

            const float sum_d = fmaf(sc0 * dx0, static_cast<float>(dot0),
                                     sc1 * dx1 * static_cast<float>(dot1));
            const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
            acc = fmaf(d, sum_d, fmaf(-dmin, sum_m, acc));
        }
        return ult::warp_reduce_sum(acc);
    };

    const float ga = dot_row(w_gate + off);
    const float ua = dot_row(w_up + off);
    if (lid == 0) {
        out_bf16[row] = ult::f32_to_bf16(ult::silu_exact(ga) * ua);
    }
}

/* Exact IEEE SiLU(gate) * up for non-Q4_K FFN fallback path (prevents dropping gate!). */
__global__ __launch_bounds__(128, 8)
void silu_mul_bf16_kernel(
    uint16_t*       __restrict__ up_dst,
    const uint16_t* __restrict__ gate,
    int                          n
) {
    const int i = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (i < n) {
        const float g = ult::finite_or_zero(ult::bf16_to_f32(gate[i]));
        const float u = ult::finite_or_zero(ult::bf16_to_f32(up_dst[i]));
        up_dst[i] = ult::f32_to_bf16(ult::silu_exact(g) * u);
    }
}

/* Residual add (currently unused when fused into RMSNorm+Q8_1). */
__global__ __launch_bounds__(128, 8)
void add_bf16_kernel(
    uint16_t*       __restrict__ dst,
    const uint16_t* __restrict__ b,
    int                          n
) {
    const int i = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = ult::f32_to_bf16(ult::bf16_to_f32(dst[i]) + ult::bf16_to_f32(b[i]));
}

/* 2-Stage Multi-Block Argmax (32 x 256 -> 1 x 32) with optional GPU token chaining
 * for zero-sync autoregressive CUDA Graph replay. */
constexpr int kArgmaxBlocks = 32;

__global__ __launch_bounds__(256, 4)
void argmax_bf16_stage1_kernel(
    const uint16_t* __restrict__ logits,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_idx,
    int                          vocab
) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int tid    = static_cast<int>(threadIdx.x);
    const int wid    = tid >> 5;
    const int lid    = tid & 31;
    const int bid    = static_cast<int>(blockIdx.x);
    const int stride = kArgmaxBlocks * 256;

    float   bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = bid * 256 + tid; i < vocab; i += stride) {
        const float raw = ult::bf16_to_f32(logits[i]);
        const float v = isnan(raw) ? -FLT_MAX : raw;
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lid == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lid < 8) ? s_v[lid] : -FLT_MAX;
        int32_t wi = (lid < 8) ? s_i[lid] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lid == 0) {
            part_val[bid] = wv;
            part_idx[bid] = wi;
        }
    }
}

__global__ __launch_bounds__(32, 1)
void argmax_bf16_stage2_kernel(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t*       __restrict__ out_tok,
    int32_t*       __restrict__ d_pos,
    int32_t*       __restrict__ d_tok_in_chain,
    int32_t*       __restrict__ d_gen_ring,
    int32_t*       __restrict__ d_gen_idx,
    int                         gen_ring_cap
) {
    const int lid = static_cast<int>(threadIdx.x);
    float   wv = (lid < kArgmaxBlocks) ? part_val[lid] : -FLT_MAX;
    int32_t wi = (lid < kArgmaxBlocks) ? part_idx[lid] : 0;
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lid == 0) {
        if (wi < 0) wi = 0;
        if (out_tok != nullptr) *out_tok = wi;
        if (d_tok_in_chain != nullptr) *d_tok_in_chain = wi;
        if (d_gen_ring != nullptr && d_gen_idx != nullptr) {
            const int g = *d_gen_idx;
            if (g >= 0 && g < gen_ring_cap) {
                d_gen_ring[g] = wi;
            }
            *d_gen_idx = g + 1;
        }
        if (d_pos != nullptr) *d_pos = (*d_pos) + 1;
    }
}

} /* namespace */

void launch_embed_lookup_q6k(const BlockQ6_K* embd, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, cudaStream_t s) {
    embed_lookup_q6k_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(embd, d_tok, out, n_embd, vocab_size);
}
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    rmsnorm_f32w_q8_1_kernel<false><<<1, 256, 0, s>>>(x, nullptr, w, nullptr, out_q8, n, eps);
}
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    rmsnorm_f32w_q8_1_kernel<true><<<1, 256, 0, s>>>(a, b, w, out_res, out_q8, n, eps);
}
void launch_rmsnorm_f32w_bf16(const uint16_t* x, const float* w, uint16_t* out, int n, float eps, cudaStream_t s) {
    rmsnorm_f32w_bf16_kernel<<<1, 256, 0, s>>>(x, w, out, n, eps);
}
void launch_shortconv_gated(const uint16_t* bcx, const float* w, float* st, uint16_t* out, int H, int L, cudaStream_t s) {
    shortconv_gated_kernel<<<(H + 255) / 256, 256, 0, s>>>(bcx, w, st, out, H, L);
}
void launch_qk_norm_rope_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int n_q, int n_kv, int hd, float eps, float base, cudaStream_t s) {
    qk_norm_rope_kv_write_kernel<<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, kc, vc, d_pos, n_q, n_kv, hd, eps, base);
}
void launch_gqa_decode_f16(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* gate, uint16_t* out, const int32_t* d_pos, int n_q, int n_kv, int hd, float scale, cudaStream_t s) {
    gqa_decode_f16_kernel<<<n_q, 128, 0, s>>>(q, kc, vc, gate, out, d_pos, n_q, n_kv, hd, scale);
}
void launch_q4k_swiglu(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, uint16_t* out, int M, int K, cudaStream_t s) {
    gemv_q4k_swiglu_kernel<<<(M + 3) / 4, 128, 0, s>>>(wg, wu, xq, out, M, K >> 8);
}
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s) {
    silu_mul_bf16_kernel<<<(n + 127) / 128, 128, 0, s>>>(up_dst, gate, n);
}
void launch_add_bf16(uint16_t* dst, const uint16_t* b, int n, cudaStream_t s) {
    add_bf16_kernel<<<(n + 127) / 128, 128, 0, s>>>(dst, b, n);
}
void launch_argmax_bf16_2stage(
    const uint16_t* logits,
    float*          part_val,
    int32_t*        part_idx,
    int32_t*        out_tok,
    int32_t*        d_pos,
    int32_t*        d_tok_in_chain,
    int32_t*        d_gen_ring,
    int32_t*        d_gen_idx,
    int             gen_ring_cap,
    int             vocab,
    cudaStream_t    s
) {
    argmax_bf16_stage1_kernel<<<kArgmaxBlocks, 256, 0, s>>>(logits, part_val, part_idx, vocab);
    argmax_bf16_stage2_kernel<<<1, 32, 0, s>>>(
        part_val, part_idx, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap);
}

} /* namespace ult::runtime::ops */
