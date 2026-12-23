#include "ult/runtime/lfm_ops_tree.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/quant/q8_1.cuh"

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace ult::runtime::ops {

namespace {

/* 1. Tree Embedding Lookup (reads token IDs straight from d_meta->tokens[m] for CUDA Graph capture). */
__global__ __launch_bounds__(128, 8)
void embed_lookup_q6k_soa_tree_kernel(
    const uint8_t*        __restrict__ embd_soa,
    const DeviceTreeMeta* __restrict__ d_meta,
    uint16_t*             __restrict__ out_bf16,
    int                                n_embd,
    int                                vocab_size,
    size_t                             row_stride
) {
    const int m  = static_cast<int>(blockIdx.y);
    const int nb = n_embd >> 8;
    int tok = d_meta->tokens[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);
    uint16_t*       dst    = out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd);

    for (int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
         idx < n_embd; idx += static_cast<int>(gridDim.x) * 128) {
        const int sb   = idx >> 8;
        const int j    = idx & 255;
        const float d  = ult::f16_to_f32(d_row[sb]);
        const int half = j >> 7;
        const int r    = j & 127;
        const int qgrp = r >> 5;
        const int l    = r & 31;
        const int ql_v = (qgrp < 2) ? (ql_row[sb * 128 + half * 64 + (qgrp & 1) * 32 + l] & 0x0F)
                                    : (ql_row[sb * 128 + half * 64 + (qgrp & 1) * 32 + l] >> 4);
        const int qh_v = (qh_row[sb * 64 + half * 32 + l] >> (qgrp * 2)) & 0x03;
        const int q    = (ql_v | (qh_v << 4)) - 32;
        const int sc_i = half * 8 + qgrp * 2 + (l >> 4);
        dst[idx] = ult::f32_to_bf16(d * static_cast<float>(sc_row[sb * 16 + sc_i]) * static_cast<float>(q));
    }
}

/* 1b. Wave 11: Fused Tree Embedding Lookup + Layer-0 RMSNorm -> Direct BlockQ8_1.
 * Bit-exact vs unfused 2-kernel path (rounds to BF16 before RMSNorm accumulation). */
__global__ __launch_bounds__(256, 4)
void embed_lookup_q6k_soa_tree_rmsnorm_q8_1_kernel(
    const uint8_t*        __restrict__ embd_soa,
    const DeviceTreeMeta* __restrict__ d_meta,
    const float*          __restrict__ w_next_f32,
    uint16_t*             __restrict__ out_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    int                                n_embd,
    int                                vocab_size,
    size_t                             row_stride,
    float                              eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_wsum[8];
    __shared__ float s_inv;

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int nb  = n_embd >> 8;

    int tok = d_meta->tokens[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);
    uint16_t*       dst    = out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd);

    auto dequant_elem = [&](int idx) -> uint16_t {
        const int sb   = idx >> 8;
        const int j    = idx & 255;
        const float d  = ult::f16_to_f32(__ldg(d_row + sb));
        const int half = j >> 7;
        const int r    = j & 127;
        const int qgrp = r >> 5;
        const int l    = r & 31;
        const uint8_t qb = __ldg(ql_row + sb * 128 + half * 64 + (qgrp & 1) * 32 + l);
        const int ql_v = (qgrp < 2) ? (qb & 0x0F) : (qb >> 4);
        const int qh_v = (__ldg(qh_row + sb * 64 + half * 32 + l) >> (qgrp * 2)) & 0x03;
        const int q    = (ql_v | (qh_v << 4)) - 32;
        const int sc_i = half * 8 + qgrp * 2 + (l >> 4);
        return ult::f32_to_bf16(d * static_cast<float>(__ldg(sc_row + sb * 16 + sc_i)) * static_cast<float>(q));
    };

    /* Pairwise i2 accumulation order MUST match embed_lookup_q6k_soa_rmsnorm_q8_1_kernel bit-for-bit! */
    float sq = 0.0f;
    const int n2 = n_embd >> 1;
    for (int i2 = tid; i2 < n2; i2 += 256) {
        const int idx0 = i2 * 2;
        const int idx1 = idx0 + 1;
        const uint16_t vb0 = dequant_elem(idx0);
        const uint16_t vb1 = dequant_elem(idx1);
        dst[idx0] = vb0;
        dst[idx1] = vb1;
        const float v0 = ult::finite_or_zero(ult::bf16_to_f32(vb0));
        const float v1 = ult::finite_or_zero(ult::bf16_to_f32(vb1));
        s_x[idx0] = v0;
        s_x[idx1] = v1;
        sq = fmaf(v0, v0, fmaf(v1, v1, sq));
    }
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_wsum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < 8) ? s_wsum[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = t / static_cast<float>(n_embd) + eps;
            s_inv = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const int n_q8 = n_embd >> 5;
    BlockQ8_1* q8_dst = out_q8 + static_cast<size_t>(m) * static_cast<size_t>(n_q8);
    for (int blk = wid; blk < n_q8; blk += 8) {
        const int i = (blk << 5) + lid;
        const float x = ult::finite_or_zero(s_x[i] * inv * ult::finite_or_zero(__ldg(w_next_f32 + i)));
        ult::quant::warp_quantize_q8_1(x, lid, q8_dst + blk);
    }
}

/* 2. Wave 11: Tree-Masked ShortConv — 1 warp/Q8_1 block (<<<H>>5, 32>>>) with bank-free
 * s_bx[kMaxTreeNodes][32] shared cache + L==3 register-hoisted weights.
 * NEVER mutates conv_state; writes bx_out[m, i] for commit_tree_conv_all_kernel. */
__global__ __launch_bounds__(32, 16)
void shortconv_tree_q8_1_kernel(
    const uint16_t*       __restrict__ bcx,
    const float*          __restrict__ w_conv,
    const float*          __restrict__ state,
    float*                __restrict__ bx_out,
    BlockQ8_1*            __restrict__ out_q8,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                H,
    int                                L,
    int                                M
) {
    __shared__ float s_bx[kMaxTreeNodes][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int lid = static_cast<int>(threadIdx.x);
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int hist_len = L - 1;
    const int n_q8     = H >> 5;
    const int base_pos = d_meta->base_pos;
    const float* wc    = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    const size_t sbcx  = static_cast<size_t>(3 * H);

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        const float bx  = b_g * x_v;
        s_bx[m][lid] = bx;
        bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] = bx;
    }

    if (L == 3) {
        const float wc0 = __ldg(wc);
        const float wc1 = __ldg(wc + 1);
        const float wc2 = __ldg(wc + 2);
        const int s0_hist = ((base_pos - 2) & 1);
        const int s1_hist = ((base_pos - 1) & 1);
        const float h0 = (base_pos >= 2) ? __ldg(state + static_cast<size_t>(s0_hist) * static_cast<size_t>(H) + i) : 0.0f;
        const float h1 = (base_pos >= 1) ? __ldg(state + static_cast<size_t>(s1_hist) * static_cast<size_t>(H) + i) : 0.0f;
        for (int m = 0; m < M; ++m) {
            const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
            const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
            const int depth_m = static_cast<int>(d_meta->depth[m]);
            const int pos_m   = base_pos + depth_m;
            float tap0 = 0.0f;
            const int t0 = pos_m - 2;
            if (t0 >= 0) {
                if (t0 < base_pos) {
                    tap0 = (t0 == base_pos - 2) ? h0 : h1;
                } else {
                    const int sd = t0 - base_pos;
                    if (sd >= 0 && sd < kMaxTreeNodes) {
                        const int anc = static_cast<int>(d_meta->path_slot[m][sd]);
                        if (anc >= 0 && anc < M) tap0 = s_bx[anc][lid];
                    }
                }
            }
            float tap1 = 0.0f;
            const int t1 = pos_m - 1;
            if (t1 >= 0) {
                if (t1 < base_pos) {
                    tap1 = h1;
                } else {
                    const int sd = t1 - base_pos;
                    if (sd >= 0 && sd < kMaxTreeNodes) {
                        const int anc = static_cast<int>(d_meta->path_slot[m][sd]);
                        if (anc >= 0 && anc < M) tap1 = s_bx[anc][lid];
                    }
                }
            }
            float acc = fmaf(tap0, wc0, 0.0f);
            acc = fmaf(tap1, wc1, acc);
            acc = fmaf(s_bx[m][lid], wc2, acc);
            ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        const int depth_m = static_cast<int>(d_meta->depth[m]);
        const int pos_m   = base_pos + depth_m;
        float acc = 0.0f;
        if (hist_len > 0) {
            /* Exact ascending oldest -> newest tap order matching B=1 shortconv_gated_q8_1_ring_kernel! */
            for (int k = 0; k < hist_len; ++k) {
                const int t_pos = pos_m - (hist_len - k);
                float tap = 0.0f;
                if (t_pos >= 0) {
                    if (t_pos < base_pos) {
                        const int slot = ((t_pos % hist_len) + hist_len) % hist_len;
                        tap = __ldg(state + static_cast<size_t>(slot) * static_cast<size_t>(H) + i);
                    } else {
                        const int slot_d = t_pos - base_pos;
                        if (slot_d >= 0 && slot_d < kMaxTreeNodes) {
                            const int anc = static_cast<int>(d_meta->path_slot[m][slot_d]);
                            if (anc >= 0 && anc < M) {
                                tap = s_bx[anc][lid];
                            }
                        }
                    }
                }
                acc = fmaf(tap, __ldg(wc + k), acc);
            }
            acc = fmaf(s_bx[m][lid], __ldg(wc + hist_len), acc);
        } else {
            acc = s_bx[m][lid] * __ldg(wc);
        }
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3. Wave 11: Depth-Indexed QK RMSNorm + NEOX RoPE LUT + Tentative KV Write (256t, 8 heads/CTA)
 * with single-pass register caching (0, 32, 64, 96) + __ldg. */
__global__ __launch_bounds__(256, 4)
void qk_norm_rope_tree_kv_kernel(
    uint16_t*             __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_bf16,
    const uint16_t*       __restrict__ v_bf16,
    const float*          __restrict__ q_norm_w,
    const float*          __restrict__ k_norm_w,
    const float2*         __restrict__ rope_lut,
    uint16_t*             __restrict__ k_cache_f16,
    uint16_t*             __restrict__ v_cache_f16,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_q,
    int                                n_kv,
    int                                head_dim,
    float                              eps
) {
    if (head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;
    const int m        = static_cast<int>(blockIdx.y);
    const int base_pos = d_meta->base_pos;
    const int slot_pos = base_pos + m;
    const int rope_pos = base_pos + static_cast<int>(d_meta->depth[m]);
    if (slot_pos < 0 || slot_pos >= max_ctx || rope_pos < 0 || rope_pos >= max_ctx) return;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x) & 31;
    const int h    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (h >= n_q + n_kv) return;
    const int half = head_dim >> 1;
    const float2* cs_row = rope_lut + static_cast<size_t>(rope_pos) * static_cast<size_t>(half);

    if (h < n_q) {
        uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * head_dim;
        if (head_dim == 128) {
            const float x0 = ult::bf16_to_f32(__ldg(qh + tid));
            const float x1 = ult::bf16_to_f32(__ldg(qh + tid + 32));
            const float x2 = ult::bf16_to_f32(__ldg(qh + tid + 64));
            const float x3 = ult::bf16_to_f32(__ldg(qh + tid + 96));
            float sq = fmaf(x0, x0, 0.0f);
            sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq);
            sq = fmaf(x3, x3, sq);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / 128.0f + eps);
            const float2 cs0 = __ldg(cs_row + tid);
            const float2 cs1 = __ldg(cs_row + tid + 32);
            const float a0 = x0 * inv * __ldg(q_norm_w + tid);
            const float a1 = x2 * inv * __ldg(q_norm_w + tid + 64);
            qh[tid]      = ult::f32_to_bf16(fmaf(a0, cs0.x, -a1 * cs0.y));
            qh[tid + 64] = ult::f32_to_bf16(fmaf(a0, cs0.y,  a1 * cs0.x));
            const float b0 = x1 * inv * __ldg(q_norm_w + tid + 32);
            const float b1 = x3 * inv * __ldg(q_norm_w + tid + 96);
            qh[tid + 32] = ult::f32_to_bf16(fmaf(b0, cs1.x, -b1 * cs1.y));
            qh[tid + 96] = ult::f32_to_bf16(fmaf(b0, cs1.y,  b1 * cs1.x));
        } else if (head_dim == 64) {
            const float x0 = ult::bf16_to_f32(__ldg(qh + tid));
            const float x1 = ult::bf16_to_f32(__ldg(qh + tid + 32));
            float sq = fmaf(x0, x0, 0.0f);
            sq = fmaf(x1, x1, sq);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / 64.0f + eps);
            const float2 cs = __ldg(cs_row + tid);
            const float a0 = x0 * inv * __ldg(q_norm_w + tid);
            const float a1 = x1 * inv * __ldg(q_norm_w + tid + 32);
            qh[tid]      = ult::f32_to_bf16(fmaf(a0, cs.x, -a1 * cs.y));
            qh[tid + 32] = ult::f32_to_bf16(fmaf(a0, cs.y,  a1 * cs.x));
        } else {
            float sq = 0.0f;
            for (int i = tid; i < head_dim; i += 32) {
                const float v = ult::bf16_to_f32(__ldg(qh + i));
                sq = fmaf(v, v, sq);
            }
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            for (int i = tid; i < half; i += 32) {
                const float x0 = ult::bf16_to_f32(__ldg(qh + i)) * inv * __ldg(q_norm_w + i);
                const float x1 = ult::bf16_to_f32(__ldg(qh + i + half)) * inv * __ldg(q_norm_w + i + half);
                const float2 cs = __ldg(cs_row + i);
                qh[i]        = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[i + half] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
            }
        }
    } else {
        const int kv = h - n_q;
        if (kv >= n_kv) return;
        const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        uint16_t* kd = k_cache_f16 + (static_cast<size_t>(kv) * max_ctx + slot_pos) * head_dim;
        uint16_t* vd = v_cache_f16 + (static_cast<size_t>(kv) * max_ctx + slot_pos) * head_dim;

        if (head_dim == 128) {
            const float x0 = ult::bf16_to_f32(__ldg(kh + tid));
            const float x1 = ult::bf16_to_f32(__ldg(kh + tid + 32));
            const float x2 = ult::bf16_to_f32(__ldg(kh + tid + 64));
            const float x3 = ult::bf16_to_f32(__ldg(kh + tid + 96));
            float sq = fmaf(x0, x0, 0.0f);
            sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq);
            sq = fmaf(x3, x3, sq);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / 128.0f + eps);
            const float2 cs0 = __ldg(cs_row + tid);
            const float2 cs1 = __ldg(cs_row + tid + 32);
            const float a0 = x0 * inv * __ldg(k_norm_w + tid);
            const float a1 = x2 * inv * __ldg(k_norm_w + tid + 64);
            kd[tid]      = ult::f32_to_f16(fmaf(a0, cs0.x, -a1 * cs0.y));
            kd[tid + 64] = ult::f32_to_f16(fmaf(a0, cs0.y,  a1 * cs0.x));
            vd[tid]      = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid)));
            vd[tid + 64] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid + 64)));
            const float b0 = x1 * inv * __ldg(k_norm_w + tid + 32);
            const float b1 = x3 * inv * __ldg(k_norm_w + tid + 96);
            kd[tid + 32] = ult::f32_to_f16(fmaf(b0, cs1.x, -b1 * cs1.y));
            kd[tid + 96] = ult::f32_to_f16(fmaf(b0, cs1.y,  b1 * cs1.x));
            vd[tid + 32] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid + 32)));
            vd[tid + 96] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid + 96)));
        } else if (head_dim == 64) {
            const float x0 = ult::bf16_to_f32(__ldg(kh + tid));
            const float x1 = ult::bf16_to_f32(__ldg(kh + tid + 32));
            float sq = fmaf(x0, x0, 0.0f);
            sq = fmaf(x1, x1, sq);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / 64.0f + eps);
            const float2 cs = __ldg(cs_row + tid);
            const float a0 = x0 * inv * __ldg(k_norm_w + tid);
            const float a1 = x1 * inv * __ldg(k_norm_w + tid + 32);
            kd[tid]      = ult::f32_to_f16(fmaf(a0, cs.x, -a1 * cs.y));
            kd[tid + 32] = ult::f32_to_f16(fmaf(a0, cs.y,  a1 * cs.x));
            vd[tid]      = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid)));
            vd[tid + 32] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + tid + 32)));
        } else {
            float sq = 0.0f;
            for (int i = tid; i < head_dim; i += 32) {
                const float v = ult::bf16_to_f32(__ldg(kh + i));
                sq = fmaf(v, v, sq);
            }
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            for (int i = tid; i < half; i += 32) {
                const float x0 = ult::bf16_to_f32(__ldg(kh + i)) * inv * __ldg(k_norm_w + i);
                const float x1 = ult::bf16_to_f32(__ldg(kh + i + half)) * inv * __ldg(k_norm_w + i + half);
                const float2 cs = __ldg(cs_row + i);
                kd[i]        = ult::f32_to_f16(fmaf(x0, cs.x, -x1 * cs.y));
                kd[i + half] = ult::f32_to_f16(fmaf(x0, cs.y,  x1 * cs.x));
                vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + i)));
                vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + i + half)));
            }
        }
    }
}

/* 4. Tree-Masked Causal GQA FP16 Attention over head-major KV cache:
 *    - FP32 online-softmax split-K (<= 8 splits inside 1 CTA) with half2 lane mapping
/* 4. Tree-masked Causal GQA FP16 Attention with Depth-Anchored SWA + Optional Attn-Gate + Q8_1.
 * Bit-for-bit EXACT reduction order matching Wave 2A B=1 gqa_splitk_f16_shared_stage1/stage2:
 *   - Exact choose_active_splits_exact(span, n_kv) (<= 28 splits inside 1 CTA, 0 extra launches)
 *   - HD=128: 8 warps/CTA, uint2 4-FP16 lane mapping, warp_reduce_sum, branch online softmax
 *   - HD=64: 16 sub-warps/CTA, uint2 4-FP16 lane mapping, subwarp16_reduce_sum, branch online softmax
 *   - Exact path_slot[m][t - base_pos] mapping for tree ancestor tokens. */
static constexpr int kTreeMaxAttnSplits = 28;

__device__ __forceinline__ int choose_active_splits_exact_tree(int span, int n_kv) {
    if (n_kv == 4) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 192) return 4;
        if (span <= 384) return 14;
        return 28;
    }
    if (n_kv == 8) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 256) return 4;
        if (span <= 512) return 7;
        return 14;
    }
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    if (span <= 768) return 8;
    return kTreeMaxAttnSplits;
}

__device__ __forceinline__ float subwarp16_reduce_sum_tree(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int HD>
__global__ __launch_bounds__(256, (HD == 128) ? 2 : 4)
void gqa_tree_f16_q8_1_kernel(
    const uint16_t*       __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_cache_f16,
    const uint16_t*       __restrict__ v_cache_f16,
    const uint16_t*       __restrict__ attn_gate_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_q,
    int                                n_kv,
    int                                swa_window,
    float                              scale,
    int                                M
) {
    static_assert(HD == 64 || HD == 128, "Tree GQA supports HD in {64, 128}");
    constexpr int kParts = (HD == 64) ? 16 : 8;
    constexpr int kU2Row = HD / 4;

    __shared__ alignas(16) float s_q[HD];
    __shared__ alignas(16) float s_acc[kParts][HD];
    __shared__ float s_m[kParts];
    __shared__ float s_l[kParts];
    __shared__ float s_sacc[kTreeMaxAttnSplits][HD];
    __shared__ float s_sm[kTreeMaxAttnSplits];
    __shared__ float s_sl[kTreeMaxAttnSplits];

    const int qh = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (qh >= n_q || m >= M || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return;

    const int base_pos = d_meta->base_pos;
    if (base_pos < 0 || base_pos + M > max_ctx) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5; /* 0..7 */
    const int lid = tid & 31;
    const int kvh = qh / (n_q / n_kv);
    const int depth_m = static_cast<int>(d_meta->depth[m]);
    const int seq_len = base_pos + depth_m + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits_exact_tree(span, n_kv);
    const int chunk   = (span + active - 1) / active;

    if (tid < HD) {
        s_q[tid] = ult::bf16_to_f32(__ldg(q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD + tid)) * scale;
    }
    __syncthreads();

    const size_t kv_head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(HD);
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2* v_u2 = reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);

    for (int sid = 0; sid < active; ++sid) {
        const int lo = t_start + sid * chunk;
        const int hi = min(lo + chunk, seq_len);
        if (lo >= hi) {
            if (tid == 0) { s_sm[sid] = -FLT_MAX; s_sl[sid] = 0.0f; }
            __syncthreads();
            continue;
        }
        if constexpr (HD == 128) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[lid * 4]);
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int t = lo + wid; t < hi; t += 8) {
                const int slot_pos = (t < base_pos)
                    ? t
                    : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                const size_t u2_off = static_cast<size_t>(slot_pos) * kU2Row + lid;
                const uint2 ku = __ldg(k_u2 + u2_off);
                const uint2 vu = __ldg(v_u2 + u2_off);
                const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);

                float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));
                if (dot > m_val) {
                    const float a = __expf(m_val - dot);
                    l_val = fmaf(l_val, a, 1.0f);
                    m_val = dot;
                    o0 = fmaf(o0, a, vx0);
                    o1 = fmaf(o1, a, vy0);
                    o2 = fmaf(o2, a, vx1);
                    o3 = fmaf(o3, a, vy1);
                } else {
                    const float p = __expf(dot - m_val);
                    l_val += p;
                    o0 = fmaf(p, vx0, o0);
                    o1 = fmaf(p, vy0, o1);
                    o2 = fmaf(p, vx1, o2);
                    o3 = fmaf(p, vy1, o3);
                }
            }
            reinterpret_cast<float4*>(s_acc[wid])[lid] = make_float4(o0, o1, o2, o3);
            if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
            __syncthreads();
            if (wid == 0) {
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
                float gl = 0.0f, sc[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) { s_sm[sid] = gm; s_sl[sid] = gl; }
                for (int d = lid; d < 128; d += 32) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                    s_sacc[sid][d] = v;
                }
            }
            __syncthreads();
        } else {
            const int sub   = lid >> 4;
            const int sl    = lid & 15;
            const int sw_id = wid * 2 + sub;
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[sl * 4]);
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int t_base = lo + wid * 2; t_base < hi; t_base += 16) {
                const int t = t_base + sub;
                const bool valid = (t < hi);
                float kx0 = 0.0f, ky0 = 0.0f, kx1 = 0.0f, ky1 = 0.0f;
                float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f;
                if (valid) {
                    const int slot_pos = (t < base_pos)
                        ? t
                        : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                    const size_t u2_off = static_cast<size_t>(slot_pos) * kU2Row + sl;
                    const uint2 ku = __ldg(k_u2 + u2_off);
                    const uint2 vu = __ldg(v_u2 + u2_off);
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                    kx0 = __low2float(kh0); ky0 = __high2float(kh0);
                    kx1 = __low2float(kh1); ky1 = __high2float(kh1);
                    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                    vx0 = __low2float(vh0); vy0 = __high2float(vh0);
                    vx1 = __low2float(vh1); vy1 = __high2float(vh1);
                }
                float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                dot = ult::finite_or_zero(subwarp16_reduce_sum_tree(dot));
                if (valid) {
                    if (dot > m_val) {
                        const float a = __expf(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vx0);
                        o1 = fmaf(o1, a, vy0);
                        o2 = fmaf(o2, a, vx1);
                        o3 = fmaf(o3, a, vy1);
                    } else {
                        const float p = __expf(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vx0, o0);
                        o1 = fmaf(p, vy0, o1);
                        o2 = fmaf(p, vx1, o2);
                        o3 = fmaf(p, vy1, o3);
                    }
                }
            }
            if (sl == 0) { s_m[sw_id] = m_val; s_l[sw_id] = l_val; }
            reinterpret_cast<float4*>(s_acc[sw_id])[sl] = make_float4(o0, o1, o2, o3);
            __syncthreads();
            if (wid == 0) {
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 16; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
                float gl = 0.0f, sc[16];
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) { s_sm[sid] = gm; s_sl[sid] = gl; }
                for (int d = lid; d < 64; d += 32) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 16; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                    s_sacc[sid][d] = v;
                }
            }
            __syncthreads();
        }
    }

    constexpr int n_q8_head = HD >> 5;
    if (wid < n_q8_head) {
        float gm = -FLT_MAX;
        for (int s = 0; s < active; ++s) {
            if (s_sl[s] > 0.0f) gm = fmaxf(gm, s_sm[s]);
        }
        float gl = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            if (ls > 0.0f) gl += ls * __expf(s_sm[s] - gm);
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float gate = 1.0f;
        if (attn_gate_bf16 != nullptr) {
            const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
            gate = 1.0f / (1.0f + __expf(-gv));
        }
        const float mult = inv_l * gate;
        const int d = (wid << 5) + lid;
        float v = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            if (ls > 0.0f) {
                const float sc = __expf(s_sm[s] - gm);
                v = fmaf(s_sacc[s][d], sc, v);
            }
        }
        const int q8_base = (m * n_q + qh) * n_q8_head + wid;
        ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + q8_base);
    }
}

/* 5. Commit winning path bx_out[win_path[0..accept_k-1]] into ShortConv ring buffer. */
__global__ __launch_bounds__(256, 4)
void commit_tree_conv_kernel(
    const float*          __restrict__ bx_in,
    float*                __restrict__ state,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                H,
    int                                L
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= H || L <= 1) return;
    const int hist_len = L - 1;
    const int base_pos = d_meta->base_pos;
    const int accept_k = d_meta->accept_k;
    for (int d = 0; d < accept_k; ++d) {
        const int node = d_meta->win_path[d];
        if (node < 0 || node >= kMaxTreeNodes) continue;
        const int slot = (((base_pos + d) % hist_len) + hist_len) % hist_len;
        state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] =
            bx_in[static_cast<size_t>(node) * static_cast<size_t>(H) + i];
    }
}

/* 6. Alias-Free Ascending KV Cache Compaction (proven in Formal.SpeculativeTreeCascade:
 * win_path[d] >= d for every d => single ascending pass overwrites no unread source!). */
__global__ __launch_bounds__(128, 4)
void commit_tree_kv_kernel(
    uint16_t*             __restrict__ k_cache,
    uint16_t*             __restrict__ v_cache,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_kv,
    int                                hd
) {
    const int base_pos = d_meta->base_pos;
    const int accept_k = d_meta->accept_k;
    const int row_elems = n_kv * hd;
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= row_elems) return;
    const int kvh  = idx / hd;
    const int d_in = idx - kvh * hd;
    const size_t head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(hd) + static_cast<size_t>(d_in);
    for (int d = 0; d < accept_k; ++d) {
        const int node = d_meta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const size_t dst_off = head_base + static_cast<size_t>(dst_pos) * static_cast<size_t>(hd);
            const size_t src_off = head_base + static_cast<size_t>(src_pos) * static_cast<size_t>(hd);
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
        }
    }
}

} /* namespace */

template <int Dummy>
static inline void enable_max_smem_carveout_once_t(const void* fn) {
    static bool done = false;
    if (!done) {
        done = true;
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

void launch_embed_lookup_q6k_soa_tree(
    const uint8_t*        embd_soa,
    const DeviceTreeMeta* d_meta,
    uint16_t*             out_bf16,
    int                   n_embd,
    int                   vocab_size,
    size_t                row_stride,
    int                   M,
    cudaStream_t          s
) {
    const int gx = (n_embd + 127) / 128;
    embed_lookup_q6k_soa_tree_kernel<<<dim3(gx, M), 128, 0, s>>>(
        embd_soa, d_meta, out_bf16, n_embd, vocab_size, row_stride);
}

void launch_embed_lookup_q6k_soa_tree_rmsnorm_q8_1(
    const uint8_t*        embd_soa,
    const DeviceTreeMeta* d_meta,
    const float*          w_next_f32,
    uint16_t*             out_bf16,
    BlockQ8_1*            out_q8,
    int                   n_embd,
    int                   vocab_size,
    size_t                row_stride,
    float                 eps,
    int                   M,
    cudaStream_t          s
) {
    if (M <= 0 || n_embd <= 0 || n_embd > 2048 || (n_embd & 255) != 0) return;
    embed_lookup_q6k_soa_tree_rmsnorm_q8_1_kernel<<<M, 256, 0, s>>>(
        embd_soa, d_meta, w_next_f32, out_bf16, out_q8, n_embd, vocab_size, row_stride, eps);
}

void launch_shortconv_tree_q8_1(
    const uint16_t*       bcx,
    const float*          w_conv,
    const float*          state,
    float*                bx_out,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   H,
    int                   L,
    int                   M,
    cudaStream_t          s
) {
    if (H <= 0 || M <= 0 || (H & 31) != 0) return;
    shortconv_tree_q8_1_kernel<<<H >> 5, 32, 0, s>>>(bcx, w_conv, state, bx_out, out_q8, d_meta, H, L, M);
}

void launch_qk_norm_rope_tree_kv(
    uint16_t*             q_bf16,
    const uint16_t*       k_bf16,
    const uint16_t*       v_bf16,
    const float*          q_norm,
    const float*          k_norm,
    const float2*         rope_lut,
    uint16_t*             k_cache,
    uint16_t*             v_cache,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    float                 eps,
    int                   M,
    cudaStream_t          s
) {
    const int gx = (n_q + n_kv + 7) / 8;
    qk_norm_rope_tree_kv_kernel<<<dim3(gx, M), 256, 0, s>>>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache, d_meta, max_ctx, n_q, n_kv, hd, eps);
}

bool launch_gqa_tree_f16_q8_1(
    const uint16_t*       q_bf16,
    const uint16_t*       k_cache,
    const uint16_t*       v_cache,
    const uint16_t*       attn_gate_bf16,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7u) != 0u) return false;
    if (hd == 64) {
        gqa_tree_f16_q8_1_kernel<64><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M);
        return true;
    } else if (hd == 128) {
        enable_max_smem_carveout_once_t<0>(reinterpret_cast<const void*>(&gqa_tree_f16_q8_1_kernel<128>));
        gqa_tree_f16_q8_1_kernel<128><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M);
        return true;
    }
    return false;
}

void launch_commit_tree_conv(
    const float*          bx_in,
    float*                state,
    const DeviceTreeMeta* d_meta,
    int                   H,
    int                   L,
    cudaStream_t          s
) {
    const int gx = (H + 255) / 256;
    commit_tree_conv_kernel<<<gx, 256, 0, s>>>(bx_in, state, d_meta, H, L);
}

void launch_commit_tree_kv(
    uint16_t*             k_cache,
    uint16_t*             v_cache,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_kv,
    int                   hd,
    cudaStream_t          s
) {
    const int row_elems = n_kv * hd;
    const int gx = (row_elems + 127) / 128;
    commit_tree_kv_kernel<<<gx, 128, 0, s>>>(k_cache, v_cache, d_meta, max_ctx, n_kv, hd);
}

/* 7. Fused Multi-Layer Commit Kernels (1 CUDA-Graph node for ALL conv/attn layers + GPU *d_pos update). */
__global__ __launch_bounds__(256, 4)
void commit_tree_conv_all_kernel(
    float* const*           __restrict__ bx_ptrs,
    float* const*           __restrict__ state_ptrs,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int32_t*                __restrict__ d_pos,
    int                                  n_conv,
    int                                  H,
    int                                  L
) {
    if (!d_cmeta) return;
    const int c = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (c == 0 && i == 0 && d_pos != nullptr && accept_k >= 0 && accept_k <= kMaxTreeNodes) {
        *d_pos = base_pos + accept_k;
    }
    if (c >= n_conv || i >= H || L <= 1 || k_lim <= 0) return;
    const float* bx_in = bx_ptrs[c];
    float*       state = state_ptrs[c];
    if (!bx_in || !state) return;
    const int hist_len = L - 1;
    for (int d = 0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node < 0 || node >= kMaxTreeNodes) continue;
        const int slot = (((base_pos + d) % hist_len) + hist_len) % hist_len;
        state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] =
            bx_in[static_cast<size_t>(node) * static_cast<size_t>(H) + i];
    }
}

__global__ __launch_bounds__(32, 1)
void commit_pos_only_kernel(const DeviceCommitMeta* __restrict__ d_cmeta, int32_t* __restrict__ d_pos) {
    if (!d_cmeta) return;
    if (threadIdx.x == 0 && d_pos != nullptr && d_cmeta->accept_k >= 0 && d_cmeta->accept_k <= kMaxTreeNodes) {
        *d_pos = d_cmeta->base_pos + d_cmeta->accept_k;
    }
}

__global__ __launch_bounds__(128, 4)
void commit_tree_kv_all_kernel(
    uint16_t* const*        __restrict__ k_ptrs,
    uint16_t* const*        __restrict__ v_ptrs,
    const int32_t*          __restrict__ n_kv_arr,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int                                  n_attn,
    int                                  max_ctx,
    int                                  hd
) {
    if (!d_cmeta) return;
    const int a = static_cast<int>(blockIdx.y);
    if (a >= n_attn) return;
    const int n_kv = n_kv_arr[a];
    const int row_elems = n_kv * hd;
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= row_elems) return;
    uint16_t* k_cache = k_ptrs[a];
    uint16_t* v_cache = v_ptrs[a];
    if (!k_cache || !v_cache) return;
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (k_lim <= 0) return;
    const int kvh  = idx / hd;
    const int d_in = idx - kvh * hd;
    const size_t head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(hd) + static_cast<size_t>(d_in);
    for (int d = 0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const size_t dst_off = head_base + static_cast<size_t>(dst_pos) * static_cast<size_t>(hd);
            const size_t src_off = head_base + static_cast<size_t>(src_pos) * static_cast<size_t>(hd);
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
        }
    }
}

void launch_commit_tree_conv_all(
    float* const*           d_bx_ptrs,
    float* const*           d_state_ptrs,
    const DeviceCommitMeta* d_cmeta,
    int32_t*                d_pos,
    int                     n_conv,
    int                     H,
    int                     L,
    cudaStream_t            s
) {
    if (n_conv <= 0 || H <= 0) {
        commit_pos_only_kernel<<<1, 32, 0, s>>>(d_cmeta, d_pos);
        return;
    }
    const int gx = (H + 255) / 256;
    commit_tree_conv_all_kernel<<<dim3(gx, n_conv), 256, 0, s>>>(
        d_bx_ptrs, d_state_ptrs, d_cmeta, d_pos, n_conv, H, L);
}

void launch_commit_tree_kv_all(
    uint16_t* const*        d_k_ptrs,
    uint16_t* const*        d_v_ptrs,
    const int32_t*          d_n_kv_arr,
    const DeviceCommitMeta* d_cmeta,
    int                     n_attn,
    int                     max_ctx,
    int                     max_n_kv,
    int                     hd,
    cudaStream_t            s
) {
    if (n_attn <= 0 || max_n_kv <= 0 || hd <= 0) return;
    const int gx = (max_n_kv * hd + 127) / 128;
    commit_tree_kv_all_kernel<<<dim3(gx, n_attn), 128, 0, s>>>(
        d_k_ptrs, d_v_ptrs, d_n_kv_arr, d_cmeta, n_attn, max_ctx, hd);
}

} /* namespace ult::runtime::ops */
