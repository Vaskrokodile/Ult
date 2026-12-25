#include "ult/runtime/lfm_ops_tree.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/runtime/kv_q8_helpers.cuh"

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

/* 2b. Wave 31 (T2): Templated single-pass unified-SMEM tree ShortConv for L in {3, 7}.
 * Hoists wc[L_FIXED] and history state[0..HistLen-1] ONCE before the m loop (eliminating
 * 16x redundant weight loads and all per-step modulo divisions!). ValidTree guarantees
 * every ancestor at depth sd < depth_m has slot anc < m (already stored in s_buf). */
template <int L_FIXED>
__global__ __launch_bounds__(32, 16)
void shortconv_tree_q8_1_fixed_kernel(
    const uint16_t*       __restrict__ bcx,
    const float*          __restrict__ w_conv,
    const float*          __restrict__ state,
    float*                __restrict__ bx_out,
    BlockQ8_1*            __restrict__ out_q8,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                H,
    int                                M
) {
    static_assert(L_FIXED == 3 || L_FIXED == 7, "Fixed tree ShortConv supports L in {3, 7}");
    constexpr int HistLen = L_FIXED - 1;
    __shared__ float s_buf[HistLen + kMaxTreeNodes][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int lid = static_cast<int>(threadIdx.x);
    const int i   = (blk << 5) + lid;
    if (H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int n_q8     = H >> 5;
    const int base_pos = d_meta->base_pos;
    const float* wc_p  = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L_FIXED);
    const size_t sbcx  = static_cast<size_t>(3 * H);

    float wc[L_FIXED];
#pragma unroll
    for (int k = 0; k < L_FIXED; ++k) {
        wc[k] = __ldg(wc_p + k);
    }
#pragma unroll
    for (int k = 0; k < HistLen; ++k) {
        const int t_hist = base_pos - (HistLen - k);
        if (t_hist >= 0) {
            const int slot = ((t_hist % HistLen) + HistLen) % HistLen;
            s_buf[k][lid] = __ldg(state + static_cast<size_t>(slot) * static_cast<size_t>(H) + i);
        } else {
            s_buf[k][lid] = 0.0f;
        }
    }

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        const float bx  = b_g * x_v;
        s_buf[HistLen + m][lid] = bx;
        bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] = bx;

        const int depth_m = static_cast<int>(d_meta->depth[m]);
        const int pos_m   = base_pos + depth_m;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < HistLen; ++k) {
            const int t_pos = pos_m - (HistLen - k);
            float tap = 0.0f;
            if (t_pos >= 0) {
                if (t_pos < base_pos) {
                    tap = s_buf[k + depth_m][lid];
                } else {
                    const int sd = t_pos - base_pos;
                    if (sd < kMaxTreeNodes) {
                        const int anc = static_cast<int>(d_meta->path_slot[m][sd]);
                        if (anc >= 0 && anc < M) tap = s_buf[HistLen + anc][lid];
                    }
                }
            }
            acc = fmaf(tap, wc[k], acc);
        }
        acc = fmaf(bx, wc[HistLen], acc);
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3a. Wave 31 (T3): Templated 128t (4 heads/CTA -> 0% wasted warps for 20 & 24 heads)
 * vectorized tree QK RMSNorm + NEOX RoPE LUT + FP16/Q8_0 KV write.
 * Uses identical lane order/math to lfm_ops_batch.cu & paired B=1 lfm_ops.cu (kv_diff == 0!). */
template <int HD, bool Q8Kv = false>
__global__ __launch_bounds__(128, 8)
void qk_norm_rope_tree_kv_vec_kernel(
    uint16_t*             __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_bf16,
    const uint16_t*       __restrict__ v_bf16,
    const float*          __restrict__ q_norm_w,
    const float*          __restrict__ k_norm_w,
    const float2*         __restrict__ rope_lut,
    uint16_t*             __restrict__ k_cache_f16,
    uint16_t*             __restrict__ v_cache_f16,
    int8_t*               __restrict__ k_cache_q8,
    int8_t*               __restrict__ v_cache_q8,
    uint16_t*             __restrict__ k_scale_f16,
    uint16_t*             __restrict__ v_scale_f16,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_q,
    int                                n_kv,
    float                              eps,
    int                                kv_cap,
    int                                kv_ring_mask
) {
    static_assert(HD == 64 || HD == 128, "Vectorized tree QK norm/RoPE supports HD in {64, 128}");
    constexpr int kHalf = HD >> 1;
    const int m        = static_cast<int>(blockIdx.y);
    const int base_pos = d_meta->base_pos;
    const int slot_pos = base_pos + m;
    const int rope_pos = base_pos + static_cast<int>(d_meta->depth[m]);
    if (slot_pos < 0 || slot_pos >= max_ctx || rope_pos < 0 || rope_pos >= max_ctx) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int tid = static_cast<int>(threadIdx.x) & 31;
    const int h   = static_cast<int>(blockIdx.x) * 4 + wid;
    if (h >= n_q + n_kv) return;

    const float2* cs_row = rope_lut + static_cast<size_t>(rope_pos) * static_cast<size_t>(kHalf);
    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return ult::ptx::cvt_rn_bf16x2_f32(lo, hi);
#else
        return static_cast<uint32_t>(ult::f32_to_bf16(lo)) |
               (static_cast<uint32_t>(ult::f32_to_bf16(hi)) << 16);
#endif
    };
    auto pack_f16x2 = [](float lo, float hi) -> uint32_t {
        const __half2 h2 = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };
    auto pack_i8x2 = [](int8_t a, int8_t b) -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint8_t>(a)) |
               (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8);
    };

    if constexpr (HD == 128) {
        const int i0 = tid * 2;
        if (h < n_q) {
            uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * HD;
            const uint32_t q_lo = *reinterpret_cast<const uint32_t*>(qh + i0);
            const uint32_t q_hi = *reinterpret_cast<const uint32_t*>(qh + 64 + i0);
            const float q0 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo & 0xFFFFu));
            const float q1 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo >> 16));
            const float q2 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi & 0xFFFFu));
            const float q3 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi >> 16));
            float sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
            const float2 w_lo = __ldg(reinterpret_cast<const float2*>(q_norm_w + i0));
            const float2 w_hi = __ldg(reinterpret_cast<const float2*>(q_norm_w + 64 + i0));
            const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + tid);
            const float x0 = q0 * inv * w_lo.x;
            const float x2 = q2 * inv * w_hi.x;
            const float x1 = q1 * inv * w_lo.y;
            const float x3 = q3 * inv * w_hi.y;
            const float r0 = fmaf(x0, cs.x, -x2 * cs.y);
            const float r2 = fmaf(x0, cs.y,  x2 * cs.x);
            const float r1 = fmaf(x1, cs.z, -x3 * cs.w);
            const float r3 = fmaf(x1, cs.w,  x3 * cs.z);
            *reinterpret_cast<uint32_t*>(qh + i0)      = pack_bf16x2(r0, r1);
            *reinterpret_cast<uint32_t*>(qh + 64 + i0) = pack_bf16x2(r2, r3);
        } else {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int ring_slot = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
            const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + ring_slot;

            const uint32_t k_lo = __ldg(reinterpret_cast<const uint32_t*>(kh + i0));
            const uint32_t k_hi = __ldg(reinterpret_cast<const uint32_t*>(kh + 64 + i0));
            const float k0 = ult::bf16_to_f32(static_cast<uint16_t>(k_lo & 0xFFFFu));
            const float k1 = ult::bf16_to_f32(static_cast<uint16_t>(k_lo >> 16));
            const float k2 = ult::bf16_to_f32(static_cast<uint16_t>(k_hi & 0xFFFFu));
            const float k3 = ult::bf16_to_f32(static_cast<uint16_t>(k_hi >> 16));
            float sq = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
            const float2 w_lo = __ldg(reinterpret_cast<const float2*>(k_norm_w + i0));
            const float2 w_hi = __ldg(reinterpret_cast<const float2*>(k_norm_w + 64 + i0));
            const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + tid);
            const float x0 = k0 * inv * w_lo.x;
            const float x2 = k2 * inv * w_hi.x;
            const float x1 = k1 * inv * w_lo.y;
            const float x3 = k3 * inv * w_hi.y;
            const float rk0 = fmaf(x0, cs.x, -x2 * cs.y);
            const float rk2 = fmaf(x0, cs.y,  x2 * cs.x);
            const float rk1 = fmaf(x1, cs.z, -x3 * cs.w);
            const float rk3 = fmaf(x1, cs.w,  x3 * cs.z);

            const uint32_t v_lo = __ldg(reinterpret_cast<const uint32_t*>(vh + i0));
            const uint32_t v_hi = __ldg(reinterpret_cast<const uint32_t*>(vh + 64 + i0));
            const float rv0 = ult::bf16_to_f32(static_cast<uint16_t>(v_lo & 0xFFFFu));
            const float rv1 = ult::bf16_to_f32(static_cast<uint16_t>(v_lo >> 16));
            const float rv2 = ult::bf16_to_f32(static_cast<uint16_t>(v_hi & 0xFFFFu));
            const float rv3 = ult::bf16_to_f32(static_cast<uint16_t>(v_hi >> 16));

            if constexpr (!Q8Kv) {
                uint16_t* kd = k_cache_f16 + kv_tok_idx * HD;
                uint16_t* vd = v_cache_f16 + kv_tok_idx * HD;
                *reinterpret_cast<uint32_t*>(kd + i0)      = pack_f16x2(rk0, rk1);
                *reinterpret_cast<uint32_t*>(kd + 64 + i0) = pack_f16x2(rk2, rk3);
                *reinterpret_cast<uint32_t*>(vd + i0)      = pack_f16x2(rv0, rv1);
                *reinterpret_cast<uint32_t*>(vd + 64 + i0) = pack_f16x2(rv2, rv3);
            } else {
                const float k_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rk2)), fabsf(ult::finite_or_zero(rk3))));
                const float v_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rv2)), fabsf(ult::finite_or_zero(rv3))));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * HD;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * HD;
                *reinterpret_cast<uint16_t*>(kdq + i0)      = pack_i8x2(kv_q8_pack_i8(rk0, inv_k), kv_q8_pack_i8(rk1, inv_k));
                *reinterpret_cast<uint16_t*>(kdq + 64 + i0) = pack_i8x2(kv_q8_pack_i8(rk2, inv_k), kv_q8_pack_i8(rk3, inv_k));
                *reinterpret_cast<uint16_t*>(vdq + i0)      = pack_i8x2(kv_q8_pack_i8(rv0, inv_v), kv_q8_pack_i8(rv1, inv_v));
                *reinterpret_cast<uint16_t*>(vdq + 64 + i0) = pack_i8x2(kv_q8_pack_i8(rv2, inv_v), kv_q8_pack_i8(rv3, inv_v));
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        }
    } else {
        if (h < n_q) {
            uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * HD;
            const float q0 = ult::bf16_to_f32(qh[tid]);
            const float q1 = ult::bf16_to_f32(qh[tid + 32]);
            float sq = fmaf(q0, q0, q1 * q1);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
            const float x0 = q0 * inv * __ldg(q_norm_w + tid);
            const float x1 = q1 * inv * __ldg(q_norm_w + tid + 32);
            const float2 cs = __ldg(cs_row + tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            qh[tid]      = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.x, -x1 * cs.y));
            qh[tid + 32] = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.y,  x1 * cs.x));
#else
            qh[tid]      = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
            qh[tid + 32] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
#endif
        } else {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int ring_slot = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
            const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + ring_slot;

            const float k0 = ult::bf16_to_f32(__ldg(kh + tid));
            const float k1 = ult::bf16_to_f32(__ldg(kh + tid + 32));
            float sq = fmaf(k0, k0, k1 * k1);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
            const float x0 = k0 * inv * __ldg(k_norm_w + tid);
            const float x1 = k1 * inv * __ldg(k_norm_w + tid + 32);
            const float2 cs = __ldg(cs_row + tid);
            const float rk0 = fmaf(x0, cs.x, -x1 * cs.y);
            const float rk1 = fmaf(x0, cs.y,  x1 * cs.x);
            const float rv0 = ult::bf16_to_f32(__ldg(vh + tid));
            const float rv1 = ult::bf16_to_f32(__ldg(vh + tid + 32));
            if constexpr (!Q8Kv) {
                uint16_t* kd = k_cache_f16 + kv_tok_idx * HD;
                uint16_t* vd = v_cache_f16 + kv_tok_idx * HD;
                kd[tid]      = ult::f32_to_f16(rk0);
                kd[tid + 32] = ult::f32_to_f16(rk1);
                vd[tid]      = ult::f32_to_f16(rv0);
                vd[tid + 32] = ult::f32_to_f16(rv1);
            } else {
                const float k_loc = fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1)));
                const float v_loc = fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1)));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * HD;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * HD;
                kdq[tid]      = kv_q8_pack_i8(rk0, inv_k);
                kdq[tid + 32] = kv_q8_pack_i8(rk1, inv_k);
                vdq[tid]      = kv_q8_pack_i8(rv0, inv_v);
                vdq[tid + 32] = kv_q8_pack_i8(rv1, inv_v);
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        }
    }
}

/* 3. Wave 11: Depth-Indexed QK RMSNorm + NEOX RoPE LUT + Tentative KV Write (256t, 8 heads/CTA)
 * with single-pass register caching (0, 32, 64, 96) + __ldg. */
template <bool Q8Kv = false>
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
    int8_t*               __restrict__ k_cache_q8,
    int8_t*               __restrict__ v_cache_q8,
    uint16_t*             __restrict__ k_scale_f16,
    uint16_t*             __restrict__ v_scale_f16,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_q,
    int                                n_kv,
    int                                head_dim,
    float                              eps,
    int                                kv_cap,
    int                                kv_ring_mask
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
        const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
        const int ring_slot = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
        const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + ring_slot;
        uint16_t* kd = Q8Kv ? nullptr : (k_cache_f16 + kv_tok_idx * head_dim);
        uint16_t* vd = Q8Kv ? nullptr : (v_cache_f16 + kv_tok_idx * head_dim);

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
            const float rk0 = fmaf(a0, cs0.x, -a1 * cs0.y);
            const float rk1 = fmaf(a0, cs0.y,  a1 * cs0.x);
            const float rv0 = ult::bf16_to_f32(__ldg(vh + tid));
            const float rv1 = ult::bf16_to_f32(__ldg(vh + tid + 64));
            const float b0 = x1 * inv * __ldg(k_norm_w + tid + 32);
            const float b1 = x3 * inv * __ldg(k_norm_w + tid + 96);
            const float rk2 = fmaf(b0, cs1.x, -b1 * cs1.y);
            const float rk3 = fmaf(b0, cs1.y,  b1 * cs1.x);
            const float rv2 = ult::bf16_to_f32(__ldg(vh + tid + 32));
            const float rv3 = ult::bf16_to_f32(__ldg(vh + tid + 96));
            if constexpr (!Q8Kv) {
                kd[tid]      = ult::f32_to_f16(rk0);
                kd[tid + 64] = ult::f32_to_f16(rk1);
                vd[tid]      = ult::f32_to_f16(rv0);
                vd[tid + 64] = ult::f32_to_f16(rv1);
                kd[tid + 32] = ult::f32_to_f16(rk2);
                kd[tid + 96] = ult::f32_to_f16(rk3);
                vd[tid + 32] = ult::f32_to_f16(rv2);
                vd[tid + 96] = ult::f32_to_f16(rv3);
            } else {
                const float k_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rk2)), fabsf(ult::finite_or_zero(rk3))));
                const float v_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rv2)), fabsf(ult::finite_or_zero(rv3))));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * 128;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * 128;
                kdq[tid]      = kv_q8_pack_i8(rk0, inv_k);
                kdq[tid + 64] = kv_q8_pack_i8(rk1, inv_k);
                vdq[tid]      = kv_q8_pack_i8(rv0, inv_v);
                vdq[tid + 64] = kv_q8_pack_i8(rv1, inv_v);
                kdq[tid + 32] = kv_q8_pack_i8(rk2, inv_k);
                kdq[tid + 96] = kv_q8_pack_i8(rk3, inv_k);
                vdq[tid + 32] = kv_q8_pack_i8(rv2, inv_v);
                vdq[tid + 96] = kv_q8_pack_i8(rv3, inv_v);
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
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
            const float rk0 = fmaf(a0, cs.x, -a1 * cs.y);
            const float rk1 = fmaf(a0, cs.y,  a1 * cs.x);
            const float rv0 = ult::bf16_to_f32(__ldg(vh + tid));
            const float rv1 = ult::bf16_to_f32(__ldg(vh + tid + 32));
            if constexpr (!Q8Kv) {
                kd[tid]      = ult::f32_to_f16(rk0);
                kd[tid + 32] = ult::f32_to_f16(rk1);
                vd[tid]      = ult::f32_to_f16(rv0);
                vd[tid + 32] = ult::f32_to_f16(rv1);
            } else {
                const float k_loc = fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1)));
                const float v_loc = fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1)));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * 64;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * 64;
                kdq[tid]      = kv_q8_pack_i8(rk0, inv_k);
                kdq[tid + 32] = kv_q8_pack_i8(rk1, inv_k);
                vdq[tid]      = kv_q8_pack_i8(rv0, inv_v);
                vdq[tid + 32] = kv_q8_pack_i8(rv1, inv_v);
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        } else {
            float sq = 0.0f;
            for (int i = tid; i < head_dim; i += 32) {
                const float v = ult::bf16_to_f32(__ldg(kh + i));
                sq = fmaf(v, v, sq);
            }
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            if constexpr (!Q8Kv) {
                for (int i = tid; i < half; i += 32) {
                    const float x0 = ult::bf16_to_f32(__ldg(kh + i)) * inv * __ldg(k_norm_w + i);
                    const float x1 = ult::bf16_to_f32(__ldg(kh + i + half)) * inv * __ldg(k_norm_w + i + half);
                    const float2 cs = __ldg(cs_row + i);
                    kd[i]        = ult::f32_to_f16(fmaf(x0, cs.x, -x1 * cs.y));
                    kd[i + half] = ult::f32_to_f16(fmaf(x0, cs.y,  x1 * cs.x));
                    vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + i)));
                    vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(__ldg(vh + i + half)));
                }
            } else {
                float k_loc = 0.0f, v_loc = 0.0f;
                for (int i = tid; i < half; i += 32) {
                    const float x0 = ult::bf16_to_f32(__ldg(kh + i)) * inv * __ldg(k_norm_w + i);
                    const float x1 = ult::bf16_to_f32(__ldg(kh + i + half)) * inv * __ldg(k_norm_w + i + half);
                    const float2 cs = __ldg(cs_row + i);
                    k_loc = fmaxf(k_loc, fmaxf(fabsf(ult::finite_or_zero(fmaf(x0, cs.x, -x1 * cs.y))),
                                               fabsf(ult::finite_or_zero(fmaf(x0, cs.y,  x1 * cs.x)))));
                    v_loc = fmaxf(v_loc, fmaxf(fabsf(ult::finite_or_zero(ult::bf16_to_f32(__ldg(vh + i)))),
                                               fabsf(ult::finite_or_zero(ult::bf16_to_f32(__ldg(vh + i + half))))));
                }
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * head_dim;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * head_dim;
                for (int i = tid; i < half; i += 32) {
                    const float x0 = ult::bf16_to_f32(__ldg(kh + i)) * inv * __ldg(k_norm_w + i);
                    const float x1 = ult::bf16_to_f32(__ldg(kh + i + half)) * inv * __ldg(k_norm_w + i + half);
                    const float2 cs = __ldg(cs_row + i);
                    kdq[i]        = kv_q8_pack_i8(fmaf(x0, cs.x, -x1 * cs.y), inv_k);
                    kdq[i + half] = kv_q8_pack_i8(fmaf(x0, cs.y,  x1 * cs.x), inv_k);
                    vdq[i]        = kv_q8_pack_i8(ult::bf16_to_f32(__ldg(vh + i)), inv_v);
                    vdq[i + half] = kv_q8_pack_i8(ult::bf16_to_f32(__ldg(vh + i + half)), inv_v);
                }
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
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

template <int HD, bool Q8Kv>
struct SingleSmemQ {
    alignas(16) float s_q[HD];
};
template <int HD>
struct SingleSmemQ<HD, true> {
    alignas(16) uint32_t s_q_i8[(HD == 64) ? 2 : 1][HD / 4];
    float s_q_sc[(HD == 64) ? 2 : 1];
};

template <int HD, bool Q8Kv = false>
__global__ __launch_bounds__(256, (HD == 128) ? 2 : 4)
void gqa_tree_f16_q8_1_kernel(
    const uint16_t*       __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_cache_f16,
    const uint16_t*       __restrict__ v_cache_f16,
    const int8_t*         __restrict__ k_cache_q8,
    const int8_t*         __restrict__ v_cache_q8,
    const uint16_t*       __restrict__ k_scale_f16,
    const uint16_t*       __restrict__ v_scale_f16,
    const uint16_t*       __restrict__ attn_gate_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                n_q,
    int                                n_kv,
    int                                swa_window,
    float                              scale,
    int                                M,
    int                                kv_cap,
    int                                kv_ring_mask
) {
    static_assert(HD == 64 || HD == 128, "Tree GQA supports HD in {64, 128}");
    constexpr int kParts = (HD == 64) ? 16 : 8;
    constexpr int kU2Row = HD / 4;

    __shared__ SingleSmemQ<HD, Q8Kv> smem_q;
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
    if (active == 1) return; /* Direct-to-Q8_1 already written by Stage 1 fast path! */
    const int chunk   = (span + active - 1) / active;

    if constexpr (!Q8Kv) {
        if (tid < HD) {
            smem_q.s_q[tid] = ult::bf16_to_f32(__ldg(q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD + tid)) * scale;
        }
    } else {
        if (wid == 0) {
            const uint16_t* q_row = q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD;
            if constexpr (HD == 128) {
                kv_q8_quantize_q_head_subwarp<128>(q_row, scale, lid, smem_q.s_q_i8[0], &smem_q.s_q_sc[0]);
            } else {
                const int sub = lid >> 4;
                kv_q8_quantize_q_head_subwarp<64>(q_row, scale, lid & 15, smem_q.s_q_i8[sub], &smem_q.s_q_sc[sub]);
            }
        }
    }
    __syncthreads();

    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
    const uint2* k_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2* v_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);
    const uint32_t* k_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(k_cache_q8 + kv_head_base) : nullptr;
    const uint32_t* v_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(v_cache_q8 + kv_head_base) : nullptr;
    const uint16_t* k_sc_head = Q8Kv ? (k_scale_f16 + kv_tok_base) : nullptr;
    const uint16_t* v_sc_head = Q8Kv ? (v_scale_f16 + kv_tok_base) : nullptr;

    for (int sid = 0; sid < active; ++sid) {
        const int lo = t_start + sid * chunk;
        const int hi = min(lo + chunk, seq_len);
        if (lo >= hi) {
            if (tid == 0) { s_sm[sid] = -FLT_MAX; s_sl[sid] = 0.0f; }
            __syncthreads();
            continue;
        }
        if constexpr (HD == 128) {
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            if constexpr (!Q8Kv) {
                const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[lid * 4]);
                for (int t = lo + wid; t < hi; t += 8) {
                    const int slot_pos = (t < base_pos)
                        ? t
                        : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                    const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                    const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lid;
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
            } else {
                const uint32_t q_i8 = smem_q.s_q_i8[0][lid];
                const float    q_sc = smem_q.s_q_sc[0];
                for (int t = lo + wid; t < hi; t += 8) {
                    const int slot_pos = (t < base_pos)
                        ? t
                        : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                    const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                    const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lid;
                    const uint32_t ku = __ldg(k_u1 + u2_off);
                    const uint32_t vu = __ldg(v_u1 + u2_off);
                    const float k_sc = ult::f16_to_f32(__ldg(k_sc_head + rs));
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, __ldg(v_sc_head + rs));
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(q_i8), static_cast<int32_t>(ku), 0);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_warp_reduce_sum_s32(dp)) * (q_sc * k_sc));
                    if (dot > m_val) {
                        const float a = kv_q8_fast_ex2(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vf.x);
                        o1 = fmaf(o1, a, vf.y);
                        o2 = fmaf(o2, a, vf.z);
                        o3 = fmaf(o3, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vf.x, o0);
                        o1 = fmaf(p, vf.y, o1);
                        o2 = fmaf(p, vf.z, o2);
                        o3 = fmaf(p, vf.w, o3);
                    }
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
                    sc[w] = (s_l[w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[w] - gm) : __expf(s_m[w] - gm))
                        : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) {
                    s_sm[sid] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    s_sl[sid] = gl;
                }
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
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            if constexpr (!Q8Kv) {
                const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[sl * 4]);
                for (int t_base = lo + wid * 2; t_base < hi; t_base += 16) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    float kx0 = 0.0f, ky0 = 0.0f, kx1 = 0.0f, ky1 = 0.0f;
                    float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f;
                    if (valid) {
                        const int slot_pos = (t < base_pos)
                            ? t
                            : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                        const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                        const size_t u2_off = static_cast<size_t>(rs) * kU2Row + sl;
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
            } else {
                const uint32_t q_i8 = smem_q.s_q_i8[0][sl];
                const float    q_sc = smem_q.s_q_sc[0];
                for (int t_base = lo + wid * 2; t_base < hi; t_base += 16) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    uint32_t ku = 0u, vu = 0u;
                    uint16_t k_sc_u = 0u, v_sc_u = 0u;
                    if (valid) {
                        const int slot_pos = (t < base_pos)
                            ? t
                            : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
                        const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                        const size_t u2_off = static_cast<size_t>(rs) * kU2Row + sl;
                        ku = __ldg(k_u1 + u2_off);
                        vu = __ldg(v_u1 + u2_off);
                        k_sc_u = __ldg(k_sc_head + rs);
                        v_sc_u = __ldg(v_sc_head + rs);
                    }
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(q_i8), static_cast<int32_t>(ku), 0);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp)) * (q_sc * k_sc));
                    if (valid) {
                        if (dot > m_val) {
                            const float a = kv_q8_fast_ex2(m_val - dot);
                            l_val = fmaf(l_val, a, 1.0f);
                            m_val = dot;
                            o0 = fmaf(o0, a, vf.x);
                            o1 = fmaf(o1, a, vf.y);
                            o2 = fmaf(o2, a, vf.z);
                            o3 = fmaf(o3, a, vf.w);
                        } else {
                            const float p = kv_q8_fast_ex2(dot - m_val);
                            l_val += p;
                            o0 = fmaf(p, vf.x, o0);
                            o1 = fmaf(p, vf.y, o1);
                            o2 = fmaf(p, vf.z, o2);
                            o3 = fmaf(p, vf.w, o3);
                        }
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
                    sc[w] = (s_l[w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[w] - gm) : __expf(s_m[w] - gm))
                        : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) {
                    s_sm[sid] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    s_sl[sid] = gl;
                }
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gate = ult::ptx::sigmoid_approx_f32(gv);
#else
            gate = 1.0f / (1.0f + __expf(-gv));
#endif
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
    int                                hd,
    int                                kv_cap,
    int                                kv_ring_mask
) {
    const int base_pos = d_meta->base_pos;
    const int accept_k = d_meta->accept_k;
    const int row_elems = n_kv * hd;
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= row_elems) return;
    const int kvh  = idx / hd;
    const int d_in = idx - kvh * hd;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t head_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv) * static_cast<size_t>(hd) + static_cast<size_t>(d_in);
    for (int d = 0; d < accept_k; ++d) {
        const int node = d_meta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const int dst_slot = kv_ring_mask ? (dst_pos & kv_ring_mask) : dst_pos;
            const int src_slot = kv_ring_mask ? (src_pos & kv_ring_mask) : src_pos;
            const size_t dst_off = head_base + static_cast<size_t>(dst_slot) * static_cast<size_t>(hd);
            const size_t src_off = head_base + static_cast<size_t>(src_slot) * static_cast<size_t>(hd);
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
    if (L == 3) {
        shortconv_tree_q8_1_fixed_kernel<3><<<H >> 5, 32, 0, s>>>(bcx, w_conv, state, bx_out, out_q8, d_meta, H, M);
    } else if (L == 7) {
        shortconv_tree_q8_1_fixed_kernel<7><<<H >> 5, 32, 0, s>>>(bcx, w_conv, state, bx_out, out_q8, d_meta, H, M);
    } else {
        shortconv_tree_q8_1_kernel<<<H >> 5, 32, 0, s>>>(bcx, w_conv, state, bx_out, out_q8, d_meta, H, L, M);
    }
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
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    const uintptr_t align_f16 = (reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16) |
                                 reinterpret_cast<uintptr_t>(v_bf16) | reinterpret_cast<uintptr_t>(q_norm) |
                                 reinterpret_cast<uintptr_t>(k_norm) | reinterpret_cast<uintptr_t>(k_cache) |
                                 reinterpret_cast<uintptr_t>(v_cache));
    if ((hd == 64 || hd == 128) && (align_f16 & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u) {
        const int gx = (n_q + n_kv + 3) / 4;
        if (hd == 128) {
            qk_norm_rope_tree_kv_vec_kernel<128, false><<<dim3(gx, M), 128, 0, s>>>(
                q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache,
                nullptr, nullptr, nullptr, nullptr, d_meta, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        } else {
            qk_norm_rope_tree_kv_vec_kernel<64, false><<<dim3(gx, M), 128, 0, s>>>(
                q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache,
                nullptr, nullptr, nullptr, nullptr, d_meta, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        }
        return;
    }
    const int gx = (n_q + n_kv + 7) / 8;
    qk_norm_rope_tree_kv_kernel<false><<<dim3(gx, M), 256, 0, s>>>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache,
        nullptr, nullptr, nullptr, nullptr, d_meta, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
}

void launch_qk_norm_rope_tree_kv_q8(
    uint16_t*             q_bf16,
    const uint16_t*       k_bf16,
    const uint16_t*       v_bf16,
    const float*          q_norm,
    const float*          k_norm,
    const float2*         rope_lut,
    int8_t*               k_cache_q8,
    int8_t*               v_cache_q8,
    uint16_t*             k_scale,
    uint16_t*             v_scale,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    float                 eps,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    const uintptr_t align_q8 = (reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16) |
                                reinterpret_cast<uintptr_t>(v_bf16) | reinterpret_cast<uintptr_t>(q_norm) |
                                reinterpret_cast<uintptr_t>(k_norm) | reinterpret_cast<uintptr_t>(k_cache_q8) |
                                reinterpret_cast<uintptr_t>(v_cache_q8));
    if ((hd == 64 || hd == 128) && (align_q8 & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u) {
        const int gx = (n_q + n_kv + 3) / 4;
        if (hd == 128) {
            qk_norm_rope_tree_kv_vec_kernel<128, true><<<dim3(gx, M), 128, 0, s>>>(
                q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, nullptr, nullptr,
                k_cache_q8, v_cache_q8, k_scale, v_scale, d_meta, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        } else {
            qk_norm_rope_tree_kv_vec_kernel<64, true><<<dim3(gx, M), 128, 0, s>>>(
                q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, nullptr, nullptr,
                k_cache_q8, v_cache_q8, k_scale, v_scale, d_meta, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        }
        return;
    }
    const int gx = (n_q + n_kv + 7) / 8;
    qk_norm_rope_tree_kv_kernel<true><<<dim3(gx, M), 256, 0, s>>>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, nullptr, nullptr,
        k_cache_q8, v_cache_q8, k_scale, v_scale, d_meta, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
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
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7u) != 0u) return false;
    if (hd == 64) {
        gqa_tree_f16_q8_1_kernel<64, false><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    } else if (hd == 128) {
        enable_max_smem_carveout_once_t<0>(reinterpret_cast<const void*>(&gqa_tree_f16_q8_1_kernel<128, false>));
        gqa_tree_f16_q8_1_kernel<128, false><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    }
    return false;
}

bool launch_gqa_tree_q8_q8_1(
    const uint16_t*       q_bf16,
    const int8_t*         k_cache_q8,
    const int8_t*         v_cache_q8,
    const uint16_t*       k_scale,
    const uint16_t*       v_scale,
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
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0 || !k_scale || !v_scale) return false;
    if (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 3u) != 0u) return false;
    if (hd == 64) {
        gqa_tree_f16_q8_1_kernel<64, true><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    } else if (hd == 128) {
        enable_max_smem_carveout_once_t<1>(reinterpret_cast<const void*>(&gqa_tree_f16_q8_1_kernel<128, true>));
        gqa_tree_f16_q8_1_kernel<128, true><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    }
    return false;
}

/* =========================================================================
 * Wave 14: Bit-Exact 2-Stage GQA-Shared Multi-Token Split-KV Tree Attention
 *   - Eliminates G x M KV HBM amplification (1x KV read per layer/tile!)
 *   - Eliminates serial sid loop & s_sacc[28][HD] (default 48 KiB SMEM!)
 *   - Warp-Sharded (m, l) register trick saves 30 regs/thread (0 spills!)
 *   - 3-Path Dispatch: Lockstep Shared Prefix / SWA Ring / Cohort Fallback
 * ========================================================================= */
namespace {

template <int HD, int G, int MT, bool Q8Kv>
struct TreeSmemQ {
    alignas(16) float s_q[MT][G][HD];
};
template <int HD, int G, int MT>
struct TreeSmemQ<HD, G, MT, true> {
    alignas(16) uint32_t s_q_i8[MT][G][HD / 4];
    float s_q_sc[MT][G];
};

template <int HD, int G, int MT, bool Q8Kv = false>
__global__ __launch_bounds__(256, (HD == 64 && MT == 4) ? 3 : 2)
void gqa_tree_splitk_stage1_kernel(
    const uint16_t*       __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_cache_f16,
    const uint16_t*       __restrict__ v_cache_f16,
    const int8_t*         __restrict__ k_cache_q8,
    const int8_t*         __restrict__ v_cache_q8,
    const uint16_t*       __restrict__ k_scale_f16,
    const uint16_t*       __restrict__ v_scale_f16,
    const uint16_t*       __restrict__ attn_gate_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    float*                __restrict__ part_acc,
    float*                __restrict__ part_m,
    float*                __restrict__ part_l,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                max_splits,
    int                                n_q,
    int                                n_kv,
    int                                swa_window,
    float                              scale,
    int                                M,
    int                                kv_cap,
    int                                kv_ring_mask
) {
    static_assert((HD == 64 || HD == 128) && (G % 2) == 0 && G * MT <= 16, "Invalid Stage 1 config");
    constexpr int kParts  = (HD == 64) ? 16 : 8;
    constexpr int kU2Row  = HD / 4;
    constexpr int kRing   = (HD == 64) ? 32 : 16; /* F16 ring = 8,192 B; Q8_0 ring = 4,096 B + 128 B = 4,224 B */
    constexpr int kPairs  = G * MT;
    constexpr int kSubMax = (HD == 64) ? 1 : 0;

    __shared__ TreeSmemQ<HD, G, MT, Q8Kv> smem_q;
    __shared__ union {
        alignas(16) float s_acc[2][kParts][HD]; /* 2 * kParts * HD * 4 = 8,192 B */
        struct {
            uint32_t kx[kRing][kU2Row];
            uint32_t ky[kRing][kU2Row];
            uint32_t vx[kRing][kU2Row];
            uint32_t vy[kRing][kU2Row];
        } ring;
        struct {
            uint32_t kq[kRing][kU2Row];
            uint32_t vq[kRing][kU2Row];
            uint16_t ks[kRing];
            uint16_t vs[kRing];
        } q8_ring;
    } u_smem;
    __shared__ float s_m[2][kParts];
    __shared__ float s_l[2][kParts];
    __shared__ int   s_lo[MT];
    __shared__ int   s_hi[MT];
    __shared__ int   s_act[MT];
    __shared__ uint32_t s_act_mask;
    __shared__ int   s_meta_scalars[5]; /* [0]=lo_min, [1]=lo_max, [2]=hi_max, [3]=first_lo, [4]=shared_end_max */
    __shared__ int   s_all_same_lo;

    const int m_base = static_cast<int>(blockIdx.x) * MT;
    const int kvh    = static_cast<int>(blockIdx.y);
    const int sid    = static_cast<int>(blockIdx.z);
    if (kvh >= n_kv || sid >= max_splits || m_base >= M) return;

    const int base_pos = d_meta->base_pos;
    if (base_pos < 0 || base_pos >= max_ctx) return;

    const int tid       = static_cast<int>(threadIdx.x);
    const int wid       = tid >> 5;
    const int lid       = tid & 31;
    const int sub       = (HD == 64) ? (lid >> 4) : 0;
    const int lane_grp  = (HD == 64) ? (lid & 15) : lid; /* lane inside group: 0..15 (HD=64) or 0..31 (HD=128) */
    const int lane_u2   = lane_grp;                      /* 0..15 (HD=64) or 0..31 (HD=128) */
    const int part_base = (HD == 64) ? (wid * 2) : wid;  /* warp-uniform */
    const int part_id   = part_base + sub;               /* 0..15 (HD=64) or 0..7 (HD=128) */

    if (tid == 0) {
        uint32_t act_mask = 0u;
        int lo_min = 0x7fffffff;
        int lo_max = -1;
        int hi_max = -1;
        int all_same = 1;
        int first_lo = -1;
        int sh_end_max = 0;
        for (int i = 0; i < MT; ++i) {
            const int m = m_base + i;
            s_lo[i] = 0; s_hi[i] = 0; s_act[i] = 0;
            if (m < M) {
                const int depth_m = static_cast<int>(d_meta->depth[m]);
                const int seq_len = base_pos + depth_m + 1;
                const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
                const int span    = seq_len - t_start;
                const int act     = choose_active_splits_exact_tree(span, n_kv);
                s_act[i] = act;
                if (sid < act) {
                    const int chunk = (span + act - 1) / act;
                    const int lo    = t_start + sid * chunk;
                    const int hi    = min(lo + chunk, seq_len);
                    s_lo[i] = lo;
                    s_hi[i] = hi;
                    if (lo < hi) {
                        act_mask |= (1u << i);
                        if (first_lo < 0) first_lo = lo;
                        else if (lo != first_lo) all_same = 0;
                        if (lo < lo_min) lo_min = lo;
                        if (lo > lo_max) lo_max = lo;
                        if (hi > hi_max) hi_max = hi;
                        const int sh_end = min(hi, base_pos);
                        if (sh_end > sh_end_max) sh_end_max = sh_end;
                    }
                }
            }
        }
        s_act_mask = act_mask;
        s_all_same_lo = all_same;
        s_meta_scalars[0] = lo_min;
        s_meta_scalars[1] = lo_max;
        s_meta_scalars[2] = hi_max;
        s_meta_scalars[3] = first_lo;
        s_meta_scalars[4] = sh_end_max;
    }
    __syncthreads();
    const uint32_t active_mask    = s_act_mask;
    const bool     all_same_lo    = (s_all_same_lo != 0);
    const int      lo_min         = s_meta_scalars[0];
    const int      lo_max         = s_meta_scalars[1];
    const int      first_lo       = s_meta_scalars[3];
    const int      shared_end_max = s_meta_scalars[4];

    if (active_mask == 0u) {
        if (tid < kPairs) {
            const int i = tid / G;
            const int g = tid - i * G;
            const int m = m_base + i;
            if (m < M && sid < s_act[i]) {
                const int qh = kvh * G + g;
                const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
                part_m[meta_idx] = -FLT_MAX;
                part_l[meta_idx] = 0.0f;
            }
        }
        return;
    }

    /* Cooperative load (F16) or per-head INT8 quantization with log2 scale (Q8Kv) */
    if constexpr (!Q8Kv) {
        constexpr int q_total = MT * G * HD;
        for (int idx = tid; idx < q_total; idx += 256) {
            const int d   = idx & (HD - 1);
            const int tmp = idx / HD;
            const int g   = tmp & (G - 1);
            const int i   = tmp / G;
            const int m   = m_base + i;
            float qv = 0.0f;
            if (m < M) {
                const int qh = kvh * G + g;
                qv = ult::bf16_to_f32(__ldg(q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD + d)) * scale;
            }
            smem_q.s_q[i][g][d] = qv;
        }
    } else {
        for (int p = part_id; p < kPairs; p += kParts) {
            const int i = p / G;
            const int g = p - i * G;
            const int m = m_base + i;
            const uint16_t* qp = (m < M)
                ? (q_bf16 + (static_cast<size_t>(m) * n_q + (kvh * G + g)) * HD)
                : nullptr;
            kv_q8_quantize_q_head_subwarp<HD>(qp, scale, lane_grp, smem_q.s_q_i8[i][g], &smem_q.s_q_sc[i][g]);
        }
    }
    __syncthreads();

    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
    const uint2* k_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2* v_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);
    const uint32_t* k_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(k_cache_q8 + kv_head_base) : nullptr;
    const uint32_t* v_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(v_cache_q8 + kv_head_base) : nullptr;
    const uint16_t* k_sc_head = Q8Kv ? (k_scale_f16 + kv_tok_base) : nullptr;
    const uint16_t* v_sc_head = Q8Kv ? (v_scale_f16 + kv_tok_base) : nullptr;

    /* Warp-sharded (m_own, l_own): lane lane_grp owns pair p == lane_grp. */
    float o0[kPairs], o1[kPairs], o2[kPairs], o3[kPairs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        o0[p] = 0.0f; o1[p] = 0.0f; o2[p] = 0.0f; o3[p] = 0.0f;
    }
    float m_own = -FLT_MAX;
    float l_own = 0.0f;

    auto reduce_dot_raw = [&](float v) -> float {
        if constexpr (HD == 128) {
            return ult::warp_reduce_sum(v);
        } else {
            return subwarp16_reduce_sum_tree(v);
        }
    };

    auto update_one_pair = [&](int i, int g, bool valid,
                               float kx0, float ky0, float kx1, float ky1,
                               float vx0, float vy0, float vx1, float vy1) {
        if constexpr (!Q8Kv) {
            const int p = i * G + g;
            const float4 qv = reinterpret_cast<const float4*>(smem_q.s_q[i][g])[lane_u2];
            float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
            dot = ult::finite_or_zero(reduce_dot_raw(dot));
            const int src_lane = (HD == 128) ? p : ((sub << 4) | p);
            const float cur_m = __shfl_sync(0xffffffffu, m_own, src_lane);
            if (valid) {
                if (dot > cur_m) {
                    const float a = __expf(cur_m - dot);
                    if (lane_grp == p) {
                        l_own = fmaf(l_own, a, 1.0f);
                        m_own = dot;
                    }
                    o0[p] = fmaf(o0[p], a, vx0);
                    o1[p] = fmaf(o1[p], a, vy0);
                    o2[p] = fmaf(o2[p], a, vx1);
                    o3[p] = fmaf(o3[p], a, vy1);
                } else {
                    const float pr = __expf(dot - cur_m);
                    if (lane_grp == p) {
                        l_own += pr;
                    }
                    o0[p] = fmaf(pr, vx0, o0[p]);
                    o1[p] = fmaf(pr, vy0, o1[p]);
                    o2[p] = fmaf(pr, vx1, o2[p]);
                    o3[p] = fmaf(pr, vy1, o3[p]);
                }
            }
        }
    };

    auto update_one_pair_q8 = [&](int i, int g, bool valid, uint32_t ku, float k_sc, const float4& vf) {
        if constexpr (Q8Kv) {
            const int p = i * G + g;
            const uint32_t qi = smem_q.s_q_i8[i][g][lane_u2];
            const float q_k_sc = smem_q.s_q_sc[i][g] * k_sc;
            const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(qi), static_cast<int32_t>(ku), 0);
            const int32_t ds = (HD == 128) ? kv_q8_warp_reduce_sum_s32(dp)
                                           : kv_q8_subwarp16_reduce_sum_s32(dp);
            const float dot = ult::finite_or_zero(kv_q8_i32_dot_to_f32(ds) * q_k_sc);
            const int src_lane = (HD == 128) ? p : ((sub << 4) | p);
            const float cur_m = __shfl_sync(0xffffffffu, m_own, src_lane);
            if (valid) {
                if (dot > cur_m) {
                    const float a = kv_q8_fast_ex2(cur_m - dot);
                    if (lane_grp == p) {
                        l_own = fmaf(l_own, a, 1.0f);
                        m_own = dot;
                    }
                    o0[p] = fmaf(o0[p], a, vf.x);
                    o1[p] = fmaf(o1[p], a, vf.y);
                    o2[p] = fmaf(o2[p], a, vf.z);
                    o3[p] = fmaf(o3[p], a, vf.w);
                } else {
                    const float pr = kv_q8_fast_ex2(dot - cur_m);
                    if (lane_grp == p) {
                        l_own += pr;
                    }
                    o0[p] = fmaf(pr, vf.x, o0[p]);
                    o1[p] = fmaf(pr, vf.y, o1[p]);
                    o2[p] = fmaf(pr, vf.z, o2[p]);
                    o3[p] = fmaf(pr, vf.w, o3[p]);
                }
            }
        }
    };

    auto unpack_kv = [](const uint2& ku, const uint2& vu,
                        float& kx0, float& ky0, float& kx1, float& ky1,
                        float& vx0, float& vy0, float& vx1, float& vy1) {
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
        kx0 = __low2float(kh0); ky0 = __high2float(kh0);
        kx1 = __low2float(kh1); ky1 = __high2float(kh1);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
        vx0 = __low2float(vh0); vy0 = __high2float(vh0);
        vx1 = __low2float(vh1); vy1 = __high2float(vh1);
    };

    auto run_lockstep_cohort = [&](uint32_t cmask, int lo_c) {
        int c_hi_max = 0;
        int c_sh_min = base_pos;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (cmask & (1u << i)) {
                const int hi_i = s_hi[i];
                if (hi_i > c_hi_max) c_hi_max = hi_i;
                const int se = min(hi_i, base_pos);
                if (se < c_sh_min) c_sh_min = se;
            }
        }
        int t_base = lo_c + part_base;
        /* Loop 1A: Shared prefix where ALL lanes in warp satisfy t < c_sh_min — 1x KV load, 0 skipped tokens on handoff! */
        if (kv_ring_mask == 0) {
            const int t0_p = t_base + sub;
            const size_t u2_stride = static_cast<size_t>(kParts) * static_cast<size_t>(kU2Row);
            if constexpr (!Q8Kv) {
                const uint2* kp = k_u2 + static_cast<size_t>(t0_p) * kU2Row + lane_u2;
                const uint2* vp = v_u2 + static_cast<size_t>(t0_p) * kU2Row + lane_u2;
#pragma unroll 2
                for (; t_base + kSubMax < c_sh_min; t_base += kParts, kp += u2_stride, vp += u2_stride) {
                    float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                    float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    unpack_kv(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#else
                    unpack_kv(__ldg(kp), __ldg(vp), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#endif
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair(i, g, true, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
                        }
                    }
                }
            } else {
                const uint32_t* kp  = k_u1 + static_cast<size_t>(t0_p) * kU2Row + lane_u2;
                const uint32_t* vp  = v_u1 + static_cast<size_t>(t0_p) * kU2Row + lane_u2;
                const uint16_t* ksp = k_sc_head + t0_p;
                const uint16_t* vsp = v_sc_head + t0_p;
#pragma unroll 2
                for (; t_base + kSubMax < c_sh_min; t_base += kParts, kp += u2_stride, vp += u2_stride, ksp += kParts, vsp += kParts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t ku = ult::ptx::ldg_u32_cs(kp);
                    const uint32_t vu = ult::ptx::ldg_u32_cs(vp);
#else
                    const uint32_t ku = __ldg(kp);
                    const uint32_t vu = __ldg(vp);
#endif
                    const float k_sc = ult::f16_to_f32(__ldg(ksp));
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, __ldg(vsp));
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair_q8(i, g, true, ku, k_sc, vf);
                            }
                        }
                    }
                }
            }
        } else {
            for (; t_base + kSubMax < c_sh_min; t_base += kParts) {
                const int t = t_base + sub;
                const int ts = t & kv_ring_mask;
                const size_t u2_off = static_cast<size_t>(ts) * kU2Row + lane_u2;
                if constexpr (!Q8Kv) {
                    float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                    float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    unpack_kv(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#else
                    unpack_kv(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#endif
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair(i, g, true, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
                        }
                    }
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t ku = ult::ptx::ldg_u32_cs(k_u1 + u2_off);
                    const uint32_t vu = ult::ptx::ldg_u32_cs(v_u1 + u2_off);
#else
                    const uint32_t ku = __ldg(k_u1 + u2_off);
                    const uint32_t vu = __ldg(v_u1 + u2_off);
#endif
                    const float k_sc = ult::f16_to_f32(__ldg(k_sc_head + ts));
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, __ldg(v_sc_head + ts));
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair_q8(i, g, true, ku, k_sc, vf);
                            }
                        }
                    }
                }
            }
        }
        /* Loop 1B: Exact continuation from live t_base for tail / tree nodes up to c_hi_max. */
        for (; t_base < c_hi_max; t_base += kParts) {
            const int t = t_base + sub;
            const bool t_in_prefix = (t < base_pos);
            uint2 pku = make_uint2(0u, 0u), pvu = make_uint2(0u, 0u);
            uint32_t pk1 = 0u, pv1 = 0u;
            float pk_sc = 0.0f;
            float4 pvf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int pts = 0;
            if (t_in_prefix && t < c_hi_max) {
                pts = kv_ring_mask ? (t & kv_ring_mask) : t;
                const size_t u2_off = static_cast<size_t>(pts) * kU2Row + lane_u2;
                if constexpr (!Q8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    pku = ult::ptx::ldg_u2_cs(k_u2 + u2_off);
                    pvu = ult::ptx::ldg_u2_cs(v_u2 + u2_off);
#else
                    pku = __ldg(k_u2 + u2_off);
                    pvu = __ldg(v_u2 + u2_off);
#endif
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    pk1 = ult::ptx::ldg_u32_cs(k_u1 + u2_off);
                    pv1 = ult::ptx::ldg_u32_cs(v_u1 + u2_off);
#else
                    pk1 = __ldg(k_u1 + u2_off);
                    pv1 = __ldg(v_u1 + u2_off);
#endif
                    const uint16_t pk_sc_u = __ldg(k_sc_head + pts);
                    const uint16_t pv_sc_u = __ldg(v_sc_head + pts);
                    pk_sc = ult::f16_to_f32(pk_sc_u);
                    pvf   = kv_q8_unpack_f4_scaled(pv1, pv_sc_u);
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (cmask & (1u << i)) {
                    const bool valid = (t < s_hi[i]);
                    if constexpr (!Q8Kv) {
                        uint2 ku = pku, vu = pvu;
                        if (valid && !t_in_prefix) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_base + i][t - base_pos]);
                            const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                            ku = __ldg(k_u2 + u2_off);
                            vu = __ldg(v_u2 + u2_off);
                        }
                        float kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1;
                        unpack_kv(ku, vu, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        }
                    } else {
                        uint32_t k1 = pk1;
                        float k_sc  = pk_sc;
                        float4 vf   = pvf;
                        if (valid && !t_in_prefix) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_base + i][t - base_pos]);
                            const int rs_sc = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs_sc) * kU2Row + lane_u2;
                            k1 = __ldg(k_u1 + u2_off);
                            const uint32_t v1 = __ldg(v_u1 + u2_off);
                            const uint16_t k_sc_u = __ldg(k_sc_head + rs_sc);
                            const uint16_t v_sc_u = __ldg(v_sc_head + rs_sc);
                            k_sc = ult::f16_to_f32(k_sc_u);
                            vf   = kv_q8_unpack_f4_scaled(v1, v_sc_u);
                        }
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                        }
                    }
                }
            }
        }
    };

    if (all_same_lo) {
        /* Path 1: Lockstep Shared Prefix + Tree Tail (0 extra barriers, 1x KV load!) */
        run_lockstep_cohort(active_mask, first_lo);
    } else if ((lo_max - lo_min) <= (kParts - 1)) {
        /* Path 2: SWA-Shifted Double-Buffered Bank-Free SMEM Ring (1x KV load across shifted windows!) */
        const int tok_off = tid / kU2Row;
        const int col     = tid & (kU2Row - 1);
        constexpr ptrdiff_t kRingStep = static_cast<ptrdiff_t>(kParts) * kU2Row;
        static_assert(kRingStep == 256, "Path 2 ring stride must equal 256");
        ptrdiff_t ring_kv_off = static_cast<ptrdiff_t>(lo_min + tok_off) * kU2Row + col;
        ptrdiff_t ring_sc_off = static_cast<ptrdiff_t>(lo_min + tok_off);
        auto load_ring_half = [&](int half, int t_ld_base) {
            const int r_row = half * kParts + tok_off;
            const int t_ld  = t_ld_base + tok_off;
            if constexpr (!Q8Kv) {
                uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
                if (t_ld >= 0 && t_ld < shared_end_max) {
                    const ptrdiff_t off = kv_ring_mask
                        ? (static_cast<ptrdiff_t>(t_ld & kv_ring_mask) * kU2Row + col)
                        : ring_kv_off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ku = ult::ptx::ldg_u2_cs(k_u2 + off);
                    vu = ult::ptx::ldg_u2_cs(v_u2 + off);
#else
                    ku = __ldg(k_u2 + off);
                    vu = __ldg(v_u2 + off);
#endif
                }
                u_smem.ring.kx[r_row][col] = ku.x;
                u_smem.ring.ky[r_row][col] = ku.y;
                u_smem.ring.vx[r_row][col] = vu.x;
                u_smem.ring.vy[r_row][col] = vu.y;
            } else {
                uint32_t k1 = 0u, v1 = 0u;
                uint16_t ks_u = 0u, vs_u = 0u;
                if (t_ld >= 0 && t_ld < shared_end_max) {
                    const ptrdiff_t ts = kv_ring_mask
                        ? static_cast<ptrdiff_t>(t_ld & kv_ring_mask)
                        : ring_sc_off;
                    const ptrdiff_t off = kv_ring_mask
                        ? (ts * kU2Row + col)
                        : ring_kv_off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    k1 = ult::ptx::ldg_u32_cs(k_u1 + off);
                    v1 = ult::ptx::ldg_u32_cs(v_u1 + off);
#else
                    k1 = __ldg(k_u1 + off);
                    v1 = __ldg(v_u1 + off);
#endif
                    if (col == 0) {
                        ks_u = __ldg(k_sc_head + ts);
                        vs_u = __ldg(v_sc_head + ts);
                    }
                }
                u_smem.q8_ring.kq[r_row][col] = k1;
                u_smem.q8_ring.vq[r_row][col] = v1;
                if (col == 0) {
                    u_smem.q8_ring.ks[r_row] = ks_u;
                    u_smem.q8_ring.vs[r_row] = vs_u;
                }
            }
            ring_kv_off += kRingStep;
            ring_sc_off += kParts;
        };
        if (shared_end_max > lo_min) {
            load_ring_half(0, lo_min);
            for (int iter = 0; ; ++iter) {
                const int block_t = lo_min + iter * kParts;
                if (block_t >= shared_end_max) break;
                load_ring_half((iter + 1) & 1, block_t + kParts);
                __syncthreads();
                const int half_base = (iter & 1) * kParts;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (active_mask & (1u << i)) {
                        const int shift_i = s_lo[i] - lo_min;
                        const int t_i     = block_t + shift_i + part_id;
                        const int t_end_i = min(s_hi[i], base_pos);
                        const bool valid  = (t_i < t_end_i);
                        if constexpr (!Q8Kv) {
                            float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                            float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
                            if (valid) {
                                const int r_idx = (half_base + shift_i + part_id) & (kRing - 1);
                                const uint2 ku = make_uint2(u_smem.ring.kx[r_idx][lane_u2], u_smem.ring.ky[r_idx][lane_u2]);
                                const uint2 vu = make_uint2(u_smem.ring.vx[r_idx][lane_u2], u_smem.ring.vy[r_idx][lane_u2]);
                                unpack_kv(ku, vu, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
                        } else {
                            uint32_t k1 = 0u, v1 = 0u;
                            uint16_t k_sc_u = 0u, v_sc_u = 0u;
                            if (valid) {
                                const int r_idx = (half_base + shift_i + part_id) & (kRing - 1);
                                k1 = u_smem.q8_ring.kq[r_idx][lane_u2];
                                v1 = u_smem.q8_ring.vq[r_idx][lane_u2];
                                k_sc_u = u_smem.q8_ring.ks[r_idx];
                                v_sc_u = u_smem.q8_ring.vs[r_idx];
                            }
                            const float k_sc = ult::f16_to_f32(k_sc_u);
                            const float4 vf  = kv_q8_unpack_f4_scaled(v1, v_sc_u);
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        /* Exact Loop 1B handoff for tree tail [base_pos, hi_i) per active node. */
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if ((active_mask & (1u << i)) && s_hi[i] > base_pos) {
                const int lo_i = s_lo[i];
                const int hi_i = s_hi[i];
                const int ref  = lo_i + part_base + kSubMax;
                const int kf   = (base_pos > ref) ? ((base_pos - ref + kParts - 1) / kParts) : 0;
                for (int t_base = lo_i + kf * kParts + part_base; t_base < hi_i; t_base += kParts) {
                    const int t = t_base + sub;
                    const bool valid = (t >= base_pos && t < hi_i);
                    if constexpr (!Q8Kv) {
                        float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                        float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
                        if (valid) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_base + i][t - base_pos]);
                            const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                            unpack_kv(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        }
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        }
                    } else {
                        uint32_t k1 = 0u, v1 = 0u;
                        uint16_t k_sc_u = 0u, v_sc_u = 0u;
                        if (valid) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_base + i][t - base_pos]);
                            const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                            k1 = __ldg(k_u1 + u2_off);
                            v1 = __ldg(v_u1 + u2_off);
                            k_sc_u = __ldg(k_sc_head + rs);
                            v_sc_u = __ldg(v_sc_head + rs);
                        }
                        const float k_sc = ult::f16_to_f32(k_sc_u);
                        const float4 vf  = kv_q8_unpack_f4_scaled(v1, v_sc_u);
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                        }
                    }
                }
            }
        }
    } else {
        /* Path 3: General Bitmask Cohort Partition (exact across any chunk/active boundary jump). */
        uint32_t rem = active_mask;
        while (rem != 0u) {
            const int lead = __ffs(static_cast<int>(rem)) - 1;
            const int lo_c = s_lo[lead];
            uint32_t cohort = 0u;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if ((rem & (1u << i)) && s_lo[i] == lo_c) cohort |= (1u << i);
            }
            rem &= ~cohort;
            run_lockstep_cohort(cohort, lo_c);
        }
    }

    /* Parallelized 2-Pair Simultaneous Stage 1 Epilogue (halves __syncthreads barriers!
     * Direct-to-Q8_1 fast path when s_act[i] == 1 skips Stage 2 HBM round-trip completely). */
    constexpr int kOutWarps = HD >> 5;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int m = m_base + i;
        if (m >= M) break;
        const bool is_act = ((active_mask & (1u << i)) != 0u);
        if (!is_act) {
            if (sid < s_act[i] && wid == 0 && lid < G) {
                const int qh = kvh * G + lid;
                const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
                part_m[meta_idx] = -FLT_MAX;
                part_l[meta_idx] = 0.0f;
            }
            continue;
        }
        const bool single_split = (s_act[i] == 1);
#pragma unroll
        for (int g = 0; g < G; g += 2) {
            const int p0 = i * G + g;
            const int p1 = p0 + 1;
            __syncthreads();
            reinterpret_cast<float4*>(u_smem.s_acc[0][part_id])[lane_u2] = make_float4(o0[p0], o1[p0], o2[p0], o3[p0]);
            reinterpret_cast<float4*>(u_smem.s_acc[1][part_id])[lane_u2] = make_float4(o0[p1], o1[p1], o2[p1], o3[p1]);
            if (lane_grp == p0) {
                s_m[0][part_id] = m_own;
                s_l[0][part_id] = l_own;
            }
            if (lane_grp == p1) {
                s_m[1][part_id] = m_own;
                s_l[1][part_id] = l_own;
            }
            __syncthreads();
            const int ep_slot = wid / kOutWarps;
            const int ep_w    = wid - ep_slot * kOutWarps;
            if (ep_slot < 2) {
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < kParts; ++w) {
                    if (s_l[ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[ep_slot][w]);
                }
                float gl = 0.0f, sc[kParts];
#pragma unroll
                for (int w = 0; w < kParts; ++w) {
                    sc[w] = (s_l[ep_slot][w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[ep_slot][w] - gm) : __expf(s_m[ep_slot][w] - gm))
                        : 0.0f;
                    gl += s_l[ep_slot][w] * sc[w];
                }
                const int qh = kvh * G + g + ep_slot;
                const int d  = (ep_w << 5) + lid;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < kParts; ++w) {
                    v = fmaf(u_smem.s_acc[ep_slot][w][d], sc[w], v);
                }
                if (single_split) {
                    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                    float gate = 1.0f;
                    if (attn_gate_bf16 != nullptr) {
                        const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                        gate = 1.0f / (1.0f + __expf(-gv));
#endif
                    }
                    ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid,
                                                   out_q8 + (m * n_q + qh) * kOutWarps + ep_w);
                } else {
                    const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
                    if (ep_w == 0 && lid == 0) {
                        part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                        part_l[meta_idx] = gl;
                    }
                    part_acc[meta_idx * static_cast<size_t>(HD) + d] = v;
                }
            }
        }
    }
}

/* =========================================================================
 * Wave 27: 2-Warp-Group (512t) cp.async.cg.16 Shared-KV Split-KV Tree Attention
 *   - Cuts KV DRAM reads 2x on LFM2 M=16 (mz=2 -> mz=1) and LFM3 M=8/16 (mz=4 -> mz=2)
 *   - Identical kParts per warp-group (16 for HD=64, 8 for HD=128) => 0-ULP bit-exact vs B=1!
 *   - Fits strictly inside default 48 KiB SMEM (19.6..33.3 KiB, 0 carveout, 80 KiB L1!)
 * ========================================================================= */
template <int kTile, int kU4PerTok, bool Q8Kv, int kStages = 2>
struct Wg2KvStage {
    alignas(16) uint4 k[kStages][kTile][kU4PerTok];
    alignas(16) uint4 v[kStages][kTile][kU4PerTok];
};
template <int kTile, int kU4PerTok, int kStages>
struct Wg2KvStage<kTile, kU4PerTok, true, kStages> {
    alignas(16) uint4    k[kStages][kTile][kU4PerTok];
    alignas(16) uint4    v[kStages][kTile][kU4PerTok];
    alignas(16) uint16_t ks[kStages][kTile];
    alignas(16) uint16_t vs[kStages][kTile];
};

__device__ __forceinline__ void wg2_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::cp_async_cg_16_l2_256(smem_ptr, gmem_ptr);
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void wg2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::cp_async_commit();
#endif
}

template <int N>
__device__ __forceinline__ void wg2_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ult::ptx::cp_async_wait_group<N>();
#endif
}

template <int HD, int G, int MT_WG, bool Q8Kv = false, bool IsSwa = false>
__global__ __launch_bounds__(512, 1)
void gqa_tree_splitk_stage1_wg2_kernel(
    const uint16_t*       __restrict__ q_bf16,
    const uint16_t*       __restrict__ k_cache_f16,
    const uint16_t*       __restrict__ v_cache_f16,
    const int8_t*         __restrict__ k_cache_q8,
    const int8_t*         __restrict__ v_cache_q8,
    const uint16_t*       __restrict__ k_scale_f16,
    const uint16_t*       __restrict__ v_scale_f16,
    const uint16_t*       __restrict__ attn_gate_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    float*                __restrict__ part_acc,
    float*                __restrict__ part_m,
    float*                __restrict__ part_l,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                max_splits,
    int                                n_q,
    int                                n_kv,
    int                                swa_window,
    float                              scale,
    int                                M,
    int                                kv_cap,
    int                                kv_ring_mask
) {
    static_assert((HD == 64 || HD == 128) && (G % 2) == 0 && G * MT_WG == 16, "Invalid WG2 config");
    constexpr int MT_CTA        = 2 * MT_WG;
    constexpr int kParts        = (HD == 64) ? 16 : 8;
    constexpr int kU2Row        = HD / 4;
    constexpr int kPairs        = G * MT_WG;
    constexpr int kSubMax       = (HD == 64) ? 1 : 0;
    constexpr int kTile         = Q8Kv ? ((HD == 64) ? 64 : 32) : ((HD == 64) ? 32 : 16);
    constexpr int kU4PerTok     = (Q8Kv ? HD : (HD * 2)) / 16;
    constexpr int kStepsPerTile = kTile / kParts;
    constexpr int kStages       = IsSwa ? 3 : 2;
    static_assert(kTile * kU4PerTok == 256, "kTile * kU4PerTok must equal 256 for 512t K/V split");
    static_assert((kTile % kParts) == 0, "kTile must be divisible by kParts");

    __shared__ TreeSmemQ<HD, G, MT_WG, Q8Kv> smem_q[2];
    __shared__ union {
        alignas(16) float s_acc[2][2][kParts][HD]; /* 16,384 B <= sizeof(stage) */
        Wg2KvStage<kTile, kU4PerTok, Q8Kv, kStages> stage;
    } u_smem;
    static_assert(sizeof(smem_q) + sizeof(u_smem) <= 49152, "WG2 SMEM must fit in default 48 KiB");
    __shared__ float    s_m[2][2][kParts];
    __shared__ float    s_l[2][2][kParts];
    __shared__ int      s_lo[MT_CTA];
    __shared__ int      s_hi[MT_CTA];
    __shared__ int      s_act[MT_CTA];
    __shared__ int      s_shift[MT_CTA];
    __shared__ int      s_tend[MT_CTA];
    __shared__ uint32_t s_act_mask_cta;
    __shared__ int      s_cta_scalars[5]; /* [0]=all_same_lo, [1]=lo_min, [2]=sh_end_min, [3]=lo_max, [4]=sh_end_max */

    const int m_cta = static_cast<int>(blockIdx.x) * MT_CTA;
    const int kvh   = static_cast<int>(blockIdx.y);
    const int sid   = static_cast<int>(blockIdx.z);
    if (kvh >= n_kv || sid >= max_splits || m_cta >= M) return;

    const int base_pos = d_meta->base_pos;
    if (base_pos < 0 || base_pos >= max_ctx) return;

    const int tid       = static_cast<int>(threadIdx.x);
    const int wg        = tid >> 8;               /* 0..1 */
    const int tid_wg    = tid & 255;              /* 0..255 */
    const int wid       = tid_wg >> 5;            /* 0..7 inside warp-group */
    const int lid       = tid_wg & 31;            /* 0..31 */
    const int sub       = (HD == 64) ? (lid >> 4) : 0;
    const int lane_grp  = (HD == 64) ? (lid & 15) : lid;
    const int lane_u2   = lane_grp;
    const int part_base = (HD == 64) ? (wid * 2) : wid;
    const int part_id   = part_base + sub;        /* 0..15 (HD=64) or 0..7 (HD=128) */
    const int m_wg      = m_cta + wg * MT_WG;

    if (tid == 0) {
        uint32_t act_mask = 0u;
        int all_same = 1;
        int first_lo = -1;
        int lo_min = INT32_MAX;
        int lo_max = -1;
        int sh_end_min = base_pos;
        int sh_end_max = 0;
        for (int idx = 0; idx < MT_CTA; ++idx) {
            const int m = m_cta + idx;
            s_lo[idx] = 0; s_hi[idx] = 0; s_act[idx] = 0;
            if (m < M) {
                const int depth_m = static_cast<int>(d_meta->depth[m]);
                const int seq_len = base_pos + depth_m + 1;
                const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
                const int span    = seq_len - t_start;
                const int act     = choose_active_splits_exact_tree(span, n_kv);
                s_act[idx] = act;
                if (sid < act) {
                    const int chunk = (span + act - 1) / act;
                    const int lo    = t_start + sid * chunk;
                    const int hi    = min(lo + chunk, seq_len);
                    s_lo[idx] = lo;
                    s_hi[idx] = hi;
                    if (lo < hi) {
                        act_mask |= (1u << idx);
                        if (first_lo < 0) first_lo = lo;
                        else if (lo != first_lo) all_same = 0;
                        if (lo < lo_min) lo_min = lo;
                        if (lo > lo_max) lo_max = lo;
                        const int se = min(hi, base_pos);
                        if (se < sh_end_min) sh_end_min = se;
                        if (se > sh_end_max) sh_end_max = se;
                    }
                }
            }
        }
        const int lo_min_final = (lo_min == INT32_MAX) ? 0 : lo_min;
        for (int idx = 0; idx < MT_CTA; ++idx) {
            if (act_mask & (1u << idx)) {
                s_shift[idx] = s_lo[idx] - lo_min_final;
                s_tend[idx]  = min(s_hi[idx], base_pos);
            } else {
                s_shift[idx] = 0;
                s_tend[idx]  = 0;
            }
        }
        s_act_mask_cta   = act_mask;
        s_cta_scalars[0] = all_same;
        s_cta_scalars[1] = lo_min_final;
        s_cta_scalars[2] = sh_end_min;
        s_cta_scalars[3] = (lo_max < 0) ? 0 : lo_max;
        s_cta_scalars[4] = sh_end_max;
    }
    __syncthreads();

    const uint32_t act_mask_cta   = s_act_mask_cta;
    const bool     all_same_lo    = (s_cta_scalars[0] != 0);
    const int      first_lo       = s_cta_scalars[1];
    const int      shared_end_min = s_cta_scalars[2];
    const int      lo_max_cta     = s_cta_scalars[3];
    const int      shared_end_max = s_cta_scalars[4];

    if (act_mask_cta == 0u) {
        if (tid < MT_CTA * G) {
            const int idx = tid / G;
            const int g   = tid - idx * G;
            const int m   = m_cta + idx;
            if (m < M && sid < s_act[idx]) {
                const int qh = kvh * G + g;
                const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
                part_m[meta_idx] = -FLT_MAX;
                part_l[meta_idx] = 0.0f;
            }
        }
        return;
    }

    /* Cooperative Q load / INT8 quantization per warp-group (identical math to 256t kernel). */
    if constexpr (!Q8Kv) {
        constexpr int q_total = MT_WG * G * HD;
        for (int idx = tid_wg; idx < q_total; idx += 256) {
            const int d   = idx & (HD - 1);
            const int tmp = idx / HD;
            const int g   = tmp & (G - 1);
            const int i   = tmp / G;
            const int m   = m_wg + i;
            float qv = 0.0f;
            if (m < M) {
                const int qh = kvh * G + g;
                qv = ult::bf16_to_f32(__ldg(q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD + d)) * scale;
            }
            smem_q[wg].s_q[i][g][d] = qv;
        }
    } else {
        for (int p = part_id; p < kPairs; p += kParts) {
            const int i = p / G;
            const int g = p - i * G;
            const int m = m_wg + i;
            const uint16_t* qp = (m < M)
                ? (q_bf16 + (static_cast<size_t>(m) * n_q + (kvh * G + g)) * HD)
                : nullptr;
            kv_q8_quantize_q_head_subwarp<HD>(qp, scale, lane_grp, smem_q[wg].s_q_i8[i][g], &smem_q[wg].s_q_sc[i][g]);
        }
    }
    __syncthreads();

    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
    const uint2*    k_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2*    v_u2 = Q8Kv ? nullptr : reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);
    const uint4*    k_u4 = Q8Kv ? reinterpret_cast<const uint4*>(k_cache_q8 + kv_head_base)
                                : reinterpret_cast<const uint4*>(k_cache_f16 + kv_head_base);
    const uint4*    v_u4 = Q8Kv ? reinterpret_cast<const uint4*>(v_cache_q8 + kv_head_base)
                                : reinterpret_cast<const uint4*>(v_cache_f16 + kv_head_base);
    const uint32_t* k_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(k_cache_q8 + kv_head_base) : nullptr;
    const uint32_t* v_u1 = Q8Kv ? reinterpret_cast<const uint32_t*>(v_cache_q8 + kv_head_base) : nullptr;
    const uint16_t* k_sc_head = Q8Kv ? (k_scale_f16 + kv_tok_base) : nullptr;
    const uint16_t* v_sc_head = Q8Kv ? (v_scale_f16 + kv_tok_base) : nullptr;

    float o0[kPairs], o1[kPairs], o2[kPairs], o3[kPairs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        o0[p] = 0.0f; o1[p] = 0.0f; o2[p] = 0.0f; o3[p] = 0.0f;
    }
    float m_own = -FLT_MAX;
    float l_own = 0.0f;

    auto reduce_dot_raw = [&](float v) -> float {
        if constexpr (HD == 128) return ult::warp_reduce_sum(v);
        else return subwarp16_reduce_sum_tree(v);
    };

    auto unpack_kv = [](const uint2& ku, const uint2& vu,
                        float& kx0, float& ky0, float& kx1, float& ky1,
                        float& vx0, float& vy0, float& vx1, float& vy1) {
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
        kx0 = __low2float(kh0); ky0 = __high2float(kh0);
        kx1 = __low2float(kh1); ky1 = __high2float(kh1);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
        vx0 = __low2float(vh0); vy0 = __high2float(vh0);
        vx1 = __low2float(vh1); vy1 = __high2float(vh1);
    };

    auto update_one_pair = [&](int i, int g, bool valid,
                               float kx0, float ky0, float kx1, float ky1,
                               float vx0, float vy0, float vx1, float vy1) {
        if constexpr (!Q8Kv) {
            const int p = i * G + g;
            const float4 qv = reinterpret_cast<const float4*>(smem_q[wg].s_q[i][g])[lane_u2];
            float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
            dot = ult::finite_or_zero(reduce_dot_raw(dot));
            const int src_lane = (HD == 128) ? p : ((sub << 4) | p);
            const float cur_m = __shfl_sync(0xffffffffu, m_own, src_lane);
            if (valid) {
                if (dot > cur_m) {
                    const float a = __expf(cur_m - dot);
                    if (lane_grp == p) { l_own = fmaf(l_own, a, 1.0f); m_own = dot; }
                    o0[p] = fmaf(o0[p], a, vx0);
                    o1[p] = fmaf(o1[p], a, vy0);
                    o2[p] = fmaf(o2[p], a, vx1);
                    o3[p] = fmaf(o3[p], a, vy1);
                } else {
                    const float pr = __expf(dot - cur_m);
                    if (lane_grp == p) l_own += pr;
                    o0[p] = fmaf(pr, vx0, o0[p]);
                    o1[p] = fmaf(pr, vy0, o1[p]);
                    o2[p] = fmaf(pr, vx1, o2[p]);
                    o3[p] = fmaf(pr, vy1, o3[p]);
                }
            }
        }
    };

    auto update_one_pair_q8 = [&](int i, int g, bool valid, uint32_t ku, float k_sc, const float4& vf) {
        if constexpr (Q8Kv) {
            const int p = i * G + g;
            const uint32_t qi = smem_q[wg].s_q_i8[i][g][lane_u2];
            const float q_k_sc = smem_q[wg].s_q_sc[i][g] * k_sc;
            const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(qi), static_cast<int32_t>(ku), 0);
            const int32_t ds = (HD == 128) ? kv_q8_warp_reduce_sum_s32(dp)
                                           : kv_q8_subwarp16_reduce_sum_s32(dp);
            const float dot = ult::finite_or_zero(kv_q8_i32_dot_to_f32(ds) * q_k_sc);
            const int src_lane = (HD == 128) ? p : ((sub << 4) | p);
            const float cur_m = __shfl_sync(0xffffffffu, m_own, src_lane);
            if (valid) {
                if (dot > cur_m) {
                    const float a = kv_q8_fast_ex2(cur_m - dot);
                    if (lane_grp == p) { l_own = fmaf(l_own, a, 1.0f); m_own = dot; }
                    o0[p] = fmaf(o0[p], a, vf.x);
                    o1[p] = fmaf(o1[p], a, vf.y);
                    o2[p] = fmaf(o2[p], a, vf.z);
                    o3[p] = fmaf(o3[p], a, vf.w);
                } else {
                    const float pr = kv_q8_fast_ex2(dot - cur_m);
                    if (lane_grp == p) l_own += pr;
                    o0[p] = fmaf(pr, vf.x, o0[p]);
                    o1[p] = fmaf(pr, vf.y, o1[p]);
                    o2[p] = fmaf(pr, vf.z, o2[p]);
                    o3[p] = fmaf(pr, vf.w, o3[p]);
                }
            }
        }
    };

    const int wg_off = wg * MT_WG;
    const uint32_t wg_act_mask = (act_mask_cta >> wg_off) & ((1u << MT_WG) - 1u);

    auto run_wg_cohort = [&](uint32_t cmask, int t_start_c) {
        if (cmask == 0u) return;
        int c_hi_max = 0;
        int c_sh_min = base_pos;
#pragma unroll
        for (int i = 0; i < MT_WG; ++i) {
            if (cmask & (1u << i)) {
                const int hi_i = s_hi[wg_off + i];
                if (hi_i > c_hi_max) c_hi_max = hi_i;
                const int se = min(hi_i, base_pos);
                if (se < c_sh_min) c_sh_min = se;
            }
        }
        int t_base = t_start_c + part_base;
        /* Wave 52D: kv_ring_mask==0 pointer-increment + .cs streaming loads + unroll 2 (matching stage1 Loop 1A). */
        if (kv_ring_mask == 0) {
            constexpr size_t kStepU2 = static_cast<size_t>(kParts) * kU2Row;
            if constexpr (!Q8Kv) {
                const uint2* kp = k_u2 + static_cast<size_t>(t_base + sub) * kU2Row + lane_u2;
                const uint2* vp = v_u2 + static_cast<size_t>(t_base + sub) * kU2Row + lane_u2;
#pragma unroll 2
                for (; t_base + kSubMax < c_sh_min; t_base += kParts, kp += kStepU2, vp += kStepU2) {
                    float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                    float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    unpack_kv(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#else
                    unpack_kv(__ldg(kp), __ldg(vp), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#endif
#pragma unroll
                    for (int i = 0; i < MT_WG; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair(i, g, true, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        }
                    }
                }
            } else {
                const uint32_t* kp  = k_u1 + static_cast<size_t>(t_base + sub) * kU2Row + lane_u2;
                const uint32_t* vp  = v_u1 + static_cast<size_t>(t_base + sub) * kU2Row + lane_u2;
                const uint16_t* ksp = k_sc_head + (t_base + sub);
                const uint16_t* vsp = v_sc_head + (t_base + sub);
#pragma unroll 2
                for (; t_base + kSubMax < c_sh_min; t_base += kParts, kp += kStepU2, vp += kStepU2, ksp += kParts, vsp += kParts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t ku = ult::ptx::ldg_u32_cs(kp);
                    const uint32_t vu = ult::ptx::ldg_u32_cs(vp);
#else
                    const uint32_t ku = __ldg(kp);
                    const uint32_t vu = __ldg(vp);
#endif
                    const float k_sc = ult::f16_to_f32(__ldg(ksp));
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, __ldg(vsp));
#pragma unroll
                    for (int i = 0; i < MT_WG; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, true, ku, k_sc, vf);
                        }
                    }
                }
            }
        } else {
            for (; t_base + kSubMax < c_sh_min; t_base += kParts) {
                const int t = t_base + sub;
                const int ts = t & kv_ring_mask;
                const size_t u2_off = static_cast<size_t>(ts) * kU2Row + lane_u2;
                if constexpr (!Q8Kv) {
                    float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                    float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    unpack_kv(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#else
                    unpack_kv(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#endif
#pragma unroll
                    for (int i = 0; i < MT_WG; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair(i, g, true, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        }
                    }
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t ku = ult::ptx::ldg_u32_cs(k_u1 + u2_off);
                    const uint32_t vu = ult::ptx::ldg_u32_cs(v_u1 + u2_off);
#else
                    const uint32_t ku = __ldg(k_u1 + u2_off);
                    const uint32_t vu = __ldg(v_u1 + u2_off);
#endif
                    const float k_sc = ult::f16_to_f32(__ldg(k_sc_head + ts));
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, __ldg(v_sc_head + ts));
#pragma unroll
                    for (int i = 0; i < MT_WG; ++i) {
                        if (cmask & (1u << i)) {
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, true, ku, k_sc, vf);
                        }
                    }
                }
            }
        }
        for (; t_base < c_hi_max; t_base += kParts) {
            const int t = t_base + sub;
            const bool t_in_prefix = (t < base_pos);
            uint2 pku = make_uint2(0u, 0u), pvu = make_uint2(0u, 0u);
            uint32_t pk1 = 0u, pv1 = 0u;
            float pk_sc = 0.0f;
            float4 pvf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int pts = 0;
            if (t_in_prefix && t < c_hi_max) {
                pts = kv_ring_mask ? (t & kv_ring_mask) : t;
                const size_t u2_off = static_cast<size_t>(pts) * kU2Row + lane_u2;
                if constexpr (!Q8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    pku = ult::ptx::ldg_u2_cs(k_u2 + u2_off);
                    pvu = ult::ptx::ldg_u2_cs(v_u2 + u2_off);
#else
                    pku = __ldg(k_u2 + u2_off);
                    pvu = __ldg(v_u2 + u2_off);
#endif
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    pk1 = ult::ptx::ldg_u32_cs(k_u1 + u2_off);
                    pv1 = ult::ptx::ldg_u32_cs(v_u1 + u2_off);
#else
                    pk1 = __ldg(k_u1 + u2_off);
                    pv1 = __ldg(v_u1 + u2_off);
#endif
                    const uint16_t pk_sc_u = __ldg(k_sc_head + pts);
                    const uint16_t pv_sc_u = __ldg(v_sc_head + pts);
                    pk_sc = ult::f16_to_f32(pk_sc_u);
                    pvf   = kv_q8_unpack_f4_scaled(pv1, pv_sc_u);
                }
            }
#pragma unroll
            for (int i = 0; i < MT_WG; ++i) {
                if (cmask & (1u << i)) {
                    const bool valid = (t < s_hi[wg_off + i]);
                    if constexpr (!Q8Kv) {
                        uint2 ku = pku, vu = pvu;
                        if (valid && !t_in_prefix) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_wg + i][t - base_pos]);
                            const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                            ku = __ldg(k_u2 + u2_off);
                            vu = __ldg(v_u2 + u2_off);
                        }
                        float kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1;
                        unpack_kv(ku, vu, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#pragma unroll
                        for (int g = 0; g < G; ++g) update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                    } else {
                        uint32_t k1 = pk1;
                        float k_sc  = pk_sc;
                        float4 vf   = pvf;
                        if (valid && !t_in_prefix) {
                            const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_wg + i][t - base_pos]);
                            const int rs_sc = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                            const size_t u2_off = static_cast<size_t>(rs_sc) * kU2Row + lane_u2;
                            k1 = __ldg(k_u1 + u2_off);
                            const uint32_t v1 = __ldg(v_u1 + u2_off);
                            const uint16_t k_sc_u = __ldg(k_sc_head + rs_sc);
                            const uint16_t v_sc_u = __ldg(v_sc_head + rs_sc);
                            k_sc = ult::f16_to_f32(k_sc_u);
                            vf   = kv_q8_unpack_f4_scaled(v1, v_sc_u);
                        }
#pragma unroll
                        for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                    }
                }
            }
        }
    };

    auto run_path_a = [&]() {
        /* Path A: Cooperative cp.async.cg.16_l2_256 KV staging (1x HBM read across BOTH warp-groups!). */
        const int n_tiles = (shared_end_min - first_lo) / kTile;
        const int st_tok  = tid_wg / kU4PerTok;
        const int st_u4   = tid_wg % kU4PerTok;
        const bool is_v   = (wg == 1);
        const uint4* src_kv_base = is_v ? v_u4 : k_u4;
        const uint4* src_kv_p    = src_kv_base + static_cast<size_t>(first_lo + st_tok) * kU4PerTok + st_u4;
        const int    sc_lt       = (tid < kTile) ? tid : (tid - kTile);
        const uint16_t* sc_p     = (Q8Kv && tid < 2 * kTile)
            ? (((tid < kTile) ? k_sc_head : v_sc_head) + first_lo + sc_lt)
            : nullptr;

        auto issue_tile_async = [&](int buf, int t_tile_base) {
            if (kv_ring_mask == 0) {
                wg2_cp_async_16(is_v ? &u_smem.stage.v[buf][st_tok][st_u4] : &u_smem.stage.k[buf][st_tok][st_u4], src_kv_p);
                src_kv_p += 256;
                if constexpr (Q8Kv) {
                    if (tid < kTile) {
                        u_smem.stage.ks[buf][tid] = __ldg(sc_p);
                        sc_p += kTile;
                    } else if (tid < 2 * kTile) {
                        u_smem.stage.vs[buf][sc_lt] = __ldg(sc_p);
                        sc_p += kTile;
                    }
                }
            } else {
                const int t_ld = t_tile_base + st_tok;
                const int ts = t_ld & kv_ring_mask;
                const size_t off = static_cast<size_t>(ts) * kU4PerTok + st_u4;
                if (!is_v) {
                    wg2_cp_async_16(&u_smem.stage.k[buf][st_tok][st_u4], k_u4 + off);
                } else {
                    wg2_cp_async_16(&u_smem.stage.v[buf][st_tok][st_u4], v_u4 + off);
                }
                if constexpr (Q8Kv) {
                    if (tid < kTile) {
                        const int rs = (t_tile_base + tid) & kv_ring_mask;
                        u_smem.stage.ks[buf][tid] = __ldg(k_sc_head + rs);
                    } else if (tid < 2 * kTile) {
                        const int rs = (t_tile_base + sc_lt) & kv_ring_mask;
                        u_smem.stage.vs[buf][sc_lt] = __ldg(v_sc_head + rs);
                    }
                }
            }
            wg2_cp_async_commit();
        };

        issue_tile_async(0, first_lo);
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int cur = (kStages == 2) ? (ti & 1) : (ti % kStages);
            const int nxt = (kStages == 2) ? (cur ^ 1) : ((ti + 1) % kStages);
            if (ti + 1 < n_tiles) {
                issue_tile_async(nxt, first_lo + (ti + 1) * kTile);
                wg2_cp_async_wait<1>();
            } else {
                wg2_cp_async_wait<0>();
            }
            __syncthreads();
            if (wg_act_mask != 0u) {
                /* Wave 51B isolated A/B (11/12 wins, 1.0288x..1.2059x on ctx>=2K & Q8):
                 * s-outer loads/unpacks each KV token once and broadcasts across (i, g),
                 * outperforming Wave 49C's (i, g)-outer loop swap across 11/12 shapes. */
#pragma unroll
                for (int s = 0; s < kStepsPerTile; ++s) {
                    const int loc_t = s * kParts + part_id;
                    if constexpr (!Q8Kv) {
                        const uint2 ku = reinterpret_cast<const uint2*>(u_smem.stage.k[cur][loc_t])[lane_u2];
                        const uint2 vu = reinterpret_cast<const uint2*>(u_smem.stage.v[cur][loc_t])[lane_u2];
                        float kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1;
                        unpack_kv(ku, vu, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
#pragma unroll
                        for (int i = 0; i < MT_WG; ++i) {
                            if (wg_act_mask & (1u << i)) {
#pragma unroll
                                for (int g = 0; g < G; ++g) update_one_pair(i, g, true, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
                        }
                    } else {
                        const uint32_t ku = reinterpret_cast<const uint32_t*>(u_smem.stage.k[cur][loc_t])[lane_u2];
                        const uint32_t vu = reinterpret_cast<const uint32_t*>(u_smem.stage.v[cur][loc_t])[lane_u2];
                        const float k_sc = ult::f16_to_f32(u_smem.stage.ks[cur][loc_t]);
                        const float4 vf  = kv_q8_unpack_f4_scaled(vu, u_smem.stage.vs[cur][loc_t]);
#pragma unroll
                        for (int i = 0; i < MT_WG; ++i) {
                            if (wg_act_mask & (1u << i)) {
#pragma unroll
                                for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, true, ku, k_sc, vf);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        /* Exact continuation from t_cursor = first_lo + n_tiles * kTile (bit-exact tree tail!). */
        run_wg_cohort(wg_act_mask, first_lo + n_tiles * kTile);
    };

    if constexpr (!IsSwa) {
        if (all_same_lo && (shared_end_min - first_lo) >= kTile) {
            run_path_a();
        } else {
            /* Path B: Independent per-warp-group cohort fallback (exact across chunk boundary jumps). */
            uint32_t rem = wg_act_mask;
            while (rem != 0u) {
                const int lead = __ffs(static_cast<int>(rem)) - 1;
                const int lo_c = s_lo[wg_off + lead];
                uint32_t cohort = 0u;
#pragma unroll
                for (int i = 0; i < MT_WG; ++i) {
                    if ((rem & (1u << i)) && s_lo[wg_off + i] == lo_c) cohort |= (1u << i);
                }
                rem &= ~cohort;
                run_wg_cohort(cohort, lo_c);
            }
        }
    } else {
        /* Wave 35: Fast Path A when all SWA windows share the same start (e.g. seq_len <= swa_window),
         * else 3-stage cp.async.cg.16_l2_256 wait<1> Path A2 with SMEM-precomputed s_shift/s_tend. */
        if (all_same_lo && (shared_end_min - first_lo) >= kTile) {
            run_path_a();
        } else if ((lo_max_cta - first_lo) <= (kTile - 1)) {
            const int st_tok = tid_wg / kU4PerTok;
            const int st_u4  = tid_wg % kU4PerTok;
            const bool is_v  = (wg == 1);
            const uint4* src_kv_base = is_v ? v_u4 : k_u4;
            const uint4* src_kv_p    = src_kv_base + static_cast<size_t>(first_lo + st_tok) * kU4PerTok + st_u4;
            const int    sc_lt       = (tid < kTile) ? tid : (tid - kTile);
            const uint16_t* sc_p     = (Q8Kv && tid < 2 * kTile)
                ? (((tid < kTile) ? k_sc_head : v_sc_head) + first_lo + sc_lt)
                : nullptr;

            auto issue_ring_tile = [&](int buf, int t_tile_base) {
                const int t_ld = t_tile_base + st_tok;
                if (kv_ring_mask == 0) {
                    if (t_ld >= 0 && t_ld < shared_end_max) {
                        wg2_cp_async_16(is_v ? &u_smem.stage.v[buf][st_tok][st_u4] : &u_smem.stage.k[buf][st_tok][st_u4], src_kv_p);
                    }
                    src_kv_p += 256;
                    if constexpr (Q8Kv) {
                        if (tid < kTile) {
                            const int t_s = t_tile_base + tid;
                            if (t_s >= 0 && t_s < shared_end_max) {
                                u_smem.stage.ks[buf][tid] = __ldg(sc_p);
                            }
                            sc_p += kTile;
                        } else if (tid < 2 * kTile) {
                            const int t_s = t_tile_base + sc_lt;
                            if (t_s >= 0 && t_s < shared_end_max) {
                                u_smem.stage.vs[buf][sc_lt] = __ldg(sc_p);
                            }
                            sc_p += kTile;
                        }
                    }
                } else {
                    if (t_ld >= 0 && t_ld < shared_end_max) {
                        const int ts = t_ld & kv_ring_mask;
                        const size_t off = static_cast<size_t>(ts) * kU4PerTok + st_u4;
                        if (!is_v) {
                            wg2_cp_async_16(&u_smem.stage.k[buf][st_tok][st_u4], k_u4 + off);
                        } else {
                            wg2_cp_async_16(&u_smem.stage.v[buf][st_tok][st_u4], v_u4 + off);
                        }
                    }
                    if constexpr (Q8Kv) {
                        if (tid < kTile) {
                            const int t_s = t_tile_base + tid;
                            if (t_s >= 0 && t_s < shared_end_max) {
                                u_smem.stage.ks[buf][tid] = __ldg(k_sc_head + (t_s & kv_ring_mask));
                            }
                        } else if (tid < 2 * kTile) {
                            const int t_s = t_tile_base + sc_lt;
                            if (t_s >= 0 && t_s < shared_end_max) {
                                u_smem.stage.vs[buf][sc_lt] = __ldg(v_sc_head + (t_s & kv_ring_mask));
                            }
                        }
                    }
                }
                wg2_cp_async_commit();
            };

            if (shared_end_max > first_lo) {
                issue_ring_tile(0, first_lo);
                if (first_lo + kTile < shared_end_max) {
                    issue_ring_tile(1, first_lo + kTile);
                }
                for (int iter = 0; ; ++iter) {
                    const int block_t = first_lo + iter * kTile;
                    if (block_t >= shared_end_max) break;
                    const int buf0 = iter % 3;
                    const int buf1 = (iter + 1) % 3;
                    const int buf2 = (iter + 2) % 3;
                    if (block_t + 2 * kTile < shared_end_max) {
                        issue_ring_tile(buf2, block_t + 2 * kTile);
                        wg2_cp_async_wait<1>();
                    } else {
                        wg2_cp_async_wait<0>();
                    }
                    __syncthreads();
                    if (wg_act_mask != 0u) {
#pragma unroll
                        for (int s = 0; s < kStepsPerTile; ++s) {
                            const int off = s * kParts + part_id;
#pragma unroll
                            for (int i = 0; i < MT_WG; ++i) {
                                if (wg_act_mask & (1u << i)) {
                                    const int shift_i = s_shift[wg_off + i];
                                    const int t_i     = block_t + shift_i + off;
                                    const int t_end_i = s_tend[wg_off + i];
                                    const bool valid  = (t_i < t_end_i);
                                    const int rel     = shift_i + off;
                                    const int r_buf   = (rel < kTile) ? buf0 : buf1;
                                    const int r_loc   = rel & (kTile - 1);
                                    if constexpr (!Q8Kv) {
                                        float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                                        float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
                                        if (valid) {
                                            const uint2 ku = reinterpret_cast<const uint2*>(u_smem.stage.k[r_buf][r_loc])[lane_u2];
                                            const uint2 vu = reinterpret_cast<const uint2*>(u_smem.stage.v[r_buf][r_loc])[lane_u2];
                                            unpack_kv(ku, vu, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                                        }
#pragma unroll
                                        for (int g = 0; g < G; ++g) update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                                    } else {
                                        uint32_t k1 = 0u;
                                        float k_sc = 0.0f;
                                        float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                        if (valid) {
                                            k1 = reinterpret_cast<const uint32_t*>(u_smem.stage.k[r_buf][r_loc])[lane_u2];
                                            const uint32_t v1 = reinterpret_cast<const uint32_t*>(u_smem.stage.v[r_buf][r_loc])[lane_u2];
                                            k_sc = ult::f16_to_f32(u_smem.stage.ks[r_buf][r_loc]);
                                            vf   = kv_q8_unpack_f4_scaled(v1, u_smem.stage.vs[r_buf][r_loc]);
                                        }
                                        /* Keep update_one_pair_q8 unconditional: subwarp16 shuffle uses 0xffffffffu. */
#pragma unroll
                                        for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            /* Exact tree-tail handoff [base_pos, hi_i) per active node. */
#pragma unroll
            for (int i = 0; i < MT_WG; ++i) {
                if ((wg_act_mask & (1u << i)) && s_hi[wg_off + i] > base_pos) {
                    const int lo_i = s_lo[wg_off + i];
                    const int hi_i = s_hi[wg_off + i];
                    const int ref  = lo_i + part_base + kSubMax;
                    const int kf   = (base_pos > ref) ? ((base_pos - ref + kParts - 1) / kParts) : 0;
                    for (int t_base = lo_i + kf * kParts + part_base; t_base < hi_i; t_base += kParts) {
                        const int t = t_base + sub;
                        const bool valid = (t >= base_pos && t < hi_i);
                        if constexpr (!Q8Kv) {
                            float kx0 = 0.f, ky0 = 0.f, kx1 = 0.f, ky1 = 0.f;
                            float vx0 = 0.f, vy0 = 0.f, vx1 = 0.f, vy1 = 0.f;
                            if (valid) {
                                const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_wg + i][t - base_pos]);
                                const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                                const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                                unpack_kv(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off), kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                            }
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair(i, g, valid, kx0, ky0, kx1, ky1, vx0, vy0, vx1, vy1);
                        } else {
                            uint32_t k1 = 0u, v1 = 0u;
                            uint16_t k_sc_u = 0u, v_sc_u = 0u;
                            if (valid) {
                                const int slot_pos = base_pos + static_cast<int>(d_meta->path_slot[m_wg + i][t - base_pos]);
                                const int rs = kv_ring_mask ? (slot_pos & kv_ring_mask) : slot_pos;
                                const size_t u2_off = static_cast<size_t>(rs) * kU2Row + lane_u2;
                                k1 = __ldg(k_u1 + u2_off);
                                v1 = __ldg(v_u1 + u2_off);
                                k_sc_u = __ldg(k_sc_head + rs);
                                v_sc_u = __ldg(v_sc_head + rs);
                            }
                            const float k_sc = ult::f16_to_f32(k_sc_u);
                            const float4 vf  = kv_q8_unpack_f4_scaled(v1, v_sc_u);
#pragma unroll
                            for (int g = 0; g < G; ++g) update_one_pair_q8(i, g, valid, k1, k_sc, vf);
                        }
                    }
                }
            }
        } else {
            uint32_t rem = wg_act_mask;
            while (rem != 0u) {
                const int lead = __ffs(static_cast<int>(rem)) - 1;
                const int lo_c = s_lo[wg_off + lead];
                uint32_t cohort = 0u;
#pragma unroll
                for (int i = 0; i < MT_WG; ++i) {
                    if ((rem & (1u << i)) && s_lo[wg_off + i] == lo_c) cohort |= (1u << i);
                }
                rem &= ~cohort;
                run_wg_cohort(cohort, lo_c);
            }
        }
    }

    /* Wave 31 (T1): Deadlock-free Parallel 2-Warp-Group Epilogue using u_smem.s_acc[2][2][kParts][HD]
     * (16,384 B <= sizeof(stage); halves barriers 16 -> 8, removes wg_ep loop!). */
    constexpr int kOutWarps = HD >> 5;
#pragma unroll
    for (int i = 0; i < MT_WG; ++i) {
        const int m = m_wg + i;
        const bool in_bounds = (m < M);
        const bool is_act    = in_bounds && ((wg_act_mask & (1u << i)) != 0u);
        if (in_bounds && !is_act && sid < s_act[wg_off + i] && wid == 0 && lid < G) {
            const int qh = kvh * G + lid;
            const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
            part_m[meta_idx] = -FLT_MAX;
            part_l[meta_idx] = 0.0f;
        }
        const bool single_split = is_act && (s_act[wg_off + i] == 1);
#pragma unroll
        for (int g = 0; g < G; g += 2) {
            const int p0 = i * G + g;
            const int p1 = p0 + 1;
            __syncthreads();
            if (is_act) {
                reinterpret_cast<float4*>(u_smem.s_acc[wg][0][part_id])[lane_u2] = make_float4(o0[p0], o1[p0], o2[p0], o3[p0]);
                reinterpret_cast<float4*>(u_smem.s_acc[wg][1][part_id])[lane_u2] = make_float4(o0[p1], o1[p1], o2[p1], o3[p1]);
                if (lane_grp == p0) { s_m[wg][0][part_id] = m_own; s_l[wg][0][part_id] = l_own; }
                if (lane_grp == p1) { s_m[wg][1][part_id] = m_own; s_l[wg][1][part_id] = l_own; }
            }
            __syncthreads();
            if (is_act) {
                const int ep_slot = wid / kOutWarps;
                const int ep_w    = wid - ep_slot * kOutWarps;
                if (ep_slot < 2) {
                    float gm = -FLT_MAX;
#pragma unroll
                    for (int w = 0; w < kParts; ++w) {
                        if (s_l[wg][ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[wg][ep_slot][w]);
                    }
                    float gl = 0.0f, sc[kParts];
#pragma unroll
                    for (int w = 0; w < kParts; ++w) {
                        sc[w] = (s_l[wg][ep_slot][w] > 0.0f)
                            ? (Q8Kv ? kv_q8_fast_ex2(s_m[wg][ep_slot][w] - gm) : __expf(s_m[wg][ep_slot][w] - gm))
                            : 0.0f;
                        gl += s_l[wg][ep_slot][w] * sc[w];
                    }
                    const int qh = kvh * G + g + ep_slot;
                    const int d  = (ep_w << 5) + lid;
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < kParts; ++w) v = fmaf(u_smem.s_acc[wg][ep_slot][w][d], sc[w], v);
                    if (single_split) {
                        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                        float gate = 1.0f;
                        if (attn_gate_bf16 != nullptr) {
                            const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                            gate = 1.0f / (1.0f + __expf(-gv));
#endif
                        }
                        ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid,
                                                       out_q8 + (m * n_q + qh) * kOutWarps + ep_w);
                    } else {
                        const size_t meta_idx = (static_cast<size_t>(m) * n_q + qh) * max_splits + sid;
                        if (ep_w == 0 && lid == 0) {
                            part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                            part_l[meta_idx] = gl;
                        }
                        part_acc[meta_idx * static_cast<size_t>(HD) + d] = v;
                    }
                }
            }
        }
    }
}

template <int HD, int HeadsPerCta = (HD == 64 ? 4 : 2)>
__global__ __launch_bounds__(HeadsPerCta * (HD >> 5) * 32, 4)
void gqa_tree_splitk_stage2_q8_1_kernel(
    const float*          __restrict__ part_acc,
    const float*          __restrict__ part_m,
    const float*          __restrict__ part_l,
    const uint16_t*       __restrict__ attn_gate_bf16,
    BlockQ8_1*            __restrict__ out_q8,
    const DeviceTreeMeta* __restrict__ d_meta,
    int                                max_ctx,
    int                                max_splits,
    int                                n_q,
    int                                n_kv,
    int                                swa_window
) {
    constexpr int n_q8_head = HD >> 5;
    const int m     = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int wid   = tid >> 5;
    const int lid   = tid & 31;
    const int h_loc = wid / n_q8_head;
    const int hw    = wid - h_loc * n_q8_head;
    const int qh    = static_cast<int>(blockIdx.x) * HeadsPerCta + h_loc;

    const int base_pos = d_meta->base_pos;
    if (base_pos < 0 || base_pos >= max_ctx) {
        if (qh < n_q) {
            ult::quant::warp_quantize_q8_1(0.0f, lid, out_q8 + (m * n_q + qh) * n_q8_head + hw);
        }
        return;
    }
    const int depth_m = static_cast<int>(d_meta->depth[m]);
    const int seq_len = base_pos + depth_m + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits_exact_tree(span, n_kv);
    if (active == 1) return; /* Direct-to-Q8_1 already written by Stage 1 fast path! */

    __shared__ float s_sc[HeadsPerCta][kTreeMaxAttnSplits];
    __shared__ float s_l_buf[HeadsPerCta][kTreeMaxAttnSplits];
    __shared__ float s_mult[HeadsPerCta];

    const size_t base = (static_cast<size_t>(m) * n_q + qh) * max_splits;
    if (hw == 0 && qh < n_q) {
        const float ls = (lid < active) ? part_l[base + lid] : 0.0f;
        const float ms = (lid < active) ? part_m[base + lid] : -FLT_MAX;
        if (lid < active) s_l_buf[h_loc][lid] = ls;
        float gm = (ls > 0.0f) ? ms : -FLT_MAX;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        if (lid < active) {
            s_sc[h_loc][lid] = (ls > 0.0f) ? __expf(ms - gm) : 0.0f;
        }
        __syncwarp();
        if (lid == 0) {
            float gl = 0.0f;
            for (int s = 0; s < active; ++s) {
                const float slv = s_l_buf[h_loc][s];
                if (slv > 0.0f) gl += slv * s_sc[h_loc][s];
            }
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float gate = 1.0f;
            if (attn_gate_bf16 != nullptr) {
                const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
            }
            s_mult[h_loc] = inv_l * gate;
        }
    }
    __syncthreads();
    if (qh >= n_q) return;
    const float mult = s_mult[h_loc];

    const int d = (hw << 5) + lid;
    float v = 0.0f;
    for (int s = 0; s < active; ++s) {
        if (s_l_buf[h_loc][s] > 0.0f) {
            v = fmaf(part_acc[(base + s) * static_cast<size_t>(HD) + d], s_sc[h_loc][s], v);
        }
    }
    ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + (m * n_q + qh) * n_q8_head + hw);
}

} /* anonymous namespace */

bool launch_gqa_tree_splitk_f16_q8_1(
    const uint16_t*       q_bf16,
    const uint16_t*       k_cache,
    const uint16_t*       v_cache,
    const uint16_t*       attn_gate_bf16,
    float*                part_acc,
    float*                part_m,
    float*                part_l,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   max_splits,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0 || max_splits < kTreeMaxAttnSplits || !part_acc || !part_m || !part_l) {
        return launch_gqa_tree_f16_q8_1(q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, d_meta,
                                        max_ctx, n_q, n_kv, hd, swa_window, scale, M, s, kv_cap, kv_ring_mask);
    }
    if (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7u) != 0u) return false;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15u) == 0u);
    const int launch_splits = (n_kv == 8) ? 14 : kTreeMaxAttnSplits;
    if (hd == 64 && n_q == 16 && n_kv == 8) {
        if (M <= 4) {
            gqa_tree_splitk_stage1_kernel<64, 2, 4, false><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (M <= 8) {
            gqa_tree_splitk_stage1_kernel<64, 2, 8, false><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (aligned16) {
            if (swa_window > 0) {
                gqa_tree_splitk_stage1_wg2_kernel<64, 2, 8, false, true><<<dim3(1, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            } else {
                gqa_tree_splitk_stage1_wg2_kernel<64, 2, 8, false, false><<<dim3(1, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            }
        } else {
            const int mz = (M + 7) / 8;
            gqa_tree_splitk_stage1_kernel<64, 2, 8, false><<<dim3(mz, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        }
        gqa_tree_splitk_stage2_q8_1_kernel<64, 4><<<dim3((n_q + 3) / 4, M), 256, 0, s>>>(
            part_acc, part_m, part_l, attn_gate_bf16, out_q8, d_meta, max_ctx, max_splits, n_q, n_kv, swa_window);
        return true;
    }
    if (hd == 128 && n_q == 16 && n_kv == 4) {
        if (M <= 4) {
            gqa_tree_splitk_stage1_kernel<128, 4, 4, false><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (aligned16) {
            const int mz = (M + 7) / 8;
            if (swa_window > 0) {
                gqa_tree_splitk_stage1_wg2_kernel<128, 4, 4, false, true><<<dim3(mz, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            } else {
                gqa_tree_splitk_stage1_wg2_kernel<128, 4, 4, false, false><<<dim3(mz, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            }
        } else {
            const int mz = (M + 3) / 4;
            gqa_tree_splitk_stage1_kernel<128, 4, 4, false><<<dim3(mz, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        }
        gqa_tree_splitk_stage2_q8_1_kernel<128, 2><<<dim3((n_q + 1) / 2, M), 256, 0, s>>>(
            part_acc, part_m, part_l, attn_gate_bf16, out_q8, d_meta, max_ctx, max_splits, n_q, n_kv, swa_window);
        return true;
    }
    return launch_gqa_tree_f16_q8_1(q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, d_meta,
                                    max_ctx, n_q, n_kv, hd, swa_window, scale, M, s, kv_cap, kv_ring_mask);
}

bool launch_gqa_tree_splitk_q8_q8_1(
    const uint16_t*       q_bf16,
    const int8_t*         k_cache_q8,
    const int8_t*         v_cache_q8,
    const uint16_t*       k_scale,
    const uint16_t*       v_scale,
    const uint16_t*       attn_gate_bf16,
    float*                part_acc,
    float*                part_m,
    float*                part_l,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   max_splits,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0 || !k_scale || !v_scale ||
        max_splits < kTreeMaxAttnSplits || !part_acc || !part_m || !part_l) {
        return launch_gqa_tree_q8_q8_1(q_bf16, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, d_meta,
                                       max_ctx, n_q, n_kv, hd, swa_window, scale, M, s, kv_cap, kv_ring_mask);
    }
    if (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 3u) != 0u) return false;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 15u) == 0u);
    const int launch_splits = (n_kv == 8) ? 14 : kTreeMaxAttnSplits;
    if (hd == 64 && n_q == 16 && n_kv == 8) {
        if (M <= 4) {
            gqa_tree_splitk_stage1_kernel<64, 2, 4, true><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (M <= 8) {
            gqa_tree_splitk_stage1_kernel<64, 2, 8, true><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (aligned16) {
            if (swa_window > 0) {
                gqa_tree_splitk_stage1_wg2_kernel<64, 2, 8, true, true><<<dim3(1, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            } else {
                gqa_tree_splitk_stage1_wg2_kernel<64, 2, 8, true, false><<<dim3(1, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            }
        } else {
            const int mz = (M + 7) / 8;
            gqa_tree_splitk_stage1_kernel<64, 2, 8, true><<<dim3(mz, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        }
        gqa_tree_splitk_stage2_q8_1_kernel<64, 4><<<dim3((n_q + 3) / 4, M), 256, 0, s>>>(
            part_acc, part_m, part_l, attn_gate_bf16, out_q8, d_meta, max_ctx, max_splits, n_q, n_kv, swa_window);
        return true;
    }
    if (hd == 128 && n_q == 16 && n_kv == 4) {
        if (M <= 4) {
            gqa_tree_splitk_stage1_kernel<128, 4, 4, true><<<dim3(1, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        } else if (aligned16) {
            const int mz = (M + 7) / 8;
            if (swa_window > 0) {
                gqa_tree_splitk_stage1_wg2_kernel<128, 4, 4, true, true><<<dim3(mz, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            } else {
                gqa_tree_splitk_stage1_wg2_kernel<128, 4, 4, true, false><<<dim3(mz, n_kv, launch_splits), 512, 0, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                    max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
            }
        } else {
            const int mz = (M + 3) / 4;
            gqa_tree_splitk_stage1_kernel<128, 4, 4, true><<<dim3(mz, n_kv, launch_splits), 256, 0, s>>>(
                q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, part_acc, part_m, part_l, d_meta,
                max_ctx, max_splits, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        }
        gqa_tree_splitk_stage2_q8_1_kernel<128, 2><<<dim3((n_q + 1) / 2, M), 256, 0, s>>>(
            part_acc, part_m, part_l, attn_gate_bf16, out_q8, d_meta, max_ctx, max_splits, n_q, n_kv, swa_window);
        return true;
    }
    return launch_gqa_tree_q8_q8_1(q_bf16, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, d_meta,
                                   max_ctx, n_q, n_kv, hd, swa_window, scale, M, s, kv_cap, kv_ring_mask);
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
    cudaStream_t          s,
    int                   kv_cap,
    int                   kv_ring_mask
) {
    const int row_elems = n_kv * hd;
    const int gx = (row_elems + 127) / 128;
    commit_tree_kv_kernel<<<gx, 128, 0, s>>>(k_cache, v_cache, d_meta, max_ctx, n_kv, hd, kv_cap, kv_ring_mask);
}

/* 7. Wave 31 (T4): Fused Multi-Layer Commit Kernels — float4/uint4 128-bit vectorized,
 * tail-only ring-buffer ShortConv commit (exact when win_path tail entries are valid),
 * and d=1 KV skip when win_path[0] == 0. */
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
    const int tid_x = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (c == 0 && tid_x == 0 && d_pos != nullptr && accept_k >= 0 && accept_k <= kMaxTreeNodes) {
        *d_pos = base_pos + accept_k;
    }
    if (c >= n_conv || L <= 1 || k_lim <= 0) return;
    const float* bx_in = bx_ptrs[c];
    float*       state = state_ptrs[c];
    if (!bx_in || !state) return;
    const int hist_len = L - 1;
    int d0 = (k_lim > hist_len) ? (k_lim - hist_len) : 0;
    for (int d = d0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node < 0 || node >= kMaxTreeNodes) { d0 = 0; break; }
    }
    const bool use_vec4 = ((H & 3) == 0) &&
                          (((reinterpret_cast<uintptr_t>(bx_in) | reinterpret_cast<uintptr_t>(state)) & 15u) == 0u);
    if (use_vec4) {
        const int h4 = H >> 2;
        if (tid_x >= h4) return;
        const float4* bx4 = reinterpret_cast<const float4*>(bx_in);
        float4*       st4 = reinterpret_cast<float4*>(state);
        int slot = (((base_pos + d0) % hist_len) + hist_len) % hist_len;
        for (int d = d0; d < k_lim; ++d) {
            const int node = d_cmeta->win_path[d];
            if (node >= 0 && node < kMaxTreeNodes) {
                st4[static_cast<size_t>(slot) * static_cast<size_t>(h4) + tid_x] =
                    bx4[static_cast<size_t>(node) * static_cast<size_t>(h4) + tid_x];
            }
            if (++slot == hist_len) slot = 0;
        }
    } else {
        const int slot0 = (((base_pos + d0) % hist_len) + hist_len) % hist_len;
        for (int i = tid_x; i < H; i += static_cast<int>(gridDim.x) * 256) {
            int slot = slot0;
            for (int d = d0; d < k_lim; ++d) {
                const int node = d_cmeta->win_path[d];
                if (node >= 0 && node < kMaxTreeNodes) {
                    state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] =
                        bx_in[static_cast<size_t>(node) * static_cast<size_t>(H) + i];
                }
                if (++slot == hist_len) slot = 0;
            }
        }
    }
}

__global__ __launch_bounds__(32, 1)
void commit_pos_only_kernel(const DeviceCommitMeta* __restrict__ d_cmeta, int32_t* __restrict__ d_pos) {
    if (!d_cmeta) return;
    if (threadIdx.x == 0 && d_pos != nullptr && d_cmeta->accept_k >= 0 && d_cmeta->accept_k <= kMaxTreeNodes) {
        *d_pos = d_cmeta->base_pos + d_cmeta->accept_k;
    }
}

__global__ __launch_bounds__(64, 8)
void commit_tree_kv_all_vec_kernel(
    uint16_t* const*        __restrict__ k_ptrs,
    uint16_t* const*        __restrict__ v_ptrs,
    const int32_t*          __restrict__ n_kv_arr,
    const int32_t*          __restrict__ kv_cap_arr,
    const int32_t*          __restrict__ kv_mask_arr,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int                                  n_attn,
    int                                  max_ctx,
    int                                  hd8
) {
    if (!d_cmeta) return;
    const int a = static_cast<int>(blockIdx.y);
    if (a >= n_attn) return;
    const int n_kv = n_kv_arr[a];
    const int kv_cap = kv_cap_arr ? kv_cap_arr[a] : max_ctx;
    const int kv_mask = kv_mask_arr ? kv_mask_arr[a] : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const int row_u4 = n_kv * hd8;
    const int idx = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (idx >= row_u4) return;
    uint16_t* k_raw = k_ptrs[a];
    uint16_t* v_raw = v_ptrs[a];
    if (!k_raw || !v_raw) return;
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (k_lim <= 0) return;
    const int d0 = (d_cmeta->win_path[0] == 0) ? 1 : 0;
    if (d0 >= k_lim) return;
    uint4* k_u4 = reinterpret_cast<uint4*>(k_raw);
    uint4* v_u4 = reinterpret_cast<uint4*>(v_raw);
    const int kvh  = idx / hd8;
    const int d_in = idx - kvh * hd8;
    const size_t head_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv) * static_cast<size_t>(hd8) + static_cast<size_t>(d_in);
    for (int d = d0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const int dst_slot = kv_mask ? (dst_pos & kv_mask) : dst_pos;
            const int src_slot = kv_mask ? (src_pos & kv_mask) : src_pos;
            const size_t dst_off = head_base + static_cast<size_t>(dst_slot) * static_cast<size_t>(hd8);
            const size_t src_off = head_base + static_cast<size_t>(src_slot) * static_cast<size_t>(hd8);
            k_u4[dst_off] = k_u4[src_off];
            v_u4[dst_off] = v_u4[src_off];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void commit_tree_kv_all_kernel(
    uint16_t* const*        __restrict__ k_ptrs,
    uint16_t* const*        __restrict__ v_ptrs,
    const int32_t*          __restrict__ n_kv_arr,
    const int32_t*          __restrict__ kv_cap_arr,
    const int32_t*          __restrict__ kv_mask_arr,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int                                  n_attn,
    int                                  max_ctx,
    int                                  hd
) {
    if (!d_cmeta) return;
    const int a = static_cast<int>(blockIdx.y);
    if (a >= n_attn) return;
    const int n_kv = n_kv_arr[a];
    const int kv_cap = kv_cap_arr ? kv_cap_arr[a] : max_ctx;
    const int kv_mask = kv_mask_arr ? kv_mask_arr[a] : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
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
    const int d0 = (d_cmeta->win_path[0] == 0) ? 1 : 0;
    const int kvh  = idx / hd;
    const int d_in = idx - kvh * hd;
    const size_t head_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv) * static_cast<size_t>(hd) + static_cast<size_t>(d_in);
    for (int d = d0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const int dst_slot = kv_mask ? (dst_pos & kv_mask) : dst_pos;
            const int src_slot = kv_mask ? (src_pos & kv_mask) : src_pos;
            const size_t dst_off = head_base + static_cast<size_t>(dst_slot) * static_cast<size_t>(hd);
            const size_t src_off = head_base + static_cast<size_t>(src_slot) * static_cast<size_t>(hd);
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
    const int gx = ((H & 3) == 0) ? (((H >> 2) + 255) / 256) : ((H + 255) / 256);
    commit_tree_conv_all_kernel<<<dim3(gx, n_conv), 256, 0, s>>>(
        d_bx_ptrs, d_state_ptrs, d_cmeta, d_pos, n_conv, H, L);
}

__global__ __launch_bounds__(32, 16)
void commit_tree_kv_all_q8_vec_kernel(
    int8_t* const*          __restrict__ k_ptrs,
    int8_t* const*          __restrict__ v_ptrs,
    uint16_t* const*        __restrict__ ks_ptrs,
    uint16_t* const*        __restrict__ vs_ptrs,
    const int32_t*          __restrict__ n_kv_arr,
    const int32_t*          __restrict__ kv_cap_arr,
    const int32_t*          __restrict__ kv_mask_arr,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int                                  n_attn,
    int                                  max_ctx,
    int                                  hd16
) {
    if (!d_cmeta) return;
    const int a = static_cast<int>(blockIdx.y);
    if (a >= n_attn) return;
    const int n_kv = n_kv_arr[a];
    const int kv_cap = kv_cap_arr ? kv_cap_arr[a] : max_ctx;
    const int kv_mask = kv_mask_arr ? kv_mask_arr[a] : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const int row_u4 = n_kv * hd16;
    const int idx = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (idx >= row_u4) return;
    int8_t* k_raw = k_ptrs[a];
    int8_t* v_raw = v_ptrs[a];
    uint16_t* k_scale = ks_ptrs[a];
    uint16_t* v_scale = vs_ptrs[a];
    if (!k_raw || !v_raw || !k_scale || !v_scale) return;
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (k_lim <= 0) return;
    const int d0 = (d_cmeta->win_path[0] == 0) ? 1 : 0;
    if (d0 >= k_lim) return;
    uint4* k_u4 = reinterpret_cast<uint4*>(k_raw);
    uint4* v_u4 = reinterpret_cast<uint4*>(v_raw);
    const int kvh  = idx / hd16;
    const int d_in = idx - kvh * hd16;
    const size_t sc_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t head_base = sc_base * static_cast<size_t>(hd16) + static_cast<size_t>(d_in);
    for (int d = d0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const int dst_slot = kv_mask ? (dst_pos & kv_mask) : dst_pos;
            const int src_slot = kv_mask ? (src_pos & kv_mask) : src_pos;
            const size_t dst_off = head_base + static_cast<size_t>(dst_slot) * static_cast<size_t>(hd16);
            const size_t src_off = head_base + static_cast<size_t>(src_slot) * static_cast<size_t>(hd16);
            k_u4[dst_off] = k_u4[src_off];
            v_u4[dst_off] = v_u4[src_off];
            if (d_in == 0) {
                k_scale[sc_base + static_cast<size_t>(dst_slot)] = k_scale[sc_base + static_cast<size_t>(src_slot)];
                v_scale[sc_base + static_cast<size_t>(dst_slot)] = v_scale[sc_base + static_cast<size_t>(src_slot)];
            }
        }
    }
}

__global__ __launch_bounds__(128, 4)
void commit_tree_kv_all_q8_kernel(
    int8_t* const*          __restrict__ k_ptrs,
    int8_t* const*          __restrict__ v_ptrs,
    uint16_t* const*        __restrict__ ks_ptrs,
    uint16_t* const*        __restrict__ vs_ptrs,
    const int32_t*          __restrict__ n_kv_arr,
    const int32_t*          __restrict__ kv_cap_arr,
    const int32_t*          __restrict__ kv_mask_arr,
    const DeviceCommitMeta* __restrict__ d_cmeta,
    int                                  n_attn,
    int                                  max_ctx,
    int                                  hd
) {
    if (!d_cmeta) return;
    const int a = static_cast<int>(blockIdx.y);
    if (a >= n_attn) return;
    const int n_kv = n_kv_arr[a];
    const int kv_cap = kv_cap_arr ? kv_cap_arr[a] : max_ctx;
    const int kv_mask = kv_mask_arr ? kv_mask_arr[a] : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const int row_elems = n_kv * hd;
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= row_elems) return;
    int8_t* k_cache = k_ptrs[a];
    int8_t* v_cache = v_ptrs[a];
    uint16_t* k_scale = ks_ptrs[a];
    uint16_t* v_scale = vs_ptrs[a];
    if (!k_cache || !v_cache || !k_scale || !v_scale) return;
    const int base_pos = d_cmeta->base_pos;
    const int accept_k = d_cmeta->accept_k;
    const int k_lim    = (accept_k > kMaxTreeNodes) ? kMaxTreeNodes : accept_k;
    if (k_lim <= 0) return;
    const int d0 = (d_cmeta->win_path[0] == 0) ? 1 : 0;
    const int kvh  = idx / hd;
    const int d_in = idx - kvh * hd;
    const size_t sc_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t head_base = sc_base * static_cast<size_t>(hd) + static_cast<size_t>(d_in);
    for (int d = d0; d < k_lim; ++d) {
        const int node = d_cmeta->win_path[d];
        if (node == d || node < 0 || node >= kMaxTreeNodes) continue;
        const int dst_pos = base_pos + d;
        const int src_pos = base_pos + node;
        if (dst_pos >= 0 && dst_pos < max_ctx && src_pos >= 0 && src_pos < max_ctx) {
            const int dst_slot = kv_mask ? (dst_pos & kv_mask) : dst_pos;
            const int src_slot = kv_mask ? (src_pos & kv_mask) : src_pos;
            const size_t dst_off = head_base + static_cast<size_t>(dst_slot) * static_cast<size_t>(hd);
            const size_t src_off = head_base + static_cast<size_t>(src_slot) * static_cast<size_t>(hd);
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
            if (d_in == 0) {
                k_scale[sc_base + static_cast<size_t>(dst_slot)] = k_scale[sc_base + static_cast<size_t>(src_slot)];
                v_scale[sc_base + static_cast<size_t>(dst_slot)] = v_scale[sc_base + static_cast<size_t>(src_slot)];
            }
        }
    }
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
    cudaStream_t            s,
    const int32_t*          d_kv_cap_arr,
    const int32_t*          d_kv_mask_arr
) {
    if (n_attn <= 0 || max_n_kv <= 0 || hd <= 0) return;
    if ((hd & 7) == 0) {
        const int hd8 = hd >> 3;
        const int gx  = (max_n_kv * hd8 + 63) / 64;
        commit_tree_kv_all_vec_kernel<<<dim3(gx, n_attn), 64, 0, s>>>(
            d_k_ptrs, d_v_ptrs, d_n_kv_arr, d_kv_cap_arr, d_kv_mask_arr, d_cmeta, n_attn, max_ctx, hd8);
        return;
    }
    const int gx = (max_n_kv * hd + 127) / 128;
    commit_tree_kv_all_kernel<<<dim3(gx, n_attn), 128, 0, s>>>(
        d_k_ptrs, d_v_ptrs, d_n_kv_arr, d_kv_cap_arr, d_kv_mask_arr, d_cmeta, n_attn, max_ctx, hd);
}

void launch_commit_tree_kv_all_q8(
    int8_t* const*          d_k_ptrs,
    int8_t* const*          d_v_ptrs,
    uint16_t* const*        d_ks_ptrs,
    uint16_t* const*        d_vs_ptrs,
    const int32_t*          d_n_kv_arr,
    const DeviceCommitMeta* d_cmeta,
    int                     n_attn,
    int                     max_ctx,
    int                     max_n_kv,
    int                     hd,
    cudaStream_t            s,
    const int32_t*          d_kv_cap_arr,
    const int32_t*          d_kv_mask_arr
) {
    if (n_attn <= 0 || max_n_kv <= 0 || hd <= 0) return;
    if ((hd & 15) == 0) {
        const int hd16 = hd >> 4;
        const int gx   = (max_n_kv * hd16 + 31) / 32;
        commit_tree_kv_all_q8_vec_kernel<<<dim3(gx, n_attn), 32, 0, s>>>(
            d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_n_kv_arr, d_kv_cap_arr, d_kv_mask_arr, d_cmeta, n_attn, max_ctx, hd16);
        return;
    }
    const int gx = (max_n_kv * hd + 127) / 128;
    commit_tree_kv_all_q8_kernel<<<dim3(gx, n_attn), 128, 0, s>>>(
        d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_n_kv_arr, d_kv_cap_arr, d_kv_mask_arr, d_cmeta, n_attn, max_ctx, hd);
}

} /* namespace ult::runtime::ops */
