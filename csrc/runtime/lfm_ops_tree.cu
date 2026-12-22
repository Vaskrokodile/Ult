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

/* 2. Tree-Masked ShortConv: NEVER mutates conv_state; writes bx_out[m, i] and walks
 * L-1 parent pointers per node m to match exact sequential ring-buffer execution! */
__global__ __launch_bounds__(256, 4)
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
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int hist_len = L - 1;
    const int n_q8     = H >> 5;
    const int base_pos = d_meta->base_pos;
    const float* wc    = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    const size_t sbcx  = static_cast<size_t>(3 * H);

    /* Write bx_out[m, i] to global (L1-resident) to avoid dynamic local-array STACK spill! */
    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] = b_g * x_v;
    }

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        float acc = bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] * wc[hist_len];
        if (hist_len > 0) {
            int p = static_cast<int>(d_meta->parent[m]);
            int pre_back = 1;
            /* Walk backwards newest -> oldest (k = hist_len - 1 down to 0). */
            for (int k = hist_len - 1; k >= 0; --k) {
                float tap = 0.0f;
                if (p >= 0 && p < M) {
                    tap = bx_out[static_cast<size_t>(p) * static_cast<size_t>(H) + i];
                    p = static_cast<int>(d_meta->parent[p]);
                } else {
                    const int t_pos = base_pos - pre_back;
                    if (t_pos >= 0) {
                        const int slot = ((t_pos % hist_len) + hist_len) % hist_len;
                        tap = state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i];
                    }
                    ++pre_back;
                }
                acc = fmaf(tap, wc[k], acc);
            }
        }
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3. Depth-Indexed QK RMSNorm + NEOX RoPE LUT + Tentative KV Write at slot (base_pos + m). */
__global__ __launch_bounds__(32, 16)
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

    const int h    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;
    const float2* cs_row = rope_lut + static_cast<size_t>(rope_pos) * static_cast<size_t>(half);

    if (h < n_q) {
        uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * head_dim;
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
            const float2 cs = __ldg(cs_row + i);
            qh[i]        = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
            qh[i + half] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
        }
    } else {
        const int kv = h - n_q;
        if (kv >= n_kv) return;
        const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        uint16_t* kd = k_cache_f16 + (static_cast<size_t>(kv) * max_ctx + slot_pos) * head_dim;
        uint16_t* vd = v_cache_f16 + (static_cast<size_t>(kv) * max_ctx + slot_pos) * head_dim;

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
            const float2 cs = __ldg(cs_row + i);
            kd[i]        = ult::f32_to_f16(fmaf(x0, cs.x, -x1 * cs.y));
            kd[i + half] = ult::f32_to_f16(fmaf(x0, cs.y,  x1 * cs.x));
            vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(vh[i]));
            vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(vh[i + half]));
        }
    }
}

/* 4. Tree-Masked Causal GQA FP16 Attention over head-major KV cache:
 *    - FP32 online-softmax split-K (<= 8 splits inside 1 CTA) with half2 lane mapping
 *    - Exact path_slot[m][t - base_pos] mapping for tree ancestor tokens
 *    - Numerically close (~1e-6 FP32 rounding) to Wave 2A gqa_splitk_f16_shared_stage1_kernel
 *      (not warp-reduction bit-identical when span > 64; tree parity verified end-to-end). */
__device__ __forceinline__ int choose_active_splits_tree(int span) {
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    return 8;
}

template <int HD>
__global__ __launch_bounds__(128, 4)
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
    constexpr int kH2  = HD / 2;
    constexpr int kVec = kH2 / 32;

    __shared__ float s_acc[4][HD];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_sacc[8][HD];
    __shared__ float s_sm[8];
    __shared__ float s_sl[8];

    const int qh = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (qh >= n_q || m >= M || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return;

    const int base_pos = d_meta->base_pos;
    if (base_pos < 0 || base_pos + M > max_ctx) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int kvh = qh / (n_q / n_kv);
    const int depth_m = static_cast<int>(d_meta->depth[m]);
    const int seq_len = base_pos + depth_m + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits_tree(span);
    const int chunk   = (span + active - 1) / active;

    const int d_base = lid * 2;
    const uint16_t* qp = q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD;
    const float q0x = ult::bf16_to_f32(__ldg(qp + d_base + 0)) * scale;
    const float q0y = ult::bf16_to_f32(__ldg(qp + d_base + 1)) * scale;
    float q1x = 0.0f, q1y = 0.0f;
    if constexpr (kVec == 2) {
        q1x = ult::bf16_to_f32(__ldg(qp + 64 + d_base + 0)) * scale;
        q1y = ult::bf16_to_f32(__ldg(qp + 64 + d_base + 1)) * scale;
    }

    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache_f16);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache_f16);
    const size_t kv_h2_head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(kH2);

    for (int sid = 0; sid < active; ++sid) {
        const int lo = t_start + sid * chunk;
        const int hi = min(lo + chunk, seq_len);
        if (lo >= hi) {
            if (tid == 0) { s_sm[sid] = -FLT_MAX; s_sl[sid] = 0.0f; }
            __syncthreads();
            continue;
        }
        float m_val = -FLT_MAX;
        float l_val = 0.0f;
        float o0x = 0.0f, o0y = 0.0f, o1x = 0.0f, o1y = 0.0f;
        for (int t = lo + wid; t < hi; t += 4) {
            const int slot_pos = (t < base_pos)
                ? t
                : (base_pos + static_cast<int>(d_meta->path_slot[m][t - base_pos]));
            const size_t off = kv_h2_head_base + static_cast<size_t>(slot_pos) * static_cast<size_t>(kH2);
            const __half2 kh0 = __ldg(k_h2 + off + lid);
            float dot = fmaf(q0x, __low2float(kh0), q0y * __high2float(kh0));
            if constexpr (kVec == 2) {
                const __half2 kh1 = __ldg(k_h2 + off + 32 + lid);
                dot = fmaf(q1x, __low2float(kh1), fmaf(q1y, __high2float(kh1), dot));
            }
            dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));

            const float m_new = fmaxf(m_val, dot);
            const float alpha = __expf(m_val - m_new);
            const float p     = __expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            m_val = m_new;

            const __half2 vh0 = __ldg(v_h2 + off + lid);
            o0x = fmaf(o0x, alpha, p * __low2float(vh0));
            o0y = fmaf(o0y, alpha, p * __high2float(vh0));
            if constexpr (kVec == 2) {
                const __half2 vh1 = __ldg(v_h2 + off + 32 + lid);
                o1x = fmaf(o1x, alpha, p * __low2float(vh1));
                o1y = fmaf(o1y, alpha, p * __high2float(vh1));
            }
        }
        s_acc[wid][d_base + 0] = o0x;
        s_acc[wid][d_base + 1] = o0y;
        if constexpr (kVec == 2) {
            s_acc[wid][64 + d_base + 0] = o1x;
            s_acc[wid][64 + d_base + 1] = o1y;
        }
        if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
        __syncthreads();
        if (wid == 0) {
            float gm = s_m[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.0f;
            float sc[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
                gl += s_l[w] * sc[w];
            }
            if (lid == 0) { s_sm[sid] = gm; s_sl[sid] = gl; }
            for (int d = lid; d < HD; d += 32) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                s_sacc[sid][d] = v;
            }
        }
        __syncthreads();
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
            const float sc = (ls > 0.0f) ? __expf(s_sm[s] - gm) : 0.0f;
            gl += ls * sc;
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
    const int gx = (H + 255) / 256;
    shortconv_tree_q8_1_kernel<<<gx, 256, 0, s>>>(bcx, w_conv, state, bx_out, out_q8, d_meta, H, L, M);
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
    qk_norm_rope_tree_kv_kernel<<<dim3(n_q + n_kv, M), 32, 0, s>>>(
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
    if (hd == 64) {
        gqa_tree_f16_q8_1_kernel<64><<<dim3(n_q, M), 128, 0, s>>>(
            q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, d_meta, max_ctx, n_q, n_kv, swa_window, scale, M);
        return true;
    } else if (hd == 128) {
        gqa_tree_f16_q8_1_kernel<128><<<dim3(n_q, M), 128, 0, s>>>(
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

} /* namespace ult::runtime::ops */
