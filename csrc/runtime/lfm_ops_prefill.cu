#include "ult/runtime/lfm_ops_prefill.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/quant/q8_1.cuh"

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace ult::runtime::ops {

namespace {

/* 1. Fused SiLU(gate) * up -> BF16 round (exact parity) -> Direct BlockQ8_1.
 * Grid: ((I / 32 + 7) / 8, M), Block: 256 (8 warps = 8 BlockQ8_1 per CTA). */
__global__ __launch_bounds__(256, 4)
void silu_mul_q8_1_batch_kernel(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          M,
    int                          I
) {
    const int m   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n_q8 = I >> 5;
    if (m >= M || blk >= n_q8) return;

    const int64_t idx = static_cast<int64_t>(m) * I + (blk << 5) + lid;
    const float g = ult::finite_or_zero(ult::bf16_to_f32(__ldg(gate_bf16 + idx)));
    const float u = ult::finite_or_zero(ult::bf16_to_f32(__ldg(up_bf16 + idx)));
    /* Round through BF16 to keep parity with legacy SwiGLU->BF16->Q8_1 path. */
    const float y = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u));
    ult::quant::warp_quantize_q8_1(y, lid, out_q8 + static_cast<int64_t>(m) * n_q8 + blk);
}

/* 2. Register-Resident Chunked ShortConv (M <= 64, L <= 8).
 * Loads (L-1) ring slots into registers ONCE, executes all M steps purely in registers,
 * quantizes each step via warp_quantize_q8_1, and commits final state ONCE. */
template <int HistLen>
__global__ __launch_bounds__(256, 4)
void shortconv_gated_q8_1_ring_chunk_fixed_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv,
    float*          __restrict__ state,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          H,
    int                          M
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int i   = (blk << 5) + lid;
    if (H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int n_q8 = H >> 5;
    constexpr int L = HistLen + 1;
    const float* wc_ptr = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    float wc[L];
#pragma unroll
    for (int k = 0; k < L; ++k) wc[k] = __ldg(wc_ptr + k);

    /* Load ring buffer into chronological registers r[0..HistLen-1] (oldest -> newest). */
    float r[HistLen > 0 ? HistLen : 1];
    if constexpr (HistLen > 0) {
        const int cur0 = ((base_pos % HistLen) + HistLen) % HistLen;
#pragma unroll
        for (int k = 0; k < HistLen; ++k) {
            const int slot = (cur0 + k) % HistLen;
            r[k] = state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i];
        }
    }

    const size_t stride_bcx = static_cast<size_t>(3 * H);
    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * stride_bcx;
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        const float bx  = b_g * x_v;

        float acc = 0.0f;
        if constexpr (HistLen > 0) {
#pragma unroll
            for (int k = 0; k < HistLen; ++k) {
                acc = fmaf(r[k], wc[k], acc);
            }
            acc = fmaf(bx, wc[HistLen], acc);
#pragma unroll
            for (int k = 0; k < HistLen - 1; ++k) {
                r[k] = r[k + 1];
            }
            r[HistLen - 1] = bx;
        } else {
            acc = bx * wc[0];
        }
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }

    /* Write chronological r[0..HistLen-1] back to ring buffer slots matching pos = base_pos + M. */
    if constexpr (HistLen > 0) {
        const int cur_end = (((base_pos + M) % HistLen) + HistLen) % HistLen;
#pragma unroll
        for (int k = 0; k < HistLen; ++k) {
            const int slot = (cur_end + k) % HistLen;
            state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] = r[k];
        }
    }
}

/* Generic fallback for L > 5 or odd L (keeps STACK:0 via HBM ring buffer). */
__global__ __launch_bounds__(256, 4)
void shortconv_gated_q8_1_ring_chunk_generic_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv,
    float*          __restrict__ state,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          H,
    int                          L,
    int                          M
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int hist_len = L - 1;
    const int n_q8     = H >> 5;
    const float* wc    = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    const size_t sbcx  = static_cast<size_t>(3 * H);

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * sbcx;
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        const float bx  = b_g * x_v;

        float acc = 0.0f;
        if (hist_len > 0) {
            const int cur_slot = (((base_pos + m) % hist_len) + hist_len) % hist_len;
            for (int k = 0; k < hist_len; ++k) {
                const int slot = (cur_slot + k) % hist_len;
                acc = fmaf(state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i], wc[k], acc);
            }
            acc = fmaf(bx, wc[hist_len], acc);
            state[static_cast<size_t>(cur_slot) * static_cast<size_t>(H) + i] = bx;
        } else {
            acc = bx * wc[0];
        }
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3. Tiled Flash-Style Causal GQA Prefill with SMEM K/V reuse across Bq=8 query tokens!
 * Grid: (n_q, (M + 7) / 8), Block: 256 (8 warps = 8 query tokens per CTA).
 * Tile Bkv = 32 keys/values staged cooperatively in FP16 SMEM (16 KiB max for hd=128).
 * Vectorized half2 dot products and online softmax; fuses attn_gate + BlockQ8_1 epilogue. */
template <int HD>
__global__ __launch_bounds__(256, 3)
void gqa_prefill_flash_f16_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        scale,
    int                          M
) {
    static_assert(HD == 64 || HD == 128, "Flash prefill GQA supports HD in {64, 128}");
    constexpr int kBq  = 8;
    constexpr int kBkv = 32;
    constexpr int kH2  = HD / 2; /* 32 for HD=64, 64 for HD=128 */
    constexpr int kVecPerLane = kH2 / 32; /* 1 for HD=64, 2 for HD=128 */

    __shared__ alignas(16) __half2 s_k[kBkv][kH2];
    __shared__ alignas(16) __half2 s_v[kBkv][kH2];
    __shared__ float               s_o[kBq][HD];

    const int qh  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int m_lo = static_cast<int>(blockIdx.y) * kBq;
    const int m    = m_lo + wid;
    const int m_hi = min(m_lo + kBq - 1, M - 1);
    if (qh >= n_q || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return;

    const int kvh = qh / (n_q / n_kv);
    const size_t kv_row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(HD);

    const int seq_len_hi = base_pos + m_hi + 1;
    const int seq_len_lo = base_pos + m_lo + 1;
    const int t_min_cta  = (swa_window > 0 && seq_len_lo > swa_window) ? (seq_len_lo - swa_window) : 0;

    const int active_m = (m < M);
    const int seq_len_m = active_m ? (base_pos + m + 1) : 0;
    const int t_start_m = (active_m && swa_window > 0 && seq_len_m > swa_window) ? (seq_len_m - swa_window) : 0;

    float q0x = 0.0f, q0y = 0.0f, q1x = 0.0f, q1y = 0.0f;
    if (active_m) {
        const uint16_t* qp = q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD;
        q0x = ult::bf16_to_f32(__ldg(qp + lid * 2 + 0)) * scale;
        q0y = ult::bf16_to_f32(__ldg(qp + lid * 2 + 1)) * scale;
        if constexpr (kVecPerLane == 2) {
            q1x = ult::bf16_to_f32(__ldg(qp + 64 + lid * 2 + 0)) * scale;
            q1y = ult::bf16_to_f32(__ldg(qp + 64 + lid * 2 + 1)) * scale;
        }
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o1x = 0.0f, o1y = 0.0f;

    const __half2* k_base_h2 = reinterpret_cast<const __half2*>(k_cache_f16);
    const __half2* v_base_h2 = reinterpret_cast<const __half2*>(v_cache_f16);
    const size_t kv_h2_stride = kv_row_stride >> 1;

    constexpr int kStageTotal = kBkv * kH2;
    for (int t0 = t_min_cta; t0 < seq_len_hi; t0 += kBkv) {
        const int tile_len = min(kBkv, seq_len_hi - t0);
        for (int idx = tid; idx < kStageTotal; idx += 256) {
            const int tk = idx / kH2;
            const int d2 = idx - tk * kH2;
            if (tk < tile_len) {
                const size_t off = static_cast<size_t>(t0 + tk) * kv_h2_stride + static_cast<size_t>(kvh) * kH2 + d2;
                s_k[tk][d2] = __ldg(k_base_h2 + off);
                s_v[tk][d2] = __ldg(v_base_h2 + off);
            }
        }
        __syncthreads();

        if (active_m) {
            const int k_lo = (t0 < t_start_m) ? (t_start_m - t0) : 0;
            const int k_hi = min(tile_len, seq_len_m - t0);
            for (int tk = k_lo; tk < k_hi; ++tk) {
                const __half2 kh0 = s_k[tk][lid];
                float dot = fmaf(q0x, __low2float(kh0), q0y * __high2float(kh0));
                if constexpr (kVecPerLane == 2) {
                    const __half2 kh1 = s_k[tk][lid + 32];
                    dot = fmaf(q1x, __low2float(kh1), fmaf(q1y, __high2float(kh1), dot));
                }
                dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));

                const float m_new = fmaxf(m_val, dot);
                const float alpha = __expf(m_val - m_new);
                const float p     = __expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                m_val = m_new;

                const __half2 vh0 = s_v[tk][lid];
                o0x = fmaf(o0x, alpha, p * __low2float(vh0));
                o0y = fmaf(o0y, alpha, p * __high2float(vh0));
                if constexpr (kVecPerLane == 2) {
                    const __half2 vh1 = s_v[tk][lid + 32];
                    o1x = fmaf(o1x, alpha, p * __low2float(vh1));
                    o1y = fmaf(o1y, alpha, p * __high2float(vh1));
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float gate = 1.0f;
        if (attn_gate_bf16 != nullptr) {
            const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
            gate = 1.0f / (1.0f + __expf(-gv));
        }
        const float mult = inv_l * gate;
        s_o[wid][lid * 2 + 0] = o0x * mult;
        s_o[wid][lid * 2 + 1] = o0y * mult;
        if constexpr (kVecPerLane == 2) {
            s_o[wid][64 + lid * 2 + 0] = o1x * mult;
            s_o[wid][64 + lid * 2 + 1] = o1y * mult;
        }
        __syncwarp();
        constexpr int n_q8_head = HD >> 5;
        const size_t q8_base = (static_cast<size_t>(m) * static_cast<size_t>(n_q) + static_cast<size_t>(qh)) * static_cast<size_t>(n_q8_head);
#pragma unroll
        for (int sb = 0; sb < n_q8_head; ++sb) {
            ult::quant::warp_quantize_q8_1(s_o[wid][sb * 32 + lid], lid, out_q8 + q8_base + sb);
        }
    }
}

} /* namespace */

void launch_silu_mul_q8_1_batch(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    BlockQ8_1*      out_q8,
    int             M,
    int             I,
    cudaStream_t    s
) {
    if (M <= 0 || I <= 0 || (I & 31) != 0) return;
    const int n_q8 = I >> 5;
    const int gx = (n_q8 + 7) / 8;
    silu_mul_q8_1_batch_kernel<<<dim3(gx, M), 256, 0, s>>>(gate_bf16, up_bf16, out_q8, M, I);
}

void launch_shortconv_gated_q8_1_ring_chunk(
    const uint16_t* bcx,
    const float*    w_conv,
    float*          state,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             H,
    int             L,
    int             M,
    cudaStream_t    s
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0 || L <= 0) return;
    const int gx = (H + 255) / 256;
    switch (L) {
        case 1:
            shortconv_gated_q8_1_ring_chunk_fixed_kernel<0><<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M);
            break;
        case 2:
            shortconv_gated_q8_1_ring_chunk_fixed_kernel<1><<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M);
            break;
        case 3:
            shortconv_gated_q8_1_ring_chunk_fixed_kernel<2><<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M);
            break;
        case 4:
            shortconv_gated_q8_1_ring_chunk_fixed_kernel<3><<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M);
            break;
        default:
            shortconv_gated_q8_1_ring_chunk_generic_kernel<<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, L, M);
            break;
    }
}

bool launch_gqa_prefill_flash_f16_q8_1(
    const uint16_t* q_bf16,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const uint16_t* attn_gate_bf16,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             n_q,
    int             n_kv,
    int             hd,
    int             swa_window,
    float           scale,
    int             M,
    cudaStream_t    s
) {
    if (M <= 0 || n_q <= 0 || n_kv <= 0) return false;
    const int gy = (M + 7) / 8;
    if (hd == 64) {
        gqa_prefill_flash_f16_q8_1_kernel<64><<<dim3(n_q, gy), 256, 0, s>>>(
            q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, n_q, n_kv, swa_window, scale, M);
        return true;
    } else if (hd == 128) {
        gqa_prefill_flash_f16_q8_1_kernel<128><<<dim3(n_q, gy), 256, 0, s>>>(
            q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, n_q, n_kv, swa_window, scale, M);
        return true;
    }
    return false;
}

} /* namespace ult::runtime::ops */
