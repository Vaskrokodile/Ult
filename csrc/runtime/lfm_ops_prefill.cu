#include "ult/runtime/lfm_ops_prefill.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/runtime/kv_q8_helpers.cuh"

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace ult::runtime::ops {

namespace {

/* 1. Fused SiLU(gate) * up -> BF16 round (exact parity) -> Direct BlockQ8_1. */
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
    const float y = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u));
    ult::quant::warp_quantize_q8_1(y, lid, out_q8 + static_cast<int64_t>(m) * n_q8 + blk);
}

/* 2. Register-Resident FIR Sub-Chunked ShortConv V2 (L in [1..8], blockDim=64, Bm=64).
 * Grid: (H / 64, ceilDiv(M, 64)) -> 64 CTAs on LFM2, 128 CTAs on LFM3 (vs 4/8 before!).
 * Because ShortConv is an FIR filter, sub-chunks by > 0 seed r[0..HistLen-1] directly
 * from read-only bcx[m0 - HistLen + k] with ZERO inter-CTA sync.
 * To prevent a WAR data race between by == 0 (reading initial state[]) and by == gridDim.y - 1
 * (writing final state[]), state[] is written in-kernel ONLY when gridDim.y == 1;
 * when gridDim.y > 1 (M > 64 >= HistLen), launch_shortconv_gated_q8_1_ring_chunk launches
 * shortconv_commit_state_from_bcx_kernel strictly after this kernel completes. */
template <int HistLen>
__global__ __launch_bounds__(64, 8)
void shortconv_gated_q8_1_ring_chunk_fixed_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv,
    const float*    __restrict__ state_in,
    float*          __restrict__ state_out,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          H,
    int                          M
) {
    constexpr int kBm = 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5; /* 0..1 */
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 2 + wid;
    const int i   = (blk << 5) + lid;
    if (H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int by = static_cast<int>(blockIdx.y);
    const int m0 = by * kBm;
    const int m1 = min(m0 + kBm, M);
    if (m0 >= m1) return;

    const int n_q8 = H >> 5;
    constexpr int L = HistLen + 1;
    const float* wc_ptr = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    float wc[L];
#pragma unroll
    for (int k = 0; k < L; ++k) wc[k] = __ldg(wc_ptr + k);

    const size_t stride_bcx = static_cast<size_t>(3 * H);
    float r[HistLen > 0 ? HistLen : 1];
    if constexpr (HistLen > 0) {
        const int cur0 = (((base_pos + m0) % HistLen) + HistLen) % HistLen;
#pragma unroll
        for (int k = 0; k < HistLen; ++k) {
            const int src_m = m0 - HistLen + k;
            if (by > 0 && src_m >= 0) {
                const uint16_t* bcx_s = bcx + static_cast<size_t>(src_m) * stride_bcx;
                const float bg = ult::bf16_to_f32(__ldg(bcx_s + i));
                const float xv = ult::bf16_to_f32(__ldg(bcx_s + 2 * H + i));
                r[k] = bg * xv;
            } else {
                const int slot = (cur0 + k) % HistLen;
                r[k] = state_in[static_cast<size_t>(slot) * static_cast<size_t>(H) + i];
            }
        }
    }

    for (int m = m0; m < m1; ++m) {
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
        ult::quant::warp_quantize_q8_1_prefill(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }

    if constexpr (HistLen > 0) {
        if ((gridDim.y == 1u && by == 0) || (state_out != state_in && by == static_cast<int>(gridDim.y) - 1)) {
            const int cur_end = (((base_pos + M) % HistLen) + HistLen) % HistLen;
#pragma unroll
            for (int k = 0; k < HistLen; ++k) {
                const int slot = (cur_end + k) % HistLen;
                state_out[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] = r[k];
            }
        }
    }
}

/* Race-free post-chunk ring-buffer state commit when gridDim.y > 1 (guarantees M > 64 >= HistLen). */
__global__ __launch_bounds__(256, 4)
void shortconv_commit_state_from_bcx_kernel(
    const uint16_t* __restrict__ bcx,
    float*          __restrict__ state,
    int                          base_pos,
    int                          H,
    int                          HistLen,
    int                          M
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= H) return;
    const size_t stride_bcx = static_cast<size_t>(3 * H);
    const int cur_end = (((base_pos + M) % HistLen) + HistLen) % HistLen;
    for (int k = 0; k < HistLen; ++k) {
        const int src_m = M - HistLen + k;
        const uint16_t* bcx_s = bcx + static_cast<size_t>(src_m) * stride_bcx;
        const float bg = ult::bf16_to_f32(__ldg(bcx_s + i));
        const float xv = ult::bf16_to_f32(__ldg(bcx_s + 2 * H + i));
        const int slot = (cur_end + k) % HistLen;
        state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] = bg * xv;
    }
}

/* Wave 31 (P5): Single-launch vec4 ShortConv prefill with disjoint (state_in, state_out) ping-pong.
 * 1 warp (32t) = 128 channels = 4 BlockQ8_1s (sub = lid >> 3, lane8 = lid & 7).
 * Uses uint2 (BF16x4 LDG.64) for bcx, float4 (LDG/STG.128) for state, and converged full-mask
 * subwarp8_quantize_q8_1_vec4_prefill (STG.32, ZERO masked redux.sync!). */
template <int HistLen, int kBm>
__global__ __launch_bounds__(32, 16)
void shortconv_gated_q8_1_ring_chunk_vec4_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv,
    const float*    __restrict__ state_in,
    float*          __restrict__ state_out,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          H,
    int                          M
) {
    static_assert(HistLen > 0 && HistLen <= 7, "vec4 ShortConv supports HistLen in [1..7]");
    const int lid   = static_cast<int>(threadIdx.x);
    const int sub   = lid >> 3; /* 0..3 (which BlockQ8_1 inside the 128-ch warp) */
    const int lane8 = lid & 7;  /* 0..7 (4 elements per lane -> 32 elems/block) */
    const int blk   = static_cast<int>(blockIdx.x) * 4 + sub;
    const int i0    = (blk << 5) + (lane8 << 2);
    if (i0 >= H) return;

    const int by = static_cast<int>(blockIdx.y);
    const int m0 = by * kBm;
    const int m1 = min(m0 + kBm, M);
    if (m0 >= m1) return;

    const int n_q8 = H >> 5;
    constexpr int L = HistLen + 1;
    float wc[4][L];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float* wp = w_conv + static_cast<size_t>(i0 + c) * static_cast<size_t>(L);
#pragma unroll
        for (int k = 0; k < L; ++k) {
            wc[c][k] = __ldg(wp + k);
        }
    }

    auto unpack_bf16x4 = [](uint2 u, float (&out)[4]) {
        out[0] = ult::bf16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
        out[1] = ult::bf16_to_f32(static_cast<uint16_t>(u.x >> 16));
        out[2] = ult::bf16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
        out[3] = ult::bf16_to_f32(static_cast<uint16_t>(u.y >> 16));
    };

    const size_t stride_bcx = static_cast<size_t>(3 * H);
    float r[4][HistLen];
    const int cur0 = (((base_pos + m0) % HistLen) + HistLen) % HistLen;
#pragma unroll
    for (int k = 0; k < HistLen; ++k) {
        const int src_m = m0 - HistLen + k;
        if (by > 0 && src_m >= 0) {
            const uint16_t* bs = bcx + static_cast<size_t>(src_m) * stride_bcx;
            float bg[4], xv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            unpack_bf16x4(ult::ptx::ldg_u2_cs(reinterpret_cast<const uint2*>(bs + i0)), bg);
            unpack_bf16x4(ult::ptx::ldg_u2_cs(reinterpret_cast<const uint2*>(bs + 2 * H + i0)), xv);
#else
            unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(bs + i0)), bg);
            unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(bs + 2 * H + i0)), xv);
#endif
#pragma unroll
            for (int c = 0; c < 4; ++c) r[c][k] = bg[c] * xv[c];
        } else {
            const int slot = (cur0 + k) % HistLen;
            const float4 stv = *reinterpret_cast<const float4*>(state_in + static_cast<size_t>(slot) * static_cast<size_t>(H) + i0);
            r[0][k] = stv.x; r[1][k] = stv.y; r[2][k] = stv.z; r[3][k] = stv.w;
        }
    }

    const uint16_t* bm = bcx + static_cast<size_t>(m0) * stride_bcx;
    BlockQ8_1* out_p   = out_q8 + static_cast<size_t>(m0) * n_q8 + blk;
    for (int m = m0; m < m1; ++m, bm += stride_bcx, out_p += n_q8) {
        float bg[4], cg[4], xv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        unpack_bf16x4(ult::ptx::ldg_u2_cs(reinterpret_cast<const uint2*>(bm + i0)), bg);
        unpack_bf16x4(ult::ptx::ldg_u2_cs(reinterpret_cast<const uint2*>(bm + H + i0)), cg);
        unpack_bf16x4(ult::ptx::ldg_u2_cs(reinterpret_cast<const uint2*>(bm + 2 * H + i0)), xv);
#else
        unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(bm + i0)), bg);
        unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(bm + H + i0)), cg);
        unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(bm + 2 * H + i0)), xv);
#endif
        float y[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float bx = bg[c] * xv[c];
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < HistLen; ++k) {
                acc = fmaf(r[c][k], wc[c][k], acc);
            }
            acc = fmaf(bx, wc[c][HistLen], acc);
#pragma unroll
            for (int k = 0; k < HistLen - 1; ++k) {
                r[c][k] = r[c][k + 1];
            }
            r[c][HistLen - 1] = bx;
            y[c] = cg[c] * acc;
        }
        ult::quant::subwarp8_quantize_q8_1_vec4_prefill(y, lane8, out_p);
    }

    /* Single-launch commit: caller guarantees state_out != state_in whenever gridDim.y > 1. */
    if (by == static_cast<int>(gridDim.y) - 1) {
        const int cur_end = (((base_pos + M) % HistLen) + HistLen) % HistLen;
#pragma unroll
        for (int k = 0; k < HistLen; ++k) {
            const int slot = (cur_end + k) % HistLen;
            *reinterpret_cast<float4*>(state_out + static_cast<size_t>(slot) * static_cast<size_t>(H) + i0) =
                make_float4(r[0][k], r[1][k], r[2][k], r[3][k]);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void copy_conv_state_all_kernel(
    float* const* __restrict__ src_ptrs,
    float* const* __restrict__ dst_ptrs,
    int                        n_conv,
    int                        H,
    int                        hist_len
) {
    const int c  = static_cast<int>(blockIdx.y);
    const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= n_conv || (i4 << 2) >= H) return;
    const float* src = src_ptrs[c];
    float*       dst = dst_ptrs[c];
    if (!src || !dst || src == dst) return;
    const int h4 = H >> 2;
    for (int k = 0; k < hist_len; ++k) {
        const size_t off = static_cast<size_t>(k) * static_cast<size_t>(h4) + i4;
        reinterpret_cast<float4*>(dst)[off] = reinterpret_cast<const float4*>(src)[off];
    }
}

/* Generic fallback for L > 8 (keeps STACK:0 via HBM ring buffer). */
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
        ult::quant::warp_quantize_q8_1_prefill(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3. Tiled Flash-Style Causal GQA Prefill V2:
 *    - GqaPair=true: each warp processes 2 adjacent Q-heads sharing 1 KV head (2x fewer K/V reads!).
 *    - Bkv=64 for HD=64, Bkv=32 for HD=128 (both 16 KiB SMEM union with s_o[8][HD]).
 *    - 128-bit cp.async.cg.16 K/V staging + warp-uniform (dot > m_val) SFU guard. */
template <int HD, bool GqaPair, bool Aligned16, bool Q8Kv = false>
__global__ __launch_bounds__(256, 3)
void gqa_prefill_flash_f16_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const int8_t*   __restrict__ k_cache_q8,
    const int8_t*   __restrict__ v_cache_q8,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        scale,
    int                          M,
    int                          kv_cap,
    int                          kv_ring_mask,
    const float*    __restrict__ q_norm_w = nullptr,
    const float2*   __restrict__ rope_lut = nullptr,
    float                        norm_eps = 1e-5f
) {
    static_assert(HD == 64 || HD == 128, "Flash prefill GQA supports HD in {64, 128}");
    constexpr int kBq         = 8;
    constexpr int kBkv        = (HD == 64) ? 64 : 32;
    constexpr int kH2         = HD / 2;
    constexpr int kVecPerLane = kH2 / 32;
    constexpr int kU4PerRow   = HD / 8; /* 8 for HD=64, 16 for HD=128 */

    __shared__ union {
        struct {
            alignas(16) __half2 k[kBkv][kH2];
            alignas(16) __half2 v[kBkv][kH2];
        } kv;
        alignas(16) float o[kBq][HD];
    } smem_u;

    const int qh0 = GqaPair ? (static_cast<int>(blockIdx.x) * 2) : static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int m_lo = static_cast<int>(blockIdx.y) * kBq;
    const int m    = m_lo + wid;
    const int m_hi = min(m_lo + kBq - 1, M - 1);
    if (qh0 >= n_q || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return;

    const int kvh = qh0 / (n_q / n_kv);
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base     = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_u4_head_base = kv_tok_base * static_cast<size_t>(kU4PerRow);
    const size_t kv_h2_head_base = kv_tok_base * static_cast<size_t>(kH2);

    const int seq_len_hi = base_pos + m_hi + 1;
    const int seq_len_lo = base_pos + m_lo + 1;
    const int t_min_cta  = (swa_window > 0 && seq_len_lo > swa_window) ? (seq_len_lo - swa_window) : 0;

    const bool active_m  = (m < M);
    const int seq_len_m  = active_m ? (base_pos + m + 1) : 0;
    const int t_start_m  = (active_m && swa_window > 0 && seq_len_m > swa_window) ? (seq_len_m - swa_window) : 0;

    float q0x = 0.0f, q0y = 0.0f, q1x = 0.0f, q1y = 0.0f;
    float p0x = 0.0f, p0y = 0.0f, p1x = 0.0f, p1y = 0.0f;
    if (active_m) {
        const uint16_t* qp0 = q_bf16 + (static_cast<size_t>(m) * n_q + qh0) * HD;
        q0x = ult::bf16_to_f32(__ldg(qp0 + lid * 2 + 0)) * scale;
        q0y = ult::bf16_to_f32(__ldg(qp0 + lid * 2 + 1)) * scale;
        if constexpr (kVecPerLane == 2) {
            q1x = ult::bf16_to_f32(__ldg(qp0 + 64 + lid * 2 + 0)) * scale;
            q1y = ult::bf16_to_f32(__ldg(qp0 + 64 + lid * 2 + 1)) * scale;
        }
        if constexpr (GqaPair) {
            const uint16_t* qp1 = qp0 + HD;
            p0x = ult::bf16_to_f32(__ldg(qp1 + lid * 2 + 0)) * scale;
            p0y = ult::bf16_to_f32(__ldg(qp1 + lid * 2 + 1)) * scale;
            if constexpr (kVecPerLane == 2) {
                p1x = ult::bf16_to_f32(__ldg(qp1 + 64 + lid * 2 + 0)) * scale;
                p1y = ult::bf16_to_f32(__ldg(qp1 + 64 + lid * 2 + 1)) * scale;
            }
        }
    }

    float m0 = -FLT_MAX, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o1x = 0.0f, o1y = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float r0x = 0.0f, r0y = 0.0f, r1x = 0.0f, r1y = 0.0f;

    constexpr int kStageU4 = kBkv * kU4PerRow; /* 512 uint4 transfers */
    const uint4* k_u4 = Q8Kv ? nullptr : reinterpret_cast<const uint4*>(k_cache_f16);
    const uint4* v_u4 = Q8Kv ? nullptr : reinterpret_cast<const uint4*>(v_cache_f16);
    const __half2* k_h2 = Q8Kv ? nullptr : reinterpret_cast<const __half2*>(k_cache_f16);
    const __half2* v_h2 = Q8Kv ? nullptr : reinterpret_cast<const __half2*>(v_cache_f16);
    const uint2* k_q8_u2 = Q8Kv ? reinterpret_cast<const uint2*>(k_cache_q8) : nullptr;
    const uint2* v_q8_u2 = Q8Kv ? reinterpret_cast<const uint2*>(v_cache_q8) : nullptr;

    for (int t0 = t_min_cta; t0 < seq_len_hi; t0 += kBkv) {
        const int tile_len = min(kBkv, seq_len_hi - t0);
        if constexpr (Q8Kv) {
            if constexpr (Aligned16) {
                for (int idx = tid; idx < kStageU4; idx += 256) {
                    const int tk = idx / kU4PerRow;
                    const int c4 = idx - tk * kU4PerRow;
                    if (tk < tile_len) {
                        const int ts = kv_ring_mask ? ((t0 + tk) & kv_ring_mask) : (t0 + tk);
                        const size_t off = kv_u4_head_base + static_cast<size_t>(ts) * kU4PerRow + c4;
                        const size_t sc_off = kv_tok_base + static_cast<size_t>(ts);
                        const uint2 qk = __ldg(k_q8_u2 + off);
                        const uint2 qv = __ldg(v_q8_u2 + off);
                        const uint16_t ksc_u = __ldg(k_scale_f16 + sc_off);
                        const uint16_t vsc_u = __ldg(v_scale_f16 + sc_off);
                        reinterpret_cast<uint4*>(smem_u.kv.k[tk])[c4] = kv_q8_unpack_h2x4(qk.x, qk.y, ksc_u);
                        reinterpret_cast<uint4*>(smem_u.kv.v[tk])[c4] = kv_q8_unpack_h2x4(qv.x, qv.y, vsc_u);
                    }
                }
            } else {
                constexpr int kStageH2 = kBkv * kH2;
                for (int idx = tid; idx < kStageH2; idx += 256) {
                    const int tk = idx / kH2;
                    const int d2 = idx - tk * kH2;
                    if (tk < tile_len) {
                        const int ts = kv_ring_mask ? ((t0 + tk) & kv_ring_mask) : (t0 + tk);
                        const size_t sc_off = kv_tok_base + static_cast<size_t>(ts);
                        const size_t b_off = sc_off * static_cast<size_t>(HD) + static_cast<size_t>(d2) * 2u;
                        const float ksc = ult::f16_to_f32(__ldg(k_scale_f16 + sc_off));
                        const float vsc = ult::f16_to_f32(__ldg(v_scale_f16 + sc_off));
                        smem_u.kv.k[tk][d2] = __floats2half2_rn(
                            static_cast<float>(k_cache_q8[b_off]) * ksc,
                            static_cast<float>(k_cache_q8[b_off + 1]) * ksc);
                        smem_u.kv.v[tk][d2] = __floats2half2_rn(
                            static_cast<float>(v_cache_q8[b_off]) * vsc,
                            static_cast<float>(v_cache_q8[b_off + 1]) * vsc);
                    }
                }
            }
        } else if constexpr (Aligned16) {
            for (int idx = tid; idx < kStageU4; idx += 256) {
                const int tk = idx / kU4PerRow;
                const int c4 = idx - tk * kU4PerRow;
                if (tk < tile_len) {
                    const int ts = kv_ring_mask ? ((t0 + tk) & kv_ring_mask) : (t0 + tk);
                    const size_t off = kv_u4_head_base + static_cast<size_t>(ts) * kU4PerRow + c4;
                    void* dk = reinterpret_cast<uint4*>(smem_u.kv.k[tk]) + c4;
                    void* dv = reinterpret_cast<uint4*>(smem_u.kv.v[tk]) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dk, k_u4 + off);
                    ult::ptx::cp_async_cg_16_l2_256(dv, v_u4 + off);
#else
                    *reinterpret_cast<uint4*>(dk) = __ldg(k_u4 + off);
                    *reinterpret_cast<uint4*>(dv) = __ldg(v_u4 + off);
#endif
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_all();
#endif
        } else {
            constexpr int kStageH2 = kBkv * kH2;
            for (int idx = tid; idx < kStageH2; idx += 256) {
                const int tk = idx / kH2;
                const int d2 = idx - tk * kH2;
                if (tk < tile_len) {
                    const int ts = kv_ring_mask ? ((t0 + tk) & kv_ring_mask) : (t0 + tk);
                    const size_t off = kv_h2_head_base + static_cast<size_t>(ts) * kH2 + d2;
                    smem_u.kv.k[tk][d2] = __ldg(k_h2 + off);
                    smem_u.kv.v[tk][d2] = __ldg(v_h2 + off);
                }
            }
        }
        __syncthreads();

        if (active_m) {
            const int k_lo = (t0 < t_start_m) ? (t_start_m - t0) : 0;
            const int k_hi = min(tile_len, seq_len_m - t0);
            for (int tk = k_lo; tk < k_hi; ++tk) {
                const __half2 kh0 = smem_u.kv.k[tk][lid];
                const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                __half2 kh1{};
                float kx1 = 0.0f, ky1 = 0.0f;
                if constexpr (kVecPerLane == 2) {
                    kh1 = smem_u.kv.k[tk][lid + 32];
                    kx1 = __low2float(kh1); ky1 = __high2float(kh1);
                }

                const __half2 vh0 = smem_u.kv.v[tk][lid];
                const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                __half2 vh1{};
                float vx1 = 0.0f, vy1 = 0.0f;
                if constexpr (kVecPerLane == 2) {
                    vh1 = smem_u.kv.v[tk][lid + 32];
                    vx1 = __low2float(vh1); vy1 = __high2float(vh1);
                }

                float d0 = fmaf(q0x, kx0, q0y * ky0);
                if constexpr (kVecPerLane == 2) d0 = fmaf(q1x, kx1, fmaf(q1y, ky1, d0));
                d0 = ult::finite_or_zero(ult::warp_reduce_sum(d0));
                if (d0 > m0) {
                    const float a0 = __expf(m0 - d0);
                    l0 = fmaf(l0, a0, 1.0f);
                    m0 = d0;
                    o0x = fmaf(o0x, a0, vx0);
                    o0y = fmaf(o0y, a0, vy0);
                    if constexpr (kVecPerLane == 2) {
                        o1x = fmaf(o1x, a0, vx1);
                        o1y = fmaf(o1y, a0, vy1);
                    }
                } else {
                    const float pr0 = __expf(d0 - m0);
                    l0 += pr0;
                    o0x = fmaf(pr0, vx0, o0x);
                    o0y = fmaf(pr0, vy0, o0y);
                    if constexpr (kVecPerLane == 2) {
                        o1x = fmaf(pr0, vx1, o1x);
                        o1y = fmaf(pr0, vy1, o1y);
                    }
                }

                if constexpr (GqaPair) {
                    float d1 = fmaf(p0x, kx0, p0y * ky0);
                    if constexpr (kVecPerLane == 2) d1 = fmaf(p1x, kx1, fmaf(p1y, ky1, d1));
                    d1 = ult::finite_or_zero(ult::warp_reduce_sum(d1));
                    if (d1 > m1) {
                        const float a1 = __expf(m1 - d1);
                        l1 = fmaf(l1, a1, 1.0f);
                        m1 = d1;
                        r0x = fmaf(r0x, a1, vx0);
                        r0y = fmaf(r0y, a1, vy0);
                        if constexpr (kVecPerLane == 2) {
                            r1x = fmaf(r1x, a1, vx1);
                            r1y = fmaf(r1y, a1, vy1);
                        }
                    } else {
                        const float pr1 = __expf(d1 - m1);
                        l1 += pr1;
                        r0x = fmaf(pr1, vx0, r0x);
                        r0y = fmaf(pr1, vy0, r0y);
                        if constexpr (kVecPerLane == 2) {
                            r1x = fmaf(pr1, vx1, r1x);
                            r1y = fmaf(pr1, vy1, r1y);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        constexpr int n_q8_head = HD >> 5;
        {
            const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float gate = 1.0f;
            if (attn_gate_bf16 != nullptr) {
                const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh0));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
            }
            const float mult = inv_l * gate;
            smem_u.o[wid][lid * 2 + 0] = o0x * mult;
            smem_u.o[wid][lid * 2 + 1] = o0y * mult;
            if constexpr (kVecPerLane == 2) {
                smem_u.o[wid][64 + lid * 2 + 0] = o1x * mult;
                smem_u.o[wid][64 + lid * 2 + 1] = o1y * mult;
            }
            __syncwarp();
            const size_t q8_base = (static_cast<size_t>(m) * static_cast<size_t>(n_q) + static_cast<size_t>(qh0)) * static_cast<size_t>(n_q8_head);
#pragma unroll
            for (int sb = 0; sb < n_q8_head; ++sb) {
                ult::quant::warp_quantize_q8_1(smem_u.o[wid][sb * 32 + lid], lid, out_q8 + q8_base + sb);
            }
        }
        if constexpr (GqaPair) {
            __syncwarp();
            const int qh1 = qh0 + 1;
            const float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float gate = 1.0f;
            if (attn_gate_bf16 != nullptr) {
                const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
            }
            const float mult = inv_l * gate;
            smem_u.o[wid][lid * 2 + 0] = r0x * mult;
            smem_u.o[wid][lid * 2 + 1] = r0y * mult;
            if constexpr (kVecPerLane == 2) {
                smem_u.o[wid][64 + lid * 2 + 0] = r1x * mult;
                smem_u.o[wid][64 + lid * 2 + 1] = r1y * mult;
            }
            __syncwarp();
            const size_t q8_base = (static_cast<size_t>(m) * static_cast<size_t>(n_q) + static_cast<size_t>(qh1)) * static_cast<size_t>(n_q8_head);
#pragma unroll
            for (int sb = 0; sb < n_q8_head; ++sb) {
                ult::quant::warp_quantize_q8_1(smem_u.o[wid][sb * 32 + lid], lid, out_q8 + q8_base + sb);
            }
        }
    }
}

/* 3b. Ampere FP16 Tensor-Core FlashAttention (mma.m16n8k16.f32.f16.f16.f32):
 *     - 128 threads (4 warps/CTA), Bq=64 queries (16/warp), Bkv=32 KV tokens/tile.
 *     - Bank-free kStride = HD + 8 (16B aligned).
 *     - Zero-shuffle register-direct S -> P transition between Q*K^T and P*V MMAs!
 *     - 6-step hazard-free cp.async K/V overlap pipeline; 100 KiB carveout gives 2 CTAs/SM at HD=128. */
template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once_pf(KernelFn fn, size_t dyn_smem_bytes = 0) {
    thread_local int cached_dev = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (dev != cached_dev) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        if (dyn_smem_bytes > 49152u) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(dyn_smem_bytes));
        }
        (void)cudaGetLastError();
        cached_dev = dev;
    }
}

template <int HD, int kBq, int kBkv, bool Q8Kv>
union FlashTcSmemU {
    static constexpr int kStride = (HD == 128) ? 128 : (HD + 8);
    alignas(16) __half q_init[kBq][kStride];
    struct {
        alignas(16) __half k[kBkv][kStride];
        alignas(16) __half v[kBkv][kStride];
    } kv;
    struct {
        alignas(16) __half   fp16_k[Q8Kv ? kBkv : 1][Q8Kv ? kStride : 1];
        alignas(16) __half   fp16_v[Q8Kv ? kBkv : 1][Q8Kv ? kStride : 1];
        alignas(16) int8_t   raw[Q8Kv ? 2 : 1][Q8Kv ? kBkv : 1][Q8Kv ? HD : 1];
        alignas(16) uint16_t sc[Q8Kv ? 2 : 1][Q8Kv ? kBkv : 1];
    } q8;
};

/* Wave 19 (Prefill V4): Tensor-Core FlashAttention with templated kBkv in {32, 64}
 * (HD=64,kBq=64,kBkv=64 -> 27,648 B = 3 CTAs/SM), sound interior-tile unmasked fast path,
 * conditional rescale skip, ex2.approx.ftz.f32 + __frcp_rn call-free epilogue, and
 * warp_quantize_q8_1_prefill. */
/* Wave 44: Added kQHeads in {1, 2, 4} for GQA-grouped FlashAttn TC.
 * Dispatched on HD=128 Q8Kv (kQHeads=4): identical FlashTcSmemU (49,408 B, 2 CTAs/SM),
 * shrinks per-CTA query height 64->16 for tighter causal-tail masking & Q8Kv L2 locality. */
/* Wave 46C: Added kQHeadsLoop in {1, 2} for true kHeadRows=64 GQA-reuse on HD=64
 * (2x KV DRAM & Q8-unpack reduction, identical FlashTcSmemU, reg-resident O[2]). */
template <int HD, int kBq, int kBkv = 32, bool Q8Kv = false, int kQHeads = 1, int kQHeadsLoop = 1>
__global__ __launch_bounds__((kBq / 16) * 32, ((HD == 64 && kBq == 64 && kBkv == 64 && kQHeadsLoop == 1) || (HD == 128 && kBq == 64 && kBkv == 32)) ? 3 : 2)
void gqa_prefill_flash_tc_f16_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const int8_t*   __restrict__ k_cache_q8,
    const int8_t*   __restrict__ v_cache_q8,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        scale,
    int                          M,
    int                          kv_cap,
    int                          kv_ring_mask,
    const float*    __restrict__ q_norm_w = nullptr,
    const float2*   __restrict__ rope_lut = nullptr,
    float                        norm_eps = 1e-5f
) {
    static_assert(HD == 64 || HD == 128, "TC FlashAttention supports HD in {64, 128}");
    static_assert(kBq == 32 || kBq == 64, "TC FlashAttention supports kBq in {32, 64}");
    static_assert(kBkv == 32 || kBkv == 64, "TC FlashAttention supports kBkv in {32, 64}");
    static_assert(kQHeads == 1 || kQHeads == 2 || kQHeads == 4, "kQHeads must be 1, 2, or 4");
    static_assert(kQHeadsLoop == 1 || (kQHeadsLoop == 2 && kQHeads == 1 && HD == 64), "kQHeadsLoop==2 requires kQHeads==1 && HD==64");
    static_assert((kBq % (kQHeads * 16)) == 0, "kBq must divide evenly into kQHeads * 16");
    constexpr int kHeadSpan     = kQHeads * kQHeadsLoop;
    constexpr int kHeadRows     = kBq / kQHeads;
    constexpr int kWarpsPerHead = kHeadRows / 16;
    constexpr int kThreads = (kBq / 16) * 32; /* 64 or 128 */
    constexpr int kNtTotal = kBkv / 8;        /* 4 or 8 */
    constexpr int kNtPairs = kBkv / 16;       /* 2 or 4 */
    constexpr int kVSub32  = kBkv / 32;       /* 1 or 2 */
    constexpr bool kSwiz   = (HD == 128);     /* Wave 23: 0-padding 3-bit XOR swizzle -> 32,768 B (3 CTAs/SM)! */
    constexpr int kStride  = kSwiz ? 128 : (HD + 8);
    constexpr int kU4Row   = HD / 8;          /* 8 or 16 uint4s per KV row */
    constexpr int kStageU4 = kBkv * kU4Row;
    constexpr int kDTiles  = HD / 8;          /* 8 or 16 m16n8k16 N-tiles for P*V */
    constexpr int kKTiles  = HD / 16;         /* 4 or 8  m16n8k16 K-tiles for Q*K^T */
    auto swiz_c4 = [](int row, int c4) -> int { return kSwiz ? (c4 ^ (row & 7)) : c4; };

    extern __shared__ alignas(16) uint8_t smem_raw[];
    auto& smem_u = *reinterpret_cast<FlashTcSmemU<HD, kBq, kBkv, Q8Kv>*>(smem_raw);

    const int qh_group = static_cast<int>(blockIdx.x);
    const int qh_base  = qh_group * kHeadSpan;
    const int by_rev   = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
    const int m_base   = by_rev * kHeadRows;
    if (qh_base + kHeadSpan > n_q || m_base >= M || n_kv <= 0 || n_q < n_kv ||
        (n_q % n_kv) != 0 || ((n_q / n_kv) % kHeadSpan) != 0) return;

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lid        = tid & 31;
    const int group_id   = lid >> 2;
    const int tid_in_grp = lid & 3;
    const int w_head     = (kQHeads == 1) ? 0 : (wid / kWarpsPerHead);
    const int w_row      = (kQHeads == 1) ? wid : (wid & (kWarpsPerHead - 1));
    const int qh         = qh_base + w_head;
    const int m_warp     = m_base + w_row * 16;
    const int m_loc_base = wid * 16;

    const int kvh = qh_base / (n_q / n_kv);
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base     = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_u4_head_base = kv_tok_base * static_cast<size_t>(kU4Row);
    const uint4* k_u4 = Q8Kv ? nullptr : reinterpret_cast<const uint4*>(k_cache_f16);
    const uint4* v_u4 = Q8Kv ? nullptr : reinterpret_cast<const uint4*>(v_cache_f16);
    const uint4* k_q8_u4 = Q8Kv ? reinterpret_cast<const uint4*>(k_cache_q8) : nullptr;
    const uint4* v_q8_u4 = Q8Kv ? reinterpret_cast<const uint4*>(v_cache_q8) : nullptr;

    const int m_hi       = min(m_base + kHeadRows - 1, M - 1);
    const int seq_len_hi = base_pos + m_hi + 1;
    const int seq_len_lo = base_pos + m_base + 1;
    const int t_min_cta  = (swa_window > 0 && seq_len_lo > swa_window) ? (seq_len_lo - swa_window) : 0;

    const bool warp_active   = (m_warp < M);
    const int m_w_hi         = min(m_warp + 15, M - 1);
    const int warp_seq_hi    = warp_active ? (base_pos + m_w_hi + 1) : 0;
    const int warp_seq_lo    = warp_active ? (base_pos + m_warp + 1) : 0;
    const int warp_t_lo      = (warp_active && swa_window > 0 && warp_seq_lo > swa_window) ? (warp_seq_lo - swa_window) : 0;
    const int warp_t_lo_max  = (warp_active && swa_window > 0 && warp_seq_hi > swa_window) ? (warp_seq_hi - swa_window) : 0;

    const int r0_m = m_warp + group_id;
    const int r1_m = r0_m + 8;
    const int seq0 = (r0_m < M) ? (base_pos + r0_m + 1) : 0;
    const int seq1 = (r1_m < M) ? (base_pos + r1_m + 1) : 0;
    const int t0_s = (r0_m < M && swa_window > 0 && seq0 > swa_window) ? (seq0 - swa_window) : 0;
    const int t1_s = (r1_m < M && swa_window > 0 && seq1 > swa_window) ? (seq1 - swa_window) : 0;

    /* Wave 28 (Prefill V7): Vectorized uint4 Q staging -> preload into registers qa[kKTiles][4] ONCE
     * so smem_u.q_init is completely freed for KV (enabling HD=128 kBkv=64 in exact 32,768 B).
     * Wave 36: Optional fused Q-RMSNorm + NEOX RoPE in Q-prologue (eliminates 176 MiB/pp2048 on LFM3). */
    const float q_scale_log2e = scale * 1.4426950408889634f;
    uint32_t qa[kQHeadsLoop][kKTiles][4];
    const int q_ld_r = m_loc_base + (lid & 15);
    const int q_c4_l = lid >> 4;
#pragma unroll
    for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
        if (q_norm_w != nullptr && rope_lut != nullptr) {
            constexpr int kWarps = kBq / 16;
            constexpr int kHalf  = HD >> 1;
            for (int ml = wid; ml < kBq; ml += kWarps) {
                const int qh_ml = (kQHeads == 1) ? (qh_base + h_q) : (qh_base + (ml / kHeadRows));
                const int mg    = (kQHeads == 1) ? (m_base + ml) : (m_base + (ml & (kHeadRows - 1)));
                if (mg < M) {
                    const int pos = base_pos + mg;
                    const uint16_t* qh_p = q_bf16 + (static_cast<size_t>(mg) * n_q + qh_ml) * HD;
                    const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(kHalf);
                    if constexpr (HD == 128) {
                        const int i0 = lid * 2;
                        const uint32_t q_lo = __ldg(reinterpret_cast<const uint32_t*>(qh_p + i0));
                        const uint32_t q_hi = __ldg(reinterpret_cast<const uint32_t*>(qh_p + 64 + i0));
                        const float q0 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo & 0xFFFFu));
                        const float q1 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo >> 16));
                        const float q2 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi & 0xFFFFu));
                        const float q3 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi >> 16));
                        float sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
                        sq = ult::warp_reduce_sum(sq);
                        const float inv  = rsqrtf(fmaf(sq, 1.0f / 128.0f, norm_eps)) * q_scale_log2e;
                        const float2 w_lo = __ldg(reinterpret_cast<const float2*>(q_norm_w + i0));
                        const float2 w_hi = __ldg(reinterpret_cast<const float2*>(q_norm_w + 64 + i0));
                        const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + lid);
                        const float x0 = q0 * inv * w_lo.x;
                        const float x2 = q2 * inv * w_hi.x;
                        const float x1 = q1 * inv * w_lo.y;
                        const float x3 = q3 * inv * w_hi.y;
                        const __half2 h_lo = __floats2half2_rn(fmaf(x0, cs.x, -x2 * cs.y), fmaf(x1, cs.z, -x3 * cs.w));
                        const __half2 h_hi = __floats2half2_rn(fmaf(x0, cs.y,  x2 * cs.x), fmaf(x1, cs.w,  x3 * cs.z));
                        uint32_t* d_lo = reinterpret_cast<uint32_t*>(reinterpret_cast<uint4*>(smem_u.q_init[ml]) + swiz_c4(ml, lid >> 2));
                        uint32_t* d_hi = reinterpret_cast<uint32_t*>(reinterpret_cast<uint4*>(smem_u.q_init[ml]) + swiz_c4(ml, 8 + (lid >> 2)));
                        d_lo[lid & 3] = *reinterpret_cast<const uint32_t*>(&h_lo);
                        d_hi[lid & 3] = *reinterpret_cast<const uint32_t*>(&h_hi);
                    } else {
                        const float q0 = ult::bf16_to_f32(__ldg(qh_p + lid));
                        const float q1 = ult::bf16_to_f32(__ldg(qh_p + lid + 32));
                        float sq = fmaf(q0, q0, q1 * q1);
                        sq = ult::warp_reduce_sum(sq);
                        const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, norm_eps)) * q_scale_log2e;
                        const float x0 = q0 * inv * __ldg(q_norm_w + lid);
                        const float x1 = q1 * inv * __ldg(q_norm_w + lid + 32);
                        const float2 cs = __ldg(cs_row + lid);
                        smem_u.q_init[ml][lid]      = __float2half_rn(fmaf(x0, cs.x, -x1 * cs.y));
                        smem_u.q_init[ml][lid + 32] = __float2half_rn(fmaf(x0, cs.y,  x1 * cs.x));
                    }
                } else {
                    uint4* dst = reinterpret_cast<uint4*>(smem_u.q_init[ml]);
                    for (int c4 = lid; c4 < kU4Row; c4 += 32) {
                        dst[swiz_c4(ml, c4)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            constexpr int kQU4Total = kBq * kU4Row;
            for (int idx = tid; idx < kQU4Total; idx += kThreads) {
                const int ml = idx / kU4Row;
                const int c4 = idx - ml * kU4Row;
                const int qh_ml = (kQHeads == 1) ? (qh_base + h_q) : (qh_base + (ml / kHeadRows));
                const int mg    = (kQHeads == 1) ? (m_base + ml) : (m_base + (ml & (kHeadRows - 1)));
                uint4* dst = reinterpret_cast<uint4*>(smem_u.q_init[ml]) + swiz_c4(ml, c4);
                if (mg < M) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_bf16 + (static_cast<size_t>(mg) * n_q + qh_ml) * HD) + c4);
                    auto cvt_pair = [&](uint32_t pair) -> uint32_t {
                        const float f0 = ult::bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu)) * q_scale_log2e;
                        const float f1 = ult::bf16_to_f32(static_cast<uint16_t>(pair >> 16)) * q_scale_log2e;
                        const __half2 h2 = __floats2half2_rn(f0, f1);
                        return *reinterpret_cast<const uint32_t*>(&h2);
                    };
                    *dst = make_uint4(cvt_pair(qv.x), cvt_pair(qv.y), cvt_pair(qv.z), cvt_pair(qv.w));
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int q_c4 = kt * 2 + q_c4_l;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::ldmatrix_x4(qa[h_q][kt], &smem_u.q_init[q_ld_r][swiz_c4(q_ld_r, q_c4) * 8]);
#else
            (void)q_ld_r; (void)q_c4;
            qa[h_q][kt][0] = 0u; qa[h_q][kt][1] = 0u; qa[h_q][kt][2] = 0u; qa[h_q][kt][3] = 0u;
#endif
        }
        __syncthreads();
    }

    auto stage_kv_tile = [&](__half dst_arr[kBkv][kStride], const uint4* src_u4, int t_start) {
        const int tlen = min(kBkv, seq_len_hi - t_start);
        if constexpr (kU4Row == 16 && kThreads == 128 && (kBkv % 8) == 0) {
            const int c4 = tid & 15;
            const int tk0 = tid >> 4;
            const int dst_col = swiz_c4(tk0, c4);
            /* Wave 59B: CTA-uniform kv_ring_mask==0 && tlen==kBkv unbranched src_p+=128 fast path. */
            if (kv_ring_mask == 0 && tlen == kBkv) {
                const uint4* src_p = src_u4 + kv_u4_head_base + static_cast<size_t>(t_start + tk0) * 16u + c4;
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 8, src_p += 128) {
                    uint4* dst = reinterpret_cast<uint4*>(dst_arr[tk]) + dst_col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src_p);
#else
                    *dst = __ldg(src_p);
#endif
                }
            } else {
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 8) {
                    uint4* dst = reinterpret_cast<uint4*>(dst_arr[tk]) + dst_col;
                    if (tk < tlen) {
                        const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                        const size_t off = kv_u4_head_base + static_cast<size_t>(ts) * 16u + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src_u4 + off);
#else
                        *dst = __ldg(src_u4 + off);
#endif
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else if constexpr (kU4Row == 8 && kThreads == 128 && (kBkv % 16) == 0) {
            const int c4 = tid & 7;
            const int tk0 = tid >> 3;
            const int dst_col = swiz_c4(tk0, c4);
            if (kv_ring_mask == 0 && tlen == kBkv) {
                const uint4* src_p = src_u4 + kv_u4_head_base + static_cast<size_t>(t_start + tk0) * 8u + c4;
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 16, src_p += 128) {
                    uint4* dst = reinterpret_cast<uint4*>(dst_arr[tk]) + dst_col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src_p);
#else
                    *dst = __ldg(src_p);
#endif
                }
            } else {
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 16) {
                    uint4* dst = reinterpret_cast<uint4*>(dst_arr[tk]) + dst_col;
                    if (tk < tlen) {
                        const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                        const size_t off = kv_u4_head_base + static_cast<size_t>(ts) * 8u + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src_u4 + off);
#else
                        *dst = __ldg(src_u4 + off);
#endif
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            for (int idx = tid; idx < kStageU4; idx += kThreads) {
                const int tk = idx / kU4Row;
                const int c4 = idx - tk * kU4Row;
                uint4* dst = reinterpret_cast<uint4*>(dst_arr[tk]) + swiz_c4(tk, c4);
                if (tk < tlen) {
                    const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                    const size_t off = kv_u4_head_base + static_cast<size_t>(ts) * kU4Row + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    ult::ptx::cp_async_cg_16_l2_256(dst, src_u4 + off);
#else
                    *dst = __ldg(src_u4 + off);
#endif
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    constexpr int kRawU4Row   = HD / 16;
    constexpr int kRawMask    = kRawU4Row - 1;
    constexpr int kRawStageU4 = kBkv * kRawU4Row;
    auto stage_q8_raw = [&](int buf, const uint4* src_q8_u4, const uint16_t* src_sc, int t_start) {
        if constexpr (Q8Kv) {
            const int tlen = min(kBkv, seq_len_hi - t_start);
            if constexpr (kRawU4Row == 8 && kThreads == 128 && (kBkv % 16) == 0) {
                const int c16 = tid & 7;
                const int tk0 = tid >> 3;
                const int raw_col = c16 ^ (tk0 & 7);
                if (kv_ring_mask == 0 && tlen == kBkv) {
                    const uint4* src_p = src_q8_u4 + (kv_tok_base + static_cast<size_t>(t_start + tk0)) * 8u + c16;
#pragma unroll
                    for (int tk = tk0; tk < kBkv; tk += 16, src_p += 128) {
                        uint4* dst = reinterpret_cast<uint4*>(smem_u.q8.raw[buf][tk]) + raw_col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src_p);
#else
                        *dst = __ldg(src_p);
#endif
                    }
                } else {
#pragma unroll
                    for (int tk = tk0; tk < kBkv; tk += 16) {
                        uint4* dst = reinterpret_cast<uint4*>(smem_u.q8.raw[buf][tk]) + raw_col;
                        if (tk < tlen) {
                            const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                            const size_t off = (kv_tok_base + static_cast<size_t>(ts)) * 8u + c16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            ult::ptx::cp_async_cg_16_l2_256(dst, src_q8_u4 + off);
#else
                            *dst = __ldg(src_q8_u4 + off);
#endif
                        } else {
                            *dst = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else if constexpr (kRawU4Row == 4 && kThreads == 128 && (kBkv % 32) == 0) {
                const int c16 = tid & 3;
                const int tk0 = tid >> 2;
                const int raw_col = c16 ^ (tk0 & 3);
                if (kv_ring_mask == 0 && tlen == kBkv) {
                    const uint4* src_p = src_q8_u4 + (kv_tok_base + static_cast<size_t>(t_start + tk0)) * 4u + c16;
#pragma unroll
                    for (int tk = tk0; tk < kBkv; tk += 32, src_p += 128) {
                        uint4* dst = reinterpret_cast<uint4*>(smem_u.q8.raw[buf][tk]) + raw_col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src_p);
#else
                        *dst = __ldg(src_p);
#endif
                    }
                } else {
#pragma unroll
                    for (int tk = tk0; tk < kBkv; tk += 32) {
                        uint4* dst = reinterpret_cast<uint4*>(smem_u.q8.raw[buf][tk]) + raw_col;
                        if (tk < tlen) {
                            const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                            const size_t off = (kv_tok_base + static_cast<size_t>(ts)) * 4u + c16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            ult::ptx::cp_async_cg_16_l2_256(dst, src_q8_u4 + off);
#else
                            *dst = __ldg(src_q8_u4 + off);
#endif
                        } else {
                            *dst = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < kRawStageU4; idx += kThreads) {
                    const int tk  = idx / kRawU4Row;
                    const int c16 = idx - tk * kRawU4Row;
                    uint4* dst = reinterpret_cast<uint4*>(smem_u.q8.raw[buf][tk]) + (c16 ^ (tk & kRawMask));
                    if (tk < tlen) {
                        const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                        const size_t off = (kv_tok_base + static_cast<size_t>(ts)) * static_cast<size_t>(kRawU4Row) + c16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ult::ptx::cp_async_cg_16_l2_256(dst, src_q8_u4 + off);
#else
                        *dst = __ldg(src_q8_u4 + off);
#endif
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            if constexpr (kBkv <= kThreads) {
                if (tid < kBkv) {
                    if (kv_ring_mask == 0 && tlen == kBkv) {
                        smem_u.q8.sc[buf][tid] = __ldg(src_sc + kv_tok_base + static_cast<size_t>(t_start + tid));
                    } else if (tid < tlen) {
                        const int ts = kv_ring_mask ? ((t_start + tid) & kv_ring_mask) : (t_start + tid);
                        smem_u.q8.sc[buf][tid] = __ldg(src_sc + kv_tok_base + static_cast<size_t>(ts));
                    } else {
                        smem_u.q8.sc[buf][tid] = 0u;
                    }
                }
            } else {
                for (int tk = tid; tk < kBkv; tk += kThreads) {
                    if (tk < tlen) {
                        const int ts = kv_ring_mask ? ((t_start + tk) & kv_ring_mask) : (t_start + tk);
                        smem_u.q8.sc[buf][tk] = __ldg(src_sc + kv_tok_base + static_cast<size_t>(ts));
                    } else {
                        smem_u.q8.sc[buf][tk] = 0u;
                    }
                }
            }
        } else {
            (void)buf; (void)src_q8_u4; (void)src_sc; (void)t_start;
        }
    };

    auto unpack_q8_to_fp16 = [&](int buf, __half (*dst_fp16)[kStride]) {
        if constexpr (Q8Kv) {
            if constexpr (kRawU4Row == 8 && kThreads == 128 && (kBkv % 16) == 0) {
                const int c16 = tid & 7;
                const int tk0 = tid >> 3;
                const int raw_col  = c16 ^ (tk0 & 7);
                const int dst_col0 = swiz_c4(tk0, c16 * 2 + 0);
                const int dst_col1 = swiz_c4(tk0, c16 * 2 + 1);
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 16) {
                    const uint4 r = reinterpret_cast<const uint4*>(smem_u.q8.raw[buf][tk])[raw_col];
                    const uint16_t sc_u = smem_u.q8.sc[buf][tk];
                    uint4* dst_base = reinterpret_cast<uint4*>(dst_fp16[tk]);
                    uint4 o0, o1;
                    kv_q8_unpack_h2x8(r, sc_u, o0, o1);
                    dst_base[dst_col0] = o0;
                    dst_base[dst_col1] = o1;
                }
            } else if constexpr (kRawU4Row == 4 && kThreads == 128 && (kBkv % 32) == 0) {
                const int c16 = tid & 3;
                const int tk0 = tid >> 2;
                const int raw_col  = c16 ^ (tk0 & 3);
                const int dst_col0 = swiz_c4(tk0, c16 * 2 + 0);
                const int dst_col1 = swiz_c4(tk0, c16 * 2 + 1);
#pragma unroll
                for (int tk = tk0; tk < kBkv; tk += 32) {
                    const uint4 r = reinterpret_cast<const uint4*>(smem_u.q8.raw[buf][tk])[raw_col];
                    const uint16_t sc_u = smem_u.q8.sc[buf][tk];
                    uint4* dst_base = reinterpret_cast<uint4*>(dst_fp16[tk]);
                    uint4 o0, o1;
                    kv_q8_unpack_h2x8(r, sc_u, o0, o1);
                    dst_base[dst_col0] = o0;
                    dst_base[dst_col1] = o1;
                }
            } else {
                for (int idx = tid; idx < kRawStageU4; idx += kThreads) {
                    const int tk  = idx / kRawU4Row;
                    const int c16 = idx - tk * kRawU4Row;
                    const uint4 r = reinterpret_cast<const uint4*>(smem_u.q8.raw[buf][tk])[c16 ^ (tk & kRawMask)];
                    const uint16_t sc_u = smem_u.q8.sc[buf][tk];
                    uint4* dst_base = reinterpret_cast<uint4*>(dst_fp16[tk]);
                    uint4 o0, o1;
                    kv_q8_unpack_h2x8(r, sc_u, o0, o1);
                    dst_base[swiz_c4(tk, c16 * 2 + 0)] = o0;
                    dst_base[swiz_c4(tk, c16 * 2 + 1)] = o1;
                }
            }
        } else {
            (void)buf; (void)dst_fp16;
        }
    };

    float o_acc[kQHeadsLoop][kDTiles][4];
    float m0[kQHeadsLoop], l0[kQHeadsLoop];
    float m1[kQHeadsLoop], l1[kQHeadsLoop];
#pragma unroll
    for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
            o_acc[h_q][dt][0] = 0.0f; o_acc[h_q][dt][1] = 0.0f; o_acc[h_q][dt][2] = 0.0f; o_acc[h_q][dt][3] = 0.0f;
        }
        m0[h_q] = -1e30f; l0[h_q] = 0.0f;
        m1[h_q] = -1e30f; l1[h_q] = 0.0f;
    }

    /* Pre-loop: stage K(t_min_cta) (and V(t_min_cta) for Q8Kv 2-barrier pipeline). */
    if constexpr (!Q8Kv) {
        stage_kv_tile(smem_u.kv.k, k_u4, t_min_cta);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
#endif
    } else if (t_min_cta < seq_len_hi) {
        stage_q8_raw(0, k_q8_u4, k_scale_f16, t_min_cta);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
#endif
        stage_q8_raw(1, v_q8_u4, v_scale_f16, t_min_cta);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_commit();
        ult::ptx::cp_async_wait_group<1>();
#endif
        __syncthreads();
        unpack_q8_to_fp16(0, smem_u.q8.fp16_k);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ult::ptx::cp_async_wait_all();
#endif
        __syncthreads();
    }

    for (int t0 = t_min_cta; t0 < seq_len_hi; t0 += kBkv) {
        const int tile_len = min(kBkv, seq_len_hi - t0);
        const bool has_next = (t0 + kBkv < seq_len_hi);
        /* Step 1: Issue V(t0) [!Q8Kv] or K(next) + unpack V(t0) [Q8Kv, 2 barriers/iter!]. */
        if constexpr (!Q8Kv) {
            stage_kv_tile(smem_u.kv.v, v_u4, t0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_commit();
            ult::ptx::cp_async_wait_group<1>();
#endif
            /* Step 2: Barrier + Q*K^T + online softmax + register-direct P pack. */
            __syncthreads();
        } else {
            if (has_next) {
                stage_q8_raw(0, k_q8_u4, k_scale_f16, t0 + kBkv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
            unpack_q8_to_fp16(1, smem_u.q8.fp16_v);
        }
        const bool compute_tile = warp_active && (t0 < warp_seq_hi) && (t0 + tile_len > warp_t_lo);
        uint32_t pa[kQHeadsLoop][kNtPairs][4];
#pragma unroll
        for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
#pragma unroll
            for (int p = 0; p < kNtPairs; ++p) {
                pa[h_q][p][0] = 0u; pa[h_q][p][1] = 0u; pa[h_q][p][2] = 0u; pa[h_q][p][3] = 0u;
            }
        }
        if (compute_tile) {
            const int k_ld_r = ((lid >> 4) * 8) + (lid & 7);
            const int k_c4_l = (lid >> 3) & 1;
            const __half (*k_src)[kStride] = nullptr;
            if constexpr (Q8Kv) k_src = smem_u.q8.fp16_k;
            else                k_src = smem_u.kv.k;
            auto fast_ex2 = [](float x) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                return ult::ptx::ex2_approx_ftz_f32(x);
#else
                return exp2f(x);
#endif
            };
            auto pack_h2 = [](float x, float y) -> uint32_t {
                const __half2 h2 = __floats2half2_rn(x, y);
                return *reinterpret_cast<const uint32_t*>(&h2);
            };
            const bool full_valid = (t0 >= warp_t_lo_max) && (t0 + kBkv <= warp_seq_lo) && (m_warp + 15 < M);
            constexpr bool kShareBk = (HD == 64 && kQHeadsLoop == 2);
            if constexpr (kShareBk) {
                float s_acc2[2][kNtTotal][4];
#pragma unroll
                for (int h_q = 0; h_q < 2; ++h_q) {
#pragma unroll
                    for (int nt = 0; nt < kNtTotal; ++nt) {
                        s_acc2[h_q][nt][0] = 0.0f; s_acc2[h_q][nt][1] = 0.0f; s_acc2[h_q][nt][2] = 0.0f; s_acc2[h_q][nt][3] = 0.0f;
                    }
                }
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_c4 = kt * 2 + k_c4_l;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                    for (int nt_pair = 0; nt_pair < kNtPairs; ++nt_pair) {
                        uint32_t bk[4];
                        const int k_r = nt_pair * 16 + k_ld_r;
                        ult::ptx::ldmatrix_x4(bk, &k_src[k_r][swiz_c4(k_r, k_c4) * 8]);
                        const uint32_t b0[2] = { bk[0], bk[1] };
                        const uint32_t b1[2] = { bk[2], bk[3] };
                        ult::ptx::mma_m16n8k16_f16(s_acc2[0][nt_pair * 2 + 0], qa[0][kt], b0, s_acc2[0][nt_pair * 2 + 0]);
                        ult::ptx::mma_m16n8k16_f16(s_acc2[0][nt_pair * 2 + 1], qa[0][kt], b1, s_acc2[0][nt_pair * 2 + 1]);
                        ult::ptx::mma_m16n8k16_f16(s_acc2[1][nt_pair * 2 + 0], qa[1][kt], b0, s_acc2[1][nt_pair * 2 + 0]);
                        ult::ptx::mma_m16n8k16_f16(s_acc2[1][nt_pair * 2 + 1], qa[1][kt], b1, s_acc2[1][nt_pair * 2 + 1]);
                    }
#else
                    (void)k_c4; (void)k_ld_r; (void)k_src;
#endif
                }
#pragma unroll
                for (int h_q = 0; h_q < 2; ++h_q) {
                    float r0_max = -1e30f;
                    float r1_max = -1e30f;
                    if (full_valid) {
#pragma unroll
                        for (int nt = 0; nt < kNtTotal; ++nt) {
                            r0_max = fmaxf(r0_max, fmaxf(s_acc2[h_q][nt][0], s_acc2[h_q][nt][1]));
                            r1_max = fmaxf(r1_max, fmaxf(s_acc2[h_q][nt][2], s_acc2[h_q][nt][3]));
                        }
                    } else {
#pragma unroll
                        for (int nt = 0; nt < kNtTotal; ++nt) {
                            const int kp0 = t0 + nt * 8 + tid_in_grp * 2;
                            const int kp1 = kp0 + 1;
                            if (kp0 < t0_s || kp0 >= seq0) s_acc2[h_q][nt][0] = -1e30f;
                            if (kp1 < t0_s || kp1 >= seq0) s_acc2[h_q][nt][1] = -1e30f;
                            if (kp0 < t1_s || kp0 >= seq1) s_acc2[h_q][nt][2] = -1e30f;
                            if (kp1 < t1_s || kp1 >= seq1) s_acc2[h_q][nt][3] = -1e30f;
                            r0_max = fmaxf(r0_max, fmaxf(s_acc2[h_q][nt][0], s_acc2[h_q][nt][1]));
                            r1_max = fmaxf(r1_max, fmaxf(s_acc2[h_q][nt][2], s_acc2[h_q][nt][3]));
                        }
                    }
                    r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 1));
                    r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 2));
                    r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 1));
                    r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 2));

                    float m0_new = m0[h_q];
                    if (r0_max > -1e29f) {
                        if (m0[h_q] <= -1e29f) {
                            m0_new = r0_max;
                            l0[h_q] = 0.0f;
                        } else if (r0_max > m0[h_q]) {
                            const float alpha0 = fast_ex2(m0[h_q] - r0_max);
                            l0[h_q] *= alpha0;
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                o_acc[h_q][dt][0] *= alpha0;
                                o_acc[h_q][dt][1] *= alpha0;
                            }
                            m0_new = r0_max;
                        }
                    }
                    float m1_new = m1[h_q];
                    if (r1_max > -1e29f) {
                        if (m1[h_q] <= -1e29f) {
                            m1_new = r1_max;
                            l1[h_q] = 0.0f;
                        } else if (r1_max > m1[h_q]) {
                            const float alpha1 = fast_ex2(m1[h_q] - r1_max);
                            l1[h_q] *= alpha1;
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                o_acc[h_q][dt][2] *= alpha1;
                                o_acc[h_q][dt][3] *= alpha1;
                            }
                            m1_new = r1_max;
                        }
                    }

                    float sum0 = 0.0f, sum1 = 0.0f;
                    if (full_valid) {
#pragma unroll
                        for (int p = 0; p < kNtPairs; ++p) {
                            const int nt0 = p * 2;
                            const int nt1 = nt0 + 1;
                            float p00 = fast_ex2(s_acc2[h_q][nt0][0] - m0_new);
                            float p01 = fast_ex2(s_acc2[h_q][nt0][1] - m0_new);
                            float p10 = fast_ex2(s_acc2[h_q][nt0][2] - m1_new);
                            float p11 = fast_ex2(s_acc2[h_q][nt0][3] - m1_new);
                            sum0 += p00 + p01; sum1 += p10 + p11;
                            pa[h_q][p][0] = pack_h2(p00, p01); pa[h_q][p][1] = pack_h2(p10, p11);

                            p00 = fast_ex2(s_acc2[h_q][nt1][0] - m0_new);
                            p01 = fast_ex2(s_acc2[h_q][nt1][1] - m0_new);
                            p10 = fast_ex2(s_acc2[h_q][nt1][2] - m1_new);
                            p11 = fast_ex2(s_acc2[h_q][nt1][3] - m1_new);
                            sum0 += p00 + p01; sum1 += p10 + p11;
                            pa[h_q][p][2] = pack_h2(p00, p01); pa[h_q][p][3] = pack_h2(p10, p11);
                        }
                    } else {
#pragma unroll
                        for (int p = 0; p < kNtPairs; ++p) {
                            const int nt0 = p * 2;
                            const int nt1 = nt0 + 1;
                            float p00 = (s_acc2[h_q][nt0][0] > -1e29f) ? fast_ex2(s_acc2[h_q][nt0][0] - m0_new) : 0.0f;
                            float p01 = (s_acc2[h_q][nt0][1] > -1e29f) ? fast_ex2(s_acc2[h_q][nt0][1] - m0_new) : 0.0f;
                            float p10 = (s_acc2[h_q][nt0][2] > -1e29f) ? fast_ex2(s_acc2[h_q][nt0][2] - m1_new) : 0.0f;
                            float p11 = (s_acc2[h_q][nt0][3] > -1e29f) ? fast_ex2(s_acc2[h_q][nt0][3] - m1_new) : 0.0f;
                            sum0 += p00 + p01; sum1 += p10 + p11;
                            pa[h_q][p][0] = pack_h2(p00, p01); pa[h_q][p][1] = pack_h2(p10, p11);

                            p00 = (s_acc2[h_q][nt1][0] > -1e29f) ? fast_ex2(s_acc2[h_q][nt1][0] - m0_new) : 0.0f;
                            p01 = (s_acc2[h_q][nt1][1] > -1e29f) ? fast_ex2(s_acc2[h_q][nt1][1] - m0_new) : 0.0f;
                            p10 = (s_acc2[h_q][nt1][2] > -1e29f) ? fast_ex2(s_acc2[h_q][nt1][2] - m1_new) : 0.0f;
                            p11 = (s_acc2[h_q][nt1][3] > -1e29f) ? fast_ex2(s_acc2[h_q][nt1][3] - m1_new) : 0.0f;
                            sum0 += p00 + p01; sum1 += p10 + p11;
                            pa[h_q][p][2] = pack_h2(p00, p01); pa[h_q][p][3] = pack_h2(p10, p11);
                        }
                    }

                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
                    l0[h_q] += sum0;
                    l1[h_q] += sum1;
                    m0[h_q] = m0_new;
                    m1[h_q] = m1_new;
                }
            } else {
#pragma unroll
            for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
                float s_acc[kNtTotal][4];
#pragma unroll
                for (int nt = 0; nt < kNtTotal; ++nt) {
                    s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
                }
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_c4 = kt * 2 + k_c4_l;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                    for (int nt_pair = 0; nt_pair < kNtPairs; ++nt_pair) {
                        uint32_t bk[4];
                        const int k_r = nt_pair * 16 + k_ld_r;
                        ult::ptx::ldmatrix_x4(bk, &k_src[k_r][swiz_c4(k_r, k_c4) * 8]);
                        const uint32_t b0[2] = { bk[0], bk[1] };
                        const uint32_t b1[2] = { bk[2], bk[3] };
                        ult::ptx::mma_m16n8k16_f16(s_acc[nt_pair * 2 + 0], qa[h_q][kt], b0, s_acc[nt_pair * 2 + 0]);
                        ult::ptx::mma_m16n8k16_f16(s_acc[nt_pair * 2 + 1], qa[h_q][kt], b1, s_acc[nt_pair * 2 + 1]);
                    }
#else
                    (void)k_c4; (void)k_ld_r; (void)k_src;
#endif
                }

                float r0_max = -1e30f;
                float r1_max = -1e30f;
                if (full_valid) {
#pragma unroll
                    for (int nt = 0; nt < kNtTotal; ++nt) {
                        r0_max = fmaxf(r0_max, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                        r1_max = fmaxf(r1_max, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < kNtTotal; ++nt) {
                        const int kp0 = t0 + nt * 8 + tid_in_grp * 2;
                        const int kp1 = kp0 + 1;
                        if (kp0 < t0_s || kp0 >= seq0) s_acc[nt][0] = -1e30f;
                        if (kp1 < t0_s || kp1 >= seq0) s_acc[nt][1] = -1e30f;
                        if (kp0 < t1_s || kp0 >= seq1) s_acc[nt][2] = -1e30f;
                        if (kp1 < t1_s || kp1 >= seq1) s_acc[nt][3] = -1e30f;
                        r0_max = fmaxf(r0_max, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                        r1_max = fmaxf(r1_max, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                    }
                }
                r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 1));
                r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 2));
                r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 1));
                r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 2));

                /* Conditional online softmax rescale: skips all o_acc FMULs when r_max <= m or m == -inf. */
                float m0_new = m0[h_q];
                if (r0_max > -1e29f) {
                    if (m0[h_q] <= -1e29f) {
                        m0_new = r0_max;
                        l0[h_q] = 0.0f;
                    } else if (r0_max > m0[h_q]) {
                        const float alpha0 = fast_ex2(m0[h_q] - r0_max);
                        l0[h_q] *= alpha0;
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            o_acc[h_q][dt][0] *= alpha0;
                            o_acc[h_q][dt][1] *= alpha0;
                        }
                        m0_new = r0_max;
                    }
                }
                float m1_new = m1[h_q];
                if (r1_max > -1e29f) {
                    if (m1[h_q] <= -1e29f) {
                        m1_new = r1_max;
                        l1[h_q] = 0.0f;
                    } else if (r1_max > m1[h_q]) {
                        const float alpha1 = fast_ex2(m1[h_q] - r1_max);
                        l1[h_q] *= alpha1;
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            o_acc[h_q][dt][2] *= alpha1;
                            o_acc[h_q][dt][3] *= alpha1;
                        }
                        m1_new = r1_max;
                    }
                }

                float sum0 = 0.0f, sum1 = 0.0f;
                if (full_valid) {
#pragma unroll
                    for (int p = 0; p < kNtPairs; ++p) {
                        const int nt0 = p * 2;
                        const int nt1 = nt0 + 1;
                        float p00 = fast_ex2(s_acc[nt0][0] - m0_new);
                        float p01 = fast_ex2(s_acc[nt0][1] - m0_new);
                        float p10 = fast_ex2(s_acc[nt0][2] - m1_new);
                        float p11 = fast_ex2(s_acc[nt0][3] - m1_new);
                        sum0 += p00 + p01; sum1 += p10 + p11;
                        pa[h_q][p][0] = pack_h2(p00, p01); pa[h_q][p][1] = pack_h2(p10, p11);

                        p00 = fast_ex2(s_acc[nt1][0] - m0_new);
                        p01 = fast_ex2(s_acc[nt1][1] - m0_new);
                        p10 = fast_ex2(s_acc[nt1][2] - m1_new);
                        p11 = fast_ex2(s_acc[nt1][3] - m1_new);
                        sum0 += p00 + p01; sum1 += p10 + p11;
                        pa[h_q][p][2] = pack_h2(p00, p01); pa[h_q][p][3] = pack_h2(p10, p11);
                    }
                } else {
#pragma unroll
                    for (int p = 0; p < kNtPairs; ++p) {
                        const int nt0 = p * 2;
                        const int nt1 = nt0 + 1;
                        float p00 = (s_acc[nt0][0] > -1e29f) ? fast_ex2(s_acc[nt0][0] - m0_new) : 0.0f;
                        float p01 = (s_acc[nt0][1] > -1e29f) ? fast_ex2(s_acc[nt0][1] - m0_new) : 0.0f;
                        float p10 = (s_acc[nt0][2] > -1e29f) ? fast_ex2(s_acc[nt0][2] - m1_new) : 0.0f;
                        float p11 = (s_acc[nt0][3] > -1e29f) ? fast_ex2(s_acc[nt0][3] - m1_new) : 0.0f;
                        sum0 += p00 + p01; sum1 += p10 + p11;
                        pa[h_q][p][0] = pack_h2(p00, p01); pa[h_q][p][1] = pack_h2(p10, p11);

                        p00 = (s_acc[nt1][0] > -1e29f) ? fast_ex2(s_acc[nt1][0] - m0_new) : 0.0f;
                        p01 = (s_acc[nt1][1] > -1e29f) ? fast_ex2(s_acc[nt1][1] - m0_new) : 0.0f;
                        p10 = (s_acc[nt1][2] > -1e29f) ? fast_ex2(s_acc[nt1][2] - m1_new) : 0.0f;
                        p11 = (s_acc[nt1][3] > -1e29f) ? fast_ex2(s_acc[nt1][3] - m1_new) : 0.0f;
                        sum0 += p00 + p01; sum1 += p10 + p11;
                        pa[h_q][p][2] = pack_h2(p00, p01); pa[h_q][p][3] = pack_h2(p10, p11);
                    }
                }

                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
                l0[h_q] += sum0;
                l1[h_q] += sum1;
                m0[h_q] = m0_new;
                m1[h_q] = m1_new;
            }
            } /* else !kShareBk */
        }
        /* Step 3 (Barrier A): wait K(next) [Q8Kv] or V(t0) [!Q8Kv] and confirm Q*K^T done. */
        if constexpr (!Q8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            ult::ptx::cp_async_wait_all();
#endif
            __syncthreads();
            if (has_next) {
                stage_kv_tile(smem_u.kv.k, k_u4, t0 + kBkv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
            }
        } else {
            if (has_next) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
            }
            __syncthreads();
            if (has_next) {
                stage_q8_raw(1, v_q8_u4, v_scale_f16, t0 + kBkv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_commit();
#endif
                unpack_q8_to_fp16(0, smem_u.q8.fp16_k);
            }
        }
        /* Step 5: P*V(t0) via ldmatrix.x4.trans across kVSub32 sub-tiles. */
        if (compute_tile) {
            const __half (*v_src)[kStride] = nullptr;
            if constexpr (Q8Kv) v_src = smem_u.q8.fp16_v;
            else                v_src = smem_u.kv.v;
#pragma unroll
            for (int v32 = 0; v32 < kVSub32; ++v32) {
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    uint32_t bv[4];
                    const int v_r = v32 * 32 + lid;
                    ult::ptx::ldmatrix_x4_trans(bv, &v_src[v_r][swiz_c4(v_r, dt) * 8]);
                    const uint32_t b0[2] = { bv[0], bv[1] };
                    const uint32_t b1[2] = { bv[2], bv[3] };
#pragma unroll
                    for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
                        ult::ptx::mma_m16n8k16_f16(o_acc[h_q][dt], pa[h_q][v32 * 2 + 0], b0, o_acc[h_q][dt]);
                        ult::ptx::mma_m16n8k16_f16(o_acc[h_q][dt], pa[h_q][v32 * 2 + 1], b1, o_acc[h_q][dt]);
                    }
#else
                    (void)v_src;
#endif
                }
            }
        }
        if constexpr (Q8Kv) {
            if (has_next) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                ult::ptx::cp_async_wait_all();
#endif
            }
            /* Step 6 (Barrier B): V(t0) P*V done, K(next) unpacked in fp16_k, V(next) in raw[1]. */
            __syncthreads();
        } else {
            /* Step 6: All warps finished reading V(t0) before next loop writes V. */
            __syncthreads();
        }
    }

    /* Call-free epilogue: rcp.approx.ftz.f32 + ex2.approx.ftz.f32 gate -> smem_u.o -> warp_quantize_q8_1_prefill. */
    if (warp_active) {
#pragma unroll
        for (int h_q = 0; h_q < kQHeadsLoop; ++h_q) {
            const int qh_out = qh + h_q;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float inv_l0 = (l0[h_q] > 0.0f) ? ult::ptx::rcp_approx_ftz_f32(l0[h_q]) : 0.0f;
            const float inv_l1 = (l1[h_q] > 0.0f) ? ult::ptx::rcp_approx_ftz_f32(l1[h_q]) : 0.0f;
#else
            const float inv_l0 = (l0[h_q] > 0.0f) ? (1.0f / l0[h_q]) : 0.0f;
            const float inv_l1 = (l1[h_q] > 0.0f) ? (1.0f / l1[h_q]) : 0.0f;
#endif
            float g0 = 1.0f, g1 = 1.0f;
            if (attn_gate_bf16 != nullptr) {
                if (r0_m < M) {
                    const float gv0 = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(r0_m) * n_q + qh_out));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    g0 = ult::ptx::sigmoid_approx_f32(gv0);
#else
                    const float neg_g0 = -gv0 * 1.4426950408889634f;
                    g0 = (neg_g0 > 88.0f) ? 0.0f : (1.0f / (1.0f + exp2f(neg_g0)));
#endif
                }
                if (r1_m < M) {
                    const float gv1 = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(r1_m) * n_q + qh_out));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    g1 = ult::ptx::sigmoid_approx_f32(gv1);
#else
                    const float neg_g1 = -gv1 * 1.4426950408889634f;
                    g1 = (neg_g1 > 88.0f) ? 0.0f : (1.0f / (1.0f + exp2f(neg_g1)));
#endif
                }
            }
            const float mult0 = inv_l0 * g0;
            const float mult1 = inv_l1 * g1;
            /* Wave 34: Register-direct subwarp4 MMA epilogue (0 SMEM writes/reads, 0 syncwarp, STG.32). */
            constexpr int n_q8_head = HD >> 5; /* 2 or 4 */
            const size_t q8_r0 = (static_cast<size_t>(r0_m) * static_cast<size_t>(n_q) + static_cast<size_t>(qh_out)) * static_cast<size_t>(n_q8_head);
            const size_t q8_r1 = (static_cast<size_t>(r1_m) * static_cast<size_t>(n_q) + static_cast<size_t>(qh_out)) * static_cast<size_t>(n_q8_head);
#pragma unroll
            for (int sb = 0; sb < n_q8_head; ++sb) {
                float v0[8], v1[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int dt = sb * 4 + k;
                    v0[k * 2 + 0] = o_acc[h_q][dt][0] * mult0;
                    v0[k * 2 + 1] = o_acc[h_q][dt][1] * mult0;
                    v1[k * 2 + 0] = o_acc[h_q][dt][2] * mult1;
                    v1[k * 2 + 1] = o_acc[h_q][dt][3] * mult1;
                }
                ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                    v0, tid_in_grp, r0_m < M, out_q8 + q8_r0 + sb);
                ult::quant::subwarp4_quantize_q8_1_vec8_mma_prefill(
                    v1, tid_in_grp, r1_m < M, out_q8 + q8_r1 + sb);
            }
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
    const int gx_sc = (H + 63) / 64;
    const int gy_sc = (M + 63) / 64;
    if (gy_sc > 65535) return;
    const dim3 grid_sc(static_cast<unsigned int>(gx_sc), static_cast<unsigned int>(gy_sc));
    switch (L) {
        case 1: shortconv_gated_q8_1_ring_chunk_fixed_kernel<0><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 2: shortconv_gated_q8_1_ring_chunk_fixed_kernel<1><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 3: shortconv_gated_q8_1_ring_chunk_fixed_kernel<2><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 4: shortconv_gated_q8_1_ring_chunk_fixed_kernel<3><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 5: shortconv_gated_q8_1_ring_chunk_fixed_kernel<4><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 6: shortconv_gated_q8_1_ring_chunk_fixed_kernel<5><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 7: shortconv_gated_q8_1_ring_chunk_fixed_kernel<6><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        case 8: shortconv_gated_q8_1_ring_chunk_fixed_kernel<7><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, state, out_q8, base_pos, H, M); break;
        default: {
            const int gx = (H + 255) / 256;
            shortconv_gated_q8_1_ring_chunk_generic_kernel<<<gx, 256, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, L, M);
            return;
        }
    }
    if (gy_sc > 1 && L > 1) {
        const int gx_c = (H + 255) / 256;
        shortconv_commit_state_from_bcx_kernel<<<gx_c, 256, 0, s>>>(bcx, state, base_pos, H, L - 1, M);
    }
}

void launch_shortconv_gated_q8_1_ring_chunk_inout(
    const uint16_t* bcx,
    const float*    w_conv,
    const float*    state_in,
    float*          state_out,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             H,
    int             L,
    int             M,
    cudaStream_t    s
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0 || L <= 0 || !state_in || !state_out) return;
    if (state_in == state_out) {
        launch_shortconv_gated_q8_1_ring_chunk(bcx, w_conv, state_out, out_q8, base_pos, H, L, M, s);
        return;
    }
    /* Wave 31 Option 1: Gate vec4<2,64> strictly on L==3 && M>=1024 (1.214x cudaEvent win on LFM2 M=2048).
     * All other L in [1..8] use single-launch disjoint (state_in, state_out) on the low-reg 64t fixed kernel
     * (eliminates 2nd commit launch with ZERO register/CTA loss!). */
    const bool vec4_ok = (L == 3 && M >= 1024 && (H & 127) == 0 &&
                          ((reinterpret_cast<uintptr_t>(bcx) & 7u) == 0u) &&
                          (((reinterpret_cast<uintptr_t>(state_in) | reinterpret_cast<uintptr_t>(state_out)) & 15u) == 0u));
    if (vec4_ok) {
        const int gx_v = H >> 7;
        const int gy_v = (M + 63) / 64;
        if (gy_v <= 65535) {
            shortconv_gated_q8_1_ring_chunk_vec4_kernel<2, 64><<<dim3(gx_v, gy_v), 32, 0, s>>>(
                bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M);
            return;
        }
    }
    const int gx_sc = (H + 63) / 64;
    const int gy_sc = (M + 63) / 64;
    if (gy_sc <= 65535 && L >= 1 && L <= 8) {
        const dim3 grid_sc(static_cast<unsigned int>(gx_sc), static_cast<unsigned int>(gy_sc));
        switch (L) {
            case 1: shortconv_gated_q8_1_ring_chunk_fixed_kernel<0><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 2: shortconv_gated_q8_1_ring_chunk_fixed_kernel<1><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 3: shortconv_gated_q8_1_ring_chunk_fixed_kernel<2><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 4: shortconv_gated_q8_1_ring_chunk_fixed_kernel<3><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 5: shortconv_gated_q8_1_ring_chunk_fixed_kernel<4><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 6: shortconv_gated_q8_1_ring_chunk_fixed_kernel<5><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 7: shortconv_gated_q8_1_ring_chunk_fixed_kernel<6><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
            case 8: shortconv_gated_q8_1_ring_chunk_fixed_kernel<7><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state_in, state_out, out_q8, base_pos, H, M); break;
        }
        return;
    }
    if (L > 1) {
        cudaMemcpyAsync(state_out, state_in,
                        static_cast<size_t>(L - 1) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
    }
    launch_shortconv_gated_q8_1_ring_chunk(bcx, w_conv, state_out, out_q8, base_pos, H, L, M, s);
}

void launch_copy_conv_state_all(
    float* const* d_src_ptrs,
    float* const* d_dst_ptrs,
    int           n_conv,
    int           H,
    int           hist_len,
    cudaStream_t  s
) {
    if (n_conv <= 0 || H <= 0 || (H & 3) != 0 || hist_len <= 0 || !d_src_ptrs || !d_dst_ptrs) return;
    const int gx = ((H >> 2) + 255) / 256;
    copy_conv_state_all_kernel<<<dim3(gx, n_conv), 256, 0, s>>>(d_src_ptrs, d_dst_ptrs, n_conv, H, hist_len);
}

bool launch_gqa_prefill_flash_f16_q8_1(
    const uint16_t* q_bf16,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const uint16_t* attn_gate_bf16,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    int             swa_window,
    float           scale,
    int             M,
    cudaStream_t    s,
    int             kv_cap,
    int             kv_ring_mask,
    const float*    q_norm_w,
    const float2*   rope_lut,
    float           norm_eps
) {
    if (M <= 0 || max_ctx <= 0 || base_pos < 0 || base_pos + M > max_ctx || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return false;
    const int gy = (M + 7) / 8;
    const bool gqa_pair = (((n_q / n_kv) & 1) == 0);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(k_cache_f16) | reinterpret_cast<uintptr_t>(v_cache_f16)) & 15u) == 0u);
    const int gx = gqa_pair ? (n_q / 2) : n_q;
    if (hd == 64) {
        if (M >= 16 && aligned16) {
            if (M <= 128) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<64, 32, 32, false>);
                enable_max_smem_carveout_once_pf<1>(gqa_prefill_flash_tc_f16_q8_1_kernel<64, 32, 32, false>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<64, 32, 32, false><<<dim3(n_q, gy_tc), 64, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else {
                /* Wave 51A isolated A/B (20/20 wins, 0-ULP): tag 2 (kQHeadsLoop=1, 3 CTAs/SM)
                 * beats tag 15 (kQHeadsLoop=2, 2 CTAs/SM) by 1.4161x/1.2820x/1.0957x/1.0398x
                 * across M=512/1024/2048/4096 on HD=64 F16. Q8_0 tag 16 stays untouched. */
                constexpr size_t kSm = sizeof(FlashTcSmemU<64, 64, 64, false>);
                enable_max_smem_carveout_once_pf<2>(gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, false>, kSm);
                const int gy_tc = (M + 63) / 64;
                gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, false><<<dim3(n_q, gy_tc), 128, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            }
            return true;
        }
        if (q_norm_w || rope_lut) return false;
        if (gqa_pair && aligned16)       gqa_prefill_flash_f16_q8_1_kernel<64, true, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<64, true, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (aligned16)              gqa_prefill_flash_f16_q8_1_kernel<64, false, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else                             gqa_prefill_flash_f16_q8_1_kernel<64, false, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    } else if (hd == 128) {
        if (M >= 16 && aligned16) {
            if (M <= 128) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 32, 32, false>);
                enable_max_smem_carveout_once_pf<3>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 32, 32, false>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 32, 32, false><<<dim3(n_q, gy_tc), 64, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else if (M < 2048 && ((n_q / n_kv) % 4) == 0 && (n_q % 4) == 0) {
                /* Wave 57B: HD=128 F16 kQHeads=4 (free tag 18) for M<2048, mirroring Q8Kv tag 14. */
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, false>);
                enable_max_smem_carveout_once_pf<18>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false, 4>, kSm);
                const int gy_tc = (M + 15) / 16;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false, 4><<<dim3(n_q / 4, gy_tc), 128, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else if (((n_q / n_kv) % 2) == 0 && (n_q % 2) == 0) {
                /* Wave 56B: HD=128 F16 kQHeads=2 (free tag 17), mirroring W50D Q8Kv tag 9. */
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, false>);
                enable_max_smem_carveout_once_pf<17>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false, 2>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false, 2><<<dim3(n_q / 2, gy_tc), 128, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, false>);
                enable_max_smem_carveout_once_pf<4>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false>, kSm);
                const int gy_tc = (M + 63) / 64;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, false><<<dim3(n_q, gy_tc), 128, kSm, s>>>(
                    q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            }
            return true;
        }
        if (q_norm_w || rope_lut) return false;
        if (gqa_pair && aligned16)       gqa_prefill_flash_f16_q8_1_kernel<128, true, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<128, true, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (aligned16)              gqa_prefill_flash_f16_q8_1_kernel<128, false, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else                             gqa_prefill_flash_f16_q8_1_kernel<128, false, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, nullptr, nullptr, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    }
    return false;
}

bool launch_gqa_prefill_flash_q8_q8_1(
    const uint16_t* q_bf16,
    const int8_t*   k_cache_q8,
    const int8_t*   v_cache_q8,
    const uint16_t* k_scale,
    const uint16_t* v_scale,
    const uint16_t* attn_gate_bf16,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    int             swa_window,
    float           scale,
    int             M,
    cudaStream_t    s,
    int             kv_cap,
    int             kv_ring_mask,
    const float*    q_norm_w,
    const float2*   rope_lut,
    float           norm_eps
) {
    if (M <= 0 || max_ctx <= 0 || base_pos < 0 || base_pos + M > max_ctx ||
        n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || !k_scale || !v_scale) return false;
    const int gy = (M + 7) / 8;
    const bool gqa_pair = (((n_q / n_kv) & 1) == 0);
    const bool aligned8 = (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 7u) == 0u);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 15u) == 0u);
    const int gx = gqa_pair ? (n_q / 2) : n_q;
    if (hd == 64) {
        if (M >= 16 && aligned16) {
            if (M <= 128) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<64, 32, 32, true>);
                enable_max_smem_carveout_once_pf<5>(gqa_prefill_flash_tc_f16_q8_1_kernel<64, 32, 32, true>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<64, 32, 32, true><<<dim3(n_q, gy_tc), 64, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else if (M >= 2048 && gqa_pair && (n_q & 1) == 0) {
                /* Wave 52A isolated A/B (0-ULP): tag 6 (kQHeadsLoop=1, 3 CTAs/SM) beats tag 16
                 * by 1.8654x (5/5) at M=512 and 1.0880x (4/5) at M=1024; tag 16 wins M=4096 (0.9683x). */
                constexpr size_t kSm = sizeof(FlashTcSmemU<64, 64, 64, true>);
                enable_max_smem_carveout_once_pf<16>(gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, true, 1, 2>, kSm);
                const int gy_tc = (M + 63) / 64;
                gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, true, 1, 2><<<dim3(n_q / 2, gy_tc), 128, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else {
                constexpr size_t kSm = sizeof(FlashTcSmemU<64, 64, 64, true>);
                enable_max_smem_carveout_once_pf<6>(gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, true>, kSm);
                const int gy_tc = (M + 63) / 64;
                gqa_prefill_flash_tc_f16_q8_1_kernel<64, 64, 64, true><<<dim3(n_q, gy_tc), 128, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            }
            return true;
        }
        if (q_norm_w || rope_lut) return false;
        if (gqa_pair && aligned8)        gqa_prefill_flash_f16_q8_1_kernel<64, true, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<64, true, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (aligned8)               gqa_prefill_flash_f16_q8_1_kernel<64, false, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else                             gqa_prefill_flash_f16_q8_1_kernel<64, false, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    } else if (hd == 128) {
        if (M >= 16 && aligned16) {
            if (M <= 128) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 32, 32, true>);
                enable_max_smem_carveout_once_pf<7>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 32, 32, true>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 32, 32, true><<<dim3(n_q, gy_tc), 64, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else if (M < 2048 && ((n_q / n_kv) % 4) == 0 && (n_q % 4) == 0) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, true>);
                enable_max_smem_carveout_once_pf<14>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true, 4>, kSm);
                const int gy_tc = (M + 15) / 16;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true, 4><<<dim3(n_q / 4, gy_tc), 128, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else if (((n_q / n_kv) % 2) == 0 && (n_q % 2) == 0) {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, true>);
                enable_max_smem_carveout_once_pf<9>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true, 2>, kSm);
                const int gy_tc = (M + 31) / 32;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true, 2><<<dim3(n_q / 2, gy_tc), 128, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            } else {
                constexpr size_t kSm = sizeof(FlashTcSmemU<128, 64, 64, true>);
                enable_max_smem_carveout_once_pf<8>(gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true>, kSm);
                const int gy_tc = (M + 63) / 64;
                gqa_prefill_flash_tc_f16_q8_1_kernel<128, 64, 64, true><<<dim3(n_q, gy_tc), 128, kSm, s>>>(
                    q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask, q_norm_w, rope_lut, norm_eps);
            }
            return true;
        }
        if (q_norm_w || rope_lut) return false;
        if (gqa_pair && aligned8)        gqa_prefill_flash_f16_q8_1_kernel<128, true, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<128, true, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else if (aligned8)               gqa_prefill_flash_f16_q8_1_kernel<128, false, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        else                             gqa_prefill_flash_f16_q8_1_kernel<128, false, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, nullptr, nullptr, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M, kv_cap, kv_ring_mask);
        return true;
    }
    return false;
}

} /* namespace ult::runtime::ops */
