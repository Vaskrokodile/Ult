#include "ult/runtime/lfm_ops_prefill.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/q8_1.cuh"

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
    float*          __restrict__ state,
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
                r[k] = state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i];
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
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }

    if constexpr (HistLen > 0) {
        if (gridDim.y == 1u && by == 0) {
            const int cur_end = (((base_pos + M) % HistLen) + HistLen) % HistLen;
#pragma unroll
            for (int k = 0; k < HistLen; ++k) {
                const int slot = (cur_end + k) % HistLen;
                state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i] = r[k];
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
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 3. Tiled Flash-Style Causal GQA Prefill V2:
 *    - GqaPair=true: each warp processes 2 adjacent Q-heads sharing 1 KV head (2x fewer K/V reads!).
 *    - Bkv=64 for HD=64, Bkv=32 for HD=128 (both 16 KiB SMEM union with s_o[8][HD]).
 *    - 128-bit cp.async.cg.16 K/V staging + warp-uniform (dot > m_val) SFU guard. */
template <int HD, bool GqaPair, bool Aligned16>
__global__ __launch_bounds__(256, 3)
void gqa_prefill_flash_f16_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        scale,
    int                          M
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
    const size_t kv_u4_head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(kU4PerRow);
    const size_t kv_h2_head_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_ctx) * static_cast<size_t>(kH2);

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
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_f16);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache_f16);
    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache_f16);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache_f16);

    for (int t0 = t_min_cta; t0 < seq_len_hi; t0 += kBkv) {
        const int tile_len = min(kBkv, seq_len_hi - t0);
        if constexpr (Aligned16) {
            for (int idx = tid; idx < kStageU4; idx += 256) {
                const int tk = idx / kU4PerRow;
                const int c4 = idx - tk * kU4PerRow;
                if (tk < tile_len) {
                    const size_t off = kv_u4_head_base + static_cast<size_t>(t0 + tk) * kU4PerRow + c4;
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
                    const size_t off = kv_h2_head_base + static_cast<size_t>(t0 + tk) * kH2 + d2;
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
                gate = 1.0f / (1.0f + __expf(-gv));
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
                gate = 1.0f / (1.0f + __expf(-gv));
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
        case 1: shortconv_gated_q8_1_ring_chunk_fixed_kernel<0><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 2: shortconv_gated_q8_1_ring_chunk_fixed_kernel<1><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 3: shortconv_gated_q8_1_ring_chunk_fixed_kernel<2><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 4: shortconv_gated_q8_1_ring_chunk_fixed_kernel<3><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 5: shortconv_gated_q8_1_ring_chunk_fixed_kernel<4><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 6: shortconv_gated_q8_1_ring_chunk_fixed_kernel<5><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 7: shortconv_gated_q8_1_ring_chunk_fixed_kernel<6><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
        case 8: shortconv_gated_q8_1_ring_chunk_fixed_kernel<7><<<grid_sc, 64, 0, s>>>(bcx, w_conv, state, out_q8, base_pos, H, M); break;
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
    cudaStream_t    s
) {
    if (M <= 0 || max_ctx <= 0 || base_pos < 0 || base_pos + M > max_ctx || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return false;
    const int gy = (M + 7) / 8;
    const bool gqa_pair = (((n_q / n_kv) & 1) == 0);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(k_cache_f16) | reinterpret_cast<uintptr_t>(v_cache_f16)) & 15u) == 0u);
    const int gx = gqa_pair ? (n_q / 2) : n_q;
    if (hd == 64) {
        if (gqa_pair && aligned16)       gqa_prefill_flash_f16_q8_1_kernel<64, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<64, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else if (aligned16)              gqa_prefill_flash_f16_q8_1_kernel<64, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else                             gqa_prefill_flash_f16_q8_1_kernel<64, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        return true;
    } else if (hd == 128) {
        if (gqa_pair && aligned16)       gqa_prefill_flash_f16_q8_1_kernel<128, true, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else if (gqa_pair)               gqa_prefill_flash_f16_q8_1_kernel<128, true, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else if (aligned16)              gqa_prefill_flash_f16_q8_1_kernel<128, false, true><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        else                             gqa_prefill_flash_f16_q8_1_kernel<128, false, false><<<dim3(gx, gy), 256, 0, s>>>(q_bf16, k_cache_f16, v_cache_f16, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, M);
        return true;
    }
    return false;
}

} /* namespace ult::runtime::ops */
