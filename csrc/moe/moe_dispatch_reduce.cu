#include "ult/moe/moe_dispatch.cuh"
#include "ult/ult_c_api.h"
#include "ult/core/ult_math.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ult {
namespace moe {

__device__ __forceinline__ float moe_sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float moe_block_reduce_sum_256(float val, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = ult::warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = ult::warp_reduce_sum(tot);
        if (lane == 0) {
            smem[0] = tot;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float moe_block_reduce_max_256(float val, float* smem) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = ult::warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    float m = (tid < 8) ? smem[tid] : -1.0e38f;
    if (warp == 0) {
        m = ult::warp_reduce_max(m);
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    v = ult::finite_or_zero(v);
    const float amax  = ult::warp_reduce_max(fabsf(v));
    const float d_sc  = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = (q > 127) ? 127 : ((q < -127) ? -127 : q);

    int q_sum = q;
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 16);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 8);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 4);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 2);
    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 1);

    const unsigned int b0 = static_cast<unsigned int>(q & 0xFF);
    const unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);

    if ((lane & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        *reinterpret_cast<uint32_t*>(dst->qs + lane) = packed;
    }
    if (lane == 0) {
        dst->d_f16 = ult::f32_to_f16(d_sc);
        dst->s_f16 = ult::f32_to_f16(d_sc * static_cast<float>(q_sum));
    }
}

/* =========================================================================
 * Kernel 1: Exact Top-K Softmax Router (zero substitution, arbitrary E)
 * Grid: (num_tokens,), Block: (256,)
 * ========================================================================= */
__global__ void moe_topk_route_f32_kernel(
    const float* __restrict__ router_logits,
    int32_t*     __restrict__ topk_indices,
    float*       __restrict__ topk_weights,
    int                       num_experts,
    int                       top_k
) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* logits_row = router_logits + static_cast<int64_t>(tok) * static_cast<int64_t>(num_experts);
    int32_t*     ids_row    = topk_indices + static_cast<int64_t>(tok) * static_cast<int64_t>(top_k);
    float*       w_row      = topk_weights + static_cast<int64_t>(tok) * static_cast<int64_t>(top_k);

    __shared__ float   s_red_val[8];
    __shared__ int32_t s_red_idx[8];
    __shared__ int32_t s_picked[32];
    __shared__ float   s_picked_p[32];

    /* Step 1: Exact softmax denominator over all num_experts */
    const bool reg_fast = (num_experts <= 256);
    float my_v    = (reg_fast && tid < num_experts) ? __ldg(logits_row + tid) : -1.0e38f;
    bool  my_used = !(reg_fast && tid < num_experts);

    float local_max = -1.0e38f;
    if (reg_fast) {
        local_max = my_v;
    } else {
        for (int e = tid; e < num_experts; e += 256) {
            local_max = fmaxf(local_max, __ldg(logits_row + e));
        }
    }
    const float m_max = moe_block_reduce_max_256(local_max, s_red_val);

    float local_sum = 0.0f;
    if (reg_fast) {
        if (tid < num_experts) {
            local_sum = expf(my_v - m_max);
        }
    } else {
        for (int e = tid; e < num_experts; e += 256) {
            local_sum += expf(__ldg(logits_row + e) - m_max);
        }
    }
    const float sum_exp = moe_block_reduce_sum_256(local_sum, s_red_val);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    /* Step 2: Exact iterative parallel block-argmax (zero substitution, 0 global re-reads for E<=256) */
    for (int k = 0; k < top_k; ++k) {
        float   best_v = -1.0e38f;
        int32_t best_i = -1;

        if (reg_fast) {
            if (!my_used) {
                best_v = my_v;
                best_i = tid;
            }
        } else {
            for (int e = tid; e < num_experts; e += 256) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (s_picked[p] == e) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    const float v = __ldg(logits_row + e);
                    if (v > best_v || (v == best_v && (best_i < 0 || e < best_i))) {
                        best_v = v;
                        best_i = e;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red_val[warp] = best_v;
            s_red_idx[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float   bv = (lane < 8) ? s_red_val[lane] : -1.0e38f;
            int32_t bi = (lane < 8) ? s_red_idx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_picked[k]   = bi;
                s_picked_p[k] = expf(bv - m_max) * inv_sum;
            }
        }
        __syncthreads();
        if (reg_fast && tid == s_picked[k]) {
            my_used = true;
        }
    }

    /* Step 3: Renormalize Top-K weights to sum to 1.0 */
    if (tid == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            w_sum += s_picked_p[k];
        }
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(top_k));
        for (int k = 0; k < top_k; ++k) {
            ids_row[k] = s_picked[k];
            w_row[k]   = s_picked_p[k] * inv_w;
        }
    }
}

/* =========================================================================
 * Kernel 2: Zero-Sync 1-Warp Native / W2_G128 Expert Partition
 * Grid: (1,), Block: (32,)
 * ========================================================================= */
__global__ void moe_split_native_w2_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ is_native,
    int32_t*       __restrict__ nat_ids,
    int32_t*       __restrict__ nat_slot,
    int32_t*       __restrict__ d_n_nat,
    int32_t*       __restrict__ w2_ids,
    int32_t*       __restrict__ w2_slot,
    int32_t*       __restrict__ d_n_w2,
    int                         num_experts,
    int                         top_k
) {
    const int  lane   = static_cast<int>(threadIdx.x);
    const bool active = (lane < top_k);

    int32_t eid = -1;
    bool    nat = false;
    if (active) {
        eid = __ldg(topk_ids + lane);
        if (eid >= 0 && eid < num_experts) {
            nat = (__ldg(is_native + eid) != 0u);
        }
    }

    const unsigned int nat_mask   = __ballot_sync(0xffffffffu, active && nat);
    const unsigned int w2_mask    = __ballot_sync(0xffffffffu, active && !nat);
    const unsigned int lower_mask = (1u << static_cast<unsigned int>(lane)) - 1u;

    if (active) {
        if (nat) {
            const int pos = __popc(nat_mask & lower_mask);
            nat_ids[pos]  = eid;
            nat_slot[pos] = lane;
        } else {
            const int pos = __popc(w2_mask & lower_mask);
            w2_ids[pos]   = eid;
            w2_slot[pos]  = lane;
        }
    }

    if (lane == 0) {
        d_n_nat[0] = __popc(nat_mask);
        d_n_w2[0]  = __popc(w2_mask);
    }
}

/* =========================================================================
 * Kernel 3: Fused Split-Reduce + Gated Shared Expert + HC Combine + Next RMSNorm
 *           (+ Optional BlockQ8_1 Quantization Epilogue)
 * Grid: (hc,), Block: (256,)
 * ========================================================================= */
__global__ void moe_reduce_hc_rmsnorm_kernel(
    const uint16_t* __restrict__ nat_down,
    const int32_t*  __restrict__ nat_slot,
    const int32_t*  __restrict__ d_n_nat,
    const uint16_t* __restrict__ w2_down,
    const int32_t*  __restrict__ w2_slot,
    const int32_t*  __restrict__ d_n_w2,
    const float*    __restrict__ topk_weights,
    const uint16_t* __restrict__ sh_down,
    const float*    __restrict__ sh_gate_w,
    const uint16_t* __restrict__ cur_bf16,
    uint16_t*       __restrict__ res_hc,
    const float*    __restrict__ ffn_inject,
    const uint16_t* __restrict__ next_w_norm,
    uint16_t*       __restrict__ out_xn,
    BlockQ8_1*      __restrict__ out_xn_q8_1,
    int                          top_k,
    int                          n_embd,
    float                        eps
) {
    const int s    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_nat_w[32];
    __shared__ float s_w2_w[32];
    __shared__ int   s_n_nat;
    __shared__ int   s_n_w2;

    if (tid == 0) {
        int nn = __ldg(d_n_nat);
        int nw = __ldg(d_n_w2);
        if (nn < 0) nn = 0;
        if (nn > top_k) nn = top_k;
        if (nw < 0) nw = 0;
        if (nw > top_k) nw = top_k;
        s_n_nat = nn;
        s_n_w2  = nw;
    }
    __syncthreads();

    const int n_nat = s_n_nat;
    const int n_w2  = s_n_w2;

    if (tid < n_nat) {
        const int slot = __ldg(nat_slot + tid);
        s_nat_w[tid] = __ldg(topk_weights + slot);
    }
    if (tid < n_w2) {
        const int slot = __ldg(w2_slot + tid);
        s_w2_w[tid] = __ldg(topk_weights + slot);
    }

    /* Optional gated shared expert scalar gate = sigmoid(dot(sh_gate_w, cur_bf16)) */
    const bool has_shared = (sh_down != nullptr) && (sh_gate_w != nullptr) && (cur_bf16 != nullptr);
    float sh_dot_local = 0.0f;
    if (has_shared) {
        for (int d = tid; d < n_embd; d += 256) {
            sh_dot_local = fmaf(__ldg(sh_gate_w + d), ult::bf16_to_f32(__ldg(cur_bf16 + d)), sh_dot_local);
        }
    }
    /* Unconditional block reduction so __syncthreads() is never in a divergent branch */
    const float sh_dot  = moe_block_reduce_sum_256(sh_dot_local, s_red);
    const float sh_gate = has_shared ? moe_sigmoid_exact(sh_dot) : 0.0f;

    const float     w_inj    = 2.0f * moe_sigmoid_exact(__ldg(ffn_inject + s));
    uint16_t*       res_row  = res_hc + static_cast<int64_t>(s) * static_cast<int64_t>(n_embd);

    /* Pass 1: Fused split-reduce + HC post-combine + accumulate sum_sq for next RMSNorm */
    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        for (int i = 0; i < n_nat; ++i) {
            const float v = ult::bf16_to_f32(__ldg(
                nat_down + static_cast<int64_t>(i) * static_cast<int64_t>(n_embd) + d));
            acc = fmaf(s_nat_w[i], v, acc);
        }
        for (int i = 0; i < n_w2; ++i) {
            const float v = ult::bf16_to_f32(__ldg(
                w2_down + static_cast<int64_t>(i) * static_cast<int64_t>(n_embd) + d));
            acc = fmaf(s_w2_w[i], v, acc);
        }
        if (has_shared) {
            acc = fmaf(sh_gate, ult::bf16_to_f32(__ldg(sh_down + d)), acc);
        }

        const float r_old = ult::bf16_to_f32(res_row[d]);
        const float r_new = fmaf(acc, w_inj, r_old);
        const uint16_t r_bf16 = ult::f32_to_bf16(r_new);
        res_row[d] = r_bf16;

        const float r_q = ult::bf16_to_f32(r_bf16);
        sum_sq = fmaf(r_q, r_q, sum_sq);
    }

    const float total_sq = moe_block_reduce_sum_256(sum_sq, s_red);

    /* Pass 2: Optional next-layer RMSNorm + BlockQ8_1 epilogue */
    if (next_w_norm != nullptr && out_xn != nullptr) {
        const float     inv_rms = rsqrtf(total_sq / static_cast<float>(n_embd) + eps);
        const uint16_t* w_row   = next_w_norm + static_cast<int64_t>(s) * static_cast<int64_t>(n_embd);
        uint16_t*       xn_row  = out_xn + static_cast<int64_t>(s) * static_cast<int64_t>(n_embd);
        const bool      do_q8   = (out_xn_q8_1 != nullptr) && ((n_embd & 31) == 0);
        BlockQ8_1*      q8_row  = do_q8
            ? (out_xn_q8_1 + static_cast<int64_t>(s) * static_cast<int64_t>(n_embd >> 5))
            : nullptr;

        for (int d_base = 0; d_base < n_embd; d_base += 256) {
            const int d = d_base + tid;
            float xn_val = 0.0f;
            if (d < n_embd) {
                const float r_val = ult::bf16_to_f32(res_row[d]);
                const float w_val = ult::bf16_to_f32(__ldg(w_row + d));
                xn_val = r_val * inv_rms * w_val;
                const uint16_t xn_bf16 = ult::f32_to_bf16(xn_val);
                xn_row[d] = xn_bf16;
                xn_val = ult::bf16_to_f32(xn_bf16);
            }
            if (do_q8 && (d_base + (tid & ~31)) < n_embd) {
                warp_quantize_q8_1(xn_val, lane, q8_row + (d >> 5));
            }
        }
    }
}

} /* namespace moe */
} /* namespace ult */

extern "C" {

ULT_API ult_status_t ult_moe_topk_route_f32(
    const float* router_logits,
    int32_t*     topk_indices,
    float*       topk_weights,
    int          num_tokens,
    int          num_experts,
    int          top_k,
    void*        stream
) {
    if (!router_logits || !topk_indices || !topk_weights) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts || top_k > 32) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens), 1u, 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::moe_topk_route_f32_kernel<<<grid, block, 0, cu_stream>>>(
        router_logits, topk_indices, topk_weights, num_experts, top_k);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_moe_split_native_w2(
    const int32_t* topk_ids,
    const uint8_t* is_native,
    int32_t*       nat_ids,
    int32_t*       nat_slot,
    int32_t*       d_n_nat,
    int32_t*       w2_ids,
    int32_t*       w2_slot,
    int32_t*       d_n_w2,
    int            num_experts,
    int            top_k,
    void*          stream
) {
    if (!topk_ids || !is_native || !nat_ids || !nat_slot || !d_n_nat ||
        !w2_ids || !w2_slot || !d_n_w2) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_experts <= 0 || top_k <= 0 || top_k > 32) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ult::moe::moe_split_native_w2_kernel<<<dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0, cu_stream>>>(
        topk_ids, is_native, nat_ids, nat_slot, d_n_nat,
        w2_ids, w2_slot, d_n_w2, num_experts, top_k);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ULT_API ult_status_t ult_moe_reduce_hc_rmsnorm(
    const uint16_t* nat_down,
    const int32_t*  nat_slot,
    const int32_t*  d_n_nat,
    const uint16_t* w2_down,
    const int32_t*  w2_slot,
    const int32_t*  d_n_w2,
    const float*    topk_weights,
    const uint16_t* sh_down,
    const float*    sh_gate_w,
    const uint16_t* cur_bf16,
    uint16_t*       res_hc,
    const float*    ffn_inject,
    const uint16_t* next_w_norm,
    uint16_t*       out_xn,
    BlockQ8_1*      out_xn_q8_1,
    int             hc,
    int             top_k,
    int             n_embd,
    float           eps,
    void*           stream
) {
    if (!nat_down || !nat_slot || !d_n_nat || !w2_down || !w2_slot || !d_n_w2 ||
        !topk_weights || !res_hc || !ffn_inject) {
        return ULT_ERR_INVALID_ARG;
    }
    if (hc <= 0 || top_k <= 0 || top_k > 32 || n_embd <= 0 || eps < 0.0f || !std::isfinite(eps)) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(hc), 1u, 1u);
    const dim3 block(256u, 1u, 1u);

    ult::moe::moe_reduce_hc_rmsnorm_kernel<<<grid, block, 0, cu_stream>>>(
        nat_down, nat_slot, d_n_nat, w2_down, w2_slot, d_n_w2,
        topk_weights, sh_down, sh_gate_w, cur_bf16,
        res_hc, ffn_inject, next_w_norm, out_xn, out_xn_q8_1,
        top_k, n_embd, eps);

    return (cudaGetLastError() == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* extern "C" */
