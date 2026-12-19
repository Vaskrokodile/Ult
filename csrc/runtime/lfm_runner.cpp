#include "ult/runtime/lfm_runner.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ult/core/ult_math.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/ult_c_api.h"

namespace ult::runtime::ops {
void launch_embed_lookup_q6k_soa(const uint8_t* embd_soa, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, size_t row_stride, cudaStream_t s);
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_postnorm_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w_post, const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_shortconv_gated_q8_1_ring(const uint16_t* bcx, const float* w, float* st, BlockQ8_1* out_q8, const int32_t* d_pos, int H, int L, cudaStream_t s);
void launch_qk_norm_rope_lut_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s);
void launch_gqa_splitk_f16_q8_1(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s);
void launch_fused_qkv_gate_gemv(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa, const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate, int K, cudaStream_t s);
void launch_q4k_swiglu_q8_1(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, BlockQ8_1* out_q8, int M, int K, cudaStream_t s);
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s);
void launch_argmax_stage2(const float* part_val, const int32_t* part_idx, int32_t* out_tok, int32_t* d_pos, int32_t* d_tok_in_chain, int32_t* d_gen_ring, int32_t* d_gen_idx, int gen_ring_cap, int n_parts, cudaStream_t s);
} /* namespace ult::runtime::ops */

namespace ult::runtime {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void* build_rope_lut_gpu(int max_ctx, int head_dim, float freq_base, const float* freq_factors,
                                std::vector<void*>& allocs, size_t& vram_bytes) {
    const int half = head_dim / 2;
    std::vector<float2> host_lut(static_cast<size_t>(max_ctx) * static_cast<size_t>(half));
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const double base_f = std::pow(static_cast<double>(freq_base),
                                       -static_cast<double>(2 * i) / static_cast<double>(head_dim));
        const double div = (freq_factors != nullptr && freq_factors[i] != 0.0f)
                               ? static_cast<double>(freq_factors[i])
                               : 1.0;
        inv_freq[static_cast<size_t>(i)] = base_f / div;
    }
    for (int p = 0; p < max_ctx; ++p) {
        float2* row = host_lut.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[static_cast<size_t>(i)];
            row[i] = make_float2(static_cast<float>(std::cos(ang)),
                                 static_cast<float>(std::sin(ang)));
        }
    }
    const size_t bytes = host_lut.size() * sizeof(float2);
    void* dp = nullptr;
    if (cudaMalloc(&dp, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(dp, host_lut.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dp);
        return nullptr;
    }
    allocs.push_back(dp);
    vram_bytes += bytes;
    return dp;
}

} /* namespace */

LfmRunner::~LfmRunner() {
    if (gexec_chain_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_chain_));
    if (graph_chain_) cudaGraphDestroy(static_cast<cudaGraph_t>(graph_chain_));
    if (gexec_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_));
    if (graph_) cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
    for (void* p : owned_allocs_) {
        if (p) cudaFree(p);
    }
    owned_allocs_.clear();
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

void* LfmRunner::upload_tensor(const std::string& name, GgmlType* out_type, bool required, bool repack_q6k_soa) {
    const GgufTensor* t = gguf_.find_tensor(name);
    if (!t) {
        if (required) std::fprintf(stderr, "[LfmRunner] Missing required tensor: %s\n", name.c_str());
        return nullptr;
    }
    if (repack_q6k_soa && t->type == GgmlType::Q6_K && t->dims.size() == 2) {
        const int K = static_cast<int>(t->dims[0]);
        const int M = static_cast<int>(t->dims[1]);
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        if (stride == 0) return nullptr;
        const size_t soa_bytes = stride * static_cast<size_t>(M);
        std::vector<uint8_t> tmp(soa_bytes);
        if (ult_quant_repack_q6k_to_soa(reinterpret_cast<const BlockQ6_K*>(t->data),
                                        tmp.data(), M, K) != ULT_OK) {
            return nullptr;
        }
        void* dp = nullptr;
        if (cudaMalloc(&dp, soa_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[LfmRunner] OOM allocating Q6_K_SoA %s (%zu bytes)\n", name.c_str(), soa_bytes);
            return nullptr;
        }
        if (cudaMemcpy(dp, tmp.data(), soa_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(dp);
            return nullptr;
        }
        vram_bytes_ += soa_bytes;
        owned_allocs_.push_back(dp);
        if (out_type) *out_type = t->type;
        return dp;
    }
    void* dp = nullptr;
    if (cudaMalloc(&dp, t->byte_size) != cudaSuccess) {
        std::fprintf(stderr, "[LfmRunner] OOM allocating %s (%zu bytes)\n", name.c_str(), t->byte_size);
        return nullptr;
    }
    if (cudaMemcpy(dp, t->data, t->byte_size, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dp);
        return nullptr;
    }
    vram_bytes_ += t->byte_size;
    owned_allocs_.push_back(dp);
    if (out_type) *out_type = t->type;
    return dp;
}

bool LfmRunner::load(const std::string& gguf_path, int max_ctx) {
    const auto t0 = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;

    if (max_ctx <= 1) {
        std::fprintf(stderr, "[LfmRunner] max_ctx must be > 1 (got %d)\n", max_ctx);
        return false;
    }
    if (!gguf_.open(gguf_path)) return false;
    cfg_ = gguf_.config();
    if (cfg_.n_layers <= 0 || cfg_.n_embd <= 0 || cfg_.n_ff <= 0 || cfg_.vocab_size <= 0 ||
        (cfg_.n_embd % 256) != 0 || (cfg_.n_ff % 256) != 0 ||
        cfg_.n_head <= 0 || cfg_.head_dim <= 0 || cfg_.head_dim > 128) {
        std::fprintf(stderr, "[LfmRunner] Invalid model config in %s (head_dim=%d)\n",
                     gguf_path.c_str(), cfg_.head_dim);
        return false;
    }

    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) return false;
    stream_ = st;

    d_embd_soa_ = static_cast<uint8_t*>(upload_tensor("token_embd.weight", &embd_t_, true, true));
    if (!d_embd_soa_ || embd_t_ != GgmlType::Q6_K) {
        std::fprintf(stderr, "[LfmRunner] Expected Q6_K token_embd.weight\n");
        return false;
    }
    embd_stride_ = ult_quant_q6k_soa_row_stride(cfg_.n_embd);

    GgmlType norm_t = GgmlType::F32;
    d_out_norm_ = static_cast<float*>(upload_tensor("output_norm.weight", &norm_t, false, false));
    if (!d_out_norm_) {
        d_out_norm_ = static_cast<float*>(upload_tensor("token_embd_norm.weight", &norm_t, true, false));
    }
    if (!d_out_norm_) return false;

    /* Precompute RoPE LUTs (ground truth from actual-cpp/src/models/lfm3.cpp):
     *   - Full attention layers: rope_freq_base + optional rope_freqs.weight divisor.
     *   - SWA layers: rope_freq_base_swa with NO rope_freqs.weight divisor. */
    const GgufTensor* rf = gguf_.find_tensor("rope_freqs.weight");
    const float* rf_ptr = nullptr;
    if (rf && rf->type == GgmlType::F32 && rf->dims.size() == 1 && rf->dims[0] == cfg_.head_dim / 2) {
        rf_ptr = reinterpret_cast<const float*>(rf->data);
    }
    d_rope_full_ = build_rope_lut_gpu(max_ctx_, cfg_.head_dim, cfg_.rope_freq_base, rf_ptr, owned_allocs_, vram_bytes_);
    if (!d_rope_full_) return false;

    bool any_swa = false;
    for (bool b : cfg_.is_swa) if (b) any_swa = true;
    if (any_swa && cfg_.sliding_window > 0) {
        d_rope_swa_ = build_rope_lut_gpu(max_ctx_, cfg_.head_dim, cfg_.rope_freq_base_swa, nullptr, owned_allocs_, vram_bytes_);
        if (!d_rope_swa_) return false;
    }

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    const int H = cfg_.n_embd;
    const int L = cfg_.conv_l_cache;

    auto alloc_zero = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        cudaMemset(p, 0, bytes);
        owned_allocs_.push_back(p);
        vram_bytes_ += bytes;
        return p;
    };

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const int n_kv = (l < static_cast<int>(cfg_.n_head_kv.size())) ? cfg_.n_head_kv[static_cast<size_t>(l)] : 0;
        lw.is_attn = (n_kv > 0);
        lw.is_swa  = lw.is_attn && (l < static_cast<int>(cfg_.is_swa.size())) && cfg_.is_swa[static_cast<size_t>(l)];

        lw.attn_norm = static_cast<float*>(upload_tensor(pfx + "attn_norm.weight", nullptr, true, false));
        lw.ffn_norm  = static_cast<float*>(upload_tensor(pfx + "ffn_norm.weight",  nullptr, true, false));
        if (cfg_.has_post_norms) {
            lw.post_attn_norm = static_cast<float*>(upload_tensor(pfx + "post_attention_norm.weight", nullptr, false, false));
            lw.post_ffw_norm  = static_cast<float*>(upload_tensor(pfx + "post_ffw_norm.weight", nullptr, false, false));
        }

        if (lw.is_attn) {
            if (n_kv <= 0 || cfg_.n_head < n_kv || (cfg_.n_head % n_kv) != 0) {
                std::fprintf(stderr, "[LfmRunner] Invalid GQA ratio n_head=%d n_kv=%d at layer %d\n",
                             cfg_.n_head, n_kv, l);
                return false;
            }
            lw.wq     = upload_tensor(pfx + "attn_q.weight", &lw.wq_t, true, true);
            lw.wk     = upload_tensor(pfx + "attn_k.weight", &lw.wk_t, true, true);
            lw.wv     = upload_tensor(pfx + "attn_v.weight", &lw.wv_t, true, true);
            lw.wo     = upload_tensor(pfx + "attn_output.weight", &lw.wo_t, true, true);
            lw.q_norm = static_cast<float*>(upload_tensor(pfx + "attn_q_norm.weight", nullptr, true, false));
            lw.k_norm = static_cast<float*>(upload_tensor(pfx + "attn_k_norm.weight", nullptr, true, false));
            lw.wgate  = upload_tensor(pfx + "attn_gate.weight", &lw.wgate_t, false, true);
            const size_t kv_bytes = static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv) *
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
            lw.k_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
            lw.v_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm || !lw.k_cache || !lw.v_cache) {
                return false;
            }
        } else {
            lw.conv_w   = static_cast<float*>(upload_tensor(pfx + "shortconv.conv.weight", nullptr, true, false));
            lw.conv_in  = upload_tensor(pfx + "shortconv.in_proj.weight", &lw.conv_in_t, true, true);
            lw.conv_out = upload_tensor(pfx + "shortconv.out_proj.weight", &lw.conv_out_t, true, true);
            const size_t st_bytes = static_cast<size_t>(std::max(1, L - 1)) * static_cast<size_t>(H) * sizeof(float);
            lw.conv_state = static_cast<float*>(alloc_zero(st_bytes));
            if (!lw.conv_w || !lw.conv_in || !lw.conv_out || !lw.conv_state) return false;
        }

        lw.ffn_gate = upload_tensor(pfx + "ffn_gate.weight", &lw.fg_t, true, true);
        lw.ffn_up   = upload_tensor(pfx + "ffn_up.weight",   &lw.fu_t, true, true);
        lw.ffn_down = upload_tensor(pfx + "ffn_down.weight", &lw.fd_t, true, true);
        if (!lw.attn_norm || !lw.ffn_norm || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) return false;
    }

    const int max_tmp = std::max(3 * H, cfg_.n_ff);
    d_x_          = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_tmp_        = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(max_tmp) * 2));
    d_q_          = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_k_          = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_v_          = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_gate_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.n_head) * 2));
    d_ff_         = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.n_ff) * 2));
    d_logits_     = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.vocab_size) * 2));
    d_xq8_        = static_cast<BlockQ8_1*>(alloc_zero(static_cast<size_t>((max_tmp + 31) / 32) * sizeof(BlockQ8_1)));
    d_ff_q8_      = static_cast<BlockQ8_1*>(alloc_zero(static_cast<size_t>((max_tmp + 31) / 32) * sizeof(BlockQ8_1)));
    d_attn_acc_   = static_cast<float*>(alloc_zero(static_cast<size_t>(cfg_.n_head) * kAttnSplits * static_cast<size_t>(cfg_.head_dim) * sizeof(float)));
    d_attn_m_     = static_cast<float*>(alloc_zero(static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float)));
    d_attn_l_     = static_cast<float*>(alloc_zero(static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float)));
    d_pos_        = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_tok_in_     = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_tok_out_    = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_argmax_val_ = static_cast<float*>(alloc_zero(kLmHeadBlocks * sizeof(float)));
    d_argmax_idx_ = static_cast<int32_t*>(alloc_zero(kLmHeadBlocks * sizeof(int32_t)));
    d_gen_ring_   = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(kGenRingCap) * sizeof(int32_t)));
    d_gen_idx_    = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    if (!d_x_ || !d_tmp_ || !d_q_ || !d_k_ || !d_v_ || !d_gate_ || !d_ff_ || !d_logits_ ||
        !d_xq8_ || !d_ff_q8_ || !d_attn_acc_ || !d_attn_m_ || !d_attn_l_ || !d_pos_ || !d_tok_in_ ||
        !d_tok_out_ || !d_argmax_val_ || !d_argmax_idx_ || !d_gen_ring_ || !d_gen_idx_) {
        std::fprintf(stderr, "[LfmRunner] OOM allocating scratch buffers\n");
        return false;
    }

    if (!build_decode_graph()) {
        std::fprintf(stderr, "[LfmRunner] Warning: CUDA Graph capture failed; falling back to eager\n");
    }

    const auto t1 = std::chrono::steady_clock::now();
    load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

void LfmRunner::reset_state() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    host_pos_ = 0;
    cudaMemsetAsync(d_pos_, 0, sizeof(int32_t), st);
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& lw = layers_[l];
        if (!lw.is_attn && lw.conv_state) {
            const size_t sb = static_cast<size_t>(std::max(1, cfg_.conv_l_cache - 1)) * static_cast<size_t>(cfg_.n_embd) * sizeof(float);
            cudaMemsetAsync(lw.conv_state, 0, sb, st);
        }
    }
    cudaStreamSynchronize(st);
}

bool LfmRunner::launch_gemv(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int M, int K) {
    ult_status_t rc = ULT_ERR_UNSUPPORTED;
    switch (t) {
        case GgmlType::Q4_K:
            rc = ult_quant_gemv_q4k(static_cast<const BlockQ4_K*>(w), x_q8, out, M, K, stream_);
            break;
        case GgmlType::Q5_K:
            rc = ult_quant_gemv_q5k(static_cast<const BlockQ5_K*>(w), x_q8, out, M, K, stream_);
            break;
        case GgmlType::Q6_K:
            rc = ult_quant_gemv_q6k_soa(static_cast<const uint8_t*>(w), x_q8, out, M, K, stream_);
            break;
        default:
            return false;
    }
    return rc == ULT_OK;
}

bool LfmRunner::record_decode_ops(bool chain_gpu) {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int H = cfg_.n_embd;
    const int I = cfg_.n_ff;
    const int n_q = cfg_.n_head;
    const int hd = cfg_.head_dim;
    const float eps = cfg_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    /* 1. Embedding lookup straight from Q6_K_SoA table. */
    ops::launch_embed_lookup_q6k_soa(d_embd_soa_, d_tok_in_, d_x_, H, cfg_.vocab_size, embd_stride_, st);

    bool pending_add = false;
    const float* pending_post_norm = nullptr;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];

        /* Fuse previous layer's optional post_ffw_norm + residual add into this layer's attn RMSNorm+Q8_1! */
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, pending_post_norm, lw.attn_norm, d_x_, d_xq8_, H, eps, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, lw.attn_norm, d_x_, d_xq8_, H, eps, st);
            }
            pending_add = false;
            pending_post_norm = nullptr;
        } else {
            ops::launch_rmsnorm_f32w_q8_1(d_x_, lw.attn_norm, d_xq8_, H, eps, st);
        }

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            const bool can_fuse_qkv = (lw.wq_t == GgmlType::Q4_K && lw.wk_t == GgmlType::Q4_K &&
                                       (lw.wv_t == GgmlType::Q4_K || lw.wv_t == GgmlType::Q6_K) &&
                                       (!lw.wgate || lw.wgate_t == GgmlType::Q4_K));
            if (can_fuse_qkv) {
                ops::launch_fused_qkv_gate_gemv(
                    static_cast<const BlockQ4_K*>(lw.wq),
                    static_cast<const BlockQ4_K*>(lw.wk),
                    lw.wv,
                    (lw.wv_t == GgmlType::Q6_K) ? 1 : 0,
                    static_cast<const BlockQ4_K*>(lw.wgate),
                    d_xq8_, d_q_, d_k_, d_v_, lw.wgate ? d_gate_ : nullptr,
                    n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, st);
            } else {
                if (!launch_gemv(lw.wq, lw.wq_t, d_xq8_, d_q_, n_q * hd, H)) return false;
                if (!launch_gemv(lw.wk, lw.wk_t, d_xq8_, d_k_, n_kv * hd, H)) return false;
                if (!launch_gemv(lw.wv, lw.wv_t, d_xq8_, d_v_, n_kv * hd, H)) return false;
                if (lw.wgate) {
                    if (!launch_gemv(lw.wgate, lw.wgate_t, d_xq8_, d_gate_, n_q, H)) return false;
                }
            }
            const float2* rope_lut = static_cast<const float2*>((lw.is_swa && d_rope_swa_) ? d_rope_swa_ : d_rope_full_);
            ops::launch_qk_norm_rope_lut_kv(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, rope_lut,
                                            lw.k_cache, lw.v_cache, d_pos_, max_ctx_, n_q, n_kv, hd, eps, st);
            const int swa_win = lw.is_swa ? cfg_.sliding_window : 0;
            ops::launch_gqa_splitk_f16_q8_1(d_q_, lw.k_cache, lw.v_cache, d_attn_acc_, d_attn_m_, d_attn_l_,
                                            lw.wgate ? d_gate_ : nullptr, d_xq8_, d_pos_, n_q, n_kv, hd,
                                            swa_win, attn_scale, st);
            if (!launch_gemv(lw.wo, lw.wo_t, d_xq8_, d_tmp_, H, H)) return false;
        } else {
            if (!launch_gemv(lw.conv_in, lw.conv_in_t, d_xq8_, d_tmp_, 3 * H, H)) return false;
            ops::launch_shortconv_gated_q8_1_ring(d_tmp_, lw.conv_w, lw.conv_state, d_xq8_, d_pos_, H, cfg_.conv_l_cache, st);
            if (!launch_gemv(lw.conv_out, lw.conv_out_t, d_xq8_, d_tmp_, H, H)) return false;
        }

        /* Fuse optional post_attn_norm + residual + FFN RMSNorm + Q8_1 in 1 launch! */
        if (lw.post_attn_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, lw.post_attn_norm, lw.ffn_norm, d_x_, d_xq8_, H, eps, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, lw.ffn_norm, d_x_, d_xq8_, H, eps, st);
        }

        /* SwiGLU FFN: fused 1-launch Q4_K Gate+Up+SwiGLU -> Direct BlockQ8_1 (separate d_ff_q8_!). */
        BlockQ8_1* ffn_down_in = d_ff_q8_;
        if (lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K) {
            ops::launch_q4k_swiglu_q8_1(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                        static_cast<const BlockQ4_K*>(lw.ffn_up),
                                        d_xq8_, d_ff_q8_, I, H, st);
        } else {
            if (!launch_gemv(lw.ffn_gate, lw.fg_t, d_xq8_, d_tmp_, I, H)) return false;
            if (!launch_gemv(lw.ffn_up,   lw.fu_t, d_xq8_, d_ff_,  I, H)) return false;
            ops::launch_silu_mul_bf16(d_ff_, d_tmp_, I, st);
            if (ult_quantize_bf16_to_q8_1(d_ff_, d_ff_q8_, 1, I, stream_) != ULT_OK) return false;
        }
        if (!launch_gemv(lw.ffn_down, lw.fd_t, ffn_down_in, d_tmp_, H, I)) return false;

        pending_add = true;
        pending_post_norm = lw.post_ffw_norm;
    }

    if (pending_add) {
        if (pending_post_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, pending_post_norm, d_out_norm_, d_x_, d_xq8_, H, eps, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, d_out_norm_, d_x_, d_xq8_, H, eps, st);
        }
    } else {
        ops::launch_rmsnorm_f32w_q8_1(d_x_, d_out_norm_, d_xq8_, H, eps, st);
    }

    /* Fused Q6_K_SoA LM-Head + Stage-1 Argmax (128 CTAs -> skips argmax_stage1 & HBM re-read!). */
    if (ult_quant_gemv_q6k_soa_argmax_stage1(
            d_embd_soa_, d_xq8_,
            chain_gpu ? nullptr : d_logits_,
            d_argmax_val_, d_argmax_idx_,
            cfg_.vocab_size, H, stream_) != ULT_OK) {
        return false;
    }
    ops::launch_argmax_stage2(
        d_argmax_val_, d_argmax_idx_, d_tok_out_, d_pos_,
        chain_gpu ? d_tok_in_ : nullptr,
        chain_gpu ? d_gen_ring_ : nullptr,
        chain_gpu ? d_gen_idx_ : nullptr,
        kGenRingCap,
        kLmHeadBlocks,
        st);
    return cudaGetLastError() == cudaSuccess;
}

bool LfmRunner::build_decode_graph() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    auto capture_one = [&](bool chain_gpu, void*& out_g, void*& out_ge) -> bool {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        const bool ok_ops = record_decode_ops(chain_gpu);
        const cudaError_t end_err = cudaStreamEndCapture(st, &g);
        if (!ok_ops || end_err != cudaSuccess || !g) {
            if (g) cudaGraphDestroy(g);
            return false;
        }
        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess || !ge) {
            cudaGraphDestroy(g);
            return false;
        }
        out_g  = g;
        out_ge = ge;
        return true;
    };
    if (!capture_one(false, graph_, gexec_)) return false;
    return capture_one(true, graph_chain_, gexec_chain_);
}

int32_t LfmRunner::step_token(int32_t token_id, bool use_graph) {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    if (host_pos_ >= max_ctx_ - 1) return cfg_.eos_id;
    if (cudaMemcpyAsync(d_tok_in_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return cfg_.eos_id;
    }
    if (use_graph && gexec_) {
        if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_), st) != cudaSuccess) return cfg_.eos_id;
    } else {
        if (!record_decode_ops(false)) return cfg_.eos_id;
    }
    int32_t next_tok = 0;
    if (cudaMemcpyAsync(&next_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return cfg_.eos_id;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return cfg_.eos_id;
    ++host_pos_;
    return next_tok;
}

int32_t LfmRunner::generate_greedy_async(int32_t first_tok, int n_gen, std::vector<int32_t>& out_tokens, int chunk_size) {
    out_tokens.clear();
    if (n_gen <= 0) return first_tok;
    if (!gexec_chain_) {
        int32_t tok = first_tok;
        for (int i = 0; i < n_gen; ++i) {
            out_tokens.push_back(tok);
            tok = step_token(tok, true);
            if (chunk_size > 0 && tok == cfg_.eos_id) break;
        }
        return tok;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    if (cudaMemcpyAsync(d_tok_in_, &first_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return cfg_.eos_id;
    }

    const int eff_chunk = (chunk_size > 0) ? std::min(chunk_size, kGenRingCap) : std::min(n_gen, kGenRingCap);
    std::vector<int32_t> h_ring(static_cast<size_t>(eff_chunk));
    out_tokens.reserve(static_cast<size_t>(n_gen));

    int32_t cur_tok = first_tok;
    int produced = 0;
    while (produced < n_gen && host_pos_ < max_ctx_ - 1) {
        const int batch = std::min({eff_chunk, n_gen - produced, max_ctx_ - 1 - host_pos_});
        if (cudaMemsetAsync(d_gen_idx_, 0, sizeof(int32_t), st) != cudaSuccess) return cfg_.eos_id;
        for (int i = 0; i < batch; ++i) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_chain_), st) != cudaSuccess) {
                return cfg_.eos_id;
            }
        }
        if (cudaMemcpyAsync(h_ring.data(), d_gen_ring_, static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return cfg_.eos_id;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) return cfg_.eos_id;
        host_pos_ += batch;

        bool hit_eos = false;
        for (int i = 0; i < batch; ++i) {
            out_tokens.push_back(cur_tok);
            cur_tok = h_ring[static_cast<size_t>(i)];
            ++produced;
            if (chunk_size > 0 && cur_tok == cfg_.eos_id) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos) break;
    }
    return cur_tok;
}

int32_t LfmRunner::prefill(const std::vector<int32_t>& prompt_ids) {
    int32_t last = cfg_.bos_id;
    for (int32_t tid : prompt_ids) {
        last = step_token(tid, true);
    }
    return last;
}

bool LfmRunner::get_logits_f32(std::vector<float>& out) {
    std::vector<uint16_t> h(static_cast<size_t>(cfg_.vocab_size));
    if (cudaMemcpy(h.data(), d_logits_, h.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    out.resize(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = bf16_to_f32_host(h[i]);
    return true;
}

} /* namespace ult::runtime */
