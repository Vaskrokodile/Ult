#include "ult/runtime/lfm_runner.hpp"
#include "ult/runtime/lfm_ops_batch.cuh"
#include "ult/runtime/lfm_ops_prefill.cuh"
#include "ult/runtime/lfm_ops_tree.cuh"
#include "ult/runtime/pulse_cascade.hpp"
#include "ult/runtime/suffix_trie.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ult/core/ult_math.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/prefill_tc_kquants.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/ult_c_api.h"

namespace ult::runtime::ops {
void launch_embed_lookup_q6k_soa(const uint8_t* embd_soa, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, size_t row_stride, cudaStream_t s);
void launch_embed_lookup_q6k_soa_rmsnorm_q8_1(const uint8_t* embd_soa, const int32_t* d_tok, const float* w_next, uint16_t* out_bf16, BlockQ8_1* out_q8, int n_embd, int vocab_size, size_t row_stride, float eps, cudaStream_t s);
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_postnorm_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w_post, const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_shortconv_gated_q8_1_ring(const uint16_t* bcx, const float* w, float* st, BlockQ8_1* out_q8, const int32_t* d_pos, int H, int L, cudaStream_t s);
void launch_qk_norm_rope_lut_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_qk_norm_rope_lut_kv_q8(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_sc, uint16_t* v_sc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_f16_q8_1(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_q8_q8_1(const uint16_t* q, const int8_t* kc_q8, const int8_t* vc_q8, const uint16_t* k_sc, const uint16_t* v_sc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_fused_f16_q8_1(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_fused_q8_q8_1(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_scale, uint16_t* v_scale, float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_fused_qkv_gate_gemv(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa, const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate, int K, cudaStream_t s);
void launch_q4k_swiglu_q8_1(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, BlockQ8_1* out_q8, int M, int K, cudaStream_t s);
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s);
void launch_argmax_stage2(const float* part_val, const int32_t* part_idx, int32_t* out_tok, int32_t* d_pos, int32_t* d_tok_in_chain, int32_t* d_gen_ring, int32_t* d_gen_idx, int gen_ring_cap, int n_parts, cudaStream_t s);
} /* namespace ult::runtime::ops */

namespace ult::runtime {

namespace {

inline void compute_swa_kv_ring(int max_ctx, int swa_window, int prefill_chunk, int max_tree,
                                int& out_cap, int& out_mask) {
    if (swa_window <= 0) {
        out_cap = max_ctx;
        out_mask = 0;
        return;
    }
    const int need = swa_window + prefill_chunk + max_tree;
    int p2 = 1;
    while (p2 < need && p2 < (1 << 29)) p2 <<= 1;
    if (max_ctx > p2) {
        out_cap = p2;
        out_mask = p2 - 1;
    } else {
        out_cap = max_ctx;
        out_mask = 0;
    }
}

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

void LfmRunner::cleanup() {
    if (ev_step_end_[1])   { cudaEventDestroy(static_cast<cudaEvent_t>(ev_step_end_[1]));   ev_step_end_[1]   = nullptr; }
    if (ev_step_end_[0])   { cudaEventDestroy(static_cast<cudaEvent_t>(ev_step_end_[0]));   ev_step_end_[0]   = nullptr; }
    if (ev_step_start_[1]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_step_start_[1])); ev_step_start_[1] = nullptr; }
    if (ev_step_start_[0]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_step_start_[0])); ev_step_start_[0] = nullptr; }
    if (gexec_commit_conv_kv_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_commit_conv_kv_)); gexec_commit_conv_kv_ = nullptr; }
    if (graph_commit_conv_kv_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_commit_conv_kv_));         graph_commit_conv_kv_ = nullptr; }
    if (gexec_commit_conv_)    { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_commit_conv_));    gexec_commit_conv_    = nullptr; }
    if (graph_commit_conv_)    { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_commit_conv_));            graph_commit_conv_    = nullptr; }
    if (gexec_tree_m16_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_tree_m16_)); gexec_tree_m16_ = nullptr; }
    if (graph_tree_m16_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_tree_m16_)); graph_tree_m16_ = nullptr; }
    if (gexec_tree_m8_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_tree_m8_)); gexec_tree_m8_ = nullptr; }
    if (graph_tree_m8_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_tree_m8_)); graph_tree_m8_ = nullptr; }
    if (gexec_tree_m4_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_tree_m4_)); gexec_tree_m4_ = nullptr; }
    if (graph_tree_m4_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_tree_m4_)); graph_tree_m4_ = nullptr; }
    if (gexec_chain_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_chain_)); gexec_chain_ = nullptr; }
    if (graph_chain_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_chain_)); graph_chain_ = nullptr; }
    if (gexec_) { cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_)); gexec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(static_cast<cudaGraph_t>(graph_)); graph_ = nullptr; }
    for (void* p : owned_allocs_) {
        if (p) cudaFree(p);
    }
    owned_allocs_.clear();
    d_embd_soa_ = nullptr; embd_stride_ = 0; d_out_norm_ = nullptr; d_rope_full_ = nullptr; d_rope_swa_ = nullptr;
    d_x_ = d_tmp_ = d_q_ = d_k_ = d_v_ = d_gate_ = d_ff_ = d_logits_ = nullptr;
    d_xq8_ = d_ff_q8_ = nullptr;
    d_attn_acc_ = d_attn_m_ = d_attn_l_ = nullptr;
    d_pos_ = d_tok_in_ = d_tok_out_ = nullptr;
    d_argmax_val_ = nullptr; d_argmax_idx_ = nullptr;
    d_attn_done_ = nullptr; d_lm_done_ = nullptr;
    d_gen_ring_ = d_gen_idx_ = nullptr;
    d_x4_ = d_tmp4_ = d_q4_ = d_k4_ = d_v4_ = d_gate4_ = d_logits4_ = nullptr;
    d_xq8_4_ = d_ff_q8_4_ = nullptr;
    d_toks4_ = d_arg4_ = nullptr;
    d_lm_pv8_ = nullptr; d_lm_pi8_ = nullptr;
    d_tree_meta_ = nullptr;
    d_commit_meta_ = nullptr;
    d_conv_bx_ptrs_ = nullptr; d_conv_state_ptrs_ = nullptr; d_conv_snap_ptrs_ = nullptr;
    d_k_cache_ptrs_ = nullptr; d_v_cache_ptrs_ = nullptr;
    d_k_q8_ptrs_ = nullptr; d_v_q8_ptrs_ = nullptr;
    d_k_scale_ptrs_ = nullptr; d_v_scale_ptrs_ = nullptr;
    d_n_kv_arr_ = nullptr;
    d_kv_cap_arr_ = nullptr; d_kv_mask_arr_ = nullptr;
    n_conv_layers_ = n_attn_layers_ = max_n_kv_ = 0;
    d_x64_ = d_tmp64_ = d_q64_ = d_k64_ = d_v64_ = d_gate64_ = d_ff64_ = nullptr;
    d_xq8_64_ = d_ff_q8_64_ = nullptr;
    d_toks_prefill_ = nullptr;
    d_sk_partial_ = nullptr; d_sk_flags_ = nullptr;
    d_hot_arena_ = nullptr; hot_arena_bytes_ = 0;
    for (int s = 0; s < 2; ++s) {
        if (h_tree_meta_[s])   { cudaFreeHost(h_tree_meta_[s]);   h_tree_meta_[s]   = nullptr; }
        if (h_commit_meta_[s]) { cudaFreeHost(h_commit_meta_[s]); h_commit_meta_[s] = nullptr; }
    }
    if (h_arg_pinned_)        { cudaFreeHost(h_arg_pinned_);        h_arg_pinned_        = nullptr; }
    if (h_conv_stage_pinned_) { cudaFreeHost(h_conv_stage_pinned_); h_conv_stage_pinned_ = nullptr; }
    if (h_logits_pinned_)     { cudaFreeHost(h_logits_pinned_);     h_logits_pinned_     = nullptr; }
    if (pulse_oracle_)        { delete static_cast<UltPulseOracle*>(pulse_oracle_); pulse_oracle_ = nullptr; }
    layers_.clear();
    if (stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(stream_)); stream_ = nullptr; }
    host_pos_ = 0;
    kv_hwm_ = 0;
    min_swa_kv_cap_ = 0;
    vram_bytes_ = 0;
    state_dirty_ = false;
    cuda_error_ = false;
    last_d_logits_valid_ = false;
}

LfmRunner::~LfmRunner() {
    cleanup();
}

void* LfmRunner::upload_tensor(const std::string& name, GgmlType* out_type, bool required, bool repack_q6k_soa) {
    const GgufTensor* t = gguf_.find_tensor(name);
    if (!t) {
        if (required) std::fprintf(stderr, "[LfmRunner] Missing required tensor: %s\n", name.c_str());
        return nullptr;
    }
    if (repack_q6k_soa && t->type == GgmlType::Q6_K && t->dims.size() == 2) {
        if (t->dims[0] <= 0 || t->dims[1] <= 0 || t->dims[0] > 65536 || t->dims[1] > 1048576) return nullptr;
        const int K = static_cast<int>(t->dims[0]);
        const int M = static_cast<int>(t->dims[1]);
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        if (stride == 0 || static_cast<size_t>(M) > (static_cast<size_t>(1) << 34) / stride) return nullptr;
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

bool LfmRunner::load(const std::string& gguf_path, int max_ctx, KvCacheType kv_type) {
    cleanup();
    const auto t0 = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;
    kv_type_ = kv_type;

    if (max_ctx <= 1) {
        std::fprintf(stderr, "[LfmRunner] max_ctx must be > 1 (got %d)\n", max_ctx);
        return false;
    }
    if (!gguf_.open(gguf_path)) return false;
    cfg_ = gguf_.config();
    if (!tok_.init_from_gguf(gguf_)) {
        std::fprintf(stderr, "[LfmRunner] Warning: BpeTokenizer init failed; falling back to legacy encode_prompt\n");
    }
    if (cfg_.n_layers <= 0 || cfg_.n_embd <= 0 || cfg_.n_ff <= 0 || cfg_.vocab_size <= 0 ||
        (cfg_.n_embd % 256) != 0 || (cfg_.n_ff % 256) != 0 ||
        cfg_.n_head <= 0 || cfg_.head_dim <= 0 || cfg_.head_dim > 128 || (cfg_.head_dim % 32) != 0) {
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
    prefill_chunk_cap_ = std::max(1, std::min(kPrefillChunk, max_ctx_));
    int max_n_kv = 0;
    bool all_q4k_gu = ((cfg_.n_ff & 31) == 0) && ((H & 255) == 0);

    auto alloc_zero = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        if (cudaMemset(p, 0, bytes) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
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
            compute_swa_kv_ring(max_ctx_, lw.is_swa ? cfg_.sliding_window : 0, prefill_chunk_cap_, kMaxTree,
                                lw.kv_cap, lw.kv_ring_mask);
            if (lw.is_swa && lw.kv_ring_mask != 0) {
                if (min_swa_kv_cap_ == 0 || lw.kv_cap < min_swa_kv_cap_) {
                    min_swa_kv_cap_ = lw.kv_cap;
                }
            }
            max_n_kv = std::max(max_n_kv, n_kv);
            if (kv_type_ == KvCacheType::Q8_0) {
                const size_t q8_bytes = static_cast<size_t>(lw.kv_cap) * static_cast<size_t>(n_kv) *
                                        static_cast<size_t>(cfg_.head_dim) * sizeof(int8_t);
                const size_t sc_bytes = static_cast<size_t>(lw.kv_cap) * static_cast<size_t>(n_kv) *
                                        sizeof(uint16_t);
                lw.k_cache_q8 = static_cast<int8_t*>(alloc_zero(q8_bytes));
                lw.v_cache_q8 = static_cast<int8_t*>(alloc_zero(q8_bytes));
                lw.k_scale    = static_cast<uint16_t*>(alloc_zero(sc_bytes));
                lw.v_scale    = static_cast<uint16_t*>(alloc_zero(sc_bytes));
                if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm ||
                    !lw.k_cache_q8 || !lw.v_cache_q8 || !lw.k_scale || !lw.v_scale) {
                    return false;
                }
            } else {
                const size_t kv_bytes = static_cast<size_t>(lw.kv_cap) * static_cast<size_t>(n_kv) *
                                        static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
                lw.k_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
                lw.v_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
                if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm || !lw.k_cache || !lw.v_cache) {
                    return false;
                }
            }
        } else {
            lw.conv_w   = static_cast<float*>(upload_tensor(pfx + "shortconv.conv.weight", nullptr, true, false));
            lw.conv_in  = upload_tensor(pfx + "shortconv.in_proj.weight", &lw.conv_in_t, true, true);
            lw.conv_out = upload_tensor(pfx + "shortconv.out_proj.weight", &lw.conv_out_t, true, true);
            const size_t st_bytes = static_cast<size_t>(std::max(1, L - 1)) * static_cast<size_t>(H) * sizeof(float);
            lw.conv_state = static_cast<float*>(alloc_zero(st_bytes));
            lw.conv_snap  = static_cast<float*>(alloc_zero(st_bytes));
            lw.conv_bx    = static_cast<float*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(H) * sizeof(float)));
            if (!lw.conv_w || !lw.conv_in || !lw.conv_out || !lw.conv_state || !lw.conv_snap || !lw.conv_bx) return false;
        }

        lw.ffn_gate = upload_tensor(pfx + "ffn_gate.weight", &lw.fg_t, true, true);
        lw.ffn_up   = upload_tensor(pfx + "ffn_up.weight",   &lw.fu_t, true, true);
        lw.ffn_down = upload_tensor(pfx + "ffn_down.weight", &lw.fd_t, true, true);
        if (lw.fg_t != GgmlType::Q4_K || lw.fu_t != GgmlType::Q4_K) all_q4k_gu = false;
        if (!lw.attn_norm || !lw.ffn_norm || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) return false;
    }

    const int max_tmp = std::max(3 * H, cfg_.n_ff);
    const int n_q8_tmp = (max_tmp + 31) / 32;
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~static_cast<size_t>(255u); };
    const size_t sz_x     = align256(static_cast<size_t>(H) * 2);
    const size_t sz_tmp   = align256(static_cast<size_t>(max_tmp) * 2);
    const size_t sz_q     = align256(static_cast<size_t>(H) * 2);
    const size_t sz_k     = align256(static_cast<size_t>(H) * 2);
    const size_t sz_v     = align256(static_cast<size_t>(H) * 2);
    const size_t sz_gate  = align256(static_cast<size_t>(cfg_.n_head) * 2);
    const size_t sz_ff    = align256(static_cast<size_t>(cfg_.n_ff) * 2);
    const size_t sz_xq8   = align256(static_cast<size_t>(n_q8_tmp) * sizeof(BlockQ8_1));
    const size_t sz_ffq8  = align256(static_cast<size_t>(n_q8_tmp) * sizeof(BlockQ8_1));
    const size_t sz_aacc  = align256(static_cast<size_t>(cfg_.n_head) * kAttnSplits * static_cast<size_t>(cfg_.head_dim) * sizeof(float));
    const size_t sz_am    = align256(static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float));
    const size_t sz_al    = align256(static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float));
    const size_t sz_scal  = align256(sizeof(int32_t));
    const size_t sz_arg   = align256(kLmHeadBlocks * sizeof(float));
    const size_t sz_argi  = align256(kLmHeadBlocks * sizeof(int32_t));
    const size_t sz_adn   = align256(8u * sizeof(uint32_t));
    const size_t sz_lmdn  = align256(sizeof(uint32_t));
    hot_arena_bytes_ = sz_x + sz_tmp + sz_q + sz_k + sz_v + sz_gate + sz_ff + sz_xq8 + sz_ffq8 +
                       sz_aacc + sz_am + sz_al + 3 * sz_scal + sz_arg + sz_argi +
                       sz_adn + sz_lmdn;
    d_hot_arena_ = alloc_zero(hot_arena_bytes_);
    if (!d_hot_arena_) {
        std::fprintf(stderr, "[LfmRunner] OOM allocating L2 hot decode arena\n");
        return false;
    }
    {
        uint8_t* cur = static_cast<uint8_t*>(d_hot_arena_);
        auto carve = [&](size_t bytes) -> void* { void* p = cur; cur += bytes; return p; };
        d_x_          = static_cast<uint16_t*>(carve(sz_x));
        d_tmp_        = static_cast<uint16_t*>(carve(sz_tmp));
        d_q_          = static_cast<uint16_t*>(carve(sz_q));
        d_k_          = static_cast<uint16_t*>(carve(sz_k));
        d_v_          = static_cast<uint16_t*>(carve(sz_v));
        d_gate_       = static_cast<uint16_t*>(carve(sz_gate));
        d_ff_         = static_cast<uint16_t*>(carve(sz_ff));
        d_xq8_        = static_cast<BlockQ8_1*>(carve(sz_xq8));
        d_ff_q8_      = static_cast<BlockQ8_1*>(carve(sz_ffq8));
        d_attn_acc_   = static_cast<float*>(carve(sz_aacc));
        d_attn_m_     = static_cast<float*>(carve(sz_am));
        d_attn_l_     = static_cast<float*>(carve(sz_al));
        d_pos_        = static_cast<int32_t*>(carve(sz_scal));
        d_tok_in_     = static_cast<int32_t*>(carve(sz_scal));
        d_tok_out_    = static_cast<int32_t*>(carve(sz_scal));
        d_argmax_val_ = static_cast<float*>(carve(sz_arg));
        d_argmax_idx_ = static_cast<int32_t*>(carve(sz_argi));
        d_attn_done_      = static_cast<uint32_t*>(carve(sz_adn));
        d_lm_done_        = static_cast<uint32_t*>(carve(sz_lmdn));
    }
    d_logits_     = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.vocab_size) * 2));
    d_gen_ring_   = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(kGenRingCap) * sizeof(int32_t)));
    d_gen_idx_    = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_x4_         = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(H) * 2));
    d_tmp4_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(max_tmp) * 2));
    d_q4_         = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(H) * 2));
    d_k4_         = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(H) * 2));
    d_v4_         = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(H) * 2));
    d_gate4_      = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(cfg_.n_head) * 2));
    d_logits4_    = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(cfg_.vocab_size) * 2));
    d_xq8_4_      = static_cast<BlockQ8_1*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>((max_tmp + 31) / 32) * sizeof(BlockQ8_1)));
    d_ff_q8_4_    = static_cast<BlockQ8_1*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>((max_tmp + 31) / 32) * sizeof(BlockQ8_1)));
    d_toks4_      = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * sizeof(int32_t)));
    d_arg4_       = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * sizeof(int32_t)));
    d_lm_pv8_     = static_cast<float*>(alloc_zero(static_cast<size_t>(kMaxTree) * kLmHeadBlocks * sizeof(float)));
    d_lm_pi8_     = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(kMaxTree) * kLmHeadBlocks * sizeof(int32_t)));
    d_attn_acc4_  = static_cast<float*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(cfg_.n_head) * kAttnSplits * static_cast<size_t>(cfg_.head_dim) * sizeof(float)));
    d_attn_m4_    = static_cast<float*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float)));
    d_attn_l4_    = static_cast<float*>(alloc_zero(static_cast<size_t>(kMaxTree) * static_cast<size_t>(cfg_.n_head) * kAttnSplits * sizeof(float)));
    d_tree_meta_   = static_cast<ops::DeviceTreeMeta*>(alloc_zero(sizeof(ops::DeviceTreeMeta)));
    d_commit_meta_ = static_cast<ops::DeviceCommitMeta*>(alloc_zero(sizeof(ops::DeviceCommitMeta)));
    for (int s = 0; s < 2; ++s) {
        if (cudaHostAlloc(&h_tree_meta_[s], sizeof(ops::DeviceTreeMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_commit_meta_[s], sizeof(ops::DeviceCommitMeta), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[LfmRunner] cudaHostAlloc failed for pinned tree staging\n");
            return false;
        }
        std::memset(h_tree_meta_[s], 0, sizeof(ops::DeviceTreeMeta));
        std::memset(h_commit_meta_[s], 0, sizeof(ops::DeviceCommitMeta));
        cudaEvent_t es = nullptr, ee = nullptr;
        if (cudaEventCreate(&es) != cudaSuccess || cudaEventCreate(&ee) != cudaSuccess) {
            if (es) cudaEventDestroy(es);
            if (ee) cudaEventDestroy(ee);
            std::fprintf(stderr, "[LfmRunner] cudaEventCreate failed for pulse telemetry\n");
            return false;
        }
        ev_step_start_[s] = es;
        ev_step_end_[s]   = ee;
    }
    if (cudaHostAlloc(&h_arg_pinned_, static_cast<size_t>(kMaxTree) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "[LfmRunner] cudaHostAlloc failed for h_arg_pinned_\n");
        return false;
    }
    std::memset(h_arg_pinned_, 0, static_cast<size_t>(kMaxTree) * sizeof(int32_t));
    if (cudaHostAlloc(&h_logits_pinned_, static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "[LfmRunner] cudaHostAlloc failed for h_logits_pinned_\n");
        return false;
    }
    std::memset(h_logits_pinned_, 0, static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t));

    /* Build compact device pointer tables for 1-launch multi-layer commit graphs. */
    std::vector<float*>    h_conv_bx, h_conv_state, h_conv_snap;
    std::vector<uint16_t*> h_k_ptrs, h_v_ptrs;
    std::vector<int8_t*>   h_k_q8_ptrs, h_v_q8_ptrs;
    std::vector<uint16_t*> h_k_sc_ptrs, h_v_sc_ptrs;
    std::vector<int32_t>   h_n_kv, h_kv_cap, h_kv_mask;
    max_n_kv_ = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (!lw.is_attn) {
            h_conv_bx.push_back(lw.conv_bx);
            h_conv_state.push_back(lw.conv_state);
            h_conv_snap.push_back(lw.conv_snap);
        } else {
            h_k_ptrs.push_back(lw.k_cache);
            h_v_ptrs.push_back(lw.v_cache);
            h_k_q8_ptrs.push_back(lw.k_cache_q8);
            h_v_q8_ptrs.push_back(lw.v_cache_q8);
            h_k_sc_ptrs.push_back(lw.k_scale);
            h_v_sc_ptrs.push_back(lw.v_scale);
            const int nkv = cfg_.n_head_kv[l];
            h_n_kv.push_back(nkv);
            h_kv_cap.push_back(lw.kv_cap);
            h_kv_mask.push_back(lw.kv_ring_mask);
            if (nkv > max_n_kv_) max_n_kv_ = nkv;
        }
    }
    n_conv_layers_ = static_cast<int>(h_conv_bx.size());
    n_attn_layers_ = static_cast<int>(h_k_ptrs.size());
    const size_t conv_floats = conv_state_floats();
    if (conv_floats > 0) {
        if (cudaHostAlloc(&h_conv_stage_pinned_, conv_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "[LfmRunner] cudaHostAlloc failed for h_conv_stage_pinned_\n");
            return false;
        }
        std::memset(h_conv_stage_pinned_, 0, conv_floats * sizeof(float));
    }
    if (n_conv_layers_ > 0) {
        const size_t cb = static_cast<size_t>(n_conv_layers_) * sizeof(float*);
        d_conv_bx_ptrs_    = static_cast<float**>(alloc_zero(cb));
        d_conv_state_ptrs_ = static_cast<float**>(alloc_zero(cb));
        d_conv_snap_ptrs_  = static_cast<float**>(alloc_zero(cb));
        if (!d_conv_bx_ptrs_ || !d_conv_state_ptrs_ || !d_conv_snap_ptrs_ ||
            cudaMemcpy(d_conv_bx_ptrs_, h_conv_bx.data(), cb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_conv_state_ptrs_, h_conv_state.data(), cb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_conv_snap_ptrs_, h_conv_snap.data(), cb, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "[LfmRunner] Failed uploading conv commit pointer tables\n");
            return false;
        }
    }
    if (n_attn_layers_ > 0) {
        const size_t ab = static_cast<size_t>(n_attn_layers_) * sizeof(uint16_t*);
        const size_t nb = static_cast<size_t>(n_attn_layers_) * sizeof(int32_t);
        d_n_kv_arr_     = static_cast<int32_t*>(alloc_zero(nb));
        d_kv_cap_arr_   = static_cast<int32_t*>(alloc_zero(nb));
        d_kv_mask_arr_  = static_cast<int32_t*>(alloc_zero(nb));
        if (!d_n_kv_arr_ || !d_kv_cap_arr_ || !d_kv_mask_arr_ ||
            cudaMemcpy(d_n_kv_arr_, h_n_kv.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_kv_cap_arr_, h_kv_cap.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_kv_mask_arr_, h_kv_mask.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "[LfmRunner] Failed uploading attn commit metadata tables\n");
            return false;
        }
        if (kv_type_ == KvCacheType::Q8_0) {
            const size_t qb = static_cast<size_t>(n_attn_layers_) * sizeof(int8_t*);
            d_k_q8_ptrs_    = static_cast<int8_t**>(alloc_zero(qb));
            d_v_q8_ptrs_    = static_cast<int8_t**>(alloc_zero(qb));
            d_k_scale_ptrs_ = static_cast<uint16_t**>(alloc_zero(ab));
            d_v_scale_ptrs_ = static_cast<uint16_t**>(alloc_zero(ab));
            if (!d_k_q8_ptrs_ || !d_v_q8_ptrs_ || !d_k_scale_ptrs_ || !d_v_scale_ptrs_ ||
                cudaMemcpy(d_k_q8_ptrs_, h_k_q8_ptrs.data(), qb, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_v_q8_ptrs_, h_v_q8_ptrs.data(), qb, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_k_scale_ptrs_, h_k_sc_ptrs.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_v_scale_ptrs_, h_v_sc_ptrs.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "[LfmRunner] Failed uploading Q8_0 attn commit pointer tables\n");
                return false;
            }
        } else {
            d_k_cache_ptrs_ = static_cast<uint16_t**>(alloc_zero(ab));
            d_v_cache_ptrs_ = static_cast<uint16_t**>(alloc_zero(ab));
            if (!d_k_cache_ptrs_ || !d_v_cache_ptrs_ ||
                cudaMemcpy(d_k_cache_ptrs_, h_k_ptrs.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_v_cache_ptrs_, h_v_ptrs.data(), ab, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "[LfmRunner] Failed uploading attn commit pointer tables\n");
                return false;
            }
        }
    }

    const size_t pc_sz    = static_cast<size_t>(prefill_chunk_cap_);
    const int kv64_w      = std::max(1, max_n_kv * cfg_.head_dim);
    const size_t ff_rows  = all_q4k_gu ? static_cast<size_t>(std::min(prefill_chunk_cap_, 7)) : pc_sz;
    const size_t tmp_el   = all_q4k_gu
        ? std::max(pc_sz * static_cast<size_t>(3 * H), ff_rows * static_cast<size_t>(cfg_.n_ff))
        : pc_sz * static_cast<size_t>(max_tmp);
    d_x64_          = static_cast<uint16_t*>(alloc_zero(pc_sz * static_cast<size_t>(H) * 2));
    d_tmp64_        = static_cast<uint16_t*>(alloc_zero(tmp_el * 2));
    d_q64_          = static_cast<uint16_t*>(alloc_zero(pc_sz * static_cast<size_t>(H) * 2));
    d_k64_          = static_cast<uint16_t*>(alloc_zero(pc_sz * static_cast<size_t>(kv64_w) * 2));
    d_v64_          = static_cast<uint16_t*>(alloc_zero(pc_sz * static_cast<size_t>(kv64_w) * 2));
    d_gate64_       = static_cast<uint16_t*>(alloc_zero(pc_sz * static_cast<size_t>(std::max(1, cfg_.n_head)) * 2));
    d_ff64_         = static_cast<uint16_t*>(alloc_zero(ff_rows * static_cast<size_t>(cfg_.n_ff) * 2));
    d_xq8_64_       = static_cast<BlockQ8_1*>(alloc_zero(pc_sz * static_cast<size_t>((H + 31) / 32) * sizeof(BlockQ8_1)));
    d_ff_q8_64_     = static_cast<BlockQ8_1*>(alloc_zero(pc_sz * static_cast<size_t>((cfg_.n_ff + 31) / 32) * sizeof(BlockQ8_1)));
    d_toks_prefill_ = static_cast<int32_t*>(alloc_zero(static_cast<size_t>(max_ctx_) * sizeof(int32_t)));
    d_sk_partial_   = static_cast<float*>(alloc_zero(32u * 128u * 128u * sizeof(float)));
    d_sk_flags_     = static_cast<uint32_t*>(alloc_zero(32u * sizeof(uint32_t)));

    if (!d_x_ || !d_tmp_ || !d_q_ || !d_k_ || !d_v_ || !d_gate_ || !d_ff_ || !d_logits_ ||
        !d_xq8_ || !d_ff_q8_ || !d_attn_acc_ || !d_attn_m_ || !d_attn_l_ || !d_pos_ || !d_tok_in_ ||
        !d_tok_out_ || !d_argmax_val_ || !d_argmax_idx_ || !d_attn_done_ || !d_lm_done_ ||
        !d_gen_ring_ || !d_gen_idx_ ||
        !d_x4_ || !d_tmp4_ || !d_q4_ || !d_k4_ || !d_v4_ || !d_gate4_ || !d_logits4_ ||
        !d_xq8_4_ || !d_ff_q8_4_ || !d_toks4_ || !d_arg4_ ||
        !d_lm_pv8_ || !d_lm_pi8_ || !d_attn_acc4_ || !d_attn_m4_ || !d_attn_l4_ || !d_tree_meta_ || !d_commit_meta_ ||
        !d_x64_ || !d_tmp64_ || !d_q64_ || !d_k64_ || !d_v64_ || !d_gate64_ || !d_ff64_ ||
        !d_xq8_64_ || !d_ff_q8_64_ || !d_toks_prefill_ || !d_sk_partial_ || !d_sk_flags_) {
        std::fprintf(stderr, "[LfmRunner] OOM allocating scratch buffers\n");
        return false;
    }

    if (!build_decode_graph()) {
        std::fprintf(stderr, "[LfmRunner] Warning: CUDA Graph capture failed; falling back to eager\n");
    }
    if (!build_tree_verify_graphs()) {
        std::fprintf(stderr, "[LfmRunner] Warning: Ult-Pulse tree graph capture failed\n");
    }

    const auto t1 = std::chrono::steady_clock::now();
    load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

void LfmRunner::reset_state() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    host_pos_ = 0;
    kv_hwm_ = 0;
    state_dirty_ = false;
    last_d_logits_valid_ = false;
    cudaMemsetAsync(d_pos_, 0, sizeof(int32_t), st);
    if (d_attn_done_)      cudaMemsetAsync(d_attn_done_, 0, 8u * sizeof(uint32_t), st);
    if (d_lm_done_)        cudaMemsetAsync(d_lm_done_, 0, sizeof(uint32_t), st);
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& lw = layers_[l];
        if (!lw.is_attn && lw.conv_state) {
            const size_t sb = static_cast<size_t>(std::max(1, cfg_.conv_l_cache - 1)) * static_cast<size_t>(cfg_.n_embd) * sizeof(float);
            cudaMemsetAsync(lw.conv_state, 0, sb, st);
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
    }
}

size_t LfmRunner::conv_state_floats() const {
    if (n_conv_layers_ <= 0 || cfg_.conv_l_cache <= 1 || cfg_.n_embd <= 0) return 0;
    return static_cast<size_t>(n_conv_layers_) * static_cast<size_t>(cfg_.conv_l_cache - 1) * static_cast<size_t>(cfg_.n_embd);
}

bool LfmRunner::can_rewind_kv_to(int target_pos) const {
    if (cuda_error_ || target_pos < 0 || target_pos > host_pos_) return false;
    if (target_pos == 0 || min_swa_kv_cap_ <= 0 || cfg_.sliding_window <= 1) return true;
    const int t_min = std::max(0, target_pos + 1 - cfg_.sliding_window);
    return kv_hwm_ <= t_min + min_swa_kv_cap_;
}

bool LfmRunner::capture_conv_checkpoint_impl(ConvCheckpoint& out, int pos, bool from_snap) const {
    if (cuda_error_) return false;
    out.pos = pos;
    const size_t total = conv_state_floats();
    if (total == 0) {
        out.state.clear();
        return true;
    }
    if (!h_conv_stage_pinned_) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const size_t layer_floats = static_cast<size_t>(cfg_.conv_l_cache - 1) * static_cast<size_t>(cfg_.n_embd);
    const size_t layer_bytes  = layer_floats * sizeof(float);
    size_t off = 0;
    for (const auto& lw : layers_) {
        if (lw.is_attn) continue;
        const float* src = from_snap ? lw.conv_snap : lw.conv_state;
        if (!src) return false;
        if (cudaMemcpyAsync(h_conv_stage_pinned_ + off, src, layer_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
        off += layer_floats;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    out.state.assign(h_conv_stage_pinned_, h_conv_stage_pinned_ + total);
    return true;
}

bool LfmRunner::capture_conv_checkpoint(ConvCheckpoint& out) const {
    if (state_dirty_) return false;
    return capture_conv_checkpoint_impl(out, host_pos_, false);
}

bool LfmRunner::restore_conv_checkpoint(const ConvCheckpoint& ckpt) {
    const size_t total = conv_state_floats();
    if (!can_rewind_kv_to(ckpt.pos) || ckpt.state.size() != total) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    if (total > 0) {
        if (!h_conv_stage_pinned_) return false;
        std::memcpy(h_conv_stage_pinned_, ckpt.state.data(), total * sizeof(float));
        const size_t layer_floats = static_cast<size_t>(cfg_.conv_l_cache - 1) * static_cast<size_t>(cfg_.n_embd);
        const size_t layer_bytes  = layer_floats * sizeof(float);
        size_t off = 0;
        for (auto& lw : layers_) {
            if (lw.is_attn) continue;
            if (!lw.conv_state) return false;
            if (cudaMemcpyAsync(lw.conv_state, h_conv_stage_pinned_ + off, layer_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                cuda_error_ = true;
                state_dirty_ = true;
                return false;
            }
            off += layer_floats;
        }
    }
    h_arg_pinned_[0] = static_cast<int32_t>(ckpt.pos);
    if (cudaMemcpyAsync(d_pos_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return false;
    }
    host_pos_ = ckpt.pos;
    state_dirty_ = false;
    last_d_logits_valid_ = false;
    return true;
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

bool LfmRunner::launch_gemv_m4(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens) {
    if (num_tokens < 1 || num_tokens > kMaxBatch) return false;
    ult_status_t rc = ULT_ERR_UNSUPPORTED;
    switch (t) {
        case GgmlType::Q4_K:
            rc = ult_quant_gemv_q4k_m4(static_cast<const BlockQ4_K*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q6_K:
            rc = ult_quant_gemv_q6k_soa_m4(static_cast<const uint8_t*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q5_K:
            for (int m = 0; m < num_tokens; ++m) {
                rc = ult_quant_gemv_q5k(static_cast<const BlockQ5_K*>(w),
                                        x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K >> 5),
                                        out + static_cast<size_t>(m) * static_cast<size_t>(out_features),
                                        out_features, K, stream_);
                if (rc != ULT_OK) return false;
            }
            break;
        default:
            return false;
    }
    return rc == ULT_OK;
}

bool LfmRunner::launch_gemv_m8(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens) {
    if (num_tokens < 1 || num_tokens > 8) return false;
    if (num_tokens <= kMaxBatch) return launch_gemv_m4(w, t, x_q8, out, out_features, K, num_tokens);
    ult_status_t rc = ULT_ERR_UNSUPPORTED;
    switch (t) {
        case GgmlType::Q4_K:
            rc = ult_quant_gemv_q4k_m8(static_cast<const BlockQ4_K*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q6_K:
            rc = ult_quant_gemv_q6k_soa_m8(static_cast<const uint8_t*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q5_K:
            for (int m = 0; m < num_tokens; ++m) {
                rc = ult_quant_gemv_q5k(static_cast<const BlockQ5_K*>(w),
                                        x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K >> 5),
                                        out + static_cast<size_t>(m) * static_cast<size_t>(out_features),
                                        out_features, K, stream_);
                if (rc != ULT_OK) return false;
            }
            break;
        default:
            return false;
    }
    return rc == ULT_OK;
}

bool LfmRunner::launch_gemv_m16(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens) {
    if (num_tokens < 1 || num_tokens > kMaxTree) return false;
    if (num_tokens <= 8) return launch_gemv_m8(w, t, x_q8, out, out_features, K, num_tokens);
    ult_status_t rc = ULT_ERR_UNSUPPORTED;
    switch (t) {
        case GgmlType::Q4_K:
            rc = ult_quant_gemv_q4k_m16(static_cast<const BlockQ4_K*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q6_K:
            rc = ult_quant_gemv_q6k_soa_m16(static_cast<const uint8_t*>(w), x_q8, out, out_features, K, num_tokens, stream_);
            break;
        case GgmlType::Q5_K:
            for (int m = 0; m < num_tokens; ++m) {
                rc = ult_quant_gemv_q5k(static_cast<const BlockQ5_K*>(w),
                                        x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K >> 5),
                                        out + static_cast<size_t>(m) * static_cast<size_t>(out_features),
                                        out_features, K, stream_);
                if (rc != ULT_OK) return false;
            }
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

    /* 1. Wave 6 Fusion A: Q6_K_SoA embedding lookup + Layer-0 attn RMSNorm -> BlockQ8_1. */
    bool norm0_ready = false;
    if (cfg_.n_layers > 0 && H <= 2048 && (H & 31) == 0) {
        ops::launch_embed_lookup_q6k_soa_rmsnorm_q8_1(
            d_embd_soa_, d_tok_in_, layers_[0].attn_norm, d_x_, d_xq8_, H, cfg_.vocab_size, embd_stride_, eps, st);
        norm0_ready = true;
    } else {
        ops::launch_embed_lookup_q6k_soa(d_embd_soa_, d_tok_in_, d_x_, H, cfg_.vocab_size, embd_stride_, st);
    }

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
        } else if (!norm0_ready) {
            ops::launch_rmsnorm_f32w_q8_1(d_x_, lw.attn_norm, d_xq8_, H, eps, st);
        }
        norm0_ready = false;

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            const bool can_fuse_qkv = (H <= 4096 && lw.wq_t == GgmlType::Q4_K && lw.wk_t == GgmlType::Q4_K &&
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
            const int swa_win = lw.is_swa ? cfg_.sliding_window : 0;
            if (kv_type_ == KvCacheType::Q8_0) {
                ops::launch_gqa_splitk_fused_q8_q8_1(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, rope_lut,
                                                     lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                     d_attn_acc_, d_attn_m_, d_attn_l_, d_attn_done_,
                                                     lw.wgate ? d_gate_ : nullptr, d_xq8_, d_pos_, max_ctx_, n_q, n_kv, hd,
                                                     swa_win, eps, attn_scale, st, lw.kv_cap, lw.kv_ring_mask);
            } else {
                ops::launch_gqa_splitk_fused_f16_q8_1(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, rope_lut,
                                                      lw.k_cache, lw.v_cache,
                                                      d_attn_acc_, d_attn_m_, d_attn_l_, d_attn_done_,
                                                      lw.wgate ? d_gate_ : nullptr, d_xq8_, d_pos_, max_ctx_, n_q, n_kv, hd,
                                                      swa_win, eps, attn_scale, st, lw.kv_cap, lw.kv_ring_mask);
            }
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

        /* SwiGLU FFN: fused 1-launch interleaved Q4_K Gate+Up+SwiGLU -> Direct BlockQ8_1 (separate d_ff_q8_!).
         * ffn_down now hits SmemQ8Int4Swiz64<256> (K <= 8192) on both LFM2 (K=4608) and LFM3 (K=7680). */
        BlockQ8_1* ffn_down_in = d_ff_q8_;
        if (H <= 4096 && (I & 31) == 0 && lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K) {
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

    /* Wave 37B: Single-launch fused Q6_K_SoA LM-Head + Stage-1 Argmax + Atomic-Last-CTA Stage 2! */
    if (ult_quant_gemv_q6k_soa_argmax_fused(
            d_embd_soa_, d_xq8_,
            chain_gpu ? nullptr : d_logits_,
            d_argmax_val_, d_argmax_idx_, d_lm_done_,
            d_tok_out_, d_pos_,
            chain_gpu ? d_tok_in_ : nullptr,
            chain_gpu ? d_gen_ring_ : nullptr,
            chain_gpu ? d_gen_idx_ : nullptr,
            kGenRingCap,
            cfg_.vocab_size, H, stream_) != ULT_OK) {
        return false;
    }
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
    if (state_dirty_ || cuda_error_) return cfg_.eos_id;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    if (host_pos_ >= max_ctx_ - 1) return cfg_.eos_id;
    h_arg_pinned_[0] = token_id;
    if (cudaMemcpyAsync(d_tok_in_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return cfg_.eos_id;
    }
    if (use_graph && gexec_) {
        if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_), st) != cudaSuccess) {
            cuda_error_ = true;
            state_dirty_ = true;
            return cfg_.eos_id;
        }
    } else {
        if (!record_decode_ops(false)) {
            cuda_error_ = true;
            state_dirty_ = true;
            return cfg_.eos_id;
        }
    }
    if (cudaMemcpyAsync(h_arg_pinned_, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return cfg_.eos_id;
    }
    ++host_pos_;
    kv_hwm_ = std::max(kv_hwm_, host_pos_);
    last_d_logits_valid_ = true;
    return h_arg_pinned_[0];
}

bool LfmRunner::step_token_logits_bf16(int32_t token_id, const uint16_t*& out_bf16, int& out_vocab, bool use_graph) {
    out_bf16 = nullptr;
    out_vocab = 0;
    if (state_dirty_ || cuda_error_ || !h_logits_pinned_ || !d_logits_) return false;
    if (host_pos_ >= max_ctx_ - 1) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    h_arg_pinned_[0] = token_id;
    if (cudaMemcpyAsync(d_tok_in_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return false;
    }
    if (use_graph && gexec_) {
        if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_), st) != cudaSuccess) {
            cuda_error_ = true;
            state_dirty_ = true;
            return false;
        }
    } else {
        if (!record_decode_ops(false)) {
            cuda_error_ = true;
            state_dirty_ = true;
            return false;
        }
    }
    const size_t nbytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t);
    if (cudaMemcpyAsync(h_logits_pinned_, d_logits_, nbytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return false;
    }
    ++host_pos_;
    kv_hwm_ = std::max(kv_hwm_, host_pos_);
    last_d_logits_valid_ = true;
    out_bf16 = h_logits_pinned_;
    out_vocab = cfg_.vocab_size;
    return true;
}

bool LfmRunner::get_logits_bf16_pinned(const uint16_t*& out_bf16, int& out_vocab) {
    out_bf16 = nullptr;
    out_vocab = 0;
    if (cuda_error_ || !last_d_logits_valid_ || !h_logits_pinned_ || !d_logits_) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const size_t nbytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t);
    if (cudaMemcpyAsync(h_logits_pinned_, d_logits_, nbytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return false;
    }
    out_bf16 = h_logits_pinned_;
    out_vocab = cfg_.vocab_size;
    return true;
}

int32_t LfmRunner::generate_greedy_async(int32_t first_tok, int n_gen, std::vector<int32_t>& out_tokens,
                                         int chunk_size, const TokenCallback& on_token,
                                         void* ev_start, void* ev_end, bool* out_eos_recovered) {
    out_tokens.clear();
    if (out_eos_recovered) *out_eos_recovered = false;
    if (state_dirty_ || cuda_error_) return cfg_.eos_id;
    if (n_gen <= 0) return first_tok;
    if (!gexec_chain_) {
        int32_t tok = first_tok;
        for (int i = 0; i < n_gen; ++i) {
            out_tokens.push_back(tok);
            if (on_token && !on_token(tok)) return tok;
            tok = step_token(tok, true);
            if (chunk_size > 0 && tok == cfg_.eos_id) break;
        }
        return tok;
    }

    last_d_logits_valid_ = false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    h_arg_pinned_[0] = first_tok;
    if (cudaMemcpyAsync(d_tok_in_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        return cfg_.eos_id;
    }

    const int eff_chunk = (chunk_size > 0) ? std::min(chunk_size, kGenRingCap) : std::min(n_gen, kGenRingCap);
    std::vector<int32_t> h_ring;
    if (eff_chunk > kMaxTree) h_ring.resize(static_cast<size_t>(eff_chunk));
    out_tokens.reserve(static_cast<size_t>(n_gen));

    const bool can_snap_conv = (chunk_size > 0 && n_conv_layers_ > 0 && cfg_.conv_l_cache > 1 &&
                                d_conv_snap_ptrs_ && d_conv_state_ptrs_);
    bool timed_once = false;
    int32_t cur_tok = first_tok;
    int produced = 0;
    while (produced < n_gen && host_pos_ < max_ctx_ - 1) {
        const int batch = std::min({eff_chunk, n_gen - produced, max_ctx_ - 1 - host_pos_});
        const int batch_base_pos = host_pos_;
        const int32_t batch_first_tok = cur_tok;
        const bool did_conv_snap = (can_snap_conv && batch > 1);
        if (did_conv_snap) {
            ops::launch_copy_conv_state_all(d_conv_state_ptrs_, d_conv_snap_ptrs_,
                                            n_conv_layers_, cfg_.n_embd, cfg_.conv_l_cache - 1, st);
        }
        if (cudaMemsetAsync(d_gen_idx_, 0, sizeof(int32_t), st) != cudaSuccess) {
            cuda_error_ = true;
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        const bool record_ev = (!timed_once && ev_start != nullptr && ev_end != nullptr);
        if (record_ev) {
            cudaEventRecord(static_cast<cudaEvent_t>(ev_start), st);
        }
        for (int i = 0; i < batch; ++i) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_chain_), st) != cudaSuccess) {
                cuda_error_ = true;
                state_dirty_ = true;
                return cfg_.eos_id;
            }
        }
        if (record_ev) {
            cudaEventRecord(static_cast<cudaEvent_t>(ev_end), st);
            timed_once = true;
        }
        int32_t* read_dst = (batch <= kMaxTree && h_arg_pinned_) ? h_arg_pinned_ : h_ring.data();
        if (cudaMemcpyAsync(read_dst, d_gen_ring_, static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            cuda_error_ = true;
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        host_pos_ += batch;
        kv_hwm_ = std::max(kv_hwm_, host_pos_);

        bool hit_eos = false;
        bool aborted = false;
        int early_k = batch;
        for (int i = 0; i < batch; ++i) {
            const int32_t emitted = cur_tok;
            out_tokens.push_back(emitted);
            cur_tok = read_dst[i];
            ++produced;
            if (on_token && !on_token(emitted)) {
                if (i + 1 < batch) early_k = i + 1;
                aborted = true;
                break;
            }
            if (chunk_size > 0 && cur_tok == cfg_.eos_id) {
                if (i + 1 < batch) early_k = i + 1;
                hit_eos = true;
                break;
            }
        }
        if ((hit_eos || aborted) && early_k < batch) {
            if (did_conv_snap && can_rewind_kv_to(batch_base_pos)) {
                ops::launch_copy_conv_state_all(d_conv_snap_ptrs_, d_conv_state_ptrs_,
                                                n_conv_layers_, cfg_.n_embd, cfg_.conv_l_cache - 1, st);
                h_arg_pinned_[0] = static_cast<int32_t>(batch_base_pos);
                bool ok = (cudaMemcpyAsync(d_pos_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
                if (ok) {
                    h_arg_pinned_[0] = batch_first_tok;
                    ok = (cudaMemcpyAsync(d_tok_in_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                          cudaMemsetAsync(d_gen_idx_, 0, sizeof(int32_t), st) == cudaSuccess);
                }
                for (int r = 0; ok && r < early_k; ++r) {
                    ok = (cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_chain_), st) == cudaSuccess);
                }
                if (ok && cudaStreamSynchronize(st) == cudaSuccess) {
                    host_pos_ = batch_base_pos + early_k;
                    state_dirty_ = false;
                    if (out_eos_recovered) *out_eos_recovered = true;
                } else {
                    cuda_error_ = true;
                    state_dirty_ = true;
                }
            } else {
                state_dirty_ = true;
            }
        }
        if (hit_eos || aborted) break;
    }
    return cur_tok;
}

bool LfmRunner::step_batch(const int32_t* tokens, int M, bool compute_logits, int32_t* out_argmax, bool save_conv_snap) {
    if (state_dirty_ || !tokens || M < 1 || M > kMaxBatch) return false;
    if (host_pos_ + M > max_ctx_) return false;

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int base_pos = host_pos_;
    const int H = cfg_.n_embd;
    const int I = cfg_.n_ff;
    const int n_q = cfg_.n_head;
    const int hd = cfg_.head_dim;
    const float eps = cfg_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    if (cudaMemcpyAsync(d_toks4_, tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    /* Wave 15: Populate linear causal chain metadata so M=4 suffix spec reuses GQA-shared Split-KV! */
    bool chain_meta_ready = false;
    if (d_tree_meta_ && h_tree_meta_[0] && d_attn_acc4_ && d_attn_m4_ && d_attn_l4_) {
        ops::DeviceTreeMeta& cm = *h_tree_meta_[0];
        cm.base_pos = base_pos;
        cm.accept_k = M;
        for (int m = 0; m < M; ++m) {
            cm.tokens[m]   = tokens[m];
            cm.win_path[m] = m;
            cm.parent[m]   = static_cast<int8_t>(m - 1);
            cm.depth[m]    = static_cast<int8_t>(m);
            cm.anc_mask[m] = static_cast<uint16_t>((1u << (m + 1)) - 1u);
            for (int d = 0; d <= m; ++d) {
                cm.path_slot[m][d] = static_cast<int8_t>(d);
            }
        }
        if (cudaMemcpyAsync(d_tree_meta_, &cm, sizeof(ops::DeviceTreeMeta), cudaMemcpyHostToDevice, st) == cudaSuccess) {
            chain_meta_ready = true;
        }
    }
    ops::launch_embed_lookup_q6k_soa_batch(d_embd_soa_, d_toks4_, d_x4_, H, cfg_.vocab_size, embd_stride_, M, st);

    bool pending_add = false;
    const float* pending_post_norm = nullptr;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, pending_post_norm, lw.attn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.attn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
            }
            pending_add = false;
            pending_post_norm = nullptr;
        } else {
            ops::launch_rmsnorm_f32w_q8_1_batch(d_x4_, lw.attn_norm, d_xq8_4_, H, eps, M, st);
        }

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            const bool can_fuse_qkv = (H <= 2048 && lw.wq_t == GgmlType::Q4_K && lw.wk_t == GgmlType::Q4_K &&
                                       (lw.wv_t == GgmlType::Q4_K || lw.wv_t == GgmlType::Q6_K) &&
                                       (!lw.wgate || lw.wgate_t == GgmlType::Q4_K));
            if (can_fuse_qkv) {
                ops::launch_fused_qkv_gate_gemv_m4(
                    static_cast<const BlockQ4_K*>(lw.wq),
                    static_cast<const BlockQ4_K*>(lw.wk),
                    lw.wv,
                    (lw.wv_t == GgmlType::Q6_K) ? 1 : 0,
                    static_cast<const BlockQ4_K*>(lw.wgate),
                    d_xq8_4_, d_q4_, d_k4_, d_v4_, lw.wgate ? d_gate4_ : nullptr,
                    n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, M, st);
            } else {
                if (!launch_gemv_m4(lw.wq, lw.wq_t, d_xq8_4_, d_q4_, n_q * hd, H, M)) return false;
                if (!launch_gemv_m4(lw.wk, lw.wk_t, d_xq8_4_, d_k4_, n_kv * hd, H, M)) return false;
                if (!launch_gemv_m4(lw.wv, lw.wv_t, d_xq8_4_, d_v4_, n_kv * hd, H, M)) return false;
                if (lw.wgate && !launch_gemv_m4(lw.wgate, lw.wgate_t, d_xq8_4_, d_gate4_, n_q, H, M)) return false;
            }
            const float2* rope_lut = static_cast<const float2*>((lw.is_swa && d_rope_swa_) ? d_rope_swa_ : d_rope_full_);
            const int swa_win = lw.is_swa ? cfg_.sliding_window : 0;
            bool attn_done = false;
            if (kv_type_ == KvCacheType::Q8_0) {
                ops::launch_qk_norm_rope_lut_kv_batch_q8(d_q4_, d_k4_, d_v4_, lw.q_norm, lw.k_norm, rope_lut,
                                                         lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                         base_pos, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                         lw.kv_cap, lw.kv_ring_mask);
                if (chain_meta_ready) {
                    attn_done = ops::launch_gqa_tree_splitk_q8_q8_1(
                        d_q4_, lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                        lw.wgate ? d_gate4_ : nullptr,
                        d_attn_acc4_, d_attn_m4_, d_attn_l4_,
                        d_xq8_4_, d_tree_meta_, max_ctx_, kAttnSplits,
                        n_q, n_kv, hd, swa_win, attn_scale, M, st, lw.kv_cap, lw.kv_ring_mask);
                }
                if (!attn_done) {
                    ops::launch_gqa_causal_batch_q8_q8_1(d_q4_, lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                         lw.wgate ? d_gate4_ : nullptr, d_xq8_4_, base_pos, max_ctx_,
                                                         n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                         lw.kv_cap, lw.kv_ring_mask);
                }
            } else {
                ops::launch_qk_norm_rope_lut_kv_batch(d_q4_, d_k4_, d_v4_, lw.q_norm, lw.k_norm, rope_lut,
                                                      lw.k_cache, lw.v_cache, base_pos, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                      lw.kv_cap, lw.kv_ring_mask);
                if (chain_meta_ready) {
                    attn_done = ops::launch_gqa_tree_splitk_f16_q8_1(
                        d_q4_, lw.k_cache, lw.v_cache,
                        lw.wgate ? d_gate4_ : nullptr,
                        d_attn_acc4_, d_attn_m4_, d_attn_l4_,
                        d_xq8_4_, d_tree_meta_, max_ctx_, kAttnSplits,
                        n_q, n_kv, hd, swa_win, attn_scale, M, st, lw.kv_cap, lw.kv_ring_mask);
                }
                if (!attn_done) {
                    ops::launch_gqa_causal_batch_f16_q8_1(d_q4_, lw.k_cache, lw.v_cache,
                                                          lw.wgate ? d_gate4_ : nullptr, d_xq8_4_, base_pos, max_ctx_,
                                                          n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                          lw.kv_cap, lw.kv_ring_mask);
                }
            }
            if (!launch_gemv_m4(lw.wo, lw.wo_t, d_xq8_4_, d_tmp4_, H, H, M)) return false;
        } else {
            if (!launch_gemv_m4(lw.conv_in, lw.conv_in_t, d_xq8_4_, d_tmp4_, 3 * H, H, M)) return false;
            ops::launch_shortconv_gated_q8_1_ring_batch(d_tmp4_, lw.conv_w, lw.conv_state,
                                                        save_conv_snap ? lw.conv_snap : nullptr,
                                                        save_conv_snap ? lw.conv_bx : nullptr,
                                                        d_xq8_4_, base_pos, H, cfg_.conv_l_cache, M, st);
            if (!launch_gemv_m4(lw.conv_out, lw.conv_out_t, d_xq8_4_, d_tmp4_, H, H, M)) return false;
        }

        if (lw.post_attn_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.post_attn_norm, lw.ffn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.ffn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
        }

        if (H <= 2048 && lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K) {
            ops::launch_q4k_swiglu_q8_1_m4(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                           static_cast<const BlockQ4_K*>(lw.ffn_up),
                                           d_xq8_4_, d_ff_q8_4_, I, H, M, st);
        } else {
            for (int m = 0; m < M; ++m) {
                const BlockQ8_1* xm = d_xq8_4_ + static_cast<size_t>(m) * (H >> 5);
                uint16_t* gm = d_tmp4_ + static_cast<size_t>(m) * I;
                uint16_t* um = d_ff_;
                if (!launch_gemv(lw.ffn_gate, lw.fg_t, xm, gm, I, H)) return false;
                if (!launch_gemv(lw.ffn_up,   lw.fu_t, xm, um, I, H)) return false;
                ops::launch_silu_mul_bf16(um, gm, I, st);
                if (ult_quantize_bf16_to_q8_1(um, d_ff_q8_4_ + static_cast<size_t>(m) * (I >> 5), 1, I, stream_) != ULT_OK) return false;
            }
        }
        if (!launch_gemv_m4(lw.ffn_down, lw.fd_t, d_ff_q8_4_, d_tmp4_, H, I, M)) return false;

        pending_add = true;
        pending_post_norm = lw.post_ffw_norm;
    }

    if (compute_logits) {
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, pending_post_norm, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
            }
        } else {
            ops::launch_rmsnorm_f32w_q8_1_batch(d_x4_, d_out_norm_, d_xq8_4_, H, eps, M, st);
        }
        if (embd_t_ == GgmlType::Q6_K && H <= 2048) {
            if (ult_quant_gemv_q6k_soa_argmax_batch_fused(d_embd_soa_, d_xq8_4_, d_lm_pv8_, d_lm_pi8_, d_arg4_,
                                                          cfg_.vocab_size, H, M, d_lm_done_, stream_) != ULT_OK) {
                return false;
            }
        } else {
            if (!launch_gemv_m4(d_embd_soa_, embd_t_, d_xq8_4_, d_logits4_, cfg_.vocab_size, H, M)) return false;
            ops::launch_argmax_bf16_batch(d_logits4_, d_arg4_, cfg_.vocab_size, M, st);
        }
        if (out_argmax) {
            if (cudaMemcpyAsync(out_argmax, d_arg4_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                return false;
            }
        }
    } else if (pending_add) {
        /* Skip LM head on intermediate prefill tokens, still commit final residual into d_x4_. */
        if (pending_post_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, pending_post_norm, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
        }
    }

    host_pos_ = base_pos + M;
    kv_hwm_ = std::max(kv_hwm_, host_pos_);
    last_d_logits_valid_ = false;
    const int32_t new_pos = host_pos_;
    if (cudaMemcpyAsync(d_pos_, &new_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cuda_error_ = true;
        return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        return false;
    }
    return true;
}

void LfmRunner::rollback_after_batch(int base_pos, int accept_k) {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int H = cfg_.n_embd;
    const int L = cfg_.conv_l_cache;
    for (auto& lw : layers_) {
        if (!lw.is_attn && lw.conv_state && lw.conv_snap && lw.conv_bx) {
            ops::launch_shortconv_rollback_replay(lw.conv_snap, lw.conv_bx, lw.conv_state, base_pos, H, L, accept_k, st);
        }
    }
    host_pos_ = base_pos + accept_k;
    const int32_t new_pos = host_pos_;
    cudaMemcpyAsync(d_pos_, &new_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
}

int32_t LfmRunner::prefill_token_by_token(const std::vector<int32_t>& prompt_ids) {
    int32_t last = cfg_.bos_id;
    for (int32_t tid : prompt_ids) {
        last = step_token(tid, true);
    }
    return last;
}

bool LfmRunner::launch_tc_gemm(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int M, int N, int K) {
    if (M >= 8) {
        if (t == GgmlType::Q4_K) {
            if (d_sk_partial_ && d_sk_flags_ && M >= 128 && N >= 128 && K >= 1024) {
                const int64_t t128 = static_cast<int64_t>((N + 127) / 128) * static_cast<int64_t>((M + 127) / 128);
                if (t128 >= 112) {
                    return ult_prefill_tc_q4k_sk(x_q8, static_cast<const BlockQ4_K*>(w), out,
                                                 d_sk_partial_, d_sk_flags_, 0, M, N, K, stream_) == ULT_OK;
                }
            }
            return ult_prefill_tc_q4k(x_q8, static_cast<const BlockQ4_K*>(w), out, M, N, K, stream_) == ULT_OK;
        }
        if (t == GgmlType::Q6_K) {
            if (d_sk_partial_ && d_sk_flags_ && M >= 128 && N >= 128 && K >= 2048) {
                const int64_t t128 = static_cast<int64_t>((N + 127) / 128) * static_cast<int64_t>((M + 127) / 128);
                if (t128 >= 112) {
                    return ult_prefill_tc_q6k_soa_sk(x_q8, static_cast<const uint8_t*>(w), out,
                                                     d_sk_partial_, d_sk_flags_, 0, M, N, K, stream_) == ULT_OK;
                }
            }
            return ult_prefill_tc_q6k_soa(x_q8, static_cast<const uint8_t*>(w), out, M, N, K, stream_) == ULT_OK;
        }
    }
    const int n_q8 = K >> 5;
    for (int off = 0; off < M; off += kMaxBatch) {
        const int chunk = std::min(kMaxBatch, M - off);
        if (!launch_gemv_m4(w, t,
                            x_q8 + static_cast<size_t>(off) * n_q8,
                            out + static_cast<size_t>(off) * N,
                            N, K, chunk)) {
            return false;
        }
    }
    return true;
}

bool LfmRunner::step_prefill_chunk(const int32_t* d_toks, int M, int base_pos, bool compute_last_logit, int32_t* out_last_tok, bool conv_in_snap) {
    if (M < 1 || M > prefill_chunk_cap_ || base_pos < 0 || base_pos + M > max_ctx_) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int H = cfg_.n_embd;
    const int I = cfg_.n_ff;
    const int n_q = cfg_.n_head;
    const int hd = cfg_.head_dim;
    const float eps = cfg_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    const bool fused_l0 = (cfg_.n_layers > 0 && layers_[0].attn_norm != nullptr);
    if (fused_l0) {
        ops::launch_embed_lookup_q6k_soa_batch_rmsnorm_q8_1(
            d_embd_soa_, d_toks, layers_[0].attn_norm, d_x64_, d_xq8_64_, H, cfg_.vocab_size, embd_stride_, eps, M, st);
    } else {
        ops::launch_embed_lookup_q6k_soa_batch(d_embd_soa_, d_toks, d_x64_, H, cfg_.vocab_size, embd_stride_, M, st);
    }

    bool pending_add = false;
    const float* pending_post_norm = nullptr;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x64_, d_tmp64_, pending_post_norm, lw.attn_norm, d_x64_, d_xq8_64_, H, eps, M, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x64_, d_tmp64_, lw.attn_norm, d_x64_, d_xq8_64_, H, eps, M, st);
            }
            pending_add = false;
            pending_post_norm = nullptr;
        } else if (!(fused_l0 && l == 0)) {
            ops::launch_rmsnorm_f32w_q8_1_batch(d_x64_, lw.attn_norm, d_xq8_64_, H, eps, M, st);
        }

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            const bool can_fuse_qkv_tc = (M >= 8 && lw.wq_t == GgmlType::Q4_K && lw.wk_t == GgmlType::Q4_K &&
                                          (!lw.wgate || lw.wgate_t == GgmlType::Q4_K) && (H & 255) == 0);
            if (can_fuse_qkv_tc) {
                const bool v_is_q4k = (lw.wv_t == GgmlType::Q4_K);
                if (((d_sk_partial_ && d_sk_flags_)
                        ? ult_prefill_tc_q4k_qkv_gate_sk(
                              d_xq8_64_,
                              static_cast<const BlockQ4_K*>(lw.wq),
                              static_cast<const BlockQ4_K*>(lw.wk),
                              v_is_q4k ? static_cast<const BlockQ4_K*>(lw.wv) : nullptr,
                              lw.wgate ? static_cast<const BlockQ4_K*>(lw.wgate) : nullptr,
                              d_q64_, d_k64_,
                              v_is_q4k ? d_v64_ : nullptr,
                              lw.wgate ? d_gate64_ : nullptr,
                              d_sk_partial_, d_sk_flags_, 0,
                              M, n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, stream_)
                        : ult_prefill_tc_q4k_qkv_gate(
                              d_xq8_64_,
                              static_cast<const BlockQ4_K*>(lw.wq),
                              static_cast<const BlockQ4_K*>(lw.wk),
                              v_is_q4k ? static_cast<const BlockQ4_K*>(lw.wv) : nullptr,
                              lw.wgate ? static_cast<const BlockQ4_K*>(lw.wgate) : nullptr,
                              d_q64_, d_k64_,
                              v_is_q4k ? d_v64_ : nullptr,
                              lw.wgate ? d_gate64_ : nullptr,
                              M, n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, stream_)) != ULT_OK) {
                    return false;
                }
                if (!v_is_q4k && !launch_tc_gemm(lw.wv, lw.wv_t, d_xq8_64_, d_v64_, M, n_kv * hd, H)) return false;
            } else {
                if (!launch_tc_gemm(lw.wq, lw.wq_t, d_xq8_64_, d_q64_, M, n_q * hd, H)) return false;
                if (!launch_tc_gemm(lw.wk, lw.wk_t, d_xq8_64_, d_k64_, M, n_kv * hd, H)) return false;
                if (!launch_tc_gemm(lw.wv, lw.wv_t, d_xq8_64_, d_v64_, M, n_kv * hd, H)) return false;
                if (lw.wgate && !launch_tc_gemm(lw.wgate, lw.wgate_t, d_xq8_64_, d_gate64_, M, n_q, H)) return false;
            }

            const float2* rope_lut = static_cast<const float2*>((lw.is_swa && d_rope_swa_) ? d_rope_swa_ : d_rope_full_);
            const int swa_win = lw.is_swa ? cfg_.sliding_window : 0;
            const bool can_fuse_q = (M >= 16) && (hd == 64 || hd == 128) &&
                                    (((reinterpret_cast<uintptr_t>(d_q64_) |
                                       reinterpret_cast<uintptr_t>(lw.q_norm) |
                                       reinterpret_cast<uintptr_t>(rope_lut)) & 15u) == 0u);
            if (kv_type_ == KvCacheType::Q8_0) {
                const bool kv_al16 = (((reinterpret_cast<uintptr_t>(lw.k_cache_q8) |
                                        reinterpret_cast<uintptr_t>(lw.v_cache_q8)) & 15u) == 0u);
                if (can_fuse_q && kv_al16) {
                    ops::launch_kv_norm_rope_lut_batch_q8(d_k64_, d_v64_, lw.k_norm, rope_lut,
                                                          lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                          base_pos, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                          lw.kv_cap, lw.kv_ring_mask);
                    if (!ops::launch_gqa_prefill_flash_q8_q8_1(d_q64_, lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                               lw.wgate ? d_gate64_ : nullptr, d_xq8_64_, base_pos, max_ctx_,
                                                               n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                               lw.kv_cap, lw.kv_ring_mask, lw.q_norm, rope_lut, eps)) {
                        return false;
                    }
                } else {
                    ops::launch_qk_norm_rope_lut_kv_batch_q8(d_q64_, d_k64_, d_v64_, lw.q_norm, lw.k_norm, rope_lut,
                                                             lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                             base_pos, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                             lw.kv_cap, lw.kv_ring_mask);
                    if (!ops::launch_gqa_prefill_flash_q8_q8_1(d_q64_, lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                               lw.wgate ? d_gate64_ : nullptr, d_xq8_64_, base_pos, max_ctx_,
                                                               n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                               lw.kv_cap, lw.kv_ring_mask)) {
                        return false;
                    }
                }
            } else {
                const bool kv_al16 = (((reinterpret_cast<uintptr_t>(lw.k_cache) |
                                        reinterpret_cast<uintptr_t>(lw.v_cache)) & 15u) == 0u);
                if (can_fuse_q && kv_al16) {
                    ops::launch_kv_norm_rope_lut_batch(d_k64_, d_v64_, lw.k_norm, rope_lut,
                                                       lw.k_cache, lw.v_cache, base_pos, max_ctx_,
                                                       n_q, n_kv, hd, eps, M, st,
                                                       lw.kv_cap, lw.kv_ring_mask);
                    if (!ops::launch_gqa_prefill_flash_f16_q8_1(d_q64_, lw.k_cache, lw.v_cache,
                                                                lw.wgate ? d_gate64_ : nullptr, d_xq8_64_, base_pos, max_ctx_,
                                                                n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                                lw.kv_cap, lw.kv_ring_mask, lw.q_norm, rope_lut, eps)) {
                        return false;
                    }
                } else {
                    ops::launch_qk_norm_rope_lut_kv_batch(d_q64_, d_k64_, d_v64_, lw.q_norm, lw.k_norm, rope_lut,
                                                          lw.k_cache, lw.v_cache, base_pos, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                          lw.kv_cap, lw.kv_ring_mask);
                    if (!ops::launch_gqa_prefill_flash_f16_q8_1(d_q64_, lw.k_cache, lw.v_cache,
                                                                lw.wgate ? d_gate64_ : nullptr, d_xq8_64_, base_pos, max_ctx_,
                                                                n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                                lw.kv_cap, lw.kv_ring_mask)) {
                        return false;
                    }
                }
            }
            if (!launch_tc_gemm(lw.wo, lw.wo_t, d_xq8_64_, d_tmp64_, M, H, H)) return false;
        } else {
            if (!launch_tc_gemm(lw.conv_in, lw.conv_in_t, d_xq8_64_, d_tmp64_, M, 3 * H, H)) return false;
            if (lw.conv_snap && cfg_.conv_l_cache > 1) {
                const float* sc_in  = conv_in_snap ? lw.conv_snap : lw.conv_state;
                float*       sc_out = conv_in_snap ? lw.conv_state : lw.conv_snap;
                ops::launch_shortconv_gated_q8_1_ring_chunk_inout(d_tmp64_, lw.conv_w, sc_in, sc_out, d_xq8_64_,
                                                                  base_pos, H, cfg_.conv_l_cache, M, st);
            } else {
                ops::launch_shortconv_gated_q8_1_ring_chunk(d_tmp64_, lw.conv_w, lw.conv_state, d_xq8_64_,
                                                            base_pos, H, cfg_.conv_l_cache, M, st);
            }
            if (!launch_tc_gemm(lw.conv_out, lw.conv_out_t, d_xq8_64_, d_tmp64_, M, H, H)) return false;
        }

        if (lw.post_attn_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x64_, d_tmp64_, lw.post_attn_norm, lw.ffn_norm, d_x64_, d_xq8_64_, H, eps, M, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x64_, d_tmp64_, lw.ffn_norm, d_x64_, d_xq8_64_, H, eps, M, st);
        }

        if (M >= 8 && lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K && (I & 31) == 0 && (H & 255) == 0) {
            const ult_status_t sw_st = (d_sk_partial_ && d_sk_flags_)
                ? ult_prefill_tc_q4k_swiglu_q8_1_sk(d_xq8_64_,
                                                    static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                                    static_cast<const BlockQ4_K*>(lw.ffn_up),
                                                    d_ff_q8_64_, d_sk_partial_, d_sk_flags_, 0,
                                                    M, I, H, stream_)
                : ult_prefill_tc_q4k_swiglu_q8_1(d_xq8_64_,
                                                 static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                                 static_cast<const BlockQ4_K*>(lw.ffn_up),
                                                 d_ff_q8_64_, M, I, H, stream_);
            if (sw_st != ULT_OK) {
                return false;
            }
        } else {
            if (!launch_tc_gemm(lw.ffn_gate, lw.fg_t, d_xq8_64_, d_tmp64_, M, I, H)) return false;
            if (!launch_tc_gemm(lw.ffn_up,   lw.fu_t, d_xq8_64_, d_ff64_,  M, I, H)) return false;
            ops::launch_silu_mul_q8_1_batch(d_tmp64_, d_ff64_, d_ff_q8_64_, M, I, st);
        }
        if (!launch_tc_gemm(lw.ffn_down, lw.fd_t, d_ff_q8_64_, d_tmp64_, M, H, I)) return false;

        pending_add = true;
        pending_post_norm = lw.post_ffw_norm;
    }

    if (compute_last_logit) {
        /* Compute final norm + fused LM-Head Argmax on ONLY token M - 1 (saves 63/64 of LM-head!). */
        const size_t last_off = static_cast<size_t>(M - 1) * static_cast<size_t>(H);
        const uint16_t* xa = d_x64_ + last_off;
        const uint16_t* xb = d_tmp64_ + last_off;
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1(xa, xb, pending_post_norm, d_out_norm_, d_x_, d_xq8_, H, eps, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1(xa, xb, d_out_norm_, d_x_, d_xq8_, H, eps, st);
            }
        } else {
            ops::launch_rmsnorm_f32w_q8_1(xa, d_out_norm_, d_xq8_, H, eps, st);
        }
        if (ult_quant_gemv_q6k_soa_argmax_fused(
                d_embd_soa_, d_xq8_, d_logits_,
                d_argmax_val_, d_argmax_idx_, d_lm_done_,
                d_tok_out_, nullptr, nullptr, nullptr, nullptr,
                kGenRingCap, cfg_.vocab_size, H, stream_) != ULT_OK) {
            return false;
        }
        if (out_last_tok) {
            if (cudaMemcpyAsync(out_last_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                return false;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool LfmRunner::record_tree_verify_ops(int M) {
    if (M != 4 && M != 8 && M != 16) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int H = cfg_.n_embd;
    const int I = cfg_.n_ff;
    const int n_q = cfg_.n_head;
    const int hd = cfg_.head_dim;
    const float eps = cfg_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    ops::launch_embed_lookup_q6k_soa_tree_rmsnorm_q8_1(
        d_embd_soa_, d_tree_meta_, layers_[0].attn_norm,
        d_x4_, d_xq8_4_, H, cfg_.vocab_size, embd_stride_, eps, M, st);

    bool pending_add = false;
    bool norm0_ready = true;
    const float* pending_post_norm = nullptr;

    auto run_gemv_tree = [&](const void* w, GgmlType t, const BlockQ8_1* xq, uint16_t* out, int N, int K) -> bool {
        return launch_gemv_m16(w, t, xq, out, N, K, M);
    };

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];
        if (pending_add) {
            if (pending_post_norm) {
                ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, pending_post_norm, lw.attn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
            } else {
                ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.attn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
            }
            pending_add = false;
            pending_post_norm = nullptr;
        } else if (!norm0_ready) {
            ops::launch_rmsnorm_f32w_q8_1_batch(d_x4_, lw.attn_norm, d_xq8_4_, H, eps, M, st);
        }
        norm0_ready = false;

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            const bool can_fuse_qkv = (H <= 2048 && lw.wq_t == GgmlType::Q4_K && lw.wk_t == GgmlType::Q4_K &&
                                       (lw.wv_t == GgmlType::Q4_K || lw.wv_t == GgmlType::Q6_K) &&
                                       (!lw.wgate || lw.wgate_t == GgmlType::Q4_K));
            if (can_fuse_qkv) {
                if (M > 8) {
                    ops::launch_fused_qkv_gate_gemv_m16(
                        static_cast<const BlockQ4_K*>(lw.wq),
                        static_cast<const BlockQ4_K*>(lw.wk),
                        lw.wv,
                        (lw.wv_t == GgmlType::Q6_K) ? 1 : 0,
                        static_cast<const BlockQ4_K*>(lw.wgate),
                        d_xq8_4_, d_q4_, d_k4_, d_v4_, lw.wgate ? d_gate4_ : nullptr,
                        n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, M, st);
                } else if (M > kMaxBatch) {
                    ops::launch_fused_qkv_gate_gemv_m8(
                        static_cast<const BlockQ4_K*>(lw.wq),
                        static_cast<const BlockQ4_K*>(lw.wk),
                        lw.wv,
                        (lw.wv_t == GgmlType::Q6_K) ? 1 : 0,
                        static_cast<const BlockQ4_K*>(lw.wgate),
                        d_xq8_4_, d_q4_, d_k4_, d_v4_, lw.wgate ? d_gate4_ : nullptr,
                        n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, M, st);
                } else {
                    ops::launch_fused_qkv_gate_gemv_m4(
                        static_cast<const BlockQ4_K*>(lw.wq),
                        static_cast<const BlockQ4_K*>(lw.wk),
                        lw.wv,
                        (lw.wv_t == GgmlType::Q6_K) ? 1 : 0,
                        static_cast<const BlockQ4_K*>(lw.wgate),
                        d_xq8_4_, d_q4_, d_k4_, d_v4_, lw.wgate ? d_gate4_ : nullptr,
                        n_q * hd, n_kv * hd, lw.wgate ? n_q : 0, H, M, st);
                }
            } else {
                if (!run_gemv_tree(lw.wq, lw.wq_t, d_xq8_4_, d_q4_, n_q * hd, H)) return false;
                if (!run_gemv_tree(lw.wk, lw.wk_t, d_xq8_4_, d_k4_, n_kv * hd, H)) return false;
                if (!run_gemv_tree(lw.wv, lw.wv_t, d_xq8_4_, d_v4_, n_kv * hd, H)) return false;
                if (lw.wgate && !run_gemv_tree(lw.wgate, lw.wgate_t, d_xq8_4_, d_gate4_, n_q, H)) return false;
            }
            const float2* rope_lut = static_cast<const float2*>((lw.is_swa && d_rope_swa_) ? d_rope_swa_ : d_rope_full_);
            const int swa_win = lw.is_swa ? cfg_.sliding_window : 0;
            if (kv_type_ == KvCacheType::Q8_0) {
                ops::launch_qk_norm_rope_tree_kv_q8(d_q4_, d_k4_, d_v4_, lw.q_norm, lw.k_norm, rope_lut,
                                                    lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                    d_tree_meta_, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                    lw.kv_cap, lw.kv_ring_mask);
                if (!ops::launch_gqa_tree_splitk_q8_q8_1(d_q4_, lw.k_cache_q8, lw.v_cache_q8, lw.k_scale, lw.v_scale,
                                                         lw.wgate ? d_gate4_ : nullptr,
                                                         d_attn_acc4_, d_attn_m4_, d_attn_l4_,
                                                         d_xq8_4_, d_tree_meta_,
                                                         max_ctx_, kAttnSplits, n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                         lw.kv_cap, lw.kv_ring_mask)) {
                    return false;
                }
            } else {
                ops::launch_qk_norm_rope_tree_kv(d_q4_, d_k4_, d_v4_, lw.q_norm, lw.k_norm, rope_lut,
                                                 lw.k_cache, lw.v_cache, d_tree_meta_, max_ctx_, n_q, n_kv, hd, eps, M, st,
                                                 lw.kv_cap, lw.kv_ring_mask);
                if (!ops::launch_gqa_tree_splitk_f16_q8_1(d_q4_, lw.k_cache, lw.v_cache,
                                                          lw.wgate ? d_gate4_ : nullptr,
                                                          d_attn_acc4_, d_attn_m4_, d_attn_l4_,
                                                          d_xq8_4_, d_tree_meta_,
                                                          max_ctx_, kAttnSplits, n_q, n_kv, hd, swa_win, attn_scale, M, st,
                                                          lw.kv_cap, lw.kv_ring_mask)) {
                    return false;
                }
            }
            if (!run_gemv_tree(lw.wo, lw.wo_t, d_xq8_4_, d_tmp4_, H, H)) return false;
        } else {
            if (!run_gemv_tree(lw.conv_in, lw.conv_in_t, d_xq8_4_, d_tmp4_, 3 * H, H)) return false;
            ops::launch_shortconv_tree_q8_1(d_tmp4_, lw.conv_w, lw.conv_state, lw.conv_bx, d_xq8_4_,
                                            d_tree_meta_, H, cfg_.conv_l_cache, M, st);
            if (!run_gemv_tree(lw.conv_out, lw.conv_out_t, d_xq8_4_, d_tmp4_, H, H)) return false;
        }

        if (lw.post_attn_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.post_attn_norm, lw.ffn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, lw.ffn_norm, d_x4_, d_xq8_4_, H, eps, M, st);
        }

        if (H <= 2048 && lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K) {
            if (M > 8) {
                ops::launch_q4k_swiglu_q8_1_m16(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                                static_cast<const BlockQ4_K*>(lw.ffn_up),
                                                d_xq8_4_, d_ff_q8_4_, I, H, M, st);
            } else if (M > kMaxBatch) {
                ops::launch_q4k_swiglu_q8_1_m8(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                               static_cast<const BlockQ4_K*>(lw.ffn_up),
                                               d_xq8_4_, d_ff_q8_4_, I, H, M, st);
            } else {
                ops::launch_q4k_swiglu_q8_1_m4(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                               static_cast<const BlockQ4_K*>(lw.ffn_up),
                                               d_xq8_4_, d_ff_q8_4_, I, H, M, st);
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const BlockQ8_1* xm = d_xq8_4_ + static_cast<size_t>(m) * (H >> 5);
                uint16_t* gm = d_tmp4_ + static_cast<size_t>(m) * I;
                uint16_t* um = d_ff_;
                if (!launch_gemv(lw.ffn_gate, lw.fg_t, xm, gm, I, H)) return false;
                if (!launch_gemv(lw.ffn_up,   lw.fu_t, xm, um, I, H)) return false;
                ops::launch_silu_mul_bf16(um, gm, I, st);
                if (ult_quantize_bf16_to_q8_1(um, d_ff_q8_4_ + static_cast<size_t>(m) * (I >> 5), 1, I, stream_) != ULT_OK) return false;
            }
        }
        if (!run_gemv_tree(lw.ffn_down, lw.fd_t, d_ff_q8_4_, d_tmp4_, H, I)) return false;

        pending_add = true;
        pending_post_norm = lw.post_ffw_norm;
    }

    if (pending_add) {
        if (pending_post_norm) {
            ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, pending_post_norm, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
        } else {
            ops::launch_res_rmsnorm_f32w_q8_1_batch(d_x4_, d_tmp4_, d_out_norm_, d_x4_, d_xq8_4_, H, eps, M, st);
        }
    } else {
        ops::launch_rmsnorm_f32w_q8_1_batch(d_x4_, d_out_norm_, d_xq8_4_, H, eps, M, st);
    }

    /* Fused LM-Head + Argmax across all M tree nodes in ONE weight read (ZERO HBM logits write!). */
    if (ult_quant_gemv_q6k_soa_argmax_batch_fused(d_embd_soa_, d_xq8_4_, d_lm_pv8_, d_lm_pi8_, d_arg4_,
                                                  cfg_.vocab_size, H, M, d_lm_done_, stream_) != ULT_OK) {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool LfmRunner::build_tree_verify_graphs() {
    if (cfg_.n_embd > 2048 || (cfg_.head_dim != 64 && cfg_.head_dim != 128)) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    auto capture_tree = [&](int M, void*& out_g, void*& out_ge) -> bool {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        const bool ok_ops = record_tree_verify_ops(M);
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
    auto capture_commit = [&](bool with_kv, void*& out_g, void*& out_ge) -> bool {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        ops::launch_commit_tree_conv_all(
            d_conv_bx_ptrs_, d_conv_state_ptrs_, d_commit_meta_, d_pos_,
            n_conv_layers_, cfg_.n_embd, cfg_.conv_l_cache, st);
        if (with_kv && n_attn_layers_ > 0) {
            if (kv_type_ == KvCacheType::Q8_0) {
                ops::launch_commit_tree_kv_all_q8(
                    d_k_q8_ptrs_, d_v_q8_ptrs_, d_k_scale_ptrs_, d_v_scale_ptrs_,
                    d_n_kv_arr_, d_commit_meta_,
                    n_attn_layers_, max_ctx_, max_n_kv_, cfg_.head_dim, st,
                    d_kv_cap_arr_, d_kv_mask_arr_);
            } else {
                ops::launch_commit_tree_kv_all(
                    d_k_cache_ptrs_, d_v_cache_ptrs_, d_n_kv_arr_, d_commit_meta_,
                    n_attn_layers_, max_ctx_, max_n_kv_, cfg_.head_dim, st,
                    d_kv_cap_arr_, d_kv_mask_arr_);
            }
        }
        const cudaError_t end_err = cudaStreamEndCapture(st, &g);
        if (end_err != cudaSuccess || !g) {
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
    if (!capture_tree(4, graph_tree_m4_, gexec_tree_m4_)) return false;
    if (!capture_tree(8, graph_tree_m8_, gexec_tree_m8_)) return false;
    if (!capture_tree(16, graph_tree_m16_, gexec_tree_m16_)) return false;
    if (!capture_commit(false, graph_commit_conv_, gexec_commit_conv_)) return false;
    return capture_commit(true, graph_commit_conv_kv_, gexec_commit_conv_kv_);
}

int32_t LfmRunner::prefill(const std::vector<int32_t>& prompt_ids,
                           const std::function<void(int, const ConvCheckpoint&)>& on_chunk_ckpt) {
    if (prompt_ids.empty()) return cfg_.bos_id;
    if (state_dirty_ || cuda_error_) return cfg_.eos_id;
    const int n = static_cast<int>(prompt_ids.size());
    if (n <= 4 || host_pos_ + n > max_ctx_ || (cfg_.head_dim != 64 && cfg_.head_dim != 128)) {
        return prefill_m4(prompt_ids);
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int base0 = host_pos_;
    if (cudaMemcpyAsync(d_toks_prefill_, prompt_ids.data(), static_cast<size_t>(n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return prefill_m4(prompt_ids);
    }

    int32_t last_tok = cfg_.bos_id;
    bool conv_in_snap = false;
    for (int idx = 0; idx < n; idx += prefill_chunk_cap_) {
        const int chunk = std::min(prefill_chunk_cap_, n - idx);
        const bool is_last = (idx + chunk == n);
        if (!step_prefill_chunk(d_toks_prefill_ + idx, chunk, base0 + idx, is_last, is_last ? &last_tok : nullptr, conv_in_snap)) {
            if (idx == 0) {
                return prefill_m4(prompt_ids);
            }
            kv_hwm_ = std::max(kv_hwm_, base0 + idx + chunk);
            cuda_error_ = true;
            state_dirty_ = true;
            last_d_logits_valid_ = false;
            return cfg_.eos_id;
        }
        conv_in_snap = !conv_in_snap;
        kv_hwm_ = std::max(kv_hwm_, base0 + idx + chunk);
        if (on_chunk_ckpt && !is_last) {
            ConvCheckpoint ck;
            if (capture_conv_checkpoint_impl(ck, base0 + idx + chunk, conv_in_snap)) {
                on_chunk_ckpt(ck.pos, ck);
            }
        }
    }
    if (conv_in_snap && n_conv_layers_ > 0 && cfg_.conv_l_cache > 1 && d_conv_snap_ptrs_ && d_conv_state_ptrs_) {
        ops::launch_copy_conv_state_all(d_conv_snap_ptrs_, d_conv_state_ptrs_, n_conv_layers_, cfg_.n_embd,
                                        cfg_.conv_l_cache - 1, st);
    }
    host_pos_ = base0 + n;
    kv_hwm_ = std::max(kv_hwm_, host_pos_);
    const int32_t new_pos = host_pos_;
    if (cudaMemcpyAsync(d_pos_, &new_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        last_d_logits_valid_ = false;
        return cfg_.eos_id;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cuda_error_ = true;
        state_dirty_ = true;
        last_d_logits_valid_ = false;
        return cfg_.eos_id;
    }
    last_d_logits_valid_ = true;
    return last_tok;
}

int32_t LfmRunner::prefill_m4(const std::vector<int32_t>& prompt_ids) {
    if (prompt_ids.empty()) return cfg_.bos_id;
    if (state_dirty_) return cfg_.eos_id;
    const int n = static_cast<int>(prompt_ids.size());
    int idx = 0;
    while (idx + kMaxBatch < n && host_pos_ + kMaxBatch < max_ctx_ - 1) {
        if (!step_batch(prompt_ids.data() + idx, kMaxBatch, false, nullptr, false)) {
            if (idx == 0) {
                return prefill_token_by_token(prompt_ids);
            }
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        idx += kMaxBatch;
    }
    int32_t last = cfg_.bos_id;
    const int rem = n - idx;
    if (rem > 1 && host_pos_ + rem <= max_ctx_) {
        int32_t arg[kMaxBatch] = {};
        if (step_batch(prompt_ids.data() + idx, rem, true, arg, false)) {
            return arg[rem - 1];
        }
        if (idx > 0) {
            state_dirty_ = true;
            return cfg_.eos_id;
        }
    }
    for (; idx < n; ++idx) {
        last = step_token(prompt_ids[static_cast<size_t>(idx)], true);
    }
    return last;
}

int32_t LfmRunner::generate_spec_suffix(const std::vector<int32_t>& prompt_ids, int32_t first_tok, int n_gen,
                                        std::vector<int32_t>& out_tokens, SpecStats* stats,
                                        const TokenCallback& on_token) {
    out_tokens.clear();
    if (stats) *stats = SpecStats{};
    if (state_dirty_) return cfg_.eos_id;
    if (n_gen <= 0) return first_tok;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> history = prompt_ids;
    history.reserve(prompt_ids.size() + static_cast<size_t>(n_gen) + 8);
    SuffixTrieMatcher matcher;
    matcher.index_all(history);

    int32_t cur_tok = first_tok;
    int produced = 0;
    int32_t draft[3] = {};
    int32_t verify_in[kMaxBatch] = {};
    int32_t arg[kMaxBatch] = {};

    while (produced < n_gen && host_pos_ < max_ctx_ - 1) {
        /* Temporarily push cur_tok so suffix matcher searches endings at cur_tok. */
        history.push_back(cur_tok);
        matcher.index_last(history);

        const int rem_gen = n_gen - produced;
        const int rem_ctx = max_ctx_ - 1 - host_pos_;
        const int max_draft = std::min({3, rem_gen - 1, rem_ctx - 1});
        const int n_draft = (max_draft > 0) ? matcher.propose(history, max_draft, draft) : 0;

        if (n_draft <= 0) {
            /* Zero-overhead B=1 CUDA-Graph fallback on miss. */
            out_tokens.push_back(cur_tok);
            ++produced;
            if (stats) ++stats->fallback_steps;
            if (on_token && !on_token(cur_tok)) break;
            cur_tok = step_token(cur_tok, true);
            if (cur_tok == cfg_.eos_id) break;
            continue;
        }

        const int base_pos = host_pos_;
        const int M = 1 + n_draft;
        verify_in[0] = cur_tok;
        for (int i = 0; i < n_draft; ++i) verify_in[1 + i] = draft[i];

        if (!step_batch(verify_in, M, true, arg, true)) {
            /* Restore KV/conv state cleanly before B=1 fallback! */
            rollback_after_batch(base_pos, 0);
            out_tokens.push_back(cur_tok);
            ++produced;
            if (on_token && !on_token(cur_tok)) break;
            cur_tok = step_token(cur_tok, true);
            if (cur_tok == cfg_.eos_id) break;
            continue;
        }

        int k = 0;
        while (k < n_draft && arg[k] == draft[k]) ++k;
        const int accept_k = 1 + k;
        if (accept_k < M) {
            rollback_after_batch(base_pos, accept_k);
        }

        if (stats) {
            ++stats->verify_steps;
            stats->draft_proposed += n_draft;
            stats->draft_accepted += k;
        }

        bool hit_eos = false;
        bool aborted = false;
        out_tokens.push_back(cur_tok);
        ++produced;
        if (on_token && !on_token(cur_tok)) {
            if (k > 0) state_dirty_ = true;
            aborted = true;
        }
        for (int i = 0; !aborted && i < k; ++i) {
            const int32_t dt = draft[i];
            if (dt == cfg_.eos_id) {
                /* Roll back to exact EOS boundary so runner state stays valid. */
                rollback_after_batch(base_pos, 1 + i);
                hit_eos = true;
                break;
            }
            if (produced >= n_gen) {
                rollback_after_batch(base_pos, 1 + i);
                break;
            }
            history.push_back(dt);
            matcher.index_last(history);
            out_tokens.push_back(dt);
            ++produced;
            if (on_token && !on_token(dt)) {
                if (i + 1 < k) state_dirty_ = true;
                aborted = true;
                break;
            }
        }
        cur_tok = arg[k];
        if (hit_eos || aborted || cur_tok == cfg_.eos_id) break;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->total_emitted = produced;
        stats->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return cur_tok;
}

int32_t LfmRunner::generate_spec_pulse(const std::vector<int32_t>& prompt_ids, int32_t first_tok, int n_gen,
                                       std::vector<int32_t>& out_tokens, PulseStats* stats,
                                       const TokenCallback& on_token) {
    out_tokens.clear();
    if (stats) *stats = PulseStats{};
    if (state_dirty_) return cfg_.eos_id;
    if (n_gen <= 0) return first_tok;
    if (!gexec_tree_m4_ || !gexec_tree_m8_ || !gexec_tree_m16_ || !gexec_commit_conv_ || !gexec_commit_conv_kv_) {
        /* Fallback cleanly if tree/commit graphs were unavailable (e.g., H > 2048). */
        SpecStats ss;
        const int32_t last = generate_spec_suffix(prompt_ids, first_tok, n_gen, out_tokens, &ss, on_token);
        if (stats) {
            stats->verify_m4_steps = ss.verify_steps;
            stats->fallback_steps  = ss.fallback_steps;
            stats->draft_proposed  = ss.draft_proposed;
            stats->draft_accepted  = ss.draft_accepted;
            stats->total_emitted   = ss.total_emitted;
            stats->elapsed_ms      = ss.elapsed_ms;
        }
        return last;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> history = prompt_ids;
    history.reserve(prompt_ids.size() + static_cast<size_t>(n_gen) + 16);
    if (!pulse_oracle_) pulse_oracle_ = new UltPulseOracle();
    UltPulseOracle& oracle = *static_cast<UltPulseOracle*>(pulse_oracle_);
    oracle.reset();
    oracle.index_all(history);

    int32_t cur_tok = first_tok;
    int produced = 0;
    ops::DeviceTreeMeta meta{};
    int32_t ctx_buf[16] = {};

    /* Single-sync pipelining state: commit graph of verify step t overlaps with
     * CPU oracle indexing & tree building of step t+1 on the same CUDA stream. */
    uint32_t verify_seq          = 0u;
    bool     has_prev_verify     = false;
    bool     pending_commit_sync = false;
    int      prev_slot           = 0;
    int      prev_graph_m        = 4;
    int      prev_commit_k       = 1;

    auto harvest_ctx_tail = [&](int32_t next_tk) {
        const int hlen = static_cast<int>(history.size());
        const int clen = std::min(4, hlen);
        if (clen <= 0) return;
        for (int i = 0; i < clen; ++i) ctx_buf[i] = history[static_cast<size_t>(hlen - clen + i)];
        if (oracle.harvest_transition(ctx_buf, clen, next_tk) && stats) ++stats->lookahead_stored;
    };

    auto flush_prev_telemetry = [&]() {
        if (!has_prev_verify) return;
        float prev_ms = 0.0f;
        if (cudaEventElapsedTime(&prev_ms,
                                 static_cast<cudaEvent_t>(ev_step_start_[prev_slot]),
                                 static_cast<cudaEvent_t>(ev_step_end_[prev_slot])) == cudaSuccess &&
            prev_ms > 0.0f) {
            oracle.update_telemetry(prev_graph_m, prev_commit_k, static_cast<double>(prev_ms));
        }
        has_prev_verify = false;
        pending_commit_sync = false;
    };

    while (produced < n_gen && host_pos_ < max_ctx_ - 1) {
        history.push_back(cur_tok);

        const int rem_gen = n_gen - produced;
        const int rem_ctx = max_ctx_ - 1 - host_pos_;
        const int max_depth_allowed = std::min({kMaxTree - 1, rem_gen - 1, rem_ctx - 1});

        /* Query root candidates BEFORE oracle.index_last(history) so all kMaxSlots=8 history ends remain live! */
        const int best_n = (max_depth_allowed > 0) ? oracle.peek_best_match_n(history) : 0;
        const int allowed_nodes = std::min(kMaxTree, 1 + std::max(0, max_depth_allowed));
        const int bandit_w = (max_depth_allowed > 0) ? oracle.choose_verify_width(allowed_nodes, best_n) : 1;

        int n_nodes = 1;
        uint16_t la_mask = 0u;
        if (bandit_w > 1) {
            n_nodes = oracle.build_tree(history, cur_tok, host_pos_, bandit_w, max_depth_allowed, meta, nullptr, &la_mask);
        } else if (stats && max_depth_allowed > 0 && best_n > 0) {
            ++stats->bandit_skips;
        }

        if (n_nodes <= 1) {
            oracle.index_last(history);
            /* Zero-sync burst fallback runs on the same stream st, so CUDA stream ordering
             * guarantees any prior pending commit graph completes BEFORE gexec_chain_/gexec_.
             * Wave 32 (Pulse v5): exact skip_budget cap (no forced 4-tok overshoot) + GPU-event B=1 timing. */
            if (bandit_w == 1 && oracle.in_skip_cooldown() && gexec_chain_ != nullptr && rem_gen > 1 && rem_ctx > 1) {
                const int max_burst = (oracle.consec_miss_m4() >= 4) ? 16 : 8;
                const int burst = std::min({max_burst, oracle.skip_budget(), rem_gen, rem_ctx});
                if (burst > 1) {
                    const int b1_slot = has_prev_verify ? (prev_slot ^ 1) : 0;
                    std::vector<int32_t> burst_ids;
                    const int32_t after = generate_greedy_async(
                        cur_tok, burst, burst_ids, burst, nullptr,
                        ev_step_start_[b1_slot], ev_step_end_[b1_slot], nullptr);
                    if (!state_dirty_) {
                        flush_prev_telemetry();
                        pending_commit_sync = false;
                    }
                    const int emitted_b = static_cast<int>(burst_ids.size());
                    if (stats) stats->fallback_steps += emitted_b;
                    bool hit_eos = false;
                    bool aborted = false;
                    for (int i = 0; i < emitted_b; ++i) {
                        const int32_t tk = burst_ids[static_cast<size_t>(i)];
                        if (i > 0) {
                            harvest_ctx_tail(tk);
                            history.push_back(tk);
                            oracle.index_last(history);
                        }
                        out_tokens.push_back(tk);
                        ++produced;
                        if (on_token && !on_token(tk)) {
                            if (i + 1 < emitted_b) state_dirty_ = true;
                            aborted = true;
                            break;
                        }
                    }
                    if (!aborted && emitted_b > 0 && after != cfg_.eos_id && !state_dirty_) harvest_ctx_tail(after);
                    float b1_ms = 0.0f;
                    if (!cuda_error_ && emitted_b > 0 &&
                        cudaEventElapsedTime(&b1_ms,
                                             static_cast<cudaEvent_t>(ev_step_start_[b1_slot]),
                                             static_cast<cudaEvent_t>(ev_step_end_[b1_slot])) == cudaSuccess &&
                        b1_ms > 0.0f) {
                        oracle.update_telemetry(1, 1, static_cast<double>(b1_ms) / static_cast<double>(burst), emitted_b);
                    }
                    cur_tok = after;
                    if (cur_tok == cfg_.eos_id || state_dirty_) hit_eos = true;
                    if (hit_eos || aborted) break;
                    continue;
                }
            }
            out_tokens.push_back(cur_tok);
            ++produced;
            if (stats) ++stats->fallback_steps;
            if (on_token && !on_token(cur_tok)) break;
            double b1_step_ms = 0.0;
            if (gexec_chain_ && !state_dirty_ && !cuda_error_ && host_pos_ < max_ctx_ - 1) {
                /* Wave 32: Pinned scalar + GPU-event-timed gexec_chain_ single-token B=1 fallback! */
                const int b1_slot = has_prev_verify ? (prev_slot ^ 1) : 0;
                h_arg_pinned_[0] = cur_tok;
                if (cudaMemsetAsync(d_gen_idx_, 0, sizeof(int32_t), st) != cudaSuccess ||
                    cudaMemcpyAsync(d_tok_in_, h_arg_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaEventRecord(static_cast<cudaEvent_t>(ev_step_start_[b1_slot]), st) != cudaSuccess ||
                    cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_chain_), st) != cudaSuccess ||
                    cudaEventRecord(static_cast<cudaEvent_t>(ev_step_end_[b1_slot]), st) != cudaSuccess ||
                    cudaMemcpyAsync(h_arg_pinned_, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    cuda_error_ = true;
                    state_dirty_ = true;
                    break;
                }
                ++host_pos_;
                kv_hwm_ = std::max(kv_hwm_, host_pos_);
                last_d_logits_valid_ = false;
                cur_tok = h_arg_pinned_[0];
                flush_prev_telemetry();
                pending_commit_sync = false;
                float ev_ms = 0.0f;
                if (cudaEventElapsedTime(&ev_ms,
                                         static_cast<cudaEvent_t>(ev_step_start_[b1_slot]),
                                         static_cast<cudaEvent_t>(ev_step_end_[b1_slot])) == cudaSuccess &&
                    ev_ms > 0.0f) {
                    b1_step_ms = static_cast<double>(ev_ms);
                }
            } else {
                const auto sb0 = std::chrono::steady_clock::now();
                cur_tok = step_token(cur_tok, true);
                const auto sb1 = std::chrono::steady_clock::now();
                b1_step_ms = std::chrono::duration<double, std::milli>(sb1 - sb0).count();
                if (!state_dirty_) {
                    flush_prev_telemetry();
                    pending_commit_sync = false;
                } else {
                    break;
                }
            }
            if (cur_tok != cfg_.eos_id && !state_dirty_) harvest_ctx_tail(cur_tok);
            if (b1_step_ms > 0.0) oracle.update_telemetry(1, 1, b1_step_ms);
            if (cur_tok == cfg_.eos_id) break;
            continue;
        }

        const int graph_m = (n_nodes <= 4) ? 4 : ((n_nodes <= 8) ? 8 : 16);
        const int base_pos = host_pos_;
        /* Zero-cost padding fill: replace unused slots [n_nodes..graph_m-1] with lookahead/bigram probes! */
        if (n_nodes < graph_m && max_depth_allowed > 0) {
            n_nodes = oracle.fill_padding_with_lookahead(history, meta, n_nodes, graph_m, max_depth_allowed, &la_mask);
        }
        /* Pad any remaining unused graph slots safely to root_tok (never visible to real nodes 0..n_nodes-1). */
        for (int p = n_nodes; p < graph_m; ++p) {
            meta.tokens[p]       = cur_tok;
            meta.parent[p]       = 0;
            meta.depth[p]        = 1;
            meta.anc_mask[p]     = static_cast<uint16_t>(1u | (1u << p));
            meta.path_slot[p][0] = 0;
            meta.path_slot[p][1] = static_cast<int8_t>(p);
        }

        const int slot = (verify_seq++) & 1;
        *h_tree_meta_[slot] = meta;
        if (cudaEventRecord(static_cast<cudaEvent_t>(ev_step_start_[slot]), st) != cudaSuccess ||
            cudaMemcpyAsync(d_tree_meta_, h_tree_meta_[slot], sizeof(meta), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        cudaGraphExec_t ge = static_cast<cudaGraphExec_t>(
            (graph_m == 4) ? gexec_tree_m4_ : ((graph_m == 8) ? gexec_tree_m8_ : gexec_tree_m16_));
        if (cudaGraphLaunch(ge, st) != cudaSuccess) { state_dirty_ = true; return cfg_.eos_id; }
        if (cudaMemcpyAsync(h_arg_pinned_, d_arg4_, static_cast<size_t>(graph_m) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        /* Overlap root automaton indexing with GPU tree verify execution! */
        oracle.index_last(history);
        /* SYNC #1 — the ONLY host-device sync per verify step! */
        if (cudaStreamSynchronize(st) != cudaSuccess) { cuda_error_ = true; state_dirty_ = true; return cfg_.eos_id; }
        kv_hwm_ = std::max(kv_hwm_, base_pos + graph_m);
        last_d_logits_valid_ = false;

        /* Prior step's ev_step_end_[prev_slot] is provably complete now; update bandit telemetry cleanly. */
        flush_prev_telemetry();

        /* Lossless greedy verification walk strictly inside active nodes [0..n_nodes-1]. */
        int32_t next_tok = UltPulseOracle::walk_winning_path(meta, n_nodes, h_arg_pinned_);

        /* Clamp winning path at exact EOS / n_gen boundary and launch ASYNC commit graph IMMEDIATELY
         * (with cudaStreamQuery kick) so GPU commits while CPU harvests transitions & indexes! */
        bool hit_eos = false;
        int commit_k = 1;
        int prod_after_root = produced + 1;
        for (int d = 1; d < meta.accept_k; ++d) {
            const int wn = meta.win_path[d];
            const int32_t dt = meta.tokens[wn];
            if (dt == cfg_.eos_id) {
                hit_eos = true;
                break;
            }
            if (prod_after_root >= n_gen) break;
            ++prod_after_root;
            ++commit_k;
        }
        meta.accept_k = commit_k;
        next_tok = hit_eos ? cfg_.eos_id : h_arg_pinned_[meta.win_path[commit_k - 1]];

        bool need_kv_compact = false;
        ops::DeviceCommitMeta& cm = *h_commit_meta_[slot];
        cm.base_pos = base_pos;
        cm.accept_k = commit_k;
        for (int d = 0; d < commit_k; ++d) {
            cm.win_path[d] = meta.win_path[d];
            if (meta.win_path[d] != d) need_kv_compact = true;
        }
        for (int d = commit_k; d < kMaxTree; ++d) cm.win_path[d] = 0;
        cm.pad[0] = cm.pad[1] = 0;

        /* ASYNC commit graph (updates ALL conv layers + optional ALL KV layers + GPU *d_pos_) — NO SYNC #2! */
        cudaGraphExec_t cge = static_cast<cudaGraphExec_t>(need_kv_compact ? gexec_commit_conv_kv_ : gexec_commit_conv_);
        if (cudaMemcpyAsync(d_commit_meta_, h_commit_meta_[slot], sizeof(ops::DeviceCommitMeta), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaGraphLaunch(cge, st) != cudaSuccess ||
            cudaEventRecord(static_cast<cudaEvent_t>(ev_step_end_[slot]), st) != cudaSuccess) {
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        (void)cudaStreamQuery(st); /* Flush WDDM doorbell so GPU commit overlaps CPU harvest below. */
        host_pos_ = base_pos + commit_k;
        prev_slot = slot;
        prev_graph_m = graph_m;
        prev_commit_k = commit_k;
        has_prev_verify = true;
        pending_commit_sync = true;

        /* Harvest FREE exact target-model transitions from ALL verified nodes (including root & rejected branches!). */
        const int hlen = static_cast<int>(history.size());
        harvest_ctx_tail(h_arg_pinned_[0]);
        for (int m = 1; m < n_nodes; ++m) {
            int rev[kMaxTree];
            int rlen = 0;
            for (int p = m; p >= 0 && rlen < 4; p = meta.parent[p]) rev[rlen++] = p;
            int clen = 0;
            const int need_hist = std::max(0, 4 - rlen);
            const int h_start = std::max(0, hlen - 1 - need_hist);
            for (int hi = h_start; hi < hlen - 1 && clen < 4; ++hi) {
                ctx_buf[clen++] = history[static_cast<size_t>(hi)];
            }
            for (int i = rlen - 1; i >= 0 && clen < 4; --i) {
                ctx_buf[clen++] = meta.tokens[rev[i]];
            }
            if (oracle.harvest_transition(ctx_buf, clen, h_arg_pinned_[m]) && stats) ++stats->lookahead_stored;
        }

        bool aborted = false;
        out_tokens.push_back(cur_tok);
        ++produced;
        if (on_token && !on_token(cur_tok)) {
            if (commit_k > 1) state_dirty_ = true;
            aborted = true;
        }
        for (int d = 1; !aborted && d < commit_k; ++d) {
            const int wn = meta.win_path[d];
            const int32_t dt = meta.tokens[wn];
            if (stats && (la_mask & static_cast<uint16_t>(1u << wn)) != 0) ++stats->lookahead_hits;
            history.push_back(dt);
            oracle.index_last(history);
            out_tokens.push_back(dt);
            ++produced;
            if (on_token && !on_token(dt)) {
                if (d + 1 < commit_k) state_dirty_ = true;
                aborted = true;
                break;
            }
        }

        if (stats) {
            if (graph_m == 4) ++stats->verify_m4_steps;
            else if (graph_m == 8) ++stats->verify_m8_steps;
            else ++stats->verify_m16_steps;
            stats->draft_proposed += (n_nodes - 1);
            stats->draft_accepted += (commit_k - 1);
        }

        cur_tok = next_tok;
        if (hit_eos || aborted || cur_tok == cfg_.eos_id) break;
    }

    if (pending_commit_sync) {
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            state_dirty_ = true;
            return cfg_.eos_id;
        }
        flush_prev_telemetry();
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->total_emitted = produced;
        stats->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return cur_tok;
}

int32_t LfmRunner::generate_sampled(int32_t first_tok, int n_gen, const SamplerConfig& scfg,
                                    const std::vector<int32_t>& prompt_history, std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (n_gen <= 0) return first_tok;
    if (scfg.temperature <= 0.0f && scfg.repeat_penalty == 1.0f) {
        return generate_greedy_async(first_tok, n_gen, out_tokens, 16);
    }
    Sampler sampler(scfg);
    std::vector<int32_t> recent = prompt_history;
    int32_t cur = first_tok;
    for (int i = 0; i < n_gen && host_pos_ < max_ctx_ - 1; ++i) {
        out_tokens.push_back(cur);
        recent.push_back(cur);
        const uint16_t* bf16_logits = nullptr;
        int vocab = 0;
        if (!step_token_logits_bf16(cur, bf16_logits, vocab, true)) break;
        cur = sampler.sample_bf16(bf16_logits, vocab, recent);
        if (cur == cfg_.eos_id) break;
    }
    return cur;
}

std::vector<int32_t> LfmRunner::encode_text(const std::string& text, bool add_bos) const {
    if (tok_.ready()) return tok_.encode(text, add_bos, true);
    return gguf_.encode_prompt(text, add_bos);
}

std::string LfmRunner::decode_token_bytes(int32_t id) const {
    if (tok_.ready()) return tok_.decode_token_bytes(id);
    return gguf_.decode_token(id);
}

bool LfmRunner::get_logits_f32(std::vector<float>& out) {
    const uint16_t* bf16_ptr = nullptr;
    int vocab = 0;
    if (!get_logits_bf16_pinned(bf16_ptr, vocab)) {
        if (cuda_error_ || !d_logits_ || !h_logits_pinned_) return false;
        cudaStream_t st = static_cast<cudaStream_t>(stream_);
        if (cudaMemcpyAsync(h_logits_pinned_, d_logits_, static_cast<size_t>(cfg_.vocab_size) * 2,
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            cuda_error_ = true;
            return false;
        }
        bf16_ptr = h_logits_pinned_;
        vocab = cfg_.vocab_size;
    }
    out.resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) out[static_cast<size_t>(i)] = bf16_to_f32_host(bf16_ptr[i]);
    return true;
}

} /* namespace ult::runtime */
