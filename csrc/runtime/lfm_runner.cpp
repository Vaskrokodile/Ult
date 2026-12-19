#include "lfm_runner.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ult/core/ult_math.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/ult_c_api.h"

namespace ult::runtime::ops {
void launch_embed_lookup_q6k(const BlockQ6_K* embd, const int32_t* d_tok, uint16_t* out, int n_embd, cudaStream_t s);
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_rmsnorm_f32w_bf16(const uint16_t* x, const float* w, uint16_t* out, int n, float eps, cudaStream_t s);
void launch_shortconv_gated(const uint16_t* bcx, const float* w, float* st, uint16_t* out, int H, int L, cudaStream_t s);
void launch_qk_norm_rope_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int n_q, int n_kv, int hd, float eps, float base, cudaStream_t s);
void launch_gqa_decode_f16(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* gate, uint16_t* out, const int32_t* d_pos, int n_q, int n_kv, int hd, float scale, cudaStream_t s);
void launch_q4k_swiglu(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, uint16_t* out, int M, int K, cudaStream_t s);
void launch_add_bf16(uint16_t* dst, const uint16_t* b, int n, cudaStream_t s);
void launch_argmax_bf16(const uint16_t* logits, int32_t* out_tok, int32_t* d_pos, int vocab, cudaStream_t s);
} /* namespace ult::runtime::ops */

namespace ult::runtime {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

} /* namespace */

LfmRunner::~LfmRunner() {
    if (gexec_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gexec_));
    if (graph_) cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
    for (void* p : owned_allocs_) {
        if (p) cudaFree(p);
    }
    owned_allocs_.clear();
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

void* LfmRunner::upload_tensor(const std::string& name, GgmlType* out_type, bool required) {
    const GgufTensor* t = gguf_.find_tensor(name);
    if (!t) {
        if (required) std::fprintf(stderr, "[LfmRunner] Missing required tensor: %s\n", name.c_str());
        return nullptr;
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

    if (!gguf_.open(gguf_path)) return false;
    cfg_ = gguf_.config();
    if (cfg_.n_layers <= 0 || cfg_.n_embd <= 0 || cfg_.n_ff <= 0 || cfg_.vocab_size <= 0) {
        std::fprintf(stderr, "[LfmRunner] Invalid model config in %s\n", gguf_path.c_str());
        return false;
    }

    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) return false;
    stream_ = st;

    d_embd_ = upload_tensor("token_embd.weight", &embd_t_, true);
    if (!d_embd_ || embd_t_ != GgmlType::Q6_K) {
        std::fprintf(stderr, "[LfmRunner] Expected Q6_K token_embd.weight\n");
        return false;
    }
    /* LFM2 uses token_embd_norm.weight, LFM3 uses output_norm.weight */
    GgmlType norm_t = GgmlType::F32;
    d_out_norm_ = static_cast<float*>(upload_tensor("output_norm.weight", &norm_t, false));
    if (!d_out_norm_) {
        d_out_norm_ = static_cast<float*>(upload_tensor("token_embd_norm.weight", &norm_t, true));
    }
    if (!d_out_norm_) return false;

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

        lw.attn_norm = static_cast<float*>(upload_tensor(pfx + "attn_norm.weight", nullptr, true));
        lw.ffn_norm  = static_cast<float*>(upload_tensor(pfx + "ffn_norm.weight",  nullptr, true));
        if (cfg_.has_post_norms) {
            lw.post_attn_norm = static_cast<float*>(upload_tensor(pfx + "post_attention_norm.weight", nullptr, false));
            lw.post_ffw_norm  = static_cast<float*>(upload_tensor(pfx + "post_ffw_norm.weight", nullptr, false));
        }

        if (lw.is_attn) {
            lw.wq     = upload_tensor(pfx + "attn_q.weight", &lw.wq_t, true);
            lw.wk     = upload_tensor(pfx + "attn_k.weight", &lw.wk_t, true);
            lw.wv     = upload_tensor(pfx + "attn_v.weight", &lw.wv_t, true);
            lw.wo     = upload_tensor(pfx + "attn_output.weight", &lw.wo_t, true);
            lw.q_norm = static_cast<float*>(upload_tensor(pfx + "attn_q_norm.weight", nullptr, true));
            lw.k_norm = static_cast<float*>(upload_tensor(pfx + "attn_k_norm.weight", nullptr, true));
            lw.wgate  = upload_tensor(pfx + "attn_gate.weight", &lw.wgate_t, false);
            const size_t kv_bytes = static_cast<size_t>(max_ctx_) * static_cast<size_t>(n_kv) *
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
            lw.k_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
            lw.v_cache = static_cast<uint16_t*>(alloc_zero(kv_bytes));
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm || !lw.k_cache || !lw.v_cache) {
                return false;
            }
        } else {
            lw.conv_w   = static_cast<float*>(upload_tensor(pfx + "shortconv.conv.weight", nullptr, true));
            lw.conv_in  = upload_tensor(pfx + "shortconv.in_proj.weight", &lw.conv_in_t, true);
            lw.conv_out = upload_tensor(pfx + "shortconv.out_proj.weight", &lw.conv_out_t, true);
            const size_t st_bytes = static_cast<size_t>(H) * static_cast<size_t>(std::max(1, L - 1)) * sizeof(float);
            lw.conv_state = static_cast<float*>(alloc_zero(st_bytes));
            if (!lw.conv_w || !lw.conv_in || !lw.conv_out || !lw.conv_state) return false;
        }

        lw.ffn_gate = upload_tensor(pfx + "ffn_gate.weight", &lw.fg_t, true);
        lw.ffn_up   = upload_tensor(pfx + "ffn_up.weight",   &lw.fu_t, true);
        lw.ffn_down = upload_tensor(pfx + "ffn_down.weight", &lw.fd_t, true);
        if (!lw.attn_norm || !lw.ffn_norm || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) return false;
    }

    const int max_tmp = std::max(3 * H, cfg_.n_ff);
    d_x_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_tmp_     = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(max_tmp) * 2));
    d_q_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_k_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_v_       = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(H) * 2));
    d_gate_    = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.n_head) * 2));
    d_ff_      = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.n_ff) * 2));
    d_logits_  = static_cast<uint16_t*>(alloc_zero(static_cast<size_t>(cfg_.vocab_size) * 2));
    d_xq8_     = static_cast<BlockQ8_1*>(alloc_zero(static_cast<size_t>(max_tmp / 32) * sizeof(BlockQ8_1)));
    d_pos_     = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_tok_in_  = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));
    d_tok_out_ = static_cast<int32_t*>(alloc_zero(sizeof(int32_t)));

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
            const size_t sb = static_cast<size_t>(cfg_.n_embd) * static_cast<size_t>(std::max(1, cfg_.conv_l_cache - 1)) * sizeof(float);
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
            rc = ult_quant_gemv_q6k(static_cast<const BlockQ6_K*>(w), x_q8, out, M, K, stream_);
            break;
        default:
            return false;
    }
    return rc == ULT_OK;
}

void LfmRunner::record_decode_ops() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const int H = cfg_.n_embd;
    const int I = cfg_.n_ff;
    const int n_q = cfg_.n_head;
    const int hd = cfg_.head_dim;
    const float eps = cfg_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    /* 1. Embedding lookup straight from Q6_K table */
    ops::launch_embed_lookup_q6k(static_cast<const BlockQ6_K*>(d_embd_), d_tok_in_, d_x_, H, st);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];

        /* Pre-attention/conv RMSNorm -> Q8_1 */
        ops::launch_rmsnorm_f32w_q8_1(d_x_, lw.attn_norm, d_xq8_, H, eps, st);

        if (lw.is_attn) {
            const int n_kv = cfg_.n_head_kv[static_cast<size_t>(l)];
            launch_gemv(lw.wq, lw.wq_t, d_xq8_, d_q_, n_q * hd, H);
            launch_gemv(lw.wk, lw.wk_t, d_xq8_, d_k_, n_kv * hd, H);
            launch_gemv(lw.wv, lw.wv_t, d_xq8_, d_v_, n_kv * hd, H);
            if (lw.wgate) {
                launch_gemv(lw.wgate, lw.wgate_t, d_xq8_, d_gate_, n_q, H);
            }
            ops::launch_qk_norm_rope_kv(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm,
                                        lw.k_cache, lw.v_cache, d_pos_, n_q, n_kv, hd, eps, cfg_.rope_freq_base, st);
            ops::launch_gqa_decode_f16(d_q_, lw.k_cache, lw.v_cache, lw.wgate ? d_gate_ : nullptr,
                                       d_tmp_, d_pos_, n_q, n_kv, hd, attn_scale, st);
            ult_quantize_bf16_to_q8_1(d_tmp_, d_xq8_, 1, H, stream_);
            launch_gemv(lw.wo, lw.wo_t, d_xq8_, d_tmp_, H, H);
        } else {
            launch_gemv(lw.conv_in, lw.conv_in_t, d_xq8_, d_tmp_, 3 * H, H);
            ops::launch_shortconv_gated(d_tmp_, lw.conv_w, lw.conv_state, d_q_, H, cfg_.conv_l_cache, st);
            ult_quantize_bf16_to_q8_1(d_q_, d_xq8_, 1, H, stream_);
            launch_gemv(lw.conv_out, lw.conv_out_t, d_xq8_, d_tmp_, H, H);
        }

        if (lw.post_attn_norm) {
            ops::launch_rmsnorm_f32w_bf16(d_tmp_, lw.post_attn_norm, d_tmp_, H, eps, st);
        }

        /* Fused Residual + FFN RMSNorm + Q8_1 (saves 2 launches & 2 HBM passes!) */
        ops::launch_res_rmsnorm_f32w_q8_1(d_x_, d_tmp_, lw.ffn_norm, d_x_, d_xq8_, H, eps, st);

        /* SwiGLU FFN: fused 1-launch Q4_K Gate+Up+SwiGLU when both are Q4_K! */
        if (lw.fg_t == GgmlType::Q4_K && lw.fu_t == GgmlType::Q4_K) {
            ops::launch_q4k_swiglu(static_cast<const BlockQ4_K*>(lw.ffn_gate),
                                   static_cast<const BlockQ4_K*>(lw.ffn_up),
                                   d_xq8_, d_ff_, I, H, st);
        } else {
            launch_gemv(lw.ffn_gate, lw.fg_t, d_xq8_, d_tmp_, I, H);
            launch_gemv(lw.ffn_up,   lw.fu_t, d_xq8_, d_ff_,  I, H);
        }
        ult_quantize_bf16_to_q8_1(d_ff_, d_xq8_, 1, I, stream_);
        launch_gemv(lw.ffn_down, lw.fd_t, d_xq8_, d_tmp_, H, I);

        if (lw.post_ffw_norm) {
            ops::launch_rmsnorm_f32w_bf16(d_tmp_, lw.post_ffw_norm, d_tmp_, H, eps, st);
        }
        ops::launch_add_bf16(d_x_, d_tmp_, H, st);
    }

    /* Final RMSNorm -> Q8_1 -> tied Q6_K LM head -> GPU argmax + d_pos++ */
    ops::launch_rmsnorm_f32w_q8_1(d_x_, d_out_norm_, d_xq8_, H, eps, st);
    launch_gemv(d_embd_, embd_t_, d_xq8_, d_logits_, cfg_.vocab_size, H);
    ops::launch_argmax_bf16(d_logits_, d_tok_out_, d_pos_, cfg_.vocab_size, st);
}

bool LfmRunner::build_decode_graph() {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
    record_decode_ops();
    if (cudaStreamEndCapture(st, &g) != cudaSuccess || !g) return false;
    if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess || !ge) {
        cudaGraphDestroy(g);
        return false;
    }
    graph_ = g;
    gexec_ = ge;
    return true;
}

int32_t LfmRunner::step_token(int32_t token_id, bool use_graph) {
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    if (host_pos_ >= max_ctx_ - 1) return cfg_.eos_id;
    cudaMemcpyAsync(d_tok_in_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, st);
    if (use_graph && gexec_) {
        cudaGraphLaunch(static_cast<cudaGraphExec_t>(gexec_), st);
    } else {
        record_decode_ops();
    }
    int32_t next_tok = 0;
    cudaMemcpyAsync(&next_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    ++host_pos_;
    return next_tok;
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
