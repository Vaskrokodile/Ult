#ifndef ULT_RUNTIME_LFM_RUNNER_HPP
#define ULT_RUNTIME_LFM_RUNNER_HPP

#include "gguf_loader.hpp"
#include "ult/core/ult_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ult::runtime {

struct LayerWeightsGpu {
    bool is_attn = false;
    float*    attn_norm = nullptr;
    float*    ffn_norm  = nullptr;
    float*    post_attn_norm = nullptr; /* LFM3 only */
    float*    post_ffw_norm  = nullptr; /* LFM3 only */

    /* ShortConv weights (when !is_attn) */
    float*    conv_w     = nullptr;
    void*     conv_in    = nullptr;
    GgmlType  conv_in_t  = GgmlType::Q4_K;
    void*     conv_out   = nullptr;
    GgmlType  conv_out_t = GgmlType::Q4_K;
    float*    conv_state = nullptr; /* [H, L-1] */

    /* Attention weights (when is_attn) */
    void*     wq = nullptr; GgmlType wq_t = GgmlType::Q4_K;
    void*     wk = nullptr; GgmlType wk_t = GgmlType::Q4_K;
    void*     wv = nullptr; GgmlType wv_t = GgmlType::Q4_K;
    void*     wo = nullptr; GgmlType wo_t = GgmlType::Q4_K;
    void*     wgate = nullptr; GgmlType wgate_t = GgmlType::Q4_K; /* LFM3 optional */
    float*    q_norm = nullptr;
    float*    k_norm = nullptr;
    uint16_t* k_cache = nullptr; /* FP16 [max_ctx, n_kv, head_dim] */
    uint16_t* v_cache = nullptr;

    /* FFN SwiGLU weights */
    void*     ffn_gate = nullptr; GgmlType fg_t = GgmlType::Q4_K;
    void*     ffn_up   = nullptr; GgmlType fu_t = GgmlType::Q4_K;
    void*     ffn_down = nullptr; GgmlType fd_t = GgmlType::Q4_K;
};

/* Pure C++20 native CUDA-Graph GGUF runner for LFM2 & LFM3 (zero Python, zero NVRTC). */
class LfmRunner {
public:
    LfmRunner() = default;
    ~LfmRunner();

    LfmRunner(const LfmRunner&) = delete;
    LfmRunner& operator=(const LfmRunner&) = delete;

    bool load(const std::string& gguf_path, int max_ctx = 4096);
    void reset_state();

    /* Feeds one token through the full model (returns next greedy argmax token ID). */
    int32_t step_token(int32_t token_id, bool use_graph = true);

    /* Runs real prompt prefill token-by-token (fills real KV cache & ShortConv state). */
    int32_t prefill(const std::vector<int32_t>& prompt_ids);

    /* Zero-sync GPU-chained greedy generation: replays CUDA graph n_gen times
     * without per-token H2D/D2H or cudaStreamSynchronize.
     * Note: chunk_size == 0 disables early EOS stopping for fixed-length benchmarking.
     * Writes generated tokens (starting with first_tok) into out_tokens and
     * returns the next predicted token after the sequence. */
    int32_t generate_greedy_async(int32_t first_tok, int n_gen, std::vector<int32_t>& out_tokens, int chunk_size = 0);

    /* Copies current output logits (vocab_size floats) for parity auditing. */
    bool get_logits_f32(std::vector<float>& out);

    const GgufFile&  gguf() const { return gguf_; }
    const LfmConfig& config() const { return cfg_; }
    int              position() const { return host_pos_; }
    double           vram_mb() const { return static_cast<double>(vram_bytes_) / (1024.0 * 1024.0); }
    double           load_ms() const { return load_ms_; }

private:
    bool build_decode_graph();
    bool record_decode_ops(bool chain_gpu);
    bool launch_gemv(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int M, int K);
    void* upload_tensor(const std::string& name, GgmlType* out_type, bool required = true);

    GgufFile  gguf_;
    LfmConfig cfg_;
    int       max_ctx_ = 4096;
    int       host_pos_ = 0;
    size_t    vram_bytes_ = 0;
    double    load_ms_ = 0.0;

    /* Global weights */
    void*     d_embd_    = nullptr; GgmlType embd_t_ = GgmlType::Q6_K;
    float*    d_out_norm_ = nullptr;
    std::vector<LayerWeightsGpu> layers_;
    std::vector<void*> owned_allocs_;

    /* Scratch activations (BF16 + Q8_1) */
    uint16_t*  d_x_       = nullptr; /* residual stream [H] */
    uint16_t*  d_tmp_     = nullptr; /* [max(3*H, n_ff)] */
    uint16_t*  d_q_       = nullptr; /* [H] */
    uint16_t*  d_k_       = nullptr; /* [H] */
    uint16_t*  d_v_       = nullptr; /* [H] */
    uint16_t*  d_gate_    = nullptr; /* [n_head] */
    uint16_t*  d_ff_      = nullptr; /* [n_ff] */
    uint16_t*  d_logits_  = nullptr; /* [vocab] */
    BlockQ8_1* d_xq8_     = nullptr; /* [max(H, n_ff) / 32] */
    int32_t*   d_pos_        = nullptr;
    int32_t*   d_tok_in_     = nullptr;
    int32_t*   d_tok_out_    = nullptr;
    float*     d_argmax_val_ = nullptr; /* [32] */
    int32_t*   d_argmax_idx_ = nullptr; /* [32] */
    int32_t*   d_gen_ring_   = nullptr; /* [kGenRingCap] */
    int32_t*   d_gen_idx_    = nullptr; /* [1] */
    static constexpr int kGenRingCap = 1024;

    void* stream_       = nullptr;
    void* graph_        = nullptr;
    void* gexec_        = nullptr;
    void* graph_chain_  = nullptr;
    void* gexec_chain_  = nullptr;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_LFM_RUNNER_HPP */
