#ifndef ULT_RUNTIME_LFM_RUNNER_HPP
#define ULT_RUNTIME_LFM_RUNNER_HPP

#include "ult/runtime/gguf_loader.hpp"
#include "ult/core/ult_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ult::runtime {

struct LayerWeightsGpu {
    bool is_attn = false;
    bool is_swa  = false;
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
    float*    conv_state = nullptr; /* [L-1, H] coalesced ring buffer */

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

    int32_t step_token(int32_t token_id, bool use_graph = true);
    int32_t prefill(const std::vector<int32_t>& prompt_ids);
    int32_t generate_greedy_async(int32_t first_tok, int n_gen, std::vector<int32_t>& out_tokens, int chunk_size = 0);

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
    void* upload_tensor(const std::string& name, GgmlType* out_type, bool required = true, bool repack_q6k_soa = true);

    GgufFile  gguf_;
    LfmConfig cfg_;
    int       max_ctx_ = 4096;
    int       host_pos_ = 0;
    size_t    vram_bytes_ = 0;
    double    load_ms_ = 0.0;

    /* Global weights */
    uint8_t*  d_embd_soa_  = nullptr;
    size_t    embd_stride_ = 0;
    GgmlType  embd_t_      = GgmlType::Q6_K;
    float*    d_out_norm_  = nullptr;
    void*     d_rope_full_ = nullptr; /* float2 [max_ctx, hd/2] */
    void*     d_rope_swa_  = nullptr; /* float2 [max_ctx, hd/2] (optional, LFM3 SWA) */
    std::vector<LayerWeightsGpu> layers_;
    std::vector<void*> owned_allocs_;

    /* Scratch activations (BF16 + Q8_1) */
    uint16_t*  d_x_          = nullptr;
    uint16_t*  d_tmp_        = nullptr;
    uint16_t*  d_q_          = nullptr;
    uint16_t*  d_k_          = nullptr;
    uint16_t*  d_v_          = nullptr;
    uint16_t*  d_gate_       = nullptr;
    uint16_t*  d_ff_         = nullptr;
    uint16_t*  d_logits_     = nullptr;
    BlockQ8_1* d_xq8_        = nullptr;
    BlockQ8_1* d_ff_q8_      = nullptr; /* Separate output buffer prevents cross-CTA race in SwiGLU->Q8_1 */
    float*     d_attn_acc_   = nullptr; /* [n_q, 8, hd] */
    float*     d_attn_m_     = nullptr; /* [n_q, 8] */
    float*     d_attn_l_     = nullptr; /* [n_q, 8] */
    int32_t*   d_pos_        = nullptr;
    int32_t*   d_tok_in_     = nullptr;
    int32_t*   d_tok_out_    = nullptr;
    float*     d_argmax_val_ = nullptr; /* [128] */
    int32_t*   d_argmax_idx_ = nullptr; /* [128] */
    int32_t*   d_gen_ring_   = nullptr; /* [kGenRingCap] */
    int32_t*   d_gen_idx_    = nullptr; /* [1] */
    static constexpr int kGenRingCap   = 1024;
    static constexpr int kLmHeadBlocks = 128;
    static constexpr int kAttnSplits   = 8;

    void* stream_      = nullptr;
    void* graph_       = nullptr;
    void* gexec_       = nullptr;
    void* graph_chain_ = nullptr;
    void* gexec_chain_ = nullptr;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_LFM_RUNNER_HPP */
