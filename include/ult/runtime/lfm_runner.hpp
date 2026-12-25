#ifndef ULT_RUNTIME_LFM_RUNNER_HPP
#define ULT_RUNTIME_LFM_RUNNER_HPP

#include "ult/runtime/bpe_tokenizer.hpp"
#include "ult/runtime/conv_checkpoint.hpp"
#include "ult/runtime/gguf_loader.hpp"
#include "ult/runtime/kv_q8_helpers.cuh"
#include "ult/runtime/lfm_ops_tree.cuh"
#include "ult/runtime/pulse_cascade.hpp"
#include "ult/runtime/sampler.hpp"
#include "ult/core/ult_types.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ult::runtime {

struct SpecStats {
    int    verify_steps     = 0;
    int    draft_proposed   = 0;
    int    draft_accepted   = 0;
    int    fallback_steps   = 0;
    int    total_emitted    = 0;
    double elapsed_ms       = 0.0;
};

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
    float*    conv_snap  = nullptr; /* [L-1, H] snapshot for O(1) spec rollback */
    float*    conv_bx    = nullptr; /* [4, H]   tentative bx log for replay */

    /* Attention weights (when is_attn) */
    void*     wq = nullptr; GgmlType wq_t = GgmlType::Q4_K;
    void*     wk = nullptr; GgmlType wk_t = GgmlType::Q4_K;
    void*     wv = nullptr; GgmlType wv_t = GgmlType::Q4_K;
    void*     wo = nullptr; GgmlType wo_t = GgmlType::Q4_K;
    void*     wgate = nullptr; GgmlType wgate_t = GgmlType::Q4_K; /* LFM3 optional */
    float*    q_norm = nullptr;
    float*    k_norm = nullptr;
    uint16_t* k_cache = nullptr; /* FP16 head-major [n_kv, kv_cap, head_dim] (ring when kv_ring_mask != 0) */
    uint16_t* v_cache = nullptr;
    int8_t*   k_cache_q8 = nullptr; /* Wave 24: split-SoA Q8_0 head-major [n_kv, kv_cap, head_dim] */
    int8_t*   v_cache_q8 = nullptr;
    uint16_t* k_scale = nullptr;    /* Wave 24: FP16 per-token-head scales [n_kv, kv_cap] */
    uint16_t* v_scale = nullptr;
    int       kv_cap = 0;
    int       kv_ring_mask = 0;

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

    bool load(const std::string& gguf_path, int max_ctx = 4096, KvCacheType kv_type = KvCacheType::F16);
    void reset_state();

    int32_t step_token(int32_t token_id, bool use_graph = true);
    /* Zero-alloc single-sync BF16 logits step (writes into pinned host buffer). */
    bool    step_token_logits_bf16(int32_t token_id, const uint16_t*& out_bf16, int& out_vocab, bool use_graph = true);
    bool    get_logits_bf16_pinned(const uint16_t*& out_bf16, int& out_vocab);
    /* ShortConv-checkpoint arbitrary-LCP rewind helpers (exact SWA ring-wrap invariant). */
    size_t  conv_state_floats() const;
    bool    can_rewind_kv_to(int target_pos) const;
    bool    capture_conv_checkpoint(ConvCheckpoint& out) const;
    bool    restore_conv_checkpoint(const ConvCheckpoint& ckpt);
    /* Batched M in [1..4] forward pass starting at current host_pos_.
     * When compute_logits == false, skips LM head and returns true with valid KV/conv state.
     * When compute_logits == true, computes [M, vocab_size] logits and writes argmax tokens to out_argmax. */
    bool    step_batch(const int32_t* tokens, int M, bool compute_logits, int32_t* out_argmax, bool save_conv_snap = false);
    /* Rolls back KV/conv state from a speculative verify batch of length M at base_pos to accept_k in [0..M]. */
    void    rollback_after_batch(int base_pos, int accept_k);
    /* Chunked INT8 Tensor-Core Flash Prefill (v0.2.1+). Optional on_chunk_ckpt runs at non-final chunk boundaries. */
    int32_t prefill(const std::vector<int32_t>& prompt_ids,
                    const std::function<void(int, const ConvCheckpoint&)>& on_chunk_ckpt = nullptr);
    /* Legacy v0.2 M=4 prefill kept for paired A/B comparison in --bench-prefill. */
    int32_t prefill_m4(const std::vector<int32_t>& prompt_ids);
    int32_t prefill_token_by_token(const std::vector<int32_t>& prompt_ids);
    using TokenCallback = std::function<bool(int32_t)>;

    int32_t generate_greedy_async(int32_t first_tok, int n_gen, std::vector<int32_t>& out_tokens, int chunk_size = 0,
                                  const TokenCallback& on_token = nullptr,
                                  void* ev_start = nullptr, void* ev_end = nullptr,
                                  bool* out_eos_recovered = nullptr);
    /* Lossless M=4 suffix-trie speculative greedy decode with O(1) ShortConv rollback and B=1 fallback on miss. */
    int32_t generate_spec_suffix(const std::vector<int32_t>& prompt_ids, int32_t first_tok, int n_gen,
                                 std::vector<int32_t>& out_tokens, SpecStats* stats = nullptr,
                                 const TokenCallback& on_token = nullptr);
    /* v0.2.1 Ult-Pulse: Lossless CUDA-Graph M=4/M=8 tree speculative greedy decode with
     * multi-branch automaton + self-harvested lookahead pool + adaptive throughput bandit gate. */
    int32_t generate_spec_pulse(const std::vector<int32_t>& prompt_ids, int32_t first_tok, int n_gen,
                                std::vector<int32_t>& out_tokens, PulseStats* stats = nullptr,
                                const TokenCallback& on_token = nullptr);

    /* Sampled generation (uses pure C++20 Sampler when temperature > 0). */
    int32_t generate_sampled(int32_t first_tok, int n_gen, const SamplerConfig& scfg,
                             const std::vector<int32_t>& prompt_history, std::vector<int32_t>& out_tokens);

    std::vector<int32_t> encode_text(const std::string& text, bool add_bos = true) const;
    std::string          decode_token_bytes(int32_t id) const;

    bool get_logits_f32(std::vector<float>& out);

    const GgufFile&     gguf() const { return gguf_; }
    const BpeTokenizer& tokenizer() const { return tok_; }
    const LfmConfig&    config() const { return cfg_; }
    int                 position() const { return host_pos_; }
    int                 kv_hwm() const { return kv_hwm_; }
    bool                state_dirty() const { return state_dirty_; }
    bool                cuda_error() const { return cuda_error_; }
    bool                last_logits_valid() const { return last_d_logits_valid_; }
    double              vram_mb() const { return static_cast<double>(vram_bytes_) / (1024.0 * 1024.0); }
    double              load_ms() const { return load_ms_; }
    KvCacheType         kv_type() const { return kv_type_; }

private:
    bool build_decode_graph();
    bool build_tree_verify_graphs();
    bool record_tree_verify_ops(int M);
    bool step_prefill_chunk(const int32_t* d_toks, int M, int base_pos, bool compute_last_logit, int32_t* out_last_tok, bool conv_in_snap = false);
    bool launch_tc_gemm(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int M, int N, int K);
    void cleanup();
    bool record_decode_ops(bool chain_gpu);
    bool launch_gemv(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int M, int K);
    bool launch_gemv_m4(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens);
    bool launch_gemv_m8(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens);
    bool launch_gemv_m16(const void* w, GgmlType t, const BlockQ8_1* x_q8, uint16_t* out, int out_features, int K, int num_tokens);
    bool capture_conv_checkpoint_impl(ConvCheckpoint& out, int pos, bool from_snap) const;
    void* upload_tensor(const std::string& name, GgmlType* out_type, bool required = true, bool repack_q6k_soa = true);

    bool              state_dirty_ = false; /* True after EOS mid-batch; cleared by reset_state() or exact rewind */
    bool              cuda_error_  = false; /* Fatal CUDA API failure; cleared ONLY by cleanup()/load() */
    bool              last_d_logits_valid_ = false; /* True iff d_logits_ reflects current host_pos_ */
    int               kv_hwm_      = 0;     /* Monotonic high-water mark of KV slots written since reset_state() */
    int               min_swa_kv_cap_ = 0;  /* Minimum kv_cap across active SWA ring layers (0 = no ring) */
    GgufFile     gguf_;
    BpeTokenizer tok_;
    LfmConfig    cfg_;
    int         max_ctx_ = 4096;
    KvCacheType kv_type_ = KvCacheType::F16;
    int         host_pos_ = 0;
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
    float*     d_argmax_val_     = nullptr; /* [128] */
    int32_t*   d_argmax_idx_     = nullptr; /* [128] */
    uint32_t*  d_attn_done_      = nullptr; /* [8]   L2 hot atomic counters (n_kv <= 8), self-reset by last CTA */
    uint32_t*  d_lm_done_        = nullptr; /* [1]   LM-head fused argmax_stage2 counter, self-reset */
    int32_t*   d_gen_ring_   = nullptr; /* [kGenRingCap] */
    int32_t*   d_gen_idx_    = nullptr; /* [1] */
    /* M=8 Ult-Pulse tree verify scratch buffers + M=256 TC chunked prefill scratch buffers */
    uint16_t*  d_x4_          = nullptr;
    uint16_t*  d_tmp4_        = nullptr;
    uint16_t*  d_q4_          = nullptr;
    uint16_t*  d_k4_          = nullptr;
    uint16_t*  d_v4_          = nullptr;
    uint16_t*  d_gate4_       = nullptr;
    uint16_t*  d_logits4_     = nullptr;
    BlockQ8_1* d_xq8_4_       = nullptr;
    BlockQ8_1* d_ff_q8_4_     = nullptr;
    int32_t*   d_toks4_       = nullptr;
    int32_t*   d_arg4_        = nullptr;
    float*     d_lm_pv8_      = nullptr; /* [16 * kLmHeadBlocks] */
    int32_t*   d_lm_pi8_      = nullptr; /* [16 * kLmHeadBlocks] */
    float*     d_attn_acc4_   = nullptr; /* [kMaxTree, n_q, kAttnSplits, hd] */
    float*     d_attn_m4_     = nullptr; /* [kMaxTree, n_q, kAttnSplits] */
    float*     d_attn_l4_     = nullptr; /* [kMaxTree, n_q, kAttnSplits] */
    ops::DeviceTreeMeta*   d_tree_meta_      = nullptr;
    ops::DeviceCommitMeta* d_commit_meta_    = nullptr;
    ops::DeviceTreeMeta*   h_tree_meta_[2]   = {nullptr, nullptr}; /* Double-buffered pinned verify staging */
    ops::DeviceCommitMeta* h_commit_meta_[2] = {nullptr, nullptr}; /* Double-buffered pinned commit staging */
    int32_t*               h_arg_pinned_     = nullptr;            /* Pinned argmax readback (eliminates WDDM staging) */
    float*                 h_conv_stage_pinned_ = nullptr;         /* Pinned bounce buffer for ShortConv checkpoint D2H/H2D */
    uint16_t*              h_logits_pinned_  = nullptr;            /* Pinned BF16 logits buffer (zero-alloc sampling) */

    /* Device pointer arrays for fused 1-launch multi-layer commit graphs */
    float**    d_conv_bx_ptrs_    = nullptr;
    float**    d_conv_state_ptrs_ = nullptr;
    float**    d_conv_snap_ptrs_  = nullptr;
    uint16_t** d_k_cache_ptrs_    = nullptr;
    uint16_t** d_v_cache_ptrs_    = nullptr;
    int8_t**   d_k_q8_ptrs_       = nullptr;
    int8_t**   d_v_q8_ptrs_       = nullptr;
    uint16_t** d_k_scale_ptrs_    = nullptr;
    uint16_t** d_v_scale_ptrs_    = nullptr;
    int32_t*   d_n_kv_arr_        = nullptr;
    int32_t*   d_kv_cap_arr_      = nullptr;
    int32_t*   d_kv_mask_arr_     = nullptr;
    int        n_conv_layers_     = 0;
    int        n_attn_layers_     = 0;
    int        max_n_kv_          = 0;

    /* M=256 TC chunked prefill scratch */
    uint16_t*  d_x64_         = nullptr;
    uint16_t*  d_tmp64_       = nullptr;
    uint16_t*  d_q64_         = nullptr;
    uint16_t*  d_k64_         = nullptr;
    uint16_t*  d_v64_         = nullptr;
    uint16_t*  d_gate64_      = nullptr;
    uint16_t*  d_ff64_        = nullptr;
    BlockQ8_1* d_xq8_64_      = nullptr;
    BlockQ8_1* d_ff_q8_64_    = nullptr;
    int32_t*   d_toks_prefill_= nullptr;
    float*     d_sk_partial_  = nullptr; /* Wave 42: [32, 128, 128] FP32 Tail-Stream-K workspace (2 MiB) */
    uint32_t*  d_sk_flags_    = nullptr; /* Wave 42: [32] zero-init once, self-reset to 0u per launch */

    void*      d_hot_arena_     = nullptr; /* Contiguous L2-persistent decode hot scratch arena */
    size_t     hot_arena_bytes_ = 0;

    static constexpr int kMaxBatch     = 4;
    static constexpr int kMaxTree      = ops::kMaxTreeNodes; /* 16 */
    static constexpr int kPrefillChunk = 2048;
    int prefill_chunk_cap_ = kPrefillChunk;
    static constexpr int kGenRingCap   = 1024;
    static constexpr int kLmHeadBlocks = 256; /* Capacity >= ult_quant_lm_head_ctas() */
    static constexpr int kAttnSplits   = 28;

    void* stream_        = nullptr;
    void* graph_         = nullptr;
    void* gexec_         = nullptr;
    void* graph_chain_   = nullptr;
    void* gexec_chain_   = nullptr;
    void* graph_tree_m4_        = nullptr;
    void* gexec_tree_m4_        = nullptr;
    void* graph_tree_m8_        = nullptr;
    void* gexec_tree_m8_        = nullptr;
    void* graph_tree_m16_       = nullptr;
    void* gexec_tree_m16_       = nullptr;
    void* graph_commit_conv_    = nullptr;
    void* gexec_commit_conv_    = nullptr;
    void* graph_commit_conv_kv_ = nullptr;
    void* gexec_commit_conv_kv_ = nullptr;
    void* ev_step_start_[2]     = {nullptr, nullptr};
    void* ev_step_end_[2]       = {nullptr, nullptr};
    void* pulse_oracle_         = nullptr; /* Persistent UltPulseOracle (avoids per-request 3 MiB zero-fault) */
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_LFM_RUNNER_HPP */
