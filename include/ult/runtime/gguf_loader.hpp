#ifndef ULT_RUNTIME_GGUF_LOADER_HPP
#define ULT_RUNTIME_GGUF_LOADER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ult::runtime {

enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
};

struct GgufTensor {
    std::string          name;
    std::vector<int64_t> dims;       /* GGUF order: ne0 (innermost), ne1, ... */
    GgmlType             type = GgmlType::F32;
    uint64_t             rel_offset = 0;
    size_t               byte_size  = 0;
    const uint8_t*       data       = nullptr;
};

struct LfmConfig {
    std::string arch;
    int   n_layers           = 0;
    int   n_embd             = 0;
    int   n_ff               = 0;
    int   n_head             = 0;
    std::vector<int>  n_head_kv;    /* per layer; 0 = ShortConv layer, >0 = GQA attention layer */
    std::vector<bool> is_swa;       /* per layer; true = sliding-window attention (LFM3) */
    int   head_dim           = 0;
    int   sliding_window     = 0;   /* 0 = disabled, >0 = SWA window width (LFM3: 256) */
    int   conv_l_cache       = 0;
    float rope_freq_base     = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_eps            = 1.0e-5f;
    int   vocab_size         = 0;
    int   bos_id             = 1;
    int   eos_id             = 7;
    bool  add_bos_token      = true;
    bool  add_eos_token      = false;
    bool  has_post_norms     = false; /* LFM3: post_attention_norm, post_ffw_norm */
    std::string tokenizer_pre;        /* e.g. "lfm2", "qwen4" */
    std::string chat_template;
};

/* Overflow-safe zero-copy Win32 memory-mapped GGUF v2/v3 reader. */
class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path);
    void close();

    const LfmConfig&                config() const { return cfg_; }
    const std::vector<std::string>& vocab() const { return vocab_; }
    const std::vector<std::string>& merges() const { return merges_; }
    const std::vector<int32_t>&     token_types() const { return token_types_; }
    const GgufTensor*               find_tensor(const std::string& name) const;
    size_t                          file_size() const { return file_size_; }

    static size_t compute_tensor_bytes(GgmlType type, const std::vector<int64_t>& dims, bool* ok);

    /* Minimal greedy longest-match encoder + GPT-2 byte-level decoder (legacy fallback). */
    std::vector<int32_t> encode_prompt(const std::string& text, bool add_bos = true) const;
    std::string          decode_token(int32_t id) const;

private:
    void* file_handle_ = nullptr;
    void* map_handle_  = nullptr;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;

    LfmConfig cfg_;
    std::vector<std::string> vocab_;
    std::vector<std::string> merges_;
    std::vector<int32_t>     token_types_;
    std::unordered_map<std::string, GgufTensor> tensors_;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_GGUF_LOADER_HPP */
