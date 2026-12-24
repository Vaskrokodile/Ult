#ifndef ULT_RUNTIME_SAMPLER_HPP
#define ULT_RUNTIME_SAMPLER_HPP

#include <cstdint>
#include <vector>

namespace ult::runtime {

struct SamplerConfig {
    float    temperature    = 0.0f;  /* 0.0 = exact greedy argmax (zero-sync GPU fast path) */
    int      top_k          = 0;     /* 0 = disabled */
    float    top_p          = 1.0f;  /* 1.0 = disabled */
    float    min_p          = 0.0f;  /* 0.0 = disabled */
    float    repeat_penalty = 1.0f;  /* 1.0 = disabled */
    int      repeat_window  = 64;
    uint64_t seed           = 42;
};

/* Deterministic zero-dependency xoshiro256++ sampler for CPU logits. */
class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = SamplerConfig{});

    void reset(uint64_t seed);
    void set_config(const SamplerConfig& cfg) { cfg_ = cfg; }
    const SamplerConfig& config() const { return cfg_; }

    /* Sample next token from vocab_size FP32 logits; recent_tokens may be empty. */
    int32_t sample(const std::vector<float>& logits, const std::vector<int32_t>& recent_tokens);
    /* Zero-alloc sample next token directly from BF16 logits pointer (no FP32 conversion alloc). */
    int32_t sample_bf16(const uint16_t* logits_bf16, int vocab, const std::vector<int32_t>& recent_tokens);

private:
    struct Cand {
        float   logit = 0.0f;
        int32_t id    = 0;
    };

    template <typename FetchFn>
    int32_t sample_impl(int vocab, FetchFn&& fetch, const std::vector<int32_t>& recent_tokens);

    uint64_t next_u64();
    float    next_f32_01();

    SamplerConfig      cfg_;
    uint64_t           s_[4] = {};
    std::vector<Cand>  cand_buf_;
    std::vector<float> prob_buf_;
    std::vector<uint8_t> pen_cnt_buf_;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_SAMPLER_HPP */
