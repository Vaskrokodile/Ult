#include "ult/runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>
#include <utility>

namespace ult::runtime {

namespace {

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

} /* namespace */

Sampler::Sampler(SamplerConfig cfg) : cfg_(cfg) {
    reset(cfg.seed);
}

void Sampler::reset(uint64_t seed) {
    uint64_t x = seed;
    s_[0] = splitmix64(x);
    s_[1] = splitmix64(x);
    s_[2] = splitmix64(x);
    s_[3] = splitmix64(x);
}

uint64_t Sampler::next_u64() {
    const uint64_t result = rotl64(s_[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl64(s_[3], 45);
    return result;
}

float Sampler::next_f32_01() {
    /* Uniform [0, 1) using top 24 bits. */
    return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
}

int32_t Sampler::sample(const std::vector<float>& logits, const std::vector<int32_t>& recent_tokens) {
    if (logits.empty()) return 0;
    const int vocab = static_cast<int>(logits.size());

    /* Fast greedy argmax (exact tie-break: lowest index wins). */
    if (cfg_.temperature <= 0.0f) {
        if (cfg_.repeat_penalty == 1.0f || recent_tokens.empty()) {
            float best = -FLT_MAX;
            int32_t bi = 0;
            for (int i = 0; i < vocab; ++i) {
                const float raw = logits[static_cast<size_t>(i)];
                const float v = std::isnan(raw) ? -FLT_MAX : (std::isinf(raw) ? (raw > 0.0f ? FLT_MAX : -FLT_MAX) : raw);
                if (v > best) { best = v; bi = i; }
            }
            return bi;
        }
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        const float raw = logits[static_cast<size_t>(i)];
        const float v = std::isnan(raw) ? -FLT_MAX : (std::isinf(raw) ? (raw > 0.0f ? FLT_MAX : -FLT_MAX) : raw);
        cand[static_cast<size_t>(i)] = {v, i};
    }

    if (cfg_.repeat_penalty != 1.0f && cfg_.repeat_penalty > 0.0f && !recent_tokens.empty()) {
        const size_t n_rec = recent_tokens.size();
        const size_t start = (cfg_.repeat_window > 0 && n_rec > static_cast<size_t>(cfg_.repeat_window))
                                 ? (n_rec - static_cast<size_t>(cfg_.repeat_window)) : 0;
        for (size_t k = start; k < n_rec; ++k) {
            const int32_t tid = recent_tokens[k];
            if (tid >= 0 && tid < vocab) {
                float& lv = cand[static_cast<size_t>(tid)].first;
                if (lv > -FLT_MAX * 0.5f) {
                    lv = (lv > 0.0f) ? (lv / cfg_.repeat_penalty) : (lv * cfg_.repeat_penalty);
                }
            }
        }
    }

    if (cfg_.temperature <= 0.0f) {
        float best = -FLT_MAX;
        int32_t bi = 0;
        for (const auto& p : cand) {
            if (p.first > best || (p.first == best && p.second < bi)) {
                best = p.first;
                bi = p.second;
            }
        }
        return bi;
    }

    int k = vocab;
    if (cfg_.top_k > 0 && cfg_.top_k < k) k = cfg_.top_k;
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    cand.resize(static_cast<size_t>(k));

    const float inv_t = 1.0f / cfg_.temperature;
    const float max_l = cand[0].first * inv_t;
    std::vector<float> probs(cand.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        const float p = std::exp(cand[i].first * inv_t - max_l);
        probs[i] = p;
        sum += static_cast<double>(p);
    }
    if (!(sum > 0.0)) return cand[0].second;

    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float& p : probs) p *= inv_sum;

    /* Apply min_p filter relative to top token probability. */
    size_t kept = probs.size();
    if (cfg_.min_p > 0.0f) {
        const float thresh = probs[0] * cfg_.min_p;
        for (size_t i = 1; i < kept; ++i) {
            if (probs[i] < thresh) { kept = i; break; }
        }
    }

    /* Apply top_p nucleus filter. */
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < kept; ++i) {
            cum += probs[i];
            if (cum >= cfg_.top_p) { kept = i + 1; break; }
        }
    }
    if (kept == 0) kept = 1;

    float kept_sum = 0.0f;
    for (size_t i = 0; i < kept; ++i) kept_sum += probs[i];
    const float u = next_f32_01() * kept_sum;
    float acc = 0.0f;
    for (size_t i = 0; i < kept; ++i) {
        acc += probs[i];
        if (u <= acc) return cand[i].second;
    }
    return cand[kept - 1].second;
}

} /* namespace ult::runtime */
