#include "ult/runtime/sampler.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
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

static inline float sanitize_logit(float raw) {
    return std::isnan(raw) ? -FLT_MAX : (std::isinf(raw) ? (raw > 0.0f ? FLT_MAX : -FLT_MAX) : raw);
}

static inline float bf16_to_f32_fast(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float apply_penalty_n(float v, float penalty, int count) {
    if (v <= -FLT_MAX * 0.5f) return v;
    for (int c = 0; c < count; ++c) {
        v = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
    return v;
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

template <typename FetchFn>
int32_t Sampler::sample_impl(int vocab, FetchFn&& fetch, const std::vector<int32_t>& recent_tokens) {
    if (vocab <= 0) return 0;

    /* Prepare exact repeat-penalty multiplicity lookup with zero vocab-sized alloc in common case (window <= 64). */
    const bool use_penalty = (cfg_.repeat_penalty != 1.0f && cfg_.repeat_penalty > 0.0f && !recent_tokens.empty());
    uint64_t bloom[4] = {};
    int32_t  rec_id[64] = {};
    uint8_t  rec_cnt[64] = {};
    int      n_rec_uniq = 0;
    bool     use_full_pen = false;

    if (use_penalty) {
        const size_t n_rec = recent_tokens.size();
        const size_t win = (cfg_.repeat_window > 0) ? static_cast<size_t>(cfg_.repeat_window) : n_rec;
        const size_t start = (n_rec > win) ? (n_rec - win) : 0;
        if (n_rec - start <= 64) {
            for (size_t k = start; k < n_rec; ++k) {
                const int32_t tid = recent_tokens[k];
                if (tid < 0 || tid >= vocab) continue;
                const uint32_t b = static_cast<uint32_t>(tid) & 255u;
                bloom[b >> 6] |= (1ULL << (b & 63u));
                int found = -1;
                for (int u = 0; u < n_rec_uniq; ++u) {
                    if (rec_id[u] == tid) { found = u; break; }
                }
                if (found >= 0) {
                    if (rec_cnt[found] < 255u) ++rec_cnt[found];
                } else {
                    rec_id[n_rec_uniq] = tid;
                    rec_cnt[n_rec_uniq] = 1;
                    ++n_rec_uniq;
                }
            }
        } else {
            use_full_pen = true;
            pen_cnt_buf_.assign(static_cast<size_t>(vocab), 0);
            for (size_t k = start; k < n_rec; ++k) {
                const int32_t tid = recent_tokens[k];
                if (tid >= 0 && tid < vocab && pen_cnt_buf_[static_cast<size_t>(tid)] < 255u) {
                    ++pen_cnt_buf_[static_cast<size_t>(tid)];
                }
            }
        }
    }

    auto penalized_logit = [&](int i) -> float {
        float v = sanitize_logit(fetch(i));
        if (!use_penalty) return v;
        if (!use_full_pen) {
            const uint32_t b = static_cast<uint32_t>(i) & 255u;
            if ((bloom[b >> 6] & (1ULL << (b & 63u))) == 0ULL) return v;
            for (int u = 0; u < n_rec_uniq; ++u) {
                if (rec_id[u] == i) return apply_penalty_n(v, cfg_.repeat_penalty, static_cast<int>(rec_cnt[u]));
            }
            return v;
        }
        const uint8_t c = pen_cnt_buf_[static_cast<size_t>(i)];
        return (c > 0) ? apply_penalty_n(v, cfg_.repeat_penalty, static_cast<int>(c)) : v;
    };

    /* Fast greedy argmax (exact tie-break: lowest index wins, zero allocations). */
    if (cfg_.temperature <= 0.0f) {
        float best = -FLT_MAX;
        int32_t bi = 0;
        for (int i = 0; i < vocab; ++i) {
            const float v = penalized_logit(i);
            if (v > best) { best = v; bi = i; }
        }
        return bi;
    }

    auto better = [](const Cand& a, const Cand& b) {
        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
    };

    const float inv_t = 1.0f / cfg_.temperature;
    const bool has_topk = (cfg_.top_k > 0 && cfg_.top_k < vocab);
    double sum = 0.0;
    bool   sum_ready = false;

    cand_buf_.clear();
    if (has_topk) {
        /* Single-pass bounded min-heap of size K (worst kept item at cand_buf_[0]). */
        const size_t k = static_cast<size_t>(cfg_.top_k);
        if (cand_buf_.capacity() < k) cand_buf_.reserve(k);
        for (int i = 0; i < vocab; ++i) {
            const float v = penalized_logit(i);
            if (cand_buf_.size() < k) {
                cand_buf_.push_back(Cand{v, i});
                if (cand_buf_.size() == k) {
                    std::make_heap(cand_buf_.begin(), cand_buf_.end(), better);
                }
            } else {
                const Cand& worst = cand_buf_[0];
                if (v > worst.logit || (v == worst.logit && i < worst.id)) {
                    std::pop_heap(cand_buf_.begin(), cand_buf_.end(), better);
                    cand_buf_.back() = Cand{v, i};
                    std::push_heap(cand_buf_.begin(), cand_buf_.end(), better);
                }
            }
        }
        std::sort(cand_buf_.begin(), cand_buf_.end(), better);
    } else if (cfg_.min_p > 0.0f || (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f)) {
        /* Exact two-pass top_k == 0 fast path preserving full partition function Z (delta >= -25). */
        float max_logit = -FLT_MAX;
        for (int i = 0; i < vocab; ++i) {
            const float v = penalized_logit(i);
            if (v > max_logit) max_logit = v;
        }
        const float max_l = max_logit * inv_t;
        if (!std::isfinite(max_l)) {
            int32_t bi = 0;
            float best = -FLT_MAX;
            for (int i = 0; i < vocab; ++i) {
                const float v = penalized_logit(i);
                if (v > best) { best = v; bi = i; }
            }
            return bi;
        }
        const bool min_p_only = (cfg_.min_p > 0.0f) && !(cfg_.top_p > 0.0f && cfg_.top_p < 1.0f);
        const float cut = (cfg_.min_p > 0.0f) ? (std::log(cfg_.min_p) - 1e-4f) : -14.0f;

        if (cand_buf_.capacity() < 512) cand_buf_.reserve(512);
        double cand_exp_sum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const float v = penalized_logit(i);
            const float delta = v * inv_t - max_l;
            if (delta < -25.0f && !min_p_only) continue;
            if (delta >= cut) {
                cand_buf_.push_back(Cand{v, i});
                if (!min_p_only) {
                    const double e = static_cast<double>(std::exp(delta));
                    sum += e;
                    cand_exp_sum += e;
                }
            } else if (!min_p_only) {
                sum += static_cast<double>(std::exp(delta));
            }
        }
        if (!min_p_only && cfg_.min_p <= 0.0f && cfg_.top_p > 0.0f && cfg_.top_p < 1.0f &&
            cand_exp_sum < static_cast<double>(cfg_.top_p) * sum) {
            /* Rare ultra-flat distribution fallback: keep all active tail tokens (delta >= -25). */
            cand_buf_.clear();
            sum = 0.0;
            for (int i = 0; i < vocab; ++i) {
                const float v = penalized_logit(i);
                const float delta = v * inv_t - max_l;
                if (delta >= -25.0f) {
                    cand_buf_.push_back(Cand{v, i});
                    sum += static_cast<double>(std::exp(delta));
                }
            }
        }
        if (cand_buf_.empty()) {
            /* Defensive fallback if max_logit == -FLT_MAX across all tokens. */
            return 0;
        }
        std::sort(cand_buf_.begin(), cand_buf_.end(), better);
        sum_ready = !min_p_only;
    } else {
        /* Pure temperature sampling with neither top_k, min_p, nor top_p. */
        cand_buf_.resize(static_cast<size_t>(vocab));
        for (int i = 0; i < vocab; ++i) {
            cand_buf_[static_cast<size_t>(i)] = Cand{penalized_logit(i), i};
        }
        std::sort(cand_buf_.begin(), cand_buf_.end(), better);
    }

    const float max_l = cand_buf_[0].logit * inv_t;
    const size_t n_cand = cand_buf_.size();
    prob_buf_.resize(n_cand);
    double kept_z = 0.0;
    for (size_t i = 0; i < n_cand; ++i) {
        const float p = std::exp(cand_buf_[i].logit * inv_t - max_l);
        prob_buf_[i] = p;
        kept_z += static_cast<double>(p);
    }
    const double total_z = sum_ready ? std::max(sum, kept_z) : kept_z;
    if (!(total_z > 0.0)) return cand_buf_[0].id;

    const float inv_sum = static_cast<float>(1.0 / total_z);
    for (float& p : prob_buf_) p *= inv_sum;

    /* Apply exact min_p filter relative to top token probability. */
    size_t kept = n_cand;
    if (cfg_.min_p > 0.0f) {
        const float thresh = prob_buf_[0] * cfg_.min_p;
        for (size_t i = 1; i < kept; ++i) {
            if (prob_buf_[i] < thresh) { kept = i; break; }
        }
    }

    /* Apply exact top_p nucleus filter against the full partition function Z. */
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < kept; ++i) {
            cum += prob_buf_[i];
            if (cum >= cfg_.top_p) { kept = i + 1; break; }
        }
    }
    if (kept == 0) kept = 1;

    float kept_sum = 0.0f;
    for (size_t i = 0; i < kept; ++i) kept_sum += prob_buf_[i];
    const float u = next_f32_01() * kept_sum;
    float acc = 0.0f;
    for (size_t i = 0; i < kept; ++i) {
        acc += prob_buf_[i];
        if (u <= acc) return cand_buf_[i].id;
    }
    return cand_buf_[kept - 1].id;
}

int32_t Sampler::sample(const std::vector<float>& logits, const std::vector<int32_t>& recent_tokens) {
    if (logits.empty()) return 0;
    return sample_impl(static_cast<int>(logits.size()),
                       [&](int i) { return logits[static_cast<size_t>(i)]; },
                       recent_tokens);
}

int32_t Sampler::sample_bf16(const uint16_t* logits_bf16, int vocab, const std::vector<int32_t>& recent_tokens) {
    if (!logits_bf16 || vocab <= 0) return 0;
    return sample_impl(vocab,
                       [&](int i) { return bf16_to_f32_fast(logits_bf16[static_cast<size_t>(i)]); },
                       recent_tokens);
}

} /* namespace ult::runtime */
