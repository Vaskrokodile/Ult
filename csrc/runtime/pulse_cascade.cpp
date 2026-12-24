#include "ult/runtime/pulse_cascade.hpp"

#include <algorithm>
#include <cstring>

namespace ult::runtime {

UltPulseOracle::UltPulseOracle() : table_(kAutomatonCap), la_table_(kLookaheadCap) {}

void UltPulseOracle::reset() {
    std::fill(table_.begin(), table_.end(), AutomatonEntry{});
    std::fill(la_table_.begin(), la_table_.end(), LookaheadEntry{});
    ewma_ms_b1_   = 1.0;
    ewma_ms_m4_   = 1.35;
    ewma_ms_m8_   = 1.60;
    ewma_ms_m16_  = 2.00;
    ewma_acc_m4_  = 2.5;
    ewma_acc_m8_  = 4.0;
    ewma_acc_m16_ = 7.0;
    seen_b1_ = seen_m4_ = seen_m8_ = seen_m16_ = 0;
    consec_miss_m4_  = skip_budget_m4_  = reprobe_cd_m4_  = 0;
    consec_miss_m8_  = skip_budget_m8_  = reprobe_cd_m8_  = 0;
    consec_miss_m16_ = skip_budget_m16_ = reprobe_cd_m16_ = 0;
}

uint64_t UltPulseOracle::hash_tokens(const int32_t* p, int n) {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i]));
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

uint64_t UltPulseOracle::hash_tail(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int n) {
    const int hlen = static_cast<int>(history.size());
    const int total = hlen + extra_len;
    if (total < n || n <= 0) return 0ULL;
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    for (int i = total - n; i < total; ++i) {
        const int32_t tok = (i < hlen) ? history[static_cast<size_t>(i)] : extra[i - hlen];
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok));
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

void UltPulseOracle::insert_automaton(const int32_t* ptr, int n, uint32_t end_pos) {
    const uint64_t h = hash_tokens(ptr, n);
    size_t idx = static_cast<size_t>(h) & (kAutomatonCap - 1);
    for (size_t probe = 0; probe < 16; ++probe) {
        auto& e = table_[idx];
        if (e.ends[0] == 0) {
            e.hash = h;
            e.n = static_cast<uint8_t>(n);
            e.ends[0] = end_pos;
            return;
        }
        if (e.hash == h && e.n == static_cast<uint8_t>(n)) {
            if (e.ends[0] == end_pos) return;
            for (int s = kMaxSlots - 1; s > 0; --s) e.ends[s] = e.ends[s - 1];
            e.ends[0] = end_pos;
            return;
        }
        idx = (idx + 1) & (kAutomatonCap - 1);
    }
    /* Evict slot on probe overflow to stay bounded O(1). */
    auto& e = table_[static_cast<size_t>(h) & (kAutomatonCap - 1)];
    e.hash = h;
    e.n = static_cast<uint8_t>(n);
    e.ends[0] = end_pos;
    for (int s = 1; s < kMaxSlots; ++s) e.ends[s] = 0;
}

void UltPulseOracle::index_last(const std::vector<int32_t>& history) {
    const size_t sz = history.size();
    /* Wave 27: anchor-only indexing for n in {2, 4}; exact length up to kMaxN=16 via backward extension. */
    if (sz >= 2) {
        insert_automaton(history.data() + (sz - 2), 2, static_cast<uint32_t>(sz));
    }
    if (sz >= 4) {
        insert_automaton(history.data() + (sz - 4), 4, static_cast<uint32_t>(sz));
    }
}

void UltPulseOracle::index_all(const std::vector<int32_t>& history) {
    const size_t sz = history.size();
    /* Wave 27: bound bigram seeding to tail window kLaPromptWindow (2048). */
    const size_t la_start = (sz > kLaPromptWindow) ? (sz - kLaPromptWindow) : 1;
    for (size_t pos = la_start; pos < sz; ++pos) {
        /* Seed prompt n=1 bigrams into 2-slot lookahead pool (requires hits>=3 to trigger peek). */
        harvest_transition(history.data() + (pos - 1), 1, history[pos]);
    }
    /* Full-prompt n=4 anchors preserve 100% 64K recall for long suffix quotes/copies with <=1.0x load. */
    for (size_t pos = 4; pos <= sz; ++pos) {
        insert_automaton(history.data() + (pos - 4), 4, static_cast<uint32_t>(pos));
    }
    /* Tail-windowed n=2 anchors keep 64K load bounded and eliminate 36x probe-chain thrashing. */
    const size_t n2_start = (sz > kN2PromptWindow) ? (sz - kN2PromptWindow) : 2;
    for (size_t pos = n2_start; pos <= sz; ++pos) {
        insert_automaton(history.data() + (pos - 2), 2, static_cast<uint32_t>(pos));
    }
}

bool UltPulseOracle::harvest_transition(const int32_t* ctx_tail, int ctx_len, int32_t next_tok) {
    if (!ctx_tail || ctx_len < 1 || next_tok < 0) return false;
    const int n_use = std::min(ctx_len, 4);
    /* Wave 11: 2-slot lookahead table (n=1..4) with hit hysteresis to eliminate direct-mapped thrashing. */
    for (int n = 1; n <= n_use; ++n) {
        const uint64_t h = hash_tokens(ctx_tail + (ctx_len - n), n);
        const size_t idx = static_cast<size_t>(h) & (kLookaheadCap - 1);
        auto& e = la_table_[idx];
        if (e.len == 0 || e.hash != h || e.len != static_cast<uint8_t>(n)) {
            if (e.len == 0 || (e.hits[0] <= 1 && e.hits[1] <= 1)) {
                e.hash = h;
                e.len = static_cast<uint8_t>(n);
                e.next_tok[0] = next_tok; e.hits[0] = 1;
                e.next_tok[1] = -1;       e.hits[1] = 0;
            } else {
                if (e.hits[0] > 0) --e.hits[0];
                if (e.hits[1] > 0) --e.hits[1];
            }
            continue;
        }
        if (e.next_tok[0] == next_tok) {
            if (e.hits[0] < kLaMaxHits) ++e.hits[0];
        } else if (e.next_tok[1] == next_tok) {
            if (e.hits[1] < kLaMaxHits) ++e.hits[1];
            if (e.hits[1] > e.hits[0]) {
                std::swap(e.next_tok[0], e.next_tok[1]);
                std::swap(e.hits[0], e.hits[1]);
            }
        } else if (e.next_tok[1] < 0 || e.hits[1] <= 1) {
            e.next_tok[1] = next_tok;
            e.hits[1] = 1;
        } else {
            --e.hits[1];
        }
    }
    return true;
}

bool UltPulseOracle::match_slice(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int n, uint32_t end_pos) const {
    const int hlen = static_cast<int>(history.size());
    if (end_pos < static_cast<uint32_t>(n) || end_pos >= static_cast<uint32_t>(hlen)) return false;
    const int total = hlen + extra_len;
    if (total < n) return false;
    for (int i = 0; i < n; ++i) {
        const int src_idx = total - n + i;
        const int32_t a = (src_idx < hlen) ? history[static_cast<size_t>(src_idx)] : extra[src_idx - hlen];
        const int32_t b = history[static_cast<size_t>(end_pos - static_cast<uint32_t>(n) + static_cast<uint32_t>(i))];
        if (a != b) return false;
    }
    return true;
}

int UltPulseOracle::match_backward_len(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int anchor_n, uint32_t end_pos) const {
    if (!match_slice(history, extra, extra_len, anchor_n, end_pos)) return 0;
    const int hlen = static_cast<int>(history.size());
    const int total = hlen + extra_len;
    const int max_ext = std::min({kMaxN, total, static_cast<int>(end_pos)});
    int len = anchor_n;
    while (len < max_ext) {
        const int src_idx = total - 1 - len;
        const int32_t a = (src_idx < hlen) ? history[static_cast<size_t>(src_idx)] : extra[src_idx - hlen];
        const int32_t b = history[static_cast<size_t>(end_pos - 1u - static_cast<uint32_t>(len))];
        if (a != b) break;
        ++len;
    }
    return len;
}

int UltPulseOracle::lookup_lookahead_multi(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int max_k, int32_t* out_toks, int* out_lens, bool allow_n1, int min_n1_hits) const {
    int count = 0;
    const int total = static_cast<int>(history.size()) + extra_len;
    const int max_n = std::min(4, total);
    const int min_n = allow_n1 ? 1 : 2;
    for (int n = max_n; n >= min_n && count < max_k; --n) {
        const uint64_t h = hash_tail(history, extra, extra_len, n);
        const auto& e = la_table_[static_cast<size_t>(h) & (kLookaheadCap - 1)];
        if (e.hash == h && e.len == static_cast<uint8_t>(n)) {
            for (int sl = 0; sl < 2 && count < max_k; ++sl) {
                const int32_t tk = e.next_tok[sl];
                if (tk < 0) continue;
                if (n == 1 && static_cast<int>(e.hits[sl]) < min_n1_hits) continue;
                bool dup = false;
                for (int i = 0; i < count; ++i) if (out_toks[i] == tk) { dup = true; break; }
                if (!dup) {
                    out_toks[count] = tk;
                    if (out_lens) out_lens[count] = n;
                    ++count;
                }
            }
        }
    }
    return count;
}

int UltPulseOracle::query_candidates(
    const std::vector<int32_t>& history,
    const int32_t*              extra,
    int                         extra_len,
    int                         max_k,
    int32_t*                    out_toks,
    int*                        out_best_n,
    bool*                       out_from_la,
    int*                        out_cand_n,
    bool*                       out_cand_is_la,
    bool                        allow_n1_la,
    int                         min_n1_hits
) const {
    int count = 0;
    if (out_best_n) *out_best_n = 0;
    if (out_from_la) *out_from_la = false;
    if (max_k <= 0) return 0;

    const int hlen = static_cast<int>(history.size());
    const int total = hlen + extra_len;

    auto push_unique = [&](int32_t tok, int n_len, bool is_la) {
        for (int i = 0; i < count; ++i) {
            if (out_toks[i] == tok) return;
        }
        if (count < max_k) {
            if (count == 0 && out_best_n) *out_best_n = n_len;
            if (is_la && out_from_la) *out_from_la = true;
            if (out_cand_n) out_cand_n[count] = n_len;
            if (out_cand_is_la) out_cand_is_la[count] = is_la;
            out_toks[count++] = tok;
        }
    };

    /* Wave 27: Anchor lookup on n in {4, 2} with exact O(1) backward extension up to kMaxN=16. */
    constexpr int kAnchors[2] = {4, 2};
    constexpr int kMaxUniq = 16;
    int32_t uniq_t[kMaxUniq];
    int     uniq_len[kMaxUniq];
    int     uniq_c[kMaxUniq];
    int     uniq_r[kMaxUniq];
    int     n_uniq = 0;
    int     best_ext_len = 0;

    for (int ai = 0; ai < 2; ++ai) {
        const int n = kAnchors[ai];
        if (total < n) continue;
        const uint64_t h = hash_tail(history, extra, extra_len, n);
        size_t idx = static_cast<size_t>(h) & (kAutomatonCap - 1);
        for (size_t probe = 0; probe < 16; ++probe) {
            const auto& e = table_[idx];
            if (e.ends[0] == 0) break;
            if (e.hash == h && e.n == static_cast<uint8_t>(n)) {
                for (int s = 0; s < kMaxSlots && e.ends[s] != 0; ++s) {
                    const uint32_t ep = e.ends[s];
                    if (ep < static_cast<uint32_t>(hlen)) {
                        const int ext_len = match_backward_len(history, extra, extra_len, n, ep);
                        if (ext_len <= 0) continue;
                        if (ext_len > best_ext_len) best_ext_len = ext_len;
                        const int32_t tk = history[static_cast<size_t>(ep)];
                        const int rank_key = s + ai * kMaxSlots;
                        int found = -1;
                        for (int u = 0; u < n_uniq; ++u) {
                            if (uniq_t[u] == tk) { found = u; break; }
                        }
                        if (found >= 0) {
                            if (ext_len > uniq_len[found]) {
                                uniq_len[found] = ext_len;
                                uniq_c[found] = 1;
                                uniq_r[found] = rank_key;
                            } else if (ext_len == uniq_len[found]) {
                                ++uniq_c[found];
                                if (rank_key < uniq_r[found]) uniq_r[found] = rank_key;
                            }
                        } else if (n_uniq < kMaxUniq) {
                            uniq_t[n_uniq] = tk;
                            uniq_len[n_uniq] = ext_len;
                            uniq_c[n_uniq] = 1;
                            uniq_r[n_uniq] = rank_key;
                            ++n_uniq;
                        }
                    }
                }
                break;
            }
            idx = (idx + 1) & (kAutomatonCap - 1);
        }
        /* Early exit after n=4 anchor if we already found a strong exact match (len>=6). */
        if (ai == 0 && n_uniq > 0 && best_ext_len >= 6) break;
    }

    for (int a = 0; a < n_uniq; ++a) {
        int best_u = a;
        for (int b = a + 1; b < n_uniq; ++b) {
            if (uniq_len[b] > uniq_len[best_u] ||
                (uniq_len[b] == uniq_len[best_u] && uniq_c[b] > uniq_c[best_u]) ||
                (uniq_len[b] == uniq_len[best_u] && uniq_c[b] == uniq_c[best_u] && uniq_r[b] < uniq_r[best_u])) {
                best_u = b;
            }
        }
        if (best_u != a) {
            std::swap(uniq_t[a], uniq_t[best_u]);
            std::swap(uniq_len[a], uniq_len[best_u]);
            std::swap(uniq_c[a], uniq_c[best_u]);
            std::swap(uniq_r[a], uniq_r[best_u]);
        }
    }
    for (int u = 0; u < n_uniq && count < max_k; ++u) {
        push_unique(uniq_t[u], uniq_len[u], false);
    }

    if (count < max_k) {
        int32_t la_toks[4] = {};
        int la_lens[4] = {};
        const int n_la = lookup_lookahead_multi(history, extra, extra_len, max_k - count, la_toks, la_lens, allow_n1_la, min_n1_hits);
        for (int i = 0; i < n_la; ++i) {
            push_unique(la_toks[i], la_lens[i], true);
        }
    }
    return count;
}

int UltPulseOracle::peek_best_match_n(const std::vector<int32_t>& history) const {
    int32_t tok = 0;
    int best_n = 0;
    const int c = query_candidates(history, nullptr, 0, 1, &tok, &best_n, nullptr);
    return (c > 0) ? best_n : 0;
}

int UltPulseOracle::choose_verify_width(int max_allowed_nodes, int best_match_n) const {
    if (max_allowed_nodes < 4 || best_match_n <= 0) return 1;
    const double tp_b1  = 1.0 / std::max(0.05, ewma_ms_b1_);
    const double tp_m4  = ewma_acc_m4_ / std::max(0.05, ewma_ms_m4_);
    const double tp_m8  = (max_allowed_nodes >= 8)  ? (ewma_acc_m8_  / std::max(0.05, ewma_ms_m8_))  : 0.0;
    const double tp_m16 = (max_allowed_nodes >= 16) ? (ewma_acc_m16_ / std::max(0.05, ewma_ms_m16_)) : 0.0;
    const bool m8_ok  = (max_allowed_nodes >= 8)  && (skip_budget_m8_ == 0);
    const bool m16_ok = (max_allowed_nodes >= 16) && (skip_budget_m16_ == 0);
    /* Wave 11/13: Strong repeating match (n >= 4) leverages M=16/M=8 with isolated per-width cooldowns. */
    if (best_match_n >= 4) {
        if (m16_ok) {
            const bool warmup_m16 = (seen_m16_ < 2);
            const bool wins_m16   = (seen_m16_ >= 2) && (tp_m16 >= std::max(tp_m8, tp_m4) * 1.02) && (tp_m16 >= tp_b1 * 1.00);
            const bool reprobe16  = (reprobe_cd_m16_ == 0);
            if (warmup_m16 || wins_m16 || reprobe16) return 16;
        }
        if (m8_ok) {
            const bool warmup_m8 = (seen_m8_ < 2);
            const bool wins_m8   = (seen_m8_ >= 2) && (tp_m8 >= tp_m4 * 0.98) && (tp_m8 >= tp_b1 * 1.00);
            const bool reprobe8  = (reprobe_cd_m8_ == 0);
            if (warmup_m8 || wins_m8 || reprobe8) return 8;
        }
        if (!(consec_miss_m4_ >= 6 && skip_budget_m4_ > 0)) return 4;
    }
    if (skip_budget_m4_ > 0) return 1;
    /* Medium match (n == 3): keep fresh oracle at 4; promote to 16/8 only once observed & competitive. */
    if (best_match_n == 3) {
        if (m16_ok && seen_m16_ >= 2 && tp_m16 >= std::max(tp_m8, tp_m4) * 1.02 && tp_m16 >= tp_b1 * 1.00) return 16;
        if (m8_ok && ((seen_m8_ >= 1 && tp_m8 >= tp_m4 * 0.98 && tp_m8 >= tp_b1 * 1.00) ||
                      (seen_m8_ == 0 && seen_m4_ >= 2 && tp_m4 >= tp_b1 * 0.98))) return 8;
        if (seen_m4_ < 2 || tp_m4 >= tp_b1 * 0.98) return 4;
        return (reprobe_cd_m4_ == 0) ? 4 : 1;
    }
    /* Weak match (n == 1 or 2): NEVER force expensive M=8/M=16 probes! Re-probe M=4 sparingly. */
    if (seen_m4_ < 2) return 4;
    if (tp_m4 >= tp_b1 * 0.98) return 4;
    return (reprobe_cd_m4_ == 0) ? 4 : 1;
}

void UltPulseOracle::update_telemetry(int M, int accepted_total, double step_ms, int step_count) {
    if (step_ms <= 0.0) return;
    constexpr double kAlpha = 0.25;
    if (M == 1) {
        ewma_ms_b1_ = (seen_b1_ == 0) ? step_ms : (ewma_ms_b1_ * (1.0 - kAlpha) + step_ms * kAlpha);
        ++seen_b1_;
        const int dec = std::max(1, step_count);
        skip_budget_m4_  = std::max(0, skip_budget_m4_  - dec);
        reprobe_cd_m4_   = std::max(0, reprobe_cd_m4_   - dec);
        skip_budget_m8_  = std::max(0, skip_budget_m8_  - dec);
        reprobe_cd_m8_   = std::max(0, reprobe_cd_m8_   - dec);
        skip_budget_m16_ = std::max(0, skip_budget_m16_ - dec);
        reprobe_cd_m16_  = std::max(0, reprobe_cd_m16_  - dec);
    } else if (M == 4) {
        /* Bug A fix: bootstrap ewma_ms_b1_ BEFORE computing tp_b1 so LFM3 (~4.3 ms B=1) never false-misses! */
        if (seen_b1_ == 0) {
            ewma_ms_b1_ = step_ms / 1.35;
        }
        ewma_ms_m4_  = (seen_m4_ == 0) ? step_ms : (ewma_ms_m4_  * (1.0 - kAlpha) + step_ms * kAlpha);
        ewma_acc_m4_ = (seen_m4_ == 0) ? static_cast<double>(accepted_total)
                                       : (ewma_acc_m4_ * (1.0 - kAlpha) + static_cast<double>(accepted_total) * kAlpha);
        ++seen_m4_;
        /* Bug B fix: decay M=8/M=16 cooldown/reprobe counters during M=4 steps without resetting consec_miss! */
        skip_budget_m8_  = std::max(0, skip_budget_m8_  - 1);
        reprobe_cd_m8_   = std::max(0, reprobe_cd_m8_   - 1);
        skip_budget_m16_ = std::max(0, skip_budget_m16_ - 1);
        reprobe_cd_m16_  = std::max(0, reprobe_cd_m16_  - 1);
        const double inst_tp = static_cast<double>(accepted_total) / std::max(0.05, step_ms);
        const double tp_b1   = 1.0 / std::max(0.05, ewma_ms_b1_);
        if (accepted_total <= 1 || inst_tp < tp_b1 * 0.98) {
            ++consec_miss_m4_;
            if (consec_miss_m4_ >= 2) skip_budget_m4_ = 8;
            reprobe_cd_m4_ = 16;
        } else {
            consec_miss_m4_ = 0;
            skip_budget_m4_ = 0;
            reprobe_cd_m4_  = 0;
        }
    } else if (M == 8) {
        if (seen_b1_ == 0) {
            ewma_ms_b1_ = step_ms / 1.50;
        }
        ewma_ms_m8_  = (seen_m8_ == 0) ? step_ms : (ewma_ms_m8_  * (1.0 - kAlpha) + step_ms * kAlpha);
        ewma_acc_m8_ = (seen_m8_ == 0) ? static_cast<double>(accepted_total)
                                       : (ewma_acc_m8_ * (1.0 - kAlpha) + static_cast<double>(accepted_total) * kAlpha);
        ++seen_m8_;
        skip_budget_m16_ = std::max(0, skip_budget_m16_ - 1);
        reprobe_cd_m16_  = std::max(0, reprobe_cd_m16_  - 1);
        const double inst_tp  = static_cast<double>(accepted_total) / std::max(0.05, step_ms);
        const double tp_b1    = 1.0 / std::max(0.05, ewma_ms_b1_);
        const double tp_m4    = (seen_m4_ > 0) ? (ewma_acc_m4_ / std::max(0.05, ewma_ms_m4_)) : 0.0;
        const double floor_tp = (seen_m4_ > 0) ? std::max(tp_b1 * 0.98, tp_m4 * 0.98) : (tp_b1 * 0.98);
        /* Bug C fix: remove hardcoded accepted_total <= 3 miss gate; judge M=8 purely on throughput! */
        if (accepted_total <= 1 || inst_tp < floor_tp) {
            ++consec_miss_m8_;
            if (consec_miss_m8_ >= 2) skip_budget_m8_ = 8;
            reprobe_cd_m8_ = 16;
        } else {
            consec_miss_m8_ = 0;
            skip_budget_m8_ = 0;
            reprobe_cd_m8_  = 0;
        }
    } else if (M == 16) {
        if (seen_b1_ == 0) {
            ewma_ms_b1_ = step_ms / 1.85;
        }
        ewma_ms_m16_  = (seen_m16_ == 0) ? step_ms : (ewma_ms_m16_  * (1.0 - kAlpha) + step_ms * kAlpha);
        ewma_acc_m16_ = (seen_m16_ == 0) ? static_cast<double>(accepted_total)
                                         : (ewma_acc_m16_ * (1.0 - kAlpha) + static_cast<double>(accepted_total) * kAlpha);
        ++seen_m16_;
        const double inst_tp = static_cast<double>(accepted_total) / std::max(0.05, step_ms);
        const double tp_b1   = 1.0 / std::max(0.05, ewma_ms_b1_);
        double floor_tp      = tp_b1 * 0.98;
        if (seen_m4_ > 0) floor_tp = std::max(floor_tp, (ewma_acc_m4_ / std::max(0.05, ewma_ms_m4_)) * 0.98);
        if (seen_m8_ > 0) floor_tp = std::max(floor_tp, (ewma_acc_m8_ / std::max(0.05, ewma_ms_m8_)) * 0.98);
        if (accepted_total <= 1 || inst_tp < floor_tp) {
            ++consec_miss_m16_;
            if (consec_miss_m16_ >= 2) skip_budget_m16_ = 8;
            reprobe_cd_m16_ = 16;
        } else {
            consec_miss_m16_ = 0;
            skip_budget_m16_ = 0;
            reprobe_cd_m16_  = 0;
        }
    }
}

int UltPulseOracle::build_tree(
    const std::vector<int32_t>& history,
    int32_t                     root_tok,
    int                         base_pos,
    int                         target_nodes,
    int                         max_depth_allowed,
    ops::DeviceTreeMeta&        out_meta,
    bool*                       out_used_lookahead,
    uint16_t*                   out_from_la_mask
) const {
    std::memset(&out_meta, 0, sizeof(out_meta));
    for (int p = 0; p < ops::kMaxTreeNodes; ++p) out_meta.parent[p] = -1;
    out_meta.base_pos = base_pos;
    out_meta.tokens[0] = root_tok;
    out_meta.parent[0] = -1;
    out_meta.depth[0] = 0;
    out_meta.anc_mask[0] = 1u;
    out_meta.path_slot[0][0] = 0;
    if (out_used_lookahead) *out_used_lookahead = false;
    if (out_from_la_mask) *out_from_la_mask = 0u;

    const int cap = std::min(ops::kMaxTreeNodes, target_nodes);
    if (cap <= 1 || max_depth_allowed <= 0) return 1;

    int n_nodes = 1;
    uint16_t la_mask = 0u;
    auto add_node = [&](int parent_id, int32_t tok, bool is_la) -> int {
        if (n_nodes >= cap) return -1;
        const int dep = static_cast<int>(out_meta.depth[parent_id]) + 1;
        if (dep > max_depth_allowed) return -1;
        /* Avoid duplicate sibling tokens under same parent */
        for (int j = parent_id + 1; j < n_nodes; ++j) {
            if (out_meta.parent[j] == static_cast<int8_t>(parent_id) && out_meta.tokens[j] == tok) return -1;
        }
        const int id = n_nodes++;
        out_meta.tokens[id] = tok;
        out_meta.parent[id] = static_cast<int8_t>(parent_id);
        out_meta.depth[id] = static_cast<int8_t>(dep);
        out_meta.anc_mask[id] = static_cast<uint16_t>(out_meta.anc_mask[parent_id] | (1u << id));
        for (int d = 0; d < dep; ++d) {
            out_meta.path_slot[id][d] = out_meta.path_slot[parent_id][d];
        }
        out_meta.path_slot[id][dep] = static_cast<int8_t>(id);
        if (is_la) la_mask = static_cast<uint16_t>(la_mask | (1u << id));
        return id;
    };

    /* Priority Best-First Multi-Depth Tree Builder (branches allowed at depths 0, 1, 2!). */
    struct CandSlot {
        int     parent_id;
        int32_t tok;
        int     score;
        bool    is_la;
        bool    used;
    };
    CandSlot frontier[64] = {};
    int nf = 0;
    int root_best_n = 0;

    auto push_frontier = [&](int node_id) {
        const int dep = static_cast<int>(out_meta.depth[node_id]);
        if (dep >= max_depth_allowed) return;
        int32_t extra_buf[ops::kMaxTreeNodes] = {};
        int elen = 0;
        for (int d = 1; d <= dep; ++d) {
            extra_buf[elen++] = out_meta.tokens[out_meta.path_slot[node_id][d]];
        }
        /* Wave 27: lower dep_pen=2 when root has strong exact suffix match (root_best_n >= 6)
         * while preserving full sibling hedging (max_k unchanged) for multi-branch prompts. */
        const int max_k = (dep == 0) ? ((cap >= 16) ? 4 : ((cap >= 8) ? 3 : 2)) : ((dep <= 2) ? 2 : 1);
        int32_t cands[4] = {};
        int     cn_arr[4] = {};
        bool    cla_arr[4] = {};
        int best_n = 0;
        const int nc = query_candidates(history, extra_buf, elen, max_k, cands, &best_n, nullptr, cn_arr, cla_arr, true, 2);
        if (node_id == 0) {
            root_best_n = best_n;
        }
        const int dep_pen = (root_best_n >= 6) ? 2 : ((cap >= 16) ? 6 : 10);
        for (int r = 0; r < nc && nf < 64; ++r) {
            /* Wave 11/13/27: cap length score at 6; decay -2/depth on strong matches, -6/depth (M=16) or -10/depth (M<=8) otherwise. */
            const int sc = std::min(cn_arr[r], 6) * 12 + ((r == 0) ? 4 : 0) - dep * dep_pen + (cla_arr[r] ? 0 : 2);
            frontier[nf++] = CandSlot{node_id, cands[r], sc, cla_arr[r], false};
        }
    };

    push_frontier(0);
    while (n_nodes < cap) {
        int best_i = -1;
        int best_s = -1000000;
        for (int i = 0; i < nf; ++i) {
            if (!frontier[i].used && frontier[i].score > best_s) {
                best_s = frontier[i].score;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        frontier[best_i].used = true;
        const int nid = add_node(frontier[best_i].parent_id, frontier[best_i].tok, frontier[best_i].is_la);
        if (nid >= 0) {
            if (frontier[best_i].is_la && out_used_lookahead) *out_used_lookahead = true;
            push_frontier(nid);
        }
    }
    if (out_from_la_mask) *out_from_la_mask = la_mask;
    return n_nodes;
}

int UltPulseOracle::fill_padding_with_lookahead(
    const std::vector<int32_t>& history,
    ops::DeviceTreeMeta&        meta,
    int                         n_nodes,
    int                         graph_m,
    int                         max_depth_allowed,
    uint16_t*                   out_from_la_mask
) const {
    const int cap = std::min(ops::kMaxTreeNodes, graph_m);
    uint16_t la_mask = out_from_la_mask ? *out_from_la_mask : 0u;
    for (int parent_id = 0; parent_id < n_nodes && n_nodes < cap; ++parent_id) {
        const int dep = static_cast<int>(meta.depth[parent_id]);
        if (dep >= max_depth_allowed) continue;
        int32_t extra_buf[ops::kMaxTreeNodes] = {};
        int elen = 0;
        for (int d = 1; d <= dep; ++d) extra_buf[elen++] = meta.tokens[meta.path_slot[parent_id][d]];
        int32_t la_toks[4] = {};
        int la_lens[4] = {};
        const int n_la = lookup_lookahead_multi(history, extra_buf, elen, 4, la_toks, la_lens, true, 1);
        for (int i = 0; i < n_la && n_nodes < cap; ++i) {
            bool dup = false;
            for (int j = parent_id + 1; j < n_nodes; ++j) {
                if (meta.parent[j] == static_cast<int8_t>(parent_id) && meta.tokens[j] == la_toks[i]) { dup = true; break; }
            }
            if (dup) continue;
            const int id = n_nodes++;
            const int ndep = dep + 1;
            meta.tokens[id] = la_toks[i];
            meta.parent[id] = static_cast<int8_t>(parent_id);
            meta.depth[id]  = static_cast<int8_t>(ndep);
            meta.anc_mask[id] = static_cast<uint16_t>(meta.anc_mask[parent_id] | (1u << id));
            for (int d = 0; d < ndep; ++d) meta.path_slot[id][d] = meta.path_slot[parent_id][d];
            meta.path_slot[id][ndep] = static_cast<int8_t>(id);
            la_mask = static_cast<uint16_t>(la_mask | (1u << id));
        }
    }
    if (out_from_la_mask) *out_from_la_mask = la_mask;
    return n_nodes;
}

int32_t UltPulseOracle::walk_winning_path(
    ops::DeviceTreeMeta& meta,
    int                  M,
    const int32_t*       argmax_tokens
) {
    meta.win_path[0] = 0;
    int len = 1;
    int cur = 0;
    while (len < M) {
        const int32_t pred = argmax_tokens[cur];
        int match_child = -1;
        for (int j = cur + 1; j < M; ++j) {
            if (meta.parent[j] == static_cast<int8_t>(cur) && meta.tokens[j] == pred) {
                match_child = j;
                break;
            }
        }
        if (match_child < 0) break;
        meta.win_path[len++] = match_child;
        cur = match_child;
    }
    meta.accept_k = len;
    return argmax_tokens[cur];
}

} /* namespace ult::runtime */
