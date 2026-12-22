#include "ult/runtime/pulse_cascade.hpp"

#include <algorithm>
#include <cstring>

namespace ult::runtime {

UltPulseOracle::UltPulseOracle() : table_(kAutomatonCap), la_table_(kLookaheadCap) {}

void UltPulseOracle::reset() {
    std::fill(table_.begin(), table_.end(), AutomatonEntry{});
    std::fill(la_table_.begin(), la_table_.end(), LookaheadEntry{});
    ewma_ms_b1_  = 1.0;
    ewma_ms_m4_  = 1.5;
    ewma_ms_m8_  = 2.6;
    ewma_acc_m4_ = 2.5;
    ewma_acc_m8_ = 4.0;
    seen_b1_ = seen_m4_ = seen_m8_ = 0;
    consec_miss_ = skip_budget_ = 0;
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
    const int max_n = std::min(kMaxN, static_cast<int>(sz));
    for (int n = kMinN; n <= max_n; ++n) {
        insert_automaton(history.data() + (sz - static_cast<size_t>(n)), n, static_cast<uint32_t>(sz));
    }
}

void UltPulseOracle::index_all(const std::vector<int32_t>& history) {
    const size_t sz = history.size();
    for (size_t pos = static_cast<size_t>(kMinN); pos <= sz; ++pos) {
        const int max_n = std::min(kMaxN, static_cast<int>(pos));
        for (int n = kMinN; n <= max_n; ++n) {
            insert_automaton(history.data() + (pos - static_cast<size_t>(n)), n, static_cast<uint32_t>(pos));
        }
    }
}

void UltPulseOracle::harvest_transition(const int32_t* ctx_tail, int ctx_len, int32_t next_tok) {
    if (!ctx_tail || ctx_len < 2 || next_tok < 0) return;
    const int n_use = std::min(ctx_len, 4);
    for (int n = 2; n <= n_use; ++n) {
        const uint64_t h = hash_tokens(ctx_tail + (ctx_len - n), n);
        const size_t idx = static_cast<size_t>(h) & (kLookaheadCap - 1);
        auto& e = la_table_[idx];
        if (e.hash == h && e.len == static_cast<uint8_t>(n) && e.next_tok == next_tok) {
            if (e.hits < 255) ++e.hits;
        } else {
            e.hash = h;
            e.len = static_cast<uint8_t>(n);
            e.next_tok = next_tok;
            e.hits = 1;
        }
    }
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

int32_t UltPulseOracle::lookup_lookahead(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int& out_len) const {
    const int total = static_cast<int>(history.size()) + extra_len;
    const int max_n = std::min(4, total);
    for (int n = max_n; n >= 2; --n) {
        const uint64_t h = hash_tail(history, extra, extra_len, n);
        const auto& e = la_table_[static_cast<size_t>(h) & (kLookaheadCap - 1)];
        if (e.hash == h && e.len == static_cast<uint8_t>(n) && e.next_tok >= 0) {
            out_len = n;
            return e.next_tok;
        }
    }
    out_len = 0;
    return -1;
}

int UltPulseOracle::query_candidates(
    const std::vector<int32_t>& history,
    const int32_t*              extra,
    int                         extra_len,
    int                         max_k,
    int32_t*                    out_toks,
    int*                        out_best_n,
    bool*                       out_from_la
) const {
    int count = 0;
    if (out_best_n) *out_best_n = 0;
    if (out_from_la) *out_from_la = false;
    if (max_k <= 0) return 0;

    const int hlen = static_cast<int>(history.size());
    const int total = hlen + extra_len;
    const int max_n = std::min(kMaxN, total);

    auto push_unique = [&](int32_t tok, int n_len, bool is_la) {
        for (int i = 0; i < count; ++i) {
            if (out_toks[i] == tok) return;
        }
        if (count < max_k) {
            if (count == 0 && out_best_n) *out_best_n = n_len;
            if (count == 0 && out_from_la) *out_from_la = is_la;
            out_toks[count++] = tok;
        }
    };

    for (int n = max_n; n >= kMinN && count < max_k; --n) {
        const uint64_t h = hash_tail(history, extra, extra_len, n);
        size_t idx = static_cast<size_t>(h) & (kAutomatonCap - 1);
        for (size_t probe = 0; probe < 16; ++probe) {
            const auto& e = table_[idx];
            if (e.ends[0] == 0) break;
            if (e.hash == h && e.n == static_cast<uint8_t>(n)) {
                for (int s = 0; s < kMaxSlots && e.ends[s] != 0; ++s) {
                    const uint32_t ep = e.ends[s];
                    if (ep < static_cast<uint32_t>(hlen) && match_slice(history, extra, extra_len, n, ep)) {
                        push_unique(history[static_cast<size_t>(ep)], n, false);
                    }
                }
                break;
            }
            idx = (idx + 1) & (kAutomatonCap - 1);
        }
        /* Stop widening down to shorter n once we have strong n>=3 candidates. */
        if (count > 0 && n >= 3) break;
    }

    if (count < max_k) {
        int la_n = 0;
        const int32_t la_tok = lookup_lookahead(history, extra, extra_len, la_n);
        if (la_tok >= 0) {
            push_unique(la_tok, la_n, true);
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
    const double tp_b1 = 1.0 / std::max(0.05, ewma_ms_b1_);
    const double tp_m4 = ewma_acc_m4_ / std::max(0.05, ewma_ms_m4_);
    const double tp_m8 = (max_allowed_nodes >= 8) ? (ewma_acc_m8_ / std::max(0.05, ewma_ms_m8_)) : 0.0;
    /* Strong match override: never permanently lock out genuine repeating spans (n >= 4),
     * bounded after 6 consecutive losing probes to respect severe adversarial divergence. */
    if (best_match_n >= 4 && !(consec_miss_ >= 6 && skip_budget_ > 0)) {
        if (max_allowed_nodes >= 8 && (seen_m8_ < 2 || tp_m8 >= tp_m4 * 1.02)) return 8;
        return 4;
    }
    /* Short/noisy match (n in {2, 3}): honor cooldown, otherwise explore or re-probe M=4 once. */
    if (skip_budget_ > 0) return 1;
    if (seen_m4_ < 2) return 4;
    if (max_allowed_nodes >= 8 && seen_m8_ < 2) return 8;
    if (max_allowed_nodes >= 8 && tp_m8 >= tp_m4 * 1.02 && tp_m8 >= tp_b1 * 0.96) return 8;
    if (tp_m4 >= tp_b1 * 0.96) return 4;
    /* Re-probe M=4 once after cooldown expires so EWMA can adapt to regime changes. */
    return 4;
}

void UltPulseOracle::update_telemetry(int M, int accepted_total, double step_ms, int step_count) {
    if (step_ms <= 0.0) return;
    constexpr double kAlpha = 0.25;
    if (M == 1) {
        ewma_ms_b1_ = (seen_b1_ == 0) ? step_ms : (ewma_ms_b1_ * (1.0 - kAlpha) + step_ms * kAlpha);
        ++seen_b1_;
        const int dec = std::max(1, step_count);
        skip_budget_ = std::max(0, skip_budget_ - dec);
    } else if (M == 4) {
        ewma_ms_m4_  = (seen_m4_ == 0) ? step_ms : (ewma_ms_m4_ * (1.0 - kAlpha) + step_ms * kAlpha);
        ewma_acc_m4_ = (seen_m4_ == 0) ? static_cast<double>(accepted_total)
                                       : (ewma_acc_m4_ * (1.0 - kAlpha) + static_cast<double>(accepted_total) * kAlpha);
        ++seen_m4_;
        const double inst_tp = static_cast<double>(accepted_total) / std::max(0.05, step_ms);
        const double tp_b1   = 1.0 / std::max(0.05, ewma_ms_b1_);
        if (accepted_total <= 1 || inst_tp < tp_b1 * 0.96) {
            ++consec_miss_;
            if (consec_miss_ >= 3) skip_budget_ = 8;
        } else {
            consec_miss_ = 0;
            skip_budget_ = 0;
        }
    } else if (M == 8) {
        ewma_ms_m8_  = (seen_m8_ == 0) ? step_ms : (ewma_ms_m8_ * (1.0 - kAlpha) + step_ms * kAlpha);
        ewma_acc_m8_ = (seen_m8_ == 0) ? static_cast<double>(accepted_total)
                                       : (ewma_acc_m8_ * (1.0 - kAlpha) + static_cast<double>(accepted_total) * kAlpha);
        ++seen_m8_;
        const double inst_tp = static_cast<double>(accepted_total) / std::max(0.05, step_ms);
        const double tp_b1   = 1.0 / std::max(0.05, ewma_ms_b1_);
        if (accepted_total <= 1 || inst_tp < tp_b1 * 0.96) {
            ++consec_miss_;
            if (consec_miss_ >= 3) skip_budget_ = 8;
        } else {
            consec_miss_ = 0;
            skip_budget_ = 0;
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
    bool*                       out_used_lookahead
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

    const int cap = std::min(ops::kMaxTreeNodes, target_nodes);
    if (cap <= 1 || max_depth_allowed <= 0) return 1;

    int32_t root_cands[3] = {};
    int best_n = 0;
    bool from_la = false;
    const int n_rc = query_candidates(history, nullptr, 0, (cap >= 8) ? 3 : 2, root_cands, &best_n, &from_la);
    if (n_rc == 0) return 1;
    if (from_la && out_used_lookahead) *out_used_lookahead = true;

    int n_nodes = 1;
    int32_t path_buf[ops::kMaxTreeNodes] = {};
    auto add_node = [&](int parent_id, int32_t tok) -> int {
        if (n_nodes >= cap) return -1;
        const int dep = static_cast<int>(out_meta.depth[parent_id]) + 1;
        if (dep > max_depth_allowed) return -1;
        const int id = n_nodes++;
        out_meta.tokens[id] = tok;
        out_meta.parent[id] = static_cast<int8_t>(parent_id);
        out_meta.depth[id] = static_cast<int8_t>(dep);
        out_meta.anc_mask[id] = static_cast<uint8_t>(out_meta.anc_mask[parent_id] | (1u << id));
        for (int d = 0; d < dep; ++d) {
            out_meta.path_slot[id][d] = out_meta.path_slot[parent_id][d];
        }
        out_meta.path_slot[id][dep] = static_cast<int8_t>(id);
        return id;
    };

    /* Helper: extend a linear chain from `start_id` using `extra_chain[0..extra_len-1]`. */
    auto extend_chain = [&](int start_id, int max_steps) {
        int cur_id = start_id;
        int len = 0;
        int rev[ops::kMaxTreeNodes];
        for (int p = cur_id; p > 0; p = out_meta.parent[p]) rev[len++] = p;
        int elen = 0;
        for (int i = len - 1; i >= 0; --i) path_buf[elen++] = out_meta.tokens[rev[i]];

        for (int s = 0; s < max_steps && n_nodes < cap; ++s) {
            int32_t cands[1] = {};
            int cn = 0;
            bool cla = false;
            if (query_candidates(history, path_buf, elen, 1, cands, &cn, &cla) == 0) break;
            if (cla && out_used_lookahead) *out_used_lookahead = true;
            const int nid = add_node(cur_id, cands[0]);
            if (nid < 0) break;
            path_buf[elen++] = cands[0];
            cur_id = nid;
        }
    };

    /* Multi-branch allocation:
     * - Single high-confidence root match -> deep linear chain up to cap-1 drafts!
     * - Multiple root continuations -> balanced tree (primary chain + secondary/tertiary branches). */
    const int n0 = add_node(0, root_cands[0]);
    if (n0 < 0) return 1;

    if (n_rc == 1) {
        extend_chain(n0, cap - 2);
    } else if (cap >= 8 && n_rc >= 2) {
        const int primary_steps = (n_rc >= 3) ? 3 : 4;
        extend_chain(n0, primary_steps);
        const int n1 = add_node(0, root_cands[1]);
        if (n1 >= 0 && n_nodes < cap) {
            extend_chain(n1, (n_rc >= 3) ? 1 : 2);
        }
        if (n_rc >= 3 && n_nodes < cap) {
            add_node(0, root_cands[2]);
        }
    } else {
        /* cap == 4 with 2 root candidates: 0->1->2 + 0->3 */
        extend_chain(n0, 1);
        add_node(0, root_cands[1]);
    }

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
