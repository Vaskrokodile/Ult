#ifndef ULT_RUNTIME_PULSE_CASCADE_HPP
#define ULT_RUNTIME_PULSE_CASCADE_HPP

#include "ult/runtime/lfm_ops_tree.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ult::runtime {

struct PulseStats {
    int    verify_m4_steps  = 0;
    int    verify_m8_steps  = 0;
    int    verify_m16_steps = 0;
    int    fallback_steps   = 0;
    int    draft_proposed   = 0;
    int    draft_accepted   = 0;
    int    lookahead_hits   = 0;
    int    lookahead_stored = 0;
    int    bandit_skips     = 0;
    int    total_emitted    = 0;
    double elapsed_ms       = 0.0;
};

/* Ult-Pulse: Multi-Branch Context Automaton (n=10..1) + Self-Harvested Lookahead Pool
 * + Online Adaptive Throughput Bandit Gate for Lossless CUDA-Graph Tree Speculative Decode. */
class UltPulseOracle {
public:
    static constexpr size_t kAutomatonCap   = 65536; /* power of 2 (Wave 27: 3 MiB in host L3) */
    static constexpr size_t kLookaheadCap   = 8192;  /* power of 2 */
    static constexpr size_t kN2PromptWindow = 8192;  /* Wave 27: tail window for n=2 anchors */
    static constexpr size_t kLaPromptWindow = 2048;  /* Wave 27: tail window for n=1 bigram seeding */
    static constexpr int    kMaxN           = 16;    /* Wave 27: via O(1) backward extension from n in {2,4} */
    static constexpr int    kMinN           = 2;
    static constexpr int    kMaxSlots       = 8;     /* up to 8 candidate ends per key */
    static constexpr uint8_t kLaMaxHits     = 8;     /* Wave 27: prevent stale prompt bigram lock-in */

    UltPulseOracle();

    void reset();
    void index_last(const std::vector<int32_t>& history);
    void index_all(const std::vector<int32_t>& history);

    /* Harvest exact target-model transition (ctx_tail -> next_tok) from ANY verified tree node
     * (including rejected sibling branches!). Returns true if stored/updated. */
    bool harvest_transition(const int32_t* ctx_tail, int ctx_len, int32_t next_tok);

    /* Online adaptive bandit chooses verify width M in {1, 4, 8, 16} maximizing E[accepted] / E[ms].
     * Strong matches (best_match_n >= 4) override cooldown to prevent permanent lockout. */
    int  peek_best_match_n(const std::vector<int32_t>& history) const;
    int  choose_verify_width(int max_allowed_nodes, int best_match_n) const;
    bool in_skip_cooldown() const { return skip_budget_m4_ > 0; }
    int  skip_budget() const { return skip_budget_m4_; }
    int  consec_miss_m4() const { return consec_miss_m4_; }
    void update_telemetry(int M, int accepted_total, double step_ms, int step_count = 1);

    /* Builds an optimal valid speculative tree using priority best-first multi-depth expansion.
     * Returns actual number of active nodes in [1..target_nodes] (1 means miss -> B=1 fallback). */
    int build_tree(
        const std::vector<int32_t>& history,
        int32_t                     root_tok,
        int                         base_pos,
        int                         target_nodes,
        int                         max_depth_allowed,
        ops::DeviceTreeMeta&        out_meta,
        bool*                       out_used_lookahead = nullptr,
        uint16_t*                   out_from_la_mask   = nullptr
    ) const;

    /* Zero-cost padding slot fill: replaces unused slots [n_nodes..graph_m-1] with lookahead/bigram
     * probes as children of active tree nodes. Returns updated active node count <= graph_m. */
    int fill_padding_with_lookahead(
        const std::vector<int32_t>& history,
        ops::DeviceTreeMeta&        meta,
        int                         n_nodes,
        int                         graph_m,
        int                         max_depth_allowed,
        uint16_t*                   out_from_la_mask = nullptr
    ) const;

    /* Lossless greedy verification walk along the exact matching child branch starting at node 0.
     * Fills meta.win_path[0..accept_k-1] and meta.accept_k; returns next bonus token argmax[last]. */
    static int32_t walk_winning_path(
        ops::DeviceTreeMeta& meta,
        int                  M,
        const int32_t*       argmax_tokens
    );

    /* Proposes up to max_k ranked distinct next-token candidates for a given context tail. */
    int query_candidates(
        const std::vector<int32_t>& history,
        const int32_t*              extra,
        int                         extra_len,
        int                         max_k,
        int32_t*                    out_toks,
        int*                        out_best_n,
        bool*                       out_from_la,
        int*                        out_cand_n    = nullptr,
        bool*                       out_cand_is_la = nullptr,
        bool                        allow_n1_la    = false,
        int                         min_n1_hits    = 2
    ) const;

private:
    struct AutomatonEntry {
        uint64_t hash = 0;
        uint32_t ends[kMaxSlots] = {}; /* 1-based end index in history (0 = empty) */
        uint8_t  n = 0;
    };
    struct LookaheadEntry {
        uint64_t hash = 0;
        int32_t  next_tok[2] = {-1, -1};
        uint8_t  len = 0;
        uint8_t  hits[2] = {0, 0};
    };

    static uint64_t hash_tokens(const int32_t* p, int n);
    static uint64_t hash_tail(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int n);
    void insert_automaton(const int32_t* ptr, int n, uint32_t end_pos);
    bool match_slice(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int n, uint32_t end_pos) const;
    int  match_backward_len(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int anchor_n, uint32_t end_pos) const;
    int     lookup_lookahead_multi(const std::vector<int32_t>& history, const int32_t* extra, int extra_len, int max_k, int32_t* out_toks, int* out_lens, bool allow_n1, int min_n1_hits) const;

    std::vector<AutomatonEntry> table_;
    std::vector<LookaheadEntry> la_table_;

    /* Adaptive throughput bandit EWMA telemetry (Wave 11/13: scale-invariant priors, M in {1,4,8,16}) */
    double ewma_ms_b1_    = 1.0;
    double ewma_ms_m4_    = 1.35;
    double ewma_ms_m8_    = 1.60;
    double ewma_ms_m16_   = 2.00;
    double ewma_acc_m4_   = 2.5;
    double ewma_acc_m8_   = 4.0;
    double ewma_acc_m16_  = 7.0;
    int    seen_b1_       = 0;
    int    seen_m4_       = 0;
    int    seen_m8_       = 0;
    int    seen_m16_      = 0;
    int    consec_miss_m4_  = 0;
    int    skip_budget_m4_  = 0;
    int    reprobe_cd_m4_   = 0;
    int    consec_miss_m8_  = 0;
    int    skip_budget_m8_  = 0;
    int    reprobe_cd_m8_   = 0;
    int    consec_miss_m16_ = 0;
    int    skip_budget_m16_ = 0;
    int    reprobe_cd_m16_  = 0;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_PULSE_CASCADE_HPP */
