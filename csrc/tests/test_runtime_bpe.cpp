#include "ult/runtime/bpe_tokenizer.hpp"
#include "ult/runtime/gguf_loader.hpp"
#include "ult/runtime/pulse_cascade.hpp"
#include "ult/runtime/sampler.hpp"
#include "ult/runtime/suffix_trie.hpp"

#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace ult::runtime;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
        ++g_pass;
    } else {
        std::fprintf(stderr, "[FAIL] %s\n", name);
        ++g_fail;
    }
}

static void test_utf8_stream_decoder() {
    Utf8StreamDecoder dec;
    /* 4-byte UTF-8 emoji U+1F680 (rocket): F0 9F 9A 80 split across 4 tokens */
    const std::string p1 = dec.push("\xF0");
    const std::string p2 = dec.push("\x9F");
    const std::string p3 = dec.push("\x9A");
    const std::string p4 = dec.push("\x80");
    const std::string pf = dec.flush();
    check(p1.empty() && p2.empty() && p3.empty() && p4 == "\xF0\x9F\x9A\x80" && pf.empty(),
          "utf8_stream_4byte_split");

    dec.reset();
    /* 2-byte UTF-8 e-acute: C3 A9 */
    const std::string a = dec.push("caf\xC3");
    const std::string b = dec.push("\xA9!");
    check(a == "caf" && b == "\xC3\xA9!", "utf8_stream_2byte_split");
}

static void test_sampler_determinism() {
    std::vector<float> logits(16, -2.0f);
    logits[5] = 4.0f;
    logits[9] = 3.9f;
    logits[1] = 3.8f;

    SamplerConfig gcfg;
    gcfg.temperature = 0.0f;
    Sampler sg(gcfg);
    check(sg.sample(logits, {}) == 5, "sampler_greedy_exact");

    SamplerConfig rcfg;
    rcfg.temperature = 0.8f;
    rcfg.top_k = 4;
    rcfg.top_p = 0.9f;
    rcfg.min_p = 0.05f;
    rcfg.repeat_penalty = 1.2f;
    rcfg.seed = 123456789ULL;
    Sampler s1(rcfg), s2(rcfg);
    bool same = true;
    for (int i = 0; i < 32; ++i) {
        if (s1.sample(logits, {5}) != s2.sample(logits, {5})) { same = false; break; }
    }
    check(same, "sampler_xoshiro256pp_deterministic");

    /* Repeat penalty suppresses repeated token 5 on greedy */
    SamplerConfig pcfg;
    pcfg.temperature = 0.0f;
    pcfg.repeat_penalty = 2.0f;
    Sampler sp(pcfg);
    check(sp.sample(logits, {5}) == 9, "sampler_repeat_penalty_suppresses");
}

static void test_suffix_trie() {
    SuffixTrieMatcher m;
    std::vector<int32_t> h = {10, 20, 30, 40, 50, 60, 10, 20, 30};
    m.index_all(h);
    int32_t draft[3] = {};
    const int n = m.propose(h, 3, draft);
    check(n == 3 && draft[0] == 40 && draft[1] == 50 && draft[2] == 60,
          "suffix_trie_proposes_exact_match");

    std::vector<int32_t> miss = {99, 98, 97};
    check(m.propose(miss, 3, draft) == 0, "suffix_trie_miss_returns_zero");
}

static void test_gguf_bpe_roundtrip(const char* path, const char* label) {
    GgufFile g;
    if (!g.open(path)) {
        std::printf("[SKIP] %s (file not present: %s)\n", label, path);
        return;
    }
    BpeTokenizer tok;
    check(tok.init_from_gguf(g), label);
    const std::string samples[] = {
        "Hello, world!",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "The capital of France is Paris. 12345 + 67890 = 80235.",
        "caf\xC3\xA9 cr\xC3\xA8me br\xC3\xBBl\xC3\xA9" "e",
    };
    bool ok = true;
    for (const auto& s : samples) {
        const auto ids = tok.encode(s, false, false);
        const std::string back = tok.decode(ids, false);
        if (back != s) {
            std::fprintf(stderr, "  Round-trip mismatch on '%s': got '%s' (%zu ids)\n",
                         s.c_str(), back.c_str(), ids.size());
            ok = false;
        }
    }
    check(ok, (std::string(label) + "_roundtrip").c_str());

    const std::vector<std::pair<std::string, std::string>> msgs = {{"user", "Say hi"}};
    const std::string chat = tok.format_chatml(msgs, true);
    const auto cids = tok.encode(chat, tok.add_bos_default(), true);
    check(cids.size() >= 4, (std::string(label) + "_chatml_special").c_str());
    std::printf("  [%s] pre=%s add_bos=%s bos=%d eos=%d chat_tokens=%zu\n",
                label, tok.pre_type().c_str(), tok.add_bos_default() ? "true" : "false",
                tok.bos_id(), tok.eos_id(), cids.size());
}

int main(int argc, char** argv) {
    /* Optional CLI dump mode for 100% cross-check vs HuggingFace tokenizer.json */
    if (argc == 4 && std::strcmp(argv[1], "--encode-file") == 0) {
        GgufFile g;
        if (!g.open(argv[2])) return 2;
        BpeTokenizer tok;
        if (!tok.init_from_gguf(g)) return 3;
        std::ifstream ifs(argv[3], std::ios::binary);
        if (!ifs) return 4;
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const auto ids = tok.encode(txt, false, true);
        for (size_t i = 0; i < ids.size(); ++i) {
            std::printf("%s%d", (i ? "," : ""), ids[i]);
        }
        std::printf("\n");
        return 0;
    }
    if (argc == 4 && std::strcmp(argv[1], "--encode") == 0) {
        GgufFile g;
        if (!g.open(argv[2])) return 2;
        BpeTokenizer tok;
        if (!tok.init_from_gguf(g)) return 3;
        const auto ids = tok.encode(argv[3], false, true);
        for (size_t i = 0; i < ids.size(); ++i) {
            std::printf("%s%d", (i ? "," : ""), ids[i]);
        }
        std::printf("\n");
        return 0;
    }

    test_utf8_stream_decoder();
    test_sampler_determinism();
    test_suffix_trie();
    {
        /* Ult-Pulse multi-branch tree oracle, alias-free walk, lookahead harvest, and bandit gate tests. */
        UltPulseOracle oracle;
        std::vector<int32_t> hist = {
            10, 20, 30, 40, 50,
            10, 20, 99, 88, 77,
            10, 20, 30, 40, 50,
            10, 20
        };
        oracle.index_all(hist);
        ops::DeviceTreeMeta meta{};
        bool used_la = false;
        const int n_nodes = oracle.build_tree(hist, 20, 100, 8, 7, meta, &used_la);
        check(n_nodes >= 4 && n_nodes <= 8, "pulse_build_tree_size");
        bool valid_topo = (meta.parent[0] == -1 && meta.depth[0] == 0 && meta.anc_mask[0] == 1u);
        for (int m = 1; m < n_nodes; ++m) {
            if (meta.parent[m] < 0 || meta.parent[m] >= m) valid_topo = false;
            if (meta.depth[m] != meta.depth[meta.parent[m]] + 1) valid_topo = false;
            const uint16_t exp_mask = static_cast<uint16_t>(meta.anc_mask[meta.parent[m]] | (1u << m));
            if (meta.anc_mask[m] != exp_mask) valid_topo = false;
        }
        check(valid_topo, "pulse_valid_tree_topology_and_anc_mask");

        /* Test winning path walk chooses matching child branch and guarantees win_path[d] >= d. */
        int32_t fake_arg[ops::kMaxTreeNodes] = {};
        for (int m = 0; m < n_nodes; ++m) fake_arg[m] = 777;
        /* Pick the second child of root if present, else first child */
        int target_child = 1;
        for (int m = 1; m < n_nodes; ++m) {
            if (meta.parent[m] == 0 && m > 1) { target_child = m; break; }
        }
        fake_arg[0] = meta.tokens[target_child];
        const int32_t bonus = UltPulseOracle::walk_winning_path(meta, n_nodes, fake_arg);
        check(meta.accept_k >= 2 && meta.win_path[0] == 0 && meta.win_path[1] == target_child, "pulse_walk_branch_exact");
        check(bonus == 777, "pulse_walk_bonus_exact");
        bool alias_free = true;
        for (int d = 0; d < meta.accept_k; ++d) {
            if (meta.win_path[d] < d) alias_free = false;
        }
        check(alias_free, "pulse_kv_compact_alias_free");

        /* Test self-harvested lookahead transition hit. */
        const int32_t ctx_tail[3] = {501, 502, 503};
        oracle.harvest_transition(ctx_tail, 3, 504);
        std::vector<int32_t> h2 = {501, 502, 503};
        ops::DeviceTreeMeta meta2{};
        bool used_la2 = false;
        const int n2 = oracle.build_tree(h2, 503, 10, 4, 3, meta2, &used_la2);
        check(n2 >= 2 && used_la2 && meta2.tokens[1] == 504, "pulse_lookahead_harvest_hit");

        /* Test adaptive bandit gate:
         * - After 3 misses: short matches (n=2) skip (M=1), strong matches (n=5) override (M=4/8).
         * - After 6+ sustained misses: strong-match override is bounded and also skips (M=1). */
        UltPulseOracle b;
        b.update_telemetry(1, 1, 1.0);
        for (int i = 0; i < 3; ++i) b.update_telemetry(4, 1, 2.0);
        const int w_weak = b.choose_verify_width(8, 2);
        const int w_strong = b.choose_verify_width(8, 5);
        for (int i = 0; i < 3; ++i) b.update_telemetry(8, 1, 3.5);
        for (int i = 0; i < 3; ++i) b.update_telemetry(4, 1, 2.0);
        const int w_strong_capped = b.choose_verify_width(8, 5);
        check(w_weak == 1 && (w_strong == 4 || w_strong == 8) && w_strong_capped == 1,
              "pulse_bandit_gate_skips_on_miss");

        /* Wave 3: Multi-depth priority branching + full ValidTree invariants + real nv2 < 8 padding fill. */
        UltPulseOracle v2;
        std::vector<int32_t> mh = {
            10, 20, 30, 40, 50,
            10, 20, 30, 41, 51,
            10, 20, 30, 42, 52,
            10, 20, 30
        };
        v2.index_all(mh);
        ops::DeviceTreeMeta mv2{};
        uint16_t la_mask = 0u;
        int nv2 = v2.build_tree(mh, 30, 100, 8, 7, mv2, nullptr, &la_mask);
        bool has_depth2_or_more = false;
        bool valid_v2 = (nv2 >= 5 && mv2.parent[0] == -1 && mv2.depth[0] == 0 && mv2.anc_mask[0] == 1u && mv2.path_slot[0][0] == 0);
        for (int m = 1; m < nv2 && valid_v2; ++m) {
            const int p = static_cast<int>(mv2.parent[m]);
            if (p < 0 || p >= m) valid_v2 = false;
            else if (mv2.depth[m] != mv2.depth[p] + 1) valid_v2 = false;
            else if (mv2.anc_mask[m] != static_cast<uint16_t>(mv2.anc_mask[p] | (1u << m))) valid_v2 = false;
            else if (mv2.path_slot[m][mv2.depth[m]] != m) valid_v2 = false;
            for (int j = p + 1; j < m && valid_v2; ++j) {
                if (mv2.parent[j] == p && mv2.tokens[j] == mv2.tokens[m]) valid_v2 = false;
            }
            if (mv2.depth[m] >= 2) has_depth2_or_more = true;
        }
        check(valid_v2 && has_depth2_or_more, "pulse_v2_priority_multidepth_tree");

        /* Real padding fill test: cap build_tree at target_nodes=4 (np0 <= 4 < 8), then harvest a
         * fresh transition so fill_padding_with_lookahead MUST expand the tree and set la_mask_p. */
        UltPulseOracle v2_pad;
        std::vector<int32_t> mh_pad = {10, 20, 30, 40, 10, 20};
        v2_pad.index_all(mh_pad);
        ops::DeviceTreeMeta mp{};
        uint16_t la_mask_p = 0u;
        int np0 = v2_pad.build_tree(mh_pad, 20, 50, 4, 7, mp, nullptr, &la_mask_p);
        const int32_t pad_ctx2[2] = {20, 30};
        v2_pad.harvest_transition(pad_ctx2, 2, 777);
        const int32_t pad_ctx1[1] = {777};
        v2_pad.harvest_transition(pad_ctx1, 1, 888);
        int np1 = v2_pad.fill_padding_with_lookahead(mh_pad, mp, np0, 8, 7, &la_mask_p);
        check(np0 >= 2 && np0 < 8 && np1 > np0 && la_mask_p != 0u, "pulse_v2_padding_fill_la_mask");

        /* One-shot n=1 bigram MUST NOT trigger a verify launch from peek_best_match_n(). */
        UltPulseOracle n1_only;
        const int32_t one_bg[1] = {901};
        n1_only.harvest_transition(one_bg, 1, 902);
        std::vector<int32_t> h_n1 = {900, 901};
        check(n1_only.peek_best_match_n(h_n1) == 0, "pulse_v2_no_n1_false_trigger");

        /* Confirm weak n=2 match never forces M=8 exploration on a fresh oracle. */
        UltPulseOracle fresh;
        check(fresh.choose_verify_width(8, 2) == 4 && fresh.choose_verify_width(8, 3) == 4,
              "pulse_v2_no_forced_m8_weak_match");

        /* Wave 4: Per-width bandit isolation — M=4 hits MUST NOT clear M=8 cooldown/miss state! */
        UltPulseOracle bo;
        bo.update_telemetry(1, 1, 1.0);
        bo.update_telemetry(4, 3, 1.5);
        bo.update_telemetry(4, 3, 1.5);
        bo.update_telemetry(8, 2, 2.5);
        bo.update_telemetry(8, 2, 2.5);
        const bool blocked_before = (bo.choose_verify_width(8, 4) == 4 && bo.choose_verify_width(8, 6) == 4);
        bo.update_telemetry(4, 3, 1.5);
        bo.update_telemetry(4, 3, 1.5);
        bo.update_telemetry(4, 3, 1.5);
        const bool blocked_after = (bo.choose_verify_width(8, 4) == 4 && bo.choose_verify_width(8, 6) == 4);
        check(blocked_before && blocked_after && !bo.in_skip_cooldown(), "pulse_v2_bandit_per_width_isolation");

        /* Wave 11: Scale-invariant B=1 bootstrap on LFM3 (~4.3 ms B=1, ~5.3 ms M=4) must NOT false-miss! */
        UltPulseOracle lfm3_o;
        lfm3_o.update_telemetry(4, 4, 5.3);
        lfm3_o.update_telemetry(4, 4, 5.3);
        check(!lfm3_o.in_skip_cooldown() && lfm3_o.choose_verify_width(8, 4) == 8,
              "pulse_v2_scale_invariant_lfm3_no_false_miss");

        /* Wave 11: M=8 cooldown MUST decay across M=4 steps (no permanent lockout!). */
        UltPulseOracle dec_o;
        dec_o.update_telemetry(1, 1, 1.0);
        dec_o.update_telemetry(4, 3, 1.5);
        dec_o.update_telemetry(4, 3, 1.5);
        dec_o.update_telemetry(8, 1, 2.5);
        dec_o.update_telemetry(8, 1, 2.5);
        const bool m8_blocked0 = (dec_o.choose_verify_width(8, 4) == 4);
        for (int i = 0; i < 16; ++i) dec_o.update_telemetry(4, 3, 1.5);
        const bool m8_recovered = (dec_o.choose_verify_width(8, 4) == 8);
        check(m8_blocked0 && m8_recovered, "pulse_v2_m8_cooldown_decays_on_m4");

        /* Wave 13: M=16 tree builder uses uint16_t anc_mask/la_mask bits 8..15 + isolates M=16 bandit state. */
        UltPulseOracle v3;
        std::vector<int32_t> h16;
        for (int rep = 0; rep < 3; ++rep) {
            for (int t = 1; t <= 12; ++t) h16.push_back(100 + t);
            h16.push_back(200 + rep);
            for (int t = 1; t <= 12; ++t) h16.push_back(300 + t);
        }
        h16.push_back(101); h16.push_back(102); h16.push_back(103); h16.push_back(104);
        v3.index_all(h16);
        ops::DeviceTreeMeta m16{};
        uint16_t la16 = 0u;
        const int n16 = v3.build_tree(h16, 104, 200, 16, 15, m16, nullptr, &la16);
        bool ok16 = (n16 >= 9 && n16 <= 16 && m16.parent[0] == -1 && m16.depth[0] == 0 && m16.anc_mask[0] == 1u);
        bool has_hi_bit = false;
        for (int m = 1; m < n16 && ok16; ++m) {
            const int p = static_cast<int>(m16.parent[m]);
            if (p < 0 || p >= m) ok16 = false;
            else if (m16.depth[m] != m16.depth[p] + 1) ok16 = false;
            else if (m16.anc_mask[m] != static_cast<uint16_t>(m16.anc_mask[p] | (1u << m))) ok16 = false;
            if (m >= 8 && (m16.anc_mask[m] & static_cast<uint16_t>(1u << m)) != 0u) has_hi_bit = true;
        }
        UltPulseOracle b16;
        b16.update_telemetry(1, 1, 1.0);
        b16.update_telemetry(4, 3, 1.4);
        b16.update_telemetry(4, 3, 1.4);
        b16.update_telemetry(8, 5, 1.6);
        b16.update_telemetry(8, 5, 1.6);
        b16.update_telemetry(16, 2, 2.2);
        b16.update_telemetry(16, 2, 2.2);
        const bool m16_blocked0 = (b16.choose_verify_width(16, 4) == 8);
        for (int i = 0; i < 4; ++i) b16.update_telemetry(8, 5, 1.6);
        const bool m16_still_blocked = (b16.choose_verify_width(16, 4) == 8);
        for (int i = 0; i < 12; ++i) b16.update_telemetry(8, 5, 1.6);
        const bool m16_recovered = (b16.choose_verify_width(16, 4) == 16);
        check(ok16 && has_hi_bit && m16_blocked0 && m16_still_blocked && m16_recovered,
              "pulse_v3_m16_tree_and_bandit_isolation");

        /* Wave 27: Ult-Pulse v4 64K bounded-load indexing, kMaxN=16 backward extension,
         * hits cap=8, and M=8 warmup fix on n==3 (after seen_m4_>=2). */
        UltPulseOracle v4;
        std::vector<int32_t> h64k(65536);
        for (size_t i = 0; i < h64k.size(); ++i) h64k[i] = static_cast<int32_t>(1000 + ((i * 2654435761u) >> 18));
        /* Insert exact 12-token phrase at pos 100 and at end (pos 65524). */
        for (int k = 0; k < 12; ++k) {
            h64k[100 + k] = 90000 + k;
            h64k[65524 + k] = 90000 + k;
        }
        h64k[112] = 99999;
        const auto tp0 = std::chrono::steady_clock::now();
        v4.index_all(h64k);
        const double idx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        int32_t cand4 = 0;
        int best4 = 0;
        const int nc4 = v4.query_candidates(h64k, nullptr, 0, 1, &cand4, &best4, nullptr);
        UltPulseOracle b_n3;
        b_n3.update_telemetry(1, 1, 1.0);
        b_n3.update_telemetry(4, 3, 1.4);
        b_n3.update_telemetry(4, 3, 1.4);
        const bool n3_promotes_m8 = (b_n3.choose_verify_width(8, 3) == 8);
        std::printf("  [pulse_v4 64k] index_all=%.2f ms best_n=%d cand=%d n3_m8=%d\n",
                    idx_ms, best4, cand4, n3_promotes_m8 ? 1 : 0);
        check(idx_ms < 50.0 && nc4 == 1 && best4 == 12 && cand4 == 99999 && n3_promotes_m8,
              "pulse_v4_64k_speed_backext_and_n3_m8");
    }
    test_gguf_bpe_roundtrip("E:\\lfm-bench\\LFM2-350M-Q4_K_M.gguf", "bpe_lfm2_350m");
    test_gguf_bpe_roundtrip("E:\\lfm-bench\\LFM3-1.7B-Q4_K_M.gguf", "bpe_lfm3_1.7b");

    extern void run_wave2a_runtime_ops_tests(int& pass, int& fail);
    run_wave2a_runtime_ops_tests(g_pass, g_fail);
    extern void run_wave3_commit_ops_tests(int& pass, int& fail);
    run_wave3_commit_ops_tests(g_pass, g_fail);
    extern void run_wave5_flash_tc_tests(int& pass, int& fail);
    run_wave5_flash_tc_tests(g_pass, g_fail);
    extern void run_wave6_decode_fusion_tests(int& pass, int& fail);
    run_wave6_decode_fusion_tests(g_pass, g_fail);
    extern void run_wave7_m4_int4swiz_tests(int& pass, int& fail);
    run_wave7_m4_int4swiz_tests(g_pass, g_fail);
    extern void run_wave8_m8_overhaul_tests(int& pass, int& fail);
    run_wave8_m8_overhaul_tests(g_pass, g_fail);
    extern void run_wave9_transposed_reduce_tests(int& pass, int& fail);
    run_wave9_transposed_reduce_tests(g_pass, g_fail);
    extern void run_wave10_sub16_and_parity_tests(int& pass, int& fail);
    run_wave10_sub16_and_parity_tests(g_pass, g_fail);
    extern void run_wave11_ktiled_and_fusion_tests(int& pass, int& fail);
    run_wave11_ktiled_and_fusion_tests(g_pass, g_fail);
    extern void run_wave12_b1_roofline_tests(int& pass, int& fail);
    run_wave12_b1_roofline_tests(g_pass, g_fail);
    extern void run_wave13_m16_exact_tests(int& pass, int& fail);
    run_wave13_m16_exact_tests(g_pass, g_fail);
    extern void run_wave14_gqa_tree_splitk_tests(int& pass, int& fail);
    run_wave14_gqa_tree_splitk_tests(g_pass, g_fail);
    extern void run_wave15_b1_gqa_and_m4_chain_tests(int& pass, int& fail);
    run_wave15_b1_gqa_and_m4_chain_tests(g_pass, g_fail);
    extern void run_wave16_tcb_m16_exact_tests(int& pass, int& fail);
    run_wave16_tcb_m16_exact_tests(g_pass, g_fail);
    extern void run_wave17_prefill_v3_exact_tests(int& pass, int& fail);
    run_wave17_prefill_v3_exact_tests(g_pass, g_fail);
    extern void run_wave18_b1_streaming_exact_tests(int& pass, int& fail);
    run_wave18_b1_streaming_exact_tests(g_pass, g_fail);
    extern void run_wave19_prefill_v4_exact_tests(int& pass, int& fail);
    run_wave19_prefill_v4_exact_tests(g_pass, g_fail);
    extern void run_wave20_m16_streaming_swiglu_and_gqa_swizzle_exact_tests(int& pass, int& fail);
    run_wave20_m16_streaming_swiglu_and_gqa_swizzle_exact_tests(g_pass, g_fail);
    extern void run_wave22_swa_ring_kv_exact_tests(int& pass, int& fail);
    run_wave22_swa_ring_kv_exact_tests(g_pass, g_fail);
    extern void run_wave23_prefill_v5_exact_tests(int& pass, int& fail);
    run_wave23_prefill_v5_exact_tests(g_pass, g_fail);
    extern void run_wave24_q8_kv_exact_tests(int& pass, int& fail);
    run_wave24_q8_kv_exact_tests(g_pass, g_fail);
    extern void run_wave25_q8_dp4a_exact_tests(int& pass, int& fail);
    run_wave25_q8_dp4a_exact_tests(g_pass, g_fail);
    extern void run_wave26_prefill_v6_exact_tests(int& pass, int& fail);
    run_wave26_prefill_v6_exact_tests(g_pass, g_fail);
    extern void run_wave27_decode_pulse_v4_exact_tests(int& pass, int& fail);
    run_wave27_decode_pulse_v4_exact_tests(g_pass, g_fail);
    extern void run_wave28_prefill_v7_exact_tests(int& pass, int& fail);
    run_wave28_prefill_v7_exact_tests(g_pass, g_fail);
    extern void run_wave29_tcb_warp_and_vec8_norm_exact_tests(int& pass, int& fail);
    run_wave29_tcb_warp_and_vec8_norm_exact_tests(g_pass, g_fail);
    extern void run_wave30_prefill_v8_exact_tests(int& pass, int& fail);
    run_wave30_prefill_v8_exact_tests(g_pass, g_fail);
    extern void run_wave31_prefill_v8b_tree_ops_tests(int& pass, int& fail);
    run_wave31_prefill_v8b_tree_ops_tests(g_pass, g_fail);
    extern void run_wave33_decode_tree_v9_exact_tests(int& pass, int& fail);
    run_wave33_decode_tree_v9_exact_tests(g_pass, g_fail);
    extern void run_wave34_prefill_v10_exact_tests(int& pass, int& fail);
    run_wave34_prefill_v10_exact_tests(g_pass, g_fail);
    extern void run_wave35_tcb_m16_and_wg2_exact_tests(int& pass, int& fail);
    run_wave35_tcb_m16_and_wg2_exact_tests(g_pass, g_fail);
    extern void run_wave36_fused_q_prologue_and_swiglu_m8_exact_tests(int& pass, int& fail);
    run_wave36_fused_q_prologue_and_swiglu_m8_exact_tests(g_pass, g_fail);
    extern void run_wave37_mega_fusion_exact_tests(int& pass, int& fail);
    run_wave37_mega_fusion_exact_tests(g_pass, g_fail);
    extern void run_wave38_exact_tests(int& pass, int& fail);
    run_wave38_exact_tests(g_pass, g_fail);
    extern void run_wave40_exact_tests(int& pass, int& fail);
    run_wave40_exact_tests(g_pass, g_fail);
    extern void run_wave41_exact_tests(int& pass, int& fail);
    run_wave41_exact_tests(g_pass, g_fail);
    extern void run_wave42_exact_tests(int& pass, int& fail);
    run_wave42_exact_tests(g_pass, g_fail);
    extern void run_wave46_exact_tests(int& pass, int& fail);
    run_wave46_exact_tests(g_pass, g_fail);
    extern void run_wave47_exact_tests(int& pass, int& fail);
    run_wave47_exact_tests(g_pass, g_fail);
    extern void run_wave48_exact_tests(int& pass, int& fail);
    run_wave48_exact_tests(g_pass, g_fail);
    extern void run_wave50_exact_tests(int& pass, int& fail);
    run_wave50_exact_tests(g_pass, g_fail);

    /* Wave 32 (v0.2.33): Zero-alloc Sampler::sample_bf16 exact parity & Ult-Pulse v5 backoff/n1 gate */
    {
        auto f32_to_bf16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_round = [&](float f) -> float {
            const uint32_t u = static_cast<uint32_t>(f32_to_bf16_bits(f)) << 16;
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };

        const int V = 512;
        std::vector<uint16_t> bf(static_cast<size_t>(V));
        std::vector<float>    fp(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) {
            const float raw = static_cast<float>((i * 73) % 97 - 48) * 0.25f;
            bf[static_cast<size_t>(i)] = f32_to_bf16_bits(raw);
            fp[static_cast<size_t>(i)] = bf16_round(raw);
        }
        /* Plant deterministic top cluster + tie + repeated token */
        bf[42] = f32_to_bf16_bits(8.0f);  fp[42] = bf16_round(8.0f);
        bf[17] = f32_to_bf16_bits(7.5f);  fp[17] = bf16_round(7.5f);
        bf[99] = f32_to_bf16_bits(7.5f);  fp[99] = bf16_round(7.5f);
        bf[200] = f32_to_bf16_bits(6.5f); fp[200] = bf16_round(6.5f);
        std::vector<int32_t> rec = {42, 42, 17, 200};

        auto same_sample = [&](const SamplerConfig& cfg, bool use_rec) -> bool {
            Sampler s1(cfg), s2(cfg);
            const auto& r = use_rec ? rec : std::vector<int32_t>{};
            return s1.sample(fp, r) == s2.sample_bf16(bf.data(), V, r);
        };
        SamplerConfig c_greedy; c_greedy.temperature = 0.0f;
        SamplerConfig c_pen;    c_pen.temperature = 0.0f; c_pen.repeat_penalty = 1.25f;
        SamplerConfig c_topk;   c_topk.temperature = 0.8f; c_topk.top_k = 16; c_topk.seed = 123;
        SamplerConfig c_minp;   c_minp.temperature = 0.8f; c_minp.min_p = 0.05f; c_minp.seed = 456;
        SamplerConfig c_topp;   c_topp.temperature = 0.8f; c_topp.top_p = 0.90f; c_topp.seed = 789;
        SamplerConfig c_comb;   c_comb.temperature = 0.8f; c_comb.min_p = 0.05f; c_comb.top_p = 0.90f; c_comb.repeat_penalty = 1.15f; c_comb.seed = 999;

        check(same_sample(c_greedy, false) && same_sample(c_pen, true), "w32_sampler_bf16_greedy_and_penalty_parity");
        check(same_sample(c_topk, false) && same_sample(c_topk, true),  "w32_sampler_bf16_topk_parity");
        check(same_sample(c_minp, false) && same_sample(c_topp, false) && same_sample(c_comb, true),
              "w32_sampler_bf16_minp_topp_parity");

        /* Ult-Pulse v5 (post-ablation): flat 8/16 M=4 miss backoff (avoids multi_branch_code overshoot) & reset on hit */
        UltPulseOracle orc;
        orc.update_telemetry(1, 1, 1.0);
        orc.update_telemetry(4, 1, 1.4); /* miss #1 */
        const bool m1 = (orc.consec_miss_m4() == 1 && orc.skip_budget() == 0);
        orc.update_telemetry(4, 1, 1.4); /* miss #2 */
        const bool m2 = (orc.consec_miss_m4() == 2 && orc.skip_budget() == 8);
        orc.update_telemetry(4, 1, 1.4); /* miss #3 (stays flat 8) */
        const bool m3 = (orc.consec_miss_m4() == 3 && orc.skip_budget() == 8);
        orc.update_telemetry(4, 1, 1.4); /* miss #4 (stays flat 8) */
        const bool m4 = (orc.consec_miss_m4() == 4 && orc.skip_budget() == 8);
        orc.update_telemetry(4, 3, 1.4); /* strong hit resets */
        const bool mr = (orc.consec_miss_m4() == 0 && orc.skip_budget() == 0);
        check(m1 && m2 && m3 && m4 && mr, "w32_pulse_v5_flat_m4_backoff");

        /* Ult-Pulse v5: peek_best_match_n ignores n=1-only bigrams while build_tree preserves n=1 expansion */
        UltPulseOracle o_n1;
        std::vector<int32_t> h_n1 = {77, 10};
        for (int i = 0; i < 4; ++i) {
            int32_t ctx1[1] = {10};
            o_n1.harvest_transition(ctx1, 1, 500 + i);
            o_n1.harvest_transition(ctx1, 1, 500 + i);
            o_n1.harvest_transition(ctx1, 1, 500 + i);
        }
        ops::DeviceTreeMeta meta{};
        const int peek_n = o_n1.peek_best_match_n(h_n1);
        const int n_built = o_n1.build_tree(h_n1, 10, 2, 16, 15, meta, nullptr, nullptr);
        check(peek_n == 0 && n_built > 1, "w32_pulse_v5_peek_no_n1_inflate");
    }

    std::printf("========================================\n");
    std::printf("ult_runtime_tests: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
