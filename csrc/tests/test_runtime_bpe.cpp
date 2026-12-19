#include "ult/runtime/bpe_tokenizer.hpp"
#include "ult/runtime/gguf_loader.hpp"
#include "ult/runtime/sampler.hpp"
#include "ult/runtime/suffix_trie.hpp"

#include <cstdint>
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
    test_gguf_bpe_roundtrip("E:\\lfm-bench\\LFM2-350M-Q4_K_M.gguf", "bpe_lfm2_350m");
    test_gguf_bpe_roundtrip("E:\\lfm-bench\\LFM3-1.7B-Q4_K_M.gguf", "bpe_lfm3_1.7b");

    std::printf("========================================\n");
    std::printf("ult_runtime_tests: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
