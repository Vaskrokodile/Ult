#include "ult/runtime/lfm_runner.hpp"
#include "ult/runtime/bpe_tokenizer.hpp"
#include "ult/runtime/sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: ult_run <model.gguf> [--prompt TEXT] [--n-gen N] [--max-ctx N] [--ctx-fill N] [--reps R]\n"
            "               [--eager] [--sync-step] [--verify-parity] [--spec-suffix] [--spec-pulse]\n"
            "               [--verify-spec-parity] [--verify-pulse-parity] [--bench-pulse]\n"
            "               [--bench-prefill] [--kv-type f16|q8_0] [--kv-q8] [--chat] [--temp F] [--top-k K] [--top-p F] [--min-p F]\n"
            "               [--repeat-penalty F] [--seed N] [--json PATH]\n");
        return 2;
    }

    std::string model_path = argv[1];
    std::string prompt     = "The capital of France is";
    int n_gen    = 32;
    int max_ctx  = 4096;
    int ctx_fill = 0;
    int reps     = 1;
    bool use_graph           = true;
    bool sync_step           = false;
    bool verify_parity       = false;
    bool spec_suffix         = false;
    bool spec_pulse          = false;
    bool verify_spec_parity  = false;
    bool verify_pulse_parity = false;
    bool bench_pulse         = false;
    bool bench_prefill       = false;
    bool use_chat            = false;
    ult::runtime::SamplerConfig scfg;
    ult::runtime::KvCacheType kv_type = ult::runtime::KvCacheType::F16;
    std::string json_path;

    auto parse_int = [](const char* s, int min_v, int max_v, const char* flag) -> int {
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!end || *end != '\0' || v < min_v || v > max_v) {
            std::fprintf(stderr, "FATAL: Invalid %s value '%s' (must be in [%d, %d])\n", flag, s, min_v, max_v);
            std::exit(2);
        }
        return static_cast<int>(v);
    };
    auto parse_float = [](const char* s, float min_v, float max_v, const char* flag) -> float {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (!end || *end != '\0' || !std::isfinite(v) || v < min_v || v > max_v) {
            std::fprintf(stderr, "FATAL: Invalid %s value '%s' (must be finite in [%.3f, %.3f])\n", flag, s, min_v, max_v);
            std::exit(2);
        }
        return v;
    };

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (std::strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) n_gen = parse_int(argv[++i], 1, 16384, "--n-gen");
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = parse_int(argv[++i], 64, 131072, "--max-ctx");
        else if (std::strcmp(argv[i], "--ctx-fill") == 0 && i + 1 < argc) ctx_fill = parse_int(argv[++i], 0, 131000, "--ctx-fill");
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = parse_int(argv[++i], 1, 100, "--reps");
        else if (std::strcmp(argv[i], "--eager") == 0) use_graph = false;
        else if (std::strcmp(argv[i], "--sync-step") == 0) sync_step = true;
        else if (std::strcmp(argv[i], "--verify-parity") == 0) verify_parity = true;
        else if (std::strcmp(argv[i], "--spec-suffix") == 0) spec_suffix = true;
        else if (std::strcmp(argv[i], "--spec-pulse") == 0) spec_pulse = true;
        else if (std::strcmp(argv[i], "--verify-spec-parity") == 0) verify_spec_parity = true;
        else if (std::strcmp(argv[i], "--verify-pulse-parity") == 0) verify_pulse_parity = true;
        else if (std::strcmp(argv[i], "--bench-pulse") == 0) bench_pulse = true;
        else if (std::strcmp(argv[i], "--bench-prefill") == 0) bench_prefill = true;
        else if (std::strcmp(argv[i], "--kv-q8") == 0) kv_type = ult::runtime::KvCacheType::Q8_0;
        else if (std::strcmp(argv[i], "--kv-type") == 0 && i + 1 < argc) {
            const std::string kv_s = argv[++i];
            if (!ult::runtime::parse_kv_cache_type(kv_s, kv_type)) {
                std::fprintf(stderr, "FATAL: Invalid --kv-type '%s' (expected f16|q8_0)\n", kv_s.c_str());
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--chat") == 0) use_chat = true;
        else if (std::strcmp(argv[i], "--temp") == 0 && i + 1 < argc) scfg.temperature = parse_float(argv[++i], 0.0f, 5.0f, "--temp");
        else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) scfg.top_k = parse_int(argv[++i], 0, 100000, "--top-k");
        else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) scfg.top_p = parse_float(argv[++i], 0.0f, 1.0f, "--top-p");
        else if (std::strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) scfg.min_p = parse_float(argv[++i], 0.0f, 1.0f, "--min-p");
        else if (std::strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) scfg.repeat_penalty = parse_float(argv[++i], 0.5f, 3.0f, "--repeat-penalty");
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) scfg.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    const int64_t req_ctx = static_cast<int64_t>(ctx_fill) + static_cast<int64_t>(n_gen) + 64LL;
    if (req_ctx > 131072LL) {
        std::fprintf(stderr, "FATAL: Requested ctx_fill+n_gen+64=%lld exceeds 131072\n", static_cast<long long>(req_ctx));
        return 2;
    }
    if (static_cast<int>(req_ctx) > max_ctx) max_ctx = static_cast<int>(req_ctx);

    ult::runtime::LfmRunner runner;
    if (!runner.load(model_path, max_ctx, kv_type)) {
        std::fprintf(stderr, "FATAL: Failed to load %s\n", model_path.c_str());
        return 1;
    }

    const auto& cfg = runner.config();
    const char* mode_label = spec_pulse ? "Ult-Pulse v0.2.1 (CUDA-Graph M=4/8 Tree Cascade, lossless)"
                           : (spec_suffix ? "Speculative M=4 Suffix-Trie (lossless)"
                           : (!use_graph ? "Eager"
                           : (scfg.temperature > 0.0f ? "Sampled (C++20 xoshiro256++)"
                           : (sync_step ? "CUDA Graph (sync-step)" : "CUDA Graph (zero-sync chained)"))));
    std::printf("===================================================================================\n");
    std::printf("ult Native C++20 CUDA-Graph Runner (ZERO Python, ZERO NVRTC)\n");
    std::printf("Model: %s | arch=%s | L=%d H=%d I=%d Q=%d V=%d | VRAM=%.1f MiB | Load=%.1f ms\n",
                model_path.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_head, cfg.vocab_size, runner.vram_mb(), runner.load_ms());
    std::printf("Tokenizer: %s (pre=%s, add_bos=%s) | Mode: %s | kv=%s | max_ctx=%d | ctx_fill=%d | n_gen=%d\n",
                runner.tokenizer().ready() ? "C++20 BPE" : "legacy",
                runner.tokenizer().pre_type().c_str(),
                runner.tokenizer().add_bos_default() ? "true" : "false",
                mode_label, ult::runtime::kv_cache_type_name(runner.kv_type()), max_ctx, ctx_fill, n_gen);
    std::printf("===================================================================================\n");

    std::string effective_prompt = prompt;
    if (use_chat && runner.tokenizer().ready()) {
        std::vector<std::pair<std::string, std::string>> msgs = {{"user", prompt}};
        effective_prompt = runner.tokenizer().format_chatml(msgs, true);
    }
    const bool add_bos = runner.tokenizer().ready() ? runner.tokenizer().add_bos_default() : true;
    const auto prompt_ids = runner.encode_text(effective_prompt, add_bos);

    /* Paired prefill benchmark: seq vs v0.2 M=4 vs v0.2.1 TC-Chunk64 + exact parity check */
    if (bench_prefill) {
        std::vector<int32_t> long_p = prompt_ids;
        if (long_p.empty()) long_p.push_back(cfg.bos_id);
        const int target_pp = (ctx_fill > 0) ? ctx_fill : 128;
        while (static_cast<int>(long_p.size()) < target_pp) {
            long_p.insert(long_p.end(), prompt_ids.begin(), prompt_ids.end());
        }
        long_p.resize(static_cast<size_t>(target_pp));

        runner.reset_state();
        const auto t_w0 = runner.prefill_token_by_token(prompt_ids);
        (void)t_w0;
        std::vector<double> seq_ms;
        int32_t tok_seq = cfg.bos_id;
        std::vector<float> logits_seq;
        for (int r = 0; r < std::max(1, reps); ++r) {
            runner.reset_state();
            const auto ta = std::chrono::steady_clock::now();
            tok_seq = runner.prefill_token_by_token(long_p);
            const auto tb = std::chrono::steady_clock::now();
            seq_ms.push_back(std::chrono::duration<double, std::milli>(tb - ta).count());
            if (r == 0) runner.get_logits_f32(logits_seq);
        }
        std::sort(seq_ms.begin(), seq_ms.end());
        const double ms_seq = seq_ms[seq_ms.size() / 2];

        runner.reset_state();
        (void)runner.prefill_m4(long_p);
        std::vector<float> logits_m4;
        runner.get_logits_f32(logits_m4);
        std::vector<double> m4_ms;
        int32_t tok_m4 = cfg.bos_id;
        for (int r = 0; r < std::max(1, reps); ++r) {
            runner.reset_state();
            const auto ta = std::chrono::steady_clock::now();
            tok_m4 = runner.prefill_m4(long_p);
            const auto tb = std::chrono::steady_clock::now();
            m4_ms.push_back(std::chrono::duration<double, std::milli>(tb - ta).count());
        }
        std::sort(m4_ms.begin(), m4_ms.end());
        const double ms_m4 = m4_ms[m4_ms.size() / 2];

        runner.reset_state();
        int32_t tok_tc = runner.prefill(long_p);
        std::vector<float> logits_tc;
        runner.get_logits_f32(logits_tc);
        std::vector<double> tc_ms;
        for (int r = 0; r < std::max(1, reps); ++r) {
            runner.reset_state();
            const auto ta = std::chrono::steady_clock::now();
            tok_tc = runner.prefill(long_p);
            const auto tb = std::chrono::steady_clock::now();
            tc_ms.push_back(std::chrono::duration<double, std::milli>(tb - ta).count());
        }
        std::sort(tc_ms.begin(), tc_ms.end());
        const double ms_tc = tc_ms[tc_ms.size() / 2];

        auto cos_f32 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                const double x = a[i], y = b[i];
                dot += x * y; na += x * x; nb += y * y;
            }
            return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        };
        const double cos_tc_vs_seq = cos_f32(logits_seq, logits_tc);
        const double cos_m4_vs_seq = cos_f32(logits_seq, logits_m4);

        const double tps_seq = 1000.0 * static_cast<double>(target_pp) / ms_seq;
        const double tps_m4  = 1000.0 * static_cast<double>(target_pp) / ms_m4;
        const double tps_tc  = 1000.0 * static_cast<double>(target_pp) / ms_tc;
        const bool tok_exact = (tok_seq == tok_m4) && (tok_seq == tok_tc);
        const bool cos_ok    = (cos_tc_vs_seq >= 0.999) && (cos_m4_vs_seq >= 0.999);
        const char* label    = tok_exact ? "EXACT" : ((cos_tc_vs_seq >= 0.999) ? "HIGH_COS_DIFF" : "DIFF");
        std::printf("PREFILL pp%d: seq=%.2f ms (%.2f tok/s, next=%d) | M=4=%.2f ms (%.2f tok/s, next=%d, %.2fx, cos_m4=%.6f) | TC-Chunk512=%.2f ms (%.2f tok/s, next=%d, %.2fx vs seq, %.2fx vs M=4, cos_tc=%.6f) | match=%s\n",
                    target_pp, ms_seq, tps_seq, tok_seq,
                    ms_m4, tps_m4, tok_m4, tps_m4 / tps_seq, cos_m4_vs_seq,
                    ms_tc, tps_tc, tok_tc, tps_tc / tps_seq, tps_tc / tps_m4, cos_tc_vs_seq, label);
        if (!json_path.empty()) {
            std::ofstream ofs(json_path);
            ofs << "{\n"
                << "  \"bench\": \"prefill\",\n"
                << "  \"model\": \"" << cfg.arch << "\",\n"
                << "  \"pp_len\": " << target_pp << ",\n"
                << "  \"reps\": " << std::max(1, reps) << ",\n"
                << "  \"seq_ms\": " << ms_seq << ",\n"
                << "  \"seq_tps\": " << tps_seq << ",\n"
                << "  \"m4_ms\": " << ms_m4 << ",\n"
                << "  \"m4_tps\": " << tps_m4 << ",\n"
                << "  \"tc_ms\": " << ms_tc << ",\n"
                << "  \"tc_tps\": " << tps_tc << ",\n"
                << "  \"speedup_vs_seq\": " << (tps_tc / tps_seq) << ",\n"
                << "  \"speedup_vs_m4\": " << (tps_tc / tps_m4) << ",\n"
                << "  \"next_tok_seq\": " << tok_seq << ",\n"
                << "  \"next_tok_m4\": " << tok_m4 << ",\n"
                << "  \"next_tok_tc\": " << tok_tc << ",\n"
                << "  \"cos_m4_vs_seq\": " << cos_m4_vs_seq << ",\n"
                << "  \"cos_vs_seq\": " << cos_tc_vs_seq << ",\n"
                << "  \"exact_match\": " << (tok_exact ? "true" : "false") << "\n"
                << "}\n";
        }
        return cos_ok ? 0 : 1;
    }

    if (bench_pulse) {
        struct Case { const char* name; const char* text; };
        const Case cases[] = {
            {"code_edit",
             "Rewrite this Python class keeping all methods identical and adding type hints:\n"
             "class LRUCache:\n"
             "    def __init__(self, capacity):\n"
             "        self.capacity = capacity\n"
             "        self.cache = {}\n"
             "    def get(self, key):\n"
             "        if key not in self.cache:\n"
             "            return -1\n"
             "        val = self.cache.pop(key)\n"
             "        self.cache[key] = val\n"
             "        return val\n"
             "    def put(self, key, value):\n"
             "        if key in self.cache:\n"
             "            self.cache.pop(key)\n"
             "        self.cache[key] = value\n"
             "Updated class:\n"},
            {"json_repeat",
             "Repeat the following JSON schema verbatim with updated id=2 and id=3:\n"
             "{\"id\": 1, \"status\": \"verified\", \"engine\": \"ult\", \"spill_count\": 0, \"lean_theorems\": 112, \"exact_match\": true}\n"
             "{\"id\": 2, "},
            {"multi_branch_code",
             "def process_item(item):\n"
             "    if item.kind == 'a': return handle_alpha(item.value, item.meta)\n"
             "    if item.kind == 'b': return handle_beta(item.value, item.meta)\n"
             "    if item.kind == 'c': return handle_gamma(item.value, item.meta)\n"
             "def process_batch(items):\n"
             "    out = []\n"
             "    for item in items:\n"
             "        if item.kind == 'a': out.append(handle_alpha(item.value, item.meta))\n"
             "        if item.kind == 'b': out.append(handle_beta(item.value, item.meta))\n"
             "        if item.kind == 'c': out.append(handle_gamma(item.value, item.meta))\n"
             "def process_stream(items):\n"},
            {"rag_copy",
             "Context: The Ult inference engine uses direct-quantized Ampere INT8 Tensor-Core GEMMs with zero register spills, "
             "chunked M=256 Flash-style causal GQA prefill, register-resident ShortConv ring buffers, and Ult-Pulse CUDA-Graph tree "
             "speculative decoding formally verified in Lean 4.34.1.\n"
             "Summarize the exact components listed in the context verbatim:\n"
             "Components: The Ult inference engine uses"},
            {"open_prose",
             "Write a concise paragraph explaining why oceanic thermohaline circulation influences European winter temperatures:"}
        };
        std::vector<int32_t> ctx_prefix_ids;
        if (ctx_fill > 0) {
            std::string bg;
            int sec = 1;
            while (static_cast<int>(ctx_prefix_ids.size()) < ctx_fill) {
                bg += "Section " + std::to_string(sec++) + ": Distributed systems combine consensus protocols, "
                      "replicated state machines, and lock-free ring buffers to achieve predictable tail latency. "
                      "Modern compilers lower vector loops into fused multiply-add instructions while cache-oblivious "
                      "layouts minimize memory stalls across hierarchical L1 and L2 SRAM banks. "
                      "Numerical linear algebra relies on orthogonal factorizations, mixed-precision accumulation, "
                      "and careful rounding invariants to keep iterative solvers stable at large scale. ";
                if ((sec % 4) == 0 || static_cast<int>(bg.size()) >= ctx_fill * 5) {
                    ctx_prefix_ids = runner.encode_text(bg, add_bos);
                }
            }
            ctx_prefix_ids.resize(static_cast<size_t>(ctx_fill));
        }
        const int gen_len = n_gen;
        bool all_exact = true;
        std::printf("===================================================================================\n");
        std::printf("ULT-PULSE BENCHMARK SUITE (n_gen=%d, reps=%d, ctx_fill=%d)\n", gen_len, reps, ctx_fill);
        std::printf("%-18s | %9s | %9s | %9s | %6s | %6s | %s\n",
                    "Case", "B=1 tok/s", "M4 tok/s", "Pulse t/s", "vs B1", "vs M4", "Parity / Stats");
        std::printf("-----------------------------------------------------------------------------------\n");
        for (const auto& c : cases) {
            std::string ep = c.text;
            if (use_chat && runner.tokenizer().ready()) {
                std::vector<std::pair<std::string, std::string>> msgs = {{"user", c.text}};
                ep = runner.tokenizer().format_chatml(msgs, true);
            }
            const auto pids = runner.encode_text(ep, ctx_fill > 0 ? false : add_bos);

            std::vector<int32_t> base_ids, m4_ids, pulse_ids;
            std::vector<double> tb1, tm4, tp;
            ult::runtime::SpecStats last_m4{};
            ult::runtime::PulseStats last_p{};
            bool ok_m4 = true;
            bool ok_p  = true;

            for (int r = 0; r < reps; ++r) {
                auto prepare_ctx = [&](std::vector<int32_t>& out_hist) -> int32_t {
                    runner.reset_state();
                    if (ctx_fill > 0) {
                        (void)runner.prefill(ctx_prefix_ids);
                        const int32_t f = runner.prefill_token_by_token(pids);
                        out_hist = ctx_prefix_ids;
                        out_hist.insert(out_hist.end(), pids.begin(), pids.end());
                        return f;
                    }
                    const int32_t f = runner.prefill_token_by_token(pids);
                    out_hist = pids;
                    return f;
                };

                std::vector<int32_t> hist0, hist1, hist2;
                const int32_t f0 = prepare_ctx(hist0);
                const auto a0 = std::chrono::steady_clock::now();
                runner.generate_greedy_async(f0, gen_len, base_ids, 16);
                const auto a1 = std::chrono::steady_clock::now();
                tb1.push_back(1000.0 * static_cast<double>(base_ids.size()) / std::chrono::duration<double, std::milli>(a1 - a0).count());

                const int32_t f1 = prepare_ctx(hist1);
                const auto b0 = std::chrono::steady_clock::now();
                runner.generate_spec_suffix(hist1, f1, gen_len, m4_ids, &last_m4);
                const auto b1 = std::chrono::steady_clock::now();
                tm4.push_back(1000.0 * static_cast<double>(m4_ids.size()) / std::chrono::duration<double, std::milli>(b1 - b0).count());

                const int32_t f2 = prepare_ctx(hist2);
                const auto p0 = std::chrono::steady_clock::now();
                runner.generate_spec_pulse(hist2, f2, gen_len, pulse_ids, &last_p);
                const auto p1 = std::chrono::steady_clock::now();
                tp.push_back(1000.0 * static_cast<double>(pulse_ids.size()) / std::chrono::duration<double, std::milli>(p1 - p0).count());
                ok_m4 = ok_m4 && (base_ids == m4_ids);
                ok_p  = ok_p  && (base_ids == pulse_ids);
            }
            std::sort(tb1.begin(), tb1.end());
            std::sort(tm4.begin(), tm4.end());
            std::sort(tp.begin(), tp.end());
            const double b1_s = tb1[tb1.size() / 2];
            const double m4_s = tm4[tm4.size() / 2];
            const double p_s  = tp[tp.size() / 2];
            if (!ok_m4 || !ok_p) all_exact = false;
            std::printf("%-18s | %9.2f | %9.2f | %9.2f | %5.2fx | %5.2fx | %s (acc=%d/%d m4=%d m8=%d m16=%d fb=%d la=%d)\n",
                        c.name, b1_s, m4_s, p_s, p_s / b1_s, p_s / m4_s,
                        (ok_m4 && ok_p) ? "EXACT" : (ok_p ? "M4_DIFF" : "PULSE_DIFF"),
                        last_p.draft_accepted, last_p.draft_proposed,
                        last_p.verify_m4_steps, last_p.verify_m8_steps, last_p.verify_m16_steps,
                        last_p.fallback_steps, last_p.lookahead_hits);
        }
        std::printf("===================================================================================\n");
        return all_exact ? 0 : 1;
    }

    bool parity_ok = true;
    if (verify_parity) {
        runner.reset_state();
        int32_t tok_s = runner.prefill_token_by_token(prompt_ids);
        if (ctx_fill > 0) {
            for (int c = 0; c < ctx_fill; ++c) tok_s = runner.step_token(tok_s, true);
        }
        std::vector<int32_t> sync_ids;
        for (int i = 0; i < n_gen; ++i) {
            sync_ids.push_back(tok_s);
            tok_s = runner.step_token(tok_s, true);
            if (tok_s == cfg.eos_id) break;
        }

        runner.reset_state();
        int32_t tok_c = runner.prefill_token_by_token(prompt_ids);
        if (ctx_fill > 0) {
            std::vector<int32_t> dummy;
            tok_c = runner.generate_greedy_async(tok_c, ctx_fill, dummy, 0);
        }
        std::vector<int32_t> chain_ids;
        runner.generate_greedy_async(tok_c, n_gen, chain_ids, 16);

        if (sync_ids.size() != chain_ids.size()) {
            parity_ok = false;
            std::fprintf(stderr, "PARITY FAIL: length mismatch sync=%zu vs chain=%zu\n",
                         sync_ids.size(), chain_ids.size());
        } else {
            for (size_t i = 0; i < sync_ids.size(); ++i) {
                if (sync_ids[i] != chain_ids[i]) {
                    parity_ok = false;
                    std::fprintf(stderr, "PARITY FAIL at step %zu: sync=%d vs chain=%d\n",
                                 i, sync_ids[i], chain_ids[i]);
                    break;
                }
            }
        }
        if (parity_ok) {
            std::printf("PARITY CHECK: EXACT MATCH (%zu/%zu tokens bit-for-bit identical: sync-step == zero-sync chained)\n",
                        sync_ids.size(), chain_ids.size());
        } else {
            return 1;
        }
    }

    if (verify_spec_parity) {
        runner.reset_state();
        const int32_t t_base = runner.prefill_token_by_token(prompt_ids);
        std::vector<int32_t> base_ids;
        runner.generate_greedy_async(t_base, n_gen, base_ids, 16);

        runner.reset_state();
        const int32_t t_spec = runner.prefill_token_by_token(prompt_ids);
        std::vector<int32_t> spec_ids;
        ult::runtime::SpecStats sstats;
        runner.generate_spec_suffix(prompt_ids, t_spec, n_gen, spec_ids, &sstats);

        const bool ok = (base_ids == spec_ids);
        std::printf("SPEC PARITY CHECK: %s (%zu vs %zu tokens | proposed=%d accepted=%d verify=%d fallback=%d)\n",
                    ok ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH",
                    base_ids.size(), spec_ids.size(),
                    sstats.draft_proposed, sstats.draft_accepted, sstats.verify_steps, sstats.fallback_steps);
        if (!ok) {
            const size_t lim = std::min(base_ids.size(), spec_ids.size());
            for (size_t i = 0; i < lim; ++i) {
                if (base_ids[i] != spec_ids[i]) {
                    std::fprintf(stderr, "  first diff at %zu: base=%d spec=%d\n", i, base_ids[i], spec_ids[i]);
                    break;
                }
            }
            return 1;
        }
    }

    if (verify_pulse_parity) {
        runner.reset_state();
        const int32_t t_base = runner.prefill_token_by_token(prompt_ids);
        std::vector<int32_t> base_ids;
        runner.generate_greedy_async(t_base, n_gen, base_ids, 16);

        runner.reset_state();
        const int32_t t_pulse = runner.prefill_token_by_token(prompt_ids);
        std::vector<int32_t> pulse_ids;
        ult::runtime::PulseStats pstats;
        runner.generate_spec_pulse(prompt_ids, t_pulse, n_gen, pulse_ids, &pstats);

        const bool ok = (base_ids == pulse_ids);
        std::printf("PULSE PARITY CHECK: %s (%zu vs %zu tokens | proposed=%d accepted=%d m4=%d m8=%d m16=%d fb=%d la=%d)\n",
                    ok ? "EXACT BIT-FOR-BIT MATCH" : "MISMATCH",
                    base_ids.size(), pulse_ids.size(),
                    pstats.draft_proposed, pstats.draft_accepted,
                    pstats.verify_m4_steps, pstats.verify_m8_steps, pstats.verify_m16_steps,
                    pstats.fallback_steps, pstats.lookahead_hits);
        if (!ok) {
            const size_t lim = std::min(base_ids.size(), pulse_ids.size());
            for (size_t i = 0; i < lim; ++i) {
                if (base_ids[i] != pulse_ids[i]) {
                    std::fprintf(stderr, "  first diff at %zu: base=%d pulse=%d\n", i, base_ids[i], pulse_ids[i]);
                    break;
                }
            }
            return 1;
        }
    }

    std::vector<double> tps_samples;
    std::string last_text;
    ult::runtime::SpecStats last_sstats;
    ult::runtime::PulseStats last_pstats;

    for (int r = 0; r < reps; ++r) {
        runner.reset_state();
        int32_t tok = runner.prefill(prompt_ids);
        if (ctx_fill > 0) {
            if (use_graph && !sync_step) {
                std::vector<int32_t> dummy;
                tok = runner.generate_greedy_async(tok, ctx_fill, dummy, 0);
            } else {
                for (int c = 0; c < ctx_fill; ++c) tok = runner.step_token(tok, use_graph);
            }
        }

        std::string gen_text;
        ult::runtime::Utf8StreamDecoder utf8;
        const auto t0 = std::chrono::steady_clock::now();
        int produced = 0;
        if (spec_pulse) {
            std::vector<int32_t> gen_ids;
            ult::runtime::PulseStats pstats;
            tok = runner.generate_spec_pulse(prompt_ids, tok, n_gen, gen_ids, &pstats);
            produced = static_cast<int>(gen_ids.size());
            last_pstats = pstats;
            if (r == 0) {
                for (int32_t id : gen_ids) gen_text += utf8.push(runner.decode_token_bytes(id));
                gen_text += utf8.flush();
            }
        } else if (spec_suffix) {
            std::vector<int32_t> gen_ids;
            ult::runtime::SpecStats sstats;
            tok = runner.generate_spec_suffix(prompt_ids, tok, n_gen, gen_ids, &sstats);
            produced = static_cast<int>(gen_ids.size());
            last_sstats = sstats;
            if (r == 0) {
                for (int32_t id : gen_ids) gen_text += utf8.push(runner.decode_token_bytes(id));
                gen_text += utf8.flush();
            }
        } else if (scfg.temperature > 0.0f) {
            std::vector<int32_t> gen_ids;
            tok = runner.generate_sampled(tok, n_gen, scfg, prompt_ids, gen_ids);
            produced = static_cast<int>(gen_ids.size());
            if (r == 0) {
                for (int32_t id : gen_ids) gen_text += utf8.push(runner.decode_token_bytes(id));
                gen_text += utf8.flush();
            }
        } else if (use_graph && !sync_step) {
            std::vector<int32_t> gen_ids;
            const int chunk = (reps == 1) ? 16 : 0;
            tok = runner.generate_greedy_async(tok, n_gen, gen_ids, chunk);
            produced = static_cast<int>(gen_ids.size());
            if (r == 0) {
                for (int32_t id : gen_ids) gen_text += utf8.push(runner.decode_token_bytes(id));
                gen_text += utf8.flush();
            }
        } else {
            for (int i = 0; i < n_gen; ++i) {
                if (r == 0) gen_text += utf8.push(runner.decode_token_bytes(tok));
                tok = runner.step_token(tok, use_graph);
                ++produced;
                if (tok == cfg.eos_id && reps == 1) break;
            }
            if (r == 0) gen_text += utf8.flush();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double tps = (produced > 0 && ms > 0.0) ? (1000.0 * static_cast<double>(produced) / ms) : 0.0;
        tps_samples.push_back(tps);
        if (r == 0) last_text = gen_text;
        std::printf("  [rep %d] ctx_start=%d | tokens=%d | time=%.2f ms | speed=%.2f tok/s\n",
                    r + 1, static_cast<int>(prompt_ids.size()) + ctx_fill, produced, ms, tps);
    }

    std::sort(tps_samples.begin(), tps_samples.end());
    const double median_tps = tps_samples[tps_samples.size() / 2];
    const double p10_tps = tps_samples[0];
    const double p90_tps = tps_samples[tps_samples.size() - 1];

    std::printf("Prompt: %s\n", prompt.c_str());
    std::printf("Output: %s\n", last_text.c_str());
    if (spec_pulse) {
        const double acc_rate = (last_pstats.draft_proposed > 0)
            ? (100.0 * static_cast<double>(last_pstats.draft_accepted) / static_cast<double>(last_pstats.draft_proposed))
            : 0.0;
        std::printf("PULSE STATS: m4=%d | m8=%d | m16=%d | fallback=%d | skip=%d | proposed=%d | accepted=%d (%.1f%%) | la_hits=%d\n",
                    last_pstats.verify_m4_steps, last_pstats.verify_m8_steps, last_pstats.verify_m16_steps,
                    last_pstats.fallback_steps, last_pstats.bandit_skips,
                    last_pstats.draft_proposed, last_pstats.draft_accepted, acc_rate,
                    last_pstats.lookahead_hits);
    } else if (spec_suffix) {
        const double acc_rate = (last_sstats.draft_proposed > 0)
            ? (100.0 * static_cast<double>(last_sstats.draft_accepted) / static_cast<double>(last_sstats.draft_proposed))
            : 0.0;
        std::printf("SPEC STATS: verify=%d | fallback=%d | proposed=%d | accepted=%d (%.1f%%)\n",
                    last_sstats.verify_steps, last_sstats.fallback_steps,
                    last_sstats.draft_proposed, last_sstats.draft_accepted, acc_rate);
    }
    std::printf("SUMMARY: median=%.2f tok/s (min=%.2f, max=%.2f)\n", median_tps, p10_tps, p90_tps);

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        ofs << "{\n";
        ofs << "  \"model\": \"" << cfg.arch << "\",\n";
        ofs << "  \"n_layers\": " << cfg.n_layers << ",\n";
        ofs << "  \"n_embd\": " << cfg.n_embd << ",\n";
        ofs << "  \"mode\": \"" << (spec_pulse ? "spec_pulse" : (spec_suffix ? "spec_suffix_m4" : (scfg.temperature > 0.0f ? "sampled" : (!use_graph ? "eager" : (sync_step ? "cuda_graph_sync" : "cuda_graph_zero_sync"))))) << "\",\n";
        ofs << "  \"vram_mb\": " << runner.vram_mb() << ",\n";
        ofs << "  \"load_ms\": " << runner.load_ms() << ",\n";
        ofs << "  \"ctx_fill\": " << ctx_fill << ",\n";
        ofs << "  \"n_gen\": " << n_gen << ",\n";
        ofs << "  \"parity_exact\": " << ((verify_parity || verify_spec_parity || verify_pulse_parity) ? (parity_ok ? "true" : "false") : "null") << ",\n";
        ofs << "  \"draft_proposed\": " << (spec_pulse ? last_pstats.draft_proposed : last_sstats.draft_proposed) << ",\n";
        ofs << "  \"draft_accepted\": " << (spec_pulse ? last_pstats.draft_accepted : last_sstats.draft_accepted) << ",\n";
        ofs << "  \"verify_steps\": " << (spec_pulse ? (last_pstats.verify_m4_steps + last_pstats.verify_m8_steps + last_pstats.verify_m16_steps) : last_sstats.verify_steps) << ",\n";
        ofs << "  \"fallback_steps\": " << (spec_pulse ? last_pstats.fallback_steps : last_sstats.fallback_steps) << ",\n";
        ofs << "  \"median_tps\": " << median_tps << ",\n";
        ofs << "  \"min_tps\": " << p10_tps << ",\n";
        ofs << "  \"max_tps\": " << p90_tps << "\n";
        ofs << "}\n";
    }
    return 0;
}
