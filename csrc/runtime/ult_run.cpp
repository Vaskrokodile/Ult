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
            "               [--eager] [--sync-step] [--verify-parity] [--spec-suffix] [--verify-spec-parity]\n"
            "               [--bench-prefill] [--chat] [--temp F] [--top-k K] [--top-p F] [--min-p F]\n"
            "               [--repeat-penalty F] [--seed N] [--json PATH]\n");
        return 2;
    }

    std::string model_path = argv[1];
    std::string prompt     = "The capital of France is";
    int n_gen    = 32;
    int max_ctx  = 4096;
    int ctx_fill = 0;
    int reps     = 1;
    bool use_graph          = true;
    bool sync_step          = false;
    bool verify_parity      = false;
    bool spec_suffix        = false;
    bool verify_spec_parity = false;
    bool bench_prefill      = false;
    bool use_chat           = false;
    ult::runtime::SamplerConfig scfg;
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
        else if (std::strcmp(argv[i], "--verify-spec-parity") == 0) verify_spec_parity = true;
        else if (std::strcmp(argv[i], "--bench-prefill") == 0) bench_prefill = true;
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
    if (!runner.load(model_path, max_ctx)) {
        std::fprintf(stderr, "FATAL: Failed to load %s\n", model_path.c_str());
        return 1;
    }

    const auto& cfg = runner.config();
    const char* mode_label = spec_suffix ? "Speculative M=4 Suffix-Trie (lossless)"
                           : (!use_graph ? "Eager"
                           : (scfg.temperature > 0.0f ? "Sampled (C++20 xoshiro256++)"
                           : (sync_step ? "CUDA Graph (sync-step)" : "CUDA Graph (zero-sync chained)")));
    std::printf("===================================================================================\n");
    std::printf("ult Native C++20 CUDA-Graph Runner (ZERO Python, ZERO NVRTC)\n");
    std::printf("Model: %s | arch=%s | L=%d H=%d I=%d Q=%d V=%d | VRAM=%.1f MiB | Load=%.1f ms\n",
                model_path.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_head, cfg.vocab_size, runner.vram_mb(), runner.load_ms());
    std::printf("Tokenizer: %s (pre=%s, add_bos=%s) | Mode: %s | max_ctx=%d | ctx_fill=%d | n_gen=%d\n",
                runner.tokenizer().ready() ? "C++20 BPE" : "legacy",
                runner.tokenizer().pre_type().c_str(),
                runner.tokenizer().add_bos_default() ? "true" : "false",
                mode_label, max_ctx, ctx_fill, n_gen);
    std::printf("===================================================================================\n");

    std::string effective_prompt = prompt;
    if (use_chat && runner.tokenizer().ready()) {
        std::vector<std::pair<std::string, std::string>> msgs = {{"user", prompt}};
        effective_prompt = runner.tokenizer().format_chatml(msgs, true);
    }
    const bool add_bos = runner.tokenizer().ready() ? runner.tokenizer().add_bos_default() : true;
    const auto prompt_ids = runner.encode_text(effective_prompt, add_bos);

    /* Optional batched M=4 vs token-by-token prefill benchmark + exact parity check */
    if (bench_prefill) {
        std::vector<int32_t> long_p = prompt_ids;
        if (long_p.empty()) long_p.push_back(cfg.bos_id);
        const int target_pp = (ctx_fill > 0) ? ctx_fill : 128;
        while (static_cast<int>(long_p.size()) < target_pp) {
            long_p.insert(long_p.end(), prompt_ids.begin(), prompt_ids.end());
        }
        long_p.resize(static_cast<size_t>(target_pp));

        runner.reset_state();
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t tok_seq = runner.prefill_token_by_token(long_p);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms_seq = std::chrono::duration<double, std::milli>(t1 - t0).count();

        runner.reset_state();
        const auto t2 = std::chrono::steady_clock::now();
        const int32_t tok_m4 = runner.prefill(long_p);
        const auto t3 = std::chrono::steady_clock::now();
        const double ms_m4 = std::chrono::duration<double, std::milli>(t3 - t2).count();

        const double tps_seq = 1000.0 * static_cast<double>(target_pp) / ms_seq;
        const double tps_m4  = 1000.0 * static_cast<double>(target_pp) / ms_m4;
        std::printf("PREFILL pp%d: seq=%.2f ms (%.2f tok/s, next=%d) | M=4=%.2f ms (%.2f tok/s, next=%d) | speedup=%.2fx | match=%s\n",
                    target_pp, ms_seq, tps_seq, tok_seq, ms_m4, tps_m4, tok_m4,
                    tps_m4 / tps_seq, (tok_seq == tok_m4) ? "EXACT" : "DIFF");
        if (!json_path.empty()) {
            std::ofstream ofs(json_path);
            ofs << "{\n"
                << "  \"bench\": \"prefill\",\n"
                << "  \"model\": \"" << cfg.arch << "\",\n"
                << "  \"pp_len\": " << target_pp << ",\n"
                << "  \"seq_ms\": " << ms_seq << ",\n"
                << "  \"seq_tps\": " << tps_seq << ",\n"
                << "  \"m4_ms\": " << ms_m4 << ",\n"
                << "  \"m4_tps\": " << tps_m4 << ",\n"
                << "  \"speedup\": " << (tps_m4 / tps_seq) << ",\n"
                << "  \"next_tok_seq\": " << tok_seq << ",\n"
                << "  \"next_tok_m4\": " << tok_m4 << ",\n"
                << "  \"exact_match\": " << ((tok_seq == tok_m4) ? "true" : "false") << "\n"
                << "}\n";
        }
        return (tok_seq == tok_m4) ? 0 : 1;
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
        int32_t tok_c = runner.prefill(prompt_ids);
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

    std::vector<double> tps_samples;
    std::string last_text;
    ult::runtime::SpecStats last_sstats;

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
        if (spec_suffix) {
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
    if (spec_suffix) {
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
        ofs << "  \"mode\": \"" << (spec_suffix ? "spec_suffix_m4" : (!use_graph ? "eager" : (sync_step ? "cuda_graph_sync" : "cuda_graph_zero_sync"))) << "\",\n";
        ofs << "  \"vram_mb\": " << runner.vram_mb() << ",\n";
        ofs << "  \"load_ms\": " << runner.load_ms() << ",\n";
        ofs << "  \"ctx_fill\": " << ctx_fill << ",\n";
        ofs << "  \"n_gen\": " << n_gen << ",\n";
        ofs << "  \"parity_exact\": " << ((verify_parity || verify_spec_parity) ? (parity_ok ? "true" : "false") : "null") << ",\n";
        ofs << "  \"draft_proposed\": " << last_sstats.draft_proposed << ",\n";
        ofs << "  \"draft_accepted\": " << last_sstats.draft_accepted << ",\n";
        ofs << "  \"verify_steps\": " << last_sstats.verify_steps << ",\n";
        ofs << "  \"fallback_steps\": " << last_sstats.fallback_steps << ",\n";
        ofs << "  \"median_tps\": " << median_tps << ",\n";
        ofs << "  \"min_tps\": " << p10_tps << ",\n";
        ofs << "  \"max_tps\": " << p90_tps << "\n";
        ofs << "}\n";
    }
    return 0;
}
