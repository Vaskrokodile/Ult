#include "lfm_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ult_run <model.gguf> [--prompt TEXT] [--n-gen N] [--max-ctx N] [--ctx-fill N] [--reps R] [--eager] [--sync-step] [--verify-parity] [--json PATH]\n");
        return 2;
    }

    std::string model_path = argv[1];
    std::string prompt     = "The capital of France is";
    int n_gen    = 32;
    int max_ctx  = 4096;
    int ctx_fill = 0;
    int reps     = 1;
    bool use_graph     = true;
    bool sync_step     = false;
    bool verify_parity = false;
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

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (std::strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) n_gen = parse_int(argv[++i], 1, 16384, "--n-gen");
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = parse_int(argv[++i], 64, 131072, "--max-ctx");
        else if (std::strcmp(argv[i], "--ctx-fill") == 0 && i + 1 < argc) ctx_fill = parse_int(argv[++i], 0, 131000, "--ctx-fill");
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = parse_int(argv[++i], 1, 100, "--reps");
        else if (std::strcmp(argv[i], "--eager") == 0) use_graph = false;
        else if (std::strcmp(argv[i], "--sync-step") == 0) sync_step = true;
        else if (std::strcmp(argv[i], "--verify-parity") == 0) verify_parity = true;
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
    const char* mode_label = !use_graph ? "Eager" : (sync_step ? "CUDA Graph (sync-step)" : "CUDA Graph (zero-sync chained)");
    std::printf("===================================================================================\n");
    std::printf("ult Native C++20 CUDA-Graph Runner (ZERO Python, ZERO NVRTC)\n");
    std::printf("Model: %s | arch=%s | L=%d H=%d I=%d Q=%d V=%d | VRAM=%.1f MiB | Load=%.1f ms\n",
                model_path.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_head, cfg.vocab_size, runner.vram_mb(), runner.load_ms());
    std::printf("Mode: %s | max_ctx=%d | ctx_fill=%d | n_gen=%d | reps=%d\n",
                mode_label, max_ctx, ctx_fill, n_gen, reps);
    std::printf("===================================================================================\n");

    const auto prompt_ids = runner.gguf().encode_prompt(prompt, true);

    bool parity_ok = true;
    if (verify_parity) {
        runner.reset_state();
        int32_t tok_s = runner.prefill(prompt_ids);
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

    std::vector<double> tps_samples;
    std::string last_text;

    for (int r = 0; r < reps; ++r) {
        runner.reset_state();
        int32_t tok = runner.prefill(prompt_ids);
        /* Real autoregressive KV fill (zero synthetic/cloned KV!) */
        if (ctx_fill > 0) {
            if (use_graph && !sync_step) {
                std::vector<int32_t> dummy;
                tok = runner.generate_greedy_async(tok, ctx_fill, dummy, 0);
            } else {
                for (int c = 0; c < ctx_fill; ++c) {
                    tok = runner.step_token(tok, use_graph);
                }
            }
        }

        std::string gen_text;
        const auto t0 = std::chrono::steady_clock::now();
        int produced = 0;
        if (use_graph && !sync_step) {
            std::vector<int32_t> gen_ids;
            const int chunk = (reps == 1) ? 16 : 0;
            tok = runner.generate_greedy_async(tok, n_gen, gen_ids, chunk);
            produced = static_cast<int>(gen_ids.size());
            if (r == 0) {
                for (int32_t id : gen_ids) gen_text += runner.gguf().decode_token(id);
            }
        } else {
            for (int i = 0; i < n_gen; ++i) {
                if (r == 0) gen_text += runner.gguf().decode_token(tok);
                tok = runner.step_token(tok, use_graph);
                ++produced;
                if (tok == cfg.eos_id && reps == 1) break;
            }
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
    std::printf("SUMMARY: median=%.2f tok/s (min=%.2f, max=%.2f)\n", median_tps, p10_tps, p90_tps);

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        ofs << "{\n";
        ofs << "  \"model\": \"" << cfg.arch << "\",\n";
        ofs << "  \"n_layers\": " << cfg.n_layers << ",\n";
        ofs << "  \"n_embd\": " << cfg.n_embd << ",\n";
        ofs << "  \"mode\": \"" << (!use_graph ? "eager" : (sync_step ? "cuda_graph_sync" : "cuda_graph_zero_sync")) << "\",\n";
        ofs << "  \"vram_mb\": " << runner.vram_mb() << ",\n";
        ofs << "  \"load_ms\": " << runner.load_ms() << ",\n";
        ofs << "  \"ctx_fill\": " << ctx_fill << ",\n";
        ofs << "  \"n_gen\": " << n_gen << ",\n";
        ofs << "  \"parity_exact\": " << (verify_parity ? (parity_ok ? "true" : "false") : "null") << ",\n";
        ofs << "  \"median_tps\": " << median_tps << ",\n";
        ofs << "  \"min_tps\": " << p10_tps << ",\n";
        ofs << "  \"max_tps\": " << p90_tps << "\n";
        ofs << "}\n";
    }
    return 0;
}
