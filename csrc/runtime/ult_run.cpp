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
        std::fprintf(stderr, "Usage: ult_run <model.gguf> [--prompt TEXT] [--n-gen N] [--max-ctx N] [--ctx-fill N] [--reps R] [--eager] [--json PATH]\n");
        return 2;
    }

    std::string model_path = argv[1];
    std::string prompt     = "The capital of France is";
    int n_gen    = 32;
    int max_ctx  = 4096;
    int ctx_fill = 0;
    int reps     = 1;
    bool use_graph = true;
    std::string json_path;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (std::strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx-fill") == 0 && i + 1 < argc) ctx_fill = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--eager") == 0) use_graph = false;
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    if (ctx_fill + n_gen + 64 > max_ctx) max_ctx = ctx_fill + n_gen + 64;

    ult::runtime::LfmRunner runner;
    if (!runner.load(model_path, max_ctx)) {
        std::fprintf(stderr, "FATAL: Failed to load %s\n", model_path.c_str());
        return 1;
    }

    const auto& cfg = runner.config();
    std::printf("===================================================================================\n");
    std::printf("ult Native C++20 CUDA-Graph Runner (ZERO Python, ZERO NVRTC)\n");
    std::printf("Model: %s | arch=%s | L=%d H=%d I=%d Q=%d V=%d | VRAM=%.1f MiB | Load=%.1f ms\n",
                model_path.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_head, cfg.vocab_size, runner.vram_mb(), runner.load_ms());
    std::printf("Mode: %s | max_ctx=%d | ctx_fill=%d | n_gen=%d | reps=%d\n",
                use_graph ? "CUDA Graph" : "Eager", max_ctx, ctx_fill, n_gen, reps);
    std::printf("===================================================================================\n");

    const auto prompt_ids = runner.gguf().encode_prompt(prompt, true);
    std::vector<double> tps_samples;
    std::string last_text;

    for (int r = 0; r < reps; ++r) {
        runner.reset_state();
        int32_t tok = runner.prefill(prompt_ids);
        /* Real autoregressive KV fill (zero synthetic/cloned KV!) */
        for (int c = 0; c < ctx_fill; ++c) {
            tok = runner.step_token(tok, use_graph);
        }

        std::string gen_text;
        const auto t0 = std::chrono::steady_clock::now();
        int produced = 0;
        for (int i = 0; i < n_gen; ++i) {
            if (r == 0) gen_text += runner.gguf().decode_token(tok);
            tok = runner.step_token(tok, use_graph);
            ++produced;
            if (tok == cfg.eos_id && reps == 1) break;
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
        ofs << "  \"mode\": \"" << (use_graph ? "cuda_graph" : "eager") << "\",\n";
        ofs << "  \"vram_mb\": " << runner.vram_mb() << ",\n";
        ofs << "  \"load_ms\": " << runner.load_ms() << ",\n";
        ofs << "  \"ctx_fill\": " << ctx_fill << ",\n";
        ofs << "  \"n_gen\": " << n_gen << ",\n";
        ofs << "  \"median_tps\": " << median_tps << ",\n";
        ofs << "  \"min_tps\": " << p10_tps << ",\n";
        ofs << "  \"max_tps\": " << p90_tps << "\n";
        ofs << "}\n";
    }
    return 0;
}
