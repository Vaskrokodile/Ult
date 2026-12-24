#include "ult/runtime/lfm_runner.hpp"
#include "ult/server/http_server.hpp"
#include "ult/server/openai_router.hpp"
#include "ult/server/sha256.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

static ult::server::HttpServer* g_srv = nullptr;
static void on_sigint(int) {
    /* Async-signal-safe: sets only std::atomic<bool> stop flag. */
    if (g_srv) g_srv->request_stop();
}

static int parse_int_arg(const char* s, int lo, int hi, const char* name) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "[ult_serve] Invalid %s '%s' (expected [%d, %d])\n", name, s, lo, hi);
        std::exit(2);
    }
    return static_cast<int>(v);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ult_serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--max-ctx 4096] [--decode-mode pulse|async|sync] [--kv-type f16|q8_0] [--kv-q8] [--api-key KEY | env ULT_API_KEY]\n");
        return 2;
    }
    const std::string model_path = argv[1];
    ult::server::ServerConfig scfg;
    int max_ctx = 4096;
    ult::server::DecodeMode decode_mode = ult::server::DecodeMode::Pulse;
    ult::runtime::KvCacheType kv_type = ult::runtime::KvCacheType::F16;
    std::string api_key;
    if (const char* env_key = std::getenv("ULT_API_KEY")) {
        api_key = env_key;
    }

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) scfg.host = argv[++i];
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) scfg.port = static_cast<uint16_t>(parse_int_arg(argv[++i], 1, 65535, "--port"));
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = parse_int_arg(argv[++i], 64, 131072, "--max-ctx");
        else if (std::strcmp(argv[i], "--decode-mode") == 0 && i + 1 < argc) {
            const std::string mode_s = argv[++i];
            if (!ult::server::parse_decode_mode(mode_s, decode_mode)) {
                std::fprintf(stderr, "[ult_serve] Invalid --decode-mode '%s' (expected pulse|async|sync)\n", mode_s.c_str());
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--kv-q8") == 0) kv_type = ult::runtime::KvCacheType::Q8_0;
        else if (std::strcmp(argv[i], "--kv-type") == 0 && i + 1 < argc) {
            const std::string kv_s = argv[++i];
            if (!ult::runtime::parse_kv_cache_type(kv_s, kv_type)) {
                std::fprintf(stderr, "[ult_serve] Invalid --kv-type '%s' (expected f16|q8_0)\n", kv_s.c_str());
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
    }

    ult::runtime::LfmRunner runner;
    if (!runner.load(model_path, max_ctx, kv_type)) {
        std::fprintf(stderr, "[ult_serve] Failed to load %s\n", model_path.c_str());
        return 1;
    }

    const std::string model_id = std::filesystem::path(model_path).stem().string();
    ult::server::OpenAiRouterState state{
        runner,
        model_id,
        api_key.empty() ? std::string() : ult::server::sha256_hex(api_key),
        max_ctx,
        {},
        {},
        0,
        0,
        decode_mode,
        ult::runtime::kv_cache_type_name(runner.kv_type()),
        {},
        0,
        0
    };
    std::fprintf(stderr, "[ult_serve] Ready: model=%s max_ctx=%d decode_mode=%s kv_type=%s\n",
                 model_id.c_str(), max_ctx, ult::server::decode_mode_name(decode_mode),
                 ult::runtime::kv_cache_type_name(runner.kv_type()));

    ult::server::HttpServer srv(scfg);
    g_srv = &srv;
    std::signal(SIGINT, on_sigint);
    srv.set_handler([&](const ult::server::HttpRequest& req, const ult::server::StreamWriteFn& sse) {
        return ult::server::handle_openai_request(state, req, sse);
    });
    return srv.start() ? 0 : 1;
}
