#ifndef ULT_SERVER_OPENAI_ROUTER_HPP
#define ULT_SERVER_OPENAI_ROUTER_HPP

#include "ult/runtime/lfm_runner.hpp"
#include "ult/server/conv_ckpt_ring.hpp"
#include "ult/server/decode_mode.hpp"
#include "ult/server/http_server.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ult::server {

struct OpenAiRouterState {
    ult::runtime::LfmRunner& runner;
    std::string model_id;
    std::string api_key_sha256; /* empty = loopback no-auth default */
    int         max_ctx = 4096;
    std::mutex  mu;
    std::vector<int32_t> cached_tokens;
    int64_t     prefix_hits = 0;
    int64_t     requests    = 0;
    DecodeMode  decode_mode = DecodeMode::Pulse;
    std::string kv_type = "f16";
    ConvCheckpointRing conv_ckpts;
    int64_t     prefix_rewinds = 0;
    int64_t     eos_recoveries = 0;
};

HttpResponse handle_openai_request(OpenAiRouterState& st, const HttpRequest& req, const StreamWriteFn& write_sse);

} /* namespace ult::server */

#endif /* ULT_SERVER_OPENAI_ROUTER_HPP */
