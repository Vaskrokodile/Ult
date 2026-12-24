#ifndef ULT_SERVER_DECODE_MODE_HPP
#define ULT_SERVER_DECODE_MODE_HPP

#include <cstdint>
#include <string>

namespace ult::server {

enum class DecodeMode {
    Pulse,
    Async,
    Sync,
};

inline bool parse_decode_mode(const std::string& s, DecodeMode& out) {
    if (s == "pulse") { out = DecodeMode::Pulse; return true; }
    if (s == "async") { out = DecodeMode::Async; return true; }
    if (s == "sync")  { out = DecodeMode::Sync;  return true; }
    return false;
}

inline const char* decode_mode_name(DecodeMode m) {
    switch (m) {
        case DecodeMode::Pulse: return "pulse";
        case DecodeMode::Async: return "async";
        case DecodeMode::Sync:  return "sync";
    }
    return "sync";
}

inline bool can_use_fast_greedy_decode(float temperature, float repeat_penalty, DecodeMode mode) {
    return (mode != DecodeMode::Sync) && (temperature <= 0.0f) && (repeat_penalty == 1.0f);
}

inline const char* resolve_finish_reason(int completion_tokens, int limit, int32_t next_tok, int32_t eos_id) {
    if (limit <= 0 || completion_tokens >= limit) return "length";
    if (next_tok == eos_id) return "stop";
    return "length";
}

} /* namespace ult::server */

#endif /* ULT_SERVER_DECODE_MODE_HPP */
