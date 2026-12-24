#include "ult/runtime/kv_q8_helpers.cuh"
#include "ult/server/conv_ckpt_ring.hpp"
#include "ult/server/decode_mode.hpp"
#include "ult/server/http_server.hpp"
#include "ult/server/json_lite.hpp"
#include "ult/server/sha256.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace ult::server;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* name) {
    if (cond) { std::printf("[PASS] %s\n", name); ++g_pass; }
    else { std::fprintf(stderr, "[FAIL] %s\n", name); ++g_fail; }
}

int main() {
    /* 1. NIST FIPS 180-4 SHA-256 test vectors */
    check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256_empty");
    check(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256_abc");
    check(ct_equal("abcdef", "abcdef") && !ct_equal("abcdef", "abcdeg") && !ct_equal("abc", "abcd"), "ct_equal");

    /* 2. JSON parser & escaper */
    JsonVal v; std::string err;
    const bool ok = json_parse("{\"model\":\"lfm3\",\"stream\":true,\"temperature\":0.7,\"messages\":[{\"role\":\"user\",\"content\":\"hi\\n\\\"there\\\"\\u00e9\"}]}", v, err);
    check(ok && v.is_object() && v.get("stream")->as_bool() && v.get("messages")->arr.size() == 1 &&
          v.get("messages")->arr[0].get("content")->as_string() == "hi\n\"there\"\xC3\xA9", "json_parse_valid");
    check(!json_parse("{\"a\":}", v, err), "json_parse_rejects_malformed");
    check(json_escape_string("a\"b\\c\nd\x01") == "\"a\\\"b\\\\c\\nd\\u0001\"", "json_escape_controls");

    /* 3. HTTP head parser + 413 guard */
    std::string method, path;
    std::map<std::string, std::string> hdrs;
    size_t cl = 0; bool too_large = false;
    const bool h_ok = HttpServer::parse_request_head(
        "POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 42\r\nAuthorization: Bearer xyz",
        method, path, hdrs, cl, too_large, 1024);
    check(h_ok && method == "POST" && path == "/v1/chat/completions" && cl == 42 && !too_large &&
          hdrs["authorization"] == "Bearer xyz", "http_head_parse_ok");
    const bool h_big = HttpServer::parse_request_head(
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 9999999",
        method, path, hdrs, cl, too_large, 4096);
    check(!h_big && too_large, "http_head_413_guard");

    /* 4. HTTP smuggling & JSON hardening tests */
    check(!HttpServer::parse_request_head(
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 10",
        method, path, hdrs, cl, too_large, 4096), "http_rejects_dup_cl");
    check(!HttpServer::parse_request_head(
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked",
        method, path, hdrs, cl, too_large, 4096), "http_rejects_transfer_encoding");
    check(!json_parse("1e999", v, err), "json_rejects_inf");
    check(!json_parse("\"\\uD800\"", v, err), "json_rejects_lone_surrogate");
    check(!json_parse("0x10", v, err), "json_rejects_hex_number");

    /* 5. Wave 21 fast decode mode routing & finish_reason parity helpers */
    DecodeMode dm = DecodeMode::Sync;
    check(parse_decode_mode("pulse", dm) && dm == DecodeMode::Pulse &&
          std::string(decode_mode_name(dm)) == "pulse" &&
          parse_decode_mode("async", dm) && dm == DecodeMode::Async &&
          std::string(decode_mode_name(dm)) == "async" &&
          parse_decode_mode("sync", dm) && dm == DecodeMode::Sync &&
          std::string(decode_mode_name(dm)) == "sync" &&
          !parse_decode_mode("bogus", dm) && !parse_decode_mode("", dm),
          "decode_mode_parse_and_name");
    check(can_use_fast_greedy_decode(0.0f, 1.0f, DecodeMode::Pulse) &&
          can_use_fast_greedy_decode(0.0f, 1.0f, DecodeMode::Async) &&
          !can_use_fast_greedy_decode(0.0f, 1.0f, DecodeMode::Sync) &&
          !can_use_fast_greedy_decode(0.7f, 1.0f, DecodeMode::Pulse) &&
          !can_use_fast_greedy_decode(0.0f, 1.1f, DecodeMode::Async),
          "fast_greedy_decode_routing");
    check(std::string(resolve_finish_reason(0, 0, 2, 2)) == "length" &&
          std::string(resolve_finish_reason(0, 128, 2, 2)) == "stop" &&
          std::string(resolve_finish_reason(128, 128, 2, 2)) == "length" &&
          std::string(resolve_finish_reason(42, 128, 2, 2)) == "stop" &&
          std::string(resolve_finish_reason(42, 128, 9, 2)) == "length",
          "resolve_finish_reason_parity");

    /* 6. Wave 24 Q8_0 KV cache CLI type parser (pure C++20, zero CUDA header dep) */
    ult::runtime::KvCacheType kvt = ult::runtime::KvCacheType::Q8_0;
    check(ult::runtime::parse_kv_cache_type("f16", kvt) && kvt == ult::runtime::KvCacheType::F16 &&
          std::string(ult::runtime::kv_cache_type_name(kvt)) == "f16" &&
          ult::runtime::parse_kv_cache_type("q8_0", kvt) && kvt == ult::runtime::KvCacheType::Q8_0 &&
          std::string(ult::runtime::kv_cache_type_name(kvt)) == "q8_0" &&
          ult::runtime::parse_kv_cache_type("q8", kvt) && kvt == ult::runtime::KvCacheType::Q8_0 &&
          !ult::runtime::parse_kv_cache_type("f8", kvt) &&
          !ult::runtime::parse_kv_cache_type("q4_0", kvt) &&
          !ult::runtime::parse_kv_cache_type("", kvt),
          "kv_cache_type_parse_and_name");

    /* 7. Wave 32 ConvCheckpointRing sorted dedup, truncate, rewind, and gap-preserving kCap eviction */
    {
        ConvCheckpointRing ring;
        auto mk = [](int p, float v) {
            ult::runtime::ConvCheckpoint c;
            c.pos = p;
            c.state = {v};
            return c;
        };
        ring.push_or_replace(mk(0, 0.0f)); /* ignored (pos <= 0) */
        ring.push_or_replace(mk(2048, 2.0f));
        ring.push_or_replace(mk(512, 0.5f));
        ring.push_or_replace(mk(1024, 1.0f));
        ring.push_or_replace(mk(1024, 1.5f)); /* replace in place */
        bool sorted_dedup = (ring.entries.size() == 3 &&
                             ring.entries[0].pos == 512 &&
                             ring.entries[1].pos == 1024 && ring.entries[1].state[0] == 1.5f &&
                             ring.entries[2].pos == 2048);
        check(sorted_dedup, "conv_ckpt_ring_sorted_dedup");

        const auto* b1 = ring.find_best_if(1500, [](int p) { return p >= 512; });
        const auto* b2 = ring.find_best_if(1500, [](int p) { return p <= 600; });
        const auto* b3 = ring.find_best_if(400,  [](int) { return true; });
        check(b1 && b1->pos == 1024 && b2 && b2->pos == 512 && b3 == nullptr, "conv_ckpt_ring_find_best_if");

        ring.truncate_after(1024);
        check(ring.entries.size() == 2 && ring.entries.back().pos == 1024, "conv_ckpt_ring_truncate_after");

        ring.clear();
        for (int i = 1; i <= static_cast<int>(ConvCheckpointRing::kCap) + 10; ++i) {
            ring.push_or_replace(mk(i * 100, static_cast<float>(i)));
        }
        bool cap_ok = (ring.entries.size() == ConvCheckpointRing::kCap &&
                       ring.entries.front().pos == 100 &&
                       ring.entries.back().pos == (static_cast<int>(ConvCheckpointRing::kCap) + 10) * 100);
        for (size_t i = 1; i < ring.entries.size(); ++i) {
            if (ring.entries[i].pos <= ring.entries[i - 1].pos) cap_ok = false;
        }
        check(cap_ok, "conv_ckpt_ring_kcap_eviction");
    }

    std::printf("========================================\n");
    std::printf("ult_server_tests: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
