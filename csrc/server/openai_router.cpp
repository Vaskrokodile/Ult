#include "ult/server/openai_router.hpp"
#include "ult/runtime/bpe_tokenizer.hpp"
#include "ult/runtime/sampler.hpp"
#include "ult/server/json_lite.hpp"
#include "ult/server/sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ult::server {

static size_t compute_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static bool check_auth(const OpenAiRouterState& st, const HttpRequest& req) {
    if (st.api_key_sha256.empty()) return true;
    const std::string auth = req.header("authorization");
    if (auth.size() < 8) return false;
    if (auth.compare(0, 7, "Bearer ") != 0 && auth.compare(0, 7, "bearer ") != 0) return false;
    const std::string provided = auth.substr(7);
    return ct_equal(sha256_hex(provided), st.api_key_sha256);
}

static HttpResponse json_error(int status, const std::string& msg) {
    HttpResponse r;
    r.status = status;
    r.body = "{\"error\":{\"message\":" + json_escape_string(msg) + ",\"type\":\"invalid_request_error\"}}";
    return r;
}

HttpResponse handle_openai_request(OpenAiRouterState& st, const HttpRequest& req, const StreamWriteFn& write_sse) {
    if (req.method == "GET" && req.path == "/health") {
        std::lock_guard<std::mutex> lk(st.mu);
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"model\":" << json_escape_string(st.model_id)
            << ",\"max_ctx\":" << st.max_ctx
            << ",\"decode_mode\":" << json_escape_string(decode_mode_name(st.decode_mode))
            << ",\"kv_type\":" << json_escape_string(st.kv_type)
            << ",\"prefix_cached_tokens\":" << st.cached_tokens.size()
            << ",\"prefix_checkpoints\":" << st.conv_ckpts.entries.size()
            << ",\"prefix_hits\":" << st.prefix_hits
            << ",\"prefix_rewinds\":" << st.prefix_rewinds
            << ",\"eos_recoveries\":" << st.eos_recoveries
            << ",\"requests\":" << st.requests << "}";
        HttpResponse r; r.status = 200; r.body = oss.str(); return r;
    }

    if (!check_auth(st, req)) {
        return json_error(401, "Invalid or missing Bearer API key");
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape_string(st.model_id)
            << ",\"object\":\"model\",\"owned_by\":\"ult-local\"}]}";
        HttpResponse r; r.status = 200; r.body = oss.str(); return r;
    }

    const bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
    const bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
    if (!is_chat && !is_comp) {
        return json_error(404, "Endpoint not found");
    }

    JsonVal body;
    std::string jerr;
    if (!json_parse(req.body, body, jerr) || !body.is_object()) {
        return json_error(400, "Invalid JSON body: " + jerr);
    }

    auto finite_num = [](const JsonVal* v, double def) -> double {
        if (!v || !v->is_number()) return def;
        return std::isfinite(v->n) ? v->n : def;
    };
    const bool stream = body.get("stream") ? body.get("stream")->as_bool(false) : false;
    DecodeMode req_mode = st.decode_mode;
    if (const auto* dm = body.get("ult_decode_mode")) {
        if (!dm->is_string() || !parse_decode_mode(dm->as_string(), req_mode)) {
            return json_error(400, "Field 'ult_decode_mode' must be one of: pulse, async, sync");
        }
    }
    int max_tokens = 128;
    if (const auto* mt = body.get("max_tokens")) {
        const double mv = finite_num(mt, 128.0);
        max_tokens = static_cast<int>(std::clamp(mv, 1.0, 4096.0));
    }

    ult::runtime::SamplerConfig scfg;
    if (const auto* t = body.get("temperature")) scfg.temperature = static_cast<float>(std::clamp(finite_num(t, 0.0), 0.0, 5.0));
    if (const auto* k = body.get("top_k")) scfg.top_k = static_cast<int>(std::clamp(finite_num(k, 0.0), 0.0, 100000.0));
    if (const auto* p = body.get("top_p")) scfg.top_p = static_cast<float>(std::clamp(finite_num(p, 1.0), 0.0, 1.0));
    if (const auto* mp = body.get("min_p")) scfg.min_p = static_cast<float>(std::clamp(finite_num(mp, 0.0), 0.0, 1.0));
    if (const auto* rp = body.get("repeat_penalty")) scfg.repeat_penalty = static_cast<float>(std::clamp(finite_num(rp, 1.0), 0.5, 3.0));
    if (const auto* sd = body.get("seed")) scfg.seed = static_cast<uint64_t>(std::clamp(finite_num(sd, 42.0), 0.0, 9007199254740991.0));

    std::string prompt_text;
    if (is_chat) {
        const auto* msgs = body.get("messages");
        if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
            return json_error(400, "Field 'messages' must be a non-empty array");
        }
        std::vector<std::pair<std::string, std::string>> pairs;
        pairs.reserve(msgs->arr.size());
        for (const auto& m : msgs->arr) {
            if (!m.is_object()) return json_error(400, "Each message must be an object");
            const auto* role = m.get("role");
            const auto* content = m.get("content");
            if (!role || !role->is_string() || !content || !content->is_string()) {
                return json_error(400, "Each message requires string 'role' and 'content'");
            }
            pairs.emplace_back(role->as_string(), content->as_string());
        }
        if (st.runner.tokenizer().ready()) {
            prompt_text = st.runner.tokenizer().format_chatml(pairs, true);
        } else {
            for (const auto& pr : pairs) prompt_text += pr.first + ": " + pr.second + "\n";
            prompt_text += "assistant: ";
        }
    } else {
        const auto* pr = body.get("prompt");
        if (!pr || !pr->is_string()) {
            return json_error(400, "Field 'prompt' must be a string");
        }
        prompt_text = pr->as_string();
    }

    std::lock_guard<std::mutex> lk(st.mu);
    ++st.requests;

    const bool add_bos = st.runner.tokenizer().ready() ? st.runner.tokenizer().add_bos_default() : true;
    const std::vector<int32_t> prompt_ids = st.runner.encode_text(prompt_text, add_bos);
    if (prompt_ids.empty()) return json_error(400, "Prompt encoded to 0 tokens");
    if (static_cast<int>(prompt_ids.size()) >= st.max_ctx - 1) {
        return json_error(400, "Prompt exceeds max_ctx");
    }

    /* Arbitrary-LCP ShortConv-checkpoint prefix cache reuse (exact SWA ring-wrap invariant). */
    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = st.runner.config().bos_id;
    size_t reused = 0;
    const bool need_first_logits = (scfg.temperature > 0.0f || scfg.repeat_penalty != 1.0f);
    auto on_ckpt = [&](int, const ult::runtime::ConvCheckpoint& ck) {
        st.conv_ckpts.push_or_replace(ck);
    };
    auto run_prefill_exact = [&](const std::vector<int32_t>& seq) -> int32_t {
        if (seq.empty()) return st.runner.config().bos_id;
        const bool tc_ok = (seq.size() > 4 &&
                            st.runner.position() + static_cast<int>(seq.size()) <= st.max_ctx &&
                            (st.runner.config().head_dim == 64 || st.runner.config().head_dim == 128));
        if (need_first_logits && !tc_ok) {
            /* Ensure d_logits_ (single-token buffer) is populated for short prompts (<= 4 tokens). */
            if (seq.size() > 1) {
                std::vector<int32_t> head(seq.begin(), seq.end() - 1);
                st.runner.prefill(head, on_ckpt);
            }
            return st.runner.step_token(seq.back(), true);
        }
        return st.runner.prefill(seq, on_ckpt);
    };

    const size_t lcp = (!st.cached_tokens.empty()) ? compute_lcp(st.cached_tokens, prompt_ids) : 0;
    const size_t max_reuse = (lcp == prompt_ids.size()) ? ((lcp > 0) ? (lcp - 1) : 0) : lcp;
    if (!st.runner.state_dirty() && !st.runner.cuda_error() && !st.cached_tokens.empty() &&
        max_reuse == st.cached_tokens.size() &&
        st.runner.position() == static_cast<int>(max_reuse) &&
        max_reuse < prompt_ids.size()) {
        /* Fast zero-restore strict monotonic extension. */
        reused = max_reuse;
        ++st.prefix_hits;
        const std::vector<int32_t> tail(prompt_ids.begin() + static_cast<std::ptrdiff_t>(reused), prompt_ids.end());
        next_tok = run_prefill_exact(tail);
    } else if (!st.runner.cuda_error() && !st.cached_tokens.empty() && max_reuse > 0) {
        const auto* best = st.conv_ckpts.find_best_if(static_cast<int>(max_reuse), [&](int p) {
            return st.runner.can_rewind_kv_to(p);
        });
        if (best && st.runner.restore_conv_checkpoint(*best)) {
            reused = static_cast<size_t>(best->pos);
            ++st.prefix_hits;
            ++st.prefix_rewinds;
            st.conv_ckpts.truncate_after(best->pos);
            st.cached_tokens.resize(reused);
            const std::vector<int32_t> tail(prompt_ids.begin() + static_cast<std::ptrdiff_t>(reused), prompt_ids.end());
            next_tok = run_prefill_exact(tail);
        } else {
            st.runner.reset_state();
            st.conv_ckpts.clear();
            st.cached_tokens.clear();
            next_tok = run_prefill_exact(prompt_ids);
        }
    } else {
        st.runner.reset_state();
        st.conv_ckpts.clear();
        st.cached_tokens.clear();
        next_tok = run_prefill_exact(prompt_ids);
    }
    const auto t_prefill = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();

    if (!st.runner.state_dirty() && !st.runner.cuda_error() &&
        st.runner.position() == static_cast<int>(prompt_ids.size())) {
        st.cached_tokens = prompt_ids;
        ult::runtime::ConvCheckpoint pck;
        if (st.runner.capture_conv_checkpoint(pck)) {
            st.conv_ckpts.push_or_replace(std::move(pck));
        }
    } else {
        st.cached_tokens.clear();
        st.conv_ckpts.clear();
    }
    const int32_t eos = st.runner.config().eos_id;
    const int avail = std::max(0, st.max_ctx - 1 - st.runner.position());
    const int limit = std::min(max_tokens, avail);

    ult::runtime::Utf8StreamDecoder utf8;
    ult::runtime::Sampler sampler(scfg);
    std::string full_text;
    std::vector<int32_t> recent = prompt_ids;
    int completion_tokens = 0;

    const std::string req_id = "cmpl-" + std::to_string(st.requests);
    const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    auto emit_sse = [&](const std::string& delta, const char* finish_reason) -> bool {
        std::ostringstream oss;
        if (is_chat) {
            oss << "data: {\"id\":" << json_escape_string(req_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << now_s
                << ",\"model\":" << json_escape_string(st.model_id)
                << ",\"choices\":[{\"index\":0,\"delta\":{";
            if (!delta.empty()) oss << "\"content\":" << json_escape_string(delta);
            oss << "},\"finish_reason\":" << (finish_reason ? json_escape_string(finish_reason) : "null") << "}]}\n\n";
        } else {
            oss << "data: {\"id\":" << json_escape_string(req_id)
                << ",\"object\":\"text_completion\",\"created\":" << now_s
                << ",\"model\":" << json_escape_string(st.model_id)
                << ",\"choices\":[{\"index\":0,\"text\":" << json_escape_string(delta)
                << ",\"finish_reason\":" << (finish_reason ? json_escape_string(finish_reason) : "null") << "}]}\n\n";
        }
        const std::string msg = oss.str();
        return write_sse(msg.data(), msg.size());
    };

    bool client_ok = true;
    const char* finish_reason = "length";
    int32_t cur = next_tok;
    if (scfg.temperature > 0.0f || scfg.repeat_penalty != 1.0f) {
        const uint16_t* bf16_logits = nullptr;
        int vocab = 0;
        if (st.runner.get_logits_bf16_pinned(bf16_logits, vocab)) {
            cur = sampler.sample_bf16(bf16_logits, vocab, recent);
        }
    }
    const bool use_fast = can_use_fast_greedy_decode(scfg.temperature, scfg.repeat_penalty, req_mode);
    const char* active_mode_name = use_fast ? decode_mode_name(req_mode) : "sync";
    ult::runtime::PulseStats pstats{};
    const auto t_dec0 = std::chrono::steady_clock::now();
    if (use_fast) {
        if (limit > 0 && cur == eos) {
            finish_reason = "stop";
        } else if (limit > 0) {
            std::vector<int32_t> emitted_ids;
            emitted_ids.reserve(static_cast<size_t>(limit));
            auto on_tok = [&](int32_t tk) -> bool {
                const std::string piece = utf8.push(st.runner.decode_token_bytes(tk));
                full_text += piece;
                ++completion_tokens;
                if (stream && !piece.empty()) {
                    if (!emit_sse(piece, nullptr)) {
                        client_ok = false;
                        return false;
                    }
                }
                return true;
            };
            int32_t ret_tok = eos;
            bool eos_rec = false;
            if (req_mode == DecodeMode::Pulse) {
                ret_tok = st.runner.generate_spec_pulse(prompt_ids, cur, limit, emitted_ids, &pstats, on_tok);
            } else {
                ret_tok = st.runner.generate_greedy_async(cur, limit, emitted_ids, stream ? 4 : 16, on_tok,
                                                          nullptr, nullptr, &eos_rec);
                if (eos_rec) ++st.eos_recoveries;
            }
            finish_reason = resolve_finish_reason(completion_tokens, limit, ret_tok, eos);
            if (!st.runner.state_dirty() && !st.runner.cuda_error() && client_ok &&
                st.runner.position() == static_cast<int>(prompt_ids.size() + emitted_ids.size())) {
                st.cached_tokens = prompt_ids;
                st.cached_tokens.insert(st.cached_tokens.end(), emitted_ids.begin(), emitted_ids.end());
                ult::runtime::ConvCheckpoint cck;
                if (st.runner.capture_conv_checkpoint(cck)) {
                    st.conv_ckpts.push_or_replace(std::move(cck));
                }
            } else if (st.runner.state_dirty() || st.runner.cuda_error()) {
                st.cached_tokens.clear();
                st.conv_ckpts.clear();
            }
        }
    } else {
        for (int i = 0; i < limit; ++i) {
            if (cur == eos) { finish_reason = "stop"; break; }
            const std::string piece = utf8.push(st.runner.decode_token_bytes(cur));
            full_text += piece;
            ++completion_tokens;
            recent.push_back(cur);
            if (stream && !piece.empty()) {
                if (!emit_sse(piece, nullptr)) { client_ok = false; break; }
            }
            if (i + 1 >= limit) { finish_reason = "length"; break; }
            if (scfg.temperature > 0.0f || scfg.repeat_penalty != 1.0f) {
                const uint16_t* bf16_logits = nullptr;
                int vocab = 0;
                if (!st.runner.step_token_logits_bf16(cur, bf16_logits, vocab, true)) {
                    break;
                }
                if (!st.cached_tokens.empty()) st.cached_tokens.push_back(cur);
                cur = sampler.sample_bf16(bf16_logits, vocab, recent);
            } else {
                const int32_t step_in = cur;
                cur = st.runner.step_token(step_in, true);
                if (!st.cached_tokens.empty()) st.cached_tokens.push_back(step_in);
            }
        }
        if (!st.runner.state_dirty() && !st.runner.cuda_error() && client_ok &&
            !st.cached_tokens.empty() &&
            st.cached_tokens.size() == static_cast<size_t>(st.runner.position())) {
            ult::runtime::ConvCheckpoint cck;
            if (st.runner.capture_conv_checkpoint(cck)) {
                st.conv_ckpts.push_or_replace(std::move(cck));
            }
        } else if (st.runner.state_dirty() || st.runner.cuda_error() || !client_ok) {
            st.cached_tokens.clear();
            st.conv_ckpts.clear();
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double decode_tok_s = (decode_ms > 0.0 && completion_tokens > 0)
                                    ? (static_cast<double>(completion_tokens) * 1000.0 / decode_ms)
                                    : 0.0;
    const std::string tail_u = utf8.flush();
    full_text += tail_u;

    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();

    if (stream) {
        if (client_ok) {
            if (!tail_u.empty()) emit_sse(tail_u, nullptr);
            emit_sse("", finish_reason);
            static constexpr const char* kDone = "data: [DONE]\n\n";
            write_sse(kDone, std::strlen(kDone));
        }
        HttpResponse r; r.status = 200; r.streamed = true; return r;
    }

    std::ostringstream oss;
    auto write_timings = [&]() {
        oss << "\"timings\":{\"ttft_ms\":" << ttft_ms
            << ",\"decode_ms\":" << decode_ms
            << ",\"decode_tok_s\":" << decode_tok_s
            << ",\"decode_mode\":" << json_escape_string(active_mode_name);
        if (use_fast && req_mode == DecodeMode::Pulse) {
            oss << ",\"pulse_proposed\":" << pstats.draft_proposed
                << ",\"pulse_accepted\":" << pstats.draft_accepted;
        }
        oss << ",\"total_ms\":" << total_ms << "}}";
    };
    if (is_chat) {
        oss << "{\"id\":" << json_escape_string(req_id)
            << ",\"object\":\"chat.completion\",\"created\":" << now_s
            << ",\"model\":" << json_escape_string(st.model_id)
            << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
            << json_escape_string(full_text) << "},\"finish_reason\":" << json_escape_string(finish_reason) << "}],"
            << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
            << ",\"completion_tokens\":" << completion_tokens
            << ",\"total_tokens\":" << (prompt_ids.size() + completion_tokens)
            << ",\"prompt_tokens_reused\":" << reused << "},";
        write_timings();
    } else {
        oss << "{\"id\":" << json_escape_string(req_id)
            << ",\"object\":\"text_completion\",\"created\":" << now_s
            << ",\"model\":" << json_escape_string(st.model_id)
            << ",\"choices\":[{\"index\":0,\"text\":" << json_escape_string(full_text)
            << ",\"finish_reason\":" << json_escape_string(finish_reason) << "}],"
            << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
            << ",\"completion_tokens\":" << completion_tokens
            << ",\"total_tokens\":" << (prompt_ids.size() + completion_tokens)
            << ",\"prompt_tokens_reused\":" << reused << "},";
        write_timings();
    }
    HttpResponse r;
    r.status = 200;
    r.body = oss.str();
    return r;
}

} /* namespace ult::server */
