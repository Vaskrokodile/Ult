#include "ult/runtime/bpe_tokenizer.hpp"

#include <algorithm>
#include <unordered_map>

namespace ult::runtime {

namespace {

static int gpt2_char_to_byte(uint32_t cp) {
    if (cp >= 33 && cp <= 126) return static_cast<int>(cp);
    if (cp >= 161 && cp <= 172) return static_cast<int>(cp);
    if (cp >= 174 && cp <= 255) return static_cast<int>(cp);
    if (cp >= 256 && cp < 512) {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            if (!direct) {
                if (static_cast<uint32_t>(256 + n) == cp) return b;
                ++n;
            }
        }
    }
    return -1;
}

static std::string raw_bytes_from_gpt2(const std::string& tok) {
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const uint8_t c0 = static_cast<uint8_t>(tok[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if ((c0 & 0x80u) == 0) { cp = c0; len = 1; }
        else if ((c0 & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < tok.size()) {
            cp = ((c0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6)
                 | (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < tok.size()) {
            cp = ((c0 & 0x07u) << 18) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 12)
                 | ((static_cast<uint8_t>(tok[i + 2]) & 0x3Fu) << 6)
                 | (static_cast<uint8_t>(tok[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            out.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        const int b = gpt2_char_to_byte(cp);
        if (b >= 0) out.push_back(static_cast<char>(b));
        else out.append(tok, i, len);
        i += len;
    }
    return out;
}

static uint32_t decode_utf8_cp(const uint8_t* s, size_t pos, size_t end, size_t& out_len) {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) { out_len = 1; return b0; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < end) {
        out_len = 2;
        return ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | (s[pos + 1] & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < end) {
        out_len = 3;
        return ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
               ((static_cast<uint32_t>(s[pos + 1] & 0x3Fu)) << 6) |
               (s[pos + 2] & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < end) {
        out_len = 4;
        return ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
               ((static_cast<uint32_t>(s[pos + 1] & 0x3Fu)) << 12) |
               ((static_cast<uint32_t>(s[pos + 2] & 0x3Fu)) << 6) |
               (s[pos + 3] & 0x3Fu);
    }
    out_len = 1;
    return b0;
}

static bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

static bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

static bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu) || (cp >= 0x0370u && cp <= 0x03FFu) ||
        (cp >= 0x0400u && cp <= 0x052Fu) || (cp >= 0x0590u && cp <= 0x05FFu) ||
        (cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0900u && cp <= 0x097Fu) ||
        (cp >= 0x0E00u && cp <= 0x0E7Fu) || (cp >= 0x1100u && cp <= 0x11FFu) ||
        (cp >= 0x1E00u && cp <= 0x1EFFu) || (cp >= 0x3040u && cp <= 0x30FFu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
        return true;
    }
    return false;
}

static size_t match_contraction(const uint8_t* bytes, size_t pos, size_t end) {
    if (pos + 2 > end || bytes[pos] != '\'') return 0;
    const auto lower = [](uint8_t c) -> uint8_t {
        return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32) : c;
    };
    const uint8_t c1 = lower(bytes[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 3 <= end) {
        const uint8_t c2 = lower(bytes[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static uint64_t fnv1a_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x00000100000001B3ULL;
    }
    return (h == 0) ? 1ULL : h;
}

struct PieceCache {
    struct Slot { uint64_t h = 0; uint32_t src_off = 0, src_len = 0, tok_off = 0, tok_len = 0; };
    std::vector<Slot> slots;
    size_t mask = 0;

    explicit PieceCache(size_t est) {
        size_t cap = 512;
        while (cap < est && cap < 65536) cap <<= 1;
        slots.resize(cap);
        mask = cap - 1;
    }
    bool lookup(const uint8_t* src, const uint8_t* piece, size_t len, uint64_t h,
                size_t& out_off, size_t& out_len) const {
        size_t idx = static_cast<size_t>(h) & mask;
        for (int p = 0; p < 8; ++p) {
            const Slot& s = slots[idx];
            if (s.h == 0) return false;
            if (s.h == h && s.src_len == len && std::equal(piece, piece + len, src + s.src_off)) {
                out_off = s.tok_off;
                out_len = s.tok_len;
                return true;
            }
            idx = (idx + 1) & mask;
        }
        return false;
    }
    void insert(uint64_t h, uint32_t so, uint32_t sl, uint32_t to, uint32_t tl) {
        size_t idx = static_cast<size_t>(h) & mask;
        for (int p = 0; p < 8; ++p) {
            Slot& s = slots[idx];
            if (s.h == 0 || s.h == h) { s = {h, so, sl, to, tl}; return; }
            idx = (idx + 1) & mask;
        }
        slots[static_cast<size_t>(h) & mask] = {h, so, sl, to, tl};
    }
};

} /* namespace */

std::string Utf8StreamDecoder::push(const std::string& bytes) {
    pending_.append(bytes);
    size_t valid_end = 0;
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        size_t need = 1;
        if (b0 < 0x80u) {
            need = 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4;
        } else {
            /* Invalid lead/continuation byte (includes overlong C0/C1, F5..FF): flush immediately. */
            valid_end = i + 1;
            ++i;
            continue;
        }
        bool cont_ok = true;
        for (size_t k = 1; k < need && (i + k) < n; ++k) {
            if ((static_cast<uint8_t>(pending_[i + k]) & 0xC0u) != 0x80u) {
                cont_ok = false;
                break;
            }
        }
        if (!cont_ok) {
            /* Broken sequence: flush lead byte immediately so following ASCII isn't swallowed. */
            valid_end = i + 1;
            ++i;
            continue;
        }
        if (i + need > n) break;
        i += need;
        valid_end = i;
    }
    std::string out = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return out;
}

std::string Utf8StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

void BpeTokenizer::MergeTable::init(size_t n_merges) {
    size_t cap = 1024;
    const size_t target = (n_merges > (size_t(1) << 30)) ? (size_t(1) << 30) : (n_merges * 2);
    while (cap < target && cap < (size_t(1) << 31)) cap <<= 1;
    keys.assign(cap, kEmptyKey);
    vals.assign(cap, 0ULL);
    mask = cap - 1;
    uint32_t tz = 0;
    for (size_t x = cap; (x & 1u) == 0u; x >>= 1) ++tz;
    shift = 64u - tz;
}

void BpeTokenizer::MergeTable::insert(uint32_t left, uint32_t right, uint32_t rank, uint32_t merged) {
    const uint64_t k = (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
    const uint64_t v = (static_cast<uint64_t>(rank) << 32) | static_cast<uint64_t>(merged);
    size_t idx = static_cast<size_t>((k * 0x9E3779B97F4A7C15ULL) >> shift);
    for (;;) {
        const uint64_t cur = keys[idx];
        if (cur == kEmptyKey) { keys[idx] = k; vals[idx] = v; return; }
        if (cur == k) return;
        idx = (idx + 1) & mask;
    }
}

bool BpeTokenizer::MergeTable::get(uint32_t left, uint32_t right, uint32_t& out_rank, uint32_t& out_merged) const {
    if (keys.empty()) return false;
    const uint64_t k = (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
    size_t idx = static_cast<size_t>((k * 0x9E3779B97F4A7C15ULL) >> shift);
    for (;;) {
        const uint64_t cur = keys[idx];
        if (cur == k) {
            const uint64_t v = vals[idx];
            out_rank = static_cast<uint32_t>(v >> 32);
            out_merged = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
            return true;
        }
        if (cur == kEmptyKey) return false;
        idx = (idx + 1) & mask;
    }
}

bool BpeTokenizer::init_from_gguf(const GgufFile& gguf) {
    const auto& vocab  = gguf.vocab();
    const auto& merges = gguf.merges();
    const auto& ttypes = gguf.token_types();
    const auto& cfg    = gguf.config();
    if (vocab.empty()) return false;

    bos_id_          = cfg.bos_id;
    eos_id_          = cfg.eos_id;
    add_bos_default_ = cfg.add_bos_token;
    pre_type_        = cfg.tokenizer_pre;

    for (int i = 0; i < 256; ++i) byte_to_id_[i] = 0xFFFFFFFFu;
    for (int i = 0; i < 4; ++i) special_first_byte_[i] = 0;
    specials_.clear();
    tok_raw_.resize(vocab.size());
    tok_is_special_.assign(vocab.size(), 0);

    std::unordered_map<std::string, uint32_t> gpt2_to_id;
    gpt2_to_id.reserve(vocab.size() * 2);

    for (size_t i = 0; i < vocab.size(); ++i) {
        const std::string& gstr = vocab[i];
        const int32_t tt = (i < ttypes.size()) ? ttypes[i] : 1;
        /* In GGUF: token_type 3 = CONTROL/SPECIAL, 4 = USER_DEFINED. */
        const bool is_spec = (tt == 3 || tt == 4);
        tok_is_special_[i] = is_spec ? 1 : 0;

        if (is_spec && !gstr.empty()) {
            tok_raw_[i] = gstr;
            specials_.emplace_back(gstr, static_cast<int32_t>(i));
        } else {
            std::string raw = raw_bytes_from_gpt2(gstr);
            if (raw.size() == 1) {
                const uint8_t b = static_cast<uint8_t>(raw[0]);
                if (byte_to_id_[b] == 0xFFFFFFFFu) byte_to_id_[b] = static_cast<uint32_t>(i);
            }
            tok_raw_[i] = std::move(raw);
            gpt2_to_id.emplace(gstr, static_cast<uint32_t>(i));
        }
    }

    /* Sort specials longest-first so prefix specials never shadow longer ones. */
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (const auto& sp : specials_) {
        if (!sp.first.empty()) {
            const uint8_t b0 = static_cast<uint8_t>(sp.first[0]);
            special_first_byte_[b0 >> 6] |= (1ULL << (b0 & 63));
        }
    }

    /* Build fast integer-ID merge table directly from GGUF `tokenizer.ggml.merges` ("left right"). */
    merges_.init(merges.size());
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string& m = merges[rank];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
        const std::string l_str = m.substr(0, sp);
        const std::string r_str = m.substr(sp + 1);
        auto it_l = gpt2_to_id.find(l_str);
        auto it_r = gpt2_to_id.find(r_str);
        auto it_m = gpt2_to_id.find(l_str + r_str);
        if (it_l != gpt2_to_id.end() && it_r != gpt2_to_id.end() && it_m != gpt2_to_id.end()) {
            merges_.insert(it_l->second, it_r->second, static_cast<uint32_t>(rank), it_m->second);
        }
    }

    ready_ = true;
    return true;
}

bool BpeTokenizer::match_special(const uint8_t* data, size_t n, size_t pos, size_t& out_len, int32_t& out_id) const {
    const uint8_t b0 = data[pos];
    if ((special_first_byte_[b0 >> 6] & (1ULL << (b0 & 63))) == 0) return false;
    const size_t rem = n - pos;
    for (const auto& sp : specials_) {
        const size_t sl = sp.first.size();
        if (rem >= sl && std::equal(sp.first.data(), sp.first.data() + sl, reinterpret_cast<const char*>(data + pos))) {
            out_len = sl;
            out_id = sp.second;
            return true;
        }
    }
    return false;
}

/* Zero-regex UTF-8 pre-tokenizer matching GPT-4 / LFM2 / LFM3 / Qwen4 regex:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
size_t BpeTokenizer::next_pretoken_end(const uint8_t* bytes, size_t pos, size_t end) const {
    const bool is_qwen4 = (pre_type_ == "qwen4");
    size_t len0 = 0;
    uint32_t cp0 = decode_utf8_cp(bytes, pos, end, len0);

    /* 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd) */
    const size_t clen = match_contraction(bytes, pos, end);
    if (clen > 0) return pos + clen;

    /* 2. Digits: Qwen4 splits 1 digit at a time; GPT-4/LFM2 allows 1..3 digits. */
    if (is_ascii_digit(cp0)) {
        if (is_qwen4) return pos + 1;
        size_t p = pos + 1;
        int cnt = 1;
        while (p < end && cnt < 3 && is_ascii_digit(bytes[p])) { ++p; ++cnt; }
        return p;
    }

    /* 3. Letter run (with optional leading single non-newline non-alnum char). */
    if (is_unicode_letter(cp0)) {
        size_t p = pos + len0;
        while (p < end) {
            size_t cl = 0;
            const uint32_t cp = decode_utf8_cp(bytes, p, end, cl);
            if (!is_unicode_letter(cp)) break;
            p += cl;
        }
        return p;
    }

    if (cp0 != '\r' && cp0 != '\n' && pos + len0 < end) {
        size_t len1 = 0;
        const uint32_t cp1 = decode_utf8_cp(bytes, pos + len0, end, len1);
        if (is_unicode_letter(cp1)) {
            if (!is_qwen4 || cp0 == ' ') {
                size_t p = pos + len0 + len1;
                while (p < end) {
                    size_t cl = 0;
                    const uint32_t cp = decode_utf8_cp(bytes, p, end, cl);
                    if (!is_unicode_letter(cp)) break;
                    p += cl;
                }
                return p;
            }
        }
        if (is_qwen4 && cp0 == ' ' && is_ascii_digit(cp1)) {
            return pos + len0 + len1;
        }
    }

    /* 4. Whitespace / newlines (wait: single ' ' + punct/symbol falls through to rule 5!) */
    if (is_unicode_ws(cp0)) {
        if (cp0 == ' ' && pos + len0 < end) {
            size_t len1 = 0;
            const uint32_t cp1 = decode_utf8_cp(bytes, pos + len0, end, len1);
            if (!is_unicode_ws(cp1) && !is_unicode_letter(cp1) && !is_ascii_digit(cp1)) {
                /* Fall through to rule 5: ` ?[^\s\p{L}\p{N}]+[\r\n]*` */
                size_t p = pos + len0;
                while (p < end) {
                    size_t cl = 0;
                    const uint32_t cp = decode_utf8_cp(bytes, p, end, cl);
                    if (is_unicode_ws(cp) || is_unicode_letter(cp) || is_ascii_digit(cp)) break;
                    p += cl;
                }
                while (p < end && (bytes[p] == '\r' || bytes[p] == '\n')) ++p;
                return p;
            }
        }
        size_t p = pos;
        size_t last_nl_end = 0;
        while (p < end) {
            size_t cl = 0;
            const uint32_t cp = decode_utf8_cp(bytes, p, end, cl);
            if (!is_unicode_ws(cp)) break;
            p += cl;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end > 0) return last_nl_end;
        /* \s+(?!\S) — leave last whitespace char attached to following non-ws token if any. */
        if (p < end && p > pos + len0) {
            size_t back = p;
            while (back > pos + len0 && (bytes[back - 1] & 0xC0u) == 0x80u) --back;
            if (back > pos) --back;
            while (back > pos && (bytes[back] & 0xC0u) == 0x80u) --back;
            if (back > pos) return back;
        }
        return p;
    }

    /* 5. Optional leading space + punctuation/symbol run + trailing [\r\n]* */
    size_t p = pos;
    if (cp0 == ' ' && pos + len0 < end) {
        size_t len1 = 0;
        const uint32_t cp1 = decode_utf8_cp(bytes, pos + len0, end, len1);
        if (!is_unicode_ws(cp1) && !is_unicode_letter(cp1) && !is_ascii_digit(cp1)) {
            p = pos + len0;
        }
    }
    while (p < end) {
        size_t cl = 0;
        const uint32_t cp = decode_utf8_cp(bytes, p, end, cl);
        if (is_unicode_ws(cp) || is_unicode_letter(cp) || is_ascii_digit(cp)) break;
        p += cl;
    }
    while (p < end && (bytes[p] == '\r' || bytes[p] == '\n')) ++p;
    return (p > pos) ? p : (pos + len0);
}

void BpeTokenizer::bpe_piece_into(const uint8_t* piece, size_t len,
                                  std::vector<uint32_t>& scratch, std::vector<int32_t>& out) const {
    scratch.clear();
    for (size_t i = 0; i < len; ++i) {
        const uint32_t tid = byte_to_id_[piece[i]];
        if (tid != 0xFFFFFFFFu) scratch.push_back(tid);
    }
    size_t n = scratch.size();
    if (n <= 1) {
        for (uint32_t t : scratch) out.push_back(static_cast<int32_t>(t));
        return;
    }
    while (n > 1) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint32_t best_l = 0, best_r = 0, best_m = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t rk = 0, mg = 0;
            if (merges_.get(scratch[i], scratch[i + 1], rk, mg) && rk < best_rank) {
                best_rank = rk;
                best_l = scratch[i];
                best_r = scratch[i + 1];
                best_m = mg;
            }
        }
        if (best_rank == 0xFFFFFFFFu) break;
        size_t w = 0;
        size_t i = 0;
        while (i < n) {
            if (i + 1 < n && scratch[i] == best_l && scratch[i + 1] == best_r) {
                scratch[w++] = best_m;
                i += 2;
            } else {
                scratch[w++] = scratch[i++];
            }
        }
        n = w;
    }
    for (size_t i = 0; i < n; ++i) out.push_back(static_cast<int32_t>(scratch[i]));
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (!ready_) return out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    out.reserve(out.size() + std::max<size_t>(16, n / 3));

    std::vector<uint32_t> scratch;
    scratch.reserve(64);
    PieceCache cache(n / 4);

    size_t pos = 0;
    while (pos < n) {
        if (parse_special) {
            size_t slen = 0;
            int32_t sid = 0;
            if (match_special(bytes, n, pos, slen, sid)) {
                out.push_back(sid);
                pos += slen;
                continue;
            }
        }
        size_t chunk_end = pos + 1;
        if (parse_special) {
            while (chunk_end < n) {
                size_t slen = 0;
                int32_t sid = 0;
                if ((bytes[chunk_end] & 0xC0u) != 0x80u && match_special(bytes, n, chunk_end, slen, sid)) break;
                ++chunk_end;
            }
        } else {
            chunk_end = n;
        }

        size_t p = pos;
        while (p < chunk_end) {
            const size_t end = next_pretoken_end(bytes, p, chunk_end);
            const size_t plen = end - p;
            const uint64_t h = fnv1a_bytes(bytes + p, plen);
            size_t to = 0, tl = 0;
            if (cache.lookup(bytes, bytes + p, plen, h, to, tl)) {
                for (size_t k = 0; k < tl; ++k) out.push_back(out[to + k]);
            } else {
                const uint32_t tok_off = static_cast<uint32_t>(out.size());
                bpe_piece_into(bytes + p, plen, scratch, out);
                const uint32_t tok_len = static_cast<uint32_t>(out.size()) - tok_off;
                cache.insert(h, static_cast<uint32_t>(p), static_cast<uint32_t>(plen), tok_off, tok_len);
            }
            p = end;
        }
        pos = chunk_end;
    }
    return out;
}

std::string BpeTokenizer::decode_token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= tok_raw_.size()) return "";
    return tok_raw_[static_cast<size_t>(id)];
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= tok_raw_.size()) continue;
        if (skip_special && tok_is_special_[static_cast<size_t>(id)]) continue;
        out.append(tok_raw_[static_cast<size_t>(id)]);
    }
    return out;
}

std::string BpeTokenizer::format_chatml(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt
) const {
    std::string out;
    for (const auto& m : messages) {
        out += "<|im_start|>";
        out += m.first;
        out += "\n";
        out += m.second;
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) out += "<|im_start|>assistant\n";
    return out;
}

} /* namespace ult::runtime */
