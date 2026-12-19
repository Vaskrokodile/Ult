#include "ult/server/json_lite.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ult::server {

namespace {

constexpr int kMaxJsonDepth = 32;

class Parser {
public:
    explicit Parser(const std::string& t) : s_(t) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) { err = "trailing characters after JSON value"; return false; }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp < 0x80u) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) { err = "unescaped control character in string"; return false; }
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape"; return false; }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "invalid \\u escape"; return false; }
                        if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "unpaired low UTF-16 surrogate";
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                err = "unpaired high UTF-16 surrogate";
                                return false;
                            }
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) { err = "invalid surrogate pair"; return false; }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: err = "invalid escape character"; return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(double& out, std::string& err) {
        size_t p = pos_;
        if (p < s_.size() && s_[p] == '-') ++p;
        if (p >= s_.size()) { err = "invalid number"; return false; }
        if (s_[p] == '0') {
            ++p;
        } else if (s_[p] >= '1' && s_[p] <= '9') {
            while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') ++p;
        } else {
            err = "invalid number"; return false;
        }
        if (p < s_.size() && s_[p] == '.') {
            ++p;
            if (p >= s_.size() || s_[p] < '0' || s_[p] > '9') { err = "invalid fraction"; return false; }
            while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') ++p;
        }
        if (p < s_.size() && (s_[p] == 'e' || s_[p] == 'E')) {
            ++p;
            if (p < s_.size() && (s_[p] == '+' || s_[p] == '-')) ++p;
            if (p >= s_.size() || s_[p] < '0' || s_[p] > '9') { err = "invalid exponent"; return false; }
            while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') ++p;
        }
        const std::string tok = s_.substr(pos_, p - pos_);
        char* end = nullptr;
        out = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size() || !std::isfinite(out)) {
            err = "non-finite or malformed JSON number";
            return false;
        }
        pos_ = p;
        return true;
    }

    bool parse_val(JsonVal& out, int depth, std::string& err) {
        if (depth > kMaxJsonDepth) { err = "JSON nesting depth exceeded"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected EOF"; return false; }
        const char c = s_[pos_];
        if (c == '{') {
            ++pos_;
            out.kind = JsonVal::Kind::Object;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':'"; return false; }
                ++pos_;
                JsonVal v;
                if (!parse_val(v, depth + 1, err)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                err = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            out.kind = JsonVal::Kind::Array;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                JsonVal v;
                if (!parse_val(v, depth + 1, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                err = "expected ',' or ']'";
                return false;
            }
        }
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.s, err);
        }
        if (s_.compare(pos_, 4, "true") == 0)  { pos_ += 4; out.kind = JsonVal::Kind::Bool; out.b = true; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.kind = JsonVal::Kind::Bool; out.b = false; return true; }
        if (s_.compare(pos_, 4, "null") == 0)  { pos_ += 4; out.kind = JsonVal::Kind::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.kind = JsonVal::Kind::Number;
            return parse_number(out.n, err);
        }
        err = "unexpected character in JSON";
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

} /* namespace */

bool json_parse(const std::string& text, JsonVal& out, std::string& err) {
    Parser p(text);
    return p.parse(out, err);
}

std::string json_escape_string(const std::string& s) {
    std::string out;
    /* Worst-case expansion is 6 bytes/char (\u00xx) + 2 quotes; reserve 2x for common ASCII fast path. */
    out.reserve(s.size() * 2 + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

} /* namespace ult::server */
