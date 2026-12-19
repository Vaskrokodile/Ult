#include "gguf_loader.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace ult::runtime {

namespace {

class BufReader {
public:
    BufReader(const uint8_t* base, size_t size) : base_(base), size_(size) {}

    bool read_bytes(void* dst, size_t n) {
        if (n > size_ - pos_) return false;
        if (n > 0) std::memcpy(dst, base_ + pos_, n);
        pos_ += n;
        return true;
    }

    template <typename T>
    bool read(T& out) { return read_bytes(&out, sizeof(T)); }

    bool skip(size_t n) {
        if (n > size_ - pos_) return false;
        pos_ += n;
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size_ - pos_ || len > (64ull << 20)) return false;
        out.assign(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }

    size_t pos() const { return pos_; }

private:
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t pos_  = 0;
};

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (a == 0) return v;
    const uint64_t rem = v % a;
    return rem == 0 ? v : (v + (a - rem));
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int gpt2_char_to_byte(uint32_t cp) {
    /* Standard GPT-2 byte-to-unicode mapping inverse. */
    if (cp >= 33 && cp <= 126) return static_cast<int>(cp);
    if (cp >= 161 && cp <= 172) return static_cast<int>(cp);
    if (cp >= 174 && cp <= 255) return static_cast<int>(cp);
    if (cp >= 256 && cp < 256 + 256) {
        /* Reconstruct exact shifted range [0..32, 127..160, 173] */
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

static std::string utf8_from_gpt2(const std::string& tok) {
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

static std::string gpt2_from_utf8(const std::string& raw) {
    static std::string table[256];
    static bool ready = false;
    if (!ready) {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const uint32_t cp = direct ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            if (cp < 0x80u) {
                table[b].push_back(static_cast<char>(cp));
            } else {
                table[b].push_back(static_cast<char>(0xC0u | (cp >> 6)));
                table[b].push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        }
        ready = true;
    }
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += table[c];
    return out;
}

} /* namespace */

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    if (base_) {
        UnmapViewOfFile(base_);
        base_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ && file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    file_size_ = 0;
    tensors_.clear();
    vocab_.clear();
    merges_.clear();
    token_types_.clear();
    cfg_ = LfmConfig{};
}

size_t GgufFile::compute_tensor_bytes(GgmlType type, const std::vector<int64_t>& dims, bool* ok) {
    if (ok) *ok = false;
    if (dims.empty()) return 0;
    uint64_t ne = 1;
    for (int64_t d : dims) {
        if (d <= 0) return 0;
        const uint64_t ud = static_cast<uint64_t>(d);
        if (ne > (std::numeric_limits<uint64_t>::max)() / ud) return 0;
        ne *= ud;
    }
    uint64_t bytes = 0;
    const uint64_t u64_max = (std::numeric_limits<uint64_t>::max)();
    switch (type) {
        case GgmlType::F32:
            if (ne > u64_max / 4ull) return 0;
            bytes = ne * 4ull;
            break;
        case GgmlType::F16:
            if (ne > u64_max / 2ull) return 0;
            bytes = ne * 2ull;
            break;
        case GgmlType::Q4_K:
            if (ne % 256ull != 0 || (ne / 256ull) > u64_max / 144ull) return 0;
            bytes = (ne / 256ull) * 144ull;
            break;
        case GgmlType::Q5_K:
            if (ne % 256ull != 0 || (ne / 256ull) > u64_max / 176ull) return 0;
            bytes = (ne / 256ull) * 176ull;
            break;
        case GgmlType::Q6_K:
            if (ne % 256ull != 0 || (ne / 256ull) > u64_max / 210ull) return 0;
            bytes = (ne / 256ull) * 210ull;
            break;
        default: return 0;
    }
    if (bytes > (std::numeric_limits<size_t>::max)()) return 0;
    if (ok) *ok = true;
    return static_cast<size_t>(bytes);
}

bool GgufFile::open(const std::string& path) {
    close();
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[GgufFile] Cannot open: %s\n", path.c_str());
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 24) {
        CloseHandle(fh);
        return false;
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return false;
    }
    const void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return false;
    }
    file_handle_ = fh;
    map_handle_  = mh;
    base_        = static_cast<const uint8_t*>(view);
    file_size_   = static_cast<size_t>(fsz.QuadPart);

    BufReader r(base_, file_size_);
    char magic[4] = {};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "[GgufFile] Invalid magic\n");
        close();
        return false;
    }
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(ver) || !r.read(n_tensors) || !r.read(n_kv) || (ver != 2u && ver != 3u)) {
        std::fprintf(stderr, "[GgufFile] Unsupported version=%u\n", ver);
        close();
        return false;
    }

    uint64_t alignment = 32;
    auto skip_val = [&](auto& self, uint32_t t, int depth) -> bool {
        if (depth > 16) return false;
        if (t == 8u) { std::string s; return r.read_str(s); }
        if (t == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt)) return false;
            const size_t ss = gguf_scalar_size(et);
            if (ss > 0) {
                if (cnt > (file_size_ / ss)) return false;
                return r.skip(static_cast<size_t>(cnt) * ss);
            }
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!self(self, et, depth + 1)) return false;
            }
            return true;
        }
        const size_t ss = gguf_scalar_size(t);
        if (ss == 0) return false;
        return r.skip(ss);
    };

    auto match_arch_suffix = [&](const std::string& k, const char* suffix) -> bool {
        const size_t slen = std::strlen(suffix);
        if (!cfg_.arch.empty()) {
            const std::string exact = cfg_.arch + suffix;
            return k == exact;
        }
        return k.size() >= slen && k.compare(k.size() - slen, slen, suffix) == 0;
    };

    auto read_u32_checked = [&](int& out) -> bool {
        uint32_t v = 0;
        if (!r.read(v) || v > static_cast<uint32_t>((std::numeric_limits<int>::max)())) return false;
        out = static_cast<int>(v);
        return true;
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(key) || !r.read(vt)) { close(); return false; }

        if (key == "general.architecture" && vt == 8u) {
            if (!r.read_str(cfg_.arch)) { close(); return false; }
        } else if (key == "general.alignment" && vt == 4u) {
            uint32_t a = 32;
            if (!r.read(a)) { close(); return false; }
            alignment = (a > 0) ? a : 32;
        } else if (key == "tokenizer.ggml.tokens" && vt == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || et != 8u || cnt > 2000000ull) { close(); return false; }
            vocab_.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                if (!r.read_str(vocab_[static_cast<size_t>(j)])) { close(); return false; }
            }
        } else if (key == "tokenizer.ggml.merges" && vt == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || et != 8u || cnt > 4000000ull) { close(); return false; }
            merges_.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                if (!r.read_str(merges_[static_cast<size_t>(j)])) { close(); return false; }
            }
        } else if (key == "tokenizer.ggml.token_type" && vt == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || (et != 4u && et != 5u) || cnt > 2000000ull) { close(); return false; }
            token_types_.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                int32_t tv = 0;
                if (!r.read(tv)) { close(); return false; }
                token_types_[static_cast<size_t>(j)] = tv;
            }
        } else if (key == "tokenizer.ggml.pre" && vt == 8u) {
            if (!r.read_str(cfg_.tokenizer_pre)) { close(); return false; }
        } else if (key == "tokenizer.chat_template" && vt == 8u) {
            if (!r.read_str(cfg_.chat_template)) { close(); return false; }
        } else if (key == "tokenizer.ggml.add_bos_token" && vt == 7u) {
            uint8_t b = 0;
            if (!r.read(b)) { close(); return false; }
            cfg_.add_bos_token = (b != 0);
        } else if (key == "tokenizer.ggml.add_eos_token" && vt == 7u) {
            uint8_t b = 0;
            if (!r.read(b)) { close(); return false; }
            cfg_.add_eos_token = (b != 0);
        } else if (key == "tokenizer.ggml.bos_token_id" && vt == 4u) {
            if (!read_u32_checked(cfg_.bos_id)) { close(); return false; }
        } else if (key == "tokenizer.ggml.eos_token_id" && vt == 4u) {
            if (!read_u32_checked(cfg_.eos_id)) { close(); return false; }
        } else if (match_arch_suffix(key, ".block_count") && vt == 4u) {
            if (!read_u32_checked(cfg_.n_layers)) { close(); return false; }
        } else if (match_arch_suffix(key, ".embedding_length") && vt == 4u) {
            if (!read_u32_checked(cfg_.n_embd)) { close(); return false; }
        } else if (match_arch_suffix(key, ".feed_forward_length") && vt == 4u) {
            if (!read_u32_checked(cfg_.n_ff)) { close(); return false; }
        } else if (match_arch_suffix(key, ".attention.sliding_window_pattern") && vt == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || et != 7u || cnt > 256ull) { close(); return false; }
            cfg_.is_swa.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                uint8_t b = 0;
                if (!r.read(b)) { close(); return false; }
                cfg_.is_swa[static_cast<size_t>(j)] = (b != 0);
            }
        } else if (match_arch_suffix(key, ".attention.sliding_window") && vt == 4u) {
            if (!read_u32_checked(cfg_.sliding_window)) { close(); return false; }
        } else if (match_arch_suffix(key, ".attention.head_count_kv") && vt == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || (et != 4u && et != 5u) || cnt > 256ull) { close(); return false; }
            cfg_.n_head_kv.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                if (et == 4u) {
                    int iv = 0;
                    if (!read_u32_checked(iv)) { close(); return false; }
                    cfg_.n_head_kv[static_cast<size_t>(j)] = iv;
                } else {
                    int32_t v = 0;
                    if (!r.read(v) || v < 0) { close(); return false; }
                    cfg_.n_head_kv[static_cast<size_t>(j)] = v;
                }
            }
        } else if (match_arch_suffix(key, ".attention.head_count_kv") && vt == 4u) {
            int iv = 0;
            if (!read_u32_checked(iv)) { close(); return false; }
            cfg_.n_head_kv.assign(1, iv);
        } else if (match_arch_suffix(key, ".attention.head_count") && vt == 4u) {
            if (!read_u32_checked(cfg_.n_head)) { close(); return false; }
        } else if (match_arch_suffix(key, ".shortconv.l_cache") && vt == 4u) {
            if (!read_u32_checked(cfg_.conv_l_cache)) { close(); return false; }
        } else if (match_arch_suffix(key, ".rope.freq_base_swa") && vt == 6u) {
            if (!r.read(cfg_.rope_freq_base_swa)) { close(); return false; }
        } else if (match_arch_suffix(key, ".rope.freq_base") && vt == 6u) {
            if (!r.read(cfg_.rope_freq_base)) { close(); return false; }
        } else if (match_arch_suffix(key, ".layer_norm_rms_epsilon") && vt == 6u) {
            if (!r.read(cfg_.rms_eps)) { close(); return false; }
        } else if (match_arch_suffix(key, ".vocab_size") && vt == 4u) {
            if (!read_u32_checked(cfg_.vocab_size)) { close(); return false; }
        } else {
            if (!skip_val(skip_val, vt, 0)) { close(); return false; }
        }
    }

    if (cfg_.vocab_size == 0 && !vocab_.empty()) {
        cfg_.vocab_size = static_cast<int>(vocab_.size());
    }
    if (cfg_.n_head > 0 && cfg_.n_embd > 0) {
        if ((cfg_.n_embd % cfg_.n_head) != 0) {
            std::fprintf(stderr, "[GgufFile] n_embd (%d) not divisible by n_head (%d)\n", cfg_.n_embd, cfg_.n_head);
            close();
            return false;
        }
        cfg_.head_dim = cfg_.n_embd / cfg_.n_head;
    }
    if (cfg_.n_head_kv.size() == 1 && cfg_.n_layers > 1 && cfg_.n_layers <= 256) {
        cfg_.n_head_kv.assign(static_cast<size_t>(cfg_.n_layers), cfg_.n_head_kv[0]);
    }
    cfg_.has_post_norms = (cfg_.arch == "lfm3");

    if (n_tensors > static_cast<uint64_t>(file_size_ / 24u)) {
        std::fprintf(stderr, "[GgufFile] Unreasonable n_tensors=%llu for file_size=%zu\n",
                     static_cast<unsigned long long>(n_tensors), file_size_);
        close();
        return false;
    }
    std::vector<GgufTensor> parsed;
    parsed.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0, raw_type = 0;
        if (!r.read_str(t.name) || !r.read(nd) || nd > 8u) { close(); return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dv = 0;
            if (!r.read(dv)) { close(); return false; }
            t.dims[d] = static_cast<int64_t>(dv);
        }
        if (!r.read(raw_type) || !r.read(t.rel_offset)) { close(); return false; }
        t.type = static_cast<GgmlType>(raw_type);
        bool ok_sz = false;
        t.byte_size = compute_tensor_bytes(t.type, t.dims, &ok_sz);
        if (!ok_sz) {
            std::fprintf(stderr, "[GgufFile] Unsupported/invalid tensor %s type=%u\n",
                         t.name.c_str(), raw_type);
            close();
            return false;
        }
        parsed.push_back(std::move(t));
    }

    const uint64_t data_base = align_up_u64(static_cast<uint64_t>(r.pos()), alignment);
    if (data_base > file_size_) { close(); return false; }

    for (auto& t : parsed) {
        /* Overflow-safe span verification matching Formal/CubinAbiAndBounds.lean (gguf_span_safe). */
        if (t.rel_offset > file_size_ - data_base ||
            t.byte_size > (file_size_ - data_base - t.rel_offset)) {
            std::fprintf(stderr, "[GgufFile] Out-of-bounds tensor %s\n", t.name.c_str());
            close();
            return false;
        }
        t.data = base_ + data_base + t.rel_offset;
        tensors_[t.name] = std::move(t);
    }
    return true;
}

const GgufTensor* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

std::vector<int32_t> GgufFile::encode_prompt(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos) ids.push_back(cfg_.bos_id);
    if (text.empty() || vocab_.empty()) return ids;

    /* Build lookup map lazily once per call (prompt encoding is tiny, not hot path). */
    std::unordered_map<std::string, int32_t> tok2id;
    tok2id.reserve(vocab_.size());
    size_t max_len = 1;
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (!vocab_[i].empty()) {
            tok2id.emplace(vocab_[i], static_cast<int32_t>(i));
            if (vocab_[i].size() <= 32 && vocab_[i].size() > max_len) max_len = vocab_[i].size();
        }
    }

    const std::string g = gpt2_from_utf8(text);
    size_t pos = 0;
    while (pos < g.size()) {
        size_t best_len = 0;
        int32_t best_id = -1;
        const size_t lim = (std::min)(max_len, g.size() - pos);
        for (size_t len = lim; len >= 1; --len) {
            auto it = tok2id.find(g.substr(pos, len));
            if (it != tok2id.end()) {
                best_len = len;
                best_id = it->second;
                break;
            }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            pos += best_len;
        } else {
            ++pos;
        }
    }
    return ids;
}

std::string GgufFile::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
    return utf8_from_gpt2(vocab_[static_cast<size_t>(id)]);
}

} /* namespace ult::runtime */
