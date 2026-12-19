#ifndef ULT_RUNTIME_BPE_TOKENIZER_HPP
#define ULT_RUNTIME_BPE_TOKENIZER_HPP

#include "ult/runtime/gguf_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ult::runtime {

/* Incremental UTF-8 stream decoder: buffers incomplete 2/3/4-byte sequences across tokens. */
class Utf8StreamDecoder {
public:
    std::string push(const std::string& bytes);
    std::string flush();
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

/* Pure C++20 zero-regex Byte-Level BPE Tokenizer loaded directly from mmap'd GGUF.
 * Supports:
 *   - Open-addressing Fibonacci-hash integer-ID merge table
 *   - 256-bit first-byte bitmap longest-first special-token splitter (token_type == 3)
 *   - Pre-tokenizers matching `lfm2` / `lfm3` and `qwen4`
 *   - Per-call zero-alloc LocalPieceCache
 *   - Built-in ChatML chat formatter
 */
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool init_from_gguf(const GgufFile& gguf);
    bool ready() const { return ready_; }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool parse_special = true) const;
    std::string          decode_token_bytes(int32_t id) const;
    std::string          decode(const std::vector<int32_t>& ids, bool skip_special = false) const;

    /* Formats [{role, content}, ...] using ChatML (<|im_start|>role\ncontent<|im_end|>\n). */
    std::string format_chatml(
        const std::vector<std::pair<std::string, std::string>>& messages,
        bool add_generation_prompt = true
    ) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    bool    add_bos_default() const { return add_bos_default_; }
    const std::string& pre_type() const { return pre_type_; }

private:
    struct MergeTable {
        static constexpr uint64_t kEmptyKey = ~0ULL;
        std::vector<uint64_t> keys;
        std::vector<uint64_t> vals;
        size_t   mask  = 0;
        uint32_t shift = 0;

        void init(size_t n_merges);
        void insert(uint32_t left, uint32_t right, uint32_t rank, uint32_t merged);
        bool get(uint32_t left, uint32_t right, uint32_t& out_rank, uint32_t& out_merged) const;
    };

    bool match_special(const uint8_t* data, size_t n, size_t pos, size_t& out_len, int32_t& out_id) const;
    void bpe_piece_into(const uint8_t* piece, size_t len, std::vector<uint32_t>& scratch, std::vector<int32_t>& out) const;
    size_t next_pretoken_end(const uint8_t* bytes, size_t pos, size_t end) const;

    bool ready_ = false;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 7;
    bool add_bos_default_ = true;
    std::string pre_type_;

    uint32_t byte_to_id_[256] = {};
    std::vector<std::string> tok_raw_;
    std::vector<uint8_t>     tok_is_special_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    uint64_t special_first_byte_[4] = {};
    MergeTable merges_;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_BPE_TOKENIZER_HPP */
