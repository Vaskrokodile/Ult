#ifndef ULT_RUNTIME_SUFFIX_TRIE_HPP
#define ULT_RUNTIME_SUFFIX_TRIE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ult::runtime {

/* Zero-alloc-per-step open-addressing FNV-1a n-gram suffix matcher (n = 8..2)
 * for lossless M=4 speculative decoding. Always verifies exact token slice match. */
class SuffixTrieMatcher {
public:
    static constexpr size_t kTableCap  = 16384; /* power of 2 */
    static constexpr int    kMaxN      = 8;
    static constexpr int    kMinN      = 2;

    SuffixTrieMatcher();

    void reset();
    /* Records one committed token at index `history.size() - 1` (call after appending to history). */
    void index_last(const std::vector<int32_t>& history);
    void index_all(const std::vector<int32_t>& history);

    /* Proposes up to `max_draft` (<= 3) draft continuation tokens following `history.back()`.
     * Returns number of draft tokens written to `out_draft` (0 on miss). */
    int propose(const std::vector<int32_t>& history, int max_draft, int32_t* out_draft) const;

private:
    struct Entry {
        uint64_t hash = 0;
        uint32_t end_pos = 0;  /* Most recent 1-based end index (0 = empty) */
        uint32_t prev_end = 0; /* Previous 1-based end index (used when end_pos == history.size()) */
        uint8_t  n = 0;
    };
    static uint64_t hash_ngram(const int32_t* ptr, int n);
    void insert_ngram(const int32_t* ptr, int n, uint32_t end_pos);

    std::vector<Entry> table_;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_SUFFIX_TRIE_HPP */
