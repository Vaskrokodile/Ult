#include "ult/runtime/suffix_trie.hpp"

#include <algorithm>

namespace ult::runtime {

SuffixTrieMatcher::SuffixTrieMatcher() : table_(kTableCap) {}

void SuffixTrieMatcher::reset() {
    std::fill(table_.begin(), table_.end(), Entry{});
}

uint64_t SuffixTrieMatcher::hash_ngram(const int32_t* ptr, int n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h *= 0x00000100000001B3ULL;
    }
    return (h == 0) ? 1ULL : h;
}

void SuffixTrieMatcher::insert_ngram(const int32_t* ptr, int n, uint32_t end_pos) {
    const uint64_t h = hash_ngram(ptr, n);
    const size_t mask = kTableCap - 1;
    size_t idx = static_cast<size_t>(h) & mask;
    for (int p = 0; p < 4; ++p) {
        Entry& e = table_[idx];
        if (e.end_pos == 0 || (e.hash == h && e.n == static_cast<uint8_t>(n))) {
            if (e.hash == h && e.n == static_cast<uint8_t>(n) && e.end_pos != end_pos) {
                e.prev_end = e.end_pos;
            } else if (e.end_pos == 0) {
                e.prev_end = 0;
            }
            e.hash = h;
            e.end_pos = end_pos;
            e.n = static_cast<uint8_t>(n);
            return;
        }
        idx = (idx + 1) & mask;
    }
    /* Direct-mapped overwrite keeps table hot with most recent matches. */
    Entry& e = table_[static_cast<size_t>(h) & mask];
    e.prev_end = (e.hash == h && e.n == static_cast<uint8_t>(n) && e.end_pos != end_pos) ? e.end_pos : 0;
    e.hash = h;
    e.end_pos = end_pos;
    e.n = static_cast<uint8_t>(n);
}

void SuffixTrieMatcher::index_last(const std::vector<int32_t>& history) {
    const size_t sz = history.size();
    if (sz < static_cast<size_t>(kMinN)) return;
    const int max_n = static_cast<int>(std::min<size_t>(sz, static_cast<size_t>(kMaxN)));
    for (int n = kMinN; n <= max_n; ++n) {
        insert_ngram(history.data() + (sz - static_cast<size_t>(n)), n, static_cast<uint32_t>(sz));
    }
}

void SuffixTrieMatcher::index_all(const std::vector<int32_t>& history) {
    const size_t sz = history.size();
    if (sz < static_cast<size_t>(kMinN)) return;
    for (size_t end = static_cast<size_t>(kMinN); end <= sz; ++end) {
        const int max_n = static_cast<int>(std::min<size_t>(end, static_cast<size_t>(kMaxN)));
        for (int n = kMinN; n <= max_n; ++n) {
            insert_ngram(history.data() + (end - static_cast<size_t>(n)), n, static_cast<uint32_t>(end));
        }
    }
}

int SuffixTrieMatcher::propose(const std::vector<int32_t>& history, int max_draft, int32_t* out_draft) const {
    if (max_draft <= 0 || out_draft == nullptr) return 0;
    const size_t sz = history.size();
    if (sz < static_cast<size_t>(kMinN)) return 0;

    const size_t mask = kTableCap - 1;
    const int max_n = static_cast<int>(std::min<size_t>(sz, static_cast<size_t>(kMaxN)));

    for (int n = max_n; n >= kMinN; --n) {
        const int32_t* query = history.data() + (sz - static_cast<size_t>(n));
        const uint64_t h = hash_ngram(query, n);
        size_t idx = static_cast<size_t>(h) & mask;
        for (int p = 0; p < 4; ++p) {
            const Entry& e = table_[idx];
            if (e.end_pos == 0) break;
            if (e.hash == h && e.n == static_cast<uint8_t>(n)) {
                /* Prefer most recent strictly preceding occurrence (handles self-indexed suffix!). */
                const size_t end = (static_cast<size_t>(e.end_pos) < sz)
                    ? static_cast<size_t>(e.end_pos)
                    : static_cast<size_t>(e.prev_end);
                /* Match must strictly precede current suffix and have >= 1 continuation token. */
                if (end > 0 && end < sz && end >= static_cast<size_t>(n)) {
                    const int32_t* cand = history.data() + (end - static_cast<size_t>(n));
                    bool exact = true;
                    for (int i = 0; i < n; ++i) {
                        if (cand[i] != query[i]) { exact = false; break; }
                    }
                    if (exact) {
                        const int avail = static_cast<int>(sz - end);
                        const int k = std::min(max_draft, avail);
                        if (k > 0) {
                            for (int i = 0; i < k; ++i) {
                                out_draft[i] = history[end + static_cast<size_t>(i)];
                            }
                            return k;
                        }
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
    }
    return 0;
}

} /* namespace ult::runtime */
