#ifndef ULT_SERVER_CONV_CKPT_RING_HPP
#define ULT_SERVER_CONV_CKPT_RING_HPP

#include "ult/runtime/conv_checkpoint.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ult::server {

/* Sorted ascending ring of ShortConv checkpoints for arbitrary-LCP prefix cache rewind.
 * Pure C++20 header (zero CUDA dependency) for direct unit testing in ult_server_tests. */
struct ConvCheckpointRing {
    static constexpr size_t kCap = 64;
    std::vector<ult::runtime::ConvCheckpoint> entries; /* strictly ascending by pos, size <= kCap */

    void clear() { entries.clear(); }

    void truncate_after(int pos) {
        while (!entries.empty() && entries.back().pos > pos) {
            entries.pop_back();
        }
    }

    void push_or_replace(ult::runtime::ConvCheckpoint ckpt) {
        if (ckpt.pos <= 0) return;
        auto it = std::lower_bound(entries.begin(), entries.end(), ckpt.pos,
                                   [](const ult::runtime::ConvCheckpoint& e, int p) { return e.pos < p; });
        if (it != entries.end() && it->pos == ckpt.pos) {
            it->state = std::move(ckpt.state);
            return;
        }
        entries.insert(it, std::move(ckpt));
        if (entries.size() > kCap) {
            /* Gap-preserving thinning: evict interior entry minimizing merged gap (preserves oldest & newest). */
            size_t victim = 1;
            int best_span = entries[2].pos - entries[0].pos;
            for (size_t i = 2; i + 1 < entries.size(); ++i) {
                const int span = entries[i + 1].pos - entries[i - 1].pos;
                if (span < best_span) {
                    best_span = span;
                    victim = i;
                }
            }
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
        }
    }

    template <typename CanRewindFn>
    const ult::runtime::ConvCheckpoint* find_best_if(int max_pos, CanRewindFn&& can_rewind) const {
        if (max_pos <= 0) return nullptr;
        for (size_t i = entries.size(); i > 0; --i) {
            const auto& e = entries[i - 1];
            if (e.pos <= max_pos && can_rewind(e.pos)) {
                return &e;
            }
        }
        return nullptr;
    }
};

} /* namespace ult::server */

#endif /* ULT_SERVER_CONV_CKPT_RING_HPP */
