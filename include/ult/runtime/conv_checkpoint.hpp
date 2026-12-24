#ifndef ULT_RUNTIME_CONV_CHECKPOINT_HPP
#define ULT_RUNTIME_CONV_CHECKPOINT_HPP

#include <vector>

namespace ult::runtime {

/* Packed ShortConv ring-buffer state snapshot at an exact token position `pos`.
 * Pure C++20 header (zero CUDA dependency) shared between LfmRunner and OpenAiRouterState. */
struct ConvCheckpoint {
    int                pos = 0;
    std::vector<float> state;
};

} /* namespace ult::runtime */

#endif /* ULT_RUNTIME_CONV_CHECKPOINT_HPP */
