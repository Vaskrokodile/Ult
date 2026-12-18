#ifndef ULT_CORE_TEST_HARNESS_HPP
#define ULT_CORE_TEST_HARNESS_HPP

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "ult/core/ult_status.h"

namespace ult::test {

struct TestCase {
    const char*           name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct TestRegistrar {
    TestRegistrar(const char* name, std::function<void()> fn) {
        registry().push_back(TestCase{name, std::move(fn)});
    }
};

class TestFailure : public std::runtime_error {
public:
    explicit TestFailure(const std::string& msg) : std::runtime_error(msg) {}
};

inline double compute_cosine_f32(const float* a, const float* b, std::size_t n) {
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (denom == 0.0) {
        return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
    }
    return dot / denom;
}

inline float max_abs_diff_f32(const float* a, const float* b, std::size_t n) {
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    return max_diff;
}

class GpuTimer {
public:
    GpuTimer() {
        if (cudaEventCreate(&start_) != cudaSuccess ||
            cudaEventCreate(&stop_) != cudaSuccess) {
            throw TestFailure("GpuTimer: cudaEventCreate failed");
        }
    }

    ~GpuTimer() {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        if (cudaEventRecord(start_, stream) != cudaSuccess) {
            throw TestFailure("GpuTimer: cudaEventRecord(start) failed");
        }
    }

    float stop_ms(cudaStream_t stream = nullptr) {
        if (cudaEventRecord(stop_, stream) != cudaSuccess) {
            throw TestFailure("GpuTimer: cudaEventRecord(stop) failed");
        }
        if (cudaEventSynchronize(stop_) != cudaSuccess) {
            throw TestFailure("GpuTimer: cudaEventSynchronize failed");
        }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, start_, stop_) != cudaSuccess) {
            throw TestFailure("GpuTimer: cudaEventElapsedTime failed");
        }
        return ms;
    }

private:
    cudaEvent_t start_{nullptr};
    cudaEvent_t stop_{nullptr};
};

inline int run_all_tests() {
    int passed = 0;
    int failed = 0;
    const auto& cases = registry();
    std::printf("[ULT_TESTS] Running %zu test(s)...\n", cases.size());
    for (const auto& tc : cases) {
        try {
            tc.fn();
            std::printf("  [PASS] %s\n", tc.name);
            ++passed;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "  [FAIL] %s: %s\n", tc.name, ex.what());
            ++failed;
        } catch (...) {
            std::fprintf(stderr, "  [FAIL] %s: unknown exception\n", tc.name);
            ++failed;
        }
    }
    std::printf("[ULT_TESTS] Summary: %d passed, %d failed\n", passed, failed);
    return (failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

inline void check_cond(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        throw TestFailure(
            std::string("Check failed: ") + expr + " (" + file + ":" +
            std::to_string(line) + ")");
    }
}

template <typename T, typename U>
inline void check_eq(
    const T&    lhs,
    const U&    rhs,
    const char* lhs_str,
    const char* rhs_str,
    const char* file,
    int         line
) {
    if (!(lhs == rhs)) {
        throw TestFailure(
            std::string("Equality check failed: ") + lhs_str + " == " + rhs_str +
            " (" + file + ":" + std::to_string(line) + ")");
    }
}

inline void check_status(ult_status_t st, const char* expr, const char* file, int line) {
    if (st != ULT_OK) {
        throw TestFailure(
            std::string("Status check failed: ") + expr + " returned " +
            ult_status_str(st) + " (" + file + ":" + std::to_string(line) + ")");
    }
}

} /* namespace ult::test */

#define ULT_TEST(name)                                                         \
    static void ult_test_fn_##name();                                          \
    static ::ult::test::TestRegistrar ult_test_reg_##name(                     \
        #name, ult_test_fn_##name);                                            \
    static void ult_test_fn_##name()

#define ULT_CHECK(cond)                                                        \
    ::ult::test::check_cond(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

#define ULT_CHECK_EQ(a, b)                                                     \
    ::ult::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__)

#define ULT_CHECK_STATUS(expr)                                                 \
    ::ult::test::check_status((expr), #expr, __FILE__, __LINE__)

#endif /* ULT_CORE_TEST_HARNESS_HPP */
