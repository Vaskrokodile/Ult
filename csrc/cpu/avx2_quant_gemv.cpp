#include "avx2_quant_gemv.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#  include <intrin.h>
#  include <immintrin.h>
#  define ULT_COMPILE_AVX2 1
#elif defined(__AVX2__)
#  include <immintrin.h>
#  define ULT_COMPILE_AVX2 1
#else
#  define ULT_COMPILE_AVX2 0
#endif

namespace ult::cpu {

namespace {

bool cpu_supports_avx2_fma() {
    static const bool supported = []() -> bool {
#if ULT_COMPILE_AVX2
#  if defined(_MSC_VER)
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool fma     = (info[2] & (1 << 12)) != 0;
        if (!osxsave || !fma) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ull) != 0x6ull) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#  elif defined(__GNUC__) || defined(__clang__)
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#  else
        return false;
#  endif
#else
        return false;
#endif
    }();
    return supported;
}

class PersistentPool {
public:
    PersistentPool() = default;
    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    PersistentPool(const PersistentPool&) = delete;
    PersistentPool& operator=(const PersistentPool&) = delete;

    void parallel_for(int n_tasks, int num_threads, const std::function<void(int)>& fn) {
        const int want_workers = std::max(0, num_threads - 1);
        ensure_workers(want_workers);

        std::lock_guard<std::mutex> call_lk(call_mu_);
        std::exception_ptr first_exc;
        task_fn_   = &fn;
        exc_out_   = &first_exc;
        n_tasks_   = n_tasks;
        next_task_.store(0, std::memory_order_relaxed);
        const int active = std::min(want_workers, static_cast<int>(workers_.size()));
        if (active <= 0) {
            try {
                for (int t = 0; t < n_tasks; ++t) fn(t);
            } catch (...) {
                first_exc = std::current_exception();
            }
            task_fn_ = nullptr;
            exc_out_ = nullptr;
            if (first_exc) std::rethrow_exception(first_exc);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = active;
            pending_        = active;
            ++epoch_;
        }
        cv_work_.notify_all();

        struct WaitGuard {
            PersistentPool* self;
            ~WaitGuard() {
                std::unique_lock<std::mutex> lk(self->mu_);
                self->cv_done_.wait(lk, [&]() { return self->pending_ == 0; });
                self->task_fn_ = nullptr;
                self->exc_out_ = nullptr;
            }
        } guard{this};

        run_loop();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_ == 0; });
            task_fn_ = nullptr;
            exc_out_ = nullptr;
        }
        if (first_exc) std::rethrow_exception(first_exc);
    }

private:
    void ensure_workers(int want) {
        std::lock_guard<std::mutex> lk(spawn_mu_);
        while (static_cast<int>(workers_.size()) < want) {
            const int id = static_cast<int>(workers_.size());
            workers_.emplace_back([this, id]() { worker_main(id); });
        }
    }
    void run_loop() {
        const int total = n_tasks_;
        const auto* fn  = task_fn_;
        while (true) {
            const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) break;
            try {
                (*fn)(idx);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (exc_out_ && !(*exc_out_)) *exc_out_ = std::current_exception();
                next_task_.store(total, std::memory_order_relaxed);
                break;
            }
        }
    }
    void worker_main(int id) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || (epoch_ != seen && id < active_workers_); });
                if (stop_) return;
                seen = epoch_;
            }
            run_loop();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::mutex call_mu_;
    std::mutex spawn_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(int)>* task_fn_ = nullptr;
    std::exception_ptr* exc_out_ = nullptr;
    int n_tasks_ = 0;
    int active_workers_ = 0;
    int pending_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    std::atomic<int> next_task_{0};
};

PersistentPool& get_pool() {
    static PersistentPool pool;
    return pool;
}

} /* namespace */

float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

namespace {

inline void unpack_scales_mins_k4(int j, const uint8_t* sc, uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = static_cast<uint8_t>(sc[j] & 63u);
        m_out = static_cast<uint8_t>(sc[j + 4] & 63u);
    } else {
        d_out = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

inline float dot_w2_g64_scalar(
    const uint8_t*   qs16,
    float            dw,
    float            mw,
    const BlockQ8_1& bq0,
    const BlockQ8_1& bq1
) {
    int32_t dot0 = 0;
    int32_t dot1 = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t byte = qs16[i];
        dot0 += static_cast<int32_t>(byte & 0x03u) * static_cast<int32_t>(bq0.qs[i]);
        dot0 += static_cast<int32_t>((byte >> 2) & 0x03u) * static_cast<int32_t>(bq0.qs[16 + i]);
        dot1 += static_cast<int32_t>((byte >> 4) & 0x03u) * static_cast<int32_t>(bq1.qs[i]);
        dot1 += static_cast<int32_t>((byte >> 6) & 0x03u) * static_cast<int32_t>(bq1.qs[16 + i]);
    }
    const float dx0 = f16_to_f32_host(bq0.d_f16);
    const float sx0 = f16_to_f32_host(bq0.s_f16);
    const float dx1 = f16_to_f32_host(bq1.d_f16);
    const float sx1 = f16_to_f32_host(bq1.s_f16);
    const float s_pair = sx0 + sx1;
    const float term_w = dw * (2.0f * (dx0 * static_cast<float>(dot0) + dx1 * static_cast<float>(dot1)) - 3.0f * s_pair);
    return (mw != 0.0f) ? (term_w + mw * s_pair) : term_w;
}

#if ULT_COMPILE_AVX2
inline int32_t hsum_epi32_avx2(__m256i v) {
    const __m128i lo  = _mm256_castsi256_si128(v);
    const __m128i hi  = _mm256_extracti128_si256(v, 1);
    __m128i sum       = _mm_add_epi32(lo, hi);
    sum               = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum               = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

/* Exact 32-lane unsigned-byte x signed-byte dot product using maddubs + madd. */
inline int32_t dot_u8_i8_32_avx2(__m256i u8_vec, __m256i i8_vec, __m256i ones16) {
    const __m256i prod16 = _mm256_maddubs_epi16(u8_vec, i8_vec);
    const __m256i sum32  = _mm256_madd_epi16(prod16, ones16);
    return hsum_epi32_avx2(sum32);
}

inline float dot_w2_g64_avx2(
    const uint8_t*   qs16,
    float            dw,
    float            mw,
    const BlockQ8_1& bq0,
    const BlockQ8_1& bq1,
    __m128i          mask03_128,
    __m256i          ones16
) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m128i p0 = _mm_and_si128(q, mask03_128);
    const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q, 2), mask03_128);
    const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q, 4), mask03_128);
    const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q, 6), mask03_128);

    const __m256i q0 = _mm256_set_m128i(p1, p0);
    const __m256i q1 = _mm256_set_m128i(p3, p2);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq0.qs));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq1.qs));

    const int32_t dot0 = dot_u8_i8_32_avx2(q0, x0, ones16);
    const int32_t dot1 = dot_u8_i8_32_avx2(q1, x1, ones16);

    const float dx0 = f16_to_f32_host(bq0.d_f16);
    const float sx0 = f16_to_f32_host(bq0.s_f16);
    const float dx1 = f16_to_f32_host(bq1.d_f16);
    const float sx1 = f16_to_f32_host(bq1.s_f16);
    const float s_pair = sx0 + sx1;
    const float dots = std::fma(dx0, static_cast<float>(dot0), dx1 * static_cast<float>(dot1));
    const float term_w = dw * std::fma(2.0f, dots, -3.0f * s_pair);
    return (mw != 0.0f) ? std::fma(mw, s_pair, term_w) : term_w;
}

inline void run_w2_rows_avx2(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 r_begin,
    int                 r_end,
    int                 n_g128
) {
    const __m128i mask03_128 = _mm_set1_epi8(0x03);
    const __m256i ones16     = _mm256_set1_epi16(1);
    for (int r = r_begin; r < r_end; ++r) {
        const BlockW2_G128* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_g128);
        float acc = 0.0f;
        for (int g = 0; g < n_g128; ++g) {
            const BlockW2_G128& blk = row_w[g];
            const float dw = f16_to_f32_host(blk.d_f16);
            const float mw = f16_to_f32_host(blk.m_f16);
            const BlockQ8_1* x4 = activations + static_cast<size_t>(g) * 4u;
            acc += dot_w2_g64_avx2(blk.qs + 0,  dw, mw, x4[0], x4[1], mask03_128, ones16);
            acc += dot_w2_g64_avx2(blk.qs + 16, dw, mw, x4[2], x4[3], mask03_128, ones16);
        }
        out_f32[r] = acc;
    }
}

inline void run_q4k_rows_avx2(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              r_begin,
    int              r_end,
    int              n_blocks
) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r_begin; r < r_end; ++r) {
        const BlockQ4_K* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const BlockQ4_K& blk = row_w[b];
            const float d    = f16_to_f32_host(blk.d);
            const float dmin = f16_to_f32_host(blk.dmin);
            const BlockQ8_1* x8 = activations + static_cast<size_t>(b) * 8u;

            float sum_d = 0.0f;
            float sum_m = 0.0f;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_scales_mins_k4(2 * c + 0, blk.scales, sc0, mn0);
                unpack_scales_mins_k4(2 * c + 1, blk.scales, sc1, mn1);

                const __m256i v    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                const __m256i q_lo = _mm256_and_si256(v, mask0f);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);

                const BlockQ8_1& bq0 = x8[2 * c + 0];
                const BlockQ8_1& bq1 = x8[2 * c + 1];
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq0.qs));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq1.qs));

                const int32_t dot0 = dot_u8_i8_32_avx2(q_lo, x0, ones16);
                const int32_t dot1 = dot_u8_i8_32_avx2(q_hi, x1, ones16);

                const float dx0 = f16_to_f32_host(bq0.d_f16);
                const float sx0 = f16_to_f32_host(bq0.s_f16);
                const float dx1 = f16_to_f32_host(bq1.d_f16);
                const float sx1 = f16_to_f32_host(bq1.s_f16);

                sum_d = std::fma(static_cast<float>(sc0) * dx0, static_cast<float>(dot0), sum_d);
                sum_d = std::fma(static_cast<float>(sc1) * dx1, static_cast<float>(dot1), sum_d);
                sum_m = std::fma(static_cast<float>(mn0), sx0, sum_m);
                sum_m = std::fma(static_cast<float>(mn1), sx1, sum_m);
            }
            acc = std::fma(d, sum_d, std::fma(-dmin, sum_m, acc));
        }
        out_f32[r] = acc;
    }
}
#endif

} /* namespace */

void gemv_w2_g128_scalar(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features
) {
    if (!weights || !activations || !out_f32 || out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return;
    }
    const int n_g128 = in_features / 128;
    for (int r = 0; r < out_features; ++r) {
        const BlockW2_G128* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_g128);
        float acc = 0.0f;
        for (int g = 0; g < n_g128; ++g) {
            const BlockW2_G128& blk = row_w[g];
            const float dw = f16_to_f32_host(blk.d_f16);
            const float mw = f16_to_f32_host(blk.m_f16);
            const BlockQ8_1* x4 = activations + static_cast<size_t>(g) * 4u;
            acc += dot_w2_g64_scalar(blk.qs + 0,  dw, mw, x4[0], x4[1]);
            acc += dot_w2_g64_scalar(blk.qs + 16, dw, mw, x4[2], x4[3]);
        }
        out_f32[r] = acc;
    }
}

void gemv_q4k_scalar(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features
) {
    if (!weights || !activations || !out_f32 || out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return;
    }
    const int n_blocks = in_features / 256;
    for (int r = 0; r < out_features; ++r) {
        const BlockQ4_K* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const BlockQ4_K& blk = row_w[b];
            const float d    = f16_to_f32_host(blk.d);
            const float dmin = f16_to_f32_host(blk.dmin);
            const BlockQ8_1* x8 = activations + static_cast<size_t>(b) * 8u;
            float sum_d = 0.0f;
            float sum_m = 0.0f;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_scales_mins_k4(2 * c + 0, blk.scales, sc0, mn0);
                unpack_scales_mins_k4(2 * c + 1, blk.scales, sc1, mn1);
                const BlockQ8_1& bq0 = x8[2 * c + 0];
                const BlockQ8_1& bq1 = x8[2 * c + 1];
                int32_t dot0 = 0;
                int32_t dot1 = 0;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = blk.qs[c * 32 + l];
                    dot0 += static_cast<int32_t>(qb & 0x0Fu) * static_cast<int32_t>(bq0.qs[l]);
                    dot1 += static_cast<int32_t>(qb >> 4) * static_cast<int32_t>(bq1.qs[l]);
                }
                const float dx0 = f16_to_f32_host(bq0.d_f16);
                const float sx0 = f16_to_f32_host(bq0.s_f16);
                const float dx1 = f16_to_f32_host(bq1.d_f16);
                const float sx1 = f16_to_f32_host(bq1.s_f16);
                sum_d += static_cast<float>(sc0) * dx0 * static_cast<float>(dot0);
                sum_d += static_cast<float>(sc1) * dx1 * static_cast<float>(dot1);
                sum_m += static_cast<float>(mn0) * sx0;
                sum_m += static_cast<float>(mn1) * sx1;
            }
            acc += d * sum_d - dmin * sum_m;
        }
        out_f32[r] = acc;
    }
}

void gemv_w2_g128_avx2(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features,
    int                 num_threads
) {
    if (!weights || !activations || !out_f32 || out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return;
    }
#if ULT_COMPILE_AVX2
    if (!cpu_supports_avx2_fma()) {
        gemv_w2_g128_scalar(weights, activations, out_f32, out_features, in_features);
        return;
    }
    const int n_g128 = in_features / 128;
    const int nt = std::max(1, std::min(num_threads, out_features));
    if (nt == 1) {
        run_w2_rows_avx2(weights, activations, out_f32, 0, out_features, n_g128);
        return;
    }
    const int n_chunks = std::min(out_features, nt * 4);
    const int64_t chunk64 = (static_cast<int64_t>(out_features) + n_chunks - 1) / n_chunks;
    const int chunk = static_cast<int>(chunk64);
    get_pool().parallel_for(n_chunks, nt, [&](int t) {
        const int r0 = t * chunk;
        const int r1 = std::min(out_features, r0 + chunk);
        if (r0 < r1) run_w2_rows_avx2(weights, activations, out_f32, r0, r1, n_g128);
    });
#else
    (void)num_threads;
    gemv_w2_g128_scalar(weights, activations, out_f32, out_features, in_features);
#endif
}

void gemv_q4k_avx2(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features,
    int              num_threads
) {
    if (!weights || !activations || !out_f32 || out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return;
    }
#if ULT_COMPILE_AVX2
    if (!cpu_supports_avx2_fma()) {
        gemv_q4k_scalar(weights, activations, out_f32, out_features, in_features);
        return;
    }
    const int n_blocks = in_features / 256;
    const int nt = std::max(1, std::min(num_threads, out_features));
    if (nt == 1) {
        run_q4k_rows_avx2(weights, activations, out_f32, 0, out_features, n_blocks);
        return;
    }
    const int n_chunks = std::min(out_features, nt * 4);
    const int64_t chunk64 = (static_cast<int64_t>(out_features) + n_chunks - 1) / n_chunks;
    const int chunk = static_cast<int>(chunk64);
    get_pool().parallel_for(n_chunks, nt, [&](int t) {
        const int r0 = t * chunk;
        const int r1 = std::min(out_features, r0 + chunk);
        if (r0 < r1) run_q4k_rows_avx2(weights, activations, out_f32, r0, r1, n_blocks);
    });
#else
    (void)num_threads;
    gemv_q4k_scalar(weights, activations, out_f32, out_features, in_features);
#endif
}

} /* namespace ult::cpu */
