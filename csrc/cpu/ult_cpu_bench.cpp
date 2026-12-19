#include "avx2_quant_gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15)   return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp >= -14) {
        const uint32_t m = mant | 0x00800000u;
        const uint32_t round_bit = 0x00001000u;
        const uint32_t sticky = (mant & 0x00000FFFu) != 0u;
        uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
        if ((m & round_bit) && (sticky || (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    return static_cast<uint16_t>(sign);
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

template <typename Fn>
double bench_median_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct CpuBenchRec {
    std::string kernel;
    std::string shape;
    double      cos_sim;
    double      max_abs;
    double      scalar_us;
    double      avx2_1t_us;
    double      avx2_mt_us;
    double      scalar_gb_s;
    double      avx2_1t_gb_s;
    double      avx2_mt_gb_s;
    int         threads;
};

} /* namespace */

int main(int argc, char** argv) {
    bool verify_only = false;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int mt_threads = std::min(8, hw_threads);

    std::mt19937 rng(20261219u);
    std::uniform_int_distribution<int> d_u8(0, 255);
    std::uniform_int_distribution<int> d_i8(-127, 127);
    std::uniform_int_distribution<int> d_f16(0x2800, 0x3C00); /* small positive FP16 scales */

    auto make_q8 = [&](int K) {
        std::vector<BlockQ8_1> x(static_cast<size_t>(K / 32));
        for (auto& b : x) {
            b.d_f16 = static_cast<uint16_t>(d_f16(rng));
            int s = 0;
            for (int i = 0; i < 32; ++i) {
                b.qs[i] = static_cast<int8_t>(d_i8(rng));
                s += b.qs[i];
            }
            const float sf = ult::cpu::f16_to_f32_host(b.d_f16) * static_cast<float>(s);
            b.s_f16 = f32_to_f16_rne(sf);
        }
        return x;
    };

    std::vector<CpuBenchRec> recs;
    const std::pair<int, int> shapes[] = {{2048, 512}, {512, 2048}, {2048, 2048}};

    std::printf("====================================================================================================\n");
    std::printf("ult x86-64 AVX2+FMA CPU Expert Microkernel (hw_threads=%d, mt_threads=%d)\n", hw_threads, mt_threads);
    std::printf("====================================================================================================\n");

    for (const auto& [N, K] : shapes) {
        const std::string shape = std::to_string(N) + "x" + std::to_string(K);
        const auto x = make_q8(K);
        std::vector<float> y_ref(static_cast<size_t>(N)), y_1t(static_cast<size_t>(N)), y_mt(static_cast<size_t>(N));

        /* 1. W2_G128 */
        {
            const size_t nblk = static_cast<size_t>(N) * static_cast<size_t>(K / 128);
            std::vector<BlockW2_G128> w(nblk);
            for (auto& blk : w) {
                blk.d_f16 = static_cast<uint16_t>(d_f16(rng));
                blk.m_f16 = static_cast<uint16_t>(d_f16(rng));
                for (int i = 0; i < 32; ++i) blk.qs[i] = static_cast<uint8_t>(d_u8(rng));
            }
            ult::cpu::gemv_w2_g128_scalar(w.data(), x.data(), y_ref.data(), N, K);
            ult::cpu::gemv_w2_g128_avx2(w.data(), x.data(), y_1t.data(), N, K, 1);
            ult::cpu::gemv_w2_g128_avx2(w.data(), x.data(), y_mt.data(), N, K, mt_threads);
            const double cos1 = cosine_f32(y_ref, y_1t);
            const double cosm = cosine_f32(y_ref, y_mt);
            const double mad  = max_abs_diff(y_ref, y_1t);
            const double madm = max_abs_diff(y_ref, y_mt);
            if (cos1 < 0.999999 || cosm < 0.999999 || madm > mad + 1e-5) {
                std::fprintf(stderr, "FAIL: W2_G128 AVX2 parity %s cos1=%.9f cosm=%.9f mad=%.6e madm=%.6e\n",
                             shape.c_str(), cos1, cosm, mad, madm);
                return 1;
            }
            if (!verify_only) {
                const double bytes = static_cast<double>(nblk * sizeof(BlockW2_G128) + x.size() * sizeof(BlockQ8_1) + N * 4u);
                const double us_s  = bench_median_us([&]() { ult::cpu::gemv_w2_g128_scalar(w.data(), x.data(), y_ref.data(), N, K); }, 5, 25);
                const double us_1t = bench_median_us([&]() { ult::cpu::gemv_w2_g128_avx2(w.data(), x.data(), y_1t.data(), N, K, 1); }, 5, 25);
                const double us_mt = bench_median_us([&]() { ult::cpu::gemv_w2_g128_avx2(w.data(), x.data(), y_mt.data(), N, K, mt_threads); }, 5, 25);
                CpuBenchRec r{"W2_G128", shape, cos1, mad, us_s, us_1t, us_mt,
                              bytes / (us_s * 1e3), bytes / (us_1t * 1e3), bytes / (us_mt * 1e3), mt_threads};
                recs.push_back(r);
                std::printf("  %-8s %-10s | cos=%.9f mad=%.2e | scalar=%8.1f us (%5.2f GB/s) | avx2-1t=%8.1f us (%5.2f GB/s, %.2fx) | avx2-%dt=%8.1f us (%5.2f GB/s, %.2fx)\n",
                            r.kernel.c_str(), r.shape.c_str(), r.cos_sim, r.max_abs,
                            r.scalar_us, r.scalar_gb_s, r.avx2_1t_us, r.avx2_1t_gb_s, r.scalar_us / r.avx2_1t_us,
                            mt_threads, r.avx2_mt_us, r.avx2_mt_gb_s, r.scalar_us / r.avx2_mt_us);
            } else {
                std::printf("  [PASS] W2_G128 %-10s cos1=%.9f cosm=%.9f mad=%.2e\n", shape.c_str(), cos1, cosm, mad);
            }
        }

        /* 2. Q4_K */
        {
            const size_t nblk = static_cast<size_t>(N) * static_cast<size_t>(K / 256);
            std::vector<BlockQ4_K> w(nblk);
            for (auto& blk : w) {
                blk.d    = static_cast<uint16_t>(d_f16(rng));
                blk.dmin = static_cast<uint16_t>(d_f16(rng));
                for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<uint8_t>(d_u8(rng));
                for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(d_u8(rng));
            }
            ult::cpu::gemv_q4k_scalar(w.data(), x.data(), y_ref.data(), N, K);
            ult::cpu::gemv_q4k_avx2(w.data(), x.data(), y_1t.data(), N, K, 1);
            ult::cpu::gemv_q4k_avx2(w.data(), x.data(), y_mt.data(), N, K, mt_threads);
            const double cos1 = cosine_f32(y_ref, y_1t);
            const double cosm = cosine_f32(y_ref, y_mt);
            const double mad  = max_abs_diff(y_ref, y_1t);
            const double madm = max_abs_diff(y_ref, y_mt);
            if (cos1 < 0.999999 || cosm < 0.999999 || madm > mad + 1e-5) {
                std::fprintf(stderr, "FAIL: Q4_K AVX2 parity %s cos1=%.9f cosm=%.9f mad=%.6e madm=%.6e\n",
                             shape.c_str(), cos1, cosm, mad, madm);
                return 1;
            }
            if (!verify_only) {
                const double bytes = static_cast<double>(nblk * sizeof(BlockQ4_K) + x.size() * sizeof(BlockQ8_1) + N * 4u);
                const double us_s  = bench_median_us([&]() { ult::cpu::gemv_q4k_scalar(w.data(), x.data(), y_ref.data(), N, K); }, 5, 25);
                const double us_1t = bench_median_us([&]() { ult::cpu::gemv_q4k_avx2(w.data(), x.data(), y_1t.data(), N, K, 1); }, 5, 25);
                const double us_mt = bench_median_us([&]() { ult::cpu::gemv_q4k_avx2(w.data(), x.data(), y_mt.data(), N, K, mt_threads); }, 5, 25);
                CpuBenchRec r{"Q4_K", shape, cos1, mad, us_s, us_1t, us_mt,
                              bytes / (us_s * 1e3), bytes / (us_1t * 1e3), bytes / (us_mt * 1e3), mt_threads};
                recs.push_back(r);
                std::printf("  %-8s %-10s | cos=%.9f mad=%.2e | scalar=%8.1f us (%5.2f GB/s) | avx2-1t=%8.1f us (%5.2f GB/s, %.2fx) | avx2-%dt=%8.1f us (%5.2f GB/s, %.2fx)\n",
                            r.kernel.c_str(), r.shape.c_str(), r.cos_sim, r.max_abs,
                            r.scalar_us, r.scalar_gb_s, r.avx2_1t_us, r.avx2_1t_gb_s, r.scalar_us / r.avx2_1t_us,
                            mt_threads, r.avx2_mt_us, r.avx2_mt_gb_s, r.scalar_us / r.avx2_mt_us);
            } else {
                std::printf("  [PASS] Q4_K    %-10s cos1=%.9f cosm=%.9f mad=%.2e\n", shape.c_str(), cos1, cosm, mad);
            }
        }
    }

    if (!json_path.empty() && !verify_only) {
        std::ofstream ofs(json_path);
        ofs << "{\n";
        ofs << "  \"hw_threads\": " << hw_threads << ",\n";
        ofs << "  \"mt_threads\": " << mt_threads << ",\n";
        ofs << "  \"results\": [\n";
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto& r = recs[i];
            ofs << "    {\"kernel\": \"" << r.kernel << "\", \"shape\": \"" << r.shape
                << "\", \"cos_sim\": " << r.cos_sim << ", \"max_abs\": " << r.max_abs
                << ", \"scalar_us\": " << r.scalar_us << ", \"avx2_1t_us\": " << r.avx2_1t_us
                << ", \"avx2_mt_us\": " << r.avx2_mt_us
                << ", \"scalar_gb_s\": " << r.scalar_gb_s
                << ", \"avx2_1t_gb_s\": " << r.avx2_1t_gb_s
                << ", \"avx2_mt_gb_s\": " << r.avx2_mt_gb_s
                << ", \"speedup_1t\": " << (r.scalar_us / r.avx2_1t_us)
                << ", \"speedup_mt\": " << (r.scalar_us / r.avx2_mt_us)
                << ", \"speedup_mt_vs_1t\": " << (r.avx2_1t_us / r.avx2_mt_us) << "}"
                << (i + 1 < recs.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
    }
    return 0;
}
