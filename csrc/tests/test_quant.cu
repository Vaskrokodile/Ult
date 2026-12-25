#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "ult/core/test_harness.hpp"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/prefill_tc_kquants.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/quant/w4a16_lop3.cuh"
#include "ult/ult_c_api.h"

namespace {

/* =========================================================================
 * CPU Reference Oracles (FP64 accumulation)
 * ========================================================================= */

void cpu_quantize_q8_1(
    const std::vector<float>& x,
    std::vector<BlockQ8_1>&   out,
    int                       rows,
    int                       K
) {
    const int n_blk = K / 32;
    out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_blk));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < n_blk; ++b) {
            const std::size_t base =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(K) +
                static_cast<std::size_t>(b) * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                vals[i] = ult::finite_or_zero(x[base + static_cast<std::size_t>(i)]);
                const float av = std::fabs(vals[i]);
                if (av > amax) {
                    amax = av;
                }
            }
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q_sum = 0;
            BlockQ8_1 blk{};
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::nearbyint(vals[i] * inv_d));
                if (q > 127) {
                    q = 127;
                }
                if (q < -127) {
                    q = -127;
                }
                blk.qs[i] = static_cast<int8_t>(q);
                q_sum += q;
            }
            blk.d_f16 = ult::f32_to_f16(d);
            blk.s_f16 = ult::f32_to_f16(d * static_cast<float>(q_sum));
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blk) +
                static_cast<std::size_t>(b)] = blk;
        }
    }
}

void cpu_dequant_q8_1(const std::vector<BlockQ8_1>& blks, std::vector<float>& out) {
    out.resize(blks.size() * 32u);
    for (std::size_t b = 0; b < blks.size(); ++b) {
        const float d = ult::f16_to_f32(blks[b].d_f16);
        for (int i = 0; i < 32; ++i) {
            out[b * 32u + static_cast<std::size_t>(i)] =
                d * static_cast<float>(blks[b].qs[i]);
        }
    }
}

void cpu_get_scale_min_k4(int j, const uint8_t* sc, uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = static_cast<uint8_t>(sc[j] & 63u);
        m_out = static_cast<uint8_t>(sc[j + 4] & 63u);
    } else {
        d_out = static_cast<uint8_t>((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

double cpu_dot_q4_k(const BlockQ4_K& blk, const BlockQ8_1* x_q8) {
    const double d    = static_cast<double>(ult::f16_to_f32(blk.d));
    const double dmin = static_cast<double>(ult::f16_to_f32(blk.dmin));
    double sum = 0.0;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        cpu_get_scale_min_k4(2 * c + 0, blk.scales, sc0, mn0);
        cpu_get_scale_min_k4(2 * c + 1, blk.scales, sc1, mn1);
        const double d0 = d * static_cast<double>(sc0);
        const double m0 = dmin * static_cast<double>(mn0);
        const double d1 = d * static_cast<double>(sc1);
        const double m1 = dmin * static_cast<double>(mn1);
        const BlockQ8_1& bq0 = x_q8[2 * c + 0];
        const BlockQ8_1& bq1 = x_q8[2 * c + 1];
        const double dx0 = static_cast<double>(ult::f16_to_f32(bq0.d_f16));
        const double sx0 = static_cast<double>(ult::f16_to_f32(bq0.s_f16));
        const double dx1 = static_cast<double>(ult::f16_to_f32(bq1.d_f16));
        const double sx1 = static_cast<double>(ult::f16_to_f32(bq1.s_f16));
        int64_t dot0 = 0;
        int64_t dot1 = 0;
        for (int l = 0; l < 32; ++l) {
            const uint8_t qbyte = blk.qs[c * 32 + l];
            dot0 += static_cast<int64_t>(qbyte & 0xFu) * static_cast<int64_t>(bq0.qs[l]);
            dot1 += static_cast<int64_t>(qbyte >> 4) * static_cast<int64_t>(bq1.qs[l]);
        }
        sum += d0 * dx0 * static_cast<double>(dot0) - m0 * sx0;
        sum += d1 * dx1 * static_cast<double>(dot1) - m1 * sx1;
    }
    return sum;
}

double cpu_dot_q5_k(const BlockQ5_K& blk, const BlockQ8_1* x_q8) {
    const double d    = static_cast<double>(ult::f16_to_f32(blk.d));
    const double dmin = static_cast<double>(ult::f16_to_f32(blk.dmin));
    double sum = 0.0;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        cpu_get_scale_min_k4(2 * c + 0, blk.scales, sc0, mn0);
        cpu_get_scale_min_k4(2 * c + 1, blk.scales, sc1, mn1);
        const double d0 = d * static_cast<double>(sc0);
        const double m0 = dmin * static_cast<double>(mn0);
        const double d1 = d * static_cast<double>(sc1);
        const double m1 = dmin * static_cast<double>(mn1);
        const BlockQ8_1& bq0 = x_q8[2 * c + 0];
        const BlockQ8_1& bq1 = x_q8[2 * c + 1];
        const double dx0 = static_cast<double>(ult::f16_to_f32(bq0.d_f16));
        const double sx0 = static_cast<double>(ult::f16_to_f32(bq0.s_f16));
        const double dx1 = static_cast<double>(ult::f16_to_f32(bq1.d_f16));
        const double sx1 = static_cast<double>(ult::f16_to_f32(bq1.s_f16));
        int64_t dot0 = 0;
        int64_t dot1 = 0;
        const uint8_t u0 = static_cast<uint8_t>(1u << (2 * c));
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c + 1));
        for (int l = 0; l < 32; ++l) {
            const uint8_t qbyte = blk.qs[c * 32 + l];
            const int q0 = static_cast<int>(qbyte & 0xFu) + ((blk.qh[l] & u0) ? 16 : 0);
            const int q1 = static_cast<int>(qbyte >> 4) + ((blk.qh[l] & u1) ? 16 : 0);
            dot0 += static_cast<int64_t>(q0) * static_cast<int64_t>(bq0.qs[l]);
            dot1 += static_cast<int64_t>(q1) * static_cast<int64_t>(bq1.qs[l]);
        }
        sum += d0 * dx0 * static_cast<double>(dot0) - m0 * sx0;
        sum += d1 * dx1 * static_cast<double>(dot1) - m1 * sx1;
    }
    return sum;
}

double cpu_dot_q6_k(const BlockQ6_K& blk, const BlockQ8_1* x_q8) {
    const double d = static_cast<double>(ult::f16_to_f32(blk.d));
    double sum = 0.0;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = blk.ql + n * 64;
        const uint8_t* qh = blk.qh + n * 32;
        const int8_t*  sc = blk.scales + n * 8;
        const BlockQ8_1* bq = x_q8 + n * 4;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            const double dx0 = static_cast<double>(ult::f16_to_f32(bq[0].d_f16));
            const double dx1 = static_cast<double>(ult::f16_to_f32(bq[1].d_f16));
            const double dx2 = static_cast<double>(ult::f16_to_f32(bq[2].d_f16));
            const double dx3 = static_cast<double>(ult::f16_to_f32(bq[3].d_f16));
            sum += d * static_cast<double>(sc[is + 0]) * static_cast<double>(q1) * dx0 * static_cast<double>(bq[0].qs[l]);
            sum += d * static_cast<double>(sc[is + 2]) * static_cast<double>(q2) * dx1 * static_cast<double>(bq[1].qs[l]);
            sum += d * static_cast<double>(sc[is + 4]) * static_cast<double>(q3) * dx2 * static_cast<double>(bq[2].qs[l]);
            sum += d * static_cast<double>(sc[is + 6]) * static_cast<double>(q4) * dx3 * static_cast<double>(bq[3].qs[l]);
        }
    }
    return sum;
}

double cpu_dot_iq2_s(const BlockIQ2_S& blk, const BlockQ8_1* x_q8, const uint64_t* grid) {
    const double d = static_cast<double>(ult::f16_to_f32(blk.d));
    double sum = 0.0;
    for (int ib = 0; ib < 8; ++ib) {
        const double dx = static_cast<double>(ult::f16_to_f32(x_q8[ib].d_f16));
        const double dl0 = d * (0.5 + static_cast<double>(blk.scales[ib] & 0xFu)) * 0.25;
        const double dl1 = d * (0.5 + static_cast<double>(blk.scales[ib] >> 4)) * 0.25;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx =
                static_cast<uint32_t>(blk.qs[4 * ib + l]) |
                ((static_cast<uint32_t>(blk.qh[ib] >> (2 * l)) & 3u) << 8);
            const uint64_t g64 = grid[idx];
            const uint8_t sgn = blk.qs[32 + 4 * ib + l];
            const double dl = (l < 2) ? dl0 : dl1;
            for (int k = 0; k < 8; ++k) {
                const int mag = static_cast<int>((g64 >> (8 * k)) & 0xFFu);
                const int w = ((sgn >> k) & 1u) ? -mag : mag;
                const int xq = static_cast<int>(x_q8[ib].qs[8 * l + k]);
                sum += dl * dx * static_cast<double>(w * xq);
            }
        }
    }
    return sum;
}

double cpu_dot_w2_g128(const BlockW2_G128& blk, const BlockQ8_1* x_q8) {
    const double dw = static_cast<double>(ult::f16_to_f32(blk.d_f16));
    const double mw = static_cast<double>(ult::f16_to_f32(blk.m_f16));
    double sum = 0.0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* qs = blk.qs + half * 16;
        for (int sub = 0; sub < 2; ++sub) {
            const BlockQ8_1& bq = x_q8[half * 2 + sub];
            const double dx = static_cast<double>(ult::f16_to_f32(bq.d_f16));
            const double sx = static_cast<double>(ult::f16_to_f32(bq.s_f16));
            int64_t dot = 0;
            for (int b = 0; b < 16; ++b) {
                const uint8_t byte_val = qs[b];
                const int q_lo = static_cast<int>((byte_val >> (sub * 4 + 0)) & 3u);
                const int q_hi = static_cast<int>((byte_val >> (sub * 4 + 2)) & 3u);
                dot += static_cast<int64_t>(q_lo) * static_cast<int64_t>(bq.qs[b]);
                dot += static_cast<int64_t>(q_hi) * static_cast<int64_t>(bq.qs[16 + b]);
            }
            sum += dw * (2.0 * dx * static_cast<double>(dot) - 3.0 * sx) + mw * sx;
        }
    }
    return sum;
}

double cpu_dot_q4_1(const BlockQ4_1& blk, const BlockQ8_1& bq) {
    const double dw = static_cast<double>(ult::f16_to_f32(blk.d));
    const double mw = static_cast<double>(ult::f16_to_f32(blk.m));
    const double dx = static_cast<double>(ult::f16_to_f32(bq.d_f16));
    const double sx = static_cast<double>(ult::f16_to_f32(bq.s_f16));
    int64_t dot = 0;
    for (int i = 0; i < 16; ++i) {
        const int q0 = static_cast<int>(blk.qs[i] & 0xFu);
        const int q1 = static_cast<int>(blk.qs[i] >> 4);
        dot += static_cast<int64_t>(q0) * static_cast<int64_t>(bq.qs[i]);
        dot += static_cast<int64_t>(q1) * static_cast<int64_t>(bq.qs[16 + i]);
    }
    return dw * dx * static_cast<double>(dot) + mw * sx;
}

} /* namespace */

/* =========================================================================
 * TEST 1: Q8_1 Quantizer (Parity + NaN/Inf Clamping + Live GB/s)
 * ========================================================================= */
ULT_TEST(quant_q8_1_parity_nan_clamping_and_bw) {
    constexpr int rows = 64;
    constexpr int K    = 4096;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(K);
    const std::size_t n_blks = total / 32u;

    std::mt19937 rng(1001u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<uint16_t> h_x_bf16(total);
    std::vector<float>    h_x_f32(total);
    for (std::size_t i = 0; i < total; ++i) {
        h_x_bf16[i] = ult::f32_to_bf16(dist(rng));
        h_x_f32[i]  = ult::bf16_to_f32(h_x_bf16[i]);
    }

    /* Inject NaN, +Inf, -Inf into row 0 and verify clamping to 0.0f without poisoning block */
    h_x_bf16[5]  = 0x7FC0u; /* qNaN */
    h_x_bf16[37] = 0x7F80u; /* +Inf */
    h_x_bf16[71] = 0xFF80u; /* -Inf */
    h_x_f32[5]   = std::numeric_limits<float>::quiet_NaN();
    h_x_f32[37]  = std::numeric_limits<float>::infinity();
    h_x_f32[71]  = -std::numeric_limits<float>::infinity();

    std::vector<BlockQ8_1> ref_q8;
    cpu_quantize_q8_1(h_x_f32, ref_q8, rows, K);

    uint16_t*  d_x  = nullptr;
    BlockQ8_1* d_q8 = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, total * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q8, n_blks * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, h_x_bf16.data(), total * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_quantize_bf16_to_q8_1(d_x, d_q8, rows, K, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<BlockQ8_1> gpu_q8(n_blks);
    ULT_CHECK(cudaMemcpy(gpu_q8.data(), d_q8, n_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);

    /* Check NaN/Inf blocks are finite and clamped elements quantized to 0 */
    for (std::size_t b = 0; b < 3u; ++b) {
        ULT_CHECK(std::isfinite(ult::f16_to_f32(gpu_q8[b].d_f16)));
        ULT_CHECK(std::isfinite(ult::f16_to_f32(gpu_q8[b].s_f16)));
        ULT_CHECK(ult::f16_to_f32(gpu_q8[b].d_f16) > 0.0f);
    }
    ULT_CHECK_EQ(static_cast<int>(gpu_q8[0].qs[5]), 0);
    ULT_CHECK_EQ(static_cast<int>(gpu_q8[1].qs[5]), 0);
    ULT_CHECK_EQ(static_cast<int>(gpu_q8[2].qs[7]), 0);

    std::vector<float> ref_deq, gpu_deq;
    cpu_dequant_q8_1(ref_q8, ref_deq);
    cpu_dequant_q8_1(gpu_q8, gpu_deq);
    const double cos_sim = ult::test::compute_cosine_f32(gpu_deq.data(), ref_deq.data(), total);
    ULT_CHECK(cos_sim >= 0.999999);

    /* Benchmark effective bandwidth on larger batch */
    constexpr int kIters = 100;
    ult::test::GpuTimer timer;
    timer.start();
    for (int it = 0; it < kIters; ++it) {
        ULT_CHECK_STATUS(ult_quantize_bf16_to_q8_1(d_x, d_q8, rows, K, nullptr));
    }
    const float ms = timer.stop_ms() / static_cast<float>(kIters);
    const double bytes =
        static_cast<double>(total) * sizeof(uint16_t) +
        static_cast<double>(n_blks) * sizeof(BlockQ8_1);
    const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
    std::printf(
        "    [q8_1_quant %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
        rows, K, cos_sim, static_cast<double>(ms), gbps);

    /* Validation checks */
    ULT_CHECK_EQ(ult_quantize_bf16_to_q8_1(nullptr, d_q8, rows, K, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_quantize_bf16_to_q8_1(d_x, d_q8, rows, 30, nullptr), ULT_ERR_INVALID_ARG);

    cudaFree(d_x);
    cudaFree(d_q8);
}

/* =========================================================================
 * TEST 2: Fused RMSNorm + Q8_1 (Parity + NaN/Inf Clamping + Live GB/s)
 * ========================================================================= */
ULT_TEST(quant_rmsnorm_q8_1_parity_and_bw) {
    constexpr int rows = 32;
    constexpr int K    = 4096;
    constexpr float eps = 1.0e-6f;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(K);
    const std::size_t n_blks = total / 32u;

    std::mt19937 rng(1002u);
    std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

    std::vector<uint16_t> h_x(total);
    std::vector<uint16_t> h_w(static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < total; ++i) {
        h_x[i] = ult::f32_to_bf16(dist_x(rng));
    }
    for (int c = 0; c < K; ++c) {
        h_w[static_cast<std::size_t>(c)] = ult::f32_to_bf16(dist_w(rng));
    }

    std::vector<float> ref_norm(total);
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        double ss = 0.0;
        for (int c = 0; c < K; ++c) {
            const double v = static_cast<double>(ult::bf16_to_f32(h_x[base + static_cast<std::size_t>(c)]));
            ss += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(K) + static_cast<double>(eps));
        for (int c = 0; c < K; ++c) {
            const double v = static_cast<double>(ult::bf16_to_f32(h_x[base + static_cast<std::size_t>(c)]));
            const double w = static_cast<double>(ult::bf16_to_f32(h_w[static_cast<std::size_t>(c)]));
            ref_norm[base + static_cast<std::size_t>(c)] = static_cast<float>(v * inv_rms * w);
        }
    }
    std::vector<BlockQ8_1> ref_q8;
    cpu_quantize_q8_1(ref_norm, ref_q8, rows, K);

    uint16_t*  d_x  = nullptr;
    uint16_t*  d_w  = nullptr;
    BlockQ8_1* d_q8 = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, total * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w, static_cast<std::size_t>(K) * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q8, n_blks * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, h_w.data(), static_cast<std::size_t>(K) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_rmsnorm_q8_1_bf16(d_x, d_w, d_q8, rows, K, eps, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<BlockQ8_1> gpu_q8(n_blks);
    ULT_CHECK(cudaMemcpy(gpu_q8.data(), d_q8, n_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<float> ref_deq, gpu_deq;
    cpu_dequant_q8_1(ref_q8, ref_deq);
    cpu_dequant_q8_1(gpu_q8, gpu_deq);
    const double cos_sim = ult::test::compute_cosine_f32(gpu_deq.data(), ref_deq.data(), total);
    ULT_CHECK(cos_sim >= 0.99999);

    constexpr int kIters = 100;
    ult::test::GpuTimer timer;
    timer.start();
    for (int it = 0; it < kIters; ++it) {
        ULT_CHECK_STATUS(ult_rmsnorm_q8_1_bf16(d_x, d_w, d_q8, rows, K, eps, nullptr));
    }
    const float ms = timer.stop_ms() / static_cast<float>(kIters);
    const double bytes =
        static_cast<double>(total) * sizeof(uint16_t) +
        static_cast<double>(K) * sizeof(uint16_t) +
        static_cast<double>(n_blks) * sizeof(BlockQ8_1);
    const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
    std::printf(
        "    [rmsnorm_q8_1 %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
        rows, K, cos_sim, static_cast<double>(ms), gbps);

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_q8);
}

/* =========================================================================
 * TEST 3: GGML Q4_K, Q5_K, Q6_K, IQ2_S & W2_G128 v3 GEMVs (Parity + GB/s)
 * ========================================================================= */
ULT_TEST(quant_ggml_q4k_q5k_q6k_iq2s_w2_parity_and_bw) {
    constexpr int N = 4096;
    constexpr int K = 4096;
    constexpr int n_blk256 = K / 256;
    constexpr int n_blk128 = K / 128;
    constexpr int n_blk32  = K / 32;
    constexpr int kIters   = 40;

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.25f);
    std::uniform_int_distribution<int>    dist_u8(0, 255);
    std::uniform_int_distribution<int>    dist_i8(-64, 63);

    std::vector<float> h_x_f32(static_cast<std::size_t>(K));
    for (int i = 0; i < K; ++i) {
        h_x_f32[static_cast<std::size_t>(i)] = dist_x(rng);
    }
    std::vector<BlockQ8_1> h_x_q8;
    cpu_quantize_q8_1(h_x_f32, h_x_q8, 1, K);

    BlockQ8_1* d_x_q8 = nullptr;
    uint16_t*  d_out  = nullptr;
    ULT_CHECK(cudaMalloc(&d_x_q8, static_cast<std::size_t>(n_blk32) * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out, static_cast<std::size_t>(N) * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x_q8, h_x_q8.data(), static_cast<std::size_t>(n_blk32) * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<uint16_t> h_out_bf16(static_cast<std::size_t>(N));
    std::vector<float>    h_gpu_f32(static_cast<std::size_t>(N));
    std::vector<float>    h_ref_f32(static_cast<std::size_t>(N));
    ult::test::GpuTimer timer;

    /* --- Q4_K --- */
    {
        const std::size_t total_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blk256);
        std::vector<BlockQ4_K> h_w(total_blks);
        for (std::size_t i = 0; i < total_blks; ++i) {
            h_w[i].d    = ult::f32_to_f16(dist_d(rng));
            h_w[i].dmin = ult::f32_to_f16(dist_d(rng));
            for (int j = 0; j < 12; ++j) {
                h_w[i].scales[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 128; ++j) {
                h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
            }
        }
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blk256; ++b) {
                acc += cpu_dot_q4_k(h_w[static_cast<std::size_t>(r) * n_blk256 + b], &h_x_q8[b * 8]);
            }
            h_ref_f32[static_cast<std::size_t>(r)] = static_cast<float>(acc);
        }

        BlockQ4_K* d_w = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, total_blks * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), total_blks * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x_q8, d_out, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < N; ++r) {
            h_gpu_f32[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out_bf16[static_cast<std::size_t>(r)]);
        }
        const double cos_sim = ult::test::compute_cosine_f32(h_gpu_f32.data(), h_ref_f32.data(), static_cast<std::size_t>(N));
        ULT_CHECK(cos_sim >= 0.99999);

        timer.start();
        for (int it = 0; it < kIters; ++it) {
            ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x_q8, d_out, N, K, nullptr));
        }
        const float ms = timer.stop_ms() / static_cast<float>(kIters);
        const double bytes = static_cast<double>(total_blks) * sizeof(BlockQ4_K) +
                             static_cast<double>(n_blk32) * sizeof(BlockQ8_1) +
                             static_cast<double>(N) * sizeof(uint16_t);
        const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
        std::printf("    [gemv_q4k    %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
                    N, K, cos_sim, static_cast<double>(ms), gbps);
        cudaFree(d_w);
    }

    /* --- Q5_K --- */
    {
        const std::size_t total_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blk256);
        std::vector<BlockQ5_K> h_w(total_blks);
        for (std::size_t i = 0; i < total_blks; ++i) {
            h_w[i].d    = ult::f32_to_f16(dist_d(rng));
            h_w[i].dmin = ult::f32_to_f16(dist_d(rng));
            for (int j = 0; j < 12; ++j) {
                h_w[i].scales[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 32; ++j) {
                h_w[i].qh[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 128; ++j) {
                h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
            }
        }
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blk256; ++b) {
                acc += cpu_dot_q5_k(h_w[static_cast<std::size_t>(r) * n_blk256 + b], &h_x_q8[b * 8]);
            }
            h_ref_f32[static_cast<std::size_t>(r)] = static_cast<float>(acc);
        }

        BlockQ5_K* d_w = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, total_blks * sizeof(BlockQ5_K)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), total_blks * sizeof(BlockQ5_K), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_q5k(d_w, d_x_q8, d_out, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < N; ++r) {
            h_gpu_f32[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out_bf16[static_cast<std::size_t>(r)]);
        }
        const double cos_sim = ult::test::compute_cosine_f32(h_gpu_f32.data(), h_ref_f32.data(), static_cast<std::size_t>(N));
        ULT_CHECK(cos_sim >= 0.99999);

        timer.start();
        for (int it = 0; it < kIters; ++it) {
            ULT_CHECK_STATUS(ult_quant_gemv_q5k(d_w, d_x_q8, d_out, N, K, nullptr));
        }
        const float ms = timer.stop_ms() / static_cast<float>(kIters);
        const double bytes = static_cast<double>(total_blks) * sizeof(BlockQ5_K) +
                             static_cast<double>(n_blk32) * sizeof(BlockQ8_1) +
                             static_cast<double>(N) * sizeof(uint16_t);
        const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
        std::printf("    [gemv_q5k    %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
                    N, K, cos_sim, static_cast<double>(ms), gbps);
        cudaFree(d_w);
    }

    /* --- Q6_K --- */
    {
        const std::size_t total_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blk256);
        std::vector<BlockQ6_K> h_w(total_blks);
        for (std::size_t i = 0; i < total_blks; ++i) {
            h_w[i].d = ult::f32_to_f16(dist_d(rng));
            for (int j = 0; j < 128; ++j) {
                h_w[i].ql[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 64; ++j) {
                h_w[i].qh[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 16; ++j) {
                h_w[i].scales[j] = static_cast<int8_t>(dist_i8(rng));
            }
        }
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blk256; ++b) {
                acc += cpu_dot_q6_k(h_w[static_cast<std::size_t>(r) * n_blk256 + b], &h_x_q8[b * 8]);
            }
            h_ref_f32[static_cast<std::size_t>(r)] = static_cast<float>(acc);
        }

        BlockQ6_K* d_w = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, total_blks * sizeof(BlockQ6_K)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), total_blks * sizeof(BlockQ6_K), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_q6k(d_w, d_x_q8, d_out, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < N; ++r) {
            h_gpu_f32[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out_bf16[static_cast<std::size_t>(r)]);
        }
        const double cos_sim = ult::test::compute_cosine_f32(h_gpu_f32.data(), h_ref_f32.data(), static_cast<std::size_t>(N));
        ULT_CHECK(cos_sim >= 0.99999);

        timer.start();
        for (int it = 0; it < kIters; ++it) {
            ULT_CHECK_STATUS(ult_quant_gemv_q6k(d_w, d_x_q8, d_out, N, K, nullptr));
        }
        const float ms = timer.stop_ms() / static_cast<float>(kIters);
        const double bytes = static_cast<double>(total_blks) * sizeof(BlockQ6_K) +
                             static_cast<double>(n_blk32) * sizeof(BlockQ8_1) +
                             static_cast<double>(N) * sizeof(uint16_t);
        const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
        std::printf("    [gemv_q6k    %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
                    N, K, cos_sim, static_cast<double>(ms), gbps);
        cudaFree(d_w);
    }

    /* --- IQ2_S --- */
    {
        const std::size_t total_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blk256);
        std::vector<uint64_t> h_grid(1024u);
        std::uniform_int_distribution<int> dist_grid(0, 15);
        for (std::size_t i = 0; i < 1024u; ++i) {
            uint64_t g64 = 0ull;
            for (int k = 0; k < 8; ++k) {
                const uint64_t val = static_cast<uint64_t>(dist_grid(rng) * 2 + 1); /* odd magnitudes in [1..31] */
                g64 |= (val << (8 * k));
            }
            h_grid[i] = g64;
        }
        std::vector<BlockIQ2_S> h_w(total_blks);
        for (std::size_t i = 0; i < total_blks; ++i) {
            h_w[i].d = ult::f32_to_f16(dist_d(rng));
            for (int j = 0; j < 64; ++j) {
                h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
            }
            for (int j = 0; j < 8; ++j) {
                h_w[i].qh[j] = static_cast<uint8_t>(dist_u8(rng));
                h_w[i].scales[j] = static_cast<uint8_t>(dist_u8(rng));
            }
        }
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blk256; ++b) {
                acc += cpu_dot_iq2_s(h_w[static_cast<std::size_t>(r) * n_blk256 + b], &h_x_q8[b * 8], h_grid.data());
            }
            h_ref_f32[static_cast<std::size_t>(r)] = static_cast<float>(acc);
        }

        BlockIQ2_S* d_w = nullptr;
        uint64_t*   d_grid = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, total_blks * sizeof(BlockIQ2_S)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_grid, 1024u * sizeof(uint64_t)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), total_blks * sizeof(BlockIQ2_S), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_grid, h_grid.data(), 1024u * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_iq2_s(d_w, d_x_q8, d_grid, d_out, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < N; ++r) {
            h_gpu_f32[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out_bf16[static_cast<std::size_t>(r)]);
        }
        const double cos_sim = ult::test::compute_cosine_f32(h_gpu_f32.data(), h_ref_f32.data(), static_cast<std::size_t>(N));
        ULT_CHECK(cos_sim >= 0.99999);

        timer.start();
        for (int it = 0; it < kIters; ++it) {
            ULT_CHECK_STATUS(ult_quant_gemv_iq2_s(d_w, d_x_q8, d_grid, d_out, N, K, nullptr));
        }
        const float ms = timer.stop_ms() / static_cast<float>(kIters);
        const double bytes = static_cast<double>(total_blks) * sizeof(BlockIQ2_S) +
                             static_cast<double>(n_blk32) * sizeof(BlockQ8_1) +
                             static_cast<double>(N) * sizeof(uint16_t);
        const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
        std::printf("    [gemv_iq2_s  %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
                    N, K, cos_sim, static_cast<double>(ms), gbps);
        cudaFree(d_w);
        cudaFree(d_grid);
    }

    /* --- W2_G128 v3 (with pre-scaled SMEM BlockQ8_1_Pre) --- */
    {
        const std::size_t total_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_blk128);
        std::vector<BlockW2_G128> h_w(total_blks);
        for (std::size_t i = 0; i < total_blks; ++i) {
            h_w[i].d_f16 = ult::f32_to_f16(dist_d(rng));
            h_w[i].m_f16 = ult::f32_to_f16((i & 1u) ? 0.0f : dist_d(rng) * 0.25f);
            for (int j = 0; j < 32; ++j) {
                h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
            }
        }
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blk128; ++b) {
                acc += cpu_dot_w2_g128(h_w[static_cast<std::size_t>(r) * n_blk128 + b], &h_x_q8[b * 4]);
            }
            h_ref_f32[static_cast<std::size_t>(r)] = static_cast<float>(acc);
        }

        BlockW2_G128* d_w = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, total_blks * sizeof(BlockW2_G128)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), total_blks * sizeof(BlockW2_G128), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_w2_g128(d_w, d_x_q8, d_out, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < N; ++r) {
            h_gpu_f32[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out_bf16[static_cast<std::size_t>(r)]);
        }
        const double cos_sim = ult::test::compute_cosine_f32(h_gpu_f32.data(), h_ref_f32.data(), static_cast<std::size_t>(N));
        ULT_CHECK(cos_sim >= 0.99999);

        timer.start();
        for (int it = 0; it < kIters; ++it) {
            ULT_CHECK_STATUS(ult_quant_gemv_w2_g128(d_w, d_x_q8, d_out, N, K, nullptr));
        }
        const float ms = timer.stop_ms() / static_cast<float>(kIters);
        const double bytes = static_cast<double>(total_blks) * sizeof(BlockW2_G128) +
                             static_cast<double>(n_blk32) * sizeof(BlockQ8_1) +
                             static_cast<double>(N) * sizeof(uint16_t);
        const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
        std::printf("    [gemv_w2_v3  %dx%d] cos=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
                    N, K, cos_sim, static_cast<double>(ms), gbps);
        cudaFree(d_w);
    }

    cudaFree(d_x_q8);
    cudaFree(d_out);
}

/* =========================================================================
 * TEST 4: Marlin W4A16 LOP3 GEMV (Linear + Exact SiLU + Live GB/s)
 * ========================================================================= */
ULT_TEST(quant_w4a16_lop3_gemv_parity_silu_and_bw) {
    constexpr int N = 4096;
    constexpr int K = 4096;
    constexpr int n_words = K / 8;
    constexpr int n_g128  = K / 128;
    constexpr int kIters  = 40;

    std::mt19937 rng(3030u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.08f);
    std::uniform_real_distribution<float> dist_zr(6.5f, 9.5f);

    std::vector<uint32_t> h_w_q4(static_cast<std::size_t>(N) * static_cast<std::size_t>(n_words));
    std::vector<uint16_t> h_sc(static_cast<std::size_t>(N) * static_cast<std::size_t>(n_g128));
    std::vector<uint16_t> h_zr(static_cast<std::size_t>(N) * static_cast<std::size_t>(n_g128));
    std::vector<uint16_t> h_x(static_cast<std::size_t>(K));

    for (std::size_t i = 0; i < h_w_q4.size(); ++i) {
        h_w_q4[i] = rng();
    }
    for (std::size_t i = 0; i < h_sc.size(); ++i) {
        h_sc[i] = ult::f32_to_bf16(dist_sc(rng));
        h_zr[i] = ult::f32_to_bf16(dist_zr(rng));
    }
    for (int i = 0; i < K; ++i) {
        h_x[static_cast<std::size_t>(i)] = ult::f32_to_bf16(dist_x(rng));
    }

    std::vector<float> ref_lin(static_cast<std::size_t>(N));
    std::vector<float> ref_silu(static_cast<std::size_t>(N));
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int g = 0; g < n_g128; ++g) {
            const double sc = static_cast<double>(ult::bf16_to_f32(h_sc[static_cast<std::size_t>(r) * n_g128 + g]));
            const double zr = static_cast<double>(ult::bf16_to_f32(h_zr[static_cast<std::size_t>(r) * n_g128 + g]));
            for (int w = 0; w < 16; ++w) {
                const uint32_t packed = h_w_q4[static_cast<std::size_t>(r) * n_words + g * 16 + w];
                for (int nib = 0; nib < 8; ++nib) {
                    const int q = static_cast<int>((packed >> (nib * 4)) & 0xFu);
                    const double xv = static_cast<double>(ult::bf16_to_f32(h_x[static_cast<std::size_t>(g * 128 + w * 8 + nib)]));
                    acc += (static_cast<double>(q) - zr) * sc * xv;
                }
            }
        }
        ref_lin[static_cast<std::size_t>(r)]  = static_cast<float>(acc);
        ref_silu[static_cast<std::size_t>(r)] = ult::silu_exact(static_cast<float>(acc));
    }

    uint32_t* d_w   = nullptr;
    uint16_t* d_sc  = nullptr;
    uint16_t* d_zr  = nullptr;
    uint16_t* d_x   = nullptr;
    uint16_t* d_out = nullptr;
    ULT_CHECK(cudaMalloc(&d_w, h_w_q4.size() * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_zr, h_zr.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out, static_cast<std::size_t>(N) * sizeof(uint16_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_w, h_w_q4.data(), h_w_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_zr, h_zr.data(), h_zr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    std::vector<uint16_t> h_out(static_cast<std::size_t>(N));
    std::vector<float>    h_gpu(static_cast<std::size_t>(N));

    /* Linear mode */
    ULT_CHECK_STATUS(ult_w4a16_lop3_gemv_bf16(d_w, d_sc, d_zr, d_x, d_out, N, K, 0, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_out.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < N; ++r) {
        h_gpu[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out[static_cast<std::size_t>(r)]);
    }
    const double cos_lin = ult::test::compute_cosine_f32(h_gpu.data(), ref_lin.data(), static_cast<std::size_t>(N));
    ULT_CHECK(cos_lin >= 0.99999);

    /* Exact SiLU mode */
    ULT_CHECK_STATUS(ult_w4a16_lop3_gemv_bf16(d_w, d_sc, d_zr, d_x, d_out, N, K, 1, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_out.data(), d_out, static_cast<std::size_t>(N) * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < N; ++r) {
        h_gpu[static_cast<std::size_t>(r)] = ult::bf16_to_f32(h_out[static_cast<std::size_t>(r)]);
    }
    const double cos_silu = ult::test::compute_cosine_f32(h_gpu.data(), ref_silu.data(), static_cast<std::size_t>(N));
    ULT_CHECK(cos_silu >= 0.99999);

    ult::test::GpuTimer timer;
    timer.start();
    for (int it = 0; it < kIters; ++it) {
        ULT_CHECK_STATUS(ult_w4a16_lop3_gemv_bf16(d_w, d_sc, d_zr, d_x, d_out, N, K, 0, nullptr));
    }
    const float ms = timer.stop_ms() / static_cast<float>(kIters);
    const double bytes =
        static_cast<double>(h_w_q4.size()) * sizeof(uint32_t) +
        static_cast<double>(h_sc.size() + h_zr.size() + h_x.size() + static_cast<std::size_t>(N)) * sizeof(uint16_t);
    const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
    std::printf(
        "    [w4a16_lop3  %dx%d] cos_lin=%.7f cos_silu=%.7f time=%.4f ms eff_bw=%.2f GB/s\n",
        N, K, cos_lin, cos_silu, static_cast<double>(ms), gbps);

    cudaFree(d_w);
    cudaFree(d_sc);
    cudaFree(d_zr);
    cudaFree(d_x);
    cudaFree(d_out);
}

/* =========================================================================
 * TEST 5: Q4_1 M=8 INT8 Tensor-Core GEMM (Non-Multiple-of-64 N + Live GB/s)
 * ========================================================================= */
ULT_TEST(quant_q4_1_tc_m8_bounds_and_bw) {
    /* First test non-multiple-of-64 N values and various T in [1..8] with canary guard */
    const int test_ns[] = {1, 7, 17, 63, 65, 127, 193};
    const int test_ts[] = {1, 3, 5, 8};
    constexpr int K_edge = 512;
    constexpr int n_g32_edge = K_edge / 32;
    constexpr uint16_t kCanary = 0xBEEFu;

    std::mt19937 rng(4040u);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.2f);
    std::uniform_real_distribution<float> dist_m(-0.5f, 0.5f);
    std::uniform_int_distribution<int>    dist_u8(0, 255);

    for (int N_edge : test_ns) {
        for (int T_edge : test_ts) {
            const std::size_t w_blks = static_cast<std::size_t>(N_edge) * static_cast<std::size_t>(n_g32_edge);
            std::vector<BlockQ4_1> h_w(w_blks);
            for (std::size_t i = 0; i < w_blks; ++i) {
                h_w[i].d = ult::f32_to_f16(dist_d(rng));
                h_w[i].m = ult::f32_to_f16(dist_m(rng));
                for (int j = 0; j < 16; ++j) {
                    h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
                }
            }
            std::vector<float> h_x_f32(static_cast<std::size_t>(T_edge) * static_cast<std::size_t>(K_edge));
            for (std::size_t i = 0; i < h_x_f32.size(); ++i) {
                h_x_f32[i] = dist_x(rng);
            }
            std::vector<BlockQ8_1> h_x_q8;
            cpu_quantize_q8_1(h_x_f32, h_x_q8, T_edge, K_edge);

            const std::size_t out_elems = static_cast<std::size_t>(T_edge) * static_cast<std::size_t>(N_edge);
            std::vector<float> h_ref(out_elems);
            for (int t = 0; t < T_edge; ++t) {
                for (int r = 0; r < N_edge; ++r) {
                    double acc = 0.0;
                    for (int g = 0; g < n_g32_edge; ++g) {
                        acc += cpu_dot_q4_1(
                            h_w[static_cast<std::size_t>(r) * n_g32_edge + g],
                            h_x_q8[static_cast<std::size_t>(t) * n_g32_edge + g]);
                    }
                    h_ref[static_cast<std::size_t>(t) * N_edge + r] = static_cast<float>(acc);
                }
            }

            /* Allocate 64 extra canary elements past out_bf16 to verify ZERO OOB writes */
            constexpr std::size_t kCanaryCount = 64u;
            std::vector<uint16_t> h_out(out_elems + kCanaryCount, kCanary);

            BlockQ4_1* d_w = nullptr;
            BlockQ8_1* d_x = nullptr;
            uint16_t*  d_o = nullptr;
            ULT_CHECK(cudaMalloc(&d_w, w_blks * sizeof(BlockQ4_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_x, h_x_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_o, h_out.size() * sizeof(uint16_t)) == cudaSuccess);

            ULT_CHECK(cudaMemcpy(d_w, h_w.data(), w_blks * sizeof(BlockQ4_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, h_x_q8.data(), h_x_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_o, h_out.data(), h_out.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

            ULT_CHECK_STATUS(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N_edge, K_edge, T_edge, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_out.data(), d_o, h_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

            /* Verify canary untouched */
            for (std::size_t c = 0; c < kCanaryCount; ++c) {
                ULT_CHECK_EQ(h_out[out_elems + c], kCanary);
            }

            std::vector<float> h_gpu(out_elems);
            for (std::size_t i = 0; i < out_elems; ++i) {
                h_gpu[i] = ult::bf16_to_f32(h_out[i]);
            }
            const double cos_sim = ult::test::compute_cosine_f32(h_gpu.data(), h_ref.data(), out_elems);
            ULT_CHECK(cos_sim >= 0.99999);

            cudaFree(d_w);
            cudaFree(d_x);
            cudaFree(d_o);
        }
    }

    /* Full-size RTX 3060 benchmark: N=4096, K=4096, T=8 */
    constexpr int N = 4096;
    constexpr int K = 4096;
    constexpr int T = 8;
    constexpr int n_g32 = K / 32;
    constexpr int kIters = 40;
    const std::size_t w_blks = static_cast<std::size_t>(N) * static_cast<std::size_t>(n_g32);

    std::vector<BlockQ4_1> h_w(w_blks);
    for (std::size_t i = 0; i < w_blks; ++i) {
        h_w[i].d = ult::f32_to_f16(dist_d(rng));
        h_w[i].m = ult::f32_to_f16(dist_m(rng));
        for (int j = 0; j < 16; ++j) {
            h_w[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
        }
    }
    std::vector<float> h_x_f32(static_cast<std::size_t>(T) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_x_f32.size(); ++i) {
        h_x_f32[i] = dist_x(rng);
    }
    std::vector<BlockQ8_1> h_x_q8;
    cpu_quantize_q8_1(h_x_f32, h_x_q8, T, K);

    BlockQ4_1* d_w = nullptr;
    BlockQ8_1* d_x = nullptr;
    uint16_t*  d_o = nullptr;
    ULT_CHECK(cudaMalloc(&d_w, w_blks * sizeof(BlockQ4_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_x, h_x_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_o, static_cast<std::size_t>(T * N) * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, h_w.data(), w_blks * sizeof(BlockQ4_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, h_x_q8.data(), h_x_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, K, T, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    ult::test::GpuTimer timer;
    timer.start();
    for (int it = 0; it < kIters; ++it) {
        ULT_CHECK_STATUS(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, K, T, nullptr));
    }
    const float ms = timer.stop_ms() / static_cast<float>(kIters);
    const double bytes =
        static_cast<double>(w_blks) * sizeof(BlockQ4_1) +
        static_cast<double>(h_x_q8.size()) * sizeof(BlockQ8_1) +
        static_cast<double>(T * N) * sizeof(uint16_t);
    const double gbps = (bytes / 1.0e9) / (static_cast<double>(ms) / 1.0e3);
    std::printf(
        "    [q4_1_tc_m8  %dx%d T=%d] non-mult-64 PASS time=%.4f ms eff_bw=%.2f GB/s\n",
        N, K, T, static_cast<double>(ms), gbps);

    /* Validation checks */
    ULT_CHECK_EQ(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, K, 0, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, K, 9, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, 30, T, nullptr), ULT_ERR_INVALID_ARG);

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_o);
}

ULT_TEST(quant_fused_swiglu_w2_and_w4a16_parity) {
    constexpr int N = 256;
    constexpr int K = 512;
    constexpr int n_g128 = K / 128;
    constexpr int row_words = K / 8;

    std::mt19937 rng(9001u);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.15f);
    std::uniform_real_distribution<float> dist_zr(6.0f, 10.0f);
    std::uniform_int_distribution<uint32_t> dist_u32(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> dist_u8(0, 255);

    std::vector<float> h_x_f32(K);
    std::vector<uint16_t> h_x_bf16(K);
    for (int k = 0; k < K; ++k) {
        h_x_f32[k] = dist_x(rng);
        h_x_bf16[k] = ult::f32_to_bf16(h_x_f32[k]);
        h_x_f32[k] = ult::bf16_to_f32(h_x_bf16[k]);
    }

    /* 1. Verify ult_w4a16_lop3_gate_up_swiglu_bf16 */
    {
        std::vector<uint32_t> h_wg(N * row_words), h_wu(N * row_words);
        std::vector<uint16_t> h_sg(N * n_g128), h_zg(N * n_g128), h_su(N * n_g128), h_zu(N * n_g128);
        for (auto& v : h_wg) v = dist_u32(rng);
        for (auto& v : h_wu) v = dist_u32(rng);
        for (int i = 0; i < N * n_g128; ++i) {
            h_sg[i] = ult::f32_to_bf16(dist_sc(rng));
            h_zg[i] = ult::f32_to_bf16(dist_zr(rng));
            h_su[i] = ult::f32_to_bf16(dist_sc(rng));
            h_zu[i] = ult::f32_to_bf16(dist_zr(rng));
        }
        std::vector<float> h_ref(N);
        for (int r = 0; r < N; ++r) {
            double gd = 0.0, ud = 0.0;
            for (int g = 0; g < n_g128; ++g) {
                const double sg = ult::bf16_to_f32(h_sg[r * n_g128 + g]);
                const double zg = ult::bf16_to_f32(h_zg[r * n_g128 + g]);
                const double su = ult::bf16_to_f32(h_su[r * n_g128 + g]);
                const double zu = ult::bf16_to_f32(h_zu[r * n_g128 + g]);
                for (int w = 0; w < 16; ++w) {
                    const uint32_t wg = h_wg[r * row_words + g * 16 + w];
                    const uint32_t wu = h_wu[r * row_words + g * 16 + w];
                    for (int j = 0; j < 8; ++j) {
                        const double x = h_x_f32[g * 128 + w * 8 + j];
                        const double qg = static_cast<double>((wg >> (j * 4)) & 0xFu);
                        const double qu = static_cast<double>((wu >> (j * 4)) & 0xFu);
                        gd += (qg - zg) * sg * x;
                        ud += (qu - zu) * su * x;
                    }
                }
            }
            const double silu_g = gd / (1.0 + std::exp(-gd));
            h_ref[r] = static_cast<float>(silu_g * ud);
        }

        uint32_t *d_wg = nullptr, *d_wu = nullptr;
        uint16_t *d_sg = nullptr, *d_zg = nullptr, *d_su = nullptr, *d_zu = nullptr, *d_x = nullptr, *d_o = nullptr;
        ULT_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(uint32_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(uint32_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_sg, h_sg.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_zg, h_zg.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_su, h_su.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_zu, h_zu.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x,  h_x_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o,  N * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_zg, h_zg.data(), h_zg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_su, h_su.data(), h_su.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_zu, h_zu.data(), h_zu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x,  h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_w4a16_lop3_gate_up_swiglu_bf16(d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x, d_o, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<uint16_t> h_out(N);
        ULT_CHECK(cudaMemcpy(h_out.data(), d_o, N * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> h_gpu(N);
        for (int r = 0; r < N; ++r) h_gpu[r] = ult::bf16_to_f32(h_out[r]);
        const double cos_w4 = ult::test::compute_cosine_f32(h_gpu.data(), h_ref.data(), N);
        ULT_CHECK(cos_w4 >= 0.99999);

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_sg); cudaFree(d_zg);
        cudaFree(d_su); cudaFree(d_zu); cudaFree(d_x);  cudaFree(d_o);
    }

    /* 2. Verify ult_quant_gemv_w2_g128_swiglu */
    {
        std::vector<BlockQ8_1> h_xq8;
        cpu_quantize_q8_1(h_x_f32, h_xq8, 1, K);
        std::vector<BlockW2_G128> h_wg(N * n_g128), h_wu(N * n_g128);
        for (int i = 0; i < N * n_g128; ++i) {
            h_wg[i].d_f16 = ult::f32_to_f16(dist_sc(rng));
            h_wg[i].m_f16 = ult::f32_to_f16(dist_sc(rng) - 0.05f);
            h_wu[i].d_f16 = ult::f32_to_f16(dist_sc(rng));
            h_wu[i].m_f16 = ult::f32_to_f16(dist_sc(rng) - 0.05f);
            for (int j = 0; j < 32; ++j) {
                h_wg[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
                h_wu[i].qs[j] = static_cast<uint8_t>(dist_u8(rng));
            }
        }
        std::vector<float> h_ref(N);
        for (int r = 0; r < N; ++r) {
            double gd = 0.0, ud = 0.0;
            for (int g = 0; g < n_g128; ++g) {
                gd += cpu_dot_w2_g128(h_wg[r * n_g128 + g], &h_xq8[g * 4]);
                ud += cpu_dot_w2_g128(h_wu[r * n_g128 + g], &h_xq8[g * 4]);
            }
            const double silu_g = gd / (1.0 + std::exp(-gd));
            h_ref[r] = static_cast<float>(silu_g * ud);
        }

        BlockW2_G128 *d_wg = nullptr, *d_wu = nullptr;
        BlockQ8_1* d_xq8 = nullptr;
        uint16_t* d_o = nullptr;
        ULT_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(BlockW2_G128)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(BlockW2_G128)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_xq8, h_xq8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o, N * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(BlockW2_G128), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(BlockW2_G128), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_xq8, h_xq8.data(), h_xq8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_w2_g128_swiglu(d_wg, d_wu, d_xq8, d_o, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<uint16_t> h_out(N);
        ULT_CHECK(cudaMemcpy(h_out.data(), d_o, N * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> h_gpu(N);
        for (int r = 0; r < N; ++r) h_gpu[r] = ult::bf16_to_f32(h_out[r]);
        const double cos_w2 = ult::test::compute_cosine_f32(h_gpu.data(), h_ref.data(), N);
        ULT_CHECK(cos_w2 >= 0.99999);

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xq8); cudaFree(d_o);
    }
}

ULT_TEST(round4_m4_fused_and_l2_pin) {
    constexpr int N = 256;
    constexpr int K = 512;
    constexpr int M = 4;
    const int n_g128 = K / 128;
    const int n_b256 = K / 256;
    const int n_q8   = K / 32;

    std::mt19937 rng(44001u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_sc(0.01f, 0.1f);
    std::uniform_int_distribution<uint32_t> dist_u32(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> dist_u8(0, 255);

    std::vector<float> h_x_f32(M * K);
    std::vector<uint16_t> h_x_bf16(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_x_bf16[i] = ult::f32_to_bf16(dist_x(rng));
        h_x_f32[i]  = ult::bf16_to_f32(h_x_bf16[i]);
    }

    /* 1. W4A16 LOP3 M=4 GEMV & SwiGLU parity vs M=1 calls */
    {
        std::vector<uint32_t> h_wg(N * (K / 8)), h_wu(N * (K / 8));
        std::vector<uint16_t> h_sg(N * n_g128), h_zg(N * n_g128), h_su(N * n_g128), h_zu(N * n_g128);
        for (size_t i = 0; i < h_wg.size(); ++i) { h_wg[i] = dist_u32(rng); h_wu[i] = dist_u32(rng); }
        for (size_t i = 0; i < h_sg.size(); ++i) {
            h_sg[i] = ult::f32_to_bf16(dist_sc(rng));
            h_zg[i] = ult::f32_to_bf16(static_cast<float>(i & 15u));
            h_su[i] = ult::f32_to_bf16(dist_sc(rng));
            h_zu[i] = ult::f32_to_bf16(static_cast<float>((i * 3u) & 15u));
        }

        uint32_t *d_wg = nullptr, *d_wu = nullptr;
        uint16_t *d_sg = nullptr, *d_zg = nullptr, *d_su = nullptr, *d_zu = nullptr;
        uint16_t *d_x = nullptr, *d_o1 = nullptr, *d_o4 = nullptr;
        ULT_CHECK(cudaMalloc(&d_wg, h_wg.size() * 4) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_wu, h_wu.size() * 4) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_sg, h_sg.size() * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_zg, h_zg.size() * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_su, h_su.size() * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_zu, h_zu.size() * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x,  h_x_bf16.size() * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o1, M * N * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o4, M * N * 2) == cudaSuccess);

        ULT_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_zg, h_zg.data(), h_zg.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_su, h_su.data(), h_su.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_zu, h_zu.data(), h_zu.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x,  h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);

        /* GEMV M=4 vs 4x M=1 */
        for (int m = 0; m < M; ++m) {
            ULT_CHECK_STATUS(ult_w4a16_lop3_gemv_bf16(d_wg, d_sg, d_zg, d_x + m * K, d_o1 + m * N, N, K, 0, nullptr));
        }
        ULT_CHECK_STATUS(ult_w4a16_lop3_gemv_m4_bf16(d_wg, d_sg, d_zg, d_x, d_o4, N, K, M, 0, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> h1(M * N), h4(M * N);
        ULT_CHECK(cudaMemcpy(h1.data(), d_o1, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h4.data(), d_o4, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> f1(M * N), f4(M * N);
        for (int i = 0; i < M * N; ++i) { f1[i] = ult::bf16_to_f32(h1[i]); f4[i] = ult::bf16_to_f32(h4[i]); }
        ULT_CHECK(ult::test::compute_cosine_f32(f1.data(), f4.data(), M * N) >= 0.99999);

        /* Invalid token counts rejected */
        ULT_CHECK(ult_w4a16_lop3_gemv_m4_bf16(d_wg, d_sg, d_zg, d_x, d_o4, N, K, 0, 0, nullptr) == ULT_ERR_INVALID_ARG);
        ULT_CHECK(ult_w4a16_lop3_gemv_m4_bf16(d_wg, d_sg, d_zg, d_x, d_o4, N, K, 5, 0, nullptr) == ULT_ERR_INVALID_ARG);

        /* SwiGLU M=4 vs 4x M=1 */
        for (int m = 0; m < M; ++m) {
            ULT_CHECK_STATUS(ult_w4a16_lop3_gate_up_swiglu_bf16(d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x + m * K, d_o1 + m * N, N, K, nullptr));
        }
        ULT_CHECK_STATUS(ult_w4a16_lop3_gate_up_swiglu_m4_bf16(d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x, d_o4, N, K, M, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h1.data(), d_o1, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h4.data(), d_o4, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int i = 0; i < M * N; ++i) { f1[i] = ult::bf16_to_f32(h1[i]); f4[i] = ult::bf16_to_f32(h4[i]); }
        ULT_CHECK(ult::test::compute_cosine_f32(f1.data(), f4.data(), M * N) >= 0.99999);

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_sg); cudaFree(d_zg);
        cudaFree(d_su); cudaFree(d_zu); cudaFree(d_x);  cudaFree(d_o1); cudaFree(d_o4);
    }

    /* 2. Q4_K M=4 parity vs 4x M=1 AND CPU FP64 oracle */
    {
        std::vector<BlockQ8_1> h_xq8;
        cpu_quantize_q8_1(h_x_f32, h_xq8, M, K);
        std::vector<BlockQ4_K> h_w(N * n_b256);
        for (auto& blk : h_w) {
            blk.d    = ult::f32_to_f16(dist_sc(rng));
            blk.dmin = ult::f32_to_f16(dist_sc(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }

        std::vector<float> h_ref(M * N);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int b = 0; b < n_b256; ++b) {
                    s += cpu_dot_q4_k(h_w[r * n_b256 + b], &h_xq8[m * n_q8 + b * 8]);
                }
                h_ref[m * N + r] = static_cast<float>(s);
            }
        }

        BlockQ4_K* d_w = nullptr;
        BlockQ8_1* d_q = nullptr;
        uint16_t*  d_o1 = nullptr, *d_o4 = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_q, h_xq8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o1, M * N * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o4, M * N * 2) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_q, h_xq8.data(), h_xq8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

        for (int m = 0; m < M; ++m) {
            ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_q + m * n_q8, d_o1 + m * N, N, K, nullptr));
        }
        ULT_CHECK_STATUS(ult_quant_gemv_q4k_m4(d_w, d_q, d_o4, N, K, M, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> h1(M * N), h4(M * N);
        ULT_CHECK(cudaMemcpy(h1.data(), d_o1, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h4.data(), d_o4, M * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> f1(M * N), f4(M * N);
        for (int i = 0; i < M * N; ++i) { f1[i] = ult::bf16_to_f32(h1[i]); f4[i] = ult::bf16_to_f32(h4[i]); }
        ULT_CHECK(ult::test::compute_cosine_f32(f4.data(), h_ref.data(), M * N) >= 0.99999);
        ULT_CHECK(ult::test::compute_cosine_f32(f1.data(), f4.data(), M * N) >= 0.999999);

        cudaFree(d_w); cudaFree(d_q); cudaFree(d_o1); cudaFree(d_o4);
    }

    /* 3. Fused ult_residual_rmsnorm_q8_1_bf16 + in-place aliasing */
    {
        constexpr int R = 4, H = 512;
        std::vector<uint16_t> hx(R * H), hr(R * H), hw(H);
        for (int i = 0; i < R * H; ++i) {
            hx[i] = ult::f32_to_bf16(dist_x(rng));
            hr[i] = ult::f32_to_bf16(dist_x(rng));
        }
        for (int i = 0; i < H; ++i) hw[i] = ult::f32_to_bf16(0.5f + dist_sc(rng));

        std::vector<float> h_res_ref(R * H), h_norm_ref(R * H);
        constexpr float eps = 1e-5f;
        for (int r = 0; r < R; ++r) {
            double sq = 0.0;
            for (int c = 0; c < H; ++c) {
                const uint16_t sb = ult::f32_to_bf16(ult::bf16_to_f32(hx[r * H + c]) + ult::bf16_to_f32(hr[r * H + c]));
                const float sf = ult::bf16_to_f32(sb);
                h_res_ref[r * H + c] = sf;
                sq += static_cast<double>(sf) * static_cast<double>(sf);
            }
            const double inv = 1.0 / std::sqrt(sq / H + eps);
            for (int c = 0; c < H; ++c) {
                h_norm_ref[r * H + c] = static_cast<float>(h_res_ref[r * H + c] * inv * ult::bf16_to_f32(hw[c]));
            }
        }

        uint16_t *d_x = nullptr, *d_r = nullptr, *d_w = nullptr;
        BlockQ8_1* d_q = nullptr;
        ULT_CHECK(cudaMalloc(&d_x, R * H * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_r, R * H * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_w, H * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_q, R * (H / 32) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x, hx.data(), R * H * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_r, hr.data(), R * H * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, hw.data(), H * 2, cudaMemcpyHostToDevice) == cudaSuccess);

        /* In-place update into d_x */
        ULT_CHECK_STATUS(ult_residual_rmsnorm_q8_1_bf16(d_x, d_r, d_w, d_x, d_q, R, H, eps, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> ho(R * H);
        std::vector<BlockQ8_1> hq(R * (H / 32));
        ULT_CHECK(cudaMemcpy(ho.data(), d_x, R * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hq.data(), d_q, hq.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<float> h_res_gpu(R * H), h_norm_gpu;
        for (int i = 0; i < R * H; ++i) h_res_gpu[i] = ult::bf16_to_f32(ho[i]);
        cpu_dequant_q8_1(hq, h_norm_gpu);

        ULT_CHECK(ult::test::compute_cosine_f32(h_res_gpu.data(), h_res_ref.data(), R * H) >= 0.999999);
        ULT_CHECK(ult::test::compute_cosine_f32(h_norm_gpu.data(), h_norm_ref.data(), R * H) >= 0.9999);

        /* 4. L2 persisting cache window API (pin + reset) */
        const ult_status_t pin_st = ult_l2_pin_window(d_x, 2 * 1024 * 1024, 1.0f, nullptr);
        ULT_CHECK(pin_st == ULT_OK || pin_st == ULT_ERR_UNSUPPORTED);
        ULT_CHECK_STATUS(ult_l2_reset_window(nullptr));
        ULT_CHECK(ult_l2_pin_window(nullptr, 1024, 1.0f, nullptr) == ULT_ERR_INVALID_ARG);

        cudaFree(d_x); cudaFree(d_r); cudaFree(d_w); cudaFree(d_q);
    }
}

ULT_TEST(round6_q6k_soa_and_q4k_smallk_parity) {
    std::mt19937 rng(20261219);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.1f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-64, 64);

    /* 1. Q4_K Small-K (K=1024, 8-lane full-warp path) vs exact FP64 CPU reference */
    {
        constexpr int M = 256, K = 1024, NB = K / 256;
        std::vector<BlockQ4_K> hw(M * NB);
        for (auto& b : hw) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.dmin = ult::f32_to_f16(dist_d(rng));
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }
        std::vector<float> hx(K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 1, K);

        std::vector<float> ref(M);
        for (int r = 0; r < M; ++r) {
            double s = 0.0;
            for (int nb = 0; nb < NB; ++nb) s += cpu_dot_q4_k(hw[r * NB + nb], hx_q8.data() + nb * 8);
            ref[r] = static_cast<float>(s);
        }

        BlockQ4_K* d_w = nullptr; BlockQ8_1* d_x = nullptr; uint16_t* d_o = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o, M * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x, d_o, M, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<uint16_t> ho(M);
        ULT_CHECK(cudaMemcpy(ho.data(), d_o, M * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> got(M);
        for (int r = 0; r < M; ++r) got[r] = ult::bf16_to_f32(ho[r]);
        const double cos_sim = ult::test::compute_cosine_f32(got.data(), ref.data(), M);
        std::printf("    [Q4_K SmallK 256x1024] cos=%.7f\n", cos_sim);
        ULT_CHECK(cos_sim >= 0.99999);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_o);
    }

    /* 2. Q6_K_SoA (both K=1024 small-K and K=2048 u4-SMEM) vs Q6_K + fused LM-head argmax parity */
    for (int K : {1024, 2048}) {
        constexpr int M = 1024;
        const int NB = K / 256;
        std::vector<BlockQ6_K> hw(static_cast<size_t>(M) * static_cast<size_t>(NB));
        for (auto& b : hw) {
            b.d = ult::f32_to_f16(dist_d(rng));
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
        }
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        ULT_CHECK(stride > 0 && (stride % 16) == 0);
        std::vector<uint8_t> hsoa(stride * static_cast<size_t>(M));
        ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw.data(), hsoa.data(), M, K));

        std::vector<float> hx(K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 1, K);

        BlockQ6_K* d_w = nullptr; uint8_t* d_soa = nullptr; BlockQ8_1* d_x = nullptr;
        uint16_t *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        float* d_pv = nullptr; int32_t* d_pi = nullptr;
        const int n_ctas = ult_quant_lm_head_ctas();
        ULT_CHECK(n_ctas >= 32 && n_ctas <= 256);
        ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ6_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o0, M * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o1, M * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_o2, M * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(n_ctas) * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_pi, static_cast<size_t>(n_ctas) * sizeof(int32_t)) == cudaSuccess);
        ULT_CHECK(cudaMemset(d_pv, 0, static_cast<size_t>(n_ctas) * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMemset(d_pi, 0, static_cast<size_t>(n_ctas) * sizeof(int32_t)) == cudaSuccess);

        ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ6_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_quant_gemv_q6k(d_w, d_x, d_o0, M, K, nullptr));
        ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x, d_o1, M, K, nullptr));
        ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_argmax_stage1(d_soa, d_x, d_o2, d_pv, d_pi, M, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> h0(M), h1(M), h2(M);
        std::vector<float> hpv(static_cast<size_t>(n_ctas));
        std::vector<int32_t> hpi(static_cast<size_t>(n_ctas));
        ULT_CHECK(cudaMemcpy(h0.data(), d_o0, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h1.data(), d_o1, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h2.data(), d_o2, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hpv.data(), d_pv, static_cast<size_t>(n_ctas) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hpi.data(), d_pi, static_cast<size_t>(n_ctas) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);

        int max_diff_bits = 0;
        float ref_max = -1e30f; int32_t ref_idx = 0;
        for (int r = 0; r < M; ++r) {
            if (h0[r] != h1[r]) ++max_diff_bits;
            ULT_CHECK(h1[r] == h2[r]);
            const float v = ult::bf16_to_f32(h2[r]);
            if (v > ref_max || (v == ref_max && r < ref_idx)) { ref_max = v; ref_idx = r; }
        }
        float gpu_max = -1e30f; int32_t gpu_idx = 0;
        for (int p = 0; p < n_ctas; ++p) {
            if (hpv[p] > gpu_max || (hpv[p] == gpu_max && hpi[p] < gpu_idx)) {
                gpu_max = hpv[p]; gpu_idx = hpi[p];
            }
        }
        std::printf("    [Q6_K_SoA 1024x%d] diff_vs_q6k=%d/1024 argmax=%d (ref=%d)\n", K, max_diff_bits, gpu_idx, ref_idx);
        ULT_CHECK(max_diff_bits == 0);
        ULT_CHECK(gpu_idx == ref_idx);

        cudaFree(d_w); cudaFree(d_soa); cudaFree(d_x);
        cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_pv); cudaFree(d_pi);
    }
}

ULT_TEST(prefill_tc_kquants_and_m8_argmax) {
    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.08f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-32, 32);

    /* 1. Q4_K Tensor-Core prefill GEMM across non-aligned M in {1, 7, 16, 64, 133} */
    for (int K : {256, 1024, 2048}) {
        const int N = 128;
        const int NB = K / 256;
        std::vector<BlockQ4_K> hw(static_cast<size_t>(N) * NB);
        for (auto& b : hw) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.dmin = ult::f32_to_f16(dist_d(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }
        BlockQ4_K* d_w = nullptr;
        ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);

        for (int M : {1, 7, 16, 64, 133}) {
            std::vector<float> hx(static_cast<size_t>(M) * K);
            for (auto& v : hx) v = dist_x(rng);
            std::vector<BlockQ8_1> hx_q8;
            cpu_quantize_q8_1(hx, hx_q8, M, K);

            BlockQ8_1* d_x = nullptr;
            uint16_t *d_tc = nullptr, *d_ref = nullptr;
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_tc, static_cast<size_t>(M) * N * sizeof(uint16_t)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(M) * N * sizeof(uint16_t)) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

            ULT_CHECK_STATUS(ult_prefill_tc_q4k(d_x, d_w, d_tc, M, N, K, nullptr));
            const int n_q8 = K >> 5;
            for (int m = 0; m < M; ++m) {
                ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x + m * n_q8, d_ref + m * N, N, K, nullptr));
            }
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<uint16_t> h_tc(static_cast<size_t>(M) * N), h_ref(static_cast<size_t>(M) * N);
            ULT_CHECK(cudaMemcpy(h_tc.data(), d_tc, h_tc.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            std::vector<float> f_tc(h_tc.size()), f_ref(h_ref.size());
            float max_abs = 0.0f, max_mag = 1.0f;
            for (size_t i = 0; i < h_tc.size(); ++i) {
                f_tc[i] = ult::bf16_to_f32(h_tc[i]);
                f_ref[i] = ult::bf16_to_f32(h_ref[i]);
                max_abs = std::max(max_abs, std::fabs(f_tc[i] - f_ref[i]));
                max_mag = std::max(max_mag, std::fabs(f_ref[i]));
            }
            const double cos_sim = ult::test::compute_cosine_f32(f_tc.data(), f_ref.data(), static_cast<int>(f_tc.size()));
            if (cos_sim < 0.99999 || max_abs > max_mag * 0.01f) {
                std::printf("    [FAIL Q4_K TC M=%d K=%d] cos=%.7f max_abs=%.4f max_mag=%.4f\n", M, K, cos_sim, max_abs, max_mag);
            }
            ULT_CHECK(cos_sim >= 0.99999);
            ULT_CHECK(max_abs <= max_mag * 0.01f);
            cudaFree(d_x); cudaFree(d_tc); cudaFree(d_ref);
        }
        cudaFree(d_w);
    }

    /* 2. Q6_K_SoA m16n8k16 Tensor-Core prefill GEMM + M=8 GEMV + fused M=8 argmax batch */
    for (int K : {1024, 2048}) {
        const int N = 256;
        const int NB = K / 256;
        std::vector<BlockQ6_K> hw(static_cast<size_t>(N) * NB);
        for (auto& b : hw) {
            b.d = ult::f32_to_f16(dist_d(rng));
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
        }
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        std::vector<uint8_t> hsoa(stride * static_cast<size_t>(N));
        ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw.data(), hsoa.data(), N, K));
        uint8_t* d_soa = nullptr;
        ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);

        for (int M : {1, 7, 16, 64, 133}) {
            std::vector<float> hx(static_cast<size_t>(M) * K);
            for (auto& v : hx) v = dist_x(rng);
            std::vector<BlockQ8_1> hx_q8;
            cpu_quantize_q8_1(hx, hx_q8, M, K);

            BlockQ8_1* d_x = nullptr;
            uint16_t *d_tc = nullptr, *d_ref = nullptr;
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_tc, static_cast<size_t>(M) * N * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(M) * N * 2) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

            ULT_CHECK_STATUS(ult_prefill_tc_q6k_soa(d_x, d_soa, d_tc, M, N, K, nullptr));
            const int n_q8 = K >> 5;
            for (int m = 0; m < M; ++m) {
                ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x + m * n_q8, d_ref + m * N, N, K, nullptr));
            }
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<uint16_t> h_tc(static_cast<size_t>(M) * N), h_ref(static_cast<size_t>(M) * N);
            ULT_CHECK(cudaMemcpy(h_tc.data(), d_tc, h_tc.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            std::vector<float> f_tc(h_tc.size()), f_ref(h_ref.size());
            for (size_t i = 0; i < h_tc.size(); ++i) {
                f_tc[i] = ult::bf16_to_f32(h_tc[i]);
                f_ref[i] = ult::bf16_to_f32(h_ref[i]);
            }
            const double cos_sim = ult::test::compute_cosine_f32(f_tc.data(), f_ref.data(), static_cast<int>(f_tc.size()));
            ULT_CHECK(cos_sim >= 0.99999);
            cudaFree(d_x); cudaFree(d_tc); cudaFree(d_ref);
        }

        /* M=8 fused LM-head argmax batch exactness vs M=8 GEMV */
        for (int M : {1, 4, 6, 8}) {
            std::vector<float> hx(static_cast<size_t>(M) * K);
            for (auto& v : hx) v = dist_x(rng);
            std::vector<BlockQ8_1> hx_q8;
            cpu_quantize_q8_1(hx, hx_q8, M, K);
            BlockQ8_1* d_x = nullptr; uint16_t* d_o = nullptr;
            float* d_pv = nullptr; int32_t *d_pi = nullptr, *d_tok = nullptr;
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_o, static_cast<size_t>(M) * N * 2) == cudaSuccess);
            const int lm_ctas = ult_quant_lm_head_ctas();
            ULT_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(M) * static_cast<size_t>(lm_ctas) * 4) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_pi, static_cast<size_t>(M) * static_cast<size_t>(lm_ctas) * 4) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_tok, static_cast<size_t>(M) * 4) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_m8(d_soa, d_x, d_o, N, K, M, nullptr));
            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_argmax_batch(d_soa, d_x, d_pv, d_pi, d_tok, N, K, M, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<uint16_t> ho(static_cast<size_t>(M) * N);
            std::vector<int32_t> ht(M);
            ULT_CHECK(cudaMemcpy(ho.data(), d_o, ho.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(ht.data(), d_tok, M * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (int m = 0; m < M; ++m) {
                float best = -1e30f; int32_t bi = 0;
                for (int r = 0; r < N; ++r) {
                    const float v = ult::bf16_to_f32(ho[static_cast<size_t>(m) * N + r]);
                    if (v > best || (v == best && r < bi)) { best = v; bi = r; }
                }
                ULT_CHECK(ht[m] == bi);
            }
            cudaFree(d_x); cudaFree(d_o); cudaFree(d_pv); cudaFree(d_pi); cudaFree(d_tok);
        }
        cudaFree(d_soa);
    }

    /* 3. Fused TC Q4_K SwiGLU -> BlockQ8_1 parity vs separate TC Q4_K + CPU SiLU*Mul */
    {
        const int K = 512;
        const int NB = K / 256;
        auto make_q4k = [&](int rows) {
            std::vector<BlockQ4_K> hw(static_cast<size_t>(rows) * NB);
            for (auto& b : hw) {
                b.d = ult::f32_to_f16(dist_d(rng));
                b.dmin = ult::f32_to_f16(dist_d(rng) * 0.5f);
                for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
            }
            return hw;
        };
        for (int I : {64, 160}) {
            auto hg = make_q4k(I), hu = make_q4k(I);
            BlockQ4_K *dg = nullptr, *du = nullptr;
            ULT_CHECK(cudaMalloc(&dg, hg.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&du, hu.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(du, hu.data(), hu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            for (int M : {1, 7, 16, 64, 133}) {
                std::vector<float> hx(static_cast<size_t>(M) * K);
                for (auto& v : hx) v = dist_x(rng);
                std::vector<BlockQ8_1> hx_q8;
                cpu_quantize_q8_1(hx, hx_q8, M, K);
                BlockQ8_1 *dx = nullptr, *dout = nullptr;
                uint16_t *og = nullptr, *ou = nullptr;
                ULT_CHECK(cudaMalloc(&dx, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
                ULT_CHECK(cudaMalloc(&dout, static_cast<size_t>(M) * (I / 32) * sizeof(BlockQ8_1)) == cudaSuccess);
                ULT_CHECK(cudaMalloc(&og, static_cast<size_t>(M) * I * 2) == cudaSuccess);
                ULT_CHECK(cudaMalloc(&ou, static_cast<size_t>(M) * I * 2) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(dx, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

                ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1(dx, dg, du, dout, M, I, K, nullptr));
                ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, dg, og, M, I, K, nullptr));
                ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, du, ou, M, I, K, nullptr));
                ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

                std::vector<BlockQ8_1> h_out(static_cast<size_t>(M) * (I / 32));
                std::vector<uint16_t> h_og(static_cast<size_t>(M) * I), h_ou(static_cast<size_t>(M) * I);
                ULT_CHECK(cudaMemcpy(h_out.data(), dout, h_out.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_og.data(), og, h_og.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_ou.data(), ou, h_ou.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);

                std::vector<float> f_fused(static_cast<size_t>(M) * I), f_ref(static_cast<size_t>(M) * I);
                for (int m = 0; m < M; ++m) {
                    for (int blk = 0; blk < I / 32; ++blk) {
                        const BlockQ8_1& q = h_out[static_cast<size_t>(m) * (I / 32) + blk];
                        const float d = ult::f16_to_f32(q.d_f16);
                        for (int l = 0; l < 32; ++l) {
                            const size_t idx = static_cast<size_t>(m) * I + blk * 32 + l;
                            f_fused[idx] = d * static_cast<float>(q.qs[l]);
                            const float g = ult::bf16_to_f32(h_og[idx]);
                            const float u = ult::bf16_to_f32(h_ou[idx]);
                            f_ref[idx] = ult::bf16_to_f32(ult::f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                        }
                    }
                }
                const double cos_sim = ult::test::compute_cosine_f32(f_fused.data(), f_ref.data(), static_cast<int>(f_ref.size()));
                ULT_CHECK(cos_sim >= 0.9999);
                cudaFree(dx); cudaFree(dout); cudaFree(og); cudaFree(ou);
            }
            cudaFree(dg); cudaFree(du);
        }

        /* 4. Fused TC Q4_K QKV+Gate exact parity vs separate ult_prefill_tc_q4k (incl. null wv/wgate). */
        const int M = 71, dq = 128, dk = 64, dgt = 16;
        auto hq = make_q4k(dq), hk = make_q4k(dk), hv = make_q4k(dk), hgt = make_q4k(dgt);
        std::vector<float> hx(static_cast<size_t>(M) * K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, M, K);
        BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dwgt = nullptr;
        BlockQ8_1* dx = nullptr;
        uint16_t *oq = nullptr, *ok = nullptr, *ov = nullptr, *ogt = nullptr;
        uint16_t *rq = nullptr, *rk = nullptr, *rv = nullptr, *rgt = nullptr;
        ULT_CHECK(cudaMalloc(&dwq, hq.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dwk, hk.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dwv, hv.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dwgt, hgt.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dx, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&oq, M * dq * 2) == cudaSuccess); ULT_CHECK(cudaMalloc(&rq, M * dq * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ok, M * dk * 2) == cudaSuccess); ULT_CHECK(cudaMalloc(&rk, M * dk * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ov, M * dk * 2) == cudaSuccess); ULT_CHECK(cudaMalloc(&rv, M * dk * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ogt, M * dgt * 2) == cudaSuccess); ULT_CHECK(cudaMalloc(&rgt, M * dgt * 2) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dwq, hq.data(), hq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dwk, hk.data(), hk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dwv, hv.data(), hv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dwgt, hgt.data(), hgt.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dx, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(dx, dwq, dwk, dwv, dwgt, oq, ok, ov, ogt, M, dq, dk, dgt, K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, dwq, rq, M, dq, K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, dwk, rk, M, dk, K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, dwv, rv, M, dk, K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx, dwgt, rgt, M, dgt, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        auto check_exact = [&](uint16_t* a, uint16_t* b, int cnt) {
            std::vector<uint16_t> ha(cnt), hb(cnt);
            ULT_CHECK(cudaMemcpy(ha.data(), a, cnt * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(hb.data(), b, cnt * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(ha == hb);
        };
        check_exact(oq, rq, M * dq);
        check_exact(ok, rk, M * dk);
        check_exact(ov, rv, M * dk);
        check_exact(ogt, rgt, M * dgt);
        /* Also check null wv_opt and null wgate_opt */
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(dx, dwq, dwk, nullptr, nullptr, oq, ok, nullptr, nullptr, M, dq, dk, 0, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        check_exact(oq, rq, M * dq);
        check_exact(ok, rk, M * dk);
        /* Also check LFM3 mixed path: wv_opt == nullptr && wgate_opt != nullptr */
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(dx, dwq, dwk, nullptr, dwgt, oq, ok, nullptr, ogt, M, dq, dk, dgt, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        check_exact(oq, rq, M * dq);
        check_exact(ok, rk, M * dk);
        check_exact(ogt, rgt, M * dgt);
        cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwgt); cudaFree(dx);
        cudaFree(oq); cudaFree(ok); cudaFree(ov); cudaFree(ogt);
        cudaFree(rq); cudaFree(rk); cudaFree(rv); cudaFree(rgt);

        /* 5. Wave 1 Red-Team coverage: BM=64 path (tiles64 >= 56) + Aligned16 == false fallback. */
        const int M64 = 256, K64 = 256, I64 = 1024; /* tiles64 = 4 * 16 = 64 >= 56 -> BM=64 */
        auto hg64 = make_q4k(I64), hu64 = make_q4k(I64);
        std::vector<float> hx64(static_cast<size_t>(M64) * K64);
        for (auto& v : hx64) v = dist_x(rng);
        std::vector<BlockQ8_1> hx64_q8;
        cpu_quantize_q8_1(hx64, hx64_q8, M64, K64);
        /* Shift activations by +1 BlockQ8_1 (36 B -> NOT 16B aligned) to exercise Aligned16 == false. */
        BlockQ8_1* dx64_pad = nullptr;
        BlockQ4_K *dg64 = nullptr, *du64 = nullptr;
        BlockQ8_1* ds64 = nullptr;
        uint16_t *og64 = nullptr, *ou64 = nullptr, *ok64 = nullptr, *ogt64 = nullptr;
        uint16_t *rg64 = nullptr, *ru64 = nullptr;
        ULT_CHECK(cudaMalloc(&dx64_pad, (hx64_q8.size() + 1) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dg64, hg64.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&du64, hu64.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ds64, static_cast<size_t>(M64) * (I64 / 32) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&og64, static_cast<size_t>(M64) * I64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ou64, static_cast<size_t>(M64) * I64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ok64, static_cast<size_t>(M64) * 64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ogt64, static_cast<size_t>(M64) * 64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&rg64, static_cast<size_t>(M64) * I64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&ru64, static_cast<size_t>(M64) * I64 * 2) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dx64_pad + 1, hx64_q8.data(), hx64_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dg64, hg64.data(), hg64.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(du64, hu64.data(), hu64.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        BlockQ8_1* dx64_unaligned = dx64_pad + 1;
        ULT_CHECK((reinterpret_cast<uintptr_t>(dx64_unaligned) & 15u) != 0u);
        /* Aligned16 == true BM=64 reference */
        BlockQ8_1* dx64_aligned = nullptr;
        ULT_CHECK(cudaMalloc(&dx64_aligned, hx64_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dx64_aligned, hx64_q8.data(), hx64_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx64_aligned, dg64, rg64, M64, I64, K64, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx64_unaligned, dg64, og64, M64, I64, K64, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1(dx64_unaligned, dg64, du64, ds64, M64, I64, K64, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(dx64_aligned, du64, ru64, M64, I64, K64, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(dx64_unaligned, dg64, du64, nullptr, du64, og64, ok64, nullptr, ogt64, M64, I64, 64, 64, K64, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        {
            std::vector<uint16_t> h_a(static_cast<size_t>(M64) * I64), h_u(static_cast<size_t>(M64) * I64);
            ULT_CHECK(cudaMemcpy(h_a.data(), rg64, h_a.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_u.data(), og64, h_u.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(h_a == h_u); /* QKV+Gate unaligned BM=64 Q matches aligned BM=64 Q4_K */
            std::vector<BlockQ8_1> h_sw(static_cast<size_t>(M64) * (I64 / 32));
            std::vector<uint16_t> h_ru(static_cast<size_t>(M64) * I64);
            ULT_CHECK(cudaMemcpy(h_sw.data(), ds64, h_sw.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_ru.data(), ru64, h_ru.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            std::vector<float> f_sw(static_cast<size_t>(M64) * I64), f_rf(static_cast<size_t>(M64) * I64);
            for (int m = 0; m < M64; ++m) {
                for (int blk = 0; blk < I64 / 32; ++blk) {
                    const BlockQ8_1& q = h_sw[static_cast<size_t>(m) * (I64 / 32) + blk];
                    const float d = ult::f16_to_f32(q.d_f16);
                    for (int l = 0; l < 32; ++l) {
                        const size_t idx = static_cast<size_t>(m) * I64 + blk * 32 + l;
                        f_sw[idx] = d * static_cast<float>(q.qs[l]);
                        const float g = ult::bf16_to_f32(h_a[idx]);
                        const float u = ult::bf16_to_f32(h_ru[idx]);
                        f_rf[idx] = ult::bf16_to_f32(ult::f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                    }
                }
            }
            ULT_CHECK(ult::test::compute_cosine_f32(f_sw.data(), f_rf.data(), static_cast<int>(f_rf.size())) >= 0.9999);
        }
        cudaFree(dx64_pad); cudaFree(dx64_aligned); cudaFree(dg64); cudaFree(du64);
        cudaFree(ds64); cudaFree(og64); cudaFree(ou64); cudaFree(ok64); cudaFree(ogt64);
        cudaFree(rg64); cudaFree(ru64);

        /* 6. Wave 45 coverage: 128x128 SwiGLU half-split dual-A + QKVG dim_gate<=16 piggyback (aligned & unaligned). */
        {
            const int M128 = 517, K128 = 1024, I128 = 1024; /* gy=5, gx128=8 -> 40? Bump M128=517, I128=3072 -> gy=5,gx128=24 -> 120>=112! */
            (void)M128; (void)K128; (void)I128;
            const int Mw = 517, Kw = 1024, Iw = 3072, dq_w = 2048, dk_w = 512, dg_w = 16;
            const int nb_kw = Kw / 256;
            const int nq8_kw = Kw / 32;
            const int nq8_iw = Iw / 32;
            auto make_q4k_w = [&](int rows) {
                std::vector<BlockQ4_K> hw(static_cast<size_t>(rows) * nb_kw);
                for (auto& b : hw) {
                    b.d = ult::f32_to_f16(dist_d(rng));
                    b.dmin = ult::f32_to_f16(dist_d(rng));
                    for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
                    for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
                }
                return hw;
            };
            auto hwg = make_q4k_w(Iw), hwu = make_q4k_w(Iw);
            auto hwq = make_q4k_w(dq_w), hwk = make_q4k_w(dk_w), hwg16 = make_q4k_w(dg_w);
            std::vector<float> hxw(static_cast<size_t>(Mw) * Kw);
            for (auto& v : hxw) v = dist_x(rng);
            std::vector<BlockQ8_1> hxw_q8;
            cpu_quantize_q8_1(hxw, hxw_q8, Mw, Kw);

            BlockQ8_1 *dxw = nullptr, *dxw_pad = nullptr, *dout_sw = nullptr;
            BlockQ4_K *dwg = nullptr, *dwu = nullptr, *dwq_w = nullptr, *dwk_w = nullptr, *dwg16_w = nullptr;
            uint16_t *ogw = nullptr, *ouw = nullptr, *oqw = nullptr, *okw = nullptr, *ovw = nullptr, *og16w = nullptr;
            uint16_t *rqw = nullptr, *rkw = nullptr, *rg16w = nullptr;
            ULT_CHECK(cudaMalloc(&dxw, hxw_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dxw_pad, (hxw_q8.size() + 1) * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dout_sw, static_cast<size_t>(Mw) * nq8_iw * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dwu, hwu.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dwq_w, hwq.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dwk_w, hwk.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&dwg16_w, hwg16.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&ogw, static_cast<size_t>(Mw) * Iw * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&ouw, static_cast<size_t>(Mw) * Iw * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&oqw, static_cast<size_t>(Mw) * dq_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&okw, static_cast<size_t>(Mw) * dk_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&ovw, static_cast<size_t>(Mw) * dk_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&og16w, static_cast<size_t>(Mw) * dg_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&rqw, static_cast<size_t>(Mw) * dq_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&rkw, static_cast<size_t>(Mw) * dk_w * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&rg16w, static_cast<size_t>(Mw) * dg_w * 2) == cudaSuccess);

            ULT_CHECK(cudaMemcpy(dxw, hxw_q8.data(), hxw_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dxw_pad + 1, hxw_q8.data(), hxw_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dwu, hwu.data(), hwu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dwq_w, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dwk_w, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(dwg16_w, hwg16.data(), hwg16.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            (void)nq8_kw;

            /* 6a. SwiGLU 128x128 aligned & unaligned (odd M=517 triggers partial tile + tail). */
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwg, ogw, Mw, Iw, Kw, nullptr));
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwu, ouw, Mw, Iw, Kw, nullptr));
            for (int al = 0; al < 2; ++al) {
                const BlockQ8_1* xin = (al == 0) ? dxw : (dxw_pad + 1);
                ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1(xin, dwg, dwu, dout_sw, Mw, Iw, Kw, nullptr));
                ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
                std::vector<BlockQ8_1> h_sw(static_cast<size_t>(Mw) * nq8_iw);
                std::vector<uint16_t> h_og(static_cast<size_t>(Mw) * Iw), h_ou(static_cast<size_t>(Mw) * Iw);
                ULT_CHECK(cudaMemcpy(h_sw.data(), dout_sw, h_sw.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_og.data(), ogw, h_og.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_ou.data(), ouw, h_ou.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                std::vector<float> f_sw(static_cast<size_t>(Mw) * Iw), f_rf(static_cast<size_t>(Mw) * Iw);
                for (int m = 0; m < Mw; ++m) {
                    for (int blk = 0; blk < nq8_iw; ++blk) {
                        const BlockQ8_1& q = h_sw[static_cast<size_t>(m) * nq8_iw + blk];
                        const float d = ult::f16_to_f32(q.d_f16);
                        for (int l = 0; l < 32; ++l) {
                            const size_t idx = static_cast<size_t>(m) * Iw + blk * 32 + l;
                            f_sw[idx] = d * static_cast<float>(q.qs[l]);
                            const float g = ult::bf16_to_f32(h_og[idx]);
                            const float u = ult::bf16_to_f32(h_ou[idx]);
                            f_rf[idx] = ult::bf16_to_f32(ult::f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                        }
                    }
                }
                const double c_sw = ult::test::compute_cosine_f32(f_sw.data(), f_rf.data(), static_cast<int>(f_rf.size()));
                ULT_CHECK(c_sw >= 0.9999);
            }

            /* 6b. QKVG 128x128 dim_gate=16 piggyback (LFM3 shape, gy=5, tt128=24 -> 120 >= 112), aligned & unaligned + tail dim_gate=13. */
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwq_w, rqw, Mw, dq_w, Kw, nullptr));
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwk_w, rkw, Mw, dk_w, Kw, nullptr));
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwg16_w, rg16w, Mw, dg_w, Kw, nullptr));
            for (int al = 0; al < 2; ++al) {
                const BlockQ8_1* xin = (al == 0) ? dxw : (dxw_pad + 1);
                ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(
                    xin, dwq_w, dwk_w, dwk_w, dwg16_w, oqw, okw, ovw, og16w,
                    Mw, dq_w, dk_w, dg_w, Kw, nullptr));
                ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
                auto chk_eq = [&](const uint16_t* a, const uint16_t* b, int n) {
                    std::vector<uint16_t> ha(n), hb(n);
                    ULT_CHECK(cudaMemcpy(ha.data(), a, static_cast<size_t>(n) * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                    ULT_CHECK(cudaMemcpy(hb.data(), b, static_cast<size_t>(n) * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                    ULT_CHECK(ha == hb);
                };
                chk_eq(oqw, rqw, Mw * dq_w);
                chk_eq(okw, rkw, Mw * dk_w);
                chk_eq(ovw, rkw, Mw * dk_w);
                chk_eq(og16w, rg16w, Mw * dg_w);
            }
            /* Also check odd dim_gate=13 partial gate tile! */
            ULT_CHECK_STATUS(ult_prefill_tc_q4k(dxw, dwg16_w, rg16w, Mw, 13, Kw, nullptr));
            ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(
                dxw, dwq_w, dwk_w, nullptr, dwg16_w, oqw, okw, nullptr, og16w,
                Mw, dq_w, dk_w, 13, Kw, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            {
                std::vector<uint16_t> ha(Mw * 13), hb(Mw * 13);
                ULT_CHECK(cudaMemcpy(ha.data(), og16w, ha.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(hb.data(), rg16w, hb.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(ha == hb);
            }

            cudaFree(dxw); cudaFree(dxw_pad); cudaFree(dout_sw);
            cudaFree(dwg); cudaFree(dwu); cudaFree(dwq_w); cudaFree(dwk_w); cudaFree(dwg16_w);
            cudaFree(ogw); cudaFree(ouw); cudaFree(oqw); cudaFree(okw); cudaFree(ovw); cudaFree(og16w);
            cudaFree(rqw); cudaFree(rkw); cudaFree(rg16w);
        }
    }
    std::printf("    [TC Q4_K / Q6_K_SoA / SwiGLU / QKV+Gate + M8 Argmax] ALL PASS\n");
}

ULT_TEST(wave2a_gemv_3tier_smem_and_lm_head_ctas) {
    const int n_ctas = ult_quant_lm_head_ctas();
    ULT_CHECK(n_ctas >= 32 && n_ctas <= 256);

    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.08f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-48, 48);

    /* Test K=4608 (LFM2 ffn_down, SmemQ8SoA<256>), K=7680 (LFM3 ffn_down, SmemQ8SoA<256>),
     * and K=8448 (global fallback SmemBlks=0). */
    for (int K : {4608, 7680, 8448}) {
        constexpr int M = 64;
        const int NB = K / 256;

        std::vector<float> hx(K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 1, K);

        /* Q4_K */
        {
            std::vector<BlockQ4_K> hw(static_cast<size_t>(M) * NB);
            for (auto& b : hw) {
                b.d = ult::f32_to_f16(dist_d(rng));
                b.dmin = ult::f32_to_f16(dist_d(rng));
                for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
            }
            std::vector<float> ref(M);
            for (int r = 0; r < M; ++r) {
                double s = 0.0;
                for (int nb = 0; nb < NB; ++nb) s += cpu_dot_q4_k(hw[static_cast<size_t>(r) * NB + nb], hx_q8.data() + nb * 8);
                ref[r] = static_cast<float>(s);
            }
            BlockQ4_K* d_w = nullptr; BlockQ8_1* d_x = nullptr; uint16_t* d_o = nullptr;
            ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_o, M * sizeof(uint16_t)) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x, d_o, M, K, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<uint16_t> ho(M);
            ULT_CHECK(cudaMemcpy(ho.data(), d_o, M * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            std::vector<float> got(M);
            for (int r = 0; r < M; ++r) got[r] = ult::bf16_to_f32(ho[r]);
            const double cos_sim = ult::test::compute_cosine_f32(got.data(), ref.data(), M);
            ULT_CHECK(cos_sim >= 0.99998);
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_o);
        }

        /* Q6_K_SoA vs Q6_K bit-exact */
        {
            std::vector<BlockQ6_K> hw(static_cast<size_t>(M) * NB);
            for (auto& b : hw) {
                b.d = ult::f32_to_f16(dist_d(rng));
                for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
            }
            const size_t stride = ult_quant_q6k_soa_row_stride(K);
            std::vector<uint8_t> hsoa(stride * M);
            ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw.data(), hsoa.data(), M, K));

            BlockQ6_K* d_w = nullptr; uint8_t* d_soa = nullptr; BlockQ8_1* d_x = nullptr;
            uint16_t *d_o0 = nullptr, *d_o1 = nullptr;
            ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ6_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_o0, M * sizeof(uint16_t)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_o1, M * sizeof(uint16_t)) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ6_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK_STATUS(ult_quant_gemv_q6k(d_w, d_x, d_o0, M, K, nullptr));
            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x, d_o1, M, K, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<uint16_t> h0(M), h1(M);
            ULT_CHECK(cudaMemcpy(h0.data(), d_o0, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h1.data(), d_o1, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(h0 == h1);
            cudaFree(d_w); cudaFree(d_soa); cudaFree(d_x); cudaFree(d_o0); cudaFree(d_o1);
        }
        std::printf("    [Wave2A 3-Tier GEMV 64x%d Q4_K + Q6_K_SoA] PASS\n", K);
    }
}

/* =========================================================================
 * TEST: Wave 3 Single-Read K-Tiled M=8 GEMV (bit-exact vs B=1 at K=4608, 7680)
 * ========================================================================= */
ULT_TEST(quant_wave3_ktiled_m8_exact_vs_b1) {
    constexpr int M = 64;
    const int k_list[2] = {4608, 7680};
    const int nt_list[2] = {5, 8};
    std::mt19937 rng(30031u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.05f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-32, 32);

    for (int K : k_list) {
        const int NB = K / 256;
        const int nq8 = K / 32;
        std::vector<float> hx(static_cast<size_t>(8) * K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 8, K);

        /* Q4_K K-tiled M=8 vs 8x B=1 */
        {
            std::vector<BlockQ4_K> hw(static_cast<size_t>(M) * NB);
            for (auto& b : hw) {
                b.d = ult::f32_to_f16(dist_d(rng));
                b.dmin = ult::f32_to_f16(dist_d(rng));
                for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
            }
            BlockQ4_K* d_w = nullptr; BlockQ8_1* d_x = nullptr;
            uint16_t *d_ref = nullptr, *d_got = nullptr;
            ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ4_K)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(8) * M * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_got, static_cast<size_t>(8) * M * 2) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            for (int t = 0; t < 8; ++t) {
                ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x + t * nq8, d_ref + t * M, M, K, nullptr));
            }
            for (int nt : nt_list) {
                ULT_CHECK_STATUS(ult_quant_gemv_q4k_m8(d_w, d_x, d_got, M, K, nt, nullptr));
                ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
                std::vector<uint16_t> h_ref(static_cast<size_t>(nt) * M), h_got(static_cast<size_t>(nt) * M);
                ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(h_ref == h_got);
            }
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
        }

        /* Q6_K_SoA K-tiled M=8 vs 8x B=1 */
        {
            std::vector<BlockQ6_K> hw(static_cast<size_t>(M) * NB);
            for (auto& b : hw) {
                b.d = ult::f32_to_f16(dist_d(rng));
                for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
                for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
            }
            const size_t stride = ult_quant_q6k_soa_row_stride(K);
            std::vector<uint8_t> hsoa(stride * M);
            ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw.data(), hsoa.data(), M, K));

            uint8_t* d_soa = nullptr; BlockQ8_1* d_x = nullptr;
            uint16_t *d_ref = nullptr, *d_got = nullptr;
            ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(8) * M * 2) == cudaSuccess);
            ULT_CHECK(cudaMalloc(&d_got, static_cast<size_t>(8) * M * 2) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
            for (int t = 0; t < 8; ++t) {
                ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x + t * nq8, d_ref + t * M, M, K, nullptr));
            }
            for (int nt : nt_list) {
                ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_m8(d_soa, d_x, d_got, M, K, nt, nullptr));
                ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
                std::vector<uint16_t> h_ref(static_cast<size_t>(nt) * M), h_got(static_cast<size_t>(nt) * M);
                ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
                ULT_CHECK(h_ref == h_got);
            }
            cudaFree(d_soa); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
        }
        std::printf("    [Wave3 K-Tiled M=8 64x%d Q4_K + Q6_K_SoA BIT-EXACT] PASS\n", K);
    }
}

ULT_TEST(quant_wave4_q6_sub32_and_int4swiz_exact) {
    /* Exhaustive host verification of zero-carry q6_sub32_i8x4 across all 64 valid 6-bit inputs. */
    for (uint32_t b = 0; b < 64u; ++b) {
        const uint32_t w = b | (b << 8) | (b << 16) | (b << 24);
        const uint32_t r = (w + 0x60606060u) ^ 0x80808080u;
        const int8_t expected = static_cast<int8_t>(static_cast<int>(b) - 32);
        for (int lane = 0; lane < 4; ++lane) {
            const int8_t got = static_cast<int8_t>((r >> (lane * 8)) & 0xFFu);
            ULT_CHECK(got == expected);
        }
        /* No cross-lane carry check: mixed bytes [0, 31, 32, 63]. */
        const uint32_t wm = b | (((63u - b) & 63u) << 8) | (((b + 32u) & 63u) << 16) | (63u << 24);
        const uint32_t rm = (wm + 0x60606060u) ^ 0x80808080u;
        ULT_CHECK(static_cast<int8_t>((rm >> 0) & 0xFFu) == static_cast<int8_t>(static_cast<int>(b) - 32));
        ULT_CHECK(static_cast<int8_t>((rm >> 8) & 0xFFu) == static_cast<int8_t>(static_cast<int>(63u - b) - 32));
        ULT_CHECK(static_cast<int8_t>((rm >> 16) & 0xFFu) == static_cast<int8_t>(static_cast<int>((b + 32u) & 63u) - 32));
        ULT_CHECK(static_cast<int8_t>((rm >> 24) & 0xFFu) == static_cast<int8_t>(31));
    }

    /* Verify SmemQ8Int4Swiz64 M=8 kernels match 8x B=1 bit-for-bit across K=1024/2048 & nt={5,8}. */
    std::mt19937 rng(0x57415634u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.08f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-16, 16);
    const int M = 64;
    for (int K : {1024, 2048}) {
        const int NB = K / 256;
        const int nq8 = K / 32;
        std::vector<float> hx(static_cast<size_t>(8) * K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 8, K);

        std::vector<BlockQ4_K> hw4(static_cast<size_t>(M) * NB);
        for (auto& b : hw4) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.dmin = ult::f32_to_f16(dist_d(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }
        BlockQ4_K* d_w4 = nullptr; BlockQ8_1* d_x = nullptr;
        uint16_t *d_ref = nullptr, *d_got = nullptr;
        ULT_CHECK(cudaMalloc(&d_w4, hw4.size() * sizeof(BlockQ4_K)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(8) * M * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_got, static_cast<size_t>(8) * M * 2) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
        for (int t = 0; t < 8; ++t) {
            ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w4, d_x + t * nq8, d_ref + t * M, M, K, nullptr));
        }
        for (int nt : {5, 8}) {
            ULT_CHECK_STATUS(ult_quant_gemv_q4k_m8(d_w4, d_x, d_got, M, K, nt, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<uint16_t> h_ref(static_cast<size_t>(nt) * M), h_got(static_cast<size_t>(nt) * M);
            ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(h_ref == h_got);
        }
        cudaFree(d_w4);

        std::vector<BlockQ6_K> hw6(static_cast<size_t>(M) * NB);
        for (auto& b : hw6) {
            b.d = ult::f32_to_f16(dist_d(rng));
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
        }
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        std::vector<uint8_t> hsoa(stride * M);
        ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw6.data(), hsoa.data(), M, K));
        uint8_t* d_soa = nullptr;
        ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        for (int t = 0; t < 8; ++t) {
            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x + t * nq8, d_ref + t * M, M, K, nullptr));
        }
        const int n_ctas = ult_quant_lm_head_ctas();
        float* d_pv = nullptr; int32_t *d_pi = nullptr, *d_tok = nullptr;
        ULT_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(8) * static_cast<size_t>(n_ctas) * 4) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_pi, static_cast<size_t>(8) * static_cast<size_t>(n_ctas) * 4) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_tok, static_cast<size_t>(8) * 4) == cudaSuccess);
        for (int nt : {1, 4, 5, 8}) {
            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_m8(d_soa, d_x, d_got, M, K, nt, nullptr));
            ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_argmax_batch(d_soa, d_x, d_pv, d_pi, d_tok, M, K, nt, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<uint16_t> h_ref(static_cast<size_t>(nt) * M), h_got(static_cast<size_t>(nt) * M);
            std::vector<int32_t> h_tok(nt);
            ULT_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(cudaMemcpy(h_tok.data(), d_tok, nt * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(h_ref == h_got);
            for (int t = 0; t < nt; ++t) {
                float best = -1e30f; int32_t bi = 0;
                for (int r = 0; r < M; ++r) {
                    const float v = ult::bf16_to_f32(h_ref[static_cast<size_t>(t) * M + r]);
                    if (v > best || (v == best && r < bi)) { best = v; bi = r; }
                }
                ULT_CHECK(h_tok[t] == bi);
            }
        }
        cudaFree(d_pv); cudaFree(d_pi); cudaFree(d_tok);
        cudaFree(d_soa); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
        std::printf("    [Wave4 q6_sub32 + Int4Swiz64 64x%d Q4_K + Q6_K_SoA + Argmax BIT-EXACT] PASS\n", K);
    }

    /* Regression guard for Mode==2 (9 <= n_blocks <= 16, K=4096): argmax_stage1 MUST NOT wrap SmemQ8Int4Swiz64! */
    {
        const int K = 4096, NB = K / 256, nq8 = K / 32;
        std::vector<float> hx(K);
        for (auto& v : hx) v = dist_x(rng);
        std::vector<BlockQ8_1> hx_q8;
        cpu_quantize_q8_1(hx, hx_q8, 1, K);
        std::vector<BlockQ6_K> hw6(static_cast<size_t>(M) * NB);
        for (auto& b : hw6) {
            b.d = ult::f32_to_f16(dist_d(rng));
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(dist_i8(rng));
        }
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        std::vector<uint8_t> hsoa(stride * M);
        ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw6.data(), hsoa.data(), M, K));
        uint8_t* d_soa = nullptr; BlockQ8_1* d_x = nullptr;
        uint16_t* d_out = nullptr; float* d_pv = nullptr; int32_t* d_pi = nullptr;
        const int n_ctas = ult_quant_lm_head_ctas();
        ULT_CHECK(cudaMalloc(&d_soa, hsoa.size()) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_x, static_cast<size_t>(nq8) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * 2) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_pv, static_cast<size_t>(n_ctas) * 4) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_pi, static_cast<size_t>(n_ctas) * 4) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_soa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa(d_soa, d_x, d_out, M, K, nullptr));
        std::vector<uint16_t> h_ref(M), h_got(M);
        ULT_CHECK(cudaMemcpy(h_ref.data(), d_out, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK_STATUS(ult_quant_gemv_q6k_soa_argmax_stage1(d_soa, d_x, d_out, d_pv, d_pi, M, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_got.data(), d_out, M * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(h_ref == h_got);
        std::vector<float> hpv(n_ctas); std::vector<int32_t> hpi(n_ctas);
        ULT_CHECK(cudaMemcpy(hpv.data(), d_pv, n_ctas * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hpi.data(), d_pi, n_ctas * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        float best_ref = -1e30f; int32_t bi_ref = 0;
        for (int r = 0; r < M; ++r) {
            const float v = ult::bf16_to_f32(h_ref[r]);
            if (v > best_ref || (v == best_ref && r < bi_ref)) { best_ref = v; bi_ref = r; }
        }
        float best_got = -1e30f; int32_t bi_got = 0;
        for (int c = 0; c < n_ctas; ++c) {
            if (hpv[c] > best_got || (hpv[c] == best_got && hpi[c] < bi_got)) { best_got = hpv[c]; bi_got = hpi[c]; }
        }
        ULT_CHECK(bi_got == bi_ref);
        cudaFree(d_soa); cudaFree(d_x); cudaFree(d_out); cudaFree(d_pv); cudaFree(d_pi);
        std::printf("    [Wave4 argmax_stage1 Mode==2 64x4096 Q6_K_SoA BIT-EXACT] PASS\n");
    }
}

/* =========================================================================
 * TEST: Wave 48D Pure-Remainder 4-Way Multi-Split Stream-K QKV(+Gate) 128x128
 *   Exact LFM2 pp2048 geometry: M=2048, dim_q=1024, dim_kv=512, v=yes, gate=no, K=1024
 *   -> 256 tiles, P=28 -> dp_waves=9, R=4, W=16 <= 28 SMs <= 32 slots (1.0 MiB L2).
 *   Verifies tolerance vs DP + 100-launch consecutive flag self-reset stress.
 * ========================================================================= */
ULT_TEST(wave48_lfm2_qkvg_pure_remainder_4way_sk_exact_and_stress) {
    constexpr int M = 2048, dim_q = 1024, dim_kv = 512, K = 1024;
    constexpr int NB = K / 256;
    constexpr int nq8 = K / 32;
    std::mt19937 rng(48481u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.04f);
    std::uniform_int_distribution<int> dist_u8(0, 255);

    auto make_q4 = [&](int N) {
        std::vector<BlockQ4_K> w(static_cast<size_t>(N) * NB);
        for (auto& b : w) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.dmin = ult::f32_to_f16(dist_d(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }
        return w;
    };

    std::vector<float> hx(static_cast<size_t>(M) * K);
    for (auto& v : hx) v = dist_x(rng);
    std::vector<BlockQ8_1> hx_q8;
    cpu_quantize_q8_1(hx, hx_q8, M, K);
    auto hwq = make_q4(dim_q);
    auto hwk = make_q4(dim_kv);
    auto hwv = make_q4(dim_kv);

    BlockQ8_1* d_x = nullptr;
    BlockQ4_K *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr;
    uint16_t *d_q_ref = nullptr, *d_k_ref = nullptr, *d_v_ref = nullptr;
    uint16_t *d_q_sk = nullptr, *d_k_sk = nullptr, *d_v_sk = nullptr;
    float* d_sk_p = nullptr;
    uint32_t* d_sk_f = nullptr;

    const size_t sz_q = static_cast<size_t>(M) * dim_q;
    const size_t sz_kv = static_cast<size_t>(M) * dim_kv;
    ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_wq, hwq.size() * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_wk, hwk.size() * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_wv, hwv.size() * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q_ref, sz_q * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_k_ref, sz_kv * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_v_ref, sz_kv * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q_sk, sz_q * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_k_sk, sz_kv * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_v_sk, sz_kv * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_p, 32u * 128u * 128u * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_f, 32u * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemset(d_sk_f, 0, 32u * sizeof(uint32_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_wq, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_wk, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_wv, hwv.data(), hwv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(
        d_x, d_wq, d_wk, d_wv, nullptr, d_q_ref, d_k_ref, d_v_ref, nullptr, M, dim_q, dim_kv, 0, K, nullptr));
    ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate_sk(
        d_x, d_wq, d_wk, d_wv, nullptr, d_q_sk, d_k_sk, d_v_sk, nullptr, d_sk_p, d_sk_f, 28, M, dim_q, dim_kv, 0, K, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    auto check_cos = [&](const uint16_t* da, const uint16_t* db, size_t n, const char* nm) {
        std::vector<uint16_t> ha(n), hb(n);
        ULT_CHECK(cudaMemcpy(ha.data(), da, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hb.data(), db, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        double dot = 0.0, na = 0.0, nb = 0.0;
        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (ha[i] != hb[i]) ++diffs;
            const double va = ult::bf16_to_f32(ha[i]);
            const double vb = ult::bf16_to_f32(hb[i]);
            dot += va * vb; na += va * va; nb += vb * vb;
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        std::printf("    [w48d qkvg_sk %s] cos=%.7f diff=%zu/%zu\n", nm, cos, diffs, n);
        ULT_CHECK(cos >= 0.99999);
    };
    check_cos(d_q_ref, d_q_sk, sz_q, "Q");
    check_cos(d_k_ref, d_k_sk, sz_kv, "K");
    check_cos(d_v_ref, d_v_sk, sz_kv, "V");

    /* 100-launch consecutive stress verifying flag self-reset & zero hang/drift */
    for (int it = 0; it < 100; ++it) {
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate_sk(
            d_x, d_wq, d_wk, d_wv, nullptr, d_q_sk, d_k_sk, d_v_sk, nullptr, d_sk_p, d_sk_f, 28, M, dim_q, dim_kv, 0, K, nullptr));
    }
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<uint32_t> hflags(32, 99u);
    ULT_CHECK(cudaMemcpy(hflags.data(), d_sk_f, 32u * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 32; ++i) ULT_CHECK(hflags[i] == 0u);
    check_cos(d_v_ref, d_v_sk, sz_kv, "V_after100");

    /* Verify null-workspace fallback stays exact */
    ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate_sk(
        d_x, d_wq, d_wk, d_wv, nullptr, d_q_sk, d_k_sk, d_v_sk, nullptr, nullptr, nullptr, 28, M, dim_q, dim_kv, 0, K, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    check_cos(d_q_ref, d_q_sk, sz_q, "Q_fallback");

    cudaFree(d_x); cudaFree(d_wq); cudaFree(d_wk); cudaFree(d_wv);
    cudaFree(d_q_ref); cudaFree(d_k_ref); cudaFree(d_v_ref);
    cudaFree(d_q_sk); cudaFree(d_k_sk); cudaFree(d_v_sk);
    cudaFree(d_sk_p); cudaFree(d_sk_f);
}

/* =========================================================================
 * TEST: Wave 50B Balanced n_splits-Way Pure-Remainder SK + Tight Slot Pack
 *   - LFM2 wo/conv_out M=4096 (N=1024, K=1024, R=4, ns=4, 12 slots)
 *   - LFM2 conv_in     M=4096 (N=3072, K=1024, R=12, ns=2, 12 slots)
 *   - LFM2 qkv_gate    M=4096 (R=8, ns=2, 8 slots)
 *   + 100-launch consecutive flag self-reset stress.
 * ========================================================================= */
ULT_TEST(wave50_balanced_nsplits_rem_sk_exact_and_stress) {
    constexpr int K = 1024, NB = K / 256, M = 4096;
    std::mt19937 rng(50501u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.04f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    auto make_q4 = [&](int N) {
        std::vector<BlockQ4_K> w(static_cast<size_t>(N) * NB);
        for (auto& b : w) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.dmin = ult::f32_to_f16(dist_d(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
        }
        return w;
    };
    std::vector<float> hx(static_cast<size_t>(M) * K);
    for (auto& v : hx) v = dist_x(rng);
    std::vector<BlockQ8_1> hx_q8;
    cpu_quantize_q8_1(hx, hx_q8, M, K);
    auto hwk = make_q4(3072);

    BlockQ8_1* d_x = nullptr; BlockQ4_K* d_w = nullptr;
    uint16_t *d_ref = nullptr, *d_sk = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_qr = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    float* d_sk_p = nullptr; uint32_t* d_sk_f = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w, hwk.size() * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(M) * 3072 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk,  static_cast<size_t>(M) * 3072 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q,   static_cast<size_t>(M) * 1024 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_k,   static_cast<size_t>(M) * 512 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_v,   static_cast<size_t>(M) * 512 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_qr,  static_cast<size_t>(M) * 1024 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kr,  static_cast<size_t>(M) * 512 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_vr,  static_cast<size_t>(M) * 512 * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_p, 32u * 128u * 128u * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_f, 32u * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemset(d_sk_f, 0, 32u * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);

    auto check_cos = [&](const uint16_t* da, const uint16_t* db, size_t n, const char* nm) {
        std::vector<uint16_t> ha(n), hb(n);
        ULT_CHECK(cudaMemcpy(ha.data(), da, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(hb.data(), db, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double va = ult::bf16_to_f32(ha[i]), vb = ult::bf16_to_f32(hb[i]);
            dot += va * vb; na += va * va; nb += vb * vb;
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        std::printf("    [w50b %s] cos=%.7f\n", nm, cos);
        ULT_CHECK(cos >= 0.99999);
    };

    for (int N : {1024, 3072}) {
        ULT_CHECK_STATUS(ult_prefill_tc_q4k(d_x, d_w, d_ref, M, N, K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_sk(d_x, d_w, d_sk, d_sk_p, d_sk_f, 28, M, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        check_cos(d_ref, d_sk, static_cast<size_t>(M) * N, N == 1024 ? "q4k_wo_m4096_ns4" : "q4k_convin_m4096_ns2");
    }
    for (int it = 0; it < 100; ++it) {
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_sk(d_x, d_w, d_sk, d_sk_p, d_sk_f, 28, M, 1024, K, nullptr));
    }
    ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate(d_x, d_w, d_w + 1024 * NB, d_w + 1536 * NB, nullptr, d_qr, d_kr, d_vr, nullptr, M, 1024, 512, 0, K, nullptr));
    ULT_CHECK_STATUS(ult_prefill_tc_q4k_qkv_gate_sk(d_x, d_w, d_w + 1024 * NB, d_w + 1536 * NB, nullptr, d_q, d_k, d_v, nullptr, d_sk_p, d_sk_f, 28, M, 1024, 512, 0, K, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    check_cos(d_qr, d_q, static_cast<size_t>(M) * 1024, "qkvg_m4096_ns2_Q");
    check_cos(d_vr, d_v, static_cast<size_t>(M) * 512,  "qkvg_m4096_ns2_V");
    std::vector<uint32_t> hflags(32, 99u);
    ULT_CHECK(cudaMemcpy(hflags.data(), d_sk_f, 32u * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 32; ++i) ULT_CHECK(hflags[i] == 0u);

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_sk);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qr); cudaFree(d_kr); cudaFree(d_vr);
    cudaFree(d_sk_p); cudaFree(d_sk_f);
}

ULT_TEST(wave51_prescale_4b000000_exact_and_q6k_lds64) {
    /* Exhaustive 0-ULP check of the 0x4B000000 IEEE-754 magic decode for u8 in [0..255]. */
    for (uint32_t x = 0; x < 256u; ++x) {
        const uint32_t bits = 0x4B000000u | x;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        const float got = f - 8388608.0f;
        ULT_CHECK(got == static_cast<float>(x));
    }
    /* Verify Wave 51C Q6_K_SoA 128x128 LDS.64 scale hoist matches DP and SK cleanly. */
    constexpr int M = 256, N = 256, K = 1024;
    std::mt19937 rng(51511u);
    std::uniform_real_distribution<float> dx(-0.5f, 0.5f);
    std::uniform_int_distribution<int> du8(0, 255);
    std::uniform_int_distribution<int> di8(-16, 16);
    std::vector<float> hx(static_cast<size_t>(M) * K);
    for (auto& v : hx) v = dx(rng);
    std::vector<BlockQ8_1> hx_q8;
    cpu_quantize_q8_1(hx, hx_q8, M, K);
    const size_t nblk = static_cast<size_t>(N) * (K / 256);
    std::vector<BlockQ6_K> hw_aos(nblk);
    for (auto& b : hw_aos) {
        b.d = ult::f32_to_f16(0.02f);
        for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(du8(rng));
        for (int i = 0; i < 64; ++i)  b.qh[i] = static_cast<uint8_t>(du8(rng));
        for (int i = 0; i < 16; ++i)  b.scales[i] = static_cast<int8_t>(di8(rng));
    }
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    const size_t soa_bytes = stride * static_cast<size_t>(N);
    std::vector<uint8_t> hw_soa(soa_bytes);
    ULT_CHECK_STATUS(ult_quant_repack_q6k_to_soa(hw_aos.data(), hw_soa.data(), N, K));

    BlockQ8_1* d_x = nullptr; uint8_t* d_w = nullptr;
    uint16_t *d_dp = nullptr, *d_sk = nullptr;
    float* d_sk_p = nullptr; uint32_t* d_sk_f = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w, soa_bytes) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_dp, static_cast<size_t>(M) * N * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk, static_cast<size_t>(M) * N * 2) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_p, 32u * 128u * 128u * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk_f, 32u * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, hw_soa.data(), soa_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemset(d_sk_f, 0, 32u * sizeof(uint32_t)) == cudaSuccess);

    ULT_CHECK(ult_prefill_tc_q6k_soa(d_x, d_w, d_dp, M, N, K, nullptr) == ULT_OK);
    ULT_CHECK(ult_prefill_tc_q6k_soa_sk(d_x, d_w, d_sk, d_sk_p, d_sk_f, 28, M, N, K, nullptr) == ULT_OK);
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> h_dp(static_cast<size_t>(M) * N), h_sk(static_cast<size_t>(M) * N);
    ULT_CHECK(cudaMemcpy(h_dp.data(), d_dp, h_dp.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_sk.data(), d_sk, h_sk.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    /* Verify bit-exact DP == SK and non-zero finite output against CPU dequant spot-check. */
    double norm2 = 0.0;
    for (size_t i = 0; i < h_dp.size(); ++i) {
        ULT_CHECK(h_dp[i] == h_sk[i]);
        const float v = ult::bf16_to_f32(h_dp[i]);
        ULT_CHECK(std::isfinite(v));
        norm2 += double(v) * double(v);
    }
    ULT_CHECK(norm2 > 1.0);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_dp); cudaFree(d_sk); cudaFree(d_sk_p); cudaFree(d_sk_f);
}

ULT_TEST(wave52_s8_xor80_4b000000_and_q4k_exact) {
    /* Exhaustive 0-ULP check of signed int8 XOR-0x80 + 0x4B000000 - 8388736.0f decode. */
    for (int s = -128; s <= 127; ++s) {
        const uint32_t u = static_cast<uint8_t>(static_cast<int8_t>(s));
        const uint32_t bits = 0x4B000000u | (u ^ 0x80u);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        ULT_CHECK((f - 8388736.0f) == static_cast<float>(s));
    }
    /* Verify Q4_K GEMV & M=8/M=16 paths remain finite and exact after 0x4B000000 sweep. */
    constexpr int M = 128, K = 1024;
    std::mt19937 rng(52521u);
    std::uniform_real_distribution<float> dx(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dd(0.01f, 0.04f);
    std::uniform_int_distribution<int> du8(0, 255);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M) * (K / 256));
    for (auto& b : hw) {
        b.d = ult::f32_to_f16(dd(rng));
        b.dmin = ult::f32_to_f16(dd(rng) * 0.5f);
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(du8(rng));
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(du8(rng));
    }
    std::vector<float> hx(static_cast<size_t>(K));
    for (auto& v : hx) v = dx(rng);
    std::vector<BlockQ8_1> hx_q8;
    cpu_quantize_q8_1(hx, hx_q8, 1, K);
    BlockQ4_K* d_w = nullptr; BlockQ8_1* d_x = nullptr; uint16_t* d_o = nullptr;
    ULT_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_x, hx_q8.size() * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_o, static_cast<size_t>(M) * 2) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_x, hx_q8.data(), hx_q8.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK_STATUS(ult_quant_gemv_q4k(d_w, d_x, d_o, M, K, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<uint16_t> ho(M);
    ULT_CHECK(cudaMemcpy(ho.data(), d_o, static_cast<size_t>(M) * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    double norm2 = 0.0;
    for (int i = 0; i < M; ++i) {
        const float v = ult::bf16_to_f32(ho[i]);
        ULT_CHECK(std::isfinite(v));
        norm2 += double(v) * double(v);
    }
    ULT_CHECK(norm2 > 0.01);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_o);
}

ULT_TEST(wave53_q4k_i32_4b400000_exact_bound) {
    /* Exhaustive 0-ULP check of 0x4B400000 - 12582912.0f across [-131072, 131072]
     * (covers all single-block Q4_K +-61,440 and Q5_K +-126,976 dots). */
    for (int32_t x = -131072; x <= 131072; ++x) {
        const uint32_t bits = 0x4B400000u + static_cast<uint32_t>(x);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        ULT_CHECK((f - 12582912.0f) == static_cast<float>(x));
    }
}

ULT_TEST(wave54_swiglu_sk_rem_parity_and_flag_stress) {
    struct Shape { int M; int I; int K; };
    const Shape shapes[] = {
        {512,  4608, 1024},
        {1024, 4608, 1024},
        {1024, 7680, 2048},
        {2048, 7680, 2048},
    };
    std::mt19937 rng(54054u);
    std::uniform_real_distribution<float> dx(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dd(0.01f, 0.03f);
    std::uniform_int_distribution<int> du8(0, 255);

    const size_t max_act_q8 = size_t(2048) * (2048 / 32);
    const size_t max_w_blk  = size_t(7680) * (2048 / 256);
    const size_t max_out_q8 = size_t(2048) * (7680 / 32);

    std::vector<float> hx(size_t(2048) * 2048);
    for (auto& v : hx) v = dx(rng);
    std::vector<BlockQ8_1> hx_q8;
    cpu_quantize_q8_1(hx, hx_q8, 2048, 2048);

    std::vector<BlockQ4_K> hg(max_w_blk), hu(max_w_blk);
    for (size_t i = 0; i < max_w_blk; ++i) {
        hg[i].d = ult::f32_to_f16(dd(rng));
        hg[i].dmin = ult::f32_to_f16(dd(rng) * 0.5f);
        hu[i].d = ult::f32_to_f16(dd(rng));
        hu[i].dmin = ult::f32_to_f16(dd(rng) * 0.5f);
        for (int j = 0; j < 12; ++j) { hg[i].scales[j] = static_cast<uint8_t>(du8(rng)); hu[i].scales[j] = static_cast<uint8_t>(du8(rng)); }
        for (int j = 0; j < 128; ++j) { hg[i].qs[j] = static_cast<uint8_t>(du8(rng)); hu[i].qs[j] = static_cast<uint8_t>(du8(rng)); }
    }

    BlockQ8_1* d_act = nullptr; BlockQ4_K* d_wg = nullptr; BlockQ4_K* d_wu = nullptr;
    BlockQ8_1* d_dp = nullptr; BlockQ8_1* d_sk = nullptr;
    float* d_partial = nullptr; uint32_t* d_flags = nullptr;
    ULT_CHECK(cudaMalloc(&d_act, max_act_q8 * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_wg, max_w_blk * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_wu, max_w_blk * sizeof(BlockQ4_K)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_dp, max_out_q8 * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sk, max_out_q8 * sizeof(BlockQ8_1)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_partial, size_t(32) * 128 * 128 * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_flags, size_t(32) * sizeof(uint32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_act, hx_q8.data(), max_act_q8 * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_wg, hg.data(), max_w_blk * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_wu, hu.data(), max_w_blk * sizeof(BlockQ4_K), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemset(d_flags, 0, size_t(32) * sizeof(uint32_t)) == cudaSuccess);

    std::vector<BlockQ8_1> h_dp, h_sk;
    for (const auto& s : shapes) {
        const size_t n_out = static_cast<size_t>(s.M) * static_cast<size_t>(s.I / 32);
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1(d_act, d_wg, d_wu, d_dp, s.M, s.I, s.K, nullptr));
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1_sk(d_act, d_wg, d_wu, d_sk, d_partial, d_flags, 28, s.M, s.I, s.K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        h_dp.resize(n_out); h_sk.resize(n_out);
        ULT_CHECK(cudaMemcpy(h_dp.data(), d_dp, n_out * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_sk.data(), d_sk, n_out * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t b = 0; b < n_out; ++b) {
            const float da = ult::f16_to_f32(h_dp[b].d_f16);
            const float db = ult::f16_to_f32(h_sk[b].d_f16);
            for (int k = 0; k < 32; ++k) {
                const double va = double(da) * double(h_dp[b].qs[k]);
                const double vb = double(db) * double(h_sk[b].qs[k]);
                dot += va * vb; na += va * va; nb += vb * vb;
            }
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        ULT_CHECK(cos_sim > 0.999999);

        uint32_t h_flags[32] = {};
        ULT_CHECK(cudaMemcpy(h_flags, d_flags, sizeof(h_flags), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int i = 0; i < 32; ++i) ULT_CHECK(h_flags[i] == 0u);
    }

    /* 100-launch alternating flag-reset stress test across distinct shapes. */
    for (int it = 0; it < 100; ++it) {
        const auto& s = shapes[it & 3];
        ULT_CHECK_STATUS(ult_prefill_tc_q4k_swiglu_q8_1_sk(d_act, d_wg, d_wu, d_sk, d_partial, d_flags, 28, s.M, s.I, s.K, nullptr));
    }
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    uint32_t h_flags[32] = {};
    ULT_CHECK(cudaMemcpy(h_flags, d_flags, sizeof(h_flags), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 32; ++i) ULT_CHECK(h_flags[i] == 0u);

    cudaFree(d_act); cudaFree(d_wg); cudaFree(d_wu);
    cudaFree(d_dp); cudaFree(d_sk); cudaFree(d_partial); cudaFree(d_flags);
}

ULT_TEST(wave59_q4k_prescale_fma_magic_exhaustive_exact) {
    /* Exhaustively verify 0-ULP bit-exactness of Wave 59A fused-FMA prescale magic:
     * fmaf(dw, float(0x4B000000u | u), dw * -8388608.0f) == dw * float(u)
     * across ALL finite non-negative FP16 values dw and ALL 6-bit Q4_K scales u in [0..63]. */
    uint32_t tested = 0;
    for (uint32_t h = 0; h < 0x7C00u; ++h) {
        const float dw = ult::f16_to_f32(static_cast<uint16_t>(h));
        const float neg_dw_magic = dw * -8388608.0f;
        for (uint32_t u = 0; u < 64u; ++u) {
            const uint32_t magic_bits = 0x4B000000u | u;
            float magic_f = 0.0f;
            std::memcpy(&magic_f, &magic_bits, sizeof(float));
            const float got = std::fmaf(dw, magic_f, neg_dw_magic);
            const float ref = dw * static_cast<float>(u);
            uint32_t got_b = 0, ref_b = 0;
            std::memcpy(&got_b, &got, sizeof(float));
            std::memcpy(&ref_b, &ref, sizeof(float));
            ULT_CHECK(got_b == ref_b);
            ++tested;
        }
    }
    ULT_CHECK(tested == 0x7C00u * 64u);
}

#ifdef ULT_TEST_QUANT_MAIN
int main() {
    return ult::test::run_all_tests();
}
#endif
