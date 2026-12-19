#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "ult/attn/gqa_splitk.cuh"
#include "ult/attn/qsa_sparse.cuh"
#include "ult/core/test_harness.hpp"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"
#include "ult/megakernel/persistent_decode.cuh"
#include "ult/moe/moe_dispatch.cuh"
#include "ult/moe/moe_prefill_tc.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/quant/w4a16_lop3.cuh"
#include "ult/ult_c_api.h"

namespace {

#define BENCH_CUDA_CHECK(expr)                                                                  \
    do {                                                                                        \
        cudaError_t err__ = (expr);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                                    \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define BENCH_ULT_CHECK(expr)                                                                   \
    do {                                                                                        \
        ult_status_t st__ = (expr);                                                             \
        if (st__ != ULT_OK) {                                                                   \
            std::fprintf(stderr, "ULT error %s (%d) at %s:%d\n",                                \
                         ult_status_str(st__), static_cast<int>(st__), __FILE__, __LINE__);     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct BenchRecord {
    std::string name;
    std::string category;
    std::string shape;
    double      median_us;
    double      gb_s;
    double      pct_stream;
    double      tflops;
    double      cos_sim;
    double      max_abs;
};

__global__ void stream_read_u4_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n; i += stride) {
        const uint4 v = __ldg(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) {
        sink[tid & 255u] = acc;
    }
}

__global__ void bench_res_add_bf16_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t*       __restrict__ out,
    int                          n
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = ult::f32_to_bf16(ult::bf16_to_f32(a[i]) + ult::bf16_to_f32(b[i]));
}

__global__ void stream_copy_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = __ldg(src + i);
    }
}

template <typename Fn>
double measure_median_us(Fn&& fn, int warmup = 40, int iters = 120) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    BENCH_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    BENCH_CUDA_CHECK(cudaEventCreate(&ev_s));
    BENCH_CUDA_CHECK(cudaEventCreate(&ev_e));

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        BENCH_CUDA_CHECK(cudaEventRecord(ev_s, nullptr));
        fn();
        BENCH_CUDA_CHECK(cudaEventRecord(ev_e, nullptr));
        BENCH_CUDA_CHECK(cudaEventSynchronize(ev_e));
        float ms = 0.0f;
        BENCH_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    BENCH_CUDA_CHECK(cudaEventDestroy(ev_s));
    BENCH_CUDA_CHECK(cudaEventDestroy(ev_e));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void print_and_record(
    std::vector<BenchRecord>& recs,
    const std::string& name,
    const std::string& category,
    const std::string& shape,
    double median_us,
    double bytes,
    double flops,
    double stream_gb_s,
    double cos_sim = 1.0,
    double max_abs = 0.0
) {
    const double gb_s   = (bytes > 0.0) ? (bytes / (median_us * 1.0e-6) / 1.0e9) : 0.0;
    const double pct    = (stream_gb_s > 0.0 && gb_s > 0.0) ? (100.0 * gb_s / stream_gb_s) : 0.0;
    const double tflops = (flops > 0.0) ? (flops / (median_us * 1.0e-6) / 1.0e12) : 0.0;
    recs.push_back({name, category, shape, median_us, gb_s, pct, tflops, cos_sim, max_abs});
    std::printf(
        "%-34s | %-18s | %8.2f us | %7.2f GB/s (%5.1f%%) | %6.2f TFLOP/s\n",
        name.c_str(), shape.c_str(), median_us, gb_s, pct, tflops);
}

void fill_random_bf16(std::vector<uint16_t>& v, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) {
        x = ult::f32_to_bf16(dist(rng));
    }
}

} /* namespace */

int main(int argc, char** argv) {
    std::string json_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            json_path = argv[i + 1];
        }
    }

    ult_device_info_t info{};
    BENCH_ULT_CHECK(ult_device_info(0, &info));
    std::printf("====================================================================================================\n");
    std::printf("ult AOT C++20/CUDA Kernel Benchmark Suite (v%s)\n", ult_version());
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                info.name, info.sm_major, info.sm_minor, info.multiprocessor_count,
                static_cast<double>(info.total_global_mem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("====================================================================================================\n");
    std::printf("%-34s | %-18s | %11s | %20s | %14s\n",
                "Kernel", "Shape", "Median", "Eff BW (% STREAM)", "Compute");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    std::vector<BenchRecord> recs;

    /* -------------------------------------------------------------------------
     * 1. Empirical RTX 3060 GDDR6 STREAM Roofline (64 MiB uint4 Read & Copy)
     * ------------------------------------------------------------------------- */
    double stream_read_gb_s = 305.0;
    {
        constexpr size_t kBytes = 64ull * 1024ull * 1024ull;
        constexpr size_t kVecs  = kBytes / sizeof(uint4);
        uint4*    d_a    = nullptr;
        uint4*    d_b    = nullptr;
        uint32_t* d_sink = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_a, kBytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_b, kBytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_sink, 256 * sizeof(uint32_t)));
        BENCH_CUDA_CHECK(cudaMemset(d_a, 0x3C, kBytes));
        BENCH_CUDA_CHECK(cudaMemset(d_b, 0x00, kBytes));

        const double us_read = measure_median_us([&]() {
            stream_read_u4_kernel<<<28 * 16, 256>>>(d_a, d_sink, kVecs);
        }, 30, 100);
        stream_read_gb_s = static_cast<double>(kBytes) / (us_read * 1.0e-6) / 1.0e9;
        print_and_record(recs, "ROOFLINE_STREAM_READ_64MB", "roofline", "64 MiB uint4",
                         us_read, static_cast<double>(kBytes), 0.0, stream_read_gb_s);

        const double us_copy = measure_median_us([&]() {
            stream_copy_u4_kernel<<<28 * 16, 256>>>(d_a, d_b, kVecs);
        }, 30, 100);
        print_and_record(recs, "ROOFLINE_STREAM_COPY_64MB", "roofline", "64 MiB R+W",
                         us_copy, static_cast<double>(kBytes) * 2.0, 0.0, stream_read_gb_s);

        BENCH_CUDA_CHECK(cudaFree(d_a));
        BENCH_CUDA_CHECK(cudaFree(d_b));
        BENCH_CUDA_CHECK(cudaFree(d_sink));
    }

    /* -------------------------------------------------------------------------
     * 2. Core Norms & Q8_1 Quantizers
     * ------------------------------------------------------------------------- */
    {
        constexpr int K = 4096;
        std::vector<uint16_t> h_x(K), h_w(K);
        fill_random_bf16(h_x, 101u);
        fill_random_bf16(h_w, 102u, 1.0f);

        uint16_t*  d_x = nullptr;
        uint16_t*  d_w = nullptr;
        uint16_t*  d_o = nullptr;
        BlockQ8_1* d_q = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(uint16_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_w, K * sizeof(uint16_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_o, K * sizeof(uint16_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_q, (K / 32) * sizeof(BlockQ8_1)));
        BENCH_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(uint16_t), cudaMemcpyHostToDevice));
        BENCH_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), K * sizeof(uint16_t), cudaMemcpyHostToDevice));

        const double us_rms = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_rmsnorm_bf16(d_x, d_w, d_o, 1, K, 1.0e-5f, nullptr));
        });
        print_and_record(recs, "ult_rmsnorm_bf16", "core", "1x4096",
                         us_rms, K * 6.0, K * 4.0, stream_read_gb_s);

        const double us_q8 = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_quantize_bf16_to_q8_1(d_x, d_q, 1, K, nullptr));
        });
        print_and_record(recs, "ult_quantize_bf16_to_q8_1", "quant", "1x4096",
                         us_q8, K * 2.0 + (K / 32) * sizeof(BlockQ8_1), 0.0, stream_read_gb_s);

        const double us_rq8 = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_rmsnorm_q8_1_bf16(d_x, d_w, d_q, 1, K, 1.0e-5f, nullptr));
        });
        print_and_record(recs, "ult_rmsnorm_q8_1_bf16", "quant", "1x4096",
                         us_rq8, K * 4.0 + (K / 32) * sizeof(BlockQ8_1), K * 4.0, stream_read_gb_s);

        BENCH_CUDA_CHECK(cudaFree(d_x));
        BENCH_CUDA_CHECK(cudaFree(d_w));
        BENCH_CUDA_CHECK(cudaFree(d_o));
        BENCH_CUDA_CHECK(cudaFree(d_q));
    }

    /* -------------------------------------------------------------------------
     * 3. Quantized Decode GEMVs: Q4_K, Q5_K, Q6_K, IQ2_S, W2_G128 v3
     * ------------------------------------------------------------------------- */
    {
        auto bench_gemv_shape = [&](int N, int K) {
            const std::string shape = std::to_string(N) + "x" + std::to_string(K);
            const int nb256 = K / 256;
            const int nb128 = K / 128;
            const int nb32  = K / 32;

            std::vector<uint16_t> h_x(static_cast<size_t>(K));
            fill_random_bf16(h_x, 201u);

            uint16_t*  d_x = nullptr;
            BlockQ8_1* d_q = nullptr;
            uint16_t*  d_o = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(K) * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(nb32) * sizeof(BlockQ8_1)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, static_cast<size_t>(N) * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(K) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            BENCH_ULT_CHECK(ult_quantize_bf16_to_q8_1(d_x, d_q, 1, K, nullptr));

            const double flops = 2.0 * static_cast<double>(N) * static_cast<double>(K);

            /* Q4_K */
            {
                const size_t wbytes = static_cast<size_t>(N) * static_cast<size_t>(nb256) * sizeof(BlockQ4_K);
                BlockQ4_K* d_w = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
                BENCH_CUDA_CHECK(cudaMemset(d_w, 0x35, wbytes));
                const double us = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_q4k(d_w, d_q, d_o, N, K, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_q4k", "quant_gemv", shape,
                                 us, static_cast<double>(wbytes) + nb32 * sizeof(BlockQ8_1) + N * 2.0,
                                 flops, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_w));
            }
            /* Q5_K */
            {
                const size_t wbytes = static_cast<size_t>(N) * static_cast<size_t>(nb256) * sizeof(BlockQ5_K);
                BlockQ5_K* d_w = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
                BENCH_CUDA_CHECK(cudaMemset(d_w, 0x35, wbytes));
                const double us = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_q5k(d_w, d_q, d_o, N, K, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_q5k", "quant_gemv", shape,
                                 us, static_cast<double>(wbytes) + nb32 * sizeof(BlockQ8_1) + N * 2.0,
                                 flops, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_w));
            }
            /* Q6_K */
            {
                const size_t wbytes = static_cast<size_t>(N) * static_cast<size_t>(nb256) * sizeof(BlockQ6_K);
                BlockQ6_K* d_w = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
                BENCH_CUDA_CHECK(cudaMemset(d_w, 0x35, wbytes));
                const double us = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_q6k(d_w, d_q, d_o, N, K, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_q6k", "quant_gemv", shape,
                                 us, static_cast<double>(wbytes) + nb32 * sizeof(BlockQ8_1) + N * 2.0,
                                 flops, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_w));
            }
            /* IQ2_S */
            {
                const size_t wbytes = static_cast<size_t>(N) * static_cast<size_t>(nb256) * sizeof(BlockIQ2_S);
                BlockIQ2_S* d_w    = nullptr;
                uint64_t*   d_grid = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
                BENCH_CUDA_CHECK(cudaMalloc(&d_grid, 1024 * sizeof(uint64_t)));
                BENCH_CUDA_CHECK(cudaMemset(d_w, 0x25, wbytes));
                BENCH_CUDA_CHECK(cudaMemset(d_grid, 0x11, 1024 * sizeof(uint64_t)));
                const double us = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_iq2_s(d_w, d_q, d_grid, d_o, N, K, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_iq2_s", "quant_gemv", shape,
                                 us, static_cast<double>(wbytes) + nb32 * sizeof(BlockQ8_1) + N * 2.0,
                                 flops, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_w));
                BENCH_CUDA_CHECK(cudaFree(d_grid));
            }
            /* W2_G128 v3 */
            {
                const size_t wbytes = static_cast<size_t>(N) * static_cast<size_t>(nb128) * sizeof(BlockW2_G128);
                BlockW2_G128* d_w = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
                BENCH_CUDA_CHECK(cudaMemset(d_w, 0x25, wbytes));
                const double us = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_w2_g128(d_w, d_q, d_o, N, K, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_w2_g128", "quant_gemv", shape,
                                 us, static_cast<double>(wbytes) + nb32 * sizeof(BlockQ8_1) + N * 2.0,
                                 flops, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_w));
            }

            BENCH_CUDA_CHECK(cudaFree(d_x));
            BENCH_CUDA_CHECK(cudaFree(d_q));
            BENCH_CUDA_CHECK(cudaFree(d_o));
        };

        bench_gemv_shape(4096, 4096);
        bench_gemv_shape(2048, 2048);

        /* Qwen4 MoE down_proj shape (2048 x 512) for W2_G128 */
        {
            constexpr int N = 2048, K = 512;
            const size_t wbytes = static_cast<size_t>(N) * (K / 128) * sizeof(BlockW2_G128);
            BlockW2_G128* d_w = nullptr;
            BlockQ8_1*    d_q = nullptr;
            uint16_t*     d_o = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_q, (K / 32) * sizeof(BlockQ8_1)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, N * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_w, 0x25, wbytes));
            BENCH_CUDA_CHECK(cudaMemset(d_q, 0x11, (K / 32) * sizeof(BlockQ8_1)));
            const double us = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_quant_gemv_w2_g128(d_w, d_q, d_o, N, K, nullptr));
            });
            print_and_record(recs, "ult_quant_gemv_w2_g128", "quant_gemv", "2048x512 (MoE)",
                             us, static_cast<double>(wbytes) + (K / 32) * sizeof(BlockQ8_1) + N * 2.0,
                             2.0 * N * K, stream_read_gb_s);

            /* Fused W2_G128 Gate+Up+SwiGLU (MoE 512x2048) */
            {
                constexpr int Ng = 512, Kg = 2048;
                const size_t wg_bytes = static_cast<size_t>(Ng) * (Kg / 128) * sizeof(BlockW2_G128);
                BlockW2_G128 *d_wg = nullptr, *d_wu = nullptr;
                BlockQ8_1* d_qg = nullptr;
                uint16_t*  d_og = nullptr;
                BENCH_CUDA_CHECK(cudaMalloc(&d_wg, wg_bytes));
                BENCH_CUDA_CHECK(cudaMalloc(&d_wu, wg_bytes));
                BENCH_CUDA_CHECK(cudaMalloc(&d_qg, (Kg / 32) * sizeof(BlockQ8_1)));
                BENCH_CUDA_CHECK(cudaMalloc(&d_og, Ng * sizeof(uint16_t)));
                BENCH_CUDA_CHECK(cudaMemset(d_wg, 0x25, wg_bytes));
                BENCH_CUDA_CHECK(cudaMemset(d_wu, 0x25, wg_bytes));
                BENCH_CUDA_CHECK(cudaMemset(d_qg, 0x11, (Kg / 32) * sizeof(BlockQ8_1)));
                const double us_sw = measure_median_us([&]() {
                    BENCH_ULT_CHECK(ult_quant_gemv_w2_g128_swiglu(d_wg, d_wu, d_qg, d_og, Ng, Kg, nullptr));
                });
                print_and_record(recs, "ult_quant_gemv_w2_g128_swiglu", "quant_gemv", "512x2048 (MoE)",
                                 us_sw, 2.0 * static_cast<double>(wg_bytes) + (Kg / 32) * sizeof(BlockQ8_1) + Ng * 2.0,
                                 4.0 * Ng * Kg, stream_read_gb_s);
                BENCH_CUDA_CHECK(cudaFree(d_wg));
                BENCH_CUDA_CHECK(cudaFree(d_wu));
                BENCH_CUDA_CHECK(cudaFree(d_qg));
                BENCH_CUDA_CHECK(cudaFree(d_og));
            }

            BENCH_CUDA_CHECK(cudaFree(d_w));
            BENCH_CUDA_CHECK(cudaFree(d_q));
            BENCH_CUDA_CHECK(cudaFree(d_o));
        }
    }

    /* -------------------------------------------------------------------------
     * 4. Marlin W4A16 LOP3 GEMV & Q4_1 M=8 INT8 Tensor-Core GEMM
     * ------------------------------------------------------------------------- */
    {
        auto bench_w4 = [&](int N, int K, int silu) {
            const size_t q4_bytes = static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t);
            const size_t sc_bytes = static_cast<size_t>(N) * (K / 128) * sizeof(uint16_t);
            uint32_t* d_w = nullptr;
            uint16_t* d_s = nullptr;
            uint16_t* d_z = nullptr;
            uint16_t* d_x = nullptr;
            uint16_t* d_o = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_w, q4_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_s, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_z, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, N * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_w, 0x55, q4_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_s, 0x3C, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_z, 0x41, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_x, 0x3C, K * sizeof(uint16_t)));

            const double us = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_w4a16_lop3_gemv_bf16(d_w, d_s, d_z, d_x, d_o, N, K, silu, nullptr));
            });
            const std::string shape = std::to_string(N) + "x" + std::to_string(K) + (silu ? "+SiLU" : "");
            const double bytes = static_cast<double>(q4_bytes + 2 * sc_bytes) + (K + N) * 2.0;
            print_and_record(recs, "ult_w4a16_lop3_gemv_bf16", "quant_gemv", shape,
                             us, bytes, 2.0 * N * K, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_w));
            BENCH_CUDA_CHECK(cudaFree(d_s));
            BENCH_CUDA_CHECK(cudaFree(d_z));
            BENCH_CUDA_CHECK(cudaFree(d_x));
            BENCH_CUDA_CHECK(cudaFree(d_o));
        };
        bench_w4(2048, 2048, 0);
        bench_w4(8192, 2048, 1);
        bench_w4(2048, 8192, 0);

        /* Fused Marlin W4A16 LOP3 Gate+Up+SwiGLU (LFM3 MLP 8192x2048) */
        {
            constexpr int N = 8192, K = 2048;
            const size_t q4_bytes = static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t);
            const size_t sc_bytes = static_cast<size_t>(N) * (K / 128) * sizeof(uint16_t);
            uint32_t *d_wg = nullptr, *d_wu = nullptr;
            uint16_t *d_sg = nullptr, *d_zg = nullptr, *d_su = nullptr, *d_zu = nullptr, *d_x = nullptr, *d_o = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_wg, q4_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_wu, q4_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_sg, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_zg, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_su, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_zu, sc_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, N * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_wg, 0x55, q4_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_wu, 0x55, q4_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_sg, 0x3C, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_zg, 0x41, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_su, 0x3C, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_zu, 0x41, sc_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_x,  0x3C, K * sizeof(uint16_t)));

            const double us_gu = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_w4a16_lop3_gate_up_swiglu_bf16(
                    d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x, d_o, N, K, nullptr));
            });
            const double bytes = 2.0 * static_cast<double>(q4_bytes + 2 * sc_bytes) + (K + N) * 2.0;
            print_and_record(recs, "ult_w4a16_lop3_gate_up_swiglu", "quant_gemv", "8192x2048 (LFM3)",
                             us_gu, bytes, 4.0 * N * K, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_wg)); BENCH_CUDA_CHECK(cudaFree(d_wu));
            BENCH_CUDA_CHECK(cudaFree(d_sg)); BENCH_CUDA_CHECK(cudaFree(d_zg));
            BENCH_CUDA_CHECK(cudaFree(d_su)); BENCH_CUDA_CHECK(cudaFree(d_zu));
            BENCH_CUDA_CHECK(cudaFree(d_x));  BENCH_CUDA_CHECK(cudaFree(d_o));
        }

        /* Q4_1 M=8 INT8 TC */
        auto bench_q4_m8 = [&](int N, int K, int T) {
            const size_t wbytes = static_cast<size_t>(N) * (K / 32) * sizeof(BlockQ4_1);
            const size_t xbytes = static_cast<size_t>(T) * (K / 32) * sizeof(BlockQ8_1);
            BlockQ4_1* d_w = nullptr;
            BlockQ8_1* d_x = nullptr;
            uint16_t*  d_o = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_w, wbytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_x, xbytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, static_cast<size_t>(T) * N * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_w, 0x35, wbytes));
            BENCH_CUDA_CHECK(cudaMemset(d_x, 0x11, xbytes));

            const double us = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_q4_1_tc_m8_bf16(d_w, d_x, d_o, N, K, T, nullptr));
            });
            const std::string shape = "T" + std::to_string(T) + " " + std::to_string(N) + "x" + std::to_string(K);
            const double bytes = static_cast<double>(wbytes + xbytes) + static_cast<double>(T) * N * 2.0;
            print_and_record(recs, "ult_q4_1_tc_m8_bf16", "quant_tc", shape,
                             us, bytes, 2.0 * T * N * K, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_w));
            BENCH_CUDA_CHECK(cudaFree(d_x));
            BENCH_CUDA_CHECK(cudaFree(d_o));
        };
        bench_q4_m8(4096, 2560, 8);
        bench_q4_m8(10240, 2560, 8);
    }

    /* -------------------------------------------------------------------------
     * 5. Attention: GQA-Shared Split-KV INT8 dp4a (512..128K) & Quest-64 (128K)
     * ------------------------------------------------------------------------- */
    {
        constexpr int n_q = 16, n_kv = 4, hd = 128, pg = 16, max_seq = 131072;
        const int num_pages = max_seq / pg;
        const size_t kv_elems = static_cast<size_t>(max_seq) * n_kv * hd;
        const size_t sc_elems = static_cast<size_t>(max_seq) * n_kv;

        uint16_t* d_q  = nullptr;
        int8_t*   d_kc = nullptr;
        int8_t*   d_vc = nullptr;
        float*    d_ks = nullptr;
        float*    d_vs = nullptr;
        int32_t*  d_bt = nullptr;
        float*    d_po = nullptr;
        float*    d_pm = nullptr;
        float*    d_pl = nullptr;
        uint16_t* d_o  = nullptr;

        BENCH_CUDA_CHECK(cudaMalloc(&d_q, n_q * hd * sizeof(uint16_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_kc, kv_elems));
        BENCH_CUDA_CHECK(cudaMalloc(&d_vc, kv_elems));
        BENCH_CUDA_CHECK(cudaMalloc(&d_ks, sc_elems * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_vs, sc_elems * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_po, n_q * 32 * hd * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_pm, n_q * 32 * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_pl, n_q * 32 * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_o, n_q * hd * sizeof(uint16_t)));

        std::vector<int32_t> h_bt(num_pages);
        for (int i = 0; i < num_pages; ++i) h_bt[i] = i;
        BENCH_CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        BENCH_CUDA_CHECK(cudaMemset(d_q, 0x3C, n_q * hd * sizeof(uint16_t)));
        BENCH_CUDA_CHECK(cudaMemset(d_kc, 0x05, kv_elems));
        BENCH_CUDA_CHECK(cudaMemset(d_vc, 0x05, kv_elems));
        std::vector<float> h_ones(sc_elems, 0.01f);
        BENCH_CUDA_CHECK(cudaMemcpy(d_ks, h_ones.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice));
        BENCH_CUDA_CHECK(cudaMemcpy(d_vs, h_ones.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int seq : {512, 4096, 16384, 131072}) {
            const int n_splits = (seq <= 2048) ? 8 : ((seq <= 16384) ? 16 : 32);
            const double us = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_attn_gqa_paged_splitk_i8(
                    d_q, d_kc, d_vc, d_ks, d_vs, d_bt, d_po, d_pm, d_pl, d_o,
                    n_q, n_kv, hd, pg, seq, n_splits, scale, nullptr));
            }, 20, 60);
            const double bytes = 2.0 * static_cast<double>(seq) * n_kv * (hd + 4);
            print_and_record(recs, "ult_attn_gqa_paged_splitk_i8", "attn",
                             "16Q/4KV seq=" + std::to_string(seq),
                             us, bytes, 4.0 * n_q * seq * hd, stream_read_gb_s);
        }

        /* Quest-64 @ 128K */
        {
            constexpr int n_qpages = max_seq / 64; /* 2048 */
            int8_t*  d_kmin = nullptr;
            int8_t*  d_kmax = nullptr;
            float*   d_ps   = nullptr;
            float*   d_sc   = nullptr;
            int32_t* d_top  = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_kmin, static_cast<size_t>(n_qpages) * n_kv * hd));
            BENCH_CUDA_CHECK(cudaMalloc(&d_kmax, static_cast<size_t>(n_qpages) * n_kv * hd));
            BENCH_CUDA_CHECK(cudaMalloc(&d_ps, static_cast<size_t>(n_qpages) * n_kv * sizeof(float)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(n_kv) * n_qpages * sizeof(float)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_top, static_cast<size_t>(n_kv) * 64 * sizeof(int32_t)));
            BENCH_ULT_CHECK(ult_attn_quest_build_bounds_64(
                d_kc, d_ks, d_bt, d_kmin, d_kmax, d_ps, n_kv, hd, pg, max_seq, nullptr));

            const double us = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_attn_quest_scout_64(
                    d_q, d_kmin, d_kmax, d_ps, d_sc, d_top, n_q, n_kv, hd, n_qpages, 64, nullptr));
            }, 20, 60);
            const double bytes = 2.0 * static_cast<double>(n_qpages) * n_kv * hd;
            print_and_record(recs, "ult_attn_quest_scout_topk_64", "attn", "128K (2048pg->64)",
                             us, bytes, 0.0, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_kmin));
            BENCH_CUDA_CHECK(cudaFree(d_kmax));
            BENCH_CUDA_CHECK(cudaFree(d_ps));
            BENCH_CUDA_CHECK(cudaFree(d_sc));
            BENCH_CUDA_CHECK(cudaFree(d_top));
        }

        BENCH_CUDA_CHECK(cudaFree(d_q));
        BENCH_CUDA_CHECK(cudaFree(d_kc));
        BENCH_CUDA_CHECK(cudaFree(d_vc));
        BENCH_CUDA_CHECK(cudaFree(d_ks));
        BENCH_CUDA_CHECK(cudaFree(d_vs));
        BENCH_CUDA_CHECK(cudaFree(d_bt));
        BENCH_CUDA_CHECK(cudaFree(d_po));
        BENCH_CUDA_CHECK(cudaFree(d_pm));
        BENCH_CUDA_CHECK(cudaFree(d_pl));
        BENCH_CUDA_CHECK(cudaFree(d_o));
    }

    /* -------------------------------------------------------------------------
     * 6. MoE Routing & Direct-Quantized INT8 Tensor-Core Prefill (Q4_1 & W2_G128)
     * ------------------------------------------------------------------------- */
    {
        /* MoE Top-K Router (E=256, K=8, B=1) */
        float*   d_logits = nullptr;
        int32_t* d_ids    = nullptr;
        float*   d_wts    = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_logits, 256 * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_ids, 8 * sizeof(int32_t)));
        BENCH_CUDA_CHECK(cudaMalloc(&d_wts, 8 * sizeof(float)));
        BENCH_CUDA_CHECK(cudaMemset(d_logits, 0x3E, 256 * sizeof(float)));

        const double us_route = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_moe_topk_route_f32(d_logits, d_ids, d_wts, 1, 256, 8, nullptr));
        });
        print_and_record(recs, "ult_moe_topk_route_f32", "moe", "B=1 E=256 K=8",
                         us_route, 256 * 4.0, 0.0, stream_read_gb_s);
        BENCH_CUDA_CHECK(cudaFree(d_logits));
        BENCH_CUDA_CHECK(cudaFree(d_ids));
        BENCH_CUDA_CHECK(cudaFree(d_wts));

        /* Direct-Quantized INT8 TC Prefill */
        auto bench_prefill = [&](int M, int N, int K) {
            const std::string shape = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
            const size_t a_bytes  = static_cast<size_t>(M) * (K / 32) * sizeof(BlockQ8_1);
            const size_t q4_bytes = static_cast<size_t>(N) * (K / 32) * sizeof(BlockQ4_1);
            const size_t w2_bytes = static_cast<size_t>(N) * (K / 128) * sizeof(BlockW2_G128);
            const size_t o_bytes  = static_cast<size_t>(M) * N * sizeof(uint16_t);

            BlockQ8_1*    d_a  = nullptr;
            BlockQ4_1*    d_q4 = nullptr;
            BlockW2_G128* d_w2 = nullptr;
            uint16_t*     d_o  = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_a, a_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_q4, q4_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_w2, w2_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_o, o_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_a, 0x11, a_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_q4, 0x35, q4_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_w2, 0x25, w2_bytes));

            const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

            const double us_q4 = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_moe_prefill_tc_q4_1(d_a, d_q4, d_o, M, N, K, nullptr));
            }, 25, 80);
            print_and_record(recs, "ult_moe_prefill_tc_q4_1", "prefill_tc", shape,
                             us_q4, static_cast<double>(a_bytes + q4_bytes + o_bytes), flops, stream_read_gb_s);

            const double us_w2 = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult_moe_prefill_tc_w2_g128(d_a, d_w2, d_o, M, N, K, nullptr));
            }, 25, 80);
            print_and_record(recs, "ult_moe_prefill_tc_w2_g128", "prefill_tc", shape,
                             us_w2, static_cast<double>(a_bytes + w2_bytes + o_bytes), flops, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_a));
            BENCH_CUDA_CHECK(cudaFree(d_q4));
            BENCH_CUDA_CHECK(cudaFree(d_w2));
            BENCH_CUDA_CHECK(cudaFree(d_o));
        };

        bench_prefill(256, 4096, 4096);
        bench_prefill(512, 2048, 2048);
        bench_prefill(64, 1024, 2048);
    }

    /* -------------------------------------------------------------------------
     * 7. Cooperative Persistent Decode Megakernel (4-layer & 24-layer LFM3-1.7B)
     * ------------------------------------------------------------------------- */
    {
        auto bench_mega = [&](int num_layers, int H, int I, const std::string& label) {
            const size_t w_hh_bytes = static_cast<size_t>(H) * (H / 2);
            const size_t s_hh_bytes = static_cast<size_t>(H) * (H / 32) * sizeof(uint16_t);
            const size_t w_gu_bytes = static_cast<size_t>(I) * 2 * (H / 2);
            const size_t s_gu_bytes = static_cast<size_t>(I) * 2 * (H / 32) * sizeof(uint16_t);
            const size_t w_dn_bytes = static_cast<size_t>(H) * (I / 2);
            const size_t s_dn_bytes = static_cast<size_t>(H) * (I / 32) * sizeof(uint16_t);

            /* Share 1 layer weight slab across num_layers for benchmarking (fits VRAM cleanly) */
            uint16_t* d_x   = nullptr;
            uint16_t* d_tmp = nullptr;
            uint16_t* d_mlp = nullptr;
            uint16_t* d_rw  = nullptr;
            uint16_t* d_cw  = nullptr;
            uint16_t* d_st  = nullptr;
            uint8_t*  d_w1  = nullptr;
            uint16_t* d_s1  = nullptr;
            uint8_t*  d_wgu = nullptr;
            uint16_t* d_sgu = nullptr;
            uint8_t*  d_wdn = nullptr;
            uint16_t* d_sdn = nullptr;

            uint16_t* d_tmp2 = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_x, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_tmp, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_tmp2, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_mlp, I * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_rw, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_cw, H * 7 * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_st, H * 6 * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMalloc(&d_w1, w_hh_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_s1, s_hh_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_wgu, w_gu_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_sgu, s_gu_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_wdn, w_dn_bytes));
            BENCH_CUDA_CHECK(cudaMalloc(&d_sdn, s_dn_bytes));

            BENCH_CUDA_CHECK(cudaMemset(d_x, 0x3C, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_rw, 0x3C, H * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_cw, 0x3C, H * 7 * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_st, 0x00, H * 6 * sizeof(uint16_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_w1, 0x55, w_hh_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_s1, 0x3C, s_hh_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_wgu, 0x55, w_gu_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_sgu, 0x3C, s_gu_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_wdn, 0x55, w_dn_bytes));
            BENCH_CUDA_CHECK(cudaMemset(d_sdn, 0x3C, s_dn_bytes));

            std::vector<UltMegaOp> h_ops;
            h_ops.reserve(static_cast<size_t>(num_layers) * 9 + 1);
            for (int l = 0; l < num_layers; ++l) {
                UltMegaOp op{};
                /* 1. RMSNorm */
                op = {}; op.op_type = ULT_MEGA_OP_RMSNORM; op.dim_k = H; op.scalar_f32 = 1.0e-5f;
                op.src_a = d_x; op.src_b = d_rw; op.dst = d_tmp;
                h_ops.push_back(op);
                /* 2. W4A16 in_proj (non-aliasing d_tmp -> d_tmp2) */
                op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_w1; op.src_c = d_s1; op.dst = d_tmp2;
                h_ops.push_back(op);
                /* 3. ShortConv L=7 (non-aliasing d_tmp2 -> d_tmp) */
                op = {}; op.op_type = ULT_MEGA_OP_SHORTCONV_L7; op.dim_k = H; op.aux_u32 = 7;
                op.flags = ULT_MEGA_FLAG_NO_STATE_UPDATE;
                op.src_a = d_tmp2; op.src_b = d_cw; op.dst = d_tmp; op.aux_ptr = d_st;
                h_ops.push_back(op);
                /* 4. W4A16 out_proj (non-aliasing d_tmp -> d_tmp2) */
                op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_w1; op.src_c = d_s1; op.dst = d_tmp2;
                h_ops.push_back(op);
                /* 5. Residual Add */
                op = {}; op.op_type = ULT_MEGA_OP_RESIDUAL_ADD; op.dim_k = H; op.scalar_f32 = 1.0f;
                op.src_a = d_x; op.src_b = d_tmp2; op.dst = d_x;
                h_ops.push_back(op);
                /* 6. Post-Attn RMSNorm */
                op = {}; op.op_type = ULT_MEGA_OP_RMSNORM; op.dim_k = H; op.scalar_f32 = 1.0e-5f;
                op.src_a = d_x; op.src_b = d_rw; op.dst = d_tmp;
                h_ops.push_back(op);
                /* 7. Fused SwiGLU Gate+Up */
                op = {}; op.op_type = ULT_MEGA_OP_SWIGLU_MLP; op.dim_m = I; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_wgu; op.src_c = d_sgu; op.dst = d_mlp;
                h_ops.push_back(op);
                /* 8. W4A16 down_proj */
                op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = I; op.aux_u32 = 32;
                op.src_a = d_mlp; op.src_b = d_wdn; op.src_c = d_sdn; op.dst = d_tmp2;
                h_ops.push_back(op);
                /* 9. Residual Add */
                op = {}; op.op_type = ULT_MEGA_OP_RESIDUAL_ADD; op.dim_k = H; op.scalar_f32 = 1.0f;
                op.src_a = d_x; op.src_b = d_tmp2; op.dst = d_x;
                h_ops.push_back(op);
            }
            UltMegaOp end_op{};
            end_op.op_type = ULT_MEGA_OP_END;
            h_ops.push_back(end_op);

            UltMegaOp* d_ops = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_ops, h_ops.size() * sizeof(UltMegaOp)));
            BENCH_CUDA_CHECK(cudaMemcpy(d_ops, h_ops.data(), h_ops.size() * sizeof(UltMegaOp), cudaMemcpyHostToDevice));

            UltMegaDecodeParams params{};
            params.d_ops      = d_ops;
            params.num_ops    = static_cast<int>(h_ops.size());
            params.hidden_dim = H;

            const double bytes_per_layer =
                static_cast<double>(2 * (w_hh_bytes + s_hh_bytes) + (w_gu_bytes + s_gu_bytes) + (w_dn_bytes + s_dn_bytes));
            const double total_bytes = bytes_per_layer * static_cast<double>(num_layers);
            const double total_flops = 2.0 * static_cast<double>(num_layers) * (2.0 * H * H + 3.0 * H * I);

            uint32_t* d_bar = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_bar, 2 * sizeof(uint32_t)));
            BENCH_CUDA_CHECK(cudaMemset(d_bar, 0, 2 * sizeof(uint32_t)));

            /* Build mathematically identical fused 7-op/layer tape (ZERO aliasing, ZERO double-residual!). */
            std::vector<UltMegaOp> h_ops_fused;
            for (int l = 0; l < num_layers; ++l) {
                UltMegaOp op{};
                if (l == 0) {
                    op = {}; op.op_type = ULT_MEGA_OP_RMSNORM; op.dim_k = H; op.scalar_f32 = 1.0e-5f;
                    op.src_a = d_x; op.src_b = d_rw; op.dst = d_tmp;
                    h_ops_fused.push_back(op);
                } else {
                    op = {}; op.op_type = ULT_MEGA_OP_RESIDUAL_RMSNORM; op.dim_k = H; op.scalar_f32 = 1.0e-5f;
                    op.src_a = d_x; op.src_b = d_tmp2; op.src_c = d_rw; op.aux_ptr = d_x; op.dst = d_tmp;
                    h_ops_fused.push_back(op);
                }
                op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_w1; op.src_c = d_s1; op.dst = d_tmp2;
                h_ops_fused.push_back(op);
                op = {}; op.op_type = ULT_MEGA_OP_SHORTCONV_L7; op.dim_k = H; op.aux_u32 = 7;
                op.flags = ULT_MEGA_FLAG_NO_STATE_UPDATE;
                op.src_a = d_tmp2; op.src_b = d_cw; op.dst = d_tmp; op.aux_ptr = d_st;
                h_ops_fused.push_back(op);
                op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_w1; op.src_c = d_s1; op.dst = d_tmp2;
                h_ops_fused.push_back(op);
                op = {}; op.op_type = ULT_MEGA_OP_RESIDUAL_RMSNORM; op.dim_k = H; op.scalar_f32 = 1.0e-5f;
                op.src_a = d_x; op.src_b = d_tmp2; op.src_c = d_rw; op.aux_ptr = d_x; op.dst = d_tmp;
                h_ops_fused.push_back(op);
                op = {}; op.op_type = ULT_MEGA_OP_SWIGLU_MLP; op.dim_m = I; op.dim_k = H; op.aux_u32 = 32;
                op.src_a = d_tmp; op.src_b = d_wgu; op.src_c = d_sgu; op.dst = d_mlp;
                h_ops_fused.push_back(op);
                if (l + 1 == num_layers) {
                    op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV_RESIDUAL; op.dim_m = H; op.dim_k = I; op.aux_u32 = 32;
                    op.scalar_f32 = 1.0f; op.src_a = d_mlp; op.src_b = d_wdn; op.src_c = d_sdn; op.aux_ptr = d_x; op.dst = d_x;
                    h_ops_fused.push_back(op);
                } else {
                    op = {}; op.op_type = ULT_MEGA_OP_W4A16_GEMV; op.dim_m = H; op.dim_k = I; op.aux_u32 = 32;
                    op.src_a = d_mlp; op.src_b = d_wdn; op.src_c = d_sdn; op.dst = d_tmp2;
                    h_ops_fused.push_back(op);
                }
            }
            h_ops_fused.push_back(end_op);
            UltMegaOp* d_ops_fused = nullptr;
            BENCH_CUDA_CHECK(cudaMalloc(&d_ops_fused, h_ops_fused.size() * sizeof(UltMegaOp)));
            BENCH_CUDA_CHECK(cudaMemcpy(d_ops_fused, h_ops_fused.data(), h_ops_fused.size() * sizeof(UltMegaOp), cudaMemcpyHostToDevice));
            UltMegaDecodeParams params_fused{d_ops_fused, static_cast<int>(h_ops_fused.size()), H, 0};

            /* Numerical parity check: fused 7-op tape vs 9-op v1_ref from identical initial d_x! */
            std::vector<uint16_t> h_x_init(H, ult::f32_to_bf16(0.125f));
            std::vector<uint16_t> h_out_v1(H), h_out_v2(H);
            BENCH_CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), H * 2, cudaMemcpyHostToDevice));
            BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v1_ref(&params, nullptr, num_layers, 3, nullptr));
            BENCH_CUDA_CHECK(cudaMemcpy(h_out_v1.data(), d_x, H * 2, cudaMemcpyDeviceToHost));
            BENCH_CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), H * 2, cudaMemcpyHostToDevice));
            BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v2(&params_fused, nullptr, num_layers, 3, d_bar, 1, nullptr));
            BENCH_CUDA_CHECK(cudaMemcpy(h_out_v2.data(), d_x, H * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fv1(H), fv2(H);
            for (int i = 0; i < H; ++i) { fv1[i] = ult::bf16_to_f32(h_out_v1[i]); fv2[i] = ult::bf16_to_f32(h_out_v2[i]); }
            const double mega_cos = ult::test::compute_cosine_f32(fv1.data(), fv2.data(), H);
            if (mega_cos < 0.9999) {
                std::fprintf(stderr, "FAIL: megakernel fused7op vs v1_ref parity %s cos=%.7f\n", label.c_str(), mega_cos);
                std::exit(1);
            }
            std::printf("  [parity] %s v2_fused7op vs v1_ref_9op cos=%.7f\n", label.c_str(), mega_cos);

            const double us_v1 = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v1_ref(&params, nullptr, num_layers, 3, nullptr));
            }, 15, 60);
            print_and_record(recs, "ult_mega_v1_ref_cpasync", "megakernel", label,
                             us_v1, total_bytes, total_flops, stream_read_gb_s);

            const double us_v2_cg = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v2(&params, nullptr, num_layers, 3, nullptr, 0, nullptr));
            }, 15, 60);
            print_and_record(recs, "ult_mega_v2_cg_9op", "megakernel", label,
                             us_v2_cg, total_bytes, total_flops, stream_read_gb_s);

            const double us_v2_sense = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v2(&params, nullptr, num_layers, 3, d_bar, 1, nullptr));
            }, 15, 60);
            print_and_record(recs, "ult_mega_v2_sense_9op", "megakernel", label,
                             us_v2_sense, total_bytes, total_flops, stream_read_gb_s);

            const double us_v2_fused_cg = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v2(&params_fused, nullptr, num_layers, 3, nullptr, 0, nullptr));
            }, 15, 60);
            print_and_record(recs, "ult_mega_v2_fused7op_cg", "megakernel", label,
                             us_v2_fused_cg, total_bytes, total_flops, stream_read_gb_s);

            const double us_v2_fused_sn = measure_median_us([&]() {
                BENCH_ULT_CHECK(ult::megakernel::ult_megakernel_decode_step_v2(&params_fused, nullptr, num_layers, 3, d_bar, 1, nullptr));
            }, 15, 60);
            print_and_record(recs, "ult_mega_v2_fused7op_sn", "megakernel", label,
                             us_v2_fused_sn, total_bytes, total_flops, stream_read_gb_s);

            BENCH_CUDA_CHECK(cudaFree(d_bar));
            BENCH_CUDA_CHECK(cudaFree(d_ops_fused));
            BENCH_CUDA_CHECK(cudaFree(d_ops));
            BENCH_CUDA_CHECK(cudaFree(d_x));
            BENCH_CUDA_CHECK(cudaFree(d_tmp));
            BENCH_CUDA_CHECK(cudaFree(d_tmp2));
            BENCH_CUDA_CHECK(cudaFree(d_mlp));
            BENCH_CUDA_CHECK(cudaFree(d_rw));
            BENCH_CUDA_CHECK(cudaFree(d_cw));
            BENCH_CUDA_CHECK(cudaFree(d_st));
            BENCH_CUDA_CHECK(cudaFree(d_w1));
            BENCH_CUDA_CHECK(cudaFree(d_s1));
            BENCH_CUDA_CHECK(cudaFree(d_wgu));
            BENCH_CUDA_CHECK(cudaFree(d_sgu));
            BENCH_CUDA_CHECK(cudaFree(d_wdn));
            BENCH_CUDA_CHECK(cudaFree(d_sdn));
        };

        bench_mega(4, 512, 1024, "4L H512/I1024");
        bench_mega(24, 2048, 8192, "24L LFM3 H2048/I8K");
    }

    /* -------------------------------------------------------------------------
     * 8. Round 4 Moonshots (Paired A/B):
     *    - 1x M=4 vs 4x M=1 W4A16 GEMV, W4A16 SwiGLU, and Q4_K GEMV
     *    - Fused residual_rmsnorm_q8_1 vs unfused (separate rmsnorm + quant)
     *    - Ampere L2 persisting cache window pinned vs unpinned (2 MiB hot weight)
     * ------------------------------------------------------------------------- */
    {
        constexpr int N = 2048, K = 2048, M = 4;
        const int n_g128 = K / 128;
        const int n_q8   = K / 32;
        const size_t q4_bytes = static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t);
        const size_t sc_bytes = static_cast<size_t>(N) * n_g128 * sizeof(uint16_t);
        const double weight_bytes = static_cast<double>(q4_bytes + 2 * sc_bytes);

        uint32_t *d_wg = nullptr, *d_wu = nullptr;
        uint16_t *d_sg = nullptr, *d_zg = nullptr, *d_su = nullptr, *d_zu = nullptr;
        uint16_t *d_x = nullptr, *d_o1 = nullptr, *d_o4 = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_wg, q4_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_wu, q4_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_sg, sc_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_zg, sc_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_su, sc_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_zu, sc_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
        BENCH_CUDA_CHECK(cudaMalloc(&d_o1, M * N * 2));
        BENCH_CUDA_CHECK(cudaMalloc(&d_o4, M * N * 2));
        BENCH_CUDA_CHECK(cudaMemset(d_wg, 0x55, q4_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_wu, 0x66, q4_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_sg, 0x3C, sc_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_zg, 0x41, sc_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_su, 0x3C, sc_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_zu, 0x41, sc_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_x, 0x3C, M * K * 2));

        const double us_w4_4x1 = measure_median_us([&]() {
            for (int m = 0; m < M; ++m) {
                BENCH_ULT_CHECK(ult_w4a16_lop3_gemv_bf16(d_wg, d_sg, d_zg, d_x + m * K, d_o1 + m * N, N, K, 0, nullptr));
            }
        });
        const double us_w4_m4 = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_w4a16_lop3_gemv_m4_bf16(d_wg, d_sg, d_zg, d_x, d_o4, N, K, M, 0, nullptr));
        });
        print_and_record(recs, "r4_w4a16_4xM1_ref", "round4_m4", "2048x2048", us_w4_4x1, 4.0 * weight_bytes, 8.0 * N * K, stream_read_gb_s);
        print_and_record(recs, "r4_w4a16_1xM4", "round4_m4", "2048x2048", us_w4_m4, weight_bytes, 8.0 * N * K, stream_read_gb_s);

        const double us_sw_4x1 = measure_median_us([&]() {
            for (int m = 0; m < M; ++m) {
                BENCH_ULT_CHECK(ult_w4a16_lop3_gate_up_swiglu_bf16(d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x + m * K, d_o1 + m * N, N, K, nullptr));
            }
        });
        const double us_sw_m4 = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_w4a16_lop3_gate_up_swiglu_m4_bf16(d_wg, d_sg, d_zg, d_wu, d_su, d_zu, d_x, d_o4, N, K, M, nullptr));
        });
        print_and_record(recs, "r4_w4a16_swiglu_4xM1", "round4_m4", "2048x2048", us_sw_4x1, 8.0 * weight_bytes, 16.0 * N * K, stream_read_gb_s);
        print_and_record(recs, "r4_w4a16_swiglu_1xM4", "round4_m4", "2048x2048", us_sw_m4, 2.0 * weight_bytes, 16.0 * N * K, stream_read_gb_s);

        /* L2 persisting cache window paired A/B on 2 MiB W4A16 hot weight */
        const double us_l2_off = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_w4a16_lop3_gemv_bf16(d_wg, d_sg, d_zg, d_x, d_o1, N, K, 0, nullptr));
        });
        const ult_status_t pin_st = ult_l2_pin_window(d_wg, q4_bytes, 1.0f, nullptr);
        const double us_l2_on = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_w4a16_lop3_gemv_bf16(d_wg, d_sg, d_zg, d_x, d_o1, N, K, 0, nullptr));
        });
        if (pin_st == ULT_OK) {
            BENCH_ULT_CHECK(ult_l2_reset_window(nullptr));
        }
        print_and_record(recs, "r4_l2_unpinned_2MB", "round4_l2", "2048x2048", us_l2_off, weight_bytes, 2.0 * N * K, stream_read_gb_s);
        print_and_record(recs, "r4_l2_pinned_2MB", "round4_l2", "2048x2048", us_l2_on, weight_bytes, 2.0 * N * K, stream_read_gb_s);

        /* Q4_K M=4 vs 4x M=1 */
        const size_t q4k_bytes = static_cast<size_t>(N) * (K / 256) * sizeof(BlockQ4_K);
        BlockQ4_K* d_q4k = nullptr;
        BlockQ8_1* d_q8  = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_q4k, q4k_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_q8, M * n_q8 * sizeof(BlockQ8_1)));
        BENCH_CUDA_CHECK(cudaMemset(d_q4k, 0x35, q4k_bytes));
        BENCH_CUDA_CHECK(cudaMemset(d_q8, 0x11, M * n_q8 * sizeof(BlockQ8_1)));

        const double us_q4k_4x1 = measure_median_us([&]() {
            for (int m = 0; m < M; ++m) {
                BENCH_ULT_CHECK(ult_quant_gemv_q4k(d_q4k, d_q8 + m * n_q8, d_o1 + m * N, N, K, nullptr));
            }
        });
        const double us_q4k_m4 = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_quant_gemv_q4k_m4(d_q4k, d_q8, d_o4, N, K, M, nullptr));
        });
        print_and_record(recs, "r4_q4k_4xM1_ref", "round4_m4", "2048x2048", us_q4k_4x1, 4.0 * q4k_bytes, 8.0 * N * K, stream_read_gb_s);
        print_and_record(recs, "r4_q4k_1xM4", "round4_m4", "2048x2048", us_q4k_m4, q4k_bytes, 8.0 * N * K, stream_read_gb_s);

        /* Fair paired A/B: unfused (res_add + rmsnorm_bf16 + quantize_q8_1) vs fused (res_rmsnorm_q8_1)
         * using distinct non-aliasing input buffers d_x and d_x + K. */
        const uint16_t* d_res_b = d_x + K;
        const double us_norm_unfused = measure_median_us([&]() {
            bench_res_add_bf16_kernel<<<(K + 255) / 256, 256>>>(d_x, d_res_b, d_o4, K);
            BENCH_ULT_CHECK(ult_rmsnorm_bf16(d_o4, d_sg, d_o1, 1, K, 1e-5f, nullptr));
            BENCH_ULT_CHECK(ult_quantize_bf16_to_q8_1(d_o1, d_q8, 1, K, nullptr));
        });
        const double us_norm_fused = measure_median_us([&]() {
            BENCH_ULT_CHECK(ult_residual_rmsnorm_q8_1_bf16(d_x, d_res_b, d_sg, d_o4, d_q8, 1, K, 1e-5f, nullptr));
        });
        const double norm_bytes = static_cast<double>(4 * K * 2 + n_q8 * sizeof(BlockQ8_1));
        print_and_record(recs, "r4_res_norm_q8_unfused", "round4_fuse", "1x2048", us_norm_unfused, norm_bytes, 0.0, stream_read_gb_s);
        print_and_record(recs, "r4_res_norm_q8_fused", "round4_fuse", "1x2048", us_norm_fused, norm_bytes, 0.0, stream_read_gb_s);

        BENCH_CUDA_CHECK(cudaFree(d_q4k));
        BENCH_CUDA_CHECK(cudaFree(d_q8));
        BENCH_CUDA_CHECK(cudaFree(d_wg));
        BENCH_CUDA_CHECK(cudaFree(d_wu));
        BENCH_CUDA_CHECK(cudaFree(d_sg));
        BENCH_CUDA_CHECK(cudaFree(d_zg));
        BENCH_CUDA_CHECK(cudaFree(d_su));
        BENCH_CUDA_CHECK(cudaFree(d_zu));
        BENCH_CUDA_CHECK(cudaFree(d_x));
        BENCH_CUDA_CHECK(cudaFree(d_o1));
        BENCH_CUDA_CHECK(cudaFree(d_o4));
    }

    std::printf("====================================================================================================\n");

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open JSON output: %s\n", json_path.c_str());
            return 1;
        }
        ofs << "{\n";
        ofs << "  \"gpu\": \"" << info.name << "\",\n";
        ofs << "  \"sm\": \"" << info.sm_major << info.sm_minor << "\",\n";
        ofs << "  \"sms\": " << info.multiprocessor_count << ",\n";
        ofs << "  \"stream_read_gb_s\": " << stream_read_gb_s << ",\n";
        ofs << "  \"results\": [\n";
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto& r = recs[i];
            ofs << "    {\"name\": \"" << r.name << "\", \"category\": \"" << r.category
                << "\", \"shape\": \"" << r.shape << "\", \"median_us\": " << r.median_us
                << ", \"gb_s\": " << r.gb_s << ", \"pct_stream\": " << r.pct_stream
                << ", \"tflops\": " << r.tflops << "}"
                << (i + 1 < recs.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        std::printf("Wrote JSON benchmark report to %s\n", json_path.c_str());
    }

    return 0;
}
