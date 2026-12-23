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
#include "ult/ult_c_api.h"

namespace {

/* Compile-time ABI size assertions across every quantization block struct */
static_assert(sizeof(BlockQ8_1)     == 36,  "ABI mismatch: BlockQ8_1");
static_assert(sizeof(BlockQ8_1_Pre) == 40,  "ABI mismatch: BlockQ8_1_Pre");
static_assert(sizeof(BlockQ4_K)     == 144, "ABI mismatch: BlockQ4_K");
static_assert(sizeof(BlockQ5_K)     == 176, "ABI mismatch: BlockQ5_K");
static_assert(sizeof(BlockQ6_K)     == 210, "ABI mismatch: BlockQ6_K");
static_assert(sizeof(BlockIQ2_S)    == 82,  "ABI mismatch: BlockIQ2_S");
static_assert(sizeof(BlockIQ3_XXS)  == 98,  "ABI mismatch: BlockIQ3_XXS");
static_assert(sizeof(BlockIQ3_S)    == 110, "ABI mismatch: BlockIQ3_S");
static_assert(sizeof(BlockW2_G128)  == 36,  "ABI mismatch: BlockW2_G128");
static_assert(sizeof(BlockQ4_1)     == 20,  "ABI mismatch: BlockQ4_1");
static_assert(sizeof(BlockQ3_1_G64) == 28,  "ABI mismatch: BlockQ3_1_G64");

void rmsnorm_cpu_oracle_f64(
    const std::vector<uint16_t>& x_bf16,
    const std::vector<uint16_t>& w_bf16,
    std::vector<float>&          out_f32,
    int                          rows,
    int                          hidden_dim,
    double                       eps
) {
    out_f32.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden_dim));
    for (int r = 0; r < rows; ++r) {
        const std::size_t base =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden_dim);
        double sum_sq = 0.0;
        for (int c = 0; c < hidden_dim; ++c) {
            const double v = static_cast<double>(ult::bf16_to_f32(x_bf16[base + static_cast<std::size_t>(c)]));
            sum_sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_dim) + eps);
        for (int c = 0; c < hidden_dim; ++c) {
            const double v = static_cast<double>(ult::bf16_to_f32(x_bf16[base + static_cast<std::size_t>(c)]));
            const double w = static_cast<double>(ult::bf16_to_f32(w_bf16[static_cast<std::size_t>(c)]));
            out_f32[base + static_cast<std::size_t>(c)] = static_cast<float>(v * inv_rms * w);
        }
    }
}

void run_rmsnorm_case(int rows, int hidden_dim, float eps, bool report_timing) {
    std::mt19937 rng(42u + static_cast<uint32_t>(hidden_dim));
    std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

    const std::size_t total =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden_dim);
    std::vector<uint16_t> h_x(total);
    std::vector<uint16_t> h_w(static_cast<std::size_t>(hidden_dim));
    std::vector<uint16_t> h_out(total, 0u);

    for (std::size_t i = 0; i < total; ++i) {
        h_x[i] = ult::f32_to_bf16(dist_x(rng));
    }
    for (int c = 0; c < hidden_dim; ++c) {
        h_w[static_cast<std::size_t>(c)] = ult::f32_to_bf16(dist_w(rng));
    }

    std::vector<float> ref_f32;
    rmsnorm_cpu_oracle_f64(h_x, h_w, ref_f32, rows, hidden_dim, static_cast<double>(eps));

    std::vector<float> ref_bf16_f32(total);
    for (std::size_t i = 0; i < total; ++i) {
        ref_bf16_f32[i] = ult::bf16_to_f32(ult::f32_to_bf16(ref_f32[i]));
    }

    uint16_t* d_x   = nullptr;
    uint16_t* d_w   = nullptr;
    uint16_t* d_out = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, total * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w, static_cast<std::size_t>(hidden_dim) * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out, total * sizeof(uint16_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, h_w.data(), static_cast<std::size_t>(hidden_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ult::test::GpuTimer timer;
    timer.start();
    ULT_CHECK_STATUS(ult_rmsnorm_bf16(d_x, d_w, d_out, rows, hidden_dim, eps, nullptr));
    const float elapsed_ms = timer.stop_ms();

    ULT_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);

    std::vector<float> gpu_f32(total);
    for (std::size_t i = 0; i < total; ++i) {
        gpu_f32[i] = ult::bf16_to_f32(h_out[i]);
        ULT_CHECK(std::isfinite(gpu_f32[i]));
    }

    const double cos_bf16 = ult::test::compute_cosine_f32(gpu_f32.data(), ref_bf16_f32.data(), total);
    const double cos_f64  = ult::test::compute_cosine_f32(gpu_f32.data(), ref_f32.data(), total);
    const float max_abs   = ult::test::max_abs_diff_f32(gpu_f32.data(), ref_f32.data(), total);

    if (report_timing) {
        std::printf(
            "    [rmsnorm %dx%d] cos_bf16=%.7f cos_f64=%.7f max_abs=%.6f time=%.4f ms\n",
            rows, hidden_dim, cos_bf16, cos_f64, static_cast<double>(max_abs),
            static_cast<double>(elapsed_ms));
    }

    ULT_CHECK(cos_bf16 >= 0.999999);
    ULT_CHECK(cos_f64 >= 0.999995);
    ULT_CHECK(max_abs < 1.0e-2f);
}

} /* namespace */

ULT_TEST(abi_block_struct_sizes) {
    ULT_CHECK_EQ(sizeof(BlockQ8_1),     36u);
    ULT_CHECK_EQ(sizeof(BlockQ8_1_Pre), 40u);
    ULT_CHECK_EQ(sizeof(BlockQ4_K),     144u);
    ULT_CHECK_EQ(sizeof(BlockQ5_K),     176u);
    ULT_CHECK_EQ(sizeof(BlockQ6_K),     210u);
    ULT_CHECK_EQ(sizeof(BlockIQ2_S),    82u);
    ULT_CHECK_EQ(sizeof(BlockIQ3_XXS),  98u);
    ULT_CHECK_EQ(sizeof(BlockIQ3_S),    110u);
    ULT_CHECK_EQ(sizeof(BlockW2_G128),  36u);
    ULT_CHECK_EQ(sizeof(BlockQ4_1),     20u);
    ULT_CHECK_EQ(sizeof(BlockQ3_1_G64), 28u);
}

ULT_TEST(version_and_status_strings) {
    const char* ver = ult_version();
    ULT_CHECK(ver != nullptr);
    ULT_CHECK(std::strcmp(ver, "0.2.13") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_OK), "ULT_OK") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_ERR_INVALID_ARG), "ULT_ERR_INVALID_ARG") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_ERR_CUDA), "ULT_ERR_CUDA") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_ERR_OOM), "ULT_ERR_OOM") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_ERR_UNSUPPORTED), "ULT_ERR_UNSUPPORTED") == 0);
    ULT_CHECK(std::strcmp(ult_status_str(ULT_ERR_NOT_IMPLEMENTED), "ULT_ERR_NOT_IMPLEMENTED") == 0);
}

ULT_TEST(device_info_query) {
    ult_device_info_t info{};
    ULT_CHECK_STATUS(ult_device_info(0, &info));
    std::printf(
        "    [GPU 0] %s (sm_%d%d, %d SMs, %.2f GiB)\n",
        info.name, info.sm_major, info.sm_minor, info.multiprocessor_count,
        static_cast<double>(info.total_global_mem) / (1024.0 * 1024.0 * 1024.0));

    ULT_CHECK_EQ(info.device_id, 0);
    ULT_CHECK(info.sm_major >= 8);
    ULT_CHECK(info.multiprocessor_count > 0);
    ULT_CHECK_EQ(info.warp_size, 32);
    ULT_CHECK(info.total_global_mem > 0u);
    ULT_CHECK(info.name[0] != '\0');

    /* Invalid arguments */
    ULT_CHECK_EQ(ult_device_info(0, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_device_info(-1, &info), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_device_info(999, &info), ULT_ERR_INVALID_ARG);
}

ULT_TEST(bf16_nan_and_rne_semantics) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    ULT_CHECK_EQ(ult::f32_to_bf16(qnan), static_cast<uint16_t>(0x7FC0u));
    ULT_CHECK_EQ(ult::f32_to_bf16(snan), static_cast<uint16_t>(0x7FC0u));
    ULT_CHECK_EQ(ult::f32_to_bf16(-qnan), static_cast<uint16_t>(0x7FC0u));
    ULT_CHECK(std::isnan(ult::bf16_to_f32(0x7FC0u)));

    ULT_CHECK_EQ(ult::f32_to_bf16(pinf), static_cast<uint16_t>(0x7F80u));
    ULT_CHECK_EQ(ult::f32_to_bf16(ninf), static_cast<uint16_t>(0xFF80u));
    ULT_CHECK_EQ(ult::f32_to_bf16(0.0f), static_cast<uint16_t>(0x0000u));
    ULT_CHECK_EQ(ult::f32_to_bf16(-0.0f), static_cast<uint16_t>(0x8000u));

    /* Exact tie-to-even check: 1.0f = 0x3F800000, midpoint to next BF16 is 0x3F808000 (even LSB -> stays 0x3F80) */
    uint32_t tie_even_bits = 0x3F808000u;
    float tie_even = 0.0f;
    std::memcpy(&tie_even, &tie_even_bits, sizeof(float));
    ULT_CHECK_EQ(ult::f32_to_bf16(tie_even), static_cast<uint16_t>(0x3F80u));

    /* Odd LSB tie: 0x3F818000 -> rounds up to 0x3F82 */
    uint32_t tie_odd_bits = 0x3F818000u;
    float tie_odd = 0.0f;
    std::memcpy(&tie_odd, &tie_odd_bits, sizeof(float));
    ULT_CHECK_EQ(ult::f32_to_bf16(tie_odd), static_cast<uint16_t>(0x3F82u));

    /* finite_or_zero & silu_exact */
    ULT_CHECK_EQ(ult::finite_or_zero(qnan), 0.0f);
    ULT_CHECK_EQ(ult::finite_or_zero(pinf), 0.0f);
    ULT_CHECK_EQ(ult::finite_or_zero(3.5f), 3.5f);
    ULT_CHECK(std::fabs(ult::silu_exact(0.0f)) < 1.0e-7f);
}

ULT_TEST(rmsnorm_bf16_standard_and_edge_dims) {
    run_rmsnorm_case(4, 4096, 1.0e-6f, true);

    /* Non-multiples of 8 and sub-warp / multi-warp boundary sizes */
    const int edge_dims[] = {1, 3, 7, 13, 31, 33, 127, 255, 257, 1021};
    for (int d : edge_dims) {
        run_rmsnorm_case(3, d, 1.0e-5f, false);
    }
}

ULT_TEST(rmsnorm_bf16_nan_propagation_and_validation) {
    /* Row 0 has a NaN element -> outputs canonical BF16 NaN (0x7FC0u); Row 1 stays exact */
    constexpr int rows = 2;
    constexpr int dim  = 19;
    std::vector<uint16_t> h_x(static_cast<std::size_t>(rows * dim), ult::f32_to_bf16(1.0f));
    std::vector<uint16_t> h_w(static_cast<std::size_t>(dim), ult::f32_to_bf16(1.0f));
    std::vector<uint16_t> h_out(static_cast<std::size_t>(rows * dim), 0u);
    h_x[5] = 0x7FC0u; /* NaN in row 0 */

    uint16_t* d_x   = nullptr;
    uint16_t* d_w   = nullptr;
    uint16_t* d_out = nullptr;
    ULT_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(uint16_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_rmsnorm_bf16(d_x, d_w, d_out, rows, dim, 1.0e-6f, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    for (int c = 0; c < dim; ++c) {
        ULT_CHECK_EQ(h_out[static_cast<std::size_t>(c)], static_cast<uint16_t>(0x7FC0u));
        const float r1 = ult::bf16_to_f32(h_out[static_cast<std::size_t>(dim + c)]);
        ULT_CHECK(std::fabs(r1 - 1.0f) < 1.0e-2f);
    }

    /* Validation checks */
    ULT_CHECK_EQ(ult_rmsnorm_bf16(nullptr, d_w, d_out, rows, dim, 1.0e-6f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_rmsnorm_bf16(d_x, nullptr, d_out, rows, dim, 1.0e-6f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_rmsnorm_bf16(d_x, d_w, nullptr, rows, dim, 1.0e-6f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_rmsnorm_bf16(d_x, d_w, d_out, 0, dim, 1.0e-6f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_rmsnorm_bf16(d_x, d_w, d_out, rows, 0, 1.0e-6f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(ult_rmsnorm_bf16(d_x, d_w, d_out, rows, dim, -1.0f, nullptr), ULT_ERR_INVALID_ARG);
    ULT_CHECK_EQ(
        ult_rmsnorm_bf16(d_x, d_w, d_out, rows, dim, std::numeric_limits<float>::quiet_NaN(), nullptr),
        ULT_ERR_INVALID_ARG);

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);
}

int main() {
    return ult::test::run_all_tests();
}
