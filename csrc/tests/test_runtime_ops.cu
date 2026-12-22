#include "ult/core/ult_math.cuh"
#include "ult/quant/q8_1.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

namespace ult::runtime::ops {
void launch_gqa_splitk_f16_q8_1(
    const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
    float* part_acc, float* part_m, float* part_l,
    const uint16_t* gate, BlockQ8_1* out_q8,
    const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s);
void launch_q4k_swiglu_q8_1(
    const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq,
    BlockQ8_1* out_q8, int M, int K, cudaStream_t s);
}

namespace {

static void check_op(bool cond, const char* name, int& pass, int& fail) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
        ++pass;
    } else {
        std::fprintf(stderr, "[FAIL] %s\n", name);
        ++fail;
    }
}

static double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

static void dequant_q8_1(const std::vector<BlockQ8_1>& q, std::vector<float>& out) {
    out.resize(q.size() * 32);
    for (size_t b = 0; b < q.size(); ++b) {
        const float d = ult::f16_to_f32(q[b].d_f16);
        for (int i = 0; i < 32; ++i) {
            out[b * 32 + i] = d * static_cast<float>(q[b].qs[i]);
        }
    }
}

static void cpu_quantize_q8_1_local(const std::vector<float>& x, std::vector<BlockQ8_1>& out) {
    const size_t nb = x.size() / 32;
    out.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            int32_t q = static_cast<int32_t>(std::nearbyint(x[b * 32 + i] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        out[b].d_f16 = ult::f32_to_f16(d);
        out[b].s_f16 = ult::f32_to_f16(d * static_cast<float>(sum));
    }
}

static void cpu_get_scales_mins_k4(const uint8_t sc[12], uint8_t d[8], uint8_t m[8]) {
    for (int j = 0; j < 4; ++j) {
        d[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        d[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4)   | ((sc[j] >> 6) << 4);
    }
}

static double cpu_dot_q4k_row(const BlockQ4_K* row, int nb, const BlockQ8_1* xq) {
    double total = 0.0;
    for (int b = 0; b < nb; ++b) {
        const float d = ult::f16_to_f32(row[b].d);
        const float dmin = ult::f16_to_f32(row[b].dmin);
        uint8_t sc[8], mn[8];
        cpu_get_scales_mins_k4(row[b].scales, sc, mn);
        for (int c = 0; c < 4; ++c) {
            const BlockQ8_1& x0 = xq[b * 8 + 2 * c + 0];
            const BlockQ8_1& x1 = xq[b * 8 + 2 * c + 1];
            int32_t dot0 = 0, dot1 = 0;
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = row[b].qs[c * 32 + i];
                dot0 += static_cast<int32_t>(byte & 0x0F) * static_cast<int32_t>(x0.qs[i]);
                dot1 += static_cast<int32_t>(byte >> 4)   * static_cast<int32_t>(x1.qs[i]);
            }
            const float dx0 = ult::f16_to_f32(x0.d_f16), sx0 = ult::f16_to_f32(x0.s_f16);
            const float dx1 = ult::f16_to_f32(x1.d_f16), sx1 = ult::f16_to_f32(x1.s_f16);
            total += static_cast<double>(d) * (
                         static_cast<double>(sc[2 * c + 0]) * dx0 * dot0 +
                         static_cast<double>(sc[2 * c + 1]) * dx1 * dot1)
                   - static_cast<double>(dmin) * (
                         static_cast<double>(mn[2 * c + 0]) * sx0 +
                         static_cast<double>(mn[2 * c + 1]) * sx1);
        }
    }
    return total;
}

static bool run_gqa_case(int n_q, int n_kv, int hd, int max_ctx, int pos, int swa, bool use_gate) {
    std::mt19937 rng(static_cast<uint32_t>(10000 + n_q * 97 + n_kv * 31 + hd * 7 + pos * 3 + swa));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const size_t q_elems = static_cast<size_t>(n_q) * hd;
    const size_t kv_elems = static_cast<size_t>(n_kv) * max_ctx * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<uint16_t> hq(q_elems), hk(kv_elems, 0), hv(kv_elems, 0), hg(n_q, 0);
    for (auto& v : hq) v = ult::f32_to_bf16(dist(rng));
    const int valid_len = (pos >= 0 && pos < max_ctx) ? (pos + 1) : 0;
    for (int k = 0; k < n_kv; ++k) {
        for (int t = 0; t < valid_len; ++t) {
            const size_t base = (static_cast<size_t>(k) * max_ctx + t) * hd;
            for (int d = 0; d < hd; ++d) {
                hk[base + d] = ult::f32_to_f16(dist(rng));
                hv[base + d] = ult::f32_to_f16(dist(rng));
            }
        }
    }
    if (use_gate) {
        for (int qh = 0; qh < n_q; ++qh) hg[qh] = ult::f32_to_bf16(dist(rng) * 2.0f);
    }

    constexpr int kMaxSplits = 28;
    const int n_q8 = (n_q * hd) / 32;
    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    float *dpa = nullptr, *dpm = nullptr, *dpl = nullptr;
    BlockQ8_1* doq = nullptr;
    int32_t* dpos = nullptr;
    cudaMalloc(&dq, q_elems * 2);
    cudaMalloc(&dk, kv_elems * 2);
    cudaMalloc(&dv, kv_elems * 2);
    if (use_gate) cudaMalloc(&dg, n_q * 2);
    cudaMalloc(&dpa, static_cast<size_t>(n_q) * kMaxSplits * hd * 4);
    cudaMalloc(&dpm, static_cast<size_t>(n_q) * kMaxSplits * 4);
    cudaMalloc(&dpl, static_cast<size_t>(n_q) * kMaxSplits * 4);
    cudaMalloc(&doq, n_q8 * sizeof(BlockQ8_1));
    cudaMalloc(&dpos, 4);

    cudaMemcpy(dq, hq.data(), q_elems * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), kv_elems * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), kv_elems * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, hg.data(), n_q * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
    cudaMemset(doq, 0x5A, n_q8 * sizeof(BlockQ8_1));

    ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
        dq, dk, dv, dpa, dpm, dpl, dg, doq, dpos, max_ctx, n_q, n_kv, hd, swa, scale, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<BlockQ8_1> hoq(n_q8);
    cudaMemcpy(hoq.data(), doq, n_q8 * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);

    cudaFree(dq); cudaFree(dk); cudaFree(dv);
    if (dg) cudaFree(dg);
    cudaFree(dpa); cudaFree(dpm); cudaFree(dpl);
    cudaFree(doq); cudaFree(dpos);

    if (err != cudaSuccess) return false;
    std::vector<float> got;
    dequant_q8_1(hoq, got);

    if (pos < 0 || pos >= max_ctx) {
        for (float v : got) if (v != 0.0f) return false;
        return true;
    }

    const int G = n_q / n_kv;
    const int seq_len = pos + 1;
    const int t_start = (swa > 0 && seq_len > swa) ? (seq_len - swa) : 0;
    std::vector<float> ref(q_elems, 0.0f);
    for (int qh = 0; qh < n_q; ++qh) {
        const int kvh = qh / G;
        double m_val = -1e30;
        std::vector<double> scores(seq_len - t_start);
        for (int t = t_start; t < seq_len; ++t) {
            double dot = 0.0;
            const size_t kbase = (static_cast<size_t>(kvh) * max_ctx + t) * hd;
            for (int d = 0; d < hd; ++d) {
                dot += static_cast<double>(ult::bf16_to_f32(hq[qh * hd + d]) * scale) *
                       static_cast<double>(ult::f16_to_f32(hk[kbase + d]));
            }
            scores[t - t_start] = dot;
            if (dot > m_val) m_val = dot;
        }
        double denom = 0.0;
        for (int i = 0; i < seq_len - t_start; ++i) denom += std::exp(scores[i] - m_val);
        double gate = 1.0;
        if (use_gate) {
            const double gv = static_cast<double>(ult::bf16_to_f32(hg[qh]));
            gate = 1.0 / (1.0 + std::exp(-gv));
        }
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int t = t_start; t < seq_len; ++t) {
                const size_t vbase = (static_cast<size_t>(kvh) * max_ctx + t) * hd;
                acc += std::exp(scores[t - t_start] - m_val) * static_cast<double>(ult::f16_to_f32(hv[vbase + d]));
            }
            ref[qh * hd + d] = static_cast<float>((acc / denom) * gate);
        }
    }
    return cosine_f32(got, ref) >= 0.9999;
}

static bool run_swiglu_case(int M, int K) {
    std::mt19937 rng(static_cast<uint32_t>(55555 + M * 13 + K));
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.06f);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    const int nb = K / 256;

    std::vector<BlockQ4_K> hwg(static_cast<size_t>(M) * nb), hwu(static_cast<size_t>(M) * nb);
    for (auto& b : hwg) {
        b.d = ult::f32_to_f16(dist_d(rng)); b.dmin = ult::f32_to_f16(dist_d(rng));
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
    }
    for (auto& b : hwu) {
        b.d = ult::f32_to_f16(dist_d(rng)); b.dmin = ult::f32_to_f16(dist_d(rng));
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
    }
    std::vector<float> hx(K);
    for (auto& v : hx) v = dist_x(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(hx, hxq);

    std::vector<float> ref(M);
    for (int r = 0; r < M; ++r) {
        const float g = ult::bf16_to_f32(ult::f32_to_bf16(static_cast<float>(cpu_dot_q4k_row(hwg.data() + static_cast<size_t>(r) * nb, nb, hxq.data()))));
        const float u = ult::bf16_to_f32(ult::f32_to_bf16(static_cast<float>(cpu_dot_q4k_row(hwu.data() + static_cast<size_t>(r) * nb, nb, hxq.data()))));
        ref[r] = ult::bf16_to_f32(ult::f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
    }

    BlockQ4_K *dwg = nullptr, *dwu = nullptr;
    BlockQ8_1 *dxq = nullptr, *doq = nullptr;
    cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwu, hwu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&doq, static_cast<size_t>(M / 32) * sizeof(BlockQ8_1));
    cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, hwu.data(), hwu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_q4k_swiglu_q8_1(dwg, dwu, dxq, doq, M, K, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hoq(M / 32);
    cudaMemcpy(hoq.data(), doq, static_cast<size_t>(M / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(dwg); cudaFree(dwu); cudaFree(dxq); cudaFree(doq);

    if (err != cudaSuccess) return false;
    std::vector<float> got;
    dequant_q8_1(hoq, got);
    return cosine_f32(got, ref) >= 0.9999;
}

} /* namespace */

void run_wave2a_runtime_ops_tests(int& pass, int& fail) {
    /* Fast Path A (hd=128, G=4, LFM3): span=1, 65, 393 (empty trailing splits!), 600, SWA, gate */
    check_op(run_gqa_case(16, 4, 128, 1024, 0,   0,   false), "gqa_splitk_fp_a_span1", pass, fail);
    check_op(run_gqa_case(16, 4, 128, 1024, 64,  0,   true),  "gqa_splitk_fp_a_span65_gate", pass, fail);
    check_op(run_gqa_case(16, 4, 128, 1024, 392, 0,   true),  "gqa_splitk_fp_a_span393_empty_splits", pass, fail);
    check_op(run_gqa_case(16, 4, 128, 1024, 599, 256, true),  "gqa_splitk_fp_a_span600_swa256_gate", pass, fail);
    /* Fast Path B (hd=64, G=2, LFM2): span=1, 260, 600 */
    check_op(run_gqa_case(16, 8, 64, 1024, 0,   0, false), "gqa_splitk_fp_b_span1", pass, fail);
    check_op(run_gqa_case(16, 8, 64, 1024, 259, 0, false), "gqa_splitk_fp_b_span260", pass, fail);
    check_op(run_gqa_case(16, 8, 64, 1024, 599, 0, false), "gqa_splitk_fp_b_span600", pass, fail);
    /* Generic fallback (G=1, hd=64) + pos >= max_ctx zero-output safety */
    check_op(run_gqa_case(4, 4, 64, 512, 199, 0, true),  "gqa_splitk_generic_g1_gate", pass, fail);
    check_op(run_gqa_case(16, 4, 128, 64, 64, 0, false), "gqa_splitk_pos_oob_zero", pass, fail);
    /* Invalid GQA ratio returns cleanly without touching GPU or crashing */
    ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 64, 5, 4, 64, 0, 0.125f, nullptr);
    check_op(cudaGetLastError() == cudaSuccess, "gqa_splitk_invalid_ratio_guard", pass, fail);

    /* Dual-row interleaved SwiGLU Q4_K -> Q8_1 (n_blocks=4 and n_blocks=8) */
    check_op(run_swiglu_case(64, 1024), "swiglu_q4k_dual_k1024_nb4", pass, fail);
    check_op(run_swiglu_case(64, 2048), "swiglu_q4k_dual_k2048_nb8", pass, fail);
}
