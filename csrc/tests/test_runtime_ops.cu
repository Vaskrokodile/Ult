#include "ult/core/ult_math.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/runtime/lfm_ops_tree.cuh"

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
bool launch_gqa_prefill_flash_f16_q8_1(
    const uint16_t* q_bf16, const uint16_t* k_cache_f16, const uint16_t* v_cache_f16,
    const uint16_t* attn_gate_bf16, BlockQ8_1* out_q8,
    int base_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, int M, cudaStream_t s);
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

void run_wave3_commit_ops_tests(int& pass, int& fail) {
    using ult::runtime::ops::DeviceCommitMeta;
    /* 1. Multi-layer ShortConv commit + GPU *d_pos update (2 conv layers, H=256, L=3 -> hist_len=2) */
    {
        constexpr int n_conv = 2, H = 256, L = 3, hist = L - 1, base_pos = 5, accept_k = 3;
        std::vector<float> bx0(8 * H), bx1(8 * H), st0(hist * H, -1.0f), st1(hist * H, -2.0f);
        for (int n = 0; n < 8; ++n) {
            for (int i = 0; i < H; ++i) {
                bx0[n * H + i] = static_cast<float>(100 * n + i);
                bx1[n * H + i] = static_cast<float>(1000 + 100 * n + i);
            }
        }
        float *dbx0 = nullptr, *dbx1 = nullptr, *dst0 = nullptr, *dst1 = nullptr;
        float **dbx_ptrs = nullptr, **dst_ptrs = nullptr;
        DeviceCommitMeta* d_cm = nullptr;
        int32_t* d_pos = nullptr;
        bool cu_ok =
            cudaMalloc(&dbx0, bx0.size() * 4) == cudaSuccess &&
            cudaMalloc(&dbx1, bx1.size() * 4) == cudaSuccess &&
            cudaMalloc(&dst0, st0.size() * 4) == cudaSuccess &&
            cudaMalloc(&dst1, st1.size() * 4) == cudaSuccess &&
            cudaMalloc(&dbx_ptrs, 2 * sizeof(float*)) == cudaSuccess &&
            cudaMalloc(&dst_ptrs, 2 * sizeof(float*)) == cudaSuccess &&
            cudaMalloc(&d_cm, sizeof(DeviceCommitMeta)) == cudaSuccess &&
            cudaMalloc(&d_pos, sizeof(int32_t)) == cudaSuccess &&
            cudaMemcpy(dbx0, bx0.data(), bx0.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dbx1, bx1.data(), bx1.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dst0, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dst1, st1.data(), st1.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        float* h_bx[2] = {dbx0, dbx1};
        float* h_st[2] = {dst0, dst1};
        cu_ok = cu_ok &&
            cudaMemcpy(dbx_ptrs, h_bx, sizeof(h_bx), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dst_ptrs, h_st, sizeof(h_st), cudaMemcpyHostToDevice) == cudaSuccess;

        DeviceCommitMeta cm{};
        cm.base_pos = base_pos; cm.accept_k = accept_k;
        cm.win_path[0] = 0; cm.win_path[1] = 2; cm.win_path[2] = 5;
        int32_t zero = 0;
        cu_ok = cu_ok &&
            cudaMemcpy(d_cm, &cm, sizeof(cm), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_pos, &zero, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;

        if (cu_ok) ult::runtime::ops::launch_commit_tree_conv_all(dbx_ptrs, dst_ptrs, d_cm, d_pos, n_conv, H, L, nullptr);
        const cudaError_t err = cu_ok ? cudaDeviceSynchronize() : cudaErrorMemoryAllocation;
        std::vector<float> got0(st0.size()), got1(st1.size());
        int32_t got_pos = -1;
        if (cu_ok && err == cudaSuccess) {
            cu_ok =
                cudaMemcpy(got0.data(), dst0, got0.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(got1.data(), dst1, got1.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(&got_pos, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        cudaFree(dbx0); cudaFree(dbx1); cudaFree(dst0); cudaFree(dst1);
        cudaFree(dbx_ptrs); cudaFree(dst_ptrs); cudaFree(d_cm); cudaFree(d_pos);

        bool ok = (cu_ok && err == cudaSuccess && got_pos == base_pos + accept_k);
        /* Expected final ring: d=0->slot 1 (node 0), d=1->slot 0 (node 2), d=2->slot 1 (node 5). */
        for (int i = 0; i < H && ok; ++i) {
            if (got0[0 * H + i] != bx0[2 * H + i] || got0[1 * H + i] != bx0[5 * H + i]) ok = false;
            if (got1[0 * H + i] != bx1[2 * H + i] || got1[1 * H + i] != bx1[5 * H + i]) ok = false;
        }
        check_op(ok, "wave3_commit_tree_conv_all_and_dpos", pass, fail);
    }

    /* 2. Multi-layer head-major KV compaction (2 attn layers, heterogeneous n_kv={2, 4}, hd=64) */
    {
        constexpr int n_attn = 2, max_ctx = 32, hd = 64, base_pos = 10, accept_k = 4;
        const int n_kv[2] = {2, 4};
        std::vector<uint16_t> hk0(n_kv[0] * max_ctx * hd), hv0(n_kv[0] * max_ctx * hd);
        std::vector<uint16_t> hk1(n_kv[1] * max_ctx * hd), hv1(n_kv[1] * max_ctx * hd);
        auto fill = [&](std::vector<uint16_t>& k, std::vector<uint16_t>& v, int nk, int salt) {
            for (int h = 0; h < nk; ++h)
                for (int p = 0; p < max_ctx; ++p)
                    for (int d = 0; d < hd; ++d) {
                        const size_t idx = (static_cast<size_t>(h) * max_ctx + p) * hd + d;
                        k[idx] = static_cast<uint16_t>((salt + h * 100 + p * 7 + d) & 0xFFFF);
                        v[idx] = static_cast<uint16_t>((salt + 5000 + h * 100 + p * 11 + d) & 0xFFFF);
                    }
        };
        fill(hk0, hv0, n_kv[0], 1);
        fill(hk1, hv1, n_kv[1], 10000);
        auto rk0 = hk0, rv0 = hv0, rk1 = hk1, rv1 = hv1;

        uint16_t *dk0 = nullptr, *dv0 = nullptr, *dk1 = nullptr, *dv1 = nullptr;
        uint16_t **dkp = nullptr, **dvp = nullptr;
        int32_t* d_nkv = nullptr;
        DeviceCommitMeta* d_cm = nullptr;
        cudaMalloc(&dk0, hk0.size() * 2); cudaMalloc(&dv0, hv0.size() * 2);
        cudaMalloc(&dk1, hk1.size() * 2); cudaMalloc(&dv1, hv1.size() * 2);
        cudaMalloc(&dkp, 2 * sizeof(uint16_t*)); cudaMalloc(&dvp, 2 * sizeof(uint16_t*));
        cudaMalloc(&d_nkv, 2 * sizeof(int32_t)); cudaMalloc(&d_cm, sizeof(DeviceCommitMeta));
        cudaMemcpy(dk0, hk0.data(), hk0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv0, hv0.data(), hv0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk1, hk1.data(), hk1.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv1, hv1.data(), hv1.size() * 2, cudaMemcpyHostToDevice);
        uint16_t* h_kp[2] = {dk0, dk1};
        uint16_t* h_vp[2] = {dv0, dv1};
        cudaMemcpy(dkp, h_kp, sizeof(h_kp), cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, h_vp, sizeof(h_vp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_nkv, n_kv, sizeof(n_kv), cudaMemcpyHostToDevice);

        DeviceCommitMeta cm{};
        cm.base_pos = base_pos; cm.accept_k = accept_k;
        cm.win_path[0] = 0; cm.win_path[1] = 2; cm.win_path[2] = 4; cm.win_path[3] = 7;
        cudaMemcpy(d_cm, &cm, sizeof(cm), cudaMemcpyHostToDevice);

        ult::runtime::ops::launch_commit_tree_kv_all(dkp, dvp, d_nkv, d_cm, n_attn, max_ctx, 4, hd, nullptr);
        const cudaError_t err = cudaDeviceSynchronize();
        cudaMemcpy(hk0.data(), dk0, hk0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hv0.data(), dv0, hv0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hk1.data(), dk1, hk1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hv1.data(), dv1, hv1.size() * 2, cudaMemcpyDeviceToHost);
        cudaFree(dk0); cudaFree(dv0); cudaFree(dk1); cudaFree(dv1);
        cudaFree(dkp); cudaFree(dvp); cudaFree(d_nkv); cudaFree(d_cm);

        auto ref_compact = [&](std::vector<uint16_t>& k, std::vector<uint16_t>& v, int nk) {
            for (int h = 0; h < nk; ++h)
                for (int d = 0; d < accept_k; ++d)
                    for (int i = 0; i < hd; ++i) {
                        const size_t dst = (static_cast<size_t>(h) * max_ctx + base_pos + d) * hd + i;
                        const size_t src = (static_cast<size_t>(h) * max_ctx + base_pos + cm.win_path[d]) * hd + i;
                        k[dst] = k[src];
                        v[dst] = v[src];
                    }
        };
        ref_compact(rk0, rv0, n_kv[0]);
        ref_compact(rk1, rv1, n_kv[1]);
        check_op(err == cudaSuccess && hk0 == rk0 && hv0 == rv0 && hk1 == rk1 && hv1 == rv1,
                 "wave3_commit_tree_kv_all_ascending", pass, fail);
    }

    /* 3. Zero-conv fallback updates *d_pos safely */
    {
        DeviceCommitMeta* d_cm = nullptr;
        int32_t* d_pos = nullptr;
        cudaMalloc(&d_cm, sizeof(DeviceCommitMeta)); cudaMalloc(&d_pos, sizeof(int32_t));
        DeviceCommitMeta cm{}; cm.base_pos = 42; cm.accept_k = 3;
        cudaMemcpy(d_cm, &cm, sizeof(cm), cudaMemcpyHostToDevice);
        int32_t z = 0; cudaMemcpy(d_pos, &z, sizeof(int32_t), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_commit_tree_conv_all(nullptr, nullptr, d_cm, d_pos, 0, 256, 3, nullptr);
        const cudaError_t err = cudaDeviceSynchronize();
        int32_t got = -1; cudaMemcpy(&got, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaFree(d_cm); cudaFree(d_pos);
        check_op(err == cudaSuccess && got == 45, "wave3_commit_pos_only_fallback", pass, fail);
    }
}

static bool run_flash_tc_case(int n_q, int n_kv, int hd, int max_ctx, int base_pos, int M, int swa, bool use_gate) {
    std::mt19937 rng(static_cast<uint32_t>(50000 + n_q * 131 + n_kv * 43 + hd * 11 + base_pos * 5 + M * 3 + swa));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<uint16_t> q_bf16(static_cast<size_t>(M) * n_q * hd);
    std::vector<float> q_f32(q_bf16.size());
    for (size_t i = 0; i < q_bf16.size(); ++i) {
        q_bf16[i] = ult::f32_to_bf16(dist(rng));
        q_f32[i] = ult::bf16_to_f32(q_bf16[i]);
    }
    const size_t kv_n = static_cast<size_t>(n_kv) * max_ctx * hd;
    std::vector<uint16_t> k_f16(kv_n, 0), v_f16(kv_n, 0);
    std::vector<float> k_f32(kv_n, 0.0f), v_f32(kv_n, 0.0f);
    for (int h = 0; h < n_kv; ++h) {
        for (int t = 0; t < base_pos + M; ++t) {
            for (int d = 0; d < hd; ++d) {
                const size_t idx = (static_cast<size_t>(h) * max_ctx + t) * hd + d;
                k_f16[idx] = ult::f32_to_f16(dist(rng));
                v_f16[idx] = ult::f32_to_f16(dist(rng));
                k_f32[idx] = ult::f16_to_f32(k_f16[idx]);
                v_f32[idx] = ult::f16_to_f32(v_f16[idx]);
            }
        }
    }
    std::vector<uint16_t> gate_bf16(static_cast<size_t>(M) * n_q, 0);
    std::vector<float> gate_f32(gate_bf16.size(), 1.0f);
    if (use_gate) {
        for (size_t i = 0; i < gate_bf16.size(); ++i) {
            gate_bf16[i] = ult::f32_to_bf16(dist(rng) * 2.0f);
            const float gv = ult::bf16_to_f32(gate_bf16[i]);
            gate_f32[i] = 1.0f / (1.0f + std::exp(-gv));
        }
    }

    /* Exact FP32 CPU reference matching causal + SWA + optional sigmoid gate */
    std::vector<float> ref(static_cast<size_t>(M) * n_q * hd, 0.0f);
    const int g_ratio = n_q / n_kv;
    for (int m = 0; m < M; ++m) {
        const int seq_len = base_pos + m + 1;
        const int t_lo = (swa > 0 && seq_len > swa) ? (seq_len - swa) : 0;
        for (int qh = 0; qh < n_q; ++qh) {
            const int kvh = qh / g_ratio;
            const float* qp = q_f32.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
            std::vector<double> scores(static_cast<size_t>(seq_len - t_lo));
            double mx = -1e300;
            for (int t = t_lo; t < seq_len; ++t) {
                const float* kp = k_f32.data() + (static_cast<size_t>(kvh) * max_ctx + t) * hd;
                double s = 0.0;
                for (int d = 0; d < hd; ++d) s += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                s *= static_cast<double>(scale);
                scores[static_cast<size_t>(t - t_lo)] = s;
                if (s > mx) mx = s;
            }
            double denom = 0.0;
            for (double& s : scores) {
                s = std::exp(s - mx);
                denom += s;
            }
            const double mult = (denom > 0.0 ? (1.0 / denom) : 0.0) * static_cast<double>(gate_f32[static_cast<size_t>(m) * n_q + qh]);
            float* op = ref.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int t = t_lo; t < seq_len; ++t) {
                    const float* vp = v_f32.data() + (static_cast<size_t>(kvh) * max_ctx + t) * hd;
                    acc += scores[static_cast<size_t>(t - t_lo)] * static_cast<double>(vp[d]);
                }
                op[d] = static_cast<float>(acc * mult);
            }
        }
    }

    const size_t n_q8 = static_cast<size_t>(M) * n_q * (hd / 32);
    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    BlockQ8_1* dout = nullptr;
    bool cu_ok =
        cudaMalloc(&dq, q_bf16.size() * 2) == cudaSuccess &&
        cudaMalloc(&dk, k_f16.size() * 2) == cudaSuccess &&
        cudaMalloc(&dv, v_f16.size() * 2) == cudaSuccess &&
        cudaMalloc(&dout, n_q8 * sizeof(BlockQ8_1)) == cudaSuccess &&
        cudaMemcpy(dq, q_bf16.data(), q_bf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dk, k_f16.data(), k_f16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dv, v_f16.data(), v_f16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    if (cu_ok && use_gate) {
        cu_ok = cudaMalloc(&dg, gate_bf16.size() * 2) == cudaSuccess &&
                cudaMemcpy(dg, gate_bf16.data(), gate_bf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool launched = false;
    if (cu_ok) {
        launched = ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(
            dq, dk, dv, dg, dout, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr);
    }
    const cudaError_t err = (cu_ok && launched) ? cudaDeviceSynchronize() : cudaErrorUnknown;
    std::vector<BlockQ8_1> h_out(n_q8);
    if (cu_ok && launched && err == cudaSuccess) {
        cu_ok = cudaMemcpy(h_out.data(), dout, n_q8 * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dout);
    if (!cu_ok || !launched || err != cudaSuccess) {
        std::fprintf(stderr, "  flash_tc CUDA failure hd=%d M=%d base=%d swa=%d gate=%d err=%d\n",
                     hd, M, base_pos, swa, use_gate ? 1 : 0, static_cast<int>(err));
        return false;
    }
    std::vector<float> got;
    dequant_q8_1(h_out, got);
    const double cos = cosine_f32(got, ref);
    std::printf("  [flash_tc hd=%d M=%d base=%d swa=%d gate=%d] cos=%.6f\n",
                hd, M, base_pos, swa, use_gate ? 1 : 0, cos);
    return cos >= 0.9999;
}

void run_wave5_flash_tc_tests(int& pass, int& fail) {
    check_op(run_flash_tc_case(8, 4, 64, 128, 0, 64, 0, false),      "wave5_flash_tc_hd64_m64_b0_nogate", pass, fail);
    check_op(run_flash_tc_case(8, 4, 64, 256, 64, 129, 0, false),    "wave5_flash_tc_hd64_m129_b64_nogate", pass, fail);
    check_op(run_flash_tc_case(8, 4, 128, 128, 0, 64, 0, true),      "wave5_flash_tc_hd128_m64_b0_gate", pass, fail);
    check_op(run_flash_tc_case(8, 4, 128, 512, 200, 137, 256, true), "wave5_flash_tc_hd128_m137_b200_swa256_gate", pass, fail);
}
