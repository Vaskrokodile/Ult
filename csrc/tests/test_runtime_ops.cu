#include "ult/core/ult_math.cuh"
#include "ult/quant/tcb_m16.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/prefill_tc_kquants.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/runtime/kv_q8_helpers.cuh"
#include "ult/runtime/lfm_ops_batch.cuh"
#include "ult/runtime/lfm_ops_prefill.cuh"
#include "ult/runtime/lfm_ops_tree.cuh"
#include "ult/ult_c_api.h"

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
    const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s,
    int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_q8_q8_1(
    const uint16_t* q, const int8_t* kc_q8, const int8_t* vc_q8,
    const uint16_t* k_sc, const uint16_t* v_sc,
    float* part_acc, float* part_m, float* part_l,
    const uint16_t* gate, BlockQ8_1* out_q8,
    const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s,
    int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_fused_f16_q8_1(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* qn, const float* kn, const float2* rope_lut,
    uint16_t* kc, uint16_t* vc,
    float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done,
    const uint16_t* gate, BlockQ8_1* out_q8,
    const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s,
    int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_fused_q8_q8_1(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* qn, const float* kn, const float2* rope_lut,
    int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_sc, uint16_t* v_sc,
    float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done,
    const uint16_t* gate, BlockQ8_1* out_q8,
    const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s,
    int kv_cap = 0, int kv_ring_mask = 0);
void launch_q4k_swiglu_q8_1(
    const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq,
    BlockQ8_1* out_q8, int M, int K, cudaStream_t s);
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s);
void launch_embed_lookup_q6k_soa(const uint8_t* embd_soa, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, size_t row_stride, cudaStream_t s);
void launch_embed_lookup_q6k_soa_rmsnorm_q8_1(const uint8_t* embd_soa, const int32_t* d_tok, const float* w_next, uint16_t* out_bf16, BlockQ8_1* out_q8, int n_embd, int vocab_size, size_t row_stride, float eps, cudaStream_t s);
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_fused_qkv_gate_gemv(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa, const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate, int K, cudaStream_t s);
void launch_qk_norm_rope_lut_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_qk_norm_rope_lut_kv_q8(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_sc, uint16_t* v_sc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_argmax_stage2(const float* part_val, const int32_t* part_idx, int32_t* out_tok, int32_t* d_pos, int32_t* d_tok_in_chain, int32_t* d_gen_ring, int32_t* d_gen_idx, int gen_ring_cap, int n_parts, cudaStream_t s);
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

static void fill_rand_q4k(std::vector<BlockQ4_K>& buf, std::mt19937& rng, float d_scale = 1.0f) {
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> f_d(0.01f * d_scale, 0.08f * d_scale);
    for (auto& blk : buf) {
        blk.d = ult::f32_to_f16(f_d(rng));
        blk.dmin = ult::f32_to_f16(f_d(rng) * 0.5f);
        for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<uint8_t>(byte_d(rng) & 0x3F);
        for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(byte_d(rng));
    }
}

static void fill_rand_q6k_soa(std::vector<uint8_t>& buf, int rows, int nb, size_t stride, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(-16, 16);
    std::uniform_real_distribution<float> f_d(0.01f, 0.05f);
    buf.assign(static_cast<size_t>(rows) * stride, 0u);
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = buf.data() + static_cast<size_t>(r) * stride;
        for (int i = 0; i < nb * 128; ++i) rp[i] = static_cast<uint8_t>(byte_d(rng));
        for (int i = 0; i < nb * 64; ++i) rp[nb * 128 + i] = static_cast<uint8_t>(byte_d(rng));
        int8_t* scp = reinterpret_cast<int8_t*>(rp + nb * 192);
        for (int i = 0; i < nb * 16; ++i) scp[i] = static_cast<int8_t>(sc_d(rng));
        uint16_t* dp = reinterpret_cast<uint16_t*>(rp + nb * 208);
        for (int i = 0; i < nb; ++i) dp[i] = ult::f32_to_f16(f_d(rng));
    }
}

static bool run_wave6_embed_case(int H) {
    constexpr int V = 16;
    const int nb = H / 256;
    const size_t stride = (static_cast<size_t>(nb) * 210u + 15u) & ~static_cast<size_t>(15u);
    std::mt19937 rng(static_cast<uint32_t>(60000 + H));
    std::uniform_real_distribution<float> wd(0.5f, 1.5f);
    std::vector<uint8_t> h_emb;
    fill_rand_q6k_soa(h_emb, V, nb, stride, rng);
    std::vector<float> h_wn(static_cast<size_t>(H));
    for (float& v : h_wn) v = wd(rng);
    int32_t tok = 7;

    uint8_t* d_emb = nullptr; float* d_wn = nullptr; int32_t* d_tok = nullptr;
    uint16_t *dx_ref = nullptr, *dx_f = nullptr;
    BlockQ8_1 *dq_ref = nullptr, *dq_f = nullptr;
    cudaMalloc(&d_emb, h_emb.size()); cudaMalloc(&d_wn, H * 4); cudaMalloc(&d_tok, 4);
    cudaMalloc(&dx_ref, H * 2); cudaMalloc(&dx_f, H * 2);
    cudaMalloc(&dq_ref, (H / 32) * sizeof(BlockQ8_1)); cudaMalloc(&dq_f, (H / 32) * sizeof(BlockQ8_1));
    cudaMemcpy(d_emb, h_emb.data(), h_emb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, h_wn.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok, 4, cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_embed_lookup_q6k_soa(d_emb, d_tok, dx_ref, H, V, stride, nullptr);
    ult::runtime::ops::launch_rmsnorm_f32w_q8_1(dx_ref, d_wn, dq_ref, H, 1e-5f, nullptr);
    ult::runtime::ops::launch_embed_lookup_q6k_soa_rmsnorm_q8_1(d_emb, d_tok, d_wn, dx_f, dq_f, H, V, stride, 1e-5f, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> xref(H), xf(H);
    std::vector<BlockQ8_1> qref(H / 32), qf(H / 32);
    cudaMemcpy(xref.data(), dx_ref, H * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(xf.data(), dx_f, H * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(qref.data(), dq_ref, qref.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(qf.data(), dq_f, qf.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(d_emb); cudaFree(d_wn); cudaFree(d_tok); cudaFree(dx_ref); cudaFree(dx_f); cudaFree(dq_ref); cudaFree(dq_f);
    std::vector<float> fref, ff;
    dequant_q8_1(qref, fref); dequant_q8_1(qf, ff);
    return err == cudaSuccess && xref == xf && cosine_f32(fref, ff) >= 0.999999;
}

static bool run_wave6_q4k_persistent_case(int M, int K) {
    const int nb = K / 256;
    std::mt19937 rng(static_cast<uint32_t>(63000 + M + K * 3));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> h_w(static_cast<size_t>(M) * nb);
    fill_rand_q4k(h_w, rng, 0.25f);
    std::vector<float> h_x(K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> h_xq;
    cpu_quantize_q8_1_local(h_x, h_xq);

    BlockQ4_K* d_w = nullptr; BlockQ8_1* d_xq = nullptr; uint16_t *dy_b1 = nullptr, *dy_m4 = nullptr;
    cudaMalloc(&d_w, h_w.size() * sizeof(BlockQ4_K));
    cudaMalloc(&d_xq, h_xq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_b1, M * 2); cudaMalloc(&dy_m4, M * 2);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t r1 = ult_quant_gemv_q4k(d_w, d_xq, dy_b1, M, K, nullptr);
    const ult_status_t r2 = ult_quant_gemv_q4k_m4(d_w, d_xq, dy_m4, M, K, 1, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> yb1(M), ym4(M);
    cudaMemcpy(yb1.data(), dy_b1, M * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ym4.data(), dy_m4, M * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_xq); cudaFree(dy_b1); cudaFree(dy_m4);
    int diff = 0;
    for (int i = 0; i < M; ++i) if (yb1[i] != ym4[i]) ++diff;
    std::vector<float> fb1(M), fm4(M);
    for (int i = 0; i < M; ++i) { fb1[i] = ult::bf16_to_f32(yb1[i]); fm4[i] = ult::bf16_to_f32(ym4[i]); }
    const double cos = cosine_f32(fb1, fm4);
    std::printf("  [wave6 q4k_swiz %dx%d] diff=%d/%d cos=%.7f\n", M, K, diff, M, cos);
    return r1 == ULT_OK && r2 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave6_q6k_persistent_case(int M, int K) {
    const int nb = K / 256;
    const size_t stride = (static_cast<size_t>(nb) * 210u + 15u) & ~static_cast<size_t>(15u);
    std::mt19937 rng(static_cast<uint32_t>(64000 + M + K * 5));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> h_w;
    fill_rand_q6k_soa(h_w, M, nb, stride, rng);
    std::vector<float> h_x(K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> h_xq;
    cpu_quantize_q8_1_local(h_x, h_xq);

    uint8_t* d_w = nullptr; BlockQ8_1* d_xq = nullptr; uint16_t *dy_b1 = nullptr, *dy_m4 = nullptr;
    cudaMalloc(&d_w, h_w.size());
    cudaMalloc(&d_xq, h_xq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_b1, M * 2); cudaMalloc(&dy_m4, M * 2);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t r1 = ult_quant_gemv_q6k_soa(d_w, d_xq, dy_b1, M, K, nullptr);
    const ult_status_t r2 = ult_quant_gemv_q6k_soa_m4(d_w, d_xq, dy_m4, M, K, 1, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> yb1(M), ym4(M);
    cudaMemcpy(yb1.data(), dy_b1, M * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ym4.data(), dy_m4, M * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_xq); cudaFree(dy_b1); cudaFree(dy_m4);
    int diff = 0;
    for (int i = 0; i < M; ++i) if (yb1[i] != ym4[i]) ++diff;
    std::printf("  [wave6 q6k_swiz %dx%d] diff=%d/%d\n", M, K, diff, M);
    return r1 == ULT_OK && r2 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave6_qkv_gate_case(int H, int dim_kv, int dim_gate) {
    const int nb = H / 256;
    const size_t stride = (static_cast<size_t>(nb) * 210u + 15u) & ~static_cast<size_t>(15u);
    std::mt19937 rng(static_cast<uint32_t>(65000 + H + dim_kv + dim_gate));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> h_wq(static_cast<size_t>(H) * nb), h_wk(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> h_wg(static_cast<size_t>(dim_gate) * nb);
    std::vector<uint8_t> h_wv;
    fill_rand_q4k(h_wq, rng, 0.25f);
    fill_rand_q4k(h_wk, rng, 0.25f);
    fill_rand_q6k_soa(h_wv, dim_kv, nb, stride, rng);
    if (dim_gate > 0) fill_rand_q4k(h_wg, rng, 0.25f);
    std::vector<float> h_x(H);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> h_xq;
    cpu_quantize_q8_1_local(h_x, h_xq);

    BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwg = nullptr; uint8_t* dwv = nullptr;
    BlockQ8_1* dxq = nullptr;
    uint16_t *oq0 = nullptr, *ok0 = nullptr, *ov0 = nullptr, *og0 = nullptr;
    uint16_t *oq1 = nullptr, *ok1 = nullptr, *ov1 = nullptr, *og1 = nullptr;
    cudaMalloc(&dwq, h_wq.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwk, h_wk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwv, h_wv.size());
    if (dim_gate > 0) cudaMalloc(&dwg, h_wg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, h_xq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&oq0, H * 2); cudaMalloc(&ok0, dim_kv * 2); cudaMalloc(&ov0, dim_kv * 2);
    cudaMalloc(&oq1, H * 2); cudaMalloc(&ok1, dim_kv * 2); cudaMalloc(&ov1, dim_kv * 2);
    if (dim_gate > 0) { cudaMalloc(&og0, dim_gate * 2); cudaMalloc(&og1, dim_gate * 2); }
    cudaMemcpy(dwq, h_wq.data(), h_wq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwk, h_wk.data(), h_wk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwv, h_wv.data(), h_wv.size(), cudaMemcpyHostToDevice);
    if (dim_gate > 0) cudaMemcpy(dwg, h_wg.data(), h_wg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    ult_quant_gemv_q4k(dwq, dxq, oq0, H, H, nullptr);
    ult_quant_gemv_q4k(dwk, dxq, ok0, dim_kv, H, nullptr);
    ult_quant_gemv_q6k_soa(dwv, dxq, ov0, dim_kv, H, nullptr);
    if (dim_gate > 0) ult_quant_gemv_q4k(dwg, dxq, og0, dim_gate, H, nullptr);
    ult::runtime::ops::launch_fused_qkv_gate_gemv(dwq, dwk, dwv, 1, dwg, dxq, oq1, ok1, ov1, og1, H, dim_kv, dim_gate, H, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();

    auto eq = [](uint16_t* a, uint16_t* b, int n) -> bool {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    const bool ok = (err == cudaSuccess) && eq(oq0, oq1, H) && eq(ok0, ok1, dim_kv) && eq(ov0, ov1, dim_kv) &&
                    (dim_gate == 0 || eq(og0, og1, dim_gate));
    cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwg); cudaFree(dxq);
    cudaFree(oq0); cudaFree(ok0); cudaFree(ov0); cudaFree(og0);
    cudaFree(oq1); cudaFree(ok1); cudaFree(ov1); cudaFree(og1);
    std::printf("  [wave6 qkv_gate H=%d kv=%d gate=%d] exact=%s\n", H, dim_kv, dim_gate, ok ? "YES" : "NO");
    return ok;
}

void run_wave6_decode_fusion_tests(int& pass, int& fail) {
    check_op(run_wave6_embed_case(1024) && run_wave6_embed_case(2048), "wave6_embed_q6k_rmsnorm_q8_exact", pass, fail);
    check_op(run_wave6_q4k_persistent_case(1024, 1024) &&
             run_wave6_q4k_persistent_case(3072, 1024) &&
             run_wave6_q4k_persistent_case(2048, 2048) &&
             run_wave6_q4k_persistent_case(6144, 2048) &&
             run_wave6_q4k_persistent_case(1024, 4608) &&
             run_wave6_q4k_persistent_case(2048, 7680),
             "wave6_gemv_q4k_int4swiz_persistent_exact", pass, fail);
    check_op(run_wave6_q6k_persistent_case(1024, 1024) &&
             run_wave6_q6k_persistent_case(1024, 4608) &&
             run_wave6_q6k_persistent_case(2048, 7680),
             "wave6_gemv_q6k_soa_int4swiz_persistent_exact", pass, fail);
    check_op(run_wave6_qkv_gate_case(1024, 512, 0) &&
             run_wave6_qkv_gate_case(2048, 512, 16),
             "wave6_fused_qkv_gate_int4swiz_exact", pass, fail);
}

/* =========================================================================
 * Wave 7: M=4 Bank-Free SmemQ8Int4Swiz64 + K-Tiled BIT-EXACT Parity Tests
 * ========================================================================= */
static bool run_wave7_q4k_m4_case(int M_out, int K) {
    const int nb = K >> 8;
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(71000 + M_out + K * 3));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M_out) * nb);
    fill_rand_q4k(hw, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(4) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t* dy_m4 = nullptr; uint16_t* dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m4, static_cast<size_t>(4) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(4) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m4 = ult_quant_gemv_q4k_m4(dw, dxq, dy_m4, M_out, K, 4, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < 4 && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q4k(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm4(static_cast<size_t>(4) * M_out), hb1(static_cast<size_t>(4) * M_out);
    cudaMemcpy(hm4.data(), dy_m4, hm4.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m4); cudaFree(dy_b1);

    int diff = 0;
    for (size_t i = 0; i < hm4.size(); ++i) if (hm4[i] != hb1[i]) ++diff;
    std::printf("  [wave7 q4k_m4 %dx%d] diff=%d/%zu\n", M_out, K, diff, hm4.size());
    return st_m4 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave7_q6k_m4_case(int M_out, int K) {
    const int nb = K >> 8;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(73000 + M_out + K * 5));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, M_out, nb, rstride, rng);
    std::vector<float> h_x(static_cast<size_t>(4) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    uint8_t* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t* dy_m4 = nullptr; uint16_t* dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m4, static_cast<size_t>(4) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(4) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m4 = ult_quant_gemv_q6k_soa_m4(dw, dxq, dy_m4, M_out, K, 4, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < 4 && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q6k_soa(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm4(static_cast<size_t>(4) * M_out), hb1(static_cast<size_t>(4) * M_out);
    cudaMemcpy(hm4.data(), dy_m4, hm4.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m4); cudaFree(dy_b1);

    int diff = 0;
    for (size_t i = 0; i < hm4.size(); ++i) if (hm4[i] != hb1[i]) ++diff;
    std::printf("  [wave7 q6k_m4 %dx%d] diff=%d/%zu\n", M_out, K, diff, hm4.size());
    return st_m4 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave7_qkv_and_swiglu_m4_case(int H, int dim_kv, int dim_gate, int I_dim) {
    const int nb = H >> 8;
    const int nq8 = H >> 5;
    std::mt19937 rng(static_cast<uint32_t>(75000 + H + dim_kv + dim_gate + I_dim));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hwq(static_cast<size_t>(H) * nb);
    std::vector<BlockQ4_K> hwk(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwv(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwg(static_cast<size_t>(std::max(1, dim_gate)) * nb);
    std::vector<BlockQ4_K> hwfg(static_cast<size_t>(I_dim) * nb);
    std::vector<BlockQ4_K> hwfu(static_cast<size_t>(I_dim) * nb);
    fill_rand_q4k(hwq, rng, 0.25f);
    fill_rand_q4k(hwk, rng, 0.25f);
    fill_rand_q4k(hwv, rng, 0.25f);
    fill_rand_q4k(hwg, rng, 0.25f);
    fill_rand_q4k(hwfg, rng, 0.25f);
    fill_rand_q4k(hwfu, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(4) * H);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dwg = nullptr, *dwfg = nullptr, *dwfu = nullptr;
    BlockQ8_1 *dxq = nullptr, *sw_m4 = nullptr, *sw_b1 = nullptr;
    uint16_t *oq0 = nullptr, *ok0 = nullptr, *ov0 = nullptr, *og0 = nullptr;
    uint16_t *oq1 = nullptr, *ok1 = nullptr, *ov1 = nullptr, *og1 = nullptr;
    cudaMalloc(&dwq, hwq.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwk, hwk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwv, hwv.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfg, hwfg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfu, hwfu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    const size_t sw_n = static_cast<size_t>(4) * (I_dim >> 5);
    cudaMalloc(&sw_m4, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&sw_b1, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&oq0, 4u * H * 2); cudaMalloc(&oq1, 4u * H * 2);
    cudaMalloc(&ok0, 4u * dim_kv * 2); cudaMalloc(&ok1, 4u * dim_kv * 2);
    cudaMalloc(&ov0, 4u * dim_kv * 2); cudaMalloc(&ov1, 4u * dim_kv * 2);
    cudaMalloc(&og0, 4u * std::max(1, dim_gate) * 2); cudaMalloc(&og1, 4u * std::max(1, dim_gate) * 2);
    cudaMemcpy(dwq, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwk, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwv, hwv.data(), hwv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfg, hwfg.data(), hwfg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfu, hwfu.data(), hwfu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_fused_qkv_gate_gemv_m4(
        dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq,
        oq0, ok0, ov0, dim_gate ? og0 : nullptr, H, dim_kv, dim_gate, H, 4, nullptr);
    ult::runtime::ops::launch_q4k_swiglu_q8_1_m4(dwfg, dwfu, dxq, sw_m4, I_dim, H, 4, nullptr);
    for (int m = 0; m < 4; ++m) {
        ult::runtime::ops::launch_fused_qkv_gate_gemv(
            dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq + m * nq8,
            oq1 + m * H, ok1 + m * dim_kv, ov1 + m * dim_kv, dim_gate ? (og1 + m * dim_gate) : nullptr,
            H, dim_kv, dim_gate, H, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1(
            dwfg, dwfu, dxq + m * nq8, sw_b1 + static_cast<size_t>(m) * (I_dim >> 5), I_dim, H, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();

    auto eq16 = [](uint16_t* a, uint16_t* b, size_t n) -> bool {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    std::vector<BlockQ8_1> hsw0(sw_n), hsw1(sw_n);
    cudaMemcpy(hsw0.data(), sw_m4, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsw1.data(), sw_b1, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int sw_diff = 0;
    for (size_t i = 0; i < sw_n; ++i) {
        if (std::memcmp(&hsw0[i], &hsw1[i], sizeof(BlockQ8_1)) != 0) ++sw_diff;
    }
    const bool ok = (err == cudaSuccess) && eq16(oq0, oq1, 4u * H) && eq16(ok0, ok1, 4u * dim_kv) &&
                    eq16(ov0, ov1, 4u * dim_kv) && (dim_gate == 0 || eq16(og0, og1, 4u * dim_gate)) &&
                    (sw_diff == 0);
    cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwg); cudaFree(dwfg); cudaFree(dwfu);
    cudaFree(dxq); cudaFree(sw_m4); cudaFree(sw_b1);
    cudaFree(oq0); cudaFree(ok0); cudaFree(ov0); cudaFree(og0);
    cudaFree(oq1); cudaFree(ok1); cudaFree(ov1); cudaFree(og1);
    std::printf("  [wave7 qkv+swiglu_m4 H=%d I=%d gate=%d] exact=%s (sw_diff=%d)\n",
                H, I_dim, dim_gate, ok ? "YES" : "NO", sw_diff);
    return ok;
}

void run_wave7_m4_int4swiz_tests(int& pass, int& fail) {
    check_op(run_wave7_q4k_m4_case(1024, 1024) &&
             run_wave7_q4k_m4_case(3072, 1024) &&
             run_wave7_q4k_m4_case(2048, 2048) &&
             run_wave7_q4k_m4_case(6144, 2048) &&
             run_wave7_q4k_m4_case(1024, 4608) &&
             run_wave7_q4k_m4_case(2048, 7680),
             "wave7_gemv_q4k_m4_int4swiz_ktiled_exact", pass, fail);
    check_op(run_wave7_q6k_m4_case(1024, 1024) &&
             run_wave7_q6k_m4_case(1024, 2048) &&
             run_wave7_q6k_m4_case(1024, 4608) &&
             run_wave7_q6k_m4_case(2048, 7680),
             "wave7_gemv_q6k_soa_m4_int4swiz_ktiled_exact", pass, fail);
    check_op(run_wave7_qkv_and_swiglu_m4_case(1024, 512, 0, 4608) &&
             run_wave7_qkv_and_swiglu_m4_case(2048, 512, 16, 7680),
             "wave7_qkv_gate_and_swiglu_m4_int4swiz_exact", pass, fail);
}

/* =========================================================================
 * Wave 8: BIT-EXACT M=8 / argmax_batch Overhaul Unit Tests (diff=0 vs B=1!)
 * ========================================================================= */
static bool run_wave8_q4k_m8_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(81000 + M_out + K * 3 + num_tok * 17));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M_out) * nb);
    fill_rand_q4k(hw, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t* dy_m8 = nullptr; uint16_t* dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m8, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m8 = ult_quant_gemv_q4k_m8(dw, dxq, dy_m8, M_out, K, num_tok, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < num_tok && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q4k(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm8(static_cast<size_t>(num_tok) * M_out), hb1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(hm8.data(), dy_m8, hm8.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m8); cudaFree(dy_b1);

    int diff = 0;
    for (size_t i = 0; i < hm8.size(); ++i) if (hm8[i] != hb1[i]) ++diff;
    std::printf("  [wave8 q4k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, hm8.size());
    return st_m8 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave8_q6k_m8_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(83000 + M_out + K * 5 + num_tok * 13));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, M_out, nb, rstride, rng);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    uint8_t* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t* dy_m8 = nullptr; uint16_t* dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m8, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m8 = ult_quant_gemv_q6k_soa_m8(dw, dxq, dy_m8, M_out, K, num_tok, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < num_tok && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q6k_soa(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm8(static_cast<size_t>(num_tok) * M_out), hb1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(hm8.data(), dy_m8, hm8.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m8); cudaFree(dy_b1);

    int diff = 0;
    for (size_t i = 0; i < hm8.size(); ++i) if (hm8[i] != hb1[i]) ++diff;
    std::printf("  [wave8 q6k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, hm8.size());
    return st_m8 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave8_argmax_batch_case(int vocab, int K, int num_tok) {
    const int nb = K >> 8;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(85000 + vocab + K * 7 + num_tok * 11));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, vocab, nb, rstride, rng);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    const int n_ctas = ult_quant_lm_head_ctas();
    uint8_t* dw = nullptr; BlockQ8_1* dxq = nullptr;
    float* d_pv = nullptr; int32_t* d_pi = nullptr; int32_t* d_tok = nullptr;
    uint16_t* d_logits = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&d_pv, static_cast<size_t>(num_tok) * std::max(128, n_ctas) * sizeof(float));
    cudaMalloc(&d_pi, static_cast<size_t>(num_tok) * std::max(128, n_ctas) * sizeof(int32_t));
    cudaMalloc(&d_tok, static_cast<size_t>(num_tok) * sizeof(int32_t));
    cudaMalloc(&d_logits, static_cast<size_t>(num_tok) * vocab * sizeof(uint16_t));
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_ab = ult_quant_gemv_q6k_soa_argmax_batch(
        dw, dxq, d_pv, d_pi, d_tok, vocab, K, num_tok, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < num_tok && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q6k_soa(dw, dxq + m * nq8, d_logits + static_cast<size_t>(m) * vocab, vocab, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<int32_t> htok(num_tok);
    std::vector<uint16_t> hlog(static_cast<size_t>(num_tok) * vocab);
    cudaMemcpy(htok.data(), d_tok, static_cast<size_t>(num_tok) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hlog.data(), d_logits, hlog.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(d_pv); cudaFree(d_pi); cudaFree(d_tok); cudaFree(d_logits);

    int diff = 0;
    for (int m = 0; m < num_tok; ++m) {
        float bv = -FLT_MAX;
        int32_t bi = 0;
        for (int r = 0; r < vocab; ++r) {
            const float rf = ult::bf16_to_f32(hlog[static_cast<size_t>(m) * vocab + r]);
            const float v = std::isnan(rf) ? -FLT_MAX : rf;
            if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
        }
        if (htok[m] != bi) ++diff;
    }
    std::printf("  [wave8 argmax_batch M=%d %dx%d] diff=%d/%d\n", num_tok, vocab, K, diff, num_tok);
    return st_ab == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave8_qkv_and_swiglu_m8_case(int H, int dim_kv, int dim_gate, int I_dim) {
    const int M = 8;
    const int nb = H >> 8;
    const int nq8 = H >> 5;
    std::mt19937 rng(static_cast<uint32_t>(87000 + H + dim_kv + dim_gate + I_dim));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hwq(static_cast<size_t>(H) * nb);
    std::vector<BlockQ4_K> hwk(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwv(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwg(static_cast<size_t>(std::max(1, dim_gate)) * nb);
    std::vector<BlockQ4_K> hwfg(static_cast<size_t>(I_dim) * nb);
    std::vector<BlockQ4_K> hwfu(static_cast<size_t>(I_dim) * nb);
    fill_rand_q4k(hwq, rng, 0.25f);
    fill_rand_q4k(hwk, rng, 0.25f);
    fill_rand_q4k(hwv, rng, 0.25f);
    fill_rand_q4k(hwg, rng, 0.25f);
    fill_rand_q4k(hwfg, rng, 0.25f);
    fill_rand_q4k(hwfu, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dwg = nullptr, *dwfg = nullptr, *dwfu = nullptr;
    BlockQ8_1 *dxq = nullptr, *sw_m8 = nullptr, *sw_b1 = nullptr;
    uint16_t *oq0 = nullptr, *ok0 = nullptr, *ov0 = nullptr, *og0 = nullptr;
    uint16_t *oq1 = nullptr, *ok1 = nullptr, *ov1 = nullptr, *og1 = nullptr;
    cudaMalloc(&dwq, hwq.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwk, hwk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwv, hwv.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfg, hwfg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfu, hwfu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    const size_t sw_n = static_cast<size_t>(M) * (I_dim >> 5);
    cudaMalloc(&sw_m8, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&sw_b1, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&oq0, static_cast<size_t>(M) * H * 2); cudaMalloc(&oq1, static_cast<size_t>(M) * H * 2);
    cudaMalloc(&ok0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ok1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&ov0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ov1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&og0, static_cast<size_t>(M) * std::max(1, dim_gate) * 2); cudaMalloc(&og1, static_cast<size_t>(M) * std::max(1, dim_gate) * 2);
    cudaMemcpy(dwq, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwk, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwv, hwv.data(), hwv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfg, hwfg.data(), hwfg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfu, hwfu.data(), hwfu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_fused_qkv_gate_gemv_m8(
        dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq,
        oq0, ok0, ov0, dim_gate ? og0 : nullptr, H, dim_kv, dim_gate, H, M, nullptr);
    ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dwfg, dwfu, dxq, sw_m8, I_dim, H, M, nullptr);
    for (int m = 0; m < M; ++m) {
        ult::runtime::ops::launch_fused_qkv_gate_gemv(
            dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq + m * nq8,
            oq1 + m * H, ok1 + m * dim_kv, ov1 + m * dim_kv, dim_gate ? (og1 + m * dim_gate) : nullptr,
            H, dim_kv, dim_gate, H, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1(
            dwfg, dwfu, dxq + m * nq8, sw_b1 + static_cast<size_t>(m) * (I_dim >> 5), I_dim, H, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();

    auto eq16 = [](uint16_t* a, uint16_t* b, size_t n) -> bool {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    std::vector<BlockQ8_1> hsw0(sw_n), hsw1(sw_n);
    cudaMemcpy(hsw0.data(), sw_m8, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsw1.data(), sw_b1, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int sw_diff = 0;
    for (size_t i = 0; i < sw_n; ++i) {
        if (std::memcmp(&hsw0[i], &hsw1[i], sizeof(BlockQ8_1)) != 0) ++sw_diff;
    }
    const bool ok = (err == cudaSuccess) && eq16(oq0, oq1, static_cast<size_t>(M) * H) &&
                    eq16(ok0, ok1, static_cast<size_t>(M) * dim_kv) &&
                    eq16(ov0, ov1, static_cast<size_t>(M) * dim_kv) &&
                    (dim_gate == 0 || eq16(og0, og1, static_cast<size_t>(M) * dim_gate)) &&
                    (sw_diff == 0);
    cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwg); cudaFree(dwfg); cudaFree(dwfu);
    cudaFree(dxq); cudaFree(sw_m8); cudaFree(sw_b1);
    cudaFree(oq0); cudaFree(ok0); cudaFree(ov0); cudaFree(og0);
    cudaFree(oq1); cudaFree(ok1); cudaFree(ov1); cudaFree(og1);
    std::printf("  [wave8 qkv+swiglu_m8 H=%d I=%d gate=%d] exact=%s (sw_diff=%d)\n",
                H, I_dim, dim_gate, ok ? "YES" : "NO", sw_diff);
    return ok;
}

void run_wave8_m8_overhaul_tests(int& pass, int& fail) {
    check_op(run_wave8_q4k_m8_case(1024, 1024, 8) &&
             run_wave8_q4k_m8_case(3072, 1024, 5) &&
             run_wave8_q4k_m8_case(2048, 2048, 8) &&
             run_wave8_q4k_m8_case(6144, 2048, 7) &&
             run_wave8_q4k_m8_case(1024, 4608, 8) &&
             run_wave8_q4k_m8_case(2048, 7680, 8),
             "wave8_gemv_q4k_m8_exact", pass, fail);
    check_op(run_wave8_q6k_m8_case(1024, 1024, 8) &&
             run_wave8_q6k_m8_case(1024, 2048, 6) &&
             run_wave8_q6k_m8_case(1024, 4608, 8) &&
             run_wave8_q6k_m8_case(2048, 7680, 8),
             "wave8_gemv_q6k_soa_m8_exact", pass, fail);
    check_op(run_wave8_argmax_batch_case(4096, 1024, 4) &&
             run_wave8_argmax_batch_case(4096, 1024, 8) &&
             run_wave8_argmax_batch_case(4096, 2048, 4) &&
             run_wave8_argmax_batch_case(4096, 2048, 8),
             "wave8_argmax_batch_m4_m8_exact", pass, fail);
    check_op(run_wave8_qkv_and_swiglu_m8_case(1024, 512, 0, 4608) &&
             run_wave8_qkv_and_swiglu_m8_case(2048, 512, 16, 7680),
             "wave8_qkv_gate_and_swiglu_m8_exact", pass, fail);
}

/* =========================================================================
 * Wave 9: BIT-EXACT Transposed Reduce + 256t Argmax + 2-Rows/Warp Odd Tails
 * ========================================================================= */
static bool run_wave9_q4k_m4_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(91000 + M_out + K * 3 + num_tok * 17));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M_out) * nb);
    fill_rand_q4k(hw, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);
    BlockQ4_K* dw = nullptr; BlockQ8_1* dxq = nullptr; uint16_t* dy0 = nullptr; uint16_t* dy1 = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy0, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const ult_status_t s0 = ult_quant_gemv_q4k_m4(dw, dxq, dy0, M_out, K, num_tok, nullptr);
    ult_status_t s1 = ULT_OK;
    for (int m = 0; m < num_tok && s1 == ULT_OK; ++m)
        s1 = ult_quant_gemv_q4k(dw, dxq + m * nq8, dy1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> h0(static_cast<size_t>(num_tok) * M_out), h1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy0); cudaFree(dy1);
    int diff = 0; for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diff;
    std::printf("  [wave9 q4k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, h0.size());
    return s0 == ULT_OK && s1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave9_q6k_m4_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(93000 + M_out + K * 5 + num_tok * 13));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, M_out, nb, rstride, rng);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);
    uint8_t* dw = nullptr; BlockQ8_1* dxq = nullptr; uint16_t* dy0 = nullptr; uint16_t* dy1 = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy0, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const ult_status_t s0 = ult_quant_gemv_q6k_soa_m4(dw, dxq, dy0, M_out, K, num_tok, nullptr);
    ult_status_t s1 = ULT_OK;
    for (int m = 0; m < num_tok && s1 == ULT_OK; ++m)
        s1 = ult_quant_gemv_q6k_soa(dw, dxq + m * nq8, dy1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> h0(static_cast<size_t>(num_tok) * M_out), h1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy0); cudaFree(dy1);
    int diff = 0; for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diff;
    std::printf("  [wave9 q6k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, h0.size());
    return s0 == ULT_OK && s1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave9_qkv_and_swiglu_case(int H, int dim_kv, int dim_gate, int I_dim, int M) {
    const int nb = H >> 8;
    const int nq8 = H >> 5;
    std::mt19937 rng(static_cast<uint32_t>(97000 + H + dim_kv + dim_gate + I_dim + M * 19));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hwq(static_cast<size_t>(H) * nb);
    std::vector<BlockQ4_K> hwk(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwv(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwg(static_cast<size_t>(std::max(1, dim_gate)) * nb);
    std::vector<BlockQ4_K> hwfg(static_cast<size_t>(I_dim) * nb);
    std::vector<BlockQ4_K> hwfu(static_cast<size_t>(I_dim) * nb);
    fill_rand_q4k(hwq, rng, 0.25f); fill_rand_q4k(hwk, rng, 0.25f);
    fill_rand_q4k(hwv, rng, 0.25f); fill_rand_q4k(hwg, rng, 0.25f);
    fill_rand_q4k(hwfg, rng, 0.25f); fill_rand_q4k(hwfu, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);
    BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwv = nullptr, *dwg = nullptr, *dwfg = nullptr, *dwfu = nullptr;
    BlockQ8_1 *dxq = nullptr, *sw0 = nullptr, *sw1 = nullptr;
    uint16_t *oq0 = nullptr, *ok0 = nullptr, *ov0 = nullptr, *og0 = nullptr;
    uint16_t *oq1 = nullptr, *ok1 = nullptr, *ov1 = nullptr, *og1 = nullptr;
    cudaMalloc(&dwq, hwq.size() * sizeof(BlockQ4_K)); cudaMalloc(&dwk, hwk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwv, hwv.size() * sizeof(BlockQ4_K)); cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfg, hwfg.size() * sizeof(BlockQ4_K)); cudaMalloc(&dwfu, hwfu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    const size_t sw_n = static_cast<size_t>(M) * (I_dim >> 5);
    cudaMalloc(&sw0, sw_n * sizeof(BlockQ8_1)); cudaMalloc(&sw1, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&oq0, static_cast<size_t>(M) * H * 2); cudaMalloc(&oq1, static_cast<size_t>(M) * H * 2);
    cudaMalloc(&ok0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ok1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&ov0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ov1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&og0, static_cast<size_t>(M) * std::max(1, dim_gate) * 2); cudaMalloc(&og1, static_cast<size_t>(M) * std::max(1, dim_gate) * 2);
    cudaMemcpy(dwq, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwk, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwv, hwv.data(), hwv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfg, hwfg.data(), hwfg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfu, hwfu.data(), hwfu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    if (M <= 4) {
        ult::runtime::ops::launch_fused_qkv_gate_gemv_m4(dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq,
            oq0, ok0, ov0, dim_gate ? og0 : nullptr, H, dim_kv, dim_gate, H, M, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1_m4(dwfg, dwfu, dxq, sw0, I_dim, H, M, nullptr);
    } else {
        ult::runtime::ops::launch_fused_qkv_gate_gemv_m8(dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq,
            oq0, ok0, ov0, dim_gate ? og0 : nullptr, H, dim_kv, dim_gate, H, M, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dwfg, dwfu, dxq, sw0, I_dim, H, M, nullptr);
    }
    for (int m = 0; m < M; ++m) {
        ult::runtime::ops::launch_fused_qkv_gate_gemv(dwq, dwk, dwv, 0, dim_gate ? dwg : nullptr, dxq + m * nq8,
            oq1 + m * H, ok1 + m * dim_kv, ov1 + m * dim_kv, dim_gate ? (og1 + m * dim_gate) : nullptr,
            H, dim_kv, dim_gate, H, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1(dwfg, dwfu, dxq + m * nq8,
            sw1 + static_cast<size_t>(m) * (I_dim >> 5), I_dim, H, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    auto eq16 = [](uint16_t* a, uint16_t* b, size_t n) -> bool {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    std::vector<BlockQ8_1> hsw0(sw_n), hsw1(sw_n);
    cudaMemcpy(hsw0.data(), sw0, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsw1.data(), sw1, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int sw_diff = 0;
    for (size_t i = 0; i < sw_n; ++i) if (std::memcmp(&hsw0[i], &hsw1[i], sizeof(BlockQ8_1)) != 0) ++sw_diff;
    const bool ok = (err == cudaSuccess) && eq16(oq0, oq1, static_cast<size_t>(M) * H) &&
                    eq16(ok0, ok1, static_cast<size_t>(M) * dim_kv) &&
                    eq16(ov0, ov1, static_cast<size_t>(M) * dim_kv) &&
                    (dim_gate == 0 || eq16(og0, og1, static_cast<size_t>(M) * dim_gate)) && (sw_diff == 0);
    cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwg); cudaFree(dwfg); cudaFree(dwfu);
    cudaFree(dxq); cudaFree(sw0); cudaFree(sw1);
    cudaFree(oq0); cudaFree(ok0); cudaFree(ov0); cudaFree(og0);
    cudaFree(oq1); cudaFree(ok1); cudaFree(ov1); cudaFree(og1);
    std::printf("  [wave9 qkv+swiglu M=%d H=%d I=%d gate=%d] exact=%s\n", M, H, I_dim, dim_gate, ok ? "YES" : "NO");
    return ok;
}

void run_wave9_transposed_reduce_tests(int& pass, int& fail) {
    check_op(run_wave8_argmax_batch_case(4099, 1024, 1) &&
             run_wave8_argmax_batch_case(4099, 1024, 3) &&
             run_wave8_argmax_batch_case(4099, 1024, 4) &&
             run_wave8_argmax_batch_case(4099, 1024, 5) &&
             run_wave8_argmax_batch_case(4099, 1024, 7) &&
             run_wave8_argmax_batch_case(4099, 1024, 8) &&
             run_wave8_argmax_batch_case(8192, 2048, 4) &&
             run_wave8_argmax_batch_case(8192, 2048, 8),
             "wave9_argmax_batch_256t_m1_to_m8_exact", pass, fail);
    check_op(run_wave9_q4k_m4_case(1025, 4608, 4) &&
             run_wave9_q4k_m4_case(1025, 7680, 3) &&
             run_wave9_q6k_m4_case(1025, 4608, 4) &&
             run_wave9_q6k_m4_case(1025, 7680, 3),
             "wave9_m4_ktiled_2rows_odd_exact", pass, fail);
    check_op(run_wave8_q4k_m8_case(1025, 4608, 8) &&
             run_wave8_q4k_m8_case(1025, 7680, 5) &&
             run_wave8_q6k_m8_case(1025, 4608, 8) &&
             run_wave8_q6k_m8_case(1025, 7680, 5),
             "wave9_m8_ktiled_odd_exact", pass, fail);
    check_op(run_wave9_qkv_and_swiglu_case(1024, 512, 0, 4608, 3) &&
             run_wave9_qkv_and_swiglu_case(1024, 512, 0, 4608, 4) &&
             run_wave9_qkv_and_swiglu_case(1024, 512, 0, 4608, 6) &&
             run_wave9_qkv_and_swiglu_case(2048, 512, 16, 7680, 4) &&
             run_wave9_qkv_and_swiglu_case(2048, 512, 16, 7680, 8),
             "wave9_qkv_swiglu_transposed_exact", pass, fail);
}

static bool run_wave10_qk_norm_rope_case(int hd, int n_q, int n_kv, int M) {
    const int max_ctx = 64;
    const int base_pos = 13;
    const int half = hd >> 1;
    std::mt19937 rng(static_cast<uint32_t>(101000 + hd * 17 + n_q * 3 + M));
    std::uniform_real_distribution<float> fd(-1.2f, 1.2f);
    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd);
    std::vector<uint16_t> hk(static_cast<size_t>(M) * n_kv * hd);
    std::vector<uint16_t> hv(static_cast<size_t>(M) * n_kv * hd);
    std::vector<float> hqn(hd), hkn(hd);
    std::vector<float2> hrope(static_cast<size_t>(max_ctx) * half);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hqn) v = 0.5f + std::fabs(fd(rng));
    for (auto& v : hkn) v = 0.5f + std::fabs(fd(rng));
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(p) * 0.03f / static_cast<float>(i + 1);
            hrope[static_cast<size_t>(p) * half + i] = make_float2(std::cos(ang), std::sin(ang));
        }
    }
    uint16_t *dq0 = nullptr, *dq1 = nullptr, *dk = nullptr, *dv = nullptr;
    uint16_t *kc0 = nullptr, *vc0 = nullptr, *kc1 = nullptr, *vc1 = nullptr;
    float *dqn = nullptr, *dkn = nullptr;
    float2 *drope = nullptr;
    int32_t *dpos = nullptr;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    cudaMalloc(&dq0, hq.size() * 2); cudaMalloc(&dq1, hq.size() * 2);
    cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&kc0, kv_sz * 2); cudaMalloc(&vc0, kv_sz * 2);
    cudaMalloc(&kc1, kv_sz * 2); cudaMalloc(&vc1, kv_sz * 2);
    cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4);
    cudaMalloc(&drope, hrope.size() * sizeof(float2));
    cudaMalloc(&dpos, sizeof(int32_t));
    cudaMemset(kc0, 0, kv_sz * 2); cudaMemset(vc0, 0, kv_sz * 2);
    cudaMemset(kc1, 0, kv_sz * 2); cudaMemset(vc1, 0, kv_sz * 2);
    cudaMemcpy(dq0, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq1, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, hkn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drope, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(
        dq0, dk, dv, dqn, dkn, drope, kc0, vc0, base_pos, max_ctx, n_q, n_kv, hd, 1e-5f, M, nullptr);
    for (int m = 0; m < M; ++m) {
        const int32_t p = base_pos + m;
        cudaMemcpy(dpos, &p, sizeof(int32_t), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(
            dq1 + static_cast<size_t>(m) * n_q * hd,
            dk + static_cast<size_t>(m) * n_kv * hd,
            dv + static_cast<size_t>(m) * n_kv * hd,
            dqn, dkn, drope, kc1, vc1, dpos, max_ctx, n_q, n_kv, hd, 1e-5f, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    auto eq16 = [](uint16_t* a, uint16_t* b, size_t n) -> int {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        int d = 0;
        for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++d;
        return d;
    };
    const int dq_diff = eq16(dq0, dq1, hq.size());
    const int dk_diff = eq16(kc0, kc1, kv_sz);
    const int dv_diff = eq16(vc0, vc1, kv_sz);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
    cudaFree(kc0); cudaFree(vc0); cudaFree(kc1); cudaFree(vc1);
    cudaFree(dqn); cudaFree(dkn); cudaFree(drope); cudaFree(dpos);
    std::printf("  [wave10 qk_norm_rope hd=%d M=%d] dq_diff=%d dk_diff=%d dv_diff=%d\n",
                hd, M, dq_diff, dk_diff, dv_diff);
    return err == cudaSuccess && dq_diff == 0 && dk_diff == 0 && dv_diff == 0;
}

void run_wave10_sub16_and_parity_tests(int& pass, int& fail) {
    check_op(run_wave9_q4k_m4_case(1025, 1024, 1) &&
             run_wave9_q4k_m4_case(1025, 1024, 4) &&
             run_wave8_q4k_m8_case(1025, 1024, 8) &&
             run_wave9_q6k_m4_case(1025, 1024, 4) &&
             run_wave8_q6k_m8_case(1025, 1024, 8) &&
             run_wave8_argmax_batch_case(4099, 1024, 4) &&
             run_wave8_argmax_batch_case(4099, 1024, 8),
             "wave10_smallk_sub16_b1_m4_m8_exact", pass, fail);
    check_op(run_wave9_q4k_m4_case(1025, 4608, 4) &&
             run_wave9_q4k_m4_case(1025, 7680, 4) &&
             run_wave8_q4k_m8_case(1025, 4608, 8) &&
             run_wave8_q4k_m8_case(1025, 7680, 8),
             "wave10_q4k_hoisted_nibbles_m4_m8_exact", pass, fail);
    check_op(run_wave9_qkv_and_swiglu_case(1024, 512, 0, 4608, 4) &&
             run_wave9_qkv_and_swiglu_case(1024, 512, 0, 4608, 8) &&
             run_wave9_qkv_and_swiglu_case(2048, 512, 16, 7680, 4) &&
             run_wave9_qkv_and_swiglu_case(2048, 512, 16, 7680, 8),
             "wave10_swiglu_qkv_interleaved_exact", pass, fail);
    check_op(run_wave10_qk_norm_rope_case(64, 16, 8, 4) &&
             run_wave10_qk_norm_rope_case(64, 16, 8, 8) &&
             run_wave10_qk_norm_rope_case(128, 16, 4, 4) &&
             run_wave10_qk_norm_rope_case(128, 16, 4, 8),
             "wave10_qk_norm_rope_batch_vs_b1_exact", pass, fail);
}

static bool run_wave11_b1_q4k_swiz_cpu_case(int M_out, int K) {
    const int nb = K >> 8;
    std::mt19937 rng(static_cast<uint32_t>(111000 + M_out * 7 + K));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M_out) * nb);
    fill_rand_q4k(hw, rng, 0.25f);
    std::vector<float> hx(K);
    for (float& v : hx) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(hx, hxq);
    BlockQ4_K* dw = nullptr; BlockQ8_1* dxq = nullptr; uint16_t* dy = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy, static_cast<size_t>(M_out) * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const ult_status_t st = ult_quant_gemv_q4k(dw, dxq, dy, M_out, K, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hy(M_out);
    cudaMemcpy(hy.data(), dy, static_cast<size_t>(M_out) * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy);
    std::vector<float> got(M_out), ref(M_out);
    for (int r = 0; r < M_out; ++r) {
        got[r] = ult::bf16_to_f32(hy[r]);
        ref[r] = static_cast<float>(cpu_dot_q4k_row(hw.data() + static_cast<size_t>(r) * nb, nb, hxq.data()));
    }
    const double cos_v = cosine_f32(got, ref);
    std::printf("  [wave11 b1_q4k %dx%d] cos=%.7f\n", M_out, K, cos_v);
    return st == ULT_OK && err == cudaSuccess && cos_v >= 0.99999;
}

static bool run_wave11_embed_tree_rmsnorm_case(int n_embd, int M) {
    const int vocab = 128;
    const int nb = n_embd >> 8;
    const int n_q8 = n_embd >> 5;
    const size_t rstride = ult_quant_q6k_soa_row_stride(n_embd);
    const float eps = 1e-5f;
    std::mt19937 rng(static_cast<uint32_t>(112000 + n_embd + M * 17));
    std::uniform_real_distribution<float> fd(0.4f, 1.6f);
    std::vector<uint8_t> hemb;
    fill_rand_q6k_soa(hemb, vocab, nb, rstride, rng);
    std::vector<float> hwn(n_embd);
    for (float& v : hwn) v = fd(rng);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = 5;
    for (int m = 0; m < M; ++m) {
        meta.tokens[m] = (m * 19 + 3) % vocab;
        meta.parent[m] = (m == 0) ? -1 : static_cast<int8_t>((m - 1) / 2);
        meta.depth[m]  = (m == 0) ? 0 : static_cast<int8_t>(meta.depth[meta.parent[m]] + 1);
    }

    uint8_t* demb = nullptr; float* dwn = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dm = nullptr;
    uint16_t *dx0 = nullptr, *dx1 = nullptr;
    BlockQ8_1 *dq0 = nullptr, *dq1 = nullptr;
    cudaMalloc(&demb, hemb.size()); cudaMalloc(&dwn, n_embd * 4);
    cudaMalloc(&dm, sizeof(meta));
    cudaMalloc(&dx0, static_cast<size_t>(M) * n_embd * 2);
    cudaMalloc(&dx1, static_cast<size_t>(M) * n_embd * 2);
    cudaMalloc(&dq0, static_cast<size_t>(M) * n_q8 * sizeof(BlockQ8_1));
    cudaMalloc(&dq1, static_cast<size_t>(M) * n_q8 * sizeof(BlockQ8_1));
    cudaMemcpy(demb, hemb.data(), hemb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, hwn.data(), n_embd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, &meta, sizeof(meta), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_embed_lookup_q6k_soa_tree_rmsnorm_q8_1(
        demb, dm, dwn, dx0, dq0, n_embd, vocab, rstride, eps, M, nullptr);
    ult::runtime::ops::launch_embed_lookup_q6k_soa_tree(
        demb, dm, dx1, n_embd, vocab, rstride, M, nullptr);
    ult::runtime::ops::launch_rmsnorm_f32w_q8_1_batch(dx1, dwn, dq1, n_embd, eps, M, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<uint16_t> hx0(static_cast<size_t>(M) * n_embd), hx1(hx0.size());
    std::vector<BlockQ8_1> hq0(static_cast<size_t>(M) * n_q8), hq1(hq0.size());
    cudaMemcpy(hx0.data(), dx0, hx0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hx1.data(), dx1, hx1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hq0.data(), dq0, hq0.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hq1.data(), dq1, hq1.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(demb); cudaFree(dwn); cudaFree(dm);
    cudaFree(dx0); cudaFree(dx1); cudaFree(dq0); cudaFree(dq1);

    int bf_diff = 0, q_diff = 0;
    for (size_t i = 0; i < hx0.size(); ++i) if (hx0[i] != hx1[i]) ++bf_diff;
    for (size_t i = 0; i < hq0.size(); ++i) if (std::memcmp(&hq0[i], &hq1[i], sizeof(BlockQ8_1)) != 0) ++q_diff;
    std::printf("  [wave11 embed_tree_rmsnorm H=%d M=%d] bf_diff=%d q8_diff=%d\n", n_embd, M, bf_diff, q_diff);
    return err == cudaSuccess && bf_diff == 0 && q_diff == 0;
}

static bool run_wave11_shortconv_and_qknorm_tree_case(int H, int L, int hd, int n_q, int n_kv, int M) {
    const int hist = L - 1;
    const int max_ctx = 64;
    const int base_pos = 7;
    const int half = hd >> 1;
    const float eps = 1e-5f;
    std::mt19937 rng(static_cast<uint32_t>(113000 + H + L * 13 + hd * 3 + M));
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);

    std::vector<uint16_t> hbcx(static_cast<size_t>(M) * 3 * H);
    std::vector<float> hwc(static_cast<size_t>(H) * L), hst(static_cast<size_t>(hist) * H);
    for (auto& v : hbcx) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hwc) v = fd(rng);
    for (auto& v : hst) v = fd(rng);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.parent[0] = -1; meta.depth[0] = 0; meta.path_slot[0][0] = 0;
    for (int m = 1; m < M; ++m) {
        const int p = (m - 1) / 2;
        meta.parent[m] = static_cast<int8_t>(p);
        meta.depth[m]  = static_cast<int8_t>(meta.depth[p] + 1);
        for (int d = 0; d < meta.depth[m]; ++d) meta.path_slot[m][d] = meta.path_slot[p][d];
        meta.path_slot[m][meta.depth[m]] = static_cast<int8_t>(m);
    }

    uint16_t* dbcx = nullptr; float *dwc = nullptr, *dst = nullptr, *dbx = nullptr;
    BlockQ8_1* dq_sc = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dm = nullptr;
    cudaMalloc(&dbcx, hbcx.size() * 2); cudaMalloc(&dwc, hwc.size() * 4);
    cudaMalloc(&dst, hst.size() * 4); cudaMalloc(&dbx, static_cast<size_t>(M) * H * 4);
    cudaMalloc(&dq_sc, static_cast<size_t>(M) * (H >> 5) * sizeof(BlockQ8_1));
    cudaMalloc(&dm, sizeof(meta));
    cudaMemcpy(dbcx, hbcx.data(), hbcx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwc, hwc.data(), hwc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, &meta, sizeof(meta), cudaMemcpyHostToDevice);
    ult::runtime::ops::launch_shortconv_tree_q8_1(dbcx, dwc, dst, dbx, dq_sc, dm, H, L, M, nullptr);

    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd);
    std::vector<uint16_t> hk(static_cast<size_t>(M) * n_kv * hd);
    std::vector<uint16_t> hv(static_cast<size_t>(M) * n_kv * hd);
    std::vector<float> hqn(hd), hkn(hd);
    std::vector<float2> hrope(static_cast<size_t>(max_ctx) * half);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hqn) v = 0.5f + std::fabs(fd(rng));
    for (auto& v : hkn) v = 0.5f + std::fabs(fd(rng));
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(p) * 0.03f / static_cast<float>(i + 1);
            hrope[static_cast<size_t>(p) * half + i] = make_float2(std::cos(ang), std::sin(ang));
        }
    }
    uint16_t *dq0 = nullptr, *dq1 = nullptr, *dk = nullptr, *dv = nullptr;
    uint16_t *kc0 = nullptr, *vc0 = nullptr, *kc1 = nullptr, *vc1 = nullptr;
    float *dqn = nullptr, *dkn = nullptr; float2* drope = nullptr; int32_t* dpos = nullptr;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    cudaMalloc(&dq0, hq.size() * 2); cudaMalloc(&dq1, hq.size() * 2);
    cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&kc0, kv_sz * 2); cudaMalloc(&vc0, kv_sz * 2);
    cudaMalloc(&kc1, kv_sz * 2); cudaMalloc(&vc1, kv_sz * 2);
    cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4);
    cudaMalloc(&drope, hrope.size() * sizeof(float2)); cudaMalloc(&dpos, 4);
    cudaMemset(kc0, 0, kv_sz * 2); cudaMemset(vc0, 0, kv_sz * 2);
    cudaMemset(kc1, 0, kv_sz * 2); cudaMemset(vc1, 0, kv_sz * 2);
    cudaMemcpy(dq0, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq1, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, hkn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drope, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice);
    ult::runtime::ops::launch_qk_norm_rope_tree_kv(
        dq0, dk, dv, dqn, dkn, drope, kc0, vc0, dm, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
    std::vector<uint16_t> hkc0(kv_sz), hvc0(kv_sz), hkc1(kv_sz), hvc1(kv_sz);
    cudaMemcpy(hkc0.data(), kc0, kv_sz * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hvc0.data(), vc0, kv_sz * 2, cudaMemcpyDeviceToHost);
    int kv_diff = 0;
    for (int m = 0; m < M; ++m) {
        const int32_t rope_p = base_pos + static_cast<int32_t>(meta.depth[m]);
        cudaMemcpy(dpos, &rope_p, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(
            dq1 + static_cast<size_t>(m) * n_q * hd,
            dk + static_cast<size_t>(m) * n_kv * hd,
            dv + static_cast<size_t>(m) * n_kv * hd,
            dqn, dkn, drope, kc1, vc1, dpos, max_ctx, n_q, n_kv, hd, eps, nullptr);
        cudaMemcpy(hkc1.data(), kc1, kv_sz * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hvc1.data(), vc1, kv_sz * 2, cudaMemcpyDeviceToHost);
        const int slot_p = base_pos + m;
        for (int kv = 0; kv < n_kv; ++kv) {
            for (int d = 0; d < hd; ++d) {
                const size_t o0 = (static_cast<size_t>(kv) * max_ctx + slot_p) * hd + d;
                const size_t o1 = (static_cast<size_t>(kv) * max_ctx + rope_p) * hd + d;
                if (hkc0[o0] != hkc1[o1] || hvc0[o0] != hvc1[o1]) ++kv_diff;
            }
        }
    }
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<float> hbx(static_cast<size_t>(M) * H);
    std::vector<BlockQ8_1> hqsc(static_cast<size_t>(M) * (H >> 5));
    cudaMemcpy(hbx.data(), dbx, hbx.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqsc.data(), dq_sc, hqsc.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    std::vector<float> sc_got, sc_ref(static_cast<size_t>(M) * H);
    dequant_q8_1(hqsc, sc_got);
    for (int m = 0; m < M; ++m) {
        const int pos_m = base_pos + static_cast<int>(meta.depth[m]);
        for (int i = 0; i < H; ++i) {
            const float c_g = ult::bf16_to_f32(hbcx[static_cast<size_t>(m) * 3 * H + H + i]);
            float acc = 0.0f;
            for (int k = 0; k < hist; ++k) {
                const int t_pos = pos_m - (hist - k);
                float tap = 0.0f;
                if (t_pos >= 0) {
                    if (t_pos < base_pos) tap = hst[static_cast<size_t>(((t_pos % hist) + hist) % hist) * H + i];
                    else tap = hbx[static_cast<size_t>(meta.path_slot[m][t_pos - base_pos]) * H + i];
                }
                acc = std::fmaf(tap, hwc[static_cast<size_t>(i) * L + k], acc);
            }
            acc = std::fmaf(hbx[static_cast<size_t>(m) * H + i], hwc[static_cast<size_t>(i) * L + hist], acc);
            sc_ref[static_cast<size_t>(m) * H + i] = c_g * acc;
        }
    }
    const double sc_cos = cosine_f32(sc_got, sc_ref);

    std::vector<uint16_t> hq0(hq.size()), hq1(hq.size());
    cudaMemcpy(hq0.data(), dq0, hq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hq1.data(), dq1, hq.size() * 2, cudaMemcpyDeviceToHost);
    int q_diff = 0;
    for (size_t i = 0; i < hq0.size(); ++i) if (hq0[i] != hq1[i]) ++q_diff;

    cudaFree(dbcx); cudaFree(dwc); cudaFree(dst); cudaFree(dbx); cudaFree(dq_sc); cudaFree(dm);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
    cudaFree(kc0); cudaFree(vc0); cudaFree(kc1); cudaFree(vc1);
    cudaFree(dqn); cudaFree(dkn); cudaFree(drope); cudaFree(dpos);
    std::printf("  [wave11 shortconv32+qknorm_tree H=%d L=%d hd=%d M=%d] sc_cos=%.6f q_diff=%d kv_diff=%d\n",
                H, L, hd, M, sc_cos, q_diff, kv_diff);
    return err == cudaSuccess && sc_cos >= 0.9999 && q_diff == 0 && kv_diff == 0;
}

void run_wave11_ktiled_and_fusion_tests(int& pass, int& fail) {
    check_op(run_wave11_b1_q4k_swiz_cpu_case(1024, 1024) &&
             run_wave11_b1_q4k_swiz_cpu_case(3072, 1024) &&
             run_wave11_b1_q4k_swiz_cpu_case(1025, 4608) &&
             run_wave11_b1_q4k_swiz_cpu_case(2049, 7680),
             "wave11_b1_q4k_swiz_and_smallk_exact", pass, fail);
    check_op(run_wave9_q4k_m4_case(1025, 4608, 4) &&
             run_wave9_q4k_m4_case(2049, 7680, 4) &&
             run_wave9_q6k_m4_case(1025, 4608, 4) &&
             run_wave9_q6k_m4_case(2049, 7680, 3) &&
             run_wave8_q4k_m8_case(1025, 4608, 8) &&
             run_wave8_q4k_m8_case(2049, 7680, 7) &&
             run_wave8_q6k_m8_case(1025, 4608, 8) &&
             run_wave8_q6k_m8_case(2049, 7680, 8),
             "wave11_ktiled_256t_2row_m4_m8_exact", pass, fail);
    check_op(run_wave8_argmax_batch_case(4099, 2048, 8) &&
             run_wave8_argmax_batch_case(8192, 2048, 8) &&
             run_wave8_argmax_batch_case(8192, 2048, 5) &&
             run_wave8_argmax_batch_case(4099, 2048, 4),
             "wave11_lmhead_m8_2row_u2sc_exact", pass, fail);
    check_op(run_wave11_embed_tree_rmsnorm_case(1024, 4) &&
             run_wave11_embed_tree_rmsnorm_case(2048, 8) &&
             run_wave11_shortconv_and_qknorm_tree_case(1024, 3, 64, 16, 8, 4) &&
             run_wave11_shortconv_and_qknorm_tree_case(2048, 3, 128, 16, 4, 8) &&
             run_wave11_shortconv_and_qknorm_tree_case(1024, 4, 64, 16, 8, 6),
             "wave11_shortconv32_qknorm_embed_tree_exact", pass, fail);
}

void run_wave12_b1_roofline_tests(int& pass, int& fail) {
    /* 1. 128-bit Q4_K header + 2-row/warp K<=2048 + tier-192 (n_blocks<=24) + tier-256 (64K carveout) + Q6_K uint2 scales */
    check_op(run_wave11_b1_q4k_swiz_cpu_case(1024, 1024) &&
             run_wave11_b1_q4k_swiz_cpu_case(2049, 2048) &&
             run_wave11_b1_q4k_swiz_cpu_case(1025, 4608) &&
             run_wave11_b1_q4k_swiz_cpu_case(1025, 6144) &&
             run_wave11_b1_q4k_swiz_cpu_case(2049, 7680) &&
             run_wave6_q6k_persistent_case(1024, 1024) &&
             run_wave6_q6k_persistent_case(1025, 2048) &&
             run_wave6_q6k_persistent_case(1025, 4608) &&
             run_wave6_q6k_persistent_case(1025, 6144) &&
             run_wave6_q6k_persistent_case(2049, 7680),
             "wave12_q4k_header_u4_and_tier192_exact", pass, fail);

    /* 2. Parallel 32-lane warp-0 SwiGLU epilogue (K=1024 & K=2048) */
    check_op(run_swiglu_case(4608, 1024) &&
             run_swiglu_case(4640, 1024) &&
             run_swiglu_case(7680, 2048) &&
             run_swiglu_case(7712, 2048),
             "wave12_swiglu_parallel_epilogue_exact", pass, fail);

    /* 3. Reg-pinned fused QKV+gate (K=1024/2048) + GQA Split-K (LFM2 14 splits & LFM3 28 splits) */
    check_op(run_wave6_qkv_gate_case(1024, 512, 0) &&
             run_wave6_qkv_gate_case(2048, 512, 16) &&
             run_gqa_case(16, 8, 64, 512, 200, 0, false) &&
             run_gqa_case(16, 8, 64, 512, 5, 0, false) &&
             run_gqa_case(16, 4, 128, 512, 200, 0, true) &&
             run_gqa_case(16, 4, 128, 512, 300, 256, true),
             "wave12_fused_qkv_regpin_and_gqa_exact", pass, fail);
}

static bool run_wave13_q4k_m16_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(131000 + M_out + K * 3 + num_tok * 17));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hw(static_cast<size_t>(M_out) * nb);
    fill_rand_q4k(hw, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t *dy_m16 = nullptr, *dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m16, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m16 = ult_quant_gemv_q4k_m16(dw, dxq, dy_m16, M_out, K, num_tok, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < num_tok && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q4k(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm16(static_cast<size_t>(num_tok) * M_out), hb1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(hm16.data(), dy_m16, hm16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m16); cudaFree(dy_b1);
    int diff = 0;
    for (size_t i = 0; i < hm16.size(); ++i) if (hm16[i] != hb1[i]) ++diff;
    std::printf("  [wave13 q4k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, hm16.size());
    return st_m16 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave13_q6k_m16_case(int M_out, int K, int num_tok) {
    const int nb = K >> 8;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    const int nq8 = K >> 5;
    std::mt19937 rng(static_cast<uint32_t>(133000 + M_out + K * 5 + num_tok * 13));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, M_out, nb, rstride, rng);
    std::vector<float> h_x(static_cast<size_t>(num_tok) * K);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    uint8_t* dw = nullptr; BlockQ8_1* dxq = nullptr;
    uint16_t *dy_m16 = nullptr, *dy_b1 = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_m16, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMalloc(&dy_b1, static_cast<size_t>(num_tok) * M_out * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    const ult_status_t st_m16 = ult_quant_gemv_q6k_soa_m16(dw, dxq, dy_m16, M_out, K, num_tok, nullptr);
    ult_status_t st_b1 = ULT_OK;
    for (int m = 0; m < num_tok && st_b1 == ULT_OK; ++m) {
        st_b1 = ult_quant_gemv_q6k_soa(dw, dxq + m * nq8, dy_b1 + static_cast<size_t>(m) * M_out, M_out, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hm16(static_cast<size_t>(num_tok) * M_out), hb1(static_cast<size_t>(num_tok) * M_out);
    cudaMemcpy(hm16.data(), dy_m16, hm16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb1.data(), dy_b1, hb1.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dxq); cudaFree(dy_m16); cudaFree(dy_b1);
    int diff = 0;
    for (size_t i = 0; i < hm16.size(); ++i) if (hm16[i] != hb1[i]) ++diff;
    std::printf("  [wave13 q6k_m%d %dx%d] diff=%d/%zu\n", num_tok, M_out, K, diff, hm16.size());
    return st_m16 == ULT_OK && st_b1 == ULT_OK && err == cudaSuccess && diff == 0;
}

static bool run_wave13_qkv_and_swiglu_m16_case(int H, int dim_kv, int dim_gate, int I_dim, int M, bool wv_q6k) {
    const int nb = H >> 8;
    const int nq8 = H >> 5;
    const size_t rstride = ult_quant_q6k_soa_row_stride(H);
    std::mt19937 rng(static_cast<uint32_t>(137000 + H + dim_kv + dim_gate + I_dim + M * 19 + (wv_q6k ? 7 : 0)));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<BlockQ4_K> hwq(static_cast<size_t>(H) * nb);
    std::vector<BlockQ4_K> hwk(static_cast<size_t>(dim_kv) * nb);
    std::vector<BlockQ4_K> hwv_q4(static_cast<size_t>(dim_kv) * nb);
    std::vector<uint8_t> hwv_q6;
    std::vector<BlockQ4_K> hwg(static_cast<size_t>(std::max(1, dim_gate)) * nb);
    std::vector<BlockQ4_K> hwfg(static_cast<size_t>(I_dim) * nb);
    std::vector<BlockQ4_K> hwfu(static_cast<size_t>(I_dim) * nb);
    fill_rand_q4k(hwq, rng, 0.25f);
    fill_rand_q4k(hwk, rng, 0.25f);
    if (wv_q6k) fill_rand_q6k_soa(hwv_q6, dim_kv, nb, rstride, rng);
    else fill_rand_q4k(hwv_q4, rng, 0.25f);
    fill_rand_q4k(hwg, rng, 0.25f);
    fill_rand_q4k(hwfg, rng, 0.25f);
    fill_rand_q4k(hwfu, rng, 0.25f);
    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (float& v : h_x) v = fd(rng);
    std::vector<BlockQ8_1> hxq;
    cpu_quantize_q8_1_local(h_x, hxq);

    BlockQ4_K *dwq = nullptr, *dwk = nullptr, *dwg = nullptr, *dwfg = nullptr, *dwfu = nullptr;
    void* dwv = nullptr;
    BlockQ8_1 *dxq = nullptr, *sw_m16 = nullptr, *sw_b1 = nullptr;
    uint16_t *oq0 = nullptr, *ok0 = nullptr, *ov0 = nullptr, *og0 = nullptr;
    uint16_t *oq1 = nullptr, *ok1 = nullptr, *ov1 = nullptr, *og1 = nullptr;
    cudaMalloc(&dwq, hwq.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwk, hwk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwv, wv_q6k ? hwv_q6.size() : (hwv_q4.size() * sizeof(BlockQ4_K)));
    cudaMalloc(&dwg, hwg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfg, hwfg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dwfu, hwfu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dxq, hxq.size() * sizeof(BlockQ8_1));
    const size_t sw_n = static_cast<size_t>(M) * (I_dim >> 5);
    cudaMalloc(&sw_m16, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&sw_b1, sw_n * sizeof(BlockQ8_1));
    cudaMalloc(&oq0, static_cast<size_t>(M) * H * 2); cudaMalloc(&oq1, static_cast<size_t>(M) * H * 2);
    cudaMalloc(&ok0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ok1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&ov0, static_cast<size_t>(M) * dim_kv * 2); cudaMalloc(&ov1, static_cast<size_t>(M) * dim_kv * 2);
    cudaMalloc(&og0, static_cast<size_t>(M) * std::max(1, dim_gate) * 2); cudaMalloc(&og1, static_cast<size_t>(M) * std::max(1, dim_gate) * 2);
    cudaMemcpy(dwq, hwq.data(), hwq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwk, hwk.data(), hwk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    if (wv_q6k) cudaMemcpy(dwv, hwv_q6.data(), hwv_q6.size(), cudaMemcpyHostToDevice);
    else cudaMemcpy(dwv, hwv_q4.data(), hwv_q4.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwg, hwg.data(), hwg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfg, hwfg.data(), hwfg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dwfu, hwfu.data(), hwfu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, hxq.data(), hxq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_fused_qkv_gate_gemv_m16(
        dwq, dwk, dwv, wv_q6k ? 1 : 0, dim_gate ? dwg : nullptr, dxq,
        oq0, ok0, ov0, dim_gate ? og0 : nullptr, H, dim_kv, dim_gate, H, M, nullptr);
    ult::runtime::ops::launch_q4k_swiglu_q8_1_m16(dwfg, dwfu, dxq, sw_m16, I_dim, H, M, nullptr);
    for (int m = 0; m < M; ++m) {
        ult::runtime::ops::launch_fused_qkv_gate_gemv(
            dwq, dwk, dwv, wv_q6k ? 1 : 0, dim_gate ? dwg : nullptr, dxq + m * nq8,
            oq1 + m * H, ok1 + m * dim_kv, ov1 + m * dim_kv, dim_gate ? (og1 + m * dim_gate) : nullptr,
            H, dim_kv, dim_gate, H, nullptr);
        ult::runtime::ops::launch_q4k_swiglu_q8_1(
            dwfg, dwfu, dxq + m * nq8, sw_b1 + static_cast<size_t>(m) * (I_dim >> 5), I_dim, H, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    auto eq16 = [](uint16_t* a, uint16_t* b, size_t n) -> bool {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    std::vector<BlockQ8_1> hsw0(sw_n), hsw1(sw_n);
    cudaMemcpy(hsw0.data(), sw_m16, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsw1.data(), sw_b1, sw_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int sw_diff = 0;
    for (size_t i = 0; i < sw_n; ++i) {
        if (std::memcmp(&hsw0[i], &hsw1[i], sizeof(BlockQ8_1)) != 0) ++sw_diff;
    }
    const bool q_ok = eq16(oq0, oq1, static_cast<size_t>(M) * H);
    const bool k_ok = eq16(ok0, ok1, static_cast<size_t>(M) * dim_kv);
    const bool v_ok = eq16(ov0, ov1, static_cast<size_t>(M) * dim_kv);
    const bool g_ok = (dim_gate == 0) || eq16(og0, og1, static_cast<size_t>(M) * dim_gate);
    cudaFree(dwq); cudaFree(dwk); cudaFree(dwv); cudaFree(dwg); cudaFree(dwfg); cudaFree(dwfu);
    cudaFree(dxq); cudaFree(sw_m16); cudaFree(sw_b1);
    cudaFree(oq0); cudaFree(ok0); cudaFree(ov0); cudaFree(og0);
    cudaFree(oq1); cudaFree(ok1); cudaFree(ov1); cudaFree(og1);
    std::printf("  [wave13 qkv+swiglu_m%d H=%d wv_q6k=%d] q=%d k=%d v=%d g=%d sw_diff=%d\n",
                M, H, wv_q6k ? 1 : 0, q_ok ? 1 : 0, k_ok ? 1 : 0, v_ok ? 1 : 0, g_ok ? 1 : 0, sw_diff);
    return (err == cudaSuccess) && q_ok && k_ok && v_ok && g_ok && (sw_diff == 0);
}

void run_wave13_m16_exact_tests(int& pass, int& fail) {
    check_op(run_wave13_q4k_m16_case(1024, 1024, 9) &&
             run_wave13_q4k_m16_case(1025, 2048, 12) &&
             run_wave13_q4k_m16_case(2049, 2048, 16) &&
             run_wave13_q4k_m16_case(1025, 4608, 13) &&
             run_wave13_q4k_m16_case(2049, 7680, 16) &&
             run_wave13_q6k_m16_case(1024, 1024, 12) &&
             run_wave13_q6k_m16_case(1025, 2048, 16) &&
             run_wave13_q6k_m16_case(1025, 4608, 13) &&
             run_wave13_q6k_m16_case(2049, 7680, 16),
             "wave13_q4k_q6k_m16_bit_exact", pass, fail);

    check_op(run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 256, 13, false) &&
             run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 256, 16, true) &&
             run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 256, 12, false) &&
             run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 256, 16, true) &&
             run_wave8_argmax_batch_case(4099, 1024, 13) &&
             run_wave8_argmax_batch_case(4099, 2048, 16),
             "wave13_qkv_swiglu_lmhead_m16_bit_exact", pass, fail);

    check_op(run_wave11_embed_tree_rmsnorm_case(1024, 16) &&
             run_wave11_embed_tree_rmsnorm_case(2048, 13) &&
             run_wave11_shortconv_and_qknorm_tree_case(1024, 3, 64, 16, 8, 16) &&
             run_wave11_shortconv_and_qknorm_tree_case(2048, 3, 128, 16, 4, 16) &&
             run_wave11_shortconv_and_qknorm_tree_case(1024, 4, 64, 16, 8, 13),
             "wave13_tree_ops_m16_bit_exact", pass, fail);
}

static bool run_wave14_gqa_tree_splitk_case(int n_q, int n_kv, int hd, int M, int base_pos, int swa_window, bool use_gate, bool wide_branch) {
    const int max_splits = 28;
    const int max_ctx = base_pos + M + 32;
    const int n_q8_head = hd >> 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(141000 + n_q * 7 + n_kv * 13 + hd * 3 + M * 17 + base_pos * 11 + swa_window + (wide_branch ? 5 : 0)));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.parent[0] = -1; meta.depth[0] = 0; meta.anc_mask[0] = 1u; meta.path_slot[0][0] = 0;
    for (int m = 1; m < M; ++m) {
        const int p = wide_branch ? ((m <= 3) ? 0 : (m - 1)) : ((m - 1) / 2);
        meta.parent[m] = static_cast<int8_t>(p);
        meta.depth[m]  = static_cast<int8_t>(meta.depth[p] + 1);
        meta.anc_mask[m] = static_cast<uint16_t>(meta.anc_mask[p] | (1u << m));
        for (int d = 0; d < meta.depth[m]; ++d) meta.path_slot[m][d] = meta.path_slot[p][d];
        meta.path_slot[m][meta.depth[m]] = static_cast<int8_t>(m);
    }

    const size_t q_sz = static_cast<size_t>(M) * n_q * hd;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    const size_t g_sz = static_cast<size_t>(M) * n_q;
    std::vector<uint16_t> hq(q_sz), hk(kv_sz), hv(kv_sz), hg(g_sz);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hg) v = ult::f32_to_bf16(fd(rng));

    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    float *dacc = nullptr, *dm_buf = nullptr, *dl_buf = nullptr;
    float *dacc1 = nullptr, *dm1 = nullptr, *dl1 = nullptr;
    BlockQ8_1 *dout_tree = nullptr, *dout_ref = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dmeta = nullptr;
    int32_t* dpos = nullptr;
    const size_t out_n = static_cast<size_t>(M) * n_q * n_q8_head;
    const size_t p_n = static_cast<size_t>(M) * n_q * max_splits;
    cudaMalloc(&dq, q_sz * 2); cudaMalloc(&dk, kv_sz * 2); cudaMalloc(&dv, kv_sz * 2);
    if (use_gate) cudaMalloc(&dg, g_sz * 2);
    cudaMalloc(&dacc, p_n * hd * 4); cudaMalloc(&dm_buf, p_n * 4); cudaMalloc(&dl_buf, p_n * 4);
    cudaMalloc(&dacc1, static_cast<size_t>(n_q) * max_splits * hd * 4);
    cudaMalloc(&dm1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dl1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dout_tree, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dout_ref, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dmeta, sizeof(meta));
    cudaMalloc(&dpos, 4);
    cudaMemcpy(dq, hq.data(), q_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, hg.data(), g_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dmeta, &meta, sizeof(meta), cudaMemcpyHostToDevice);

    const bool ok_launch = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(
        dq, dk, dv, use_gate ? dg : nullptr, dacc, dm_buf, dl_buf, dout_tree,
        dmeta, max_ctx, max_splits, n_q, n_kv, hd, swa_window, scale, M, nullptr);

    /* Bit-exact reference: run existing M=1 path per node m on its compacted ancestor KV view! */
    std::vector<BlockQ8_1> href(out_n);
    std::vector<uint16_t> hk_tmp = hk, hv_tmp = hv;
    for (int m = 0; m < M; ++m) {
        const int dep = static_cast<int>(meta.depth[m]);
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int d = 0; d <= dep; ++d) {
                const int src_p = base_pos + static_cast<int>(meta.path_slot[m][d]);
                const int dst_p = base_pos + d;
                const size_t hb = static_cast<size_t>(kvh) * max_ctx * hd;
                std::memcpy(&hk_tmp[hb + static_cast<size_t>(dst_p) * hd], &hk[hb + static_cast<size_t>(src_p) * hd], static_cast<size_t>(hd) * 2);
                std::memcpy(&hv_tmp[hb + static_cast<size_t>(dst_p) * hd], &hv[hb + static_cast<size_t>(src_p) * hd], static_cast<size_t>(hd) * 2);
            }
        }
        cudaMemcpy(dk, hk_tmp.data(), kv_sz * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv_tmp.data(), kv_sz * 2, cudaMemcpyHostToDevice);
        const int32_t pos_m = base_pos + dep;
        cudaMemcpy(dpos, &pos_m, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
            dq + static_cast<size_t>(m) * n_q * hd, dk, dv,
            dacc1, dm1, dl1,
            use_gate ? (dg + static_cast<size_t>(m) * n_q) : nullptr,
            dout_ref + static_cast<size_t>(m) * n_q * n_q8_head,
            dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> htree(out_n);
    cudaMemcpy(htree.data(), dout_tree, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(href.data(), dout_ref, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::memcmp(&htree[i], &href[i], sizeof(BlockQ8_1)) != 0) ++diff;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); if (dg) cudaFree(dg);
    cudaFree(dacc); cudaFree(dm_buf); cudaFree(dl_buf);
    cudaFree(dacc1); cudaFree(dm1); cudaFree(dl1);
    cudaFree(dout_tree); cudaFree(dout_ref); cudaFree(dmeta); cudaFree(dpos);
    if (!ok_launch || err != cudaSuccess || diff != 0) {
        std::printf("  [FAIL wave14 gqa_tree hd=%d G=%d M=%d base=%d swa=%d wide=%d] ok=%d err=%d diff=%d/%zu\n",
                    hd, n_q / n_kv, M, base_pos, swa_window, wide_branch ? 1 : 0, ok_launch ? 1 : 0, (int)err, diff, out_n);
    }
    return ok_launch && err == cudaSuccess && diff == 0;
}

void run_wave14_gqa_tree_splitk_tests(int& pass, int& fail) {
    bool ok = true;
    /* LFM2 (HD=64, n_q=16, n_kv=8, G=2): split transitions, chunk jumps, wide branch & M=4/8/13/16 */
    const int b_lfm2[] = {0, 61, 63, 125, 253, 502, 509};
    for (int bp : b_lfm2) {
        ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 4, bp, 0, false, false);
        ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 8, bp, 0, false, true);
    }
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 13, 502, 0, false, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 16, 509, 0, false, true);
    /* LFM3 (HD=128, n_q=16, n_kv=4, G=4, attn_gate): split transitions, chunk jumps, SWA=256 crossings (Path 2 ring!) */
    const int b_lfm3[] = {0, 61, 63, 125, 190, 381, 1005};
    for (int bp : b_lfm3) {
        ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 4, bp, 0, true, false);
        ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 8, bp, 0, true, true);
    }
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 8, 251, 256, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 8, 255, 256, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 8, 266, 256, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 13, 255, 256, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 266, 256, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 1005, 0, true, true);
    std::printf("  [wave14 gqa_tree_splitk] %s\n", ok ? "ALL 36 CASES BIT-EXACT (diff=0)" : "FAILED");
    check_op(ok, "wave14_gqa_tree_splitk_bit_exact", pass, fail);
}

static bool run_wave15_b1_vs_tree_m1_case(int n_q, int n_kv, int hd, int pos, int swa_window, bool use_gate) {
    const int max_splits = 28;
    const int max_ctx = pos + 16;
    const int n_q8_head = hd >> 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(151000 + n_q * 11 + n_kv * 17 + hd * 5 + pos * 13 + swa_window * 3 + (use_gate ? 1 : 0)));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = pos;
    meta.parent[0] = -1;
    meta.depth[0] = 0;
    meta.anc_mask[0] = 1u;
    meta.path_slot[0][0] = 0;

    const size_t q_sz = static_cast<size_t>(n_q) * hd;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    const size_t g_sz = static_cast<size_t>(n_q);
    std::vector<uint16_t> hq(q_sz), hk(kv_sz), hv(kv_sz), hg(g_sz);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hg) v = ult::f32_to_bf16(fd(rng));

    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    float *dacc1 = nullptr, *dm1 = nullptr, *dl1 = nullptr;
    float *dacc_t = nullptr, *dm_t = nullptr, *dl_t = nullptr;
    BlockQ8_1 *dout_b1 = nullptr, *dout_t = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dmeta = nullptr;
    int32_t* dpos = nullptr;
    const size_t out_n = static_cast<size_t>(n_q) * n_q8_head;
    const size_t p_n = static_cast<size_t>(n_q) * max_splits;
    cudaMalloc(&dq, q_sz * 2); cudaMalloc(&dk, kv_sz * 2); cudaMalloc(&dv, kv_sz * 2);
    if (use_gate) cudaMalloc(&dg, g_sz * 2);
    cudaMalloc(&dacc1, p_n * hd * 4); cudaMalloc(&dm1, p_n * 4); cudaMalloc(&dl1, p_n * 4);
    cudaMalloc(&dacc_t, p_n * hd * 4); cudaMalloc(&dm_t, p_n * 4); cudaMalloc(&dl_t, p_n * 4);
    cudaMalloc(&dout_b1, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dout_t, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dmeta, sizeof(meta));
    cudaMalloc(&dpos, 4);

    cudaMemcpy(dq, hq.data(), q_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, hg.data(), g_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dmeta, &meta, sizeof(meta), cudaMemcpyHostToDevice);
    const int32_t pos_i32 = pos;
    cudaMemcpy(dpos, &pos_i32, 4, cudaMemcpyHostToDevice);

    /* Poison outputs so active==1 direct-to-Q8_1 MUST actually write every block. */
    cudaMemset(dout_b1, 0xA5, out_n * sizeof(BlockQ8_1));
    cudaMemset(dout_t, 0x5A, out_n * sizeof(BlockQ8_1));
    cudaMemset(dacc1, 0x7F, p_n * hd * 4);
    cudaMemset(dm1, 0x7F, p_n * 4);
    cudaMemset(dl1, 0x7F, p_n * 4);

    ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
        dq, dk, dv, dacc1, dm1, dl1, use_gate ? dg : nullptr, dout_b1,
        dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr);
    const bool ok_tree = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(
        dq, dk, dv, use_gate ? dg : nullptr, dacc_t, dm_t, dl_t, dout_t,
        dmeta, max_ctx, max_splits, n_q, n_kv, hd, swa_window, scale, 1, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<BlockQ8_1> hb1(out_n), ht(out_n);
    cudaMemcpy(hb1.data(), dout_b1, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(ht.data(), dout_t, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::memcmp(&hb1[i], &ht[i], sizeof(BlockQ8_1)) != 0) ++diff;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); if (dg) cudaFree(dg);
    cudaFree(dacc1); cudaFree(dm1); cudaFree(dl1);
    cudaFree(dacc_t); cudaFree(dm_t); cudaFree(dl_t);
    cudaFree(dout_b1); cudaFree(dout_t); cudaFree(dmeta); cudaFree(dpos);
    if (!ok_tree || err != cudaSuccess || diff != 0) {
        std::printf("  [FAIL wave15 b1_vs_tree hd=%d G=%d pos=%d swa=%d] ok=%d err=%d diff=%d/%zu\n",
                    hd, n_q / n_kv, pos, swa_window, ok_tree ? 1 : 0, (int)err, diff, out_n);
    }
    return ok_tree && err == cudaSuccess && diff == 0;
}

static bool run_wave15_b1_oob_zero_case(int n_q, int n_kv, int hd, int pos, bool use_gate) {
    const int max_splits = 28;
    const int max_ctx = 64;
    const int n_q8_head = hd >> 5;
    const size_t q_sz = static_cast<size_t>(n_q) * hd;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    const size_t out_n = static_cast<size_t>(n_q) * n_q8_head;
    const size_t p_n = static_cast<size_t>(n_q) * max_splits;

    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    float *dacc = nullptr, *dm = nullptr, *dl = nullptr;
    BlockQ8_1 *dout = nullptr;
    int32_t* dpos = nullptr;
    cudaMalloc(&dq, q_sz * 2); cudaMalloc(&dk, kv_sz * 2); cudaMalloc(&dv, kv_sz * 2);
    if (use_gate) cudaMalloc(&dg, static_cast<size_t>(n_q) * 2);
    cudaMalloc(&dacc, p_n * hd * 4); cudaMalloc(&dm, p_n * 4); cudaMalloc(&dl, p_n * 4);
    cudaMalloc(&dout, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dpos, 4);
    cudaMemset(dq, 0, q_sz * 2); cudaMemset(dk, 0, kv_sz * 2); cudaMemset(dv, 0, kv_sz * 2);
    if (use_gate) cudaMemset(dg, 0, static_cast<size_t>(n_q) * 2);
    cudaMemset(dout, 0xFF, out_n * sizeof(BlockQ8_1));
    const int32_t p_oob = pos;
    cudaMemcpy(dpos, &p_oob, 4, cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
        dq, dk, dv, dacc, dm, dl, use_gate ? dg : nullptr, dout,
        dpos, max_ctx, n_q, n_kv, hd, 0, 1.0f / std::sqrt(static_cast<float>(hd)), nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hout(out_n);
    cudaMemcpy(hout.data(), dout, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    /* warp_quantize_q8_1(0.0f) emits all-zero qs, d=0, s=0 */
    BlockQ8_1 z{};
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::memcmp(&hout[i], &z, sizeof(BlockQ8_1)) != 0) ++diff;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); if (dg) cudaFree(dg);
    cudaFree(dacc); cudaFree(dm); cudaFree(dl); cudaFree(dout); cudaFree(dpos);
    return err == cudaSuccess && diff == 0;
}

static bool run_wave15_m4_chain_case(int n_q, int n_kv, int hd, int M, int base_pos, int swa_window, bool use_gate) {
    const int max_splits = 28;
    const int max_ctx = base_pos + M + 32;
    const int n_q8_head = hd >> 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(155000 + n_q * 7 + n_kv * 13 + hd * 3 + M * 19 + base_pos * 11 + swa_window));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.accept_k = M;
    for (int m = 0; m < M; ++m) {
        meta.win_path[m] = m;
        meta.parent[m] = static_cast<int8_t>(m - 1);
        meta.depth[m] = static_cast<int8_t>(m);
        meta.anc_mask[m] = static_cast<uint16_t>((1u << (m + 1)) - 1u);
        for (int d = 0; d <= m; ++d) meta.path_slot[m][d] = static_cast<int8_t>(d);
    }

    const size_t q_sz = static_cast<size_t>(M) * n_q * hd;
    const size_t kv_sz = static_cast<size_t>(n_kv) * max_ctx * hd;
    const size_t g_sz = static_cast<size_t>(M) * n_q;
    std::vector<uint16_t> hq(q_sz), hk(kv_sz), hv(kv_sz), hg(g_sz);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_f16(fd(rng));
    for (auto& v : hg) v = ult::f32_to_bf16(fd(rng));

    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
    float *dacc = nullptr, *dm = nullptr, *dl = nullptr;
    float *dacc1 = nullptr, *dm1 = nullptr, *dl1 = nullptr;
    BlockQ8_1 *dout_c = nullptr, *dout_r = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dmeta = nullptr;
    int32_t* dpos = nullptr;
    const size_t out_n = static_cast<size_t>(M) * n_q * n_q8_head;
    const size_t p_n = static_cast<size_t>(M) * n_q * max_splits;
    cudaMalloc(&dq, q_sz * 2); cudaMalloc(&dk, kv_sz * 2); cudaMalloc(&dv, kv_sz * 2);
    if (use_gate) cudaMalloc(&dg, g_sz * 2);
    cudaMalloc(&dacc, p_n * hd * 4); cudaMalloc(&dm, p_n * 4); cudaMalloc(&dl, p_n * 4);
    cudaMalloc(&dacc1, static_cast<size_t>(n_q) * max_splits * hd * 4);
    cudaMalloc(&dm1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dl1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dout_c, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dout_r, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dmeta, sizeof(meta));
    cudaMalloc(&dpos, 4);
    cudaMemcpy(dq, hq.data(), q_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, hg.data(), g_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dmeta, &meta, sizeof(meta), cudaMemcpyHostToDevice);

    const bool ok_launch = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(
        dq, dk, dv, use_gate ? dg : nullptr, dacc, dm, dl, dout_c,
        dmeta, max_ctx, max_splits, n_q, n_kv, hd, swa_window, scale, M, nullptr);
    for (int m = 0; m < M; ++m) {
        const int32_t pos_m = base_pos + m;
        cudaMemcpy(dpos, &pos_m, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
            dq + static_cast<size_t>(m) * n_q * hd, dk, dv,
            dacc1, dm1, dl1,
            use_gate ? (dg + static_cast<size_t>(m) * n_q) : nullptr,
            dout_r + static_cast<size_t>(m) * n_q * n_q8_head,
            dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hc(out_n), hr(out_n);
    cudaMemcpy(hc.data(), dout_c, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), dout_r, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::memcmp(&hc[i], &hr[i], sizeof(BlockQ8_1)) != 0) ++diff;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); if (dg) cudaFree(dg);
    cudaFree(dacc); cudaFree(dm); cudaFree(dl);
    cudaFree(dacc1); cudaFree(dm1); cudaFree(dl1);
    cudaFree(dout_c); cudaFree(dout_r); cudaFree(dmeta); cudaFree(dpos);
    if (!ok_launch || err != cudaSuccess || diff != 0) {
        std::printf("  [FAIL wave15 m4_chain hd=%d G=%d M=%d base=%d swa=%d] ok=%d err=%d diff=%d/%zu\n",
                    hd, n_q / n_kv, M, base_pos, swa_window, ok_launch ? 1 : 0, (int)err, diff, out_n);
    }
    return ok_launch && err == cudaSuccess && diff == 0;
}

void run_wave15_b1_gqa_and_m4_chain_tests(int& pass, int& fail) {
    bool ok = true;
    const int positions[] = {0, 1, 15, 16, 17, 31, 63, 64, 127, 128, 191, 192, 255, 256, 383, 384, 511, 512, 1024};
    for (int p : positions) {
        ok = ok && run_wave15_b1_vs_tree_m1_case(16, 8, 64, p, 0, false);
        ok = ok && run_wave15_b1_vs_tree_m1_case(16, 4, 128, p, 0, true);
        ok = ok && run_wave15_b1_vs_tree_m1_case(16, 4, 128, p, 256, true);
    }
    ok = ok && run_wave15_b1_oob_zero_case(16, 8, 64, -1, false);
    ok = ok && run_wave15_b1_oob_zero_case(16, 8, 64, 64, false);
    ok = ok && run_wave15_b1_oob_zero_case(16, 4, 128, -1, true);
    ok = ok && run_wave15_b1_oob_zero_case(16, 4, 128, 64, true);
    const int chain_bases[] = {0, 62, 126, 254, 510, 1020};
    for (int bp : chain_bases) {
        for (int m = 1; m <= 4; ++m) {
            ok = ok && run_wave15_m4_chain_case(16, 8, 64, m, bp, 0, false);
            ok = ok && run_wave15_m4_chain_case(16, 4, 128, m, bp, 0, true);
            ok = ok && run_wave15_m4_chain_case(16, 4, 128, m, bp, 256, true);
        }
    }
    std::printf("  [wave15 b1_gqa_templated + m4_chain] %s\n", ok ? "ALL 133 CASES BIT-EXACT (diff=0)" : "FAILED");
    check_op(ok, "wave15_b1_gqa_and_m4_chain_exact", pass, fail);
}

void run_wave16_tcb_m16_exact_tests(int& pass, int& fail) {
    bool ok = true;
    /* Exact LFM2 & LFM3 shapes across odd & full M in 9..16 (diff == 0 vs B=1 DP4A!) */
    ok = ok && run_wave13_q4k_m16_case(3072, 1024, 9);
    ok = ok && run_wave13_q4k_m16_case(3072, 1024, 16);
    ok = ok && run_wave13_q4k_m16_case(1024, 4608, 11);
    ok = ok && run_wave13_q4k_m16_case(1024, 4608, 16);
    ok = ok && run_wave13_q4k_m16_case(6144, 2048, 14);
    ok = ok && run_wave13_q4k_m16_case(6144, 2048, 16);
    ok = ok && run_wave13_q4k_m16_case(2048, 7680, 15);
    ok = ok && run_wave13_q4k_m16_case(2048, 7680, 16);

    ok = ok && run_wave13_q6k_m16_case(1024, 4608, 9);
    ok = ok && run_wave13_q6k_m16_case(1024, 4608, 16);
    ok = ok && run_wave13_q6k_m16_case(2048, 7680, 14);
    ok = ok && run_wave13_q6k_m16_case(2048, 7680, 16);

    ok = ok && run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 4608, 9, true);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 4608, 16, false);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 17, 7680, 11, true);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 17, 7680, 15, false);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 7680, 16, true);

    ok = ok && run_wave8_argmax_batch_case(8192, 1024, 9);
    ok = ok && run_wave8_argmax_batch_case(8192, 1024, 14);
    ok = ok && run_wave8_argmax_batch_case(8192, 1024, 16);
    ok = ok && run_wave8_argmax_batch_case(8192, 2048, 9);
    ok = ok && run_wave8_argmax_batch_case(8192, 2048, 14);
    ok = ok && run_wave8_argmax_batch_case(8192, 2048, 16);
    std::printf("  [wave16 tcb_m16_int8_tc] %s\n", ok ? "ALL 23 SHAPES BIT-EXACT (diff=0 vs B=1)" : "FAILED");
    check_op(ok, "wave16_tcb_m16_int8_tc_bit_exact", pass, fail);
}

static bool run_wave17_tc_q4k_case(int M, int N, int K, bool unaligned_a) {
    std::mt19937 rng(17000 + M * 7 + N + K + (unaligned_a ? 1 : 0));
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    std::vector<BlockQ4_K> hw(static_cast<size_t>(N) * nb256);
    fill_rand_q4k(hw, rng, 0.5f);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int v = i8(rng);
            blk.qs[i] = static_cast<int8_t>(v);
            s += static_cast<float>(v);
        }
        const float d = 0.03f;
        blk.d_f16 = ult::f32_to_f16(d);
        blk.s_f16 = ult::f32_to_f16(d * s);
    }
    const size_t pad = unaligned_a ? 1u : 0u;
    std::vector<uint8_t> hx_raw(pad + hx.size() * sizeof(BlockQ8_1), 0u);
    std::memcpy(hx_raw.data() + pad, hx.data(), hx.size() * sizeof(BlockQ8_1));

    BlockQ4_K* dw = nullptr; uint8_t* dx_raw = nullptr; BlockQ8_1* dx_aligned = nullptr; uint16_t* dy_tc = nullptr; uint16_t* dy_ref = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dx_raw, hx_raw.size());
    cudaMalloc(&dx_aligned, hx.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_tc, static_cast<size_t>(M) * N * sizeof(uint16_t));
    cudaMalloc(&dy_ref, static_cast<size_t>(M) * N * sizeof(uint16_t));
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_raw, hx_raw.data(), hx_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_aligned, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const BlockQ8_1* dx = reinterpret_cast<const BlockQ8_1*>(dx_raw + pad);

    const ult_status_t st = ult_prefill_tc_q4k(dx, dw, dy_tc, M, N, K, nullptr);
    bool ok = (st == ULT_OK);
    for (int m0 = 0; m0 < M && ok; m0 += 16) {
        const int bm = (M - m0 < 16) ? (M - m0) : 16;
        ok = (ult_quant_gemv_q4k_m16(dw, dx_aligned + static_cast<size_t>(m0) * nb32,
                                     dy_ref + static_cast<size_t>(m0) * N, N, K, bm, nullptr) == ULT_OK);
    }
    std::vector<uint16_t> h_tc(static_cast<size_t>(M) * N), h_ref(static_cast<size_t>(M) * N);
    cudaMemcpy(h_tc.data(), dy_tc, h_tc.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx_raw); cudaFree(dx_aligned); cudaFree(dy_tc); cudaFree(dy_ref);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < h_tc.size(); ++i) {
        const double a = ult::bf16_to_f32(h_tc[i]);
        const double b = ult::bf16_to_f32(h_ref[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    if (!ok || cos < 0.9999) {
        std::fprintf(stderr, "  FAIL wave17 q4k M=%d N=%d K=%d ua=%d cos=%.7f\n", M, N, K, int(unaligned_a), cos);
        return false;
    }
    return true;
}

static bool run_wave17_tc_q6k_case(int M, int N, int K, bool unaligned_a) {
    std::mt19937 rng(17500 + M * 7 + N + K + (unaligned_a ? 1 : 0));
    const int nb32 = K / 32;
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, N, K / 256, stride, rng);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int v = i8(rng);
            blk.qs[i] = static_cast<int8_t>(v);
            s += static_cast<float>(v);
        }
        const float d = 0.03f;
        blk.d_f16 = ult::f32_to_f16(d);
        blk.s_f16 = ult::f32_to_f16(d * s);
    }
    const size_t pad = unaligned_a ? 1u : 0u;
    std::vector<uint8_t> hx_raw(pad + hx.size() * sizeof(BlockQ8_1), 0u);
    std::memcpy(hx_raw.data() + pad, hx.data(), hx.size() * sizeof(BlockQ8_1));

    uint8_t* dw = nullptr; uint8_t* dx_raw = nullptr; BlockQ8_1* dx_aligned = nullptr; uint16_t* dy_tc = nullptr; uint16_t* dy_ref = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dx_raw, hx_raw.size());
    cudaMalloc(&dx_aligned, hx.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dy_tc, static_cast<size_t>(M) * N * sizeof(uint16_t));
    cudaMalloc(&dy_ref, static_cast<size_t>(M) * N * sizeof(uint16_t));
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_raw, hx_raw.data(), hx_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_aligned, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const BlockQ8_1* dx = reinterpret_cast<const BlockQ8_1*>(dx_raw + pad);

    const ult_status_t st = ult_prefill_tc_q6k_soa(dx, dw, dy_tc, M, N, K, nullptr);
    bool ok = (st == ULT_OK);
    for (int m0 = 0; m0 < M && ok; m0 += 16) {
        const int bm = (M - m0 < 16) ? (M - m0) : 16;
        ok = (ult_quant_gemv_q6k_soa_m16(dw, dx_aligned + static_cast<size_t>(m0) * nb32,
                                         dy_ref + static_cast<size_t>(m0) * N, N, K, bm, nullptr) == ULT_OK);
    }
    std::vector<uint16_t> h_tc(static_cast<size_t>(M) * N), h_ref(static_cast<size_t>(M) * N);
    cudaMemcpy(h_tc.data(), dy_tc, h_tc.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx_raw); cudaFree(dx_aligned); cudaFree(dy_tc); cudaFree(dy_ref);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < h_tc.size(); ++i) {
        const double a = ult::bf16_to_f32(h_tc[i]);
        const double b = ult::bf16_to_f32(h_ref[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    if (!ok || cos < 0.9999) {
        std::fprintf(stderr, "  FAIL wave17 q6k M=%d N=%d K=%d ua=%d cos=%.7f\n", M, N, K, int(unaligned_a), cos);
        return false;
    }
    return true;
}

static bool run_wave17_tc_swiglu_case(int M, int I, int K, bool unaligned_a) {
    std::mt19937 rng(18000 + M * 7 + I + K + (unaligned_a ? 1 : 0));
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const int nq8_i = I / 32;
    std::vector<BlockQ4_K> hg(static_cast<size_t>(I) * nb256), hu(static_cast<size_t>(I) * nb256);
    fill_rand_q4k(hg, rng, 0.4f);
    fill_rand_q4k(hu, rng, 0.4f);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-24, 24);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int v = i8(rng);
            blk.qs[i] = static_cast<int8_t>(v);
            s += static_cast<float>(v);
        }
        const float d = 0.02f;
        blk.d_f16 = ult::f32_to_f16(d);
        blk.s_f16 = ult::f32_to_f16(d * s);
    }
    const size_t pad = unaligned_a ? 1u : 0u;
    std::vector<uint8_t> hx_raw(pad + hx.size() * sizeof(BlockQ8_1), 0u);
    std::memcpy(hx_raw.data() + pad, hx.data(), hx.size() * sizeof(BlockQ8_1));

    BlockQ4_K *dg = nullptr, *du = nullptr; uint8_t* dx_raw = nullptr; BlockQ8_1* dx_aligned = nullptr;
    BlockQ8_1 *do_tc = nullptr, *do_ref = nullptr;
    cudaMalloc(&dg, hg.size() * sizeof(BlockQ4_K));
    cudaMalloc(&du, hu.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dx_raw, hx_raw.size());
    cudaMalloc(&dx_aligned, hx.size() * sizeof(BlockQ8_1));
    cudaMalloc(&do_tc, static_cast<size_t>(M) * nq8_i * sizeof(BlockQ8_1));
    cudaMalloc(&do_ref, static_cast<size_t>(M) * nq8_i * sizeof(BlockQ8_1));
    cudaMemcpy(dg, hg.data(), hg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(du, hu.data(), hu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_raw, hx_raw.data(), hx_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_aligned, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const BlockQ8_1* dx = reinterpret_cast<const BlockQ8_1*>(dx_raw + pad);

    bool ok = (ult_prefill_tc_q4k_swiglu_q8_1(dx, dg, du, do_tc, M, I, K, nullptr) == ULT_OK);
    for (int m0 = 0; m0 < M && ok; m0 += 16) {
        const int bm = (M - m0 < 16) ? (M - m0) : 16;
        ult::runtime::ops::launch_q4k_swiglu_q8_1_m16(
            dg, du, dx_aligned + static_cast<size_t>(m0) * nb32,
            do_ref + static_cast<size_t>(m0) * nq8_i, I, K, bm, nullptr);
    }
    cudaDeviceSynchronize();
    std::vector<BlockQ8_1> h_tc(static_cast<size_t>(M) * nq8_i), h_ref(static_cast<size_t>(M) * nq8_i);
    cudaMemcpy(h_tc.data(), do_tc, h_tc.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), do_ref, h_ref.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(dg); cudaFree(du); cudaFree(dx_raw); cudaFree(dx_aligned); cudaFree(do_tc); cudaFree(do_ref);

    std::vector<float> f_tc, f_ref;
    dequant_q8_1(h_tc, f_tc);
    dequant_q8_1(h_ref, f_ref);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < f_tc.size(); ++i) {
        dot += double(f_tc[i]) * f_ref[i];
        na += double(f_tc[i]) * f_tc[i];
        nb += double(f_ref[i]) * f_ref[i];
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    if (!ok || cos < 0.9999) {
        std::fprintf(stderr, "  FAIL wave17 swiglu M=%d I=%d K=%d ua=%d cos=%.7f\n", M, I, K, int(unaligned_a), cos);
        return false;
    }
    return true;
}

static bool run_wave17_tc_qkv_gate_case(int M, int dq, int dkv, int dgate, int K) {
    std::mt19937 rng(18500 + M * 11 + dq + dkv + dgate + K);
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    std::vector<BlockQ4_K> hq(static_cast<size_t>(dq) * nb256), hk(static_cast<size_t>(dkv) * nb256);
    std::vector<BlockQ4_K> hv(static_cast<size_t>(dkv) * nb256), hgt(static_cast<size_t>(dgate > 0 ? dgate : 1) * nb256);
    fill_rand_q4k(hq, rng, 0.5f); fill_rand_q4k(hk, rng, 0.5f); fill_rand_q4k(hv, rng, 0.5f);
    if (dgate > 0) fill_rand_q4k(hgt, rng, 0.5f);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += float(v); }
        blk.d_f16 = ult::f32_to_f16(0.03f); blk.s_f16 = ult::f32_to_f16(0.03f * s);
    }
    BlockQ4_K *wq, *wk, *wv, *wgt = nullptr; BlockQ8_1* dx;
    uint16_t *oq, *ok_b, *ov, *ogt = nullptr, *rq, *rk, *rv, *rgt = nullptr;
    cudaMalloc(&wq, hq.size() * sizeof(BlockQ4_K)); cudaMalloc(&wk, hk.size() * sizeof(BlockQ4_K));
    cudaMalloc(&wv, hv.size() * sizeof(BlockQ4_K)); cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
    cudaMalloc(&oq, size_t(M) * dq * 2); cudaMalloc(&ok_b, size_t(M) * dkv * 2); cudaMalloc(&ov, size_t(M) * dkv * 2);
    cudaMalloc(&rq, size_t(M) * dq * 2); cudaMalloc(&rk, size_t(M) * dkv * 2); cudaMalloc(&rv, size_t(M) * dkv * 2);
    cudaMemcpy(wq, hq.data(), hq.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(wk, hk.data(), hk.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(wv, hv.data(), hv.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    if (dgate > 0) {
        cudaMalloc(&wgt, hgt.size() * sizeof(BlockQ4_K));
        cudaMalloc(&ogt, size_t(M) * dgate * 2); cudaMalloc(&rgt, size_t(M) * dgate * 2);
        cudaMemcpy(wgt, hgt.data(), hgt.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    }
    bool ok = (ult_prefill_tc_q4k_qkv_gate(dx, wq, wk, wv, wgt, oq, ok_b, ov, ogt, M, dq, dkv, dgate, K, nullptr) == ULT_OK);
    ok = ok && (ult_prefill_tc_q4k(dx, wq, rq, M, dq, K, nullptr) == ULT_OK);
    ok = ok && (ult_prefill_tc_q4k(dx, wk, rk, M, dkv, K, nullptr) == ULT_OK);
    ok = ok && (ult_prefill_tc_q4k(dx, wv, rv, M, dkv, K, nullptr) == ULT_OK);
    if (dgate > 0) ok = ok && (ult_prefill_tc_q4k(dx, wgt, rgt, M, dgate, K, nullptr) == ULT_OK);
    auto eq = [](uint16_t* a, uint16_t* b, size_t n) {
        std::vector<uint16_t> ha(n), hb(n);
        cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost);
        return ha == hb;
    };
    ok = ok && eq(oq, rq, size_t(M) * dq) && eq(ok_b, rk, size_t(M) * dkv) && eq(ov, rv, size_t(M) * dkv);
    if (dgate > 0) ok = ok && eq(ogt, rgt, size_t(M) * dgate);
    cudaFree(wq); cudaFree(wk); cudaFree(wv); cudaFree(dx);
    cudaFree(oq); cudaFree(ok_b); cudaFree(ov); cudaFree(rq); cudaFree(rk); cudaFree(rv);
    if (dgate > 0) { cudaFree(wgt); cudaFree(ogt); cudaFree(rgt); }
    return ok;
}

void run_wave17_prefill_v3_exact_tests(int& pass, int& fail) {
    bool ok = true;
    for (int M : {16, 32, 64, 128, 256}) {
        ok = ok && run_wave17_tc_q4k_case(M, 256, 1024, false);
        ok = ok && run_wave17_tc_q6k_case(M, 256, 1024, false);
        ok = ok && run_wave17_tc_swiglu_case(M, 256, 1024, false);
    }
    ok = ok && run_wave17_tc_q4k_case(65, 193, 512, true);
    ok = ok && run_wave17_tc_q6k_case(65, 193, 512, true);
    ok = ok && run_wave17_tc_swiglu_case(65, 128, 512, true);
    ok = ok && run_wave17_tc_q4k_case(64, 1024, 4608, false);
    ok = ok && run_wave17_tc_q6k_case(128, 2048, 7680, false);
    ok = ok && run_wave17_tc_qkv_gate_case(128, 2048, 512, 16, 2048);
    ok = ok && run_wave17_tc_qkv_gate_case(64, 1024, 512, 0, 1024);
    for (int M : {16, 32, 64, 128, 256}) {
        ok = ok && run_flash_tc_case(8, 4, 64, 512, 0, M, 0, false);
        ok = ok && run_flash_tc_case(8, 4, 128, 512, 0, M, 256, true);
    }
    std::printf("  [wave17 prefill_v3] %s\n", ok ? "ALL 32 CASES PASS (cos>=0.9999 / exact)" : "FAILED");
    check_op(ok, "wave17_prefill_v3_exact", pass, fail);
}

void run_wave18_b1_streaming_exact_tests(int& pass, int& fail) {
    std::mt19937 rng(18019u);
    auto fill_q8 = [&](std::vector<BlockQ8_1>& x) {
        std::uniform_int_distribution<int> i8(-32, 32);
        for (auto& blk : x) {
            float s = 0.0f;
            for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += float(v); }
            blk.d_f16 = ult::f32_to_f16(0.025f);
            blk.s_f16 = ult::f32_to_f16(0.025f * s);
        }
    };
    auto fill_q6k_soa = [&](int M, int K, std::vector<BlockQ6_K>& hq6, std::vector<uint8_t>& soa) {
        const int nb = K / 256;
        hq6.resize(static_cast<size_t>(M) * nb);
        std::uniform_int_distribution<int> bd(0, 255), sd(-12, 12);
        std::uniform_real_distribution<float> fd(0.005f, 0.03f);
        for (auto& blk : hq6) {
            for (int i = 0; i < 128; ++i) blk.ql[i] = static_cast<uint8_t>(bd(rng));
            for (int i = 0; i < 64; ++i)  blk.qh[i] = static_cast<uint8_t>(bd(rng));
            for (int i = 0; i < 16; ++i)  blk.scales[i] = static_cast<int8_t>(sd(rng));
            blk.d = ult::f32_to_f16(fd(rng));
        }
        const size_t stride = ult_quant_q6k_soa_row_stride(K);
        soa.resize(stride * M);
        ult_quant_repack_q6k_to_soa(hq6.data(), soa.data(), M, K);
        return stride;
    };
    auto cpu_q4k_row = [&](const BlockQ4_K* row, const BlockQ8_1* x, int nb) -> float {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            uint8_t sc[8], mn[8];
            cpu_get_scales_mins_k4(row[b].scales, sc, mn);
            const float d = ult::f16_to_f32(row[b].d), dm = ult::f16_to_f32(row[b].dmin);
            for (int c = 0; c < 4; ++c) {
                int32_t d0 = 0, d1 = 0;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t qv = row[b].qs[c * 32 + i];
                    d0 += int32_t(qv & 0x0F) * int32_t(x[b * 8 + 2 * c].qs[i]);
                    d1 += int32_t(qv >> 4)   * int32_t(x[b * 8 + 2 * c + 1].qs[i]);
                }
                acc += d * (float(sc[2 * c]) * ult::f16_to_f32(x[b * 8 + 2 * c].d_f16) * float(d0) +
                            float(sc[2 * c + 1]) * ult::f16_to_f32(x[b * 8 + 2 * c + 1].d_f16) * float(d1)) -
                       dm * (float(mn[2 * c]) * ult::f16_to_f32(x[b * 8 + 2 * c].s_f16) +
                             float(mn[2 * c + 1]) * ult::f16_to_f32(x[b * 8 + 2 * c + 1].s_f16));
            }
        }
        return acc;
    };

    bool ok = true;
    /* 1. Q4_K streaming + sms*8 wave align + header fusion across all LFM2/LFM3 shapes (+ odd M=1025). */
    const std::pair<int, int> q4k_shapes[] = {
        {3072, 1024}, {1024, 1024}, {1024, 4608}, {1025, 4608}, {6144, 2048}, {2048, 7680}, {1025, 7680}
    };
    for (auto [M, K] : q4k_shapes) {
        const int nb = K / 256;
        std::vector<BlockQ4_K> hw(static_cast<size_t>(M) * nb);
        fill_rand_q4k(hw, rng, 0.25f);
        std::vector<BlockQ8_1> hx(K / 32);
        fill_q8(hx);
        BlockQ4_K* dw = nullptr; BlockQ8_1* dx = nullptr; uint16_t* dy = nullptr;
        cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
        cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
        cudaMalloc(&dy, M * 2);
        cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        const bool rc = (ult_quant_gemv_q4k(dw, dx, dy, M, K, nullptr) == ULT_OK);
        std::vector<uint16_t> hg(M);
        cudaMemcpy(hg.data(), dy, M * 2, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
        std::vector<float> fg(M), fc(M);
        for (int r = 0; r < M; ++r) {
            fg[r] = ult::bf16_to_f32(hg[r]);
            fc[r] = cpu_q4k_row(hw.data() + static_cast<size_t>(r) * nb, hx.data(), nb);
        }
        const double cos = cosine_f32(fg, fc);
        if (!rc || cos < 0.999995) {
            std::fprintf(stderr, "  FAIL wave18 q4k %dx%d cos=%.7f\n", M, K, cos);
            ok = false;
        }
    }

    /* 2. Q6_K_SoA persistent streaming ffn_down (1024x4608, 1025x4608, 2048x7680). */
    const std::pair<int, int> q6k_shapes[] = { {1024, 4608}, {1025, 4608}, {2048, 7680} };
    for (auto [M, K] : q6k_shapes) {
        const int nb = K / 256;
        std::vector<BlockQ6_K> hq6; std::vector<uint8_t> soa;
        fill_q6k_soa(M, K, hq6, soa);
        std::vector<BlockQ8_1> hx(K / 32);
        fill_q8(hx);
        uint8_t* dw = nullptr; BlockQ8_1* dx = nullptr; uint16_t* dy = nullptr;
        cudaMalloc(&dw, soa.size()); cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1)); cudaMalloc(&dy, M * 2);
        cudaMemcpy(dw, soa.data(), soa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        const bool rc = (ult_quant_gemv_q6k_soa(dw, dx, dy, M, K, nullptr) == ULT_OK);
        std::vector<uint16_t> hg(M);
        cudaMemcpy(hg.data(), dy, M * 2, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
        std::vector<float> fg(M), fc(M, 0.0f);
        for (int r = 0; r < M; ++r) {
            fg[r] = ult::bf16_to_f32(hg[r]);
            const BlockQ6_K* row = hq6.data() + static_cast<size_t>(r) * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float d = ult::f16_to_f32(row[b].d);
                for (int j = 0; j < 256; ++j) {
                    const int half = j >> 7, rr = j & 127, qg = rr >> 5, l = rr & 31;
                    const int qlb = row[b].ql[half * 64 + (qg & 1) * 32 + l];
                    const int qlv = (qg < 2) ? (qlb & 0x0F) : (qlb >> 4);
                    const int qhv = (row[b].qh[half * 32 + l] >> (qg * 2)) & 0x03;
                    const int q = (qlv | (qhv << 4)) - 32;
                    const int sci = half * 8 + qg * 2 + (l >> 4);
                    const auto& xb = hx[b * 8 + (j >> 5)];
                    acc += d * float(row[b].scales[sci]) * float(q) * ult::f16_to_f32(xb.d_f16) * float(xb.qs[j & 31]);
                }
            }
            fc[r] = acc;
        }
        const double cos = cosine_f32(fg, fc);
        if (!rc || cos < 0.999995) {
            std::fprintf(stderr, "  FAIL wave18 q6k_soa %dx%d cos=%.7f\n", M, K, cos);
            ok = false;
        }
    }

    /* 3. 224-CTA (8 CTAs/SM) streaming LM-head Q6_K_SoA + uint2 scales (8192x1024, 8192x2048). */
    const int lm_ctas = ult_quant_lm_head_ctas();
    if (lm_ctas != 224) {
        std::printf("  [wave18] note lm_head_ctas=%d (non-28-SM GPU)\n", lm_ctas);
    }
    for (int K : {1024, 2048}) {
        constexpr int V = 8192;
        std::vector<BlockQ6_K> hq6; std::vector<uint8_t> soa;
        fill_q6k_soa(V, K, hq6, soa);
        std::vector<BlockQ8_1> hx(K / 32);
        fill_q8(hx);
        uint8_t* dw = nullptr; BlockQ8_1* dx = nullptr; uint16_t* dlog = nullptr; uint16_t* dref = nullptr;
        float* dv = nullptr; int32_t* di = nullptr; int32_t* dout = nullptr;
        cudaMalloc(&dw, soa.size()); cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
        cudaMalloc(&dlog, V * 2); cudaMalloc(&dref, V * 2);
        cudaMalloc(&dv, lm_ctas * 4); cudaMalloc(&di, lm_ctas * 4); cudaMalloc(&dout, 4);
        cudaMemcpy(dw, soa.data(), soa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        const bool rc = (ult_quant_gemv_q6k_soa_argmax_stage1(dw, dx, dlog, dv, di, V, K, nullptr) == ULT_OK) &&
                        (ult_quant_gemv_q6k_soa(dw, dx, dref, V, K, nullptr) == ULT_OK);
        ult::runtime::ops::launch_argmax_stage2(dv, di, dout, nullptr, nullptr, nullptr, nullptr, 0, lm_ctas, nullptr);
        std::vector<uint16_t> hg(V), hr(V); int32_t gpu_tok = -1;
        cudaMemcpy(hg.data(), dlog, V * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), dref, V * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(&gpu_tok, dout, 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(dx); cudaFree(dlog); cudaFree(dref); cudaFree(dv); cudaFree(di); cudaFree(dout);
        int32_t ref_tok = 0; float ref_max = -1e30f;
        for (int r = 0; r < V; ++r) {
            const float v = ult::bf16_to_f32(hr[r]);
            if (v > ref_max) { ref_max = v; ref_tok = r; }
        }
        if (!rc || hg != hr || gpu_tok != ref_tok) {
            std::fprintf(stderr, "  FAIL wave18 lm_head 8192x%d eq=%d tok=%d/%d\n", K, int(hg == hr), gpu_tok, ref_tok);
            ok = false;
        }
    }

    /* 4. Zero-Wave-2-Tail 64-thread SwiGLU K=2048 (LFM3 7680x2048 = 240 CTAs!) + 128t 4608x1024 & 2048x2048. */
    const std::pair<int, int> sw_shapes[] = { {4608, 1024}, {7680, 2048}, {2048, 2048} };
    for (auto [I, K] : sw_shapes) {
        const int nb = K / 256, nq8_i = I / 32;
        std::vector<BlockQ4_K> hg(static_cast<size_t>(I) * nb), hu(static_cast<size_t>(I) * nb);
        fill_rand_q4k(hg, rng, 0.25f); fill_rand_q4k(hu, rng, 0.25f);
        std::vector<BlockQ8_1> hx(K / 32);
        fill_q8(hx);
        BlockQ4_K *dg = nullptr, *du = nullptr; BlockQ8_1 *dx = nullptr, *do_sw = nullptr, *do_ref = nullptr;
        uint16_t *t_g = nullptr, *t_u = nullptr;
        cudaMalloc(&dg, hg.size() * sizeof(BlockQ4_K)); cudaMalloc(&du, hu.size() * sizeof(BlockQ4_K));
        cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
        cudaMalloc(&do_sw, nq8_i * sizeof(BlockQ8_1)); cudaMalloc(&do_ref, nq8_i * sizeof(BlockQ8_1));
        cudaMalloc(&t_g, I * 2); cudaMalloc(&t_u, I * 2);
        cudaMemcpy(dg, hg.data(), hg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(du, hu.data(), hu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_q4k_swiglu_q8_1(dg, du, dx, do_sw, I, K, nullptr);
        ult_quant_gemv_q4k(dg, dx, t_g, I, K, nullptr);
        ult_quant_gemv_q4k(du, dx, t_u, I, K, nullptr);
        ult::runtime::ops::launch_silu_mul_bf16(t_u, t_g, I, nullptr);
        ult_quantize_bf16_to_q8_1(t_u, do_ref, 1, I, nullptr);
        std::vector<BlockQ8_1> h_sw(nq8_i), h_rf(nq8_i);
        cudaMemcpy(h_sw.data(), do_sw, nq8_i * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rf.data(), do_ref, nq8_i * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaFree(dg); cudaFree(du); cudaFree(dx); cudaFree(do_sw); cudaFree(do_ref); cudaFree(t_g); cudaFree(t_u);
        std::vector<float> f_sw, f_rf;
        dequant_q8_1(h_sw, f_sw);
        dequant_q8_1(h_rf, f_rf);
        const double sw_cos = cosine_f32(f_sw, f_rf);
        if (sw_cos < 0.9999) {
            std::fprintf(stderr, "  FAIL wave18 swiglu %dx%d cos=%.7f\n", I, K, sw_cos);
            ok = false;
        }
    }

    std::printf("  [wave18 b1_streaming] lm_ctas=%d %s\n", lm_ctas, ok ? "ALL 15 CASES PASS (Q4K/Q6K/LM exact, SwiGLU cos>=0.9999)" : "FAILED");
    check_op(ok, "wave18_b1_streaming_exact", pass, fail);
}

static __global__ void test_cvt_bf16x2_kernel(const float* in, uint32_t* out_pk, uint16_t* out_sc, int n_pairs) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_pairs) {
        const float lo = in[idx * 2 + 0];
        const float hi = in[idx * 2 + 1];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        out_pk[idx] = ult::ptx::cvt_rn_bf16x2_f32(lo, hi);
        out_sc[idx * 2 + 0] = ult::ptx::cvt_rn_bf16_f32(lo);
        out_sc[idx * 2 + 1] = ult::ptx::cvt_rn_bf16_f32(hi);
#else
        const uint16_t b0 = ult::f32_to_bf16(lo);
        const uint16_t b1 = ult::f32_to_bf16(hi);
        out_pk[idx] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        out_sc[idx * 2 + 0] = b0;
        out_sc[idx * 2 + 1] = b1;
#endif
    }
}

void run_wave19_prefill_v4_exact_tests(int& pass, int& fail) {
    bool ok = true;

    /* 1. cvt_rn_bf16x2_f32 / cvt_rn_bf16_f32 exact bit-parity vs ult::f32_to_bf16 */
    {
        const float inf_p = std::numeric_limits<float>::infinity();
        const float inf_n = -std::numeric_limits<float>::infinity();
        const std::vector<float> vals = {
            0.0f, -0.0f, 1.0f, -1.0f,
            1.5f, -1.5f, 3.14159265f, -2.71828183f,
            1.00390625f, 1.01171875f, /* exact BF16 half-way ties (even vs odd) */
            -1.00390625f, -1.01171875f,
            1e-6f, -1e-6f, 1e-38f, -1e-38f,
            65504.0f, -65504.0f, 1e20f, -1e20f,
            inf_p, inf_n, 42.5f, -0.125f
        };
        const int n_pairs = static_cast<int>(vals.size()) / 2;
        float* d_in = nullptr;
        uint32_t* d_pk = nullptr;
        uint16_t* d_sc = nullptr;
        cudaMalloc(&d_in, vals.size() * sizeof(float));
        cudaMalloc(&d_pk, n_pairs * sizeof(uint32_t));
        cudaMalloc(&d_sc, vals.size() * sizeof(uint16_t));
        cudaMemcpy(d_in, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice);
        test_cvt_bf16x2_kernel<<<1, 32>>>(d_in, d_pk, d_sc, n_pairs);
        std::vector<uint32_t> h_pk(n_pairs);
        std::vector<uint16_t> h_sc(vals.size());
        cudaMemcpy(h_pk.data(), d_pk, n_pairs * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc.data(), d_sc, vals.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaFree(d_in); cudaFree(d_pk); cudaFree(d_sc);
        for (int i = 0; i < n_pairs; ++i) {
            const uint16_t ref_lo = ult::f32_to_bf16(vals[i * 2 + 0]);
            const uint16_t ref_hi = ult::f32_to_bf16(vals[i * 2 + 1]);
            const uint32_t ref_pk = static_cast<uint32_t>(ref_lo) | (static_cast<uint32_t>(ref_hi) << 16);
            if (h_pk[i] != ref_pk || h_sc[i * 2 + 0] != ref_lo || h_sc[i * 2 + 1] != ref_hi) {
                std::fprintf(stderr, "  FAIL wave19 cvt_bf16x2 pair %d got=0x%08x ref=0x%08x\n", i, h_pk[i], ref_pk);
                ok = false;
            }
        }
    }

    /* 2. Q4_K TC (0x4B400000 C-magic + FP16-exact FMA fold) across M=128/512/1024 + unaligned M=77 */
    ok = ok && run_wave17_tc_q4k_case(128, 256, 1024, false);
    ok = ok && run_wave17_tc_q4k_case(512, 256, 1024, false);
    ok = ok && run_wave17_tc_q4k_case(1024, 256, 1024, false);
    ok = ok && run_wave17_tc_q4k_case(77, 193, 512, true);
    ok = ok && run_wave17_tc_q4k_case(128, 1024, 4608, false); /* LFM2 ffn_down */
    ok = ok && run_wave17_tc_q4k_case(512, 2048, 2048, false); /* LFM3 conv_out/o_proj */

    /* 3. Fused QKV+Gate TC exact match vs standalone Q4_K TC */
    ok = ok && run_wave17_tc_qkv_gate_case(128, 2048, 512, 16, 2048);
    ok = ok && run_wave17_tc_qkv_gate_case(512, 1024, 512, 0, 1024);

    /* 4. SwiGLU TC (0x4B400000 + call-free BF16-PTX epilogue) across M=128/512 + unaligned M=77 */
    ok = ok && run_wave17_tc_swiglu_case(128, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(512, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(77, 128, 512, true);

    /* 5. Q6_K_SoA TC (BM=32 3-CTA/SM single-stage sm_a AND BM=64 path) */
    ok = ok && run_wave17_tc_q6k_case(128, 512, 2048, false);  /* tiles64 = 16 -> BM=32 */
    ok = ok && run_wave17_tc_q6k_case(128, 2048, 7680, false); /* tiles64 = 64 -> BM=32 (new <= 72!) */
    ok = ok && run_wave17_tc_q6k_case(512, 512, 2048, false);  /* tiles64 = 64 -> BM=32 (wv Q6K!) */
    ok = ok && run_wave17_tc_q6k_case(512, 1024, 4608, false); /* tiles64 = 128 -> BM=64 */
    ok = ok && run_wave17_tc_q6k_case(77, 193, 512, true);     /* unaligned BM=32 */

    /* 6. FlashAttention TC V4 (HD=64 kBkv=64, HD=128 kBkv=32, causal + SWA=256, base_pos={0,512}) */
    ok = ok && run_flash_tc_case(16, 8, 64, 1024, 0, 32, 0, false);
    ok = ok && run_flash_tc_case(16, 8, 64, 1024, 0, 128, 0, false);
    ok = ok && run_flash_tc_case(16, 8, 64, 1024, 0, 300, 0, false);
    ok = ok && run_flash_tc_case(16, 8, 64, 1024, 512, 512, 0, false);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 128, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 300, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 512, 512, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 512, 512, 0, false);

    std::printf("  [wave19 prefill_v4] %s\n", ok ? "ALL 25 CHECKS PASS (cvt_bf16x2 bit-exact, TC/Flash cos>=0.9999)" : "FAILED");
    check_op(ok, "wave19_prefill_v4_exact", pass, fail);
}

void run_wave20_m16_streaming_swiglu_and_gqa_swizzle_exact_tests(int& pass, int& fail) {
    bool ok = true;
    /* 1. Streaming / L2-aware hoisted-nibble Q4_K M=16 (K=1024, 2048; diff==0 vs B=1!) */
    ok = ok && run_wave13_q4k_m16_case(1024, 1024, 9);
    ok = ok && run_wave13_q4k_m16_case(3072, 1024, 13);
    ok = ok && run_wave13_q4k_m16_case(3072, 1024, 16);
    ok = ok && run_wave13_q4k_m16_case(2048, 2048, 9);
    ok = ok && run_wave13_q4k_m16_case(6144, 2048, 13);
    ok = ok && run_wave13_q4k_m16_case(6144, 2048, 16);

    /* 2. Gate-then-Up hoisted-nibble streaming SwiGLU M=16 (K=1024 I=4608, K=2048 I=7680; diff==0 vs B=1!) */
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 4608, 9, false);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 4608, 14, true);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(1024, 512, 0, 4608, 16, false);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 7680, 9, false);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 7680, 14, true);
    ok = ok && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 7680, 16, true);

    /* 3. M=4 streaming Q4_K, Q6_K_SoA, SwiGLU vs B=1 (diff==0!) */
    {
        std::mt19937 rng(20021u);
        for (int idx = 0; idx < 2; ++idx) {
            const int N = (idx == 0) ? 1024 : 2048;
            const int K = (idx == 0) ? 4608 : 7680;
            const int nb = K / 256, nq8 = K / 32;
            std::vector<BlockQ4_K> hq4(static_cast<size_t>(N) * nb);
            fill_rand_q4k(hq4, rng, 0.4f);
            const size_t q6_stride = ult_quant_q6k_soa_row_stride(K);
            std::vector<uint8_t> hq6(static_cast<size_t>(N) * q6_stride);
            fill_rand_q6k_soa(hq6, N, nb, q6_stride, rng);
            std::vector<BlockQ8_1> hx(static_cast<size_t>(4) * nq8);
            std::uniform_int_distribution<int> i8(-28, 28);
            for (auto& blk : hx) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += float(v); }
                blk.d_f16 = ult::f32_to_f16(0.025f);
                blk.s_f16 = ult::f32_to_f16(0.025f * s);
            }
            BlockQ4_K* dq4 = nullptr; uint8_t* dq6 = nullptr; BlockQ8_1* dx = nullptr;
            uint16_t *dy_m4 = nullptr, *dy_b1 = nullptr;
            cudaMalloc(&dq4, hq4.size() * sizeof(BlockQ4_K));
            cudaMalloc(&dq6, hq6.size());
            cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
            cudaMalloc(&dy_m4, size_t(4) * N * 2);
            cudaMalloc(&dy_b1, size_t(4) * N * 2);
            cudaMemcpy(dq4, hq4.data(), hq4.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
            cudaMemcpy(dq6, hq6.data(), hq6.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

            ult_quant_gemv_q4k_m4(dq4, dx, dy_m4, N, K, 4, nullptr);
            for (int m = 0; m < 4; ++m) ult_quant_gemv_q4k(dq4, dx + m * nq8, dy_b1 + m * N, N, K, nullptr);
            std::vector<uint16_t> h4(size_t(4) * N), h1(size_t(4) * N);
            cudaMemcpy(h4.data(), dy_m4, h4.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy_b1, h1.size() * 2, cudaMemcpyDeviceToHost);
            if (h4 != h1) { std::fprintf(stderr, "  FAIL wave20 q4k_m4 %dx%d\n", N, K); ok = false; }

            ult_quant_gemv_q6k_soa_m4(dq6, dx, dy_m4, N, K, 4, nullptr);
            for (int m = 0; m < 4; ++m) ult_quant_gemv_q6k_soa(dq6, dx + m * nq8, dy_b1 + m * N, N, K, nullptr);
            cudaMemcpy(h4.data(), dy_m4, h4.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy_b1, h1.size() * 2, cudaMemcpyDeviceToHost);
            if (h4 != h1) { std::fprintf(stderr, "  FAIL wave20 q6k_m4 %dx%d\n", N, K); ok = false; }

            cudaFree(dq4); cudaFree(dq6); cudaFree(dx); cudaFree(dy_m4); cudaFree(dy_b1);
        }
        /* M=4 SwiGLU (SmallK=1024 and !SmallK=2048) */
        for (int idx = 0; idx < 2; ++idx) {
            const int I = (idx == 0) ? 1024 : 2048;
            const int K = (idx == 0) ? 1024 : 2048;
            const int nb = K / 256, nq8 = K / 32, nq8_i = I / 32;
            std::vector<BlockQ4_K> hg(static_cast<size_t>(I) * nb), hu(static_cast<size_t>(I) * nb);
            fill_rand_q4k(hg, rng, 0.35f); fill_rand_q4k(hu, rng, 0.35f);
            std::vector<BlockQ8_1> hx(static_cast<size_t>(4) * nq8);
            std::uniform_int_distribution<int> i8(-24, 24);
            for (auto& blk : hx) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += float(v); }
                blk.d_f16 = ult::f32_to_f16(0.02f);
                blk.s_f16 = ult::f32_to_f16(0.02f * s);
            }
            BlockQ4_K *dg = nullptr, *du = nullptr; BlockQ8_1 *dx = nullptr, *do4 = nullptr, *do1 = nullptr;
            cudaMalloc(&dg, hg.size() * sizeof(BlockQ4_K)); cudaMalloc(&du, hu.size() * sizeof(BlockQ4_K));
            cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
            cudaMalloc(&do4, size_t(4) * nq8_i * sizeof(BlockQ8_1));
            cudaMalloc(&do1, size_t(4) * nq8_i * sizeof(BlockQ8_1));
            cudaMemcpy(dg, hg.data(), hg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
            cudaMemcpy(du, hu.data(), hu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
            ult::runtime::ops::launch_q4k_swiglu_q8_1_m4(dg, du, dx, do4, I, K, 4, nullptr);
            for (int m = 0; m < 4; ++m) {
                ult::runtime::ops::launch_q4k_swiglu_q8_1(dg, du, dx + m * nq8, do1 + m * nq8_i, I, K, nullptr);
            }
            cudaDeviceSynchronize();
            std::vector<uint8_t> h4(size_t(4) * nq8_i * sizeof(BlockQ8_1)), h1(h4.size());
            cudaMemcpy(h4.data(), do4, h4.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), do1, h1.size(), cudaMemcpyDeviceToHost);
            if (h4 != h1) { std::fprintf(stderr, "  FAIL wave20 swiglu_m4 %dx%d\n", I, K); ok = false; }
            cudaFree(dg); cudaFree(du); cudaFree(dx); cudaFree(do4); cudaFree(do1);
        }
    }

    /* 4. LM-Head M=16 streaming .cs bit-exact */
    ok = ok && run_wave8_argmax_batch_case(8192, 1024, 16);
    ok = ok && run_wave8_argmax_batch_case(8192, 2048, 16);

    /* 5. GQA Tree Split-KV L2-sharing swizzle + StreamKv (.cs on mz=1, L2 on mz>1) */
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 4, 250, 0, false, false);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8, 64, 16, 4000, 0, false, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 4, 250, 0, true, false);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 4000, 0, true, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 4000, 256, true, true);

    std::printf("  [wave20 m16_streaming_swiglu+gqa_swizzle] %s\n", ok ? "ALL 25 CASES BIT-EXACT (diff=0 vs B=1)" : "FAILED");
    check_op(ok, "wave20_m16_streaming_swiglu_and_gqa_swizzle_exact", pass, fail);
}

void run_wave22_swa_ring_kv_exact_tests(int& pass, int& fail) {
    constexpr int max_ctx  = 4096;
    constexpr int kv_cap   = 2048;
    constexpr int kv_mask  = kv_cap - 1;
    constexpr int swa_win  = 256;
    constexpr int n_q      = 16;
    constexpr int n_kv     = 4;
    constexpr int hd       = 128;
    constexpr int half     = hd / 2;
    constexpr float eps    = 1e-5f;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(hd));

    std::mt19937 rng(22023u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> h_qn(hd, 1.0f), h_kn(hd, 1.0f);
    std::vector<float2> h_rope(static_cast<size_t>(max_ctx) * half);
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            float ang = static_cast<float>(p) * 0.01f / static_cast<float>(i + 1);
            h_rope[static_cast<size_t>(p) * half + i] = make_float2(std::cos(ang), std::sin(ang));
        }
    }
    const size_t flat_elems = static_cast<size_t>(n_kv) * max_ctx * hd;
    const size_t ring_elems = static_cast<size_t>(n_kv) * kv_cap * hd;
    std::vector<uint16_t> h_flat_k(flat_elems, 0), h_flat_v(flat_elems, 0);
    std::vector<uint16_t> h_ring_k(ring_elems, 0), h_ring_v(ring_elems, 0);
    /* Seed history [1700..2047] identically into both flat and ring (wrapping 2048+ later). */
    for (int kv = 0; kv < n_kv; ++kv) {
        for (int t = 1700; t < 2048; ++t) {
            for (int d = 0; d < hd; ++d) {
                uint16_t kv16 = ult::f32_to_f16(dist(rng));
                uint16_t vv16 = ult::f32_to_f16(dist(rng));
                h_flat_k[(size_t(kv) * max_ctx + t) * hd + d] = kv16;
                h_flat_v[(size_t(kv) * max_ctx + t) * hd + d] = vv16;
                h_ring_k[(size_t(kv) * kv_cap + (t & kv_mask)) * hd + d] = kv16;
                h_ring_v[(size_t(kv) * kv_cap + (t & kv_mask)) * hd + d] = vv16;
            }
        }
    }
    float *d_qn = nullptr, *d_kn = nullptr, *d_pa = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    float2* d_rope = nullptr;
    uint16_t *d_fk = nullptr, *d_fv = nullptr, *d_rk = nullptr, *d_rv = nullptr;
    uint16_t *d_qf = nullptr, *d_qr = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
    BlockQ8_1 *d_of = nullptr, *d_or = nullptr;
    int32_t *d_pos = nullptr, *d_nkv_arr = nullptr, *d_cap_arr = nullptr, *d_msk_arr = nullptr;
    uint16_t **d_fkp = nullptr, **d_fvp = nullptr, **d_rkp = nullptr, **d_rvp = nullptr;
    ult::runtime::ops::DeviceTreeMeta* d_tm = nullptr;
    ult::runtime::ops::DeviceCommitMeta* d_cm = nullptr;

    cudaMalloc(&d_qn, hd * 4); cudaMalloc(&d_kn, hd * 4);
    cudaMalloc(&d_rope, h_rope.size() * sizeof(float2));
    cudaMalloc(&d_fk, flat_elems * 2); cudaMalloc(&d_fv, flat_elems * 2);
    cudaMalloc(&d_rk, ring_elems * 2); cudaMalloc(&d_rv, ring_elems * 2);
    cudaMalloc(&d_qf, size_t(128) * n_q * hd * 2); cudaMalloc(&d_qr, size_t(128) * n_q * hd * 2);
    cudaMalloc(&d_k, size_t(128) * n_kv * hd * 2); cudaMalloc(&d_v, size_t(128) * n_kv * hd * 2);
    cudaMalloc(&d_g, size_t(128) * n_q * 2);
    cudaMalloc(&d_of, size_t(128) * n_q * (hd / 32) * sizeof(BlockQ8_1));
    cudaMalloc(&d_or, size_t(128) * n_q * (hd / 32) * sizeof(BlockQ8_1));
    cudaMalloc(&d_pa, size_t(16) * n_q * 28 * hd * 4);
    cudaMalloc(&d_pm, size_t(16) * n_q * 28 * 4);
    cudaMalloc(&d_pl, size_t(16) * n_q * 28 * 4);
    cudaMalloc(&d_pos, 4);
    cudaMalloc(&d_nkv_arr, 4); cudaMalloc(&d_cap_arr, 4); cudaMalloc(&d_msk_arr, 4);
    cudaMalloc(&d_fkp, sizeof(uint16_t*)); cudaMalloc(&d_fvp, sizeof(uint16_t*));
    cudaMalloc(&d_rkp, sizeof(uint16_t*)); cudaMalloc(&d_rvp, sizeof(uint16_t*));
    cudaMalloc(&d_tm, sizeof(ult::runtime::ops::DeviceTreeMeta));
    cudaMalloc(&d_cm, sizeof(ult::runtime::ops::DeviceCommitMeta));

    cudaMemcpy(d_qn, h_qn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kn, h_kn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rope, h_rope.data(), h_rope.size() * sizeof(float2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fk, h_flat_k.data(), flat_elems * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fv, h_flat_v.data(), flat_elems * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rk, h_ring_k.data(), ring_elems * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rv, h_ring_v.data(), ring_elems * 2, cudaMemcpyHostToDevice);
    int32_t h_nkv = n_kv, h_cap = kv_cap, h_msk = kv_mask;
    cudaMemcpy(d_nkv_arr, &h_nkv, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cap_arr, &h_cap, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_msk_arr, &h_msk, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fkp, &d_fk, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fvp, &d_fv, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rkp, &d_rk, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rvp, &d_rv, sizeof(uint16_t*), cudaMemcpyHostToDevice);

    auto eq_q8 = [&](int M) -> bool {
        const size_t nb = size_t(M) * n_q * (hd / 32) * sizeof(BlockQ8_1);
        std::vector<uint8_t> hf(nb), hr(nb);
        cudaMemcpy(hf.data(), d_of, nb, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), d_or, nb, cudaMemcpyDeviceToHost);
        return hf == hr;
    };
    auto fill_qkvg = [&](int M) {
        std::vector<uint16_t> hq(size_t(M) * n_q * hd), hk(size_t(M) * n_kv * hd), hv(hk.size()), hg(size_t(M) * n_q);
        for (auto& x : hq) x = ult::f32_to_bf16(dist(rng));
        for (auto& x : hk) x = ult::f32_to_bf16(dist(rng));
        for (auto& x : hv) x = ult::f32_to_bf16(dist(rng));
        for (auto& x : hg) x = ult::f32_to_bf16(dist(rng));
        cudaMemcpy(d_qf, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qr, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_g, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice);
    };

    bool ok = true;
    /* 1. B=1 decode crossing 2048 wrap (pos = 2040..2055) */
    for (int pos = 2040; pos <= 2055; ++pos) {
        fill_qkvg(1);
        cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rk, d_rv, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr, kv_cap, kv_mask);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(d_qf, d_fk, d_fv, d_pa, d_pm, d_pl, d_g, d_of, d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(d_qr, d_rk, d_rv, d_pa, d_pm, d_pl, d_g, d_or, d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr, kv_cap, kv_mask);
        if (!eq_q8(1)) { std::fprintf(stderr, "  FAIL wave22 B=1 pos=%d\n", pos); ok = false; }
    }
    /* 2. M=4 batch crossing 2046..2049 */
    {
        fill_qkvg(4);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, 2046, max_ctx, n_q, n_kv, hd, eps, 4, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rk, d_rv, 2046, max_ctx, n_q, n_kv, hd, eps, 4, nullptr, kv_cap, kv_mask);
        ult::runtime::ops::launch_gqa_causal_batch_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_of, 2046, max_ctx, n_q, n_kv, hd, swa_win, scale, 4, nullptr);
        ult::runtime::ops::launch_gqa_causal_batch_f16_q8_1(d_qr, d_rk, d_rv, d_g, d_or, 2046, max_ctx, n_q, n_kv, hd, swa_win, scale, 4, nullptr, kv_cap, kv_mask);
        if (!eq_q8(4)) { std::fprintf(stderr, "  FAIL wave22 M=4 cross-wrap\n"); ok = false; }
    }
    /* 3. Flash prefill M=8 & M=128 TC crossing 2000..2127 */
    for (int M : {8, 128}) {
        fill_qkvg(M);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, 2000, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rk, d_rv, 2000, max_ctx, n_q, n_kv, hd, eps, M, nullptr, kv_cap, kv_mask);
        bool r1 = ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_of, 2000, max_ctx, n_q, n_kv, hd, swa_win, scale, M, nullptr);
        bool r2 = ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(d_qr, d_rk, d_rv, d_g, d_or, 2000, max_ctx, n_q, n_kv, hd, swa_win, scale, M, nullptr, kv_cap, kv_mask);
        if (!r1 || !r2 || !eq_q8(M)) { std::fprintf(stderr, "  FAIL wave22 prefill M=%d cross-wrap\n", M); ok = false; }
    }
    /* 4. M=16 tree verify + commit_tree_kv_all crossing 2042..2057 */
    {
        fill_qkvg(16);
        ult::runtime::ops::DeviceTreeMeta tm{};
        tm.base_pos = 2042;
        tm.accept_k = 4;
        for (int m = 0; m < 16; ++m) {
            tm.parent[m] = (m == 0) ? -1 : ((m < 4) ? (m - 1) : ((m % 4 == 0) ? 0 : (m - 1)));
            tm.depth[m]  = (m == 0) ? 0 : (tm.depth[tm.parent[m]] + 1);
            tm.anc_mask[m] = (m == 0) ? 1u : static_cast<uint16_t>(tm.anc_mask[tm.parent[m]] | (1u << m));
            int chain[16] = {}; int clen = 0;
            for (int p = m; p >= 0; p = tm.parent[p]) chain[clen++] = p;
            for (int d = 0; d < clen; ++d) tm.path_slot[m][d] = static_cast<int8_t>(chain[clen - 1 - d]);
        }
        int wp[4] = {0, 4, 5, 6};
        for (int d = 0; d < 4; ++d) tm.win_path[d] = wp[d];
        cudaMemcpy(d_tm, &tm, sizeof(tm), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, d_tm, max_ctx, n_q, n_kv, hd, eps, 16, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rk, d_rv, d_tm, max_ctx, n_q, n_kv, hd, eps, 16, nullptr, kv_cap, kv_mask);
        bool r1 = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_pa, d_pm, d_pl, d_of, d_tm, max_ctx, 28, n_q, n_kv, hd, swa_win, scale, 16, nullptr);
        bool r2 = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(d_qr, d_rk, d_rv, d_g, d_pa, d_pm, d_pl, d_or, d_tm, max_ctx, 28, n_q, n_kv, hd, swa_win, scale, 16, nullptr, kv_cap, kv_mask);
        if (!r1 || !r2 || !eq_q8(16)) { std::fprintf(stderr, "  FAIL wave22 tree M=16 cross-wrap\n"); ok = false; }

        ult::runtime::ops::DeviceCommitMeta cm{};
        cm.base_pos = 2042; cm.accept_k = 4;
        for (int d = 0; d < 4; ++d) cm.win_path[d] = wp[d];
        cudaMemcpy(d_cm, &cm, sizeof(cm), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_commit_tree_kv_all(d_fkp, d_fvp, d_nkv_arr, d_cm, 1, max_ctx, n_kv, hd, nullptr);
        ult::runtime::ops::launch_commit_tree_kv_all(d_rkp, d_rvp, d_nkv_arr, d_cm, 1, max_ctx, n_kv, hd, nullptr, d_cap_arr, d_msk_arr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hfk_out(flat_elems), hrk_out(ring_elems), hfv_out(flat_elems), hrv_out(ring_elems);
        cudaMemcpy(hfk_out.data(), d_fk, flat_elems * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrk_out.data(), d_rk, ring_elems * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfv_out.data(), d_fv, flat_elems * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrv_out.data(), d_rv, ring_elems * 2, cudaMemcpyDeviceToHost);
        for (int kv = 0; kv < n_kv; ++kv) {
            for (int d = 0; d < 4; ++d) {
                int p = 2042 + d;
                for (int i = 0; i < hd; ++i) {
                    if (hfk_out[(size_t(kv) * max_ctx + p) * hd + i] != hrk_out[(size_t(kv) * kv_cap + (p & kv_mask)) * hd + i] ||
                        hfv_out[(size_t(kv) * max_ctx + p) * hd + i] != hrv_out[(size_t(kv) * kv_cap + (p & kv_mask)) * hd + i]) {
                        std::fprintf(stderr, "  FAIL wave22 commit_tree_kv_all kv=%d p=%d i=%d\n", kv, p, i);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }

    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_rope); cudaFree(d_fk); cudaFree(d_fv); cudaFree(d_rk); cudaFree(d_rv);
    cudaFree(d_qf); cudaFree(d_qr); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_of); cudaFree(d_or);
    cudaFree(d_pa); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pos); cudaFree(d_nkv_arr); cudaFree(d_cap_arr);
    cudaFree(d_msk_arr); cudaFree(d_fkp); cudaFree(d_fvp); cudaFree(d_rkp); cudaFree(d_rvp); cudaFree(d_tm); cudaFree(d_cm);

    std::printf("  [wave22 swa_ring_kv] %s\n", ok ? "ALL 20 CROSS-WRAP CHECKS BIT-EXACT (diff=0 vs flat KV)" : "FAILED");
    check_op(ok, "wave22_swa_ring_kv_exact", pass, fail);
}

namespace {
__global__ void test_w23_redux_q8_1_kernel(const float* in, BlockQ8_1* out, int n_warps) {
    const int wid = static_cast<int>(blockIdx.x);
    const int lid = static_cast<int>(threadIdx.x);
    if (wid < n_warps) {
        ult::quant::warp_quantize_q8_1(in[wid * 32 + lid], lid, out + wid);
    }
}
} // namespace

void run_wave23_prefill_v5_exact_tests(int& pass, int& fail) {
    bool ok = true;

    /* 1. redux.sync warp_quantize_q8_1 bit-exactness on edge cases (0, -0, NaN, Inf, mixed signs) */
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float infp = std::numeric_limits<float>::infinity();
        const float infn = -std::numeric_limits<float>::infinity();
        constexpr int kWarps = 4;
        std::vector<float> h_in(kWarps * 32, 0.0f);
        /* warp 0: all 0 / -0 */
        for (int i = 0; i < 32; ++i) h_in[i] = (i & 1) ? -0.0f : 0.0f;
        /* warp 1: mixed signs with NaN/Inf clamped to 0 */
        for (int i = 0; i < 32; ++i) h_in[32 + i] = static_cast<float>(i - 16) * 0.25f;
        h_in[32 + 0] = qnan; h_in[32 + 5] = infp; h_in[32 + 11] = infn;
        /* warp 2: single negative peak */
        h_in[64 + 17] = -7.5f;
        /* warp 3: all identical positives */
        for (int i = 0; i < 32; ++i) h_in[96 + i] = 3.25f;

        float* d_in = nullptr; BlockQ8_1* d_out = nullptr;
        cudaMalloc(&d_in, h_in.size() * sizeof(float));
        cudaMalloc(&d_out, kWarps * sizeof(BlockQ8_1));
        cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice);
        test_w23_redux_q8_1_kernel<<<kWarps, 32>>>(d_in, d_out, kWarps);
        std::vector<BlockQ8_1> h_got(kWarps);
        cudaMemcpy(h_got.data(), d_out, kWarps * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaFree(d_in); cudaFree(d_out);

        for (int w = 0; w < kWarps; ++w) {
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float x = h_in[w * 32 + i];
                vals[i] = std::isfinite(x) ? x : 0.0f;
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qsum = 0;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::rint(vals[i] * inv_d));
                q = std::max(-127, std::min(127, q));
                qsum += q;
                if (static_cast<int>(h_got[w].qs[i]) != q) {
                    std::fprintf(stderr, "  FAIL wave23 redux_q8 w=%d i=%d got=%d ref=%d\n", w, i, (int)h_got[w].qs[i], q);
                    ok = false;
                }
            }
            const uint16_t rd = ult::f32_to_f16(d);
            const uint16_t rs = ult::f32_to_f16(d * static_cast<float>(qsum));
            if (h_got[w].d_f16 != rd || h_got[w].s_f16 != rs) {
                std::fprintf(stderr, "  FAIL wave23 redux_q8 hdr w=%d d=(%04x vs %04x) s=(%04x vs %04x)\n",
                             w, h_got[w].d_f16, rd, h_got[w].s_f16, rs);
                ok = false;
            }
        }
    }

    /* 2. FlashAttn TC<128, 64, 32> zero-padding 3-bit XOR swizzle (3 CTAs/SM) */
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 16, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 32, 0, false);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 64, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 128, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 0, 256, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 512, 512, 256, true);
    ok = ok && run_flash_tc_case(16, 4, 128, 1024, 512, 512, 0, false);

    /* 3. Q6_K_SoA BM=32 (2-stage direct-__ldg) & BM=64 */
    ok = ok && run_wave17_tc_q6k_case(16, 512, 2048, false);
    ok = ok && run_wave17_tc_q6k_case(32, 512, 2048, false);
    ok = ok && run_wave17_tc_q6k_case(64, 512, 2048, false);
    ok = ok && run_wave17_tc_q6k_case(128, 1024, 4608, false);
    ok = ok && run_wave17_tc_q6k_case(128, 2048, 7680, false);
    ok = ok && run_wave17_tc_q6k_case(512, 512, 2048, false);
    ok = ok && run_wave17_tc_q6k_case(512, 1024, 4608, false);

    /* 4. SwiGLU 4-barrier kSwz=4 */
    ok = ok && run_wave17_tc_swiglu_case(32, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(64, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(128, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(512, 256, 1024, false);
    ok = ok && run_wave17_tc_swiglu_case(1024, 256, 1024, false);

    /* 5. Fused Layer-0 embed_lookup_q6k_soa_batch_rmsnorm_q8_1 bit-exact vs separate */
    {
        constexpr int H = 2048, V = 16, M = 12;
        const size_t row_stride = ult_quant_q6k_soa_row_stride(H);
        std::mt19937 rng(23024u);
        std::vector<uint8_t> h_emb(V * row_stride);
        for (auto& b : h_emb) b = static_cast<uint8_t>(rng() & 0xFFu);
        /* keep FP16 d plane finite and small */
        const int nb = H / 256;
        for (int r = 0; r < V; ++r) {
            uint16_t* dp = reinterpret_cast<uint16_t*>(h_emb.data() + r * row_stride + nb * 208);
            for (int b = 0; b < nb; ++b) dp[b] = ult::f32_to_f16(0.02f + 0.01f * static_cast<float>(b % 5));
        }
        std::vector<float> h_w(H);
        for (int i = 0; i < H; ++i) h_w[i] = 0.5f + 0.0005f * static_cast<float>(i % 100);
        std::vector<int32_t> h_toks(M);
        for (int m = 0; m < M; ++m) h_toks[m] = (m * 3 + 1) % V;

        uint8_t* d_emb = nullptr; int32_t* d_toks = nullptr; float* d_w = nullptr;
        uint16_t *d_bf_ref = nullptr, *d_bf_got = nullptr;
        BlockQ8_1 *d_q_ref = nullptr, *d_q_got = nullptr;
        cudaMalloc(&d_emb, h_emb.size()); cudaMalloc(&d_toks, M * 4); cudaMalloc(&d_w, H * 4);
        cudaMalloc(&d_bf_ref, size_t(M) * H * 2); cudaMalloc(&d_bf_got, size_t(M) * H * 2);
        cudaMalloc(&d_q_ref, size_t(M) * (H / 32) * sizeof(BlockQ8_1));
        cudaMalloc(&d_q_got, size_t(M) * (H / 32) * sizeof(BlockQ8_1));
        cudaMemcpy(d_emb, h_emb.data(), h_emb.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_toks, h_toks.data(), M * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), H * 4, cudaMemcpyHostToDevice);

        ult::runtime::ops::launch_embed_lookup_q6k_soa_batch(d_emb, d_toks, d_bf_ref, H, V, row_stride, M, nullptr);
        ult::runtime::ops::launch_rmsnorm_f32w_q8_1_batch(d_bf_ref, d_w, d_q_ref, H, 1e-5f, M, nullptr);
        ult::runtime::ops::launch_embed_lookup_q6k_soa_batch_rmsnorm_q8_1(d_emb, d_toks, d_w, d_bf_got, d_q_got, H, V, row_stride, 1e-5f, M, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> hbf_ref(size_t(M) * H), hbf_got(size_t(M) * H);
        std::vector<uint8_t> hq_ref(size_t(M) * (H / 32) * sizeof(BlockQ8_1)), hq_got(hq_ref.size());
        cudaMemcpy(hbf_ref.data(), d_bf_ref, hbf_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hbf_got.data(), d_bf_got, hbf_got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hq_ref.data(), d_q_ref, hq_ref.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hq_got.data(), d_q_got, hq_got.size(), cudaMemcpyDeviceToHost);
        cudaFree(d_emb); cudaFree(d_toks); cudaFree(d_w);
        cudaFree(d_bf_ref); cudaFree(d_bf_got); cudaFree(d_q_ref); cudaFree(d_q_got);
        if (hbf_ref != hbf_got || hq_ref != hq_got) {
            std::fprintf(stderr, "  FAIL wave23 fused embed+rmsnorm_q8_1_batch bf_eq=%d q8_eq=%d\n",
                         (int)(hbf_ref == hbf_got), (int)(hq_ref == hq_got));
            ok = false;
        }
    }

    std::printf("  [wave23 prefill_v5] %s\n", ok ? "ALL 24 CHECKS PASS (redux.sync/fused L0 bit-exact, TC/Flash cos>=0.9999)" : "FAILED");
    check_op(ok, "wave23_prefill_v5_exact", pass, fail);
}

namespace {
__global__ void test_w24_kv_q8_scale_kernel(const float* amax_in, uint16_t* sc_out, float* inv_out,
                                            const float* vals_in, int8_t* q_out, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n) {
        float inv = 0.0f;
        const uint16_t sc = ult::runtime::ops::kv_q8_quant_scale(amax_in[i], inv);
        sc_out[i] = sc;
        inv_out[i] = inv;
        q_out[i] = ult::runtime::ops::kv_q8_pack_i8(vals_in[i], inv);
    }
}
} // namespace

static bool run_wave24_q8_geom_case(int n_q, int n_kv, int hd, bool use_gate, int swa_win) {
    constexpr int max_ctx = 2200;
    constexpr int kv_cap  = 2048;
    constexpr int kv_mask = kv_cap - 1;
    constexpr int max_m   = 128;
    constexpr int splits  = 28;
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int n_q8_row = (n_q * hd) >> 5;
    std::mt19937 rng(static_cast<uint32_t>(240000 + hd * 19 + n_kv * 7));
    std::uniform_real_distribution<float> fd(-1.1f, 1.1f);

    std::vector<float> h_qn(hd), h_kn(hd);
    for (int i = 0; i < hd; ++i) { h_qn[i] = 0.7f + 0.3f * std::fabs(fd(rng)); h_kn[i] = 0.7f + 0.3f * std::fabs(fd(rng)); }
    std::vector<float2> h_rope(size_t(max_ctx) * (hd / 2));
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < hd / 2; ++i) {
            const float a = static_cast<float>(p) * 0.017f / static_cast<float>(i + 1);
            h_rope[size_t(p) * (hd / 2) + i] = make_float2(std::cos(a), std::sin(a));
        }
    }
    const size_t flat_tok = size_t(n_kv) * max_ctx;
    const size_t ring_tok = size_t(n_kv) * kv_cap;
    const size_t flat_el  = flat_tok * hd;
    const size_t ring_el  = ring_tok * hd;

    float *d_qn = nullptr, *d_kn = nullptr; float2* d_rope = nullptr;
    uint16_t *d_fk = nullptr, *d_fv = nullptr, *d_fks = nullptr, *d_fvs = nullptr;
    int8_t *d_fqk = nullptr, *d_fqv = nullptr, *d_rqk = nullptr, *d_rqv = nullptr;
    uint16_t *d_rks = nullptr, *d_rvs = nullptr;
    uint16_t *d_qf = nullptr, *d_qq = nullptr, *d_qr = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
    BlockQ8_1 *d_of = nullptr, *d_oq = nullptr, *d_or = nullptr;
    float *d_pa = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    int32_t *d_pos = nullptr, *d_nkv_arr = nullptr, *d_cap_arr = nullptr, *d_msk_arr = nullptr;
    uint16_t **d_fksp = nullptr, **d_fvsp = nullptr, **d_rksp = nullptr, **d_rvsp = nullptr;
    int8_t **d_fqkp = nullptr, **d_fqvp = nullptr, **d_rqkp = nullptr, **d_rqvp = nullptr;
    ult::runtime::ops::DeviceTreeMeta* d_tm = nullptr;
    ult::runtime::ops::DeviceCommitMeta* d_cm = nullptr;

    cudaMalloc(&d_qn, hd * 4); cudaMalloc(&d_kn, hd * 4); cudaMalloc(&d_rope, h_rope.size() * sizeof(float2));
    cudaMalloc(&d_fk, flat_el * 2); cudaMalloc(&d_fv, flat_el * 2);
    cudaMalloc(&d_fqk, flat_el); cudaMalloc(&d_fqv, flat_el);
    cudaMalloc(&d_fks, flat_tok * 2); cudaMalloc(&d_fvs, flat_tok * 2);
    cudaMalloc(&d_rqk, ring_el); cudaMalloc(&d_rqv, ring_el);
    cudaMalloc(&d_rks, ring_tok * 2); cudaMalloc(&d_rvs, ring_tok * 2);
    cudaMalloc(&d_qf, size_t(max_m) * n_q * hd * 2);
    cudaMalloc(&d_qq, size_t(max_m) * n_q * hd * 2);
    cudaMalloc(&d_qr, size_t(max_m) * n_q * hd * 2);
    cudaMalloc(&d_k,  size_t(max_m) * n_kv * hd * 2);
    cudaMalloc(&d_v,  size_t(max_m) * n_kv * hd * 2);
    if (use_gate) cudaMalloc(&d_g, size_t(max_m) * n_q * 2);
    cudaMalloc(&d_of, size_t(max_m) * n_q8_row * sizeof(BlockQ8_1));
    cudaMalloc(&d_oq, size_t(max_m) * n_q8_row * sizeof(BlockQ8_1));
    cudaMalloc(&d_or, size_t(max_m) * n_q8_row * sizeof(BlockQ8_1));
    cudaMalloc(&d_pa, size_t(16) * n_q * splits * hd * 4);
    cudaMalloc(&d_pm, size_t(16) * n_q * splits * 4);
    cudaMalloc(&d_pl, size_t(16) * n_q * splits * 4);
    cudaMalloc(&d_pos, 4); cudaMalloc(&d_nkv_arr, 4); cudaMalloc(&d_cap_arr, 4); cudaMalloc(&d_msk_arr, 4);
    cudaMalloc(&d_fqkp, sizeof(int8_t*)); cudaMalloc(&d_fqvp, sizeof(int8_t*));
    cudaMalloc(&d_fksp, sizeof(uint16_t*)); cudaMalloc(&d_fvsp, sizeof(uint16_t*));
    cudaMalloc(&d_rqkp, sizeof(int8_t*)); cudaMalloc(&d_rqvp, sizeof(int8_t*));
    cudaMalloc(&d_rksp, sizeof(uint16_t*)); cudaMalloc(&d_rvsp, sizeof(uint16_t*));
    cudaMalloc(&d_tm, sizeof(ult::runtime::ops::DeviceTreeMeta));
    cudaMalloc(&d_cm, sizeof(ult::runtime::ops::DeviceCommitMeta));

    cudaMemcpy(d_qn, h_qn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kn, h_kn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rope, h_rope.data(), h_rope.size() * sizeof(float2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nkv_arr, &n_kv, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cap_arr, &kv_cap, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_msk_arr, &kv_mask, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fqkp, &d_fqk, sizeof(int8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fqvp, &d_fqv, sizeof(int8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fksp, &d_fks, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fvsp, &d_fvs, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rqkp, &d_rqk, sizeof(int8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rqvp, &d_rqv, sizeof(int8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rksp, &d_rks, sizeof(uint16_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rvsp, &d_rvs, sizeof(uint16_t*), cudaMemcpyHostToDevice);

    /* Seed prefix [0..2041] identically in F16, flat Q8_0, and ring Q8_0 */
    std::vector<uint16_t> h_fk(flat_el), h_fv(flat_el);
    std::vector<int8_t>   h_fqk(flat_el), h_fqv(flat_el), h_rqk(ring_el), h_rqv(ring_el);
    std::vector<uint16_t> h_fks(flat_tok), h_fvs(flat_tok), h_rks(ring_tok), h_rvs(ring_tok);
    for (int kv = 0; kv < n_kv; ++kv) {
        for (int p = 0; p < 2042; ++p) {
            float kam = 0.0f, vam = 0.0f;
            std::vector<float> kv_f(hd), vv_f(hd);
            for (int i = 0; i < hd; ++i) {
                kv_f[i] = fd(rng); vv_f[i] = fd(rng);
                kam = std::max(kam, std::fabs(kv_f[i]));
                vam = std::max(vam, std::fabs(vv_f[i]));
                h_fk[(size_t(kv) * max_ctx + p) * hd + i] = ult::f32_to_f16(kv_f[i]);
                h_fv[(size_t(kv) * max_ctx + p) * hd + i] = ult::f32_to_f16(vv_f[i]);
            }
            const uint16_t ks_h = ult::f32_to_f16(std::max(kam / 127.0f, 6.103515625e-5f) * 1.004f);
            const uint16_t vs_h = ult::f32_to_f16(std::max(vam / 127.0f, 6.103515625e-5f) * 1.004f);
            const float ksc = ult::f16_to_f32(ks_h), vsc = ult::f16_to_f32(vs_h);
            const size_t ft = size_t(kv) * max_ctx + p;
            const size_t rt = size_t(kv) * kv_cap + (p & kv_mask);
            h_fks[ft] = ks_h; h_fvs[ft] = vs_h; h_rks[rt] = ks_h; h_rvs[rt] = vs_h;
            for (int i = 0; i < hd; ++i) {
                int8_t kq = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::rint(kv_f[i] / ksc)))));
                int8_t vq = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::rint(vv_f[i] / vsc)))));
                h_fqk[ft * hd + i] = kq; h_fqv[ft * hd + i] = vq;
                h_rqk[rt * hd + i] = kq; h_rqv[rt * hd + i] = vq;
            }
        }
    }
    cudaMemcpy(d_fk, h_fk.data(), flat_el * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fv, h_fv.data(), flat_el * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fqk, h_fqk.data(), flat_el, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fqv, h_fqv.data(), flat_el, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fks, h_fks.data(), flat_tok * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fvs, h_fvs.data(), flat_tok * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rqk, h_rqk.data(), ring_el, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rqv, h_rqv.data(), ring_el, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rks, h_rks.data(), ring_tok * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rvs, h_rvs.data(), ring_tok * 2, cudaMemcpyHostToDevice);

    auto fill_qkvg = [&](int M) {
        std::vector<uint16_t> hq(size_t(M) * n_q * hd), hk(size_t(M) * n_kv * hd), hv(size_t(M) * n_kv * hd), hg(size_t(M) * n_q);
        for (auto& x : hq) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hk) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hv) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hg) x = ult::f32_to_bf16(fd(rng));
        cudaMemcpy(d_qf, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qr, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        if (use_gate) cudaMemcpy(d_g, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice);
    };

    auto cmp_outputs = [&](int M, double min_cos, const char* tag) -> bool {
        const size_t nb = size_t(M) * n_q8_row;
        std::vector<BlockQ8_1> hf(nb), hq(nb), hr(nb);
        cudaMemcpy(hf.data(), d_of, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaMemcpy(hq.data(), d_oq, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), d_or, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        const bool ring_exact = (std::memcmp(hq.data(), hr.data(), nb * sizeof(BlockQ8_1)) == 0);
        std::vector<float> vf, vq;
        dequant_q8_1(hf, vf); dequant_q8_1(hq, vq);
        const double cv = cosine_f32(vf, vq);
        if (!ring_exact || cv < min_cos) {
            std::fprintf(stderr, "  FAIL wave24 %s hd=%d M=%d ring_exact=%d cos=%.6f\n", tag, hd, M, (int)ring_exact, cv);
            return false;
        }
        return true;
    };

    bool ok = true;
    /* 1. B=1 decode crossing 2048 wrap (pos=2042..2053) */
    for (int pos = 2042; pos <= 2053; ++pos) {
        fill_qkvg(1);
        cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_q8(d_qq, d_k, d_v, d_qn, d_kn, d_rope, d_fqk, d_fqv, d_fks, d_fvs, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_q8(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rqk, d_rqv, d_rks, d_rvs, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr, kv_cap, kv_mask);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(d_qf, d_fk, d_fv, d_pa, d_pm, d_pl, d_g, d_of, d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr);
        ult::runtime::ops::launch_gqa_splitk_q8_q8_1(d_qq, d_fqk, d_fqv, d_fks, d_fvs, d_pa, d_pm, d_pl, d_g, d_oq, d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr);
        ult::runtime::ops::launch_gqa_splitk_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_pa, d_pm, d_pl, d_g, d_or, d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr, kv_cap, kv_mask);
        ok = ok && cmp_outputs(1, 0.999, "B1");
    }
    /* 2. M=4 batch crossing wrap (pos=2046..2049) */
    {
        fill_qkvg(4);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, 2046, max_ctx, n_q, n_kv, hd, eps, 4, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(d_qq, d_k, d_v, d_qn, d_kn, d_rope, d_fqk, d_fqv, d_fks, d_fvs, 2046, max_ctx, n_q, n_kv, hd, eps, 4, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rqk, d_rqv, d_rks, d_rvs, 2046, max_ctx, n_q, n_kv, hd, eps, 4, nullptr, kv_cap, kv_mask);
        ult::runtime::ops::launch_gqa_causal_batch_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_of, 2046, max_ctx, n_q, n_kv, hd, swa_win, scale, 4, nullptr);
        ult::runtime::ops::launch_gqa_causal_batch_q8_q8_1(d_qq, d_fqk, d_fqv, d_fks, d_fvs, d_g, d_oq, 2046, max_ctx, n_q, n_kv, hd, swa_win, scale, 4, nullptr);
        ult::runtime::ops::launch_gqa_causal_batch_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_g, d_or, 2046, max_ctx, n_q, n_kv, hd, swa_win, scale, 4, nullptr, kv_cap, kv_mask);
        ok = ok && cmp_outputs(4, 0.999, "M4_batch");
    }
    /* 3. Flash prefill M=8 (scalar) & M=128 (TC) crossing 2000..2127 */
    for (int M : {8, 128}) {
        fill_qkvg(M);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, 2000, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(d_qq, d_k, d_v, d_qn, d_kn, d_rope, d_fqk, d_fqv, d_fks, d_fvs, 2000, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rqk, d_rqv, d_rks, d_rvs, 2000, max_ctx, n_q, n_kv, hd, eps, M, nullptr, kv_cap, kv_mask);
        bool r0 = ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_of, 2000, max_ctx, n_q, n_kv, hd, swa_win, scale, M, nullptr);
        bool r1 = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(d_qq, d_fqk, d_fqv, d_fks, d_fvs, d_g, d_oq, 2000, max_ctx, n_q, n_kv, hd, swa_win, scale, M, nullptr);
        bool r2 = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_g, d_or, 2000, max_ctx, n_q, n_kv, hd, swa_win, scale, M, nullptr, kv_cap, kv_mask);
        ok = ok && r0 && r1 && r2 && cmp_outputs(M, 0.999, "flash_prefill");
    }
    /* 4. M=16 Tree Split-KV + commit_tree_kv_all_q8 (payloads + scales) crossing wrap */
    {
        fill_qkvg(16);
        ult::runtime::ops::DeviceTreeMeta tm{};
        tm.base_pos = 2042; tm.accept_k = 4;
        for (int m = 0; m < 16; ++m) {
            tm.parent[m] = (m == 0) ? -1 : ((m < 4) ? (m - 1) : ((m % 4 == 0) ? 0 : (m - 1)));
            tm.depth[m]  = (m == 0) ? 0 : (tm.depth[tm.parent[m]] + 1);
            tm.anc_mask[m] = (m == 0) ? 1u : static_cast<uint16_t>(tm.anc_mask[tm.parent[m]] | (1u << m));
            int chain[16] = {}; int clen = 0;
            for (int p = m; p >= 0; p = tm.parent[p]) chain[clen++] = p;
            for (int d = 0; d < clen; ++d) tm.path_slot[m][d] = static_cast<int8_t>(chain[clen - 1 - d]);
        }
        int wp[4] = {0, 4, 5, 6};
        for (int d = 0; d < 4; ++d) tm.win_path[d] = wp[d];
        cudaMemcpy(d_tm, &tm, sizeof(tm), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv(d_qf, d_k, d_v, d_qn, d_kn, d_rope, d_fk, d_fv, d_tm, max_ctx, n_q, n_kv, hd, eps, 16, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv_q8(d_qq, d_k, d_v, d_qn, d_kn, d_rope, d_fqk, d_fqv, d_fks, d_fvs, d_tm, max_ctx, n_q, n_kv, hd, eps, 16, nullptr);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv_q8(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rqk, d_rqv, d_rks, d_rvs, d_tm, max_ctx, n_q, n_kv, hd, eps, 16, nullptr, kv_cap, kv_mask);
        bool r0 = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(d_qf, d_fk, d_fv, d_g, d_pa, d_pm, d_pl, d_of, d_tm, max_ctx, splits, n_q, n_kv, hd, swa_win, scale, 16, nullptr);
        bool r1 = ult::runtime::ops::launch_gqa_tree_splitk_q8_q8_1(d_qq, d_fqk, d_fqv, d_fks, d_fvs, d_g, d_pa, d_pm, d_pl, d_oq, d_tm, max_ctx, splits, n_q, n_kv, hd, swa_win, scale, 16, nullptr);
        bool r2 = ult::runtime::ops::launch_gqa_tree_splitk_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_g, d_pa, d_pm, d_pl, d_or, d_tm, max_ctx, splits, n_q, n_kv, hd, swa_win, scale, 16, nullptr, kv_cap, kv_mask);
        ok = ok && r0 && r1 && r2 && cmp_outputs(16, 0.999, "tree_splitk_m16");

        /* Bit-exact check: single-CTA tree fallback == Split-KV tree on Q8_0 */
        bool r3 = ult::runtime::ops::launch_gqa_tree_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_g, d_of, d_tm, max_ctx, n_q, n_kv, hd, swa_win, scale, 16, nullptr, kv_cap, kv_mask);
        if (r3) {
            const size_t nb = size_t(16) * n_q8_row;
            std::vector<BlockQ8_1> hs(nb), hr(nb);
            cudaMemcpy(hs.data(), d_of, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
            cudaMemcpy(hr.data(), d_or, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
            if (std::memcmp(hs.data(), hr.data(), nb * sizeof(BlockQ8_1)) != 0) {
                std::fprintf(stderr, "  FAIL wave24 tree_single vs tree_splitk hd=%d\n", hd);
                ok = false;
            }
        } else { ok = false; }

        /* Verify commit_tree_kv_all_q8 compacts BOTH payloads and scales bit-exactly across wrap */
        ult::runtime::ops::DeviceCommitMeta cm{};
        cm.base_pos = 2042; cm.accept_k = 4;
        for (int d = 0; d < 4; ++d) cm.win_path[d] = wp[d];
        cudaMemcpy(d_cm, &cm, sizeof(cm), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_commit_tree_kv_all_q8(d_fqkp, d_fqvp, d_fksp, d_fvsp, d_nkv_arr, d_cm, 1, max_ctx, n_kv, hd, nullptr);
        ult::runtime::ops::launch_commit_tree_kv_all_q8(d_rqkp, d_rqvp, d_rksp, d_rvsp, d_nkv_arr, d_cm, 1, max_ctx, n_kv, hd, nullptr, d_cap_arr, d_msk_arr);
        cudaDeviceSynchronize();
        std::vector<int8_t> hfqk_o(flat_el), hrqk_o(ring_el), hfqv_o(flat_el), hrqv_o(ring_el);
        std::vector<uint16_t> hfks_o(flat_tok), hrks_o(ring_tok), hfvs_o(flat_tok), hrvs_o(ring_tok);
        cudaMemcpy(hfqk_o.data(), d_fqk, flat_el, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrqk_o.data(), d_rqk, ring_el, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfqv_o.data(), d_fqv, flat_el, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrqv_o.data(), d_rqv, ring_el, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfks_o.data(), d_fks, flat_tok * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrks_o.data(), d_rks, ring_tok * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfvs_o.data(), d_fvs, flat_tok * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrvs_o.data(), d_rvs, ring_tok * 2, cudaMemcpyDeviceToHost);
        for (int kv = 0; kv < n_kv; ++kv) {
            for (int d = 0; d < 4; ++d) {
                const int p = 2042 + d;
                const size_t ft = size_t(kv) * max_ctx + p;
                const size_t rt = size_t(kv) * kv_cap + (p & kv_mask);
                if (hfks_o[ft] != hrks_o[rt] || hfvs_o[ft] != hrvs_o[rt]) {
                    std::fprintf(stderr, "  FAIL wave24 commit scale kv=%d p=%d\n", kv, p);
                    ok = false;
                }
                for (int i = 0; i < hd; ++i) {
                    if (hfqk_o[ft * hd + i] != hrqk_o[rt * hd + i] || hfqv_o[ft * hd + i] != hrqv_o[rt * hd + i]) {
                        std::fprintf(stderr, "  FAIL wave24 commit payload kv=%d p=%d i=%d\n", kv, p, i);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }

    /* 5. Linear-chain B=1 vs Tree M=16 Q8_0 bit-exact check at pos=2042..2045 (no wrap conflict) */
    {
        std::vector<uint16_t> hq(4 * n_q * hd), hk(4 * n_kv * hd), hv(4 * n_kv * hd), hg(4 * n_q);
        for (auto& x : hq) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hk) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hv) x = ult::f32_to_bf16(fd(rng));
        for (auto& x : hg) x = ult::f32_to_bf16(fd(rng));
        cudaMemcpy(d_qq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qr, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        if (use_gate) cudaMemcpy(d_g, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice);
        ult::runtime::ops::DeviceTreeMeta tm{};
        tm.base_pos = 2042; tm.accept_k = 4;
        for (int m = 0; m < 4; ++m) {
            tm.parent[m] = static_cast<int8_t>(m - 1);
            tm.depth[m]  = static_cast<int8_t>(m);
            tm.anc_mask[m] = static_cast<uint16_t>((1u << (m + 1)) - 1u);
            for (int d = 0; d <= m; ++d) tm.path_slot[m][d] = static_cast<int8_t>(d);
        }
        cudaMemcpy(d_tm, &tm, sizeof(tm), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_tree_kv_q8(d_qr, d_k, d_v, d_qn, d_kn, d_rope, d_rqk, d_rqv, d_rks, d_rvs, d_tm, max_ctx, n_q, n_kv, hd, eps, 4, nullptr, kv_cap, kv_mask);
        ult::runtime::ops::launch_gqa_tree_splitk_q8_q8_1(d_qr, d_rqk, d_rqv, d_rks, d_rvs, d_g, d_pa, d_pm, d_pl, d_or, d_tm, max_ctx, splits, n_q, n_kv, hd, swa_win, scale, 4, nullptr, kv_cap, kv_mask);
        for (int m = 0; m < 4; ++m) {
            const int p = 2042 + m;
            cudaMemcpy(d_pos, &p, 4, cudaMemcpyHostToDevice);
            ult::runtime::ops::launch_qk_norm_rope_lut_kv_q8(
                d_qq + size_t(m) * n_q * hd, d_k + size_t(m) * n_kv * hd, d_v + size_t(m) * n_kv * hd,
                d_qn, d_kn, d_rope, d_fqk, d_fqv, d_fks, d_fvs, d_pos, max_ctx, n_q, n_kv, hd, eps, nullptr);
            ult::runtime::ops::launch_gqa_splitk_q8_q8_1(
                d_qq + size_t(m) * n_q * hd, d_fqk, d_fqv, d_fks, d_fvs, d_pa, d_pm, d_pl,
                d_g ? (d_g + size_t(m) * n_q) : nullptr, d_oq + size_t(m) * n_q8_row,
                d_pos, max_ctx, n_q, n_kv, hd, swa_win, scale, nullptr);
        }
        cudaDeviceSynchronize();
        const size_t nb = size_t(4) * n_q8_row;
        std::vector<BlockQ8_1> hb(nb), ht(nb);
        cudaMemcpy(hb.data(), d_oq, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaMemcpy(ht.data(), d_or, nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        if (std::memcmp(hb.data(), ht.data(), nb * sizeof(BlockQ8_1)) != 0) {
            std::fprintf(stderr, "  FAIL wave24 B1 vs tree_m4_chain q8_0 exact hd=%d\n", hd);
            ok = false;
        }
    }

    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_rope);
    cudaFree(d_fk); cudaFree(d_fv); cudaFree(d_fqk); cudaFree(d_fqv); cudaFree(d_fks); cudaFree(d_fvs);
    cudaFree(d_rqk); cudaFree(d_rqv); cudaFree(d_rks); cudaFree(d_rvs);
    cudaFree(d_qf); cudaFree(d_qq); cudaFree(d_qr); cudaFree(d_k); cudaFree(d_v); if (d_g) cudaFree(d_g);
    cudaFree(d_of); cudaFree(d_oq); cudaFree(d_or);
    cudaFree(d_pa); cudaFree(d_pm); cudaFree(d_pl);
    cudaFree(d_pos); cudaFree(d_nkv_arr); cudaFree(d_cap_arr); cudaFree(d_msk_arr);
    cudaFree(d_fqkp); cudaFree(d_fqvp); cudaFree(d_fksp); cudaFree(d_fvsp);
    cudaFree(d_rqkp); cudaFree(d_rqvp); cudaFree(d_rksp); cudaFree(d_rvsp);
    cudaFree(d_tm); cudaFree(d_cm);
    return ok;
}

void run_wave24_q8_kv_exact_tests(int& pass, int& fail) {
    bool ok = true;
    /* 1. Scale floor / zero / negative-zero / clipping safety */
    {
        const std::vector<float> h_amax = {0.0f, -0.0f, 1e-9f, 6.103515625e-5f * 127.0f, 127.0f, 500.0f};
        const std::vector<float> h_vals = {0.0f, -0.0f, 1e-9f, 6.103515625e-5f * 127.0f, -127.0f, 500.0f};
        const int n = static_cast<int>(h_amax.size());
        float *d_a = nullptr, *d_inv = nullptr, *d_v = nullptr; uint16_t* d_sc = nullptr; int8_t* d_q = nullptr;
        cudaMalloc(&d_a, n * 4); cudaMalloc(&d_inv, n * 4); cudaMalloc(&d_v, n * 4);
        cudaMalloc(&d_sc, n * 2); cudaMalloc(&d_q, n);
        cudaMemcpy(d_a, h_amax.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_vals.data(), n * 4, cudaMemcpyHostToDevice);
        test_w24_kv_q8_scale_kernel<<<1, 32>>>(d_a, d_sc, d_inv, d_v, d_q, n);
        std::vector<uint16_t> h_sc(n); std::vector<float> h_inv(n); std::vector<int8_t> h_q(n);
        cudaMemcpy(h_sc.data(), d_sc, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_inv.data(), d_inv, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_q.data(), d_q, n, cudaMemcpyDeviceToHost);
        cudaFree(d_a); cudaFree(d_inv); cudaFree(d_v); cudaFree(d_sc); cudaFree(d_q);
        if (h_sc[0] != 0u || h_inv[0] != 0.0f || h_q[0] != 0 ||
            h_sc[1] != 0u || h_inv[1] != 0.0f || h_q[1] != 0 ||
            h_sc[2] != 0x0400u || h_inv[2] <= 0.0f ||
            h_sc[3] != 0x0400u || h_q[3] != 127 ||
            h_q[4] != -127 || h_q[5] != 127 ||
            ult::f16_to_f32(h_sc[5]) * 127.0f < 500.0f) {
            std::fprintf(stderr, "  FAIL wave24 kv_q8_quant_scale edge cases\n");
            ok = false;
        }
    }
    /* 2. LFM2 geometry (n_q=16, n_kv=8, hd=64, no gate, SWA=256 ring) */
    ok = ok && run_wave24_q8_geom_case(16, 8, 64, false, 256);
    /* 3. LFM3 geometry (n_q=16, n_kv=4, hd=128, gated, SWA=256 ring) */
    ok = ok && run_wave24_q8_geom_case(16, 4, 128, true, 256);
    std::printf("  [wave24 q8_0_kv] %s\n", ok ? "ALL CHECKS PASS (floor/zero/no-clip, ring==flat diff=0, B1==tree diff=0, commit payload+scale diff=0, cos>=0.999)" : "FAILED");
    check_op(ok, "wave24_q8_kv_exact", pass, fail);
}

/* =========================================================================
 * Wave 25: Q8_0 KV V2 (Zero-I2F DP4A + 0x4B400000 Magic + 0x6400 FP16 Magic)
 * ========================================================================= */
__global__ void test_w25_unpack_f4_scaled_kernel(
    const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales,
    float*          __restrict__ out_f32,
    int                          n_scales
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 64 * n_scales; /* 64 uint32_t = all 256 int8_t values */
    if (idx >= total) return;
    const int s_idx = idx >> 6;
    const int p_idx = idx & 63;
    const float4 v = ult::runtime::ops::kv_q8_unpack_f4_scaled(packed[p_idx], scales[s_idx]);
    float* dst = out_f32 + static_cast<size_t>(idx) * 4u;
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

__global__ void test_w25_unpack_h2x4_kernel(
    const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales,
    uint16_t*       __restrict__ out_h16,
    int                          n_scales
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 32 * n_scales; /* 32 uint2 = all 256 int8_t values */
    if (idx >= total) return;
    const int s_idx = idx >> 5;
    const int p_idx = idx & 31;
    const uint4 h4 = ult::runtime::ops::kv_q8_unpack_h2x4(
        packed[p_idx * 2], packed[p_idx * 2 + 1], scales[s_idx]);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out_h16 + static_cast<size_t>(idx) * 8u);
    dst[0] = h4.x; dst[1] = h4.y; dst[2] = h4.z; dst[3] = h4.w;
}

__global__ void test_w25_magic_i32_and_dp4a_kernel(
    const int32_t* __restrict__ i32_in,
    float*         __restrict__ f32_out,
    int                         n_i32,
    const int32_t* __restrict__ a_i8,
    const int32_t* __restrict__ b_i8,
    int32_t*       __restrict__ dot_out,
    int                         n_dot
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_i32) {
        f32_out[i] = ult::runtime::ops::kv_q8_i32_dot_to_f32(i32_in[i]);
    }
    if (i < n_dot) {
        dot_out[i] = ult::runtime::ops::kv_q8_dp4a_s32(a_i8[i], b_i8[i], 0);
    }
}

void run_wave25_q8_dp4a_exact_tests(int& pass, int& fail) {
    bool ok = true;
    /* All 256 signed int8_t values packed as 64 uint32_t */
    std::vector<uint32_t> h_packed(64);
    for (int i = 0; i < 64; ++i) {
        uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i * 4 + 0 - 128)));
        uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i * 4 + 1 - 128)));
        uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i * 4 + 2 - 128)));
        uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i * 4 + 3 - 128)));
        h_packed[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    const std::vector<uint16_t> h_scales = {
        0x0000u, /* 0.0 */
        0x0400u, /* 2^-14 min normal FP16 */
        0x1400u, /* 2^-10 */
        0x2200u, /* ~0.0117 */
        0x3400u, /* 0.25 */
        0x3C00u, /* 1.0 */
        0x4380u, /* 3.75 */
        0x5FD0u, /* 500.0 (127 * 500 = 63500 < 65504) */
    };
    const int n_scales = static_cast<int>(h_scales.size());
    uint32_t* d_packed = nullptr; uint16_t* d_scales = nullptr;
    float* d_f32 = nullptr; uint16_t* d_h16 = nullptr;
    cudaMalloc(&d_packed, h_packed.size() * 4);
    cudaMalloc(&d_scales, h_scales.size() * 2);
    cudaMalloc(&d_f32, size_t(256) * n_scales * 4);
    cudaMalloc(&d_h16, size_t(256) * n_scales * 2);
    cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * 2, cudaMemcpyHostToDevice);
    test_w25_unpack_f4_scaled_kernel<<<(64 * n_scales + 127) / 128, 128>>>(d_packed, d_scales, d_f32, n_scales);
    test_w25_unpack_h2x4_kernel<<<(32 * n_scales + 127) / 128, 128>>>(d_packed, d_scales, d_h16, n_scales);
    cudaDeviceSynchronize();
    std::vector<float> h_f32(size_t(256) * n_scales);
    std::vector<uint16_t> h_h16(size_t(256) * n_scales);
    cudaMemcpy(h_f32.data(), d_f32, h_f32.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_h16.data(), d_h16, h_h16.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_packed); cudaFree(d_scales); cudaFree(d_f32); cudaFree(d_h16);

    int f32_bad = 0, h16_bad = 0;
    for (int s = 0; s < n_scales; ++s) {
        const float sc = ult::f16_to_f32(h_scales[s]);
        for (int b = -128; b <= 127; ++b) {
            const size_t idx = static_cast<size_t>(s) * 256u + static_cast<size_t>(b + 128);
            const float ref_f = static_cast<float>(b) * sc;
            if (h_f32[idx] != ref_f) ++f32_bad;
            const uint16_t ref_h = ult::f32_to_f16(ref_f);
            if (h_h16[idx] != ref_h) ++h16_bad;
        }
    }
    if (f32_bad != 0 || h16_bad != 0) {
        std::fprintf(stderr, "  FAIL wave25 magic unpack f32_bad=%d h16_bad=%d\n", f32_bad, h16_bad);
        ok = false;
    }

    /* Magic 0x4B400000 int32 -> f32 extremes + dp4a.s32.s32 spot checks */
    const std::vector<int32_t> h_i32 = {
        0, 1, -1, 127, -127, -128, 16384, -16384,
        2064512, -2064512, 2080768, -2080768, 4194303, -4194304
    };
    const std::vector<int32_t> h_a = {
        static_cast<int32_t>(0x7F7F7F7Fu),
        static_cast<int32_t>(0x80808080u),
        static_cast<int32_t>(0xFF01FE02u),
        static_cast<int32_t>(0x7F807F80u),
    };
    const std::vector<int32_t> h_b = {
        static_cast<int32_t>(0x7F7F7F7Fu),
        static_cast<int32_t>(0x7F7F7F7Fu),
        static_cast<int32_t>(0x03FD04FCu),
        static_cast<int32_t>(0x807F807Fu),
    };
    const int n_i32 = static_cast<int>(h_i32.size());
    const int n_dot = static_cast<int>(h_a.size());
    int32_t *d_i32 = nullptr, *d_a = nullptr, *d_b = nullptr, *d_dot = nullptr;
    float* d_f32_out = nullptr;
    cudaMalloc(&d_i32, n_i32 * 4); cudaMalloc(&d_f32_out, n_i32 * 4);
    cudaMalloc(&d_a, n_dot * 4); cudaMalloc(&d_b, n_dot * 4); cudaMalloc(&d_dot, n_dot * 4);
    cudaMemcpy(d_i32, h_i32.data(), n_i32 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), n_dot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), n_dot * 4, cudaMemcpyHostToDevice);
    test_w25_magic_i32_and_dp4a_kernel<<<1, 32>>>(d_i32, d_f32_out, n_i32, d_a, d_b, d_dot, n_dot);
    cudaDeviceSynchronize();
    std::vector<float> h_f32_out(n_i32); std::vector<int32_t> h_dot_out(n_dot);
    cudaMemcpy(h_f32_out.data(), d_f32_out, n_i32 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dot_out.data(), d_dot, n_dot * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_i32); cudaFree(d_f32_out); cudaFree(d_a); cudaFree(d_b); cudaFree(d_dot);

    int i32_bad = 0, dp4a_bad = 0;
    for (int i = 0; i < n_i32; ++i) {
        if (h_f32_out[i] != static_cast<float>(h_i32[i])) ++i32_bad;
    }
    for (int i = 0; i < n_dot; ++i) {
        int32_t ref = 0;
        for (int k = 0; k < 4; ++k) {
            const int32_t av = static_cast<int8_t>((static_cast<uint32_t>(h_a[i]) >> (k * 8)) & 0xFFu);
            const int32_t bv = static_cast<int8_t>((static_cast<uint32_t>(h_b[i]) >> (k * 8)) & 0xFFu);
            ref += av * bv;
        }
        if (h_dot_out[i] != ref) ++dp4a_bad;
    }
    if (i32_bad != 0 || dp4a_bad != 0) {
        std::fprintf(stderr, "  FAIL wave25 i32_bad=%d dp4a_bad=%d\n", i32_bad, dp4a_bad);
        ok = false;
    }
    std::printf("  [wave25 q8_dp4a] %s (f32_bad=%d h16_bad=%d i32_bad=%d dp4a_bad=%d)\n",
                ok ? "ALL CHECKS PASS" : "FAILED", f32_bad, h16_bad, i32_bad, dp4a_bad);
    check_op(ok, "wave25_q8_dp4a_exact", pass, fail);
}

/* =========================================================================
 * Wave 26 (Revised): Prefill V6 (BM=128 Q4_K 128x128 / SwiGLU / QKV+Gate
 *                    + Q6_K_SoA ql/qh-Reuse + Packed sm_sc4)
 * ========================================================================= */
void run_wave26_prefill_v6_exact_tests(int& pass, int& fail) {
    bool ok = true;
    /* 1. Q4_K 128x128 TC (hit K>=2048 & tiles>=112, edge M/N, aligned & unaligned A) */
    const struct { int M, N, K; bool ua; } q4_cases[] = {
        { 1024, 2048, 2048, false },
        {  513, 4097, 2048, true  },
        {  255, 2049,  512, false },
        {  129, 2048,  512, true  },
    };
    for (const auto& c : q4_cases) {
        if (!run_wave17_tc_q4k_case(c.M, c.N, c.K, c.ua)) {
            std::fprintf(stderr, "  FAIL wave26 q4k M=%d N=%d K=%d ua=%d\n", c.M, c.N, c.K, int(c.ua));
            ok = false;
        }
    }
    /* 2. Q6_K_SoA TC (BM=32/64, ql/qh reuse + packed sm_sc4, edge M/N, unaligned A) */
    const struct { int M, N, K; bool ua; } q6_cases[] = {
        {  32,  256,  512, false },
        {  64,  512, 1024, true  },
        { 256, 1024, 1024, false },
        { 255, 1921,  512, true  },
        { 129, 2048,  512, false },
    };
    for (const auto& c : q6_cases) {
        if (!run_wave17_tc_q6k_case(c.M, c.N, c.K, c.ua)) {
            std::fprintf(stderr, "  FAIL wave26 q6k_soa M=%d N=%d K=%d ua=%d\n", c.M, c.N, c.K, int(c.ua));
            ok = false;
        }
    }
    /* 3. Fused Q4_K SwiGLU 128x128 (tiles>=112, aligned, unaligned A, edge M) */
    const struct { int M, I, K; bool ua; } sw_cases[] = {
        { 512, 4096, 1024, false },
        { 513, 4096,  512, true  },
        { 255, 2048,  512, true  },
        { 129, 2048,  768, false },
    };
    for (const auto& c : sw_cases) {
        if (!run_wave17_tc_swiglu_case(c.M, c.I, c.K, c.ua)) {
            std::fprintf(stderr, "  FAIL wave26 swiglu M=%d I=%d K=%d ua=%d\n", c.M, c.I, c.K, int(c.ua));
            ok = false;
        }
    }
    /* 4. Fused Q4_K QKV+Gate BM=128 (exact match vs standalone q4k) */
    const struct { int M, dq, dkv, dg, K; } qkv_cases[] = {
        { 256, 2048, 512, 16, 1024 },
        { 255, 2048, 512, 16,  512 },
        { 129, 2048, 512,  0,  768 },
    };
    for (const auto& c : qkv_cases) {
        if (!run_wave17_tc_qkv_gate_case(c.M, c.dq, c.dkv, c.dg, c.K)) {
            std::fprintf(stderr, "  FAIL wave26 qkvg M=%d dq=%d dkv=%d dg=%d K=%d\n", c.M, c.dq, c.dkv, c.dg, c.K);
            ok = false;
        }
    }
    std::printf("  [wave26 prefill_v6] %s\n", ok ? "ALL 16 BM=128/REUSE CASES PASS (cos>=0.9999 / qkvg exact)" : "FAILED");
    check_op(ok, "wave26_prefill_v6_exact", pass, fail);
}

/* =========================================================================
 * Wave 27: 2-Warp-Group (512t) Shared-KV Tree Attention, Half-Warp REDUX,
 *          Q4_K TC-B Magic Conversions, & Persistent TC-B Argmax Exactness
 * ========================================================================= */
__global__ void test_w27_halfwarp_redux_and_magic_kernel(
    const int32_t* __restrict__ in_s32,
    const float*   __restrict__ in_f32,
    int32_t*       __restrict__ out_sum,
    float*         __restrict__ out_max,
    const int32_t* __restrict__ m_i32,
    float*         __restrict__ out_mi,
    int                         n_mi,
    float*         __restrict__ out_u6
) {
    const int lane = threadIdx.x & 31;
    out_sum[lane] = ult::runtime::ops::kv_q8_subwarp16_reduce_sum_s32(in_s32[lane]);
    out_max[lane] = ult::runtime::ops::kv_q8_subwarp16_max_abs(in_f32[lane]);
    for (int i = lane; i < n_mi; i += 32) {
        out_mi[i] = ult::quant::tcb::i32_to_f32_magic(m_i32[i]);
    }
    for (int u = lane; u < 64; u += 32) {
        out_u6[u] = ult::quant::tcb::u6_to_f32_magic(static_cast<uint32_t>(u));
    }
}

static bool run_wave27_wg2_q8_tree_vs_b1_case(int n_q, int n_kv, int hd, int M, int base_pos, int swa_window, bool use_gate) {
    const int max_splits = 28;
    const int kv_cap = (swa_window > 0) ? 2048 : (base_pos + M + 64);
    const int kv_mask = (swa_window > 0) ? (kv_cap - 1) : 0;
    const int max_ctx = base_pos + M + 64;
    const int n_q8_head = hd >> 5;
    const int n_q8_row = n_q * n_q8_head;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(271000 + hd * 13 + M * 17 + base_pos * 7 + swa_window));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::uniform_int_distribution<int> iq(-64, 64);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.parent[0] = -1; meta.depth[0] = 0; meta.anc_mask[0] = 1u; meta.path_slot[0][0] = 0;
    for (int m = 1; m < M; ++m) {
        const int p = (m <= 3) ? 0 : (m - 1);
        meta.parent[m] = static_cast<int8_t>(p);
        meta.depth[m]  = static_cast<int8_t>(meta.depth[p] + 1);
        meta.anc_mask[m] = static_cast<uint16_t>(meta.anc_mask[p] | (1u << m));
        for (int d = 0; d < meta.depth[m]; ++d) meta.path_slot[m][d] = meta.path_slot[p][d];
        meta.path_slot[m][meta.depth[m]] = static_cast<int8_t>(m);
    }

    const size_t q_sz = static_cast<size_t>(M) * n_q * hd;
    const size_t kv_tok = static_cast<size_t>(n_kv) * kv_cap;
    const size_t kv_sz = kv_tok * hd;
    const size_t g_sz = static_cast<size_t>(M) * n_q;
    std::vector<uint16_t> hq(q_sz), hks(kv_tok), hvs(kv_tok), hg(g_sz);
    std::vector<int8_t> hk(kv_sz), hv(kv_sz);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = static_cast<int8_t>(iq(rng));
    for (auto& v : hv) v = static_cast<int8_t>(iq(rng));
    for (auto& v : hks) v = ult::f32_to_f16(0.015625f);
    for (auto& v : hvs) v = ult::f32_to_f16(0.015625f);
    for (auto& v : hg) v = ult::f32_to_bf16(fd(rng));

    uint16_t *dq = nullptr, *dks = nullptr, *dvs = nullptr, *dg = nullptr;
    int8_t *dk = nullptr, *dv = nullptr;
    float *dacc = nullptr, *dm_buf = nullptr, *dl_buf = nullptr;
    float *dacc1 = nullptr, *dm1 = nullptr, *dl1 = nullptr;
    BlockQ8_1 *dout_tree = nullptr, *dout_ref = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dmeta = nullptr;
    int32_t* dpos = nullptr;
    const size_t out_n = static_cast<size_t>(M) * n_q8_row;
    const size_t p_n = static_cast<size_t>(M) * n_q * max_splits;
    cudaMalloc(&dq, q_sz * 2); cudaMalloc(&dk, kv_sz); cudaMalloc(&dv, kv_sz);
    cudaMalloc(&dks, kv_tok * 2); cudaMalloc(&dvs, kv_tok * 2);
    if (use_gate) cudaMalloc(&dg, g_sz * 2);
    cudaMalloc(&dacc, p_n * hd * 4); cudaMalloc(&dm_buf, p_n * 4); cudaMalloc(&dl_buf, p_n * 4);
    cudaMalloc(&dacc1, static_cast<size_t>(n_q) * max_splits * hd * 4);
    cudaMalloc(&dm1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dl1, static_cast<size_t>(n_q) * max_splits * 4);
    cudaMalloc(&dout_tree, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dout_ref, out_n * sizeof(BlockQ8_1));
    cudaMalloc(&dmeta, sizeof(meta));
    cudaMalloc(&dpos, 4);
    cudaMemcpy(dq, hq.data(), q_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), kv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), kv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dks, hks.data(), kv_tok * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, hvs.data(), kv_tok * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, hg.data(), g_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dmeta, &meta, sizeof(meta), cudaMemcpyHostToDevice);

    const bool ok_launch = ult::runtime::ops::launch_gqa_tree_splitk_q8_q8_1(
        dq, dk, dv, dks, dvs, use_gate ? dg : nullptr, dacc, dm_buf, dl_buf, dout_tree,
        dmeta, max_ctx, max_splits, n_q, n_kv, hd, swa_window, scale, M, nullptr, kv_cap, kv_mask);

    std::vector<int8_t> hk_tmp = hk, hv_tmp = hv;
    std::vector<uint16_t> hks_tmp = hks, hvs_tmp = hvs;
    for (int m = 0; m < M; ++m) {
        const int dep = static_cast<int>(meta.depth[m]);
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int d = 0; d <= dep; ++d) {
                const int sp = base_pos + static_cast<int>(meta.path_slot[m][d]);
                const int dp = base_pos + d;
                const int sr = kv_mask ? (sp & kv_mask) : sp;
                const int dr = kv_mask ? (dp & kv_mask) : dp;
                const size_t tb = static_cast<size_t>(kvh) * kv_cap;
                hks_tmp[tb + dr] = hks[tb + sr];
                hvs_tmp[tb + dr] = hvs[tb + sr];
                std::memcpy(&hk_tmp[(tb + dr) * hd], &hk[(tb + sr) * hd], static_cast<size_t>(hd));
                std::memcpy(&hv_tmp[(tb + dr) * hd], &hv[(tb + sr) * hd], static_cast<size_t>(hd));
            }
        }
        cudaMemcpy(dk, hk_tmp.data(), kv_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv_tmp.data(), kv_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dks, hks_tmp.data(), kv_tok * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvs, hvs_tmp.data(), kv_tok * 2, cudaMemcpyHostToDevice);
        const int32_t pos_m = base_pos + dep;
        cudaMemcpy(dpos, &pos_m, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_gqa_splitk_q8_q8_1(
            dq + static_cast<size_t>(m) * n_q * hd, dk, dv, dks, dvs,
            dacc1, dm1, dl1,
            use_gate ? (dg + static_cast<size_t>(m) * n_q) : nullptr,
            dout_ref + static_cast<size_t>(m) * n_q8_row,
            dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr, kv_cap, kv_mask);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> htree(out_n), href(out_n);
    cudaMemcpy(htree.data(), dout_tree, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(href.data(), dout_ref, out_n * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::memcmp(&htree[i], &href[i], sizeof(BlockQ8_1)) != 0) ++diff;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); if (dg) cudaFree(dg);
    cudaFree(dacc); cudaFree(dm_buf); cudaFree(dl_buf);
    cudaFree(dacc1); cudaFree(dm1); cudaFree(dl1);
    cudaFree(dout_tree); cudaFree(dout_ref); cudaFree(dmeta); cudaFree(dpos);
    if (!ok_launch || err != cudaSuccess || diff != 0) {
        std::fprintf(stderr, "  FAIL wave27 wg2_q8 hd=%d M=%d base=%d swa=%d diff=%d/%zu\n", hd, M, base_pos, swa_window, diff, out_n);
    }
    return ok_launch && err == cudaSuccess && diff == 0;
}

void run_wave27_decode_pulse_v4_exact_tests(int& pass, int& fail) {
    /* 1. Half-warp REDUX + Q4_K TC-B magic conversions (0-ULP bit-exact) */
    bool ok_redux = true;
    {
        std::vector<int32_t> h_s32(32), h_sum(32);
        std::vector<float> h_f32(32), h_max(32), h_u6(64);
        for (int i = 0; i < 32; ++i) {
            h_s32[i] = (i < 16) ? (i * 3 - 20) : (1000 + i * 7);
            h_f32[i] = (i < 16) ? (-0.5f * (i + 1)) : (10.0f + static_cast<float>(i));
        }
        const std::vector<int32_t> h_mi = {
            0, 1, -1, 15, -15, 128, -128, 61440, -61440, 4194303, -4194304
        };
        const int n_mi = static_cast<int>(h_mi.size());
        std::vector<float> h_mi_out(n_mi);
        int32_t *d_s32 = nullptr, *d_sum = nullptr, *d_mi = nullptr;
        float *d_f32 = nullptr, *d_max = nullptr, *d_mi_out = nullptr, *d_u6 = nullptr;
        cudaMalloc(&d_s32, 32 * 4); cudaMalloc(&d_sum, 32 * 4);
        cudaMalloc(&d_f32, 32 * 4); cudaMalloc(&d_max, 32 * 4);
        cudaMalloc(&d_mi, n_mi * 4); cudaMalloc(&d_mi_out, n_mi * 4);
        cudaMalloc(&d_u6, 64 * 4);
        cudaMemcpy(d_s32, h_s32.data(), 32 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_f32, h_f32.data(), 32 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mi, h_mi.data(), n_mi * 4, cudaMemcpyHostToDevice);
        test_w27_halfwarp_redux_and_magic_kernel<<<1, 32>>>(d_s32, d_f32, d_sum, d_max, d_mi, d_mi_out, n_mi, d_u6);
        cudaDeviceSynchronize();
        cudaMemcpy(h_sum.data(), d_sum, 32 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_max.data(), d_max, 32 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mi_out.data(), d_mi_out, n_mi * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_u6.data(), d_u6, 64 * 4, cudaMemcpyDeviceToHost);
        cudaFree(d_s32); cudaFree(d_sum); cudaFree(d_f32); cudaFree(d_max);
        cudaFree(d_mi); cudaFree(d_mi_out); cudaFree(d_u6);
        int32_t exp_s0 = 0, exp_s1 = 0;
        float exp_m0 = 0.0f, exp_m1 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            exp_s0 += h_s32[i]; exp_m0 = std::fmax(exp_m0, std::fabs(h_f32[i]));
            exp_s1 += h_s32[16 + i]; exp_m1 = std::fmax(exp_m1, std::fabs(h_f32[16 + i]));
        }
        for (int i = 0; i < 16; ++i) {
            if (h_sum[i] != exp_s0 || h_sum[16 + i] != exp_s1) ok_redux = false;
            if (h_max[i] != exp_m0 || h_max[16 + i] != exp_m1) ok_redux = false;
        }
        for (int i = 0; i < n_mi; ++i) {
            if (h_mi_out[i] != static_cast<float>(h_mi[i])) ok_redux = false;
        }
        for (int u = 0; u < 64; ++u) {
            if (h_u6[u] != static_cast<float>(u)) ok_redux = false;
        }
    }
    check_op(ok_redux, "wave27_subwarp16_and_magic_exact", pass, fail);

    /* 2. 2-Warp-Group (512t) cp.async.cg.16 Shared-KV Tree Attention bit-exact (F16 + Q8_0) */
    bool ok_wg2 = true;
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 8, 64, 9,  502,  0, false, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 8, 64, 13, 502,  0, false, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 8, 64, 16, 1005, 0, false, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 4, 128, 5,  251, 256, true, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 4, 128, 8,  266, 256, true, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 4, 128, 13, 255, 256, true, true);
    ok_wg2 = ok_wg2 && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 1005, 0,  true, true);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 8, 64,  9, 1005, 0,   false);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 8, 64, 16, 1005, 0,   false);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 5,  251, 256, true);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 8,  266, 256, true);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 16, 1005, 0,  true);
    ok_wg2 = ok_wg2 && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 16, 2042, 256, true);
    check_op(ok_wg2, "wave27_wg2_tree_f16_q8_bit_exact", pass, fail);

    /* 3. Persistent TC-B Q6_K_SoA argmax_batch M=5..16 exact parity vs B=1 */
    bool ok_tcb = true;
    const int tcb_ks[] = {256, 512, 1024, 1536, 2048};
    const int tcb_ms[] = {5, 8, 9, 13, 16};
    for (int K : tcb_ks) {
        for (int M : tcb_ms) {
            if (!run_wave8_argmax_batch_case((K <= 1024) ? 4099 : 8192, K, M)) {
                ok_tcb = false;
            }
        }
    }
    check_op(ok_tcb, "wave27_q4k_magic_and_argmax_m5_m16_exact", pass, fail);
}

/* =========================================================================
 * Wave 28 (v0.2.29): Prefill V7 — Q6_K_SoA 128x128, FlashAttn TC V7
 *                    (Q-in-regs + kBkv=64 + Q8_0 cp.async ping-pong),
 *                    and Vectorized 128t QK-Norm + RoPE + KV Batch
 * ========================================================================= */
static bool run_wave28_flash_q8_case(int n_q, int n_kv, int hd, int max_ctx, int base_pos, int M,
                                     int swa, bool use_gate, int kv_cap) {
    const int ring_mask = (kv_cap > 0) ? (kv_cap - 1) : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    std::mt19937 rng(static_cast<uint32_t>(280000 + n_q * 97 + n_kv * 31 + hd * 13 + base_pos * 7 + M * 5 + swa));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<uint16_t> q_bf16(static_cast<size_t>(M) * n_q * hd);
    std::vector<float> q_f32(q_bf16.size());
    for (size_t i = 0; i < q_bf16.size(); ++i) {
        q_bf16[i] = ult::f32_to_bf16(dist(rng));
        q_f32[i] = ult::bf16_to_f32(q_bf16[i]);
    }
    const size_t kv_tok = static_cast<size_t>(n_kv) * stride_kv;
    const size_t kv_el  = kv_tok * hd;
    std::vector<int8_t> k_q8(kv_el, 0), v_q8(kv_el, 0);
    std::vector<uint16_t> k_sc(kv_tok, 0), v_sc(kv_tok, 0);
    std::vector<float> k_f32(kv_el, 0.0f), v_f32(kv_el, 0.0f);
    const int t_fill_lo = (kv_cap > 0 && base_pos + M > kv_cap) ? (base_pos + M - kv_cap) : 0;
    for (int h = 0; h < n_kv; ++h) {
        for (int t = t_fill_lo; t < base_pos + M; ++t) {
            const int slot = ring_mask ? (t & ring_mask) : t;
            const size_t tok = static_cast<size_t>(h) * stride_kv + slot;
            float km = 0.0f, vm = 0.0f;
            std::vector<float> kt(hd), vt(hd);
            for (int d = 0; d < hd; ++d) {
                kt[d] = dist(rng);
                vt[d] = dist(rng);
                km = std::fmax(km, std::fabs(kt[d]));
                vm = std::fmax(vm, std::fabs(vt[d]));
            }
            const uint16_t ks = ult::f32_to_f16(km / 127.0f);
            const uint16_t vs = ult::f32_to_f16(vm / 127.0f);
            const float ksf = ult::f16_to_f32(ks);
            const float vsf = ult::f16_to_f32(vs);
            k_sc[tok] = ks; v_sc[tok] = vs;
            for (int d = 0; d < hd; ++d) {
                const int8_t kq = (ksf > 0.0f) ? static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(kt[d] / ksf))))) : 0;
                const int8_t vq = (vsf > 0.0f) ? static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(vt[d] / vsf))))) : 0;
                k_q8[tok * hd + d] = kq;
                v_q8[tok * hd + d] = vq;
                k_f32[tok * hd + d] = static_cast<float>(kq) * ksf;
                v_f32[tok * hd + d] = static_cast<float>(vq) * vsf;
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
                const int slot = ring_mask ? (t & ring_mask) : t;
                const float* kp = k_f32.data() + (static_cast<size_t>(kvh) * stride_kv + slot) * hd;
                double s = 0.0;
                for (int d = 0; d < hd; ++d) s += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                s *= static_cast<double>(scale);
                scores[static_cast<size_t>(t - t_lo)] = s;
                if (s > mx) mx = s;
            }
            double denom = 0.0;
            for (double& s : scores) { s = std::exp(s - mx); denom += s; }
            const double inv = (denom > 0.0) ? (1.0 / denom) * gate_f32[static_cast<size_t>(m) * n_q + qh] : 0.0;
            float* op = ref.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
            for (int t = t_lo; t < seq_len; ++t) {
                const int slot = ring_mask ? (t & ring_mask) : t;
                const float* vp = v_f32.data() + (static_cast<size_t>(kvh) * stride_kv + slot) * hd;
                const double w = scores[static_cast<size_t>(t - t_lo)] * inv;
                for (int d = 0; d < hd; ++d) op[d] += static_cast<float>(w * static_cast<double>(vp[d]));
            }
        }
    }

    const int n_q8_row = (n_q * hd) >> 5;
    uint16_t *dq = nullptr, *dks = nullptr, *dvs = nullptr, *dg = nullptr;
    int8_t *dk = nullptr, *dv = nullptr;
    BlockQ8_1* do_q8 = nullptr;
    cudaMalloc(&dq, q_bf16.size() * 2);
    cudaMalloc(&dk, k_q8.size()); cudaMalloc(&dv, v_q8.size());
    cudaMalloc(&dks, k_sc.size() * 2); cudaMalloc(&dvs, v_sc.size() * 2);
    if (use_gate) cudaMalloc(&dg, gate_bf16.size() * 2);
    cudaMalloc(&do_q8, static_cast<size_t>(M) * n_q8_row * sizeof(BlockQ8_1));
    cudaMemcpy(dq, q_bf16.data(), q_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k_q8.data(), k_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v_q8.data(), v_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dks, k_sc.data(), k_sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, v_sc.data(), v_sc.size() * 2, cudaMemcpyHostToDevice);
    if (use_gate) cudaMemcpy(dg, gate_bf16.data(), gate_bf16.size() * 2, cudaMemcpyHostToDevice);

    const bool ok_l = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(
        dq, dk, dv, dks, dvs, dg, do_q8, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr, kv_cap, ring_mask);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> h_out(static_cast<size_t>(M) * n_q8_row);
    cudaMemcpy(h_out.data(), do_q8, h_out.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs);
    if (dg) cudaFree(dg);
    cudaFree(do_q8);

    std::vector<float> got(ref.size(), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n_q8_row; ++b) {
            const BlockQ8_1& blk = h_out[static_cast<size_t>(m) * n_q8_row + b];
            const float d = ult::f16_to_f32(blk.d_f16);
            for (int i = 0; i < 32; ++i) {
                got[static_cast<size_t>(m) * n_q * hd + b * 32 + i] = static_cast<float>(blk.qs[i]) * d;
            }
        }
    }
    const double cosv = cosine_f32(ref, got);
    const bool ok = ok_l && err == cudaSuccess && cosv >= 0.999;
    if (!ok) {
        std::fprintf(stderr, "  FAIL wave28 flash_q8 nq=%d nkv=%d hd=%d base=%d M=%d swa=%d cap=%d gate=%d cos=%.6f\n",
                     n_q, n_kv, hd, base_pos, M, swa, kv_cap, int(use_gate), cosv);
    }
    return ok;
}

static bool run_wave28_qk_norm_rope_q8_vec_case(int hd, int n_q, int n_kv, int M, bool ring) {
    const int max_ctx = ring ? 300 : 128;
    const int kv_cap  = ring ? 128 : 0;
    const int kv_mask = ring ? (kv_cap - 1) : 0;
    const int stride_kv = ring ? kv_cap : max_ctx;
    const int base_pos = ring ? 110 : 13;
    const int half = hd >> 1;
    std::mt19937 rng(static_cast<uint32_t>(281000 + hd * 29 + n_q * 7 + M * 3 + int(ring)));
    std::uniform_real_distribution<float> fd(-1.2f, 1.2f);
    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd);
    std::vector<uint16_t> hk(static_cast<size_t>(M) * n_kv * hd);
    std::vector<uint16_t> hv(static_cast<size_t>(M) * n_kv * hd);
    std::vector<float> hqn(hd), hkn(hd);
    std::vector<float2> hrope(static_cast<size_t>(max_ctx) * half);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hqn) v = 0.5f + std::fabs(fd(rng));
    for (auto& v : hkn) v = 0.5f + std::fabs(fd(rng));
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(p) * 0.03f / static_cast<float>(i + 1);
            hrope[static_cast<size_t>(p) * half + i] = make_float2(std::cos(ang), std::sin(ang));
        }
    }

    const size_t kv_tok = static_cast<size_t>(n_kv) * stride_kv;
    const size_t kv_el  = kv_tok * hd;
    uint16_t *dq0 = nullptr, *dq1 = nullptr, *dk = nullptr, *dv = nullptr;
    uint16_t *kc0 = nullptr, *vc0 = nullptr, *ks0 = nullptr, *vs0 = nullptr;
    int8_t *kq0 = nullptr, *vq0 = nullptr;
    float *dqn = nullptr, *dkn = nullptr;
    float2 *drope = nullptr;
    cudaMalloc(&dq0, hq.size() * 2); cudaMalloc(&dq1, hq.size() * 2);
    cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&kc0, kv_el * 2); cudaMalloc(&vc0, kv_el * 2);
    cudaMalloc(&kq0, kv_el); cudaMalloc(&vq0, kv_el);
    cudaMalloc(&ks0, kv_tok * 2); cudaMalloc(&vs0, kv_tok * 2);
    cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4);
    cudaMalloc(&drope, hrope.size() * sizeof(float2));
    cudaMemset(kc0, 0, kv_el * 2); cudaMemset(vc0, 0, kv_el * 2);
    cudaMemset(kq0, 0, kv_el); cudaMemset(vq0, 0, kv_el);
    cudaMemset(ks0, 0, kv_tok * 2); cudaMemset(vs0, 0, kv_tok * 2);
    cudaMemcpy(dq0, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq1, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, hkn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drope, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice);

    const float eps = 1e-5f;
    ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(
        dq0, dk, dv, dqn, dkn, drope, kc0, vc0, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr, kv_cap, kv_mask);
    ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(
        dq1, dk, dv, dqn, dkn, drope, kq0, vq0, ks0, vs0, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr, kv_cap, kv_mask);
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<uint16_t> hq0_o(hq.size()), hq1_o(hq.size()), hkc(kv_el), hvc(kv_el), hks(kv_tok), hvs(kv_tok);
    std::vector<int8_t> hkq(kv_el), hvq(kv_el);
    cudaMemcpy(hq0_o.data(), dq0, hq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hq1_o.data(), dq1, hq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hkc.data(), kc0, kv_el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hvc.data(), vc0, kv_el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hkq.data(), kq0, kv_el, cudaMemcpyDeviceToHost);
    cudaMemcpy(hvq.data(), vq0, kv_el, cudaMemcpyDeviceToHost);
    cudaMemcpy(hks.data(), ks0, kv_tok * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hvs.data(), vs0, kv_tok * 2, cudaMemcpyDeviceToHost);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
    cudaFree(kc0); cudaFree(vc0); cudaFree(kq0); cudaFree(vq0);
    cudaFree(ks0); cudaFree(vs0); cudaFree(dqn); cudaFree(dkn); cudaFree(drope);

    std::vector<float> ref_q(hq.size()), got_q0(hq.size()), got_q1(hq.size());
    std::vector<float> ref_k(static_cast<size_t>(M) * n_kv * hd), ref_v(ref_k.size());
    std::vector<float> got_kf(ref_k.size()), got_vf(ref_k.size());
    std::vector<float> got_kq(ref_k.size()), got_vq(ref_k.size());
    for (int m = 0; m < M; ++m) {
        const int pos = base_pos + m;
        const int slot = kv_mask ? (pos & kv_mask) : pos;
        for (int h = 0; h < n_q; ++h) {
            const size_t base = (static_cast<size_t>(m) * n_q + h) * hd;
            double sq = 0.0;
            for (int d = 0; d < hd; ++d) {
                const float v = ult::bf16_to_f32(hq[base + d]);
                sq += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hd) + eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = ult::bf16_to_f32(hq[base + i]) * inv * hqn[i];
                const float x1 = ult::bf16_to_f32(hq[base + i + half]) * inv * hqn[i + half];
                const float2 cs = hrope[static_cast<size_t>(pos) * half + i];
                ref_q[base + i]        = x0 * cs.x - x1 * cs.y;
                ref_q[base + i + half] = x0 * cs.y + x1 * cs.x;
                got_q0[base + i]        = ult::bf16_to_f32(hq0_o[base + i]);
                got_q0[base + i + half] = ult::bf16_to_f32(hq0_o[base + i + half]);
                got_q1[base + i]        = ult::bf16_to_f32(hq1_o[base + i]);
                got_q1[base + i + half] = ult::bf16_to_f32(hq1_o[base + i + half]);
            }
        }
        for (int h = 0; h < n_kv; ++h) {
            const size_t sbase = (static_cast<size_t>(m) * n_kv + h) * hd;
            const size_t tok = static_cast<size_t>(h) * stride_kv + slot;
            double sq = 0.0;
            for (int d = 0; d < hd; ++d) {
                const float v = ult::bf16_to_f32(hk[sbase + d]);
                sq += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hd) + eps);
            const float ks = ult::f16_to_f32(hks[tok]);
            const float vs = ult::f16_to_f32(hvs[tok]);
            for (int i = 0; i < half; ++i) {
                const float x0 = ult::bf16_to_f32(hk[sbase + i]) * inv * hkn[i];
                const float x1 = ult::bf16_to_f32(hk[sbase + i + half]) * inv * hkn[i + half];
                const float2 cs = hrope[static_cast<size_t>(pos) * half + i];
                ref_k[sbase + i]        = x0 * cs.x - x1 * cs.y;
                ref_k[sbase + i + half] = x0 * cs.y + x1 * cs.x;
                ref_v[sbase + i]        = ult::bf16_to_f32(hv[sbase + i]);
                ref_v[sbase + i + half] = ult::bf16_to_f32(hv[sbase + i + half]);
                got_kf[sbase + i]        = ult::f16_to_f32(hkc[tok * hd + i]);
                got_kf[sbase + i + half] = ult::f16_to_f32(hkc[tok * hd + i + half]);
                got_vf[sbase + i]        = ult::f16_to_f32(hvc[tok * hd + i]);
                got_vf[sbase + i + half] = ult::f16_to_f32(hvc[tok * hd + i + half]);
                got_kq[sbase + i]        = static_cast<float>(hkq[tok * hd + i]) * ks;
                got_kq[sbase + i + half] = static_cast<float>(hkq[tok * hd + i + half]) * ks;
                got_vq[sbase + i]        = static_cast<float>(hvq[tok * hd + i]) * vs;
                got_vq[sbase + i + half] = static_cast<float>(hvq[tok * hd + i + half]) * vs;
            }
        }
    }
    const double cq0 = cosine_f32(ref_q, got_q0);
    const double cq1 = cosine_f32(ref_q, got_q1);
    const double ckf = cosine_f32(ref_k, got_kf);
    const double cvf = cosine_f32(ref_v, got_vf);
    const double ckq = cosine_f32(ref_k, got_kq);
    const double cvq = cosine_f32(ref_v, got_vq);
    const bool ok = (err == cudaSuccess) && cq0 >= 0.9999 && cq1 >= 0.9999 &&
                    ckf >= 0.9999 && cvf >= 0.9999 && ckq >= 0.999 && cvq >= 0.999;
    if (!ok) {
        std::fprintf(stderr, "  FAIL wave28 qk_norm_rope hd=%d M=%d ring=%d cq=(%.5f,%.5f) ckf=%.5f cvf=%.5f ckq=%.5f cvq=%.5f\n",
                     hd, M, int(ring), cq0, cq1, ckf, cvf, ckq, cvq);
    }
    return ok;
}

void run_wave28_prefill_v7_exact_tests(int& pass, int& fail) {
    /* 1. Q6_K_SoA 128x128 TC (hits tiles>=112, K>=2048, plus edge/unaligned tail) */
    bool ok_q6 = true;
    const struct { int M, N, K; bool ua; } q6_cases[] = {
        { 1024, 2048, 2048, false },
        {  512, 2048, 2048, true  },
        {  256, 2048, 2048, false },
        { 1025, 2048, 2048, false },
        {  137,  264, 2048, true  },
    };
    for (const auto& c : q6_cases) {
        if (!run_wave17_tc_q6k_case(c.M, c.N, c.K, c.ua)) {
            std::fprintf(stderr, "  FAIL wave28 q6k_128x128 M=%d N=%d K=%d ua=%d\n", c.M, c.N, c.K, int(c.ua));
            ok_q6 = false;
        }
    }
    check_op(ok_q6, "wave28_q6k_soa_128x128_exact", pass, fail);

    /* 2. FlashAttn TC V7: Q-in-regs + HD=128 kBkv=64 + Q8_0 cp.async ping-pong */
    bool ok_fa = true;
    ok_fa = ok_fa && run_flash_tc_case(16, 8,  64, 512,   0, 256,   0, false);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 512,   0, 256,   0, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 768, 128, 512, 256, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 256,   0,  64,   0, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 300,  17, 193, 256, true);
    ok_fa = ok_fa && run_wave28_flash_q8_case(16, 8,  64, 512,   0, 256,   0, false,   0);
    ok_fa = ok_fa && run_wave28_flash_q8_case(16, 8,  64, 256,   0,  64,   0, false,   0);
    ok_fa = ok_fa && run_wave28_flash_q8_case(16, 4, 128, 512,   0, 256,   0, true,    0);
    ok_fa = ok_fa && run_wave28_flash_q8_case(16, 4, 128, 768, 128, 512, 256, true,  512);
    ok_fa = ok_fa && run_wave28_flash_q8_case(16, 4, 128, 300,  17, 193, 256, true,    0);
    check_op(ok_fa, "wave28_flash_tc_v7_qregs_bkv64_q8_exact", pass, fail);

    /* 3. Vectorized 128t QK-Norm + RoPE + KV Batch (F16 + Q8_0, linear + ring) */
    bool ok_qk = true;
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case( 64, 16, 8,  1, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case( 64, 16, 8, 16, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case( 64, 16, 8, 64, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case(128, 16, 4,  1, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case(128, 16, 4, 16, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case(128, 16, 4, 64, false);
    ok_qk = ok_qk && run_wave28_qk_norm_rope_q8_vec_case(128, 16, 4, 64, true);
    check_op(ok_qk, "wave28_qk_norm_rope_batch_128t_vec_exact", pass, fail);
}

/* =========================================================================
 * Wave 29 (v0.2.30): Warp-Independent Zero-Barrier TC-B Q6_K_SoA,
 *                    0x4B400000 Fused-FMA Q6_K Magic, & Zero-SMEM vec8 Norm
 * ========================================================================= */
__global__ void test_w29_q6k_magic_kernel(
    const int32_t* __restrict__ ds,
    int                         n_ds,
    int32_t*       __restrict__ out_bad
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;
    const int32_t s_v = idx - 128;
    const float fs = ult::quant::tcb::q6k_s8_to_f32_magic(s_v);
    const float nfs = -(fs * 12582912.0f);
    int bad = 0;
    for (int i = 0; i < n_ds; ++i) {
        const int32_t d = ds[i];
        const float got = ult::quant::tcb::q6k_mul_i32_magic(fs, nfs, d);
        const float ref = static_cast<float>(s_v * d);
        if (__float_as_uint(got) != __float_as_uint(ref)) ++bad;
    }
    if (bad > 0) atomicAdd(out_bad, bad);
}

static bool run_wave29_q6k_m16_vs_b1_case(int out_features, int K, int M) {
    const int n_blocks = K >> 8;
    const int n_q8 = K >> 5;
    const size_t rstride = ult_quant_q6k_soa_row_stride(K);
    std::mt19937 rng(static_cast<uint32_t>(290000 + out_features * 13 + K * 7 + M));
    std::vector<uint8_t> hw(static_cast<size_t>(out_features) * rstride);
    for (int r = 0; r < out_features; ++r) {
        uint8_t* rp = hw.data() + static_cast<size_t>(r) * rstride;
        for (int i = 0; i < n_blocks * 192; ++i) rp[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int b = 0; b < n_blocks; ++b) {
            const float dv = 0.002f * static_cast<float>(1 + (rng() % 7));
            const uint16_t dh = ult::f32_to_f16(dv);
            std::memcpy(rp + n_blocks * 208 + b * 2, &dh, 2);
        }
    }
    std::vector<BlockQ8_1> ha(static_cast<size_t>(M) * n_q8);
    for (int m = 0; m < M; ++m) {
        for (int q = 0; q < n_q8; ++q) {
            BlockQ8_1& blk = ha[static_cast<size_t>(m) * n_q8 + q];
            blk.d_f16 = ult::f32_to_f16(0.01f * static_cast<float>(1 + (rng() % 5)));
            int s = 0;
            for (int i = 0; i < 32; ++i) {
                const int8_t v = static_cast<int8_t>(static_cast<int>(rng() % 61) - 30);
                blk.qs[i] = v; s += v;
            }
            blk.s_f16 = ult::f32_to_f16(ult::f16_to_f32(blk.d_f16) * static_cast<float>(s));
        }
    }
    uint8_t* dw = nullptr; BlockQ8_1* da = nullptr; uint16_t *db = nullptr, *dr = nullptr;
    cudaMalloc(&dw, hw.size()); cudaMalloc(&da, ha.size() * sizeof(BlockQ8_1));
    cudaMalloc(&db, static_cast<size_t>(M) * out_features * 2);
    cudaMalloc(&dr, static_cast<size_t>(M) * out_features * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(da, ha.data(), ha.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    const ult_status_t st = ult_quant_gemv_q6k_soa_m16(dw, da, db, out_features, K, M, nullptr);
    for (int m = 0; m < M; ++m) {
        ult_quant_gemv_q6k_soa(dw, da + static_cast<size_t>(m) * n_q8,
                               dr + static_cast<size_t>(m) * out_features, out_features, K, nullptr);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> hb(static_cast<size_t>(M) * out_features), hr(hb.size());
    cudaMemcpy(hb.data(), db, hb.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), dr, hr.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(da); cudaFree(db); cudaFree(dr);
    int diff = 0;
    for (size_t i = 0; i < hb.size(); ++i) if (hb[i] != hr[i]) ++diff;
    if (st != ULT_OK || err != cudaSuccess || diff != 0) {
        std::fprintf(stderr, "  FAIL wave29 q6k_m16 N=%d K=%d M=%d st=%d diff=%d/%zu\n", out_features, K, M, int(st), diff, hb.size());
    }
    return st == ULT_OK && err == cudaSuccess && diff == 0;
}

namespace ult::runtime::ops {
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
void launch_postnorm_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w_post, const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s);
}

static bool run_wave29_vec8_norm_case(int H, int M, bool post_norm, bool in_place) {
    std::mt19937 rng(static_cast<uint32_t>(291000 + H + M * 17 + int(post_norm) * 5 + int(in_place) * 3));
    std::uniform_real_distribution<float> fd(-1.5f, 1.5f);
    const size_t n_el = static_cast<size_t>(M) * H;
    const int n_q8 = H >> 5;
    std::vector<uint16_t> ha(n_el), hb(n_el);
    std::vector<float> hwp(H), hwn(H);
    for (auto& v : ha) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hb) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hwp) v = 0.5f + std::fabs(fd(rng));
    for (auto& v : hwn) v = 0.5f + std::fabs(fd(rng));

    uint16_t *da = nullptr, *db = nullptr, *do_b = nullptr, *do_1 = nullptr;
    float *dwp = nullptr, *dwn = nullptr;
    BlockQ8_1 *dq_b = nullptr, *dq_1 = nullptr;
    cudaMalloc(&da, n_el * 2); cudaMalloc(&db, n_el * 2);
    cudaMalloc(&do_b, n_el * 2); cudaMalloc(&do_1, n_el * 2);
    cudaMalloc(&dwp, H * 4); cudaMalloc(&dwn, H * 4);
    cudaMalloc(&dq_b, static_cast<size_t>(M) * n_q8 * sizeof(BlockQ8_1));
    cudaMalloc(&dq_1, static_cast<size_t>(M) * n_q8 * sizeof(BlockQ8_1));
    cudaMemcpy(da, ha.data(), n_el * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), n_el * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwp, hwp.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, hwn.data(), H * 4, cudaMemcpyHostToDevice);
    const float eps = 1e-5f;

    uint16_t* dst_b = in_place ? da : do_b;
    uint16_t* dst_1 = in_place ? da : do_1;
    std::vector<uint16_t> ho_1(n_el);
    std::vector<BlockQ8_1> hq_1(static_cast<size_t>(M) * n_q8);
    if (in_place) {
        /* Save copy for B=1 run */
        uint16_t* da_copy = nullptr;
        cudaMalloc(&da_copy, n_el * 2);
        cudaMemcpy(da_copy, ha.data(), n_el * 2, cudaMemcpyHostToDevice);
        for (int m = 0; m < M; ++m) {
            if (post_norm) ult::runtime::ops::launch_postnorm_res_rmsnorm_f32w_q8_1(da_copy + size_t(m)*H, db + size_t(m)*H, dwp, dwn, da_copy + size_t(m)*H, dq_1 + size_t(m)*n_q8, H, eps, nullptr);
            else           ult::runtime::ops::launch_res_rmsnorm_f32w_q8_1(da_copy + size_t(m)*H, db + size_t(m)*H, dwn, da_copy + size_t(m)*H, dq_1 + size_t(m)*n_q8, H, eps, nullptr);
        }
        cudaMemcpy(ho_1.data(), da_copy, n_el * 2, cudaMemcpyDeviceToHost);
        cudaFree(da_copy);
    } else {
        for (int m = 0; m < M; ++m) {
            if (post_norm) ult::runtime::ops::launch_postnorm_res_rmsnorm_f32w_q8_1(da + size_t(m)*H, db + size_t(m)*H, dwp, dwn, dst_1 + size_t(m)*H, dq_1 + size_t(m)*n_q8, H, eps, nullptr);
            else           ult::runtime::ops::launch_res_rmsnorm_f32w_q8_1(da + size_t(m)*H, db + size_t(m)*H, dwn, dst_1 + size_t(m)*H, dq_1 + size_t(m)*n_q8, H, eps, nullptr);
        }
        cudaMemcpy(ho_1.data(), dst_1, n_el * 2, cudaMemcpyDeviceToHost);
    }
    if (post_norm) ult::runtime::ops::launch_postnorm_res_rmsnorm_f32w_q8_1_batch(da, db, dwp, dwn, dst_b, dq_b, H, eps, M, nullptr);
    else           ult::runtime::ops::launch_res_rmsnorm_f32w_q8_1_batch(da, db, dwn, dst_b, dq_b, H, eps, M, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<uint16_t> ho_b(n_el);
    std::vector<BlockQ8_1> hq_b(hq_1.size());
    cudaMemcpy(ho_b.data(), dst_b, n_el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hq_b.data(), dq_b, hq_b.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hq_1.data(), dq_1, hq_1.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(da); cudaFree(db); cudaFree(do_b); cudaFree(do_1);
    cudaFree(dwp); cudaFree(dwn); cudaFree(dq_b); cudaFree(dq_1);

    const bool bit_o = (std::memcmp(ho_b.data(), ho_1.data(), n_el * 2) == 0);
    const bool bit_q = (std::memcmp(hq_b.data(), hq_1.data(), hq_b.size() * sizeof(BlockQ8_1)) == 0);

    std::vector<float> ref(n_el), got(n_el);
    for (int m = 0; m < M; ++m) {
        std::vector<float> bv(H);
        if (post_norm) {
            double sqp = 0.0;
            for (int i = 0; i < H; ++i) { float v = ult::bf16_to_f32(hb[size_t(m)*H+i]); sqp += double(v)*v; }
            float invp = 1.0f / std::sqrt(static_cast<float>(sqp / H) + eps);
            for (int i = 0; i < H; ++i) bv[i] = ult::bf16_to_f32(ult::f32_to_bf16(ult::bf16_to_f32(hb[size_t(m)*H+i]) * invp * hwp[i]));
        } else {
            for (int i = 0; i < H; ++i) bv[i] = ult::bf16_to_f32(hb[size_t(m)*H+i]);
        }
        double sq = 0.0;
        std::vector<float> ov(H);
        for (int i = 0; i < H; ++i) {
            ov[i] = ult::bf16_to_f32(ult::f32_to_bf16(ult::bf16_to_f32(ha[size_t(m)*H+i]) + bv[i]));
            sq += double(ov[i]) * ov[i];
        }
        float invr = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
        for (int i = 0; i < H; ++i) ref[size_t(m)*H+i] = ov[i] * invr * hwn[i];
        for (int b = 0; b < n_q8; ++b) {
            const BlockQ8_1& blk = hq_b[size_t(m)*n_q8+b];
            const float d = ult::f16_to_f32(blk.d_f16);
            for (int i = 0; i < 32; ++i) got[size_t(m)*H+b*32+i] = static_cast<float>(blk.qs[i]) * d;
        }
    }
    const double cosv = cosine_f32(ref, got);
    const bool ok = (err == cudaSuccess) && bit_o && bit_q && cosv >= 0.9999;
    if (!ok) {
        std::fprintf(stderr, "  FAIL wave29 vec8_norm H=%d M=%d post=%d inp=%d bit_o=%d bit_q=%d cos=%.6f\n",
                     H, M, int(post_norm), int(in_place), int(bit_o), int(bit_q), cosv);
    }
    return ok;
}

void run_wave29_tcb_warp_and_vec8_norm_exact_tests(int& pass, int& fail) {
    /* 1. Exhaustive Q6_K 0x4B400000 fused-FMA magic check (exact bit equality incl. +0.0f) */
    bool ok_magic = true;
    {
        const std::vector<int32_t> h_ds = {0, 1, -1, 17, -17, 1024, -1024, 32767, -32768, 65536, -65536};
        int32_t *d_ds = nullptr, *d_bad = nullptr;
        cudaMalloc(&d_ds, h_ds.size() * 4); cudaMalloc(&d_bad, 4);
        cudaMemcpy(d_ds, h_ds.data(), h_ds.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_bad, 0, 4);
        test_w29_q6k_magic_kernel<<<1, 256>>>(d_ds, static_cast<int>(h_ds.size()), d_bad);
        cudaDeviceSynchronize();
        int32_t bad = -1;
        cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost);
        cudaFree(d_ds); cudaFree(d_bad);
        ok_magic = (bad == 0);
    }
    check_op(ok_magic, "wave29_q6k_magic_0x4b400000_exhaustive_exact", pass, fail);

    /* 2. Warp-independent zero-barrier TC-B Q6_K_SoA argmax & M16 GEMV bit-exact vs B=1 */
    bool ok_tcb = true;
    const int ks[] = {256, 512, 1024, 1536, 2048};
    const int ms[] = {5, 8, 9, 13, 16};
    for (int K : ks) {
        for (int M : ms) {
            if (!run_wave8_argmax_batch_case((K <= 1024) ? 4099 : 8197, K, M)) ok_tcb = false;
        }
    }
    ok_tcb = ok_tcb && run_wave29_q6k_m16_vs_b1_case(1027, 1024, 9);
    ok_tcb = ok_tcb && run_wave29_q6k_m16_vs_b1_case(1027, 1024, 16);
    ok_tcb = ok_tcb && run_wave29_q6k_m16_vs_b1_case(2051, 2048, 9);
    ok_tcb = ok_tcb && run_wave29_q6k_m16_vs_b1_case(2051, 2048, 13);
    ok_tcb = ok_tcb && run_wave29_q6k_m16_vs_b1_case(2051, 2048, 16);
    check_op(ok_tcb, "wave29_q6k_tcb_warp_argmax_and_m16_bit_exact", pass, fail);

    /* 3. Zero-SMEM vec8 fused norm-res-rmsnorm B=1 == Batch bit-exact + CPU cos>=0.9999 */
    bool ok_norm = true;
    for (int H : {1024, 2048}) {
        for (bool pn : {false, true}) {
            for (bool ip : {false, true}) {
                if (!run_wave29_vec8_norm_case(H, 1,  pn, ip)) ok_norm = false;
                if (!run_wave29_vec8_norm_case(H, 16, pn, ip)) ok_norm = false;
            }
        }
    }
    check_op(ok_norm, "wave29_vec8_fused_norm_res_rmsnorm_bit_exact", pass, fail);
}

static bool run_wave30_q4k_tiny_dmin_case(int M, int N, int K, bool swiglu) {
    /* Regression guard against the W26 FP16 (-dmin * m) underflow trap:
     * set d = 0.0005f, dmin = 1e-5f (normal FP16 ~6e-5 or subnormal 1e-5) and verify cos >= 0.9999. */
    std::mt19937 rng(30100 + M * 13 + N + K + int(swiglu));
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    std::vector<BlockQ4_K> hw(static_cast<size_t>(N) * nb256);
    fill_rand_q4k(hw, rng, 0.5f);
    for (auto& b : hw) {
        b.d    = ult::f32_to_f16(0.0005f);
        b.dmin = ult::f32_to_f16(1.0e-5f);
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>((i * 29 + 17) & 0x3Fu);
    }
    std::vector<BlockQ4_K> hw2;
    if (swiglu) {
        hw2 = hw;
        for (auto& b : hw2) {
            b.d    = ult::f32_to_f16(0.0007f);
            b.dmin = ult::f32_to_f16(2.0e-5f);
        }
    }
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int v = i8(rng);
            blk.qs[i] = static_cast<int8_t>(v);
            s += static_cast<float>(v);
        }
        /* Ensure large sum relative to d so bias term dominates like tiny-dmin outliers! */
        const float d = 0.5f;
        blk.d_f16 = ult::f32_to_f16(d);
        blk.s_f16 = ult::f32_to_f16(d * (s + 400.0f));
    }

    BlockQ4_K *dw = nullptr, *dw2 = nullptr;
    BlockQ8_1 *dx = nullptr, *dq_tc = nullptr, *dq_ref = nullptr;
    uint16_t *dy_tc = nullptr, *dy_ref = nullptr, *dy_ref2 = nullptr;
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    bool ok = true;
    double cos = 0.0;
    if (!swiglu) {
        cudaMalloc(&dy_tc,  static_cast<size_t>(M) * N * 2);
        cudaMalloc(&dy_ref, static_cast<size_t>(M) * N * 2);
        ok = (ult_prefill_tc_q4k(dx, dw, dy_tc, M, N, K, nullptr) == ULT_OK);
        for (int m0 = 0; m0 < M && ok; m0 += 16) {
            const int bm = (M - m0 < 16) ? (M - m0) : 16;
            ok = (ult_quant_gemv_q4k_m16(dw, dx + static_cast<size_t>(m0) * nb32,
                                         dy_ref + static_cast<size_t>(m0) * N, N, K, bm, nullptr) == ULT_OK);
        }
        std::vector<uint16_t> ht(static_cast<size_t>(M) * N), hr(static_cast<size_t>(M) * N);
        cudaMemcpy(ht.data(), dy_tc,  ht.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < ht.size(); ++i) {
            const double a = ult::bf16_to_f32(ht[i]), b = ult::bf16_to_f32(hr[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
        cudaFree(dy_tc); cudaFree(dy_ref);
    } else {
        const int n_q8_i = N / 32;
        cudaMalloc(&dw2,     hw2.size() * sizeof(BlockQ4_K));
        cudaMalloc(&dq_tc,   static_cast<size_t>(M) * n_q8_i * sizeof(BlockQ8_1));
        cudaMalloc(&dq_ref,  static_cast<size_t>(M) * n_q8_i * sizeof(BlockQ8_1));
        cudaMalloc(&dy_ref,  static_cast<size_t>(M) * N * 2);
        cudaMalloc(&dy_ref2, static_cast<size_t>(M) * N * 2);
        cudaMemcpy(dw2, hw2.data(), hw2.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        ok = (ult_prefill_tc_q4k_swiglu_q8_1(dx, dw, dw2, dq_tc, M, N, K, nullptr) == ULT_OK);
        for (int m0 = 0; m0 < M && ok; m0 += 16) {
            const int bm = (M - m0 < 16) ? (M - m0) : 16;
            ok = (ult_quant_gemv_q4k_m16(dw,  dx + static_cast<size_t>(m0) * nb32,
                                         dy_ref  + static_cast<size_t>(m0) * N, N, K, bm, nullptr) == ULT_OK) &&
                 (ult_quant_gemv_q4k_m16(dw2, dx + static_cast<size_t>(m0) * nb32,
                                         dy_ref2 + static_cast<size_t>(m0) * N, N, K, bm, nullptr) == ULT_OK);
        }
        ult::runtime::ops::launch_silu_mul_q8_1_batch(dy_ref, dy_ref2, dq_ref, M, N, nullptr);
        std::vector<BlockQ8_1> ht(static_cast<size_t>(M) * n_q8_i), hr(static_cast<size_t>(M) * n_q8_i);
        cudaMemcpy(ht.data(), dq_tc,  ht.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), dq_ref, hr.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t b = 0; b < ht.size(); ++b) {
            const double dt = ult::f16_to_f32(ht[b].d_f16);
            const double dr = ult::f16_to_f32(hr[b].d_f16);
            for (int j = 0; j < 32; ++j) {
                const double a = dt * ht[b].qs[j];
                const double c = dr * hr[b].qs[j];
                dot += a * c; na += a * a; nb += c * c;
            }
        }
        cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
        cudaFree(dw2); cudaFree(dq_tc); cudaFree(dq_ref); cudaFree(dy_ref); cudaFree(dy_ref2);
    }
    cudaFree(dw); cudaFree(dx);
    if (!ok || cos < 0.9999) {
        std::fprintf(stderr, "  FAIL wave30 tiny_dmin swiglu=%d M=%d N=%d K=%d cos=%.7f\n", int(swiglu), M, N, K, cos);
        return false;
    }
    return true;
}

void run_wave30_prefill_v8_exact_tests(int& pass, int& fail) {
    bool ok_q6 = true;
    for (int M : {32, 64, 128, 256, 1024}) {
        ok_q6 = ok_q6 && run_wave17_tc_q6k_case(M, 1024, 2048, false);
        ok_q6 = ok_q6 && run_wave17_tc_q6k_case(M, 1024, 2048, true);
    }
    ok_q6 = ok_q6 && run_wave17_tc_q6k_case(2048, 1024, 4608, false);
    ok_q6 = ok_q6 && run_wave17_tc_q6k_case(1024, 2048, 7680, false);
    check_op(ok_q6, "wave30_q6k_soa_prescale_cmagic_exact", pass, fail);

    bool ok_q4 = true;
    for (int M : {32, 64, 1024, 2048}) {
        ok_q4 = ok_q4 && run_wave17_tc_q4k_case(M, 1024, 2048, false);
    }
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(1024, 2048, 7680, true);
    ok_q4 = ok_q4 && run_wave30_q4k_tiny_dmin_case(64, 512, 2048, false);
    ok_q4 = ok_q4 && run_wave30_q4k_tiny_dmin_case(1024, 2048, 2048, false);
    check_op(ok_q4, "wave30_q4k_hmma_bias_and_tiny_dmin_exact", pass, fail);

    bool ok_swi = true;
    for (int M : {32, 64, 512, 1024}) {
        ok_swi = ok_swi && run_wave17_tc_swiglu_case(M, 2048, 2048, false);
    }
    ok_swi = ok_swi && run_wave17_tc_swiglu_case(1024, 2048, 2048, true);
    ok_swi = ok_swi && run_wave30_q4k_tiny_dmin_case(64, 512, 2048, true);
    ok_swi = ok_swi && run_wave30_q4k_tiny_dmin_case(512, 2048, 2048, true);
    check_op(ok_swi, "wave30_swiglu_hmma_bias_and_tiny_dmin_exact", pass, fail);

    bool ok_qkvg = true;
    for (int M : {32, 64, 1024}) {
        ok_qkvg = ok_qkvg && run_wave17_tc_qkv_gate_case(M, 2048, 512, 16, 2048);
    }
    ok_qkvg = ok_qkvg && run_wave17_tc_qkv_gate_case(1024, 2048, 512, 0, 2048);
    check_op(ok_qkvg, "wave30_qkv_gate_128x128_hmma_bias_exact", pass, fail);
}

/* =========================================================================
 * Wave 31 (v0.2.32): FlashAttn TC V8 GQA-4/2, Single-Launch vec4 ShortConv
 * Ping-Pong, wg2 Cooperative SWA-Ring, L=7 Tree ShortConv, Paired 128t
 * QK-Norm/RoPE (F16 + Q8_0 kv_diff==0), and Vectorized commit_tree_*
 * ========================================================================= */
static bool run_w31_flash_tc_gqa_case(int n_q, int n_kv, int hd, int M, int base_pos, int swa_window, bool q8_kv) {
    const int max_ctx = base_pos + M + 64;
    const int kv_cap = (swa_window > 0) ? 512 : max_ctx;
    const int kv_ring_mask = (swa_window > 0) ? (kv_cap - 1) : 0;
    const int n_q8_head = hd >> 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(31100 + n_q * 7 + n_kv * 13 + hd + M + base_pos + swa_window + int(q8_kv)));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd);
    std::vector<uint16_t> hgate(static_cast<size_t>(M) * n_q);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hgate) v = ult::f32_to_bf16(fd(rng));

    const size_t kv_toks = static_cast<size_t>(n_kv) * kv_cap;
    const size_t kv_elems = kv_toks * hd;
    std::vector<uint16_t> hk_f16(kv_elems, 0), hv_f16(kv_elems, 0);
    std::vector<int8_t>   hk_q8(kv_elems, 0),  hv_q8(kv_elems, 0);
    std::vector<uint16_t> hk_sc(kv_toks, 0),   hv_sc(kv_toks, 0);
    for (int kvh = 0; kvh < n_kv; ++kvh) {
        for (int t = 0; t < base_pos + M; ++t) {
            const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
            const size_t tb = static_cast<size_t>(kvh) * kv_cap + ts;
            float kam = 0.0f, vam = 0.0f;
            std::vector<float> kf(hd), vf(hd);
            for (int d = 0; d < hd; ++d) {
                kf[d] = fd(rng); vf[d] = fd(rng);
                hk_f16[tb * hd + d] = ult::f32_to_f16(kf[d]);
                hv_f16[tb * hd + d] = ult::f32_to_f16(vf[d]);
                kam = std::max(kam, std::fabs(kf[d]));
                vam = std::max(vam, std::fabs(vf[d]));
            }
            const float ks = std::max(kam / 127.0f, 1e-4f);
            const float vs = std::max(vam / 127.0f, 1e-4f);
            hk_sc[tb] = ult::f32_to_f16(ks);
            hv_sc[tb] = ult::f32_to_f16(vs);
            const float ik = 1.0f / ult::f16_to_f32(hk_sc[tb]);
            const float iv = 1.0f / ult::f16_to_f32(hv_sc[tb]);
            for (int d = 0; d < hd; ++d) {
                hk_q8[tb * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrint(kf[d] * ik)))));
                hv_q8[tb * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrint(vf[d] * iv)))));
            }
        }
    }

    uint16_t *dq = nullptr, *dg = nullptr, *dkf = nullptr, *dvf = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr;
    BlockQ8_1* dout = nullptr;
    const size_t out_blks = static_cast<size_t>(M) * n_q * n_q8_head;
    cudaMalloc(&dq, hq.size() * 2);
    cudaMalloc(&dg, hgate.size() * 2);
    cudaMalloc(&dout, out_blks * sizeof(BlockQ8_1));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, hgate.data(), hgate.size() * 2, cudaMemcpyHostToDevice);

    bool ok = false;
    if (q8_kv) {
        cudaMalloc(&dkq, kv_elems); cudaMalloc(&dvq, kv_elems);
        cudaMalloc(&dks, kv_toks * 2); cudaMalloc(&dvs, kv_toks * 2);
        cudaMemcpy(dkq, hk_q8.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dvq, hv_q8.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dks, hk_sc.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvs, hv_sc.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        ok = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(
            dq, dkq, dvq, dks, dvs, dg, dout, base_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, M, nullptr, kv_cap, kv_ring_mask);
    } else {
        cudaMalloc(&dkf, kv_elems * 2); cudaMalloc(&dvf, kv_elems * 2);
        cudaMemcpy(dkf, hk_f16.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvf, hv_f16.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        ok = ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(
            dq, dkf, dvf, dg, dout, base_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, M, nullptr, kv_cap, kv_ring_mask);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hout_q8(out_blks);
    cudaMemcpy(hout_q8.data(), dout, out_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    std::vector<float> got;
    dequant_q8_1(hout_q8, got);

    /* Sampled exact FP32 reference across representative tokens/heads. */
    const int G = n_q / n_kv;
    double dot = 0.0, na = 0.0, nb = 0.0;
    std::vector<float> scores;
    for (int m : {0, 15, 31, 63, M / 2, M - 1}) {
        if (m < 0 || m >= M) continue;
        const int seq_len = base_pos + m + 1;
        const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
        scores.resize(seq_len - t_start);
        for (int qh = 0; qh < n_q; qh += (G > 2 ? 2 : 1)) {
            const int kvh = qh / G;
            const size_t q_off = (static_cast<size_t>(m) * n_q + qh) * hd;
            float smax = -1e30f;
            for (int t = t_start; t < seq_len; ++t) {
                const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                const size_t tb = static_cast<size_t>(kvh) * kv_cap + ts;
                const float ks = q8_kv ? ult::f16_to_f32(hk_sc[tb]) : 1.0f;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    const float kv = q8_kv ? (static_cast<float>(hk_q8[tb * hd + d]) * ks) : ult::f16_to_f32(hk_f16[tb * hd + d]);
                    s += ult::bf16_to_f32(hq[q_off + d]) * kv;
                }
                s *= scale;
                scores[t - t_start] = s;
                smax = std::max(smax, s);
            }
            float lsum = 0.0f;
            for (auto& s : scores) { s = std::exp(s - smax); lsum += s; }
            const float gv = ult::bf16_to_f32(hgate[static_cast<size_t>(m) * n_q + qh]);
            const float gate = 1.0f / (1.0f + std::exp(-gv));
            const float mult = gate / lsum;
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int t = t_start; t < seq_len; ++t) {
                    const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                    const size_t tb = static_cast<size_t>(kvh) * kv_cap + ts;
                    const float vv = q8_kv ? (static_cast<float>(hv_q8[tb * hd + d]) * ult::f16_to_f32(hv_sc[tb]))
                                           : ult::f16_to_f32(hv_f16[tb * hd + d]);
                    acc += scores[t - t_start] * vv;
                }
                const double g = got[q_off + d];
                const double r = acc * mult;
                dot += g * r; na += g * g; nb += r * r;
            }
        }
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    cudaFree(dq); cudaFree(dg); cudaFree(dout);
    if (q8_kv) { cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); }
    else       { cudaFree(dkf); cudaFree(dvf); }
    if (!ok || err != cudaSuccess || cos < 0.999) {
        std::fprintf(stderr, "  FAIL w31 flash_tc_gqa n_q=%d n_kv=%d hd=%d M=%d base=%d swa=%d q8=%d cos=%.6f\n",
                     n_q, n_kv, hd, M, base_pos, swa_window, int(q8_kv), cos);
        return false;
    }
    return true;
}

static bool run_w31_shortconv_vec4_pingpong_case(int H, int L, int M) {
    const int hist = L - 1;
    const int base_pos = 17;
    std::mt19937 rng(static_cast<uint32_t>(31200 + H + L * 31 + M));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    std::vector<uint16_t> hbcx(static_cast<size_t>(M) * 3 * H);
    std::vector<float> hwc(static_cast<size_t>(H) * L), hst0(static_cast<size_t>(hist) * H);
    for (auto& v : hbcx) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hwc) v = fd(rng);
    for (auto& v : hst0) v = fd(rng);

    uint16_t* dbcx = nullptr;
    float *dwc = nullptr, *dst_in = nullptr, *dst_out = nullptr, *dst_ref = nullptr, *dst_cp = nullptr;
    BlockQ8_1 *dq_new = nullptr, *dq_ref = nullptr;
    const size_t q8_sz = static_cast<size_t>(M) * (H >> 5);
    cudaMalloc(&dbcx, hbcx.size() * 2);
    cudaMalloc(&dwc, hwc.size() * 4);
    cudaMalloc(&dst_in, hst0.size() * 4);
    cudaMalloc(&dst_out, hst0.size() * 4);
    cudaMalloc(&dst_ref, hst0.size() * 4);
    cudaMalloc(&dst_cp, hst0.size() * 4);
    cudaMalloc(&dq_new, q8_sz * sizeof(BlockQ8_1));
    cudaMalloc(&dq_ref, q8_sz * sizeof(BlockQ8_1));
    cudaMemcpy(dbcx, hbcx.data(), hbcx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwc, hwc.data(), hwc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dst_in, hst0.data(), hst0.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dst_ref, hst0.data(), hst0.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dst_out, 0, hst0.size() * 4);
    cudaMemset(dst_cp, 0, hst0.size() * 4);

    ult::runtime::ops::launch_shortconv_gated_q8_1_ring_chunk_inout(
        dbcx, dwc, dst_in, dst_out, dq_new, base_pos, H, L, M, nullptr);
    ult::runtime::ops::launch_shortconv_gated_q8_1_ring_chunk(
        dbcx, dwc, dst_ref, dq_ref, base_pos, H, L, M, nullptr);
    /* Verify fused multi-layer state copy too */
    float** d_src_arr = nullptr; float** d_dst_arr = nullptr;
    cudaMalloc(&d_src_arr, sizeof(float*)); cudaMalloc(&d_dst_arr, sizeof(float*));
    cudaMemcpy(d_src_arr, &dst_out, sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst_arr, &dst_cp, sizeof(float*), cudaMemcpyHostToDevice);
    ult::runtime::ops::launch_copy_conv_state_all(d_src_arr, d_dst_arr, 1, H, hist, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();

    std::vector<float> hst_new(hst0.size()), hst_ref(hst0.size()), hst_cp(hst0.size());
    cudaMemcpy(hst_new.data(), dst_out, hst0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hst_ref.data(), dst_ref, hst0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hst_cp.data(), dst_cp, hst0.size() * 4, cudaMemcpyDeviceToHost);
    int st_diff = 0, cp_diff = 0;
    for (size_t i = 0; i < hst_new.size(); ++i) {
        if (std::memcmp(&hst_new[i], &hst_ref[i], 4) != 0) ++st_diff;
        if (std::memcmp(&hst_new[i], &hst_cp[i], 4) != 0) ++cp_diff;
    }
    std::vector<BlockQ8_1> hq_new(q8_sz), hq_ref(q8_sz);
    cudaMemcpy(hq_new.data(), dq_new, q8_sz * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hq_ref.data(), dq_ref, q8_sz * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    std::vector<float> f_new, f_ref;
    dequant_q8_1(hq_new, f_new); dequant_q8_1(hq_ref, f_ref);
    const double cos = cosine_f32(f_new, f_ref);

    cudaFree(dbcx); cudaFree(dwc); cudaFree(dst_in); cudaFree(dst_out);
    cudaFree(dst_ref); cudaFree(dst_cp); cudaFree(dq_new); cudaFree(dq_ref);
    cudaFree(d_src_arr); cudaFree(d_dst_arr);
    if (err != cudaSuccess || st_diff != 0 || cp_diff != 0 || cos < 0.9999) {
        std::fprintf(stderr, "  FAIL w31 shortconv_vec4 H=%d L=%d M=%d st_diff=%d cp_diff=%d cos=%.7f\n",
                     H, L, M, st_diff, cp_diff, cos);
        return false;
    }
    return true;
}

static bool run_w31_wg2_swa_ring_case(int M, int base_pos, bool q8_kv) {
    constexpr int n_q = 16, n_kv = 4, hd = 128, swa_window = 256, kv_cap = 512, kv_ring_mask = 511;
    const int max_ctx = base_pos + M + 64;
    const int n_q8_head = hd >> 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(static_cast<uint32_t>(31300 + M * 17 + base_pos + int(q8_kv)));
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.parent[0] = -1; meta.depth[0] = 0; meta.path_slot[0][0] = 0;
    for (int m = 1; m < M; ++m) {
        const int p = (m < 8) ? (m - 1) : ((m - 1) / 2);
        meta.parent[m] = static_cast<int8_t>(p);
        meta.depth[m]  = static_cast<int8_t>(meta.depth[p] + 1);
        for (int d = 0; d < meta.depth[m]; ++d) meta.path_slot[m][d] = meta.path_slot[p][d];
        meta.path_slot[m][meta.depth[m]] = static_cast<int8_t>(m);
    }

    const size_t kv_toks = static_cast<size_t>(n_kv) * kv_cap;
    const size_t kv_elems = kv_toks * hd;
    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd), hgate(static_cast<size_t>(M) * n_q);
    std::vector<uint16_t> hk_f16(kv_elems, 0), hv_f16(kv_elems, 0), hk_sc(kv_toks, 0), hv_sc(kv_toks, 0);
    std::vector<int8_t>   hk_q8(kv_elems, 0),  hv_q8(kv_elems, 0);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hgate) v = ult::f32_to_bf16(fd(rng));
    for (int kvh = 0; kvh < n_kv; ++kvh) {
        for (int t = 0; t < base_pos + M; ++t) {
            const int ts = t & kv_ring_mask;
            const size_t tb = static_cast<size_t>(kvh) * kv_cap + ts;
            float kam = 0.0f, vam = 0.0f;
            std::vector<float> kf(hd), vf(hd);
            for (int d = 0; d < hd; ++d) {
                kf[d] = fd(rng); vf[d] = fd(rng);
                hk_f16[tb * hd + d] = ult::f32_to_f16(kf[d]);
                hv_f16[tb * hd + d] = ult::f32_to_f16(vf[d]);
                kam = std::max(kam, std::fabs(kf[d]));
                vam = std::max(vam, std::fabs(vf[d]));
            }
            const float ks = std::max(kam / 127.0f, 1e-4f);
            const float vs = std::max(vam / 127.0f, 1e-4f);
            hk_sc[tb] = ult::f32_to_f16(ks); hv_sc[tb] = ult::f32_to_f16(vs);
            const float ik = 1.0f / ult::f16_to_f32(hk_sc[tb]);
            const float iv = 1.0f / ult::f16_to_f32(hv_sc[tb]);
            for (int d = 0; d < hd; ++d) {
                hk_q8[tb * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrint(kf[d] * ik)))));
                hv_q8[tb * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrint(vf[d] * iv)))));
            }
        }
    }

    uint16_t *dq = nullptr, *dg = nullptr, *dkf = nullptr, *dvf = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr;
    float *dacc = nullptr, *dm_a = nullptr, *dl_a = nullptr, *db_acc = nullptr, *db_m = nullptr, *db_l = nullptr;
    BlockQ8_1 *dout_t = nullptr, *dout_b = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dm = nullptr;
    int32_t* dpos = nullptr;
    const size_t q8_m = static_cast<size_t>(M) * n_q * n_q8_head;
    const int kSplits = 28;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dg, hgate.size() * 2);
    cudaMalloc(&dout_t, q8_m * sizeof(BlockQ8_1)); cudaMalloc(&dout_b, q8_m * sizeof(BlockQ8_1));
    cudaMalloc(&dacc, static_cast<size_t>(M) * n_q * kSplits * hd * 4);
    cudaMalloc(&dm_a, static_cast<size_t>(M) * n_q * kSplits * 4);
    cudaMalloc(&dl_a, static_cast<size_t>(M) * n_q * kSplits * 4);
    cudaMalloc(&db_acc, static_cast<size_t>(n_q) * kSplits * hd * 4);
    cudaMalloc(&db_m, static_cast<size_t>(n_q) * kSplits * 4);
    cudaMalloc(&db_l, static_cast<size_t>(n_q) * kSplits * 4);
    cudaMalloc(&dm, sizeof(meta)); cudaMalloc(&dpos, 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, hgate.data(), hgate.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, &meta, sizeof(meta), cudaMemcpyHostToDevice);

    bool ok = false;
    if (q8_kv) {
        cudaMalloc(&dkq, kv_elems); cudaMalloc(&dvq, kv_elems);
        cudaMalloc(&dks, kv_toks * 2); cudaMalloc(&dvs, kv_toks * 2);
        cudaMemcpy(dkq, hk_q8.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dvq, hv_q8.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dks, hk_sc.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvs, hv_sc.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        ok = ult::runtime::ops::launch_gqa_tree_splitk_q8_q8_1(
            dq, dkq, dvq, dks, dvs, dg, dacc, dm_a, dl_a, dout_t, dm,
            max_ctx, kSplits, n_q, n_kv, hd, swa_window, scale, M, nullptr, kv_cap, kv_ring_mask);
    } else {
        cudaMalloc(&dkf, kv_elems * 2); cudaMalloc(&dvf, kv_elems * 2);
        cudaMemcpy(dkf, hk_f16.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvf, hv_f16.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        ok = ult::runtime::ops::launch_gqa_tree_splitk_f16_q8_1(
            dq, dkf, dvf, dg, dacc, dm_a, dl_a, dout_t, dm,
            max_ctx, kSplits, n_q, n_kv, hd, swa_window, scale, M, nullptr, kv_cap, kv_ring_mask);
    }
    /* Compare bit-exact against B=1 for every node m by copying its ancestor KV slots to [base_pos..base_pos+depth]. */
    std::vector<BlockQ8_1> ht(q8_m), hb(n_q * n_q8_head);
    cudaMemcpy(ht.data(), dout_t, q8_m * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    int diff = 0;
    uint16_t *dkf_b = nullptr, *dvf_b = nullptr, *dks_b = nullptr, *dvs_b = nullptr;
    int8_t *dkq_b = nullptr, *dvq_b = nullptr;
    if (q8_kv) { cudaMalloc(&dkq_b, kv_elems); cudaMalloc(&dvq_b, kv_elems); cudaMalloc(&dks_b, kv_toks * 2); cudaMalloc(&dvs_b, kv_toks * 2); }
    else       { cudaMalloc(&dkf_b, kv_elems * 2); cudaMalloc(&dvf_b, kv_elems * 2); }
    for (int m = 0; m < M && ok; ++m) {
        const int dm_m = static_cast<int>(meta.depth[m]);
        const int32_t pos_b = base_pos + dm_m;
        cudaMemcpy(dpos, &pos_b, 4, cudaMemcpyHostToDevice);
        if (q8_kv) {
            auto ckh = hk_q8, cvh = hv_q8; auto cks = hk_sc, cvs = hv_sc;
            for (int d = 0; d <= dm_m; ++d) {
                const int src = (base_pos + meta.path_slot[m][d]) & kv_ring_mask;
                const int dst = (base_pos + d) & kv_ring_mask;
                for (int kvh = 0; kvh < n_kv; ++kvh) {
                    const size_t sb = static_cast<size_t>(kvh) * kv_cap + src;
                    const size_t db = static_cast<size_t>(kvh) * kv_cap + dst;
                    std::copy_n(&hk_q8[sb * hd], hd, &ckh[db * hd]);
                    std::copy_n(&hv_q8[sb * hd], hd, &cvh[db * hd]);
                    cks[db] = hk_sc[sb]; cvs[db] = hv_sc[sb];
                }
            }
            cudaMemcpy(dkq_b, ckh.data(), kv_elems, cudaMemcpyHostToDevice);
            cudaMemcpy(dvq_b, cvh.data(), kv_elems, cudaMemcpyHostToDevice);
            cudaMemcpy(dks_b, cks.data(), kv_toks * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvs_b, cvs.data(), kv_toks * 2, cudaMemcpyHostToDevice);
            ult::runtime::ops::launch_gqa_splitk_q8_q8_1(
                dq + static_cast<size_t>(m) * n_q * hd, dkq_b, dvq_b, dks_b, dvs_b,
                db_acc, db_m, db_l, dg + static_cast<size_t>(m) * n_q, dout_b,
                dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr, kv_cap, kv_ring_mask);
        } else {
            auto ckh = hk_f16, cvh = hv_f16;
            for (int d = 0; d <= dm_m; ++d) {
                const int src = (base_pos + meta.path_slot[m][d]) & kv_ring_mask;
                const int dst = (base_pos + d) & kv_ring_mask;
                for (int kvh = 0; kvh < n_kv; ++kvh) {
                    const size_t sb = static_cast<size_t>(kvh) * kv_cap + src;
                    const size_t db = static_cast<size_t>(kvh) * kv_cap + dst;
                    std::copy_n(&hk_f16[sb * hd], hd, &ckh[db * hd]);
                    std::copy_n(&hv_f16[sb * hd], hd, &cvh[db * hd]);
                }
            }
            cudaMemcpy(dkf_b, ckh.data(), kv_elems * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvf_b, cvh.data(), kv_elems * 2, cudaMemcpyHostToDevice);
            ult::runtime::ops::launch_gqa_splitk_f16_q8_1(
                dq + static_cast<size_t>(m) * n_q * hd, dkf_b, dvf_b,
                db_acc, db_m, db_l, dg + static_cast<size_t>(m) * n_q, dout_b,
                dpos, max_ctx, n_q, n_kv, hd, swa_window, scale, nullptr, kv_cap, kv_ring_mask);
        }
        cudaMemcpy(hb.data(), dout_b, hb.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        const size_t off = static_cast<size_t>(m) * n_q * n_q8_head;
        for (size_t b = 0; b < hb.size(); ++b) {
            if (std::memcmp(&ht[off + b], &hb[b], sizeof(BlockQ8_1)) != 0) ++diff;
        }
    }
    const cudaError_t err = cudaDeviceSynchronize();
    cudaFree(dq); cudaFree(dg); cudaFree(dout_t); cudaFree(dout_b);
    cudaFree(dacc); cudaFree(dm_a); cudaFree(dl_a); cudaFree(db_acc); cudaFree(db_m); cudaFree(db_l);
    cudaFree(dm); cudaFree(dpos);
    if (q8_kv) { cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dkq_b); cudaFree(dvq_b); cudaFree(dks_b); cudaFree(dvs_b); }
    else       { cudaFree(dkf); cudaFree(dvf); cudaFree(dkf_b); cudaFree(dvf_b); }
    if (!ok || err != cudaSuccess || diff != 0) {
        std::fprintf(stderr, "  FAIL w31 wg2_swa_ring M=%d base=%d q8=%d diff=%d\n", M, base_pos, int(q8_kv), diff);
        return false;
    }
    return true;
}

static bool run_w31_commit_vec_exact_case(int accept_k, int L, int base_pos) {
    constexpr int H = 1024, n_kv = 4, hd = 128, kv_cap = 512, kv_mask = 511, max_ctx = 1024;
    const int hist = L - 1;
    std::mt19937 rng(static_cast<uint32_t>(31400 + accept_k * 19 + L * 7 + base_pos));
    ult::runtime::ops::DeviceCommitMeta cm{};
    cm.base_pos = base_pos;
    cm.accept_k = accept_k;
    for (int d = 0; d < accept_k; ++d) cm.win_path[d] = d + ((d > 0) ? 1 : 0);
    /* Clamp win_path strictly inside [0, 15] and monotonic */
    for (int d = 0; d < accept_k; ++d) {
        if (d == 0) cm.win_path[d] = 0;
        else cm.win_path[d] = std::min(15, std::max(d, (d * 15) / std::max(1, accept_k - 1)));
    }

    std::vector<float> hbx(16 * H), hst_init(static_cast<size_t>(hist) * H);
    for (size_t i = 0; i < hbx.size(); ++i) hbx[i] = static_cast<float>(rng() & 0xFFFF) * 1e-3f;
    for (size_t i = 0; i < hst_init.size(); ++i) hst_init[i] = static_cast<float>(rng() & 0xFFFF) * 1e-3f;
    auto hst_ref = hst_init;
    for (int d = 0; d < accept_k; ++d) {
        const int slot = (((base_pos + d) % hist) + hist) % hist;
        std::copy_n(&hbx[static_cast<size_t>(cm.win_path[d]) * H], H, &hst_ref[static_cast<size_t>(slot) * H]);
    }

    const size_t kv_toks = static_cast<size_t>(n_kv) * kv_cap;
    const size_t kv_el = kv_toks * hd;
    std::vector<uint16_t> hkf(kv_el), hvf(kv_el), hks(kv_toks), hvs(kv_toks);
    std::vector<int8_t> hkq(kv_el), hvq(kv_el);
    for (size_t i = 0; i < kv_el; ++i) {
        hkf[i] = static_cast<uint16_t>(rng()); hvf[i] = static_cast<uint16_t>(rng());
        hkq[i] = static_cast<int8_t>(rng());   hvq[i] = static_cast<int8_t>(rng());
    }
    for (size_t i = 0; i < kv_toks; ++i) { hks[i] = static_cast<uint16_t>(rng()); hvs[i] = static_cast<uint16_t>(rng()); }
    auto hkf_ref = hkf, hvf_ref = hvf, hks_ref = hks, hvs_ref = hvs;
    auto hkq_ref = hkq, hvq_ref = hvq;
    for (int d = 0; d < accept_k; ++d) {
        const int node = cm.win_path[d];
        if (node == d) continue;
        const int ds = (base_pos + d) & kv_mask;
        const int ss = (base_pos + node) & kv_mask;
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            const size_t doff = (static_cast<size_t>(kvh) * kv_cap + ds) * hd;
            const size_t soff = (static_cast<size_t>(kvh) * kv_cap + ss) * hd;
            std::copy_n(&hkf_ref[soff], hd, &hkf_ref[doff]);
            std::copy_n(&hvf_ref[soff], hd, &hvf_ref[doff]);
            std::copy_n(&hkq_ref[soff], hd, &hkq_ref[doff]);
            std::copy_n(&hvq_ref[soff], hd, &hvq_ref[doff]);
            hks_ref[static_cast<size_t>(kvh) * kv_cap + ds] = hks_ref[static_cast<size_t>(kvh) * kv_cap + ss];
            hvs_ref[static_cast<size_t>(kvh) * kv_cap + ds] = hvs_ref[static_cast<size_t>(kvh) * kv_cap + ss];
        }
    }

    float *dbx = nullptr, *dst = nullptr; float **dbxp = nullptr, **dstp = nullptr;
    uint16_t *dkf = nullptr, *dvf = nullptr, *dks = nullptr, *dvs = nullptr;
    uint16_t **dkfp = nullptr, **dvfp = nullptr, **dksp = nullptr, **dvsp = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr; int8_t **dkqp = nullptr, **dvqp = nullptr;
    int32_t *dnkv = nullptr, *dcap = nullptr, *dmsk = nullptr, *dpos = nullptr;
    ult::runtime::ops::DeviceCommitMeta* dcm = nullptr;
    const int32_t h_nkv = n_kv, h_cap = kv_cap, h_msk = kv_mask;
    cudaMalloc(&dbx, hbx.size() * 4); cudaMalloc(&dst, hst_init.size() * 4);
    cudaMalloc(&dbxp, 8); cudaMalloc(&dstp, 8);
    cudaMalloc(&dkf, kv_el * 2); cudaMalloc(&dvf, kv_el * 2); cudaMalloc(&dkfp, 8); cudaMalloc(&dvfp, 8);
    cudaMalloc(&dkq, kv_el); cudaMalloc(&dvq, kv_el); cudaMalloc(&dkqp, 8); cudaMalloc(&dvqp, 8);
    cudaMalloc(&dks, kv_toks * 2); cudaMalloc(&dvs, kv_toks * 2); cudaMalloc(&dksp, 8); cudaMalloc(&dvsp, 8);
    cudaMalloc(&dnkv, 4); cudaMalloc(&dcap, 4); cudaMalloc(&dmsk, 4); cudaMalloc(&dpos, 4);
    cudaMalloc(&dcm, sizeof(cm));
    cudaMemcpy(dbx, hbx.data(), hbx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst_init.data(), hst_init.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbxp, &dbx, 8, cudaMemcpyHostToDevice); cudaMemcpy(dstp, &dst, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dkf, hkf.data(), kv_el * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvf, hvf.data(), kv_el * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkfp, &dkf, 8, cudaMemcpyHostToDevice); cudaMemcpy(dvfp, &dvf, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dkq, hkq.data(), kv_el, cudaMemcpyHostToDevice); cudaMemcpy(dvq, hvq.data(), kv_el, cudaMemcpyHostToDevice);
    cudaMemcpy(dkqp, &dkq, 8, cudaMemcpyHostToDevice); cudaMemcpy(dvqp, &dvq, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dks, hks.data(), kv_toks * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvs, hvs.data(), kv_toks * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dksp, &dks, 8, cudaMemcpyHostToDevice); cudaMemcpy(dvsp, &dvs, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dnkv, &h_nkv, 4, cudaMemcpyHostToDevice); cudaMemcpy(dcap, &h_cap, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dmsk, &h_msk, 4, cudaMemcpyHostToDevice); cudaMemcpy(dcm, &cm, sizeof(cm), cudaMemcpyHostToDevice);

    ult::runtime::ops::launch_commit_tree_conv_all(dbxp, dstp, dcm, dpos, 1, H, L, nullptr);
    ult::runtime::ops::launch_commit_tree_kv_all(dkfp, dvfp, dnkv, dcm, 1, max_ctx, n_kv, hd, nullptr, dcap, dmsk);
    ult::runtime::ops::launch_commit_tree_kv_all_q8(dkqp, dvqp, dksp, dvsp, dnkv, dcm, 1, max_ctx, n_kv, hd, nullptr, dcap, dmsk);
    const cudaError_t err = cudaDeviceSynchronize();

    int32_t got_pos = -1;
    cudaMemcpy(&got_pos, dpos, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hst_init.data(), dst, hst_init.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hkf.data(), dkf, kv_el * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hvf.data(), dvf, kv_el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hkq.data(), dkq, kv_el, cudaMemcpyDeviceToHost);     cudaMemcpy(hvq.data(), dvq, kv_el, cudaMemcpyDeviceToHost);
    cudaMemcpy(hks.data(), dks, kv_toks * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hvs.data(), dvs, kv_toks * 2, cudaMemcpyDeviceToHost);

    const bool ok = (err == cudaSuccess) && (got_pos == base_pos + accept_k) &&
                    (hst_init == hst_ref) && (hkf == hkf_ref) && (hvf == hvf_ref) &&
                    (hkq == hkq_ref) && (hvq == hvq_ref) && (hks == hks_ref) && (hvs == hvs_ref);
    cudaFree(dbx); cudaFree(dst); cudaFree(dbxp); cudaFree(dstp);
    cudaFree(dkf); cudaFree(dvf); cudaFree(dkfp); cudaFree(dvfp);
    cudaFree(dkq); cudaFree(dvq); cudaFree(dkqp); cudaFree(dvqp);
    cudaFree(dks); cudaFree(dvs); cudaFree(dksp); cudaFree(dvsp);
    cudaFree(dnkv); cudaFree(dcap); cudaFree(dmsk); cudaFree(dpos); cudaFree(dcm);
    if (!ok) std::fprintf(stderr, "  FAIL w31 commit_vec accept_k=%d L=%d base=%d\n", accept_k, L, base_pos);
    return ok;
}

static bool run_w31_qk_norm_rope_q8_parity_case(int n_q, int n_kv, int hd, int M, int base_pos) {
    const int max_ctx = base_pos + M + 32;
    const int half = hd >> 1;
    const float eps = 1e-5f;
    std::mt19937 rng(static_cast<uint32_t>(31500 + n_q + hd * 3 + M + base_pos));
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);
    std::vector<uint16_t> hq(static_cast<size_t>(M) * n_q * hd);
    std::vector<uint16_t> hk(static_cast<size_t>(M) * n_kv * hd);
    std::vector<uint16_t> hv(static_cast<size_t>(M) * n_kv * hd);
    std::vector<float> hqn(hd), hkn(hd);
    std::vector<float2> hrope(static_cast<size_t>(max_ctx) * half);
    for (auto& v : hq) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hk) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hv) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : hqn) v = 0.5f + std::fabs(fd(rng));
    for (auto& v : hkn) v = 0.5f + std::fabs(fd(rng));
    for (int p = 0; p < max_ctx; ++p)
        for (int i = 0; i < half; ++i) {
            const float a = static_cast<float>(p) * 0.02f / static_cast<float>(i + 1);
            hrope[static_cast<size_t>(p) * half + i] = make_float2(std::cos(a), std::sin(a));
        }
    ult::runtime::ops::DeviceTreeMeta meta{};
    meta.base_pos = base_pos;
    meta.parent[0] = -1; meta.depth[0] = 0;
    for (int m = 1; m < M; ++m) { meta.parent[m] = static_cast<int8_t>((m - 1) / 2); meta.depth[m] = static_cast<int8_t>(meta.depth[meta.parent[m]] + 1); }

    const size_t kv_t = static_cast<size_t>(n_kv) * max_ctx, kv_e = kv_t * hd;
    uint16_t *dq0 = nullptr, *dq1 = nullptr, *dk = nullptr, *dv = nullptr, *ks0 = nullptr, *vs0 = nullptr, *ks1 = nullptr, *vs1 = nullptr;
    int8_t *kq0 = nullptr, *vq0 = nullptr, *kq1 = nullptr, *vq1 = nullptr;
    float *dqn = nullptr, *dkn = nullptr; float2* dr = nullptr; int32_t* dpos = nullptr;
    ult::runtime::ops::DeviceTreeMeta* dm = nullptr;
    cudaMalloc(&dq0, hq.size() * 2); cudaMalloc(&dq1, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&kq0, kv_e); cudaMalloc(&vq0, kv_e); cudaMalloc(&kq1, kv_e); cudaMalloc(&vq1, kv_e);
    cudaMalloc(&ks0, kv_t * 2); cudaMalloc(&vs0, kv_t * 2); cudaMalloc(&ks1, kv_t * 2); cudaMalloc(&vs1, kv_t * 2);
    cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4); cudaMalloc(&dr, hrope.size() * sizeof(float2)); cudaMalloc(&dpos, 4); cudaMalloc(&dm, sizeof(meta));
    cudaMemcpy(dq0, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dq1, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hd * 4, cudaMemcpyHostToDevice); cudaMemcpy(dkn, hkn.data(), hd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dr, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice); cudaMemcpy(dm, &meta, sizeof(meta), cudaMemcpyHostToDevice);
    cudaMemset(kq0, 0, kv_e); cudaMemset(vq0, 0, kv_e); cudaMemset(kq1, 0, kv_e); cudaMemset(vq1, 0, kv_e);
    cudaMemset(ks0, 0, kv_t * 2); cudaMemset(vs0, 0, kv_t * 2); cudaMemset(ks1, 0, kv_t * 2); cudaMemset(vs1, 0, kv_t * 2);

    ult::runtime::ops::launch_qk_norm_rope_tree_kv_q8(dq0, dk, dv, dqn, dkn, dr, kq0, vq0, ks0, vs0, dm, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
    std::vector<int8_t> hkq0(kv_e), hvq0(kv_e), hkq1(kv_e), hvq1(kv_e);
    std::vector<uint16_t> hks0(kv_t), hvs0(kv_t), hks1(kv_t), hvs1(kv_t);
    cudaMemcpy(hkq0.data(), kq0, kv_e, cudaMemcpyDeviceToHost); cudaMemcpy(hvq0.data(), vq0, kv_e, cudaMemcpyDeviceToHost);
    cudaMemcpy(hks0.data(), ks0, kv_t * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hvs0.data(), vs0, kv_t * 2, cudaMemcpyDeviceToHost);
    int kv_diff = 0;
    for (int m = 0; m < M; ++m) {
        const int32_t rp = base_pos + static_cast<int32_t>(meta.depth[m]);
        cudaMemcpy(dpos, &rp, 4, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_q8(
            dq1 + static_cast<size_t>(m) * n_q * hd, dk + static_cast<size_t>(m) * n_kv * hd, dv + static_cast<size_t>(m) * n_kv * hd,
            dqn, dkn, dr, kq1, vq1, ks1, vs1, dpos, max_ctx, n_q, n_kv, hd, eps, nullptr);
        cudaMemcpy(hkq1.data(), kq1, kv_e, cudaMemcpyDeviceToHost); cudaMemcpy(hvq1.data(), vq1, kv_e, cudaMemcpyDeviceToHost);
        cudaMemcpy(hks1.data(), ks1, kv_t * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hvs1.data(), vs1, kv_t * 2, cudaMemcpyDeviceToHost);
        const int sp = base_pos + m;
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            const size_t t0 = static_cast<size_t>(kvh) * max_ctx + sp;
            const size_t t1 = static_cast<size_t>(kvh) * max_ctx + rp;
            if (hks0[t0] != hks1[t1] || hvs0[t0] != hvs1[t1]) ++kv_diff;
            for (int d = 0; d < hd; ++d) {
                if (hkq0[t0 * hd + d] != hkq1[t1 * hd + d] || hvq0[t0 * hd + d] != hvq1[t1 * hd + d]) ++kv_diff;
            }
        }
    }
    std::vector<uint16_t> hq0(hq.size()), hq1(hq.size());
    cudaMemcpy(hq0.data(), dq0, hq.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hq1.data(), dq1, hq.size() * 2, cudaMemcpyDeviceToHost);
    const int q_diff = (hq0 == hq1) ? 0 : 1;
    const cudaError_t err = cudaDeviceSynchronize();
    cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
    cudaFree(kq0); cudaFree(vq0); cudaFree(kq1); cudaFree(vq1);
    cudaFree(ks0); cudaFree(vs0); cudaFree(ks1); cudaFree(vs1);
    cudaFree(dqn); cudaFree(dkn); cudaFree(dr); cudaFree(dpos); cudaFree(dm);
    if (err != cudaSuccess || q_diff != 0 || kv_diff != 0) {
        std::fprintf(stderr, "  FAIL w31 qk_norm_rope_q8 parity hd=%d q_diff=%d kv_diff=%d\n", hd, q_diff, kv_diff);
        return false;
    }
    return true;
}

void run_wave31_prefill_v8b_tree_ops_tests(int& pass, int& fail) {
    bool ok_fa = true;
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 4, 128, 256, 0,   0,   false);
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 4, 128, 256, 128, 0,   true);
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 4, 128, 256, 300, 256, false);
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 4, 128, 300, 500, 256, true);
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 8, 64,  256, 0,   0,   false);
    ok_fa = ok_fa && run_w31_flash_tc_gqa_case(16, 8, 64,  256, 100, 0,   true);
    check_op(ok_fa, "wave31_flash_tc_v7_gqa_regression_guard", pass, fail);

    bool ok_sc = true;
    ok_sc = ok_sc && run_w31_shortconv_vec4_pingpong_case(1024, 3, 64);
    ok_sc = ok_sc && run_w31_shortconv_vec4_pingpong_case(1024, 3, 512);
    ok_sc = ok_sc && run_w31_shortconv_vec4_pingpong_case(2048, 7, 130);
    ok_sc = ok_sc && run_w31_shortconv_vec4_pingpong_case(2048, 7, 2048);
    check_op(ok_sc, "wave31_shortconv_vec4_pingpong_exact", pass, fail);

    bool ok_wg2 = true;
    ok_wg2 = ok_wg2 && run_w31_wg2_swa_ring_case(8,  300, false);
    ok_wg2 = ok_wg2 && run_w31_wg2_swa_ring_case(16, 300, false);
    ok_wg2 = ok_wg2 && run_w31_wg2_swa_ring_case(8,  508, true);
    ok_wg2 = ok_wg2 && run_w31_wg2_swa_ring_case(16, 508, true);
    check_op(ok_wg2, "wave31_wg2_swa_ring_parallel_epilogue_bitexact", pass, fail);

    bool ok_t2 = true;
    ok_t2 = ok_t2 && run_wave11_shortconv_and_qknorm_tree_case(2048, 7, 128, 16, 4, 8);
    ok_t2 = ok_t2 && run_wave11_shortconv_and_qknorm_tree_case(1024, 7, 128, 16, 4, 2);
    ok_t2 = ok_t2 && run_w31_qk_norm_rope_q8_parity_case(16, 8, 64,  16, 12);
    ok_t2 = ok_t2 && run_w31_qk_norm_rope_q8_parity_case(16, 4, 128, 16, 12);
    check_op(ok_t2, "wave31_shortconv_tree_l7_and_qknorm_vec_parity", pass, fail);

    bool ok_t4 = true;
    for (int ak : {1, 2, 7, 12, 16}) {
        ok_t4 = ok_t4 && run_w31_commit_vec_exact_case(ak, 3, 506);
        ok_t4 = ok_t4 && run_w31_commit_vec_exact_case(ak, 7, 506);
    }
    check_op(ok_t4, "wave31_commit_tree_vec4_tail_exact", pass, fail);
}

/* ============================================================================
 * Wave 33 (v0.2.34) Prefill V9 + Decode D4 Exactness Tests
 *   (Reverted D1/D2/D3<256> after isolated cudaEvent regressions.)
 * ============================================================================ */
namespace ult::runtime::ops {
void launch_shortconv_gated_q8_1_ring(const uint16_t* bcx, const float* w, float* st, BlockQ8_1* out_q8,
                                      const int32_t* d_pos, int H, int L, cudaStream_t s);
}

static bool run_w33_shortconv_b1_fixed_exact_case(int H, int L) {
    const int hist = L - 1;
    std::mt19937 rng(33700 + H + L);
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);
    std::vector<uint16_t> h_bcx(static_cast<size_t>(3) * H);
    std::vector<float> h_w(static_cast<size_t>(H) * L);
    std::vector<float> h_st0(static_cast<size_t>(hist) * H);
    for (auto& v : h_bcx) v = ult::f32_to_bf16(fd(rng));
    for (auto& v : h_w) v = fd(rng);
    for (auto& v : h_st0) v = fd(rng);

    uint16_t* d_bcx = nullptr; float *d_w = nullptr, *d_st = nullptr; BlockQ8_1* d_q8 = nullptr; int32_t* d_pos = nullptr;
    cudaMalloc(&d_bcx, h_bcx.size() * 2);
    cudaMalloc(&d_w, h_w.size() * 4);
    cudaMalloc(&d_st, h_st0.size() * 4);
    cudaMalloc(&d_q8, static_cast<size_t>(H / 32) * sizeof(BlockQ8_1));
    cudaMalloc(&d_pos, sizeof(int32_t));
    cudaMemcpy(d_bcx, h_bcx.data(), h_bcx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);

    std::vector<float> h_st_ref = h_st0, h_st_gpu(h_st0.size());
    std::vector<BlockQ8_1> h_q8_gpu(H / 32);
    bool ok = true;
    for (int pos : {0, 1, 5, 6, 17, 1023}) {
        cudaMemcpy(d_st, h_st_ref.data(), h_st_ref.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_shortconv_gated_q8_1_ring(d_bcx, d_w, d_st, d_q8, d_pos, H, L, nullptr);
        cudaError_t err = cudaDeviceSynchronize();
        cudaMemcpy(h_st_gpu.data(), d_st, h_st_gpu.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_q8_gpu.data(), d_q8, h_q8_gpu.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
        const int cur_slot = pos % hist;
        std::vector<float> ref_y(H);
        for (int i = 0; i < H; ++i) {
            const float b_g = ult::bf16_to_f32(h_bcx[i]);
            const float c_g = ult::bf16_to_f32(h_bcx[H + i]);
            const float x_v = ult::bf16_to_f32(h_bcx[2 * H + i]);
            const float bx = b_g * x_v;
            float acc = 0.0f;
            for (int k = 0; k < hist; ++k) {
                const int slot = (cur_slot + k) % hist;
                acc = std::fma(h_st_ref[static_cast<size_t>(slot) * H + i], h_w[static_cast<size_t>(i) * L + k], acc);
            }
            acc = std::fma(bx, h_w[static_cast<size_t>(i) * L + hist], acc);
            ref_y[i] = c_g * acc;
            if (h_st_gpu[static_cast<size_t>(cur_slot) * H + i] != bx) ok = false;
        }
        double dot = 0, na = 0, nb = 0;
        for (int blk = 0; blk < H / 32; ++blk) {
            const float d = ult::f16_to_f32(h_q8_gpu[blk].d_f16);
            for (int j = 0; j < 32; ++j) {
                const float gv = d * static_cast<float>(h_q8_gpu[blk].qs[j]);
                const float rv = ref_y[blk * 32 + j];
                dot += double(gv) * double(rv); na += double(gv) * double(gv); nb += double(rv) * double(rv);
            }
        }
        const double cosv = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        if (err != cudaSuccess || cosv < 0.9999) {
            std::fprintf(stderr, "  FAIL w33 shortconv_b1 H=%d L=%d pos=%d cos=%.7f ok=%d\n", H, L, pos, cosv, ok ? 1 : 0);
            ok = false;
        }
    }
    cudaFree(d_bcx); cudaFree(d_w); cudaFree(d_st); cudaFree(d_q8); cudaFree(d_pos);
    return ok;
}

void run_wave33_decode_tree_v9_exact_tests(int& pass, int& fail) {
    /* P1: FlashAttn <128, 64, 64, false> kSub=32 3-CTA/SM across aligned, tail, SWA, gated/ungated */
    bool ok_fa = true;
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 128,   0,  64,   0, false);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 128,   0,  64,   0, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 512,   0, 256,   0, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 512, 128, 137, 256, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 768, 128, 512, 256, true);
    ok_fa = ok_fa && run_flash_tc_case(16, 4, 128, 768, 128, 512,   0, false);
    /* P2: SwiGLU 128x128 register-direct subwarp4 epilogue + fused dual bias */
    bool ok_sw = true;
    for (int M : {128, 137, 256, 512}) {
        ok_sw = ok_sw && run_wave17_tc_swiglu_case(M, 4608, 1024, false);
        ok_sw = ok_sw && run_wave17_tc_swiglu_case(M, 7680, 2048, false);
    }
    /* P3: Q6_K_SoA 128x128 IADD3 + shift fold */
    bool ok_q6 = true;
    for (int M : {64, 128, 256, 512}) {
        ok_q6 = ok_q6 && run_wave17_tc_q6k_case(M, 1024, 2048, false);
        ok_q6 = ok_q6 && run_wave17_tc_q6k_case(M, 2048, 2048, false);
    }
    ok_q6 = ok_q6 && run_wave17_tc_q6k_case(137, 1024, 1024, true);
    check_op(ok_fa && ok_sw && ok_q6, "wave33_prefill_v9_flash_swiglu_q6k_exact", pass, fail);

    bool ok_sc = true;
    ok_sc = ok_sc && run_w33_shortconv_b1_fixed_exact_case(1024, 3);
    ok_sc = ok_sc && run_w33_shortconv_b1_fixed_exact_case(2048, 7);
    check_op(ok_sc, "wave33_shortconv_b1_fixed_l3_l7_exact", pass, fail);
}

/* ============================================================================
 * Wave 34 (v0.2.35) Prefill V10 & Decode B=1 Wave-Tail Exactness Tests
 * ============================================================================ */
void run_wave34_prefill_v10_exact_tests(int& pass, int& fail) {
    /* 1. 2-barrier Q4_K + K>=1024 128x128 unlock + branchless epilogue + odd tails */
    bool ok_q4 = true;
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(2048, 3072, 1024, false);
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(2048, 1024, 1024, false);
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(512,  2048, 2048, false);
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(133,   135, 1024, false);
    ok_q4 = ok_q4 && run_wave17_tc_q4k_case(133,   135,  512, true);
    /* 2. 2-barrier QKVG + K>=1024 128x128 unlock */
    ok_q4 = ok_q4 && run_wave17_tc_qkv_gate_case(2048, 1024, 512, 0,  1024);
    ok_q4 = ok_q4 && run_wave17_tc_qkv_gate_case(2048, 2048, 512, 16, 2048);
    /* 3. SwiGLU BM=32/64/128 register-direct subwarp4 + hoisted w_gate + lean epilogue */
    for (int M : {32, 64, 133, 256, 512}) {
        ok_q4 = ok_q4 && run_wave17_tc_swiglu_case(M, 4608, 1024, false);
        ok_q4 = ok_q4 && run_wave17_tc_swiglu_case(M, 7680, 2048, false);
    }
    /* 4. Q6_K_SoA 2-barrier half-split sm_ws[16][BN/2] + sub-pass relief */
    for (int M : {32, 64, 133, 256}) {
        ok_q4 = ok_q4 && run_wave17_tc_q6k_case(M, 1024, 1024, false);
        ok_q4 = ok_q4 && run_wave17_tc_q6k_case(M, 2048, 2048, false);
    }
    /* 5. FlashAttn TC register-direct subwarp4 epilogue + Q8Kv raw XOR swizzle */
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 8, 64,  17,  0,   0,   false);
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 8, 64,  64,  0,   0,   true);
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 8, 64,  133, 64,  0,   true);
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 4, 128, 17,  0,   0,   false);
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 4, 128, 64,  0,   0,   true);
    ok_q4 = ok_q4 && run_w31_flash_tc_gqa_case(16, 4, 128, 133, 256, 256, true);
    check_op(ok_q4, "wave34_prefill_v10_two_barrier_and_k1024_128x128_exact", pass, fail);
}

/* ============================================================================
 * Wave 35 (v0.2.36) s_a_qs TC-B Q4_K/SwiGLU M=16 & wg2 Branchless EX2 / 3-Stage SWA
 * ============================================================================ */
void run_wave35_tcb_m16_and_wg2_exact_tests(int& pass, int& fail) {
    bool ok = true;
    std::mt19937 rng(35036u);
    std::uniform_int_distribution<int> i8(-28, 28);

    /* 1. Q4_K M=16 s_a_qs TC-B bit-exact vs B=1 */
    const int q4_shapes[4][2] = {{1024, 1024}, {3072, 1024}, {2048, 2048}, {6144, 2048}};
    for (int s = 0; s < 4; ++s) {
        const int N = q4_shapes[s][0];
        const int K = q4_shapes[s][1];
        const int nb = K / 256, nq8 = K / 32;
        std::vector<BlockQ4_K> hq4(static_cast<size_t>(N) * nb);
        fill_rand_q4k(hq4, rng, 0.35f);
        std::vector<BlockQ8_1> hx(static_cast<size_t>(16) * nq8);
        for (auto& blk : hx) {
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); sum += float(v); }
            blk.d_f16 = ult::f32_to_f16(0.025f);
            blk.s_f16 = ult::f32_to_f16(0.025f * sum);
        }
        BlockQ4_K* dq4 = nullptr; BlockQ8_1* dx = nullptr;
        uint16_t *dy_m16 = nullptr, *dy_b1 = nullptr;
        cudaMalloc(&dq4, hq4.size() * sizeof(BlockQ4_K));
        cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
        cudaMalloc(&dy_m16, size_t(16) * N * 2);
        cudaMalloc(&dy_b1, size_t(16) * N * 2);
        cudaMemcpy(dq4, hq4.data(), hq4.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        for (int M : {9, 13, 16}) {
            ult_quant_gemv_q4k_m16(dq4, dx, dy_m16, N, K, M, nullptr);
            for (int m = 0; m < M; ++m) {
                ult_quant_gemv_q4k(dq4, dx + m * nq8, dy_b1 + m * N, N, K, nullptr);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> h16(size_t(M) * N), h1(size_t(M) * N);
            cudaMemcpy(h16.data(), dy_m16, h16.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy_b1, h1.size() * 2, cudaMemcpyDeviceToHost);
            if (h16 != h1) {
                int diffs = 0;
                for (size_t i = 0; i < h16.size(); ++i) if (h16[i] != h1[i]) ++diffs;
                std::fprintf(stderr, "  FAIL wave35 q4k_m16 N=%d K=%d M=%d diffs=%d/%zu\n", N, K, M, diffs, h16.size());
                ok = false;
            }
        }
        cudaFree(dq4); cudaFree(dx); cudaFree(dy_m16); cudaFree(dy_b1);
    }

    /* 2. SwiGLU M=16 s_a_qs TC-B bit-exact vs m8(8)+m8(M-8) + partial tile I=1056 */
    const int sw_shapes[3][2] = {{4608, 1024}, {7680, 2048}, {1056, 2048}};
    for (int s = 0; s < 3; ++s) {
        const int I = sw_shapes[s][0];
        const int K = sw_shapes[s][1];
        const int nb = K / 256, nq8 = K / 32, nq8_i = I / 32;
        std::vector<BlockQ4_K> hg(static_cast<size_t>(I) * nb), hu(static_cast<size_t>(I) * nb);
        fill_rand_q4k(hg, rng, 0.30f); fill_rand_q4k(hu, rng, 0.30f);
        std::vector<BlockQ8_1> hx(static_cast<size_t>(16) * nq8);
        for (auto& blk : hx) {
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); sum += float(v); }
            blk.d_f16 = ult::f32_to_f16(0.02f);
            blk.s_f16 = ult::f32_to_f16(0.02f * sum);
        }
        BlockQ4_K *dg = nullptr, *du = nullptr; BlockQ8_1 *dx = nullptr, *do16 = nullptr, *do8 = nullptr;
        cudaMalloc(&dg, hg.size() * sizeof(BlockQ4_K));
        cudaMalloc(&du, hu.size() * sizeof(BlockQ4_K));
        cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
        cudaMalloc(&do16, size_t(16) * nq8_i * sizeof(BlockQ8_1));
        cudaMalloc(&do8, size_t(16) * nq8_i * sizeof(BlockQ8_1));
        cudaMemcpy(dg, hg.data(), hg.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(du, hu.data(), hu.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
        for (int M : {9, 13, 16}) {
            ult::runtime::ops::launch_q4k_swiglu_q8_1_m16(dg, du, dx, do16, I, K, M, nullptr);
            ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dg, du, dx, do8, I, K, 8, nullptr);
            ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dg, du, dx + 8 * nq8, do8 + 8 * nq8_i, I, K, M - 8, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint8_t> h16(size_t(M) * nq8_i * sizeof(BlockQ8_1)), h8(h16.size());
            cudaMemcpy(h16.data(), do16, h16.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h8.data(), do8, h8.size(), cudaMemcpyDeviceToHost);
            if (h16 != h8) {
                int diffs = 0;
                for (size_t i = 0; i < h16.size(); ++i) if (h16[i] != h8[i]) ++diffs;
                std::fprintf(stderr, "  FAIL wave35 swiglu_m16 I=%d K=%d M=%d diffs=%d/%zu\n", I, K, M, diffs, h16.size());
                ok = false;
            }
        }
        if (s < 2) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int w = 0; w < 5; ++w) ult::runtime::ops::launch_q4k_swiglu_q8_1_m16(dg, du, dx, do16, I, K, 16, nullptr);
            cudaDeviceSynchronize();
            float ms_m16 = 0.f, ms_m8x2 = 0.f;
            cudaEventRecord(ev0);
            for (int r = 0; r < 20; ++r) ult::runtime::ops::launch_q4k_swiglu_q8_1_m16(dg, du, dx, do16, I, K, 16, nullptr);
            cudaEventRecord(ev1); cudaEventSynchronize(ev1); cudaEventElapsedTime(&ms_m16, ev0, ev1);
            cudaEventRecord(ev0);
            for (int r = 0; r < 20; ++r) {
                ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dg, du, dx, do8, I, K, 8, nullptr);
                ult::runtime::ops::launch_q4k_swiglu_q8_1_m8(dg, du, dx + 8 * nq8, do8 + 8 * nq8_i, I, K, 8, nullptr);
            }
            cudaEventRecord(ev1); cudaEventSynchronize(ev1); cudaEventElapsedTime(&ms_m8x2, ev0, ev1);
            std::printf("  [w35 swiglu_m16 %dx%d] tcb_m16=%.2f us | m8x2=%.2f us | speedup=%.4fx\n",
                        I, K, ms_m16 * 50.0f, ms_m8x2 * 50.0f, (ms_m16 > 0.f) ? (ms_m8x2 / ms_m16) : 0.f);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dx); cudaFree(do16); cudaFree(do8);
    }

    /* 3. wg2 converged branchless MUFU.EX2 + cp.async.cg.16_l2_256 + IsSwa 3-stage ring (HD=64 & HD=128, F16 & Q8_0) */
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8,  64, 16, 4000,   0, false, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 8,  64, 16, 4000, 256, false, true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 4000,   0, true,  true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 4000, 256, true,  true);
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16,  120, 256, true,  true); /* seq_len <= swa Path A */
    ok = ok && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16,  600, 256, true,  true); /* >3 tiles shifted SWA */

    check_op(ok, "wave35_tcb_m16_and_wg2_exact", pass, fail);
}

/* ============================================================================
 * Wave 36 (v0.2.37) Fused Q-RMSNorm+RoPE FlashAttn Q-Prologue & SwiGLU M=8 Hoist
 * ============================================================================ */
static bool run_w36_fused_q_prologue_case(int n_q, int n_kv, int hd, int M, int base_pos, int swa, bool q8_kv) {
    const int max_ctx = base_pos + M + 64;
    const int half = hd / 2;
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(36037u + n_q * 7 + hd * 3 + M + (q8_kv ? 99 : 0) + swa);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<uint16_t> hq(size_t(M) * n_q * hd), hk(size_t(M) * n_kv * hd), hv(size_t(M) * n_kv * hd);
    for (auto& x : hq) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hk) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hv) x = ult::f32_to_bf16(dist(rng));
    std::vector<float> hqn(hd), hkn(hd);
    for (int i = 0; i < hd; ++i) { hqn[i] = 0.8f + 0.4f * (i % 5) / 4.0f; hkn[i] = 0.9f + 0.2f * (i % 3) / 2.0f; }
    std::vector<float2> hrope(size_t(max_ctx) * half);
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            float a = float(p) * 0.01f / float(i + 1);
            hrope[size_t(p) * half + i] = make_float2(std::cos(a), std::sin(a));
        }
    }
    const size_t kv_sz = size_t(n_kv) * max_ctx;
    uint16_t *dq_ref = nullptr, *dq_fused = nullptr, *dk = nullptr, *dv = nullptr;
    float *dqn = nullptr, *dkn = nullptr; float2* drope = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr;
    BlockQ8_1 *do_ref = nullptr, *do_fus = nullptr;
    const size_t out_blks = size_t(M) * n_q * (hd / 32);

    cudaMalloc(&dq_ref, hq.size() * 2); cudaMalloc(&dq_fused, hq.size() * 2);
    cudaMalloc(&dk, hk.size() * 2);     cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&dqn, hqn.size() * 4);   cudaMalloc(&dkn, hkn.size() * 4);
    cudaMalloc(&drope, hrope.size() * sizeof(float2));
    cudaMalloc(&do_ref, out_blks * sizeof(BlockQ8_1));
    cudaMalloc(&do_fus, out_blks * sizeof(BlockQ8_1));
    cudaMemcpy(dq_ref, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq_fused, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hqn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, hkn.data(), hkn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drope, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice);

    if (!q8_kv) {
        cudaMalloc(&dkc, kv_sz * hd * 2); cudaMalloc(&dvc, kv_sz * hd * 2);
        cudaMemset(dkc, 0, kv_sz * hd * 2); cudaMemset(dvc, 0, kv_sz * hd * 2);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch(dq_ref, dk, dv, dqn, dkn, drope, dkc, dvc, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(dq_ref, dkc, dvc, nullptr, do_ref, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr);
        ult::runtime::ops::launch_kv_norm_rope_lut_batch(dk, dv, dkn, drope, dkc, dvc, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_gqa_prefill_flash_f16_q8_1(dq_fused, dkc, dvc, nullptr, do_fus, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr, 0, 0, dqn, drope, eps);
    } else {
        cudaMalloc(&dkq, kv_sz * hd); cudaMalloc(&dvq, kv_sz * hd);
        cudaMalloc(&dks, kv_sz * 2);  cudaMalloc(&dvs, kv_sz * 2);
        cudaMemset(dkq, 0, kv_sz * hd); cudaMemset(dvq, 0, kv_sz * hd);
        cudaMemset(dks, 0, kv_sz * 2);  cudaMemset(dvs, 0, kv_sz * 2);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_batch_q8(dq_ref, dk, dv, dqn, dkn, drope, dkq, dvq, dks, dvs, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(dq_ref, dkq, dvq, dks, dvs, nullptr, do_ref, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr);
        ult::runtime::ops::launch_kv_norm_rope_lut_batch_q8(dk, dv, dkn, drope, dkq, dvq, dks, dvs, base_pos, max_ctx, n_q, n_kv, hd, eps, M, nullptr);
        ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(dq_fused, dkq, dvq, dks, dvs, nullptr, do_fus, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr, 0, 0, dqn, drope, eps);
    }
    cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hr(out_blks), hf(out_blks);
    cudaMemcpy(hr.data(), do_ref, out_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), do_fus, out_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t b = 0; b < out_blks; ++b) {
        const float dr = ult::f16_to_f32(hr[b].d_f16), df = ult::f16_to_f32(hf[b].d_f16);
        for (int i = 0; i < 32; ++i) {
            const double vr = dr * double(hr[b].qs[i]), vf = df * double(hf[b].qs[i]);
            dot += vr * vf; na += vr * vr; nb += vf * vf;
        }
    }
    const double cosv = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    cudaFree(dq_ref); cudaFree(dq_fused); cudaFree(dk); cudaFree(dv);
    cudaFree(dqn); cudaFree(dkn); cudaFree(drope);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs);
    cudaFree(do_ref); cudaFree(do_fus);
    if (cosv < 0.9999) {
        std::fprintf(stderr, "  FAIL w36 fused_q nq=%d nkv=%d hd=%d M=%d q8=%d swa=%d cos=%.7f\n", n_q, n_kv, hd, M, q8_kv ? 1 : 0, swa, cosv);
        return false;
    }
    return true;
}

void run_wave36_fused_q_prologue_and_swiglu_m8_exact_tests(int& pass, int& fail) {
    bool ok = true;
    ok = ok && run_w36_fused_q_prologue_case(16, 8,  64,  64,  0,   0, false);
    ok = ok && run_w36_fused_q_prologue_case(16, 8,  64, 193, 32,   0, true);
    ok = ok && run_w36_fused_q_prologue_case(16, 4, 128,  64,  0,   0, false);
    ok = ok && run_w36_fused_q_prologue_case(16, 4, 128, 193, 128, 256, false);
    ok = ok && run_w36_fused_q_prologue_case(16, 4, 128, 193, 128, 256, true);
    ok = ok && run_w36_fused_q_prologue_case(16, 4, 128, 256,  0,   0, true);
    check_op(ok, "wave36_fused_q_prologue_and_kv_only_exact", pass, fail);
}

/* =========================================================================
 * Wave 37: Mega-Fusion Exactness & Self-Resetting Atomic Counter Tests
 *   - 37A: B=1 single-launch attention (F16 & Q8_0, HD=64/128, SWA ring wrap, pos=-1, 20x replay)
 *   - 37B: Q6_K_SoA LM-head + argmax_stage2 atomic-last-CTA (Modes 0/1/2, 20x replay)
 * ========================================================================= */
static bool run_w37a_b1_fused_attn_case(int n_q, int n_kv, int hd, int pos, int max_ctx, int swa, int kv_cap, bool q8_kv, bool with_gate) {
    const int ring_mask = (kv_cap > 0) ? (kv_cap - 1) : 0;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    std::mt19937 rng(37000 + n_q * 13 + n_kv * 7 + hd + pos + (q8_kv ? 1000 : 0) + swa);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<uint16_t> hq(n_q * hd), hk(n_kv * hd), hv(n_kv * hd), hgate(n_q);
    std::vector<float> hqn(hd), hkn(hd);
    std::vector<float2> hrope(std::max(1, max_ctx) * (hd / 2));
    for (auto& x : hq) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hk) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hv) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hgate) x = ult::f32_to_bf16(dist(rng));
    for (auto& x : hqn) x = 0.8f + 0.4f * (dist(rng) + 0.6f);
    for (auto& x : hkn) x = 0.8f + 0.4f * (dist(rng) + 0.6f);
    for (int p = 0; p < std::max(1, max_ctx); ++p) {
        for (int i = 0; i < hd / 2; ++i) {
            float a = float(p) * 0.013f / float(i + 1);
            hrope[size_t(p) * (hd / 2) + i] = make_float2(std::cos(a), std::sin(a));
        }
    }
    const size_t kv_toks = size_t(n_kv) * stride_kv;
    const size_t kv_elems = kv_toks * hd;
    const size_t out_blks = size_t(n_q) * (hd / 32);
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(float(hd));

    uint16_t *dq_ref = nullptr, *dq_fus = nullptr, *dk = nullptr, *dv = nullptr, *dgate = nullptr;
    float *dqn = nullptr, *dkn = nullptr; float2* drope = nullptr;
    uint16_t *dkc_r = nullptr, *dvc_r = nullptr, *dkc_f = nullptr, *dvc_f = nullptr;
    int8_t *dkq_r = nullptr, *dvq_r = nullptr, *dkq_f = nullptr, *dvq_f = nullptr;
    uint16_t *dks_r = nullptr, *dvs_r = nullptr, *dks_f = nullptr, *dvs_f = nullptr;
    float *dacc = nullptr, *dm = nullptr, *dl = nullptr;
    uint32_t *ddone = nullptr;
    int32_t *dpos = nullptr;
    BlockQ8_1 *do_ref = nullptr, *do_fus = nullptr;

    cudaMalloc(&dq_ref, hq.size() * 2); cudaMalloc(&dq_fus, hq.size() * 2);
    cudaMalloc(&dk, hk.size() * 2);     cudaMalloc(&dv, hv.size() * 2);
    if (with_gate) cudaMalloc(&dgate, hgate.size() * 2);
    cudaMalloc(&dqn, hqn.size() * 4);   cudaMalloc(&dkn, hkn.size() * 4);
    cudaMalloc(&drope, hrope.size() * sizeof(float2));
    cudaMalloc(&dacc, size_t(n_q) * 28 * hd * 4);
    cudaMalloc(&dm, size_t(n_q) * 28 * 4);
    cudaMalloc(&dl, size_t(n_q) * 28 * 4);
    cudaMalloc(&ddone, 8 * sizeof(uint32_t));
    cudaMalloc(&dpos, sizeof(int32_t));
    cudaMalloc(&do_ref, out_blks * sizeof(BlockQ8_1));
    cudaMalloc(&do_fus, out_blks * sizeof(BlockQ8_1));

    cudaMemcpy(dq_ref, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq_fus, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    if (with_gate) cudaMemcpy(dgate, hgate.data(), hgate.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn, hqn.data(), hqn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn, hkn.data(), hkn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drope, hrope.data(), hrope.size() * sizeof(float2), cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(ddone, 0, 8 * sizeof(uint32_t));

    if (!q8_kv) {
        std::vector<uint16_t> hkc(kv_elems), hvc(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) { hkc[i] = ult::f32_to_f16(dist(rng)); hvc[i] = ult::f32_to_f16(dist(rng)); }
        cudaMalloc(&dkc_r, kv_elems * 2); cudaMalloc(&dvc_r, kv_elems * 2);
        cudaMalloc(&dkc_f, kv_elems * 2); cudaMalloc(&dvc_f, kv_elems * 2);
        cudaMemcpy(dkc_r, hkc.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc_r, hvc.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkc_f, hkc.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc_f, hvc.data(), kv_elems * 2, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv(dq_ref, dk, dv, dqn, dkn, drope, dkc_r, dvc_r, dpos, max_ctx, n_q, n_kv, hd, eps, nullptr, kv_cap, ring_mask);
        ult::runtime::ops::launch_gqa_splitk_f16_q8_1(dq_ref, dkc_r, dvc_r, dacc, dm, dl, dgate, do_ref, dpos, max_ctx, n_q, n_kv, hd, swa, scale, nullptr, kv_cap, ring_mask);
        for (int rep = 0; rep < 20; ++rep) {
            ult::runtime::ops::launch_gqa_splitk_fused_f16_q8_1(dq_fus, dk, dv, dqn, dkn, drope, dkc_f, dvc_f, dacc, dm, dl, ddone, dgate, do_fus, dpos, max_ctx, n_q, n_kv, hd, swa, eps, scale, nullptr, kv_cap, ring_mask);
        }
    } else {
        std::vector<int8_t> hkq(kv_elems), hvq(kv_elems);
        std::vector<uint16_t> hks(kv_toks), hvs(kv_toks);
        for (size_t i = 0; i < kv_elems; ++i) { hkq[i] = int8_t((i * 37) % 127 - 63); hvq[i] = int8_t((i * 53) % 127 - 63); }
        for (size_t i = 0; i < kv_toks; ++i) { hks[i] = ult::f32_to_f16(0.01f); hvs[i] = ult::f32_to_f16(0.01f); }
        cudaMalloc(&dkq_r, kv_elems); cudaMalloc(&dvq_r, kv_elems); cudaMalloc(&dks_r, kv_toks * 2); cudaMalloc(&dvs_r, kv_toks * 2);
        cudaMalloc(&dkq_f, kv_elems); cudaMalloc(&dvq_f, kv_elems); cudaMalloc(&dks_f, kv_toks * 2); cudaMalloc(&dvs_f, kv_toks * 2);
        cudaMemcpy(dkq_r, hkq.data(), kv_elems, cudaMemcpyHostToDevice); cudaMemcpy(dvq_r, hvq.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dks_r, hks.data(), kv_toks * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvs_r, hvs.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkq_f, hkq.data(), kv_elems, cudaMemcpyHostToDevice); cudaMemcpy(dvq_f, hvq.data(), kv_elems, cudaMemcpyHostToDevice);
        cudaMemcpy(dks_f, hks.data(), kv_toks * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvs_f, hvs.data(), kv_toks * 2, cudaMemcpyHostToDevice);
        ult::runtime::ops::launch_qk_norm_rope_lut_kv_q8(dq_ref, dk, dv, dqn, dkn, drope, dkq_r, dvq_r, dks_r, dvs_r, dpos, max_ctx, n_q, n_kv, hd, eps, nullptr, kv_cap, ring_mask);
        ult::runtime::ops::launch_gqa_splitk_q8_q8_1(dq_ref, dkq_r, dvq_r, dks_r, dvs_r, dacc, dm, dl, dgate, do_ref, dpos, max_ctx, n_q, n_kv, hd, swa, scale, nullptr, kv_cap, ring_mask);
        for (int rep = 0; rep < 20; ++rep) {
            ult::runtime::ops::launch_gqa_splitk_fused_q8_q8_1(dq_fus, dk, dv, dqn, dkn, drope, dkq_f, dvq_f, dks_f, dvs_f, dacc, dm, dl, ddone, dgate, do_fus, dpos, max_ctx, n_q, n_kv, hd, swa, eps, scale, nullptr, kv_cap, ring_mask);
        }
    }
    const cudaError_t sync_err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> hr(out_blks), hf(out_blks);
    std::vector<uint32_t> hdone(8, 99u);
    cudaMemcpy(hr.data(), do_ref, out_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), do_fus, out_blks * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaMemcpy(hdone.data(), ddone, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    int diffs = std::memcmp(hr.data(), hf.data(), out_blks * sizeof(BlockQ8_1)) != 0 ? 1 : 0;
    bool cnt_ok = true;
    for (int i = 0; i < 8; ++i) if (hdone[i] != 0u) cnt_ok = false;
    bool ok = (sync_err == cudaSuccess) && (diffs == 0) && cnt_ok;
    if (!ok) {
        std::fprintf(stderr, "  FAIL w37a nq=%d nkv=%d hd=%d pos=%d swa=%d q8=%d diffs=%d cnt_ok=%d err=%s\n",
                     n_q, n_kv, hd, pos, swa, q8_kv ? 1 : 0, diffs, cnt_ok ? 1 : 0, cudaGetErrorString(sync_err));
    }
    cudaFree(dq_ref); cudaFree(dq_fus); cudaFree(dk); cudaFree(dv); cudaFree(dgate);
    cudaFree(dqn); cudaFree(dkn); cudaFree(drope);
    cudaFree(dkc_r); cudaFree(dvc_r); cudaFree(dkc_f); cudaFree(dvc_f);
    cudaFree(dkq_r); cudaFree(dvq_r); cudaFree(dkq_f); cudaFree(dvq_f);
    cudaFree(dks_r); cudaFree(dvs_r); cudaFree(dks_f); cudaFree(dvs_f);
    cudaFree(dacc); cudaFree(dm); cudaFree(dl); cudaFree(ddone); cudaFree(dpos);
    cudaFree(do_ref); cudaFree(do_fus);
    return ok;
}

static bool run_w37b_lm_fused_case(int vocab, int K) {
    std::mt19937 rng(37100 + K);
    const int nb = K / 256;
    std::vector<BlockQ6_K> hw(size_t(vocab) * nb);
    for (auto& b : hw) {
        b.d = ult::f32_to_f16(0.02f);
        for (int i = 0; i < 16; ++i) b.scales[i] = int8_t((i * 7 + int(rng() % 5)) % 11 - 5);
        for (int i = 0; i < 128; ++i) b.ql[i] = uint8_t(rng() & 0xFFu);
        for (int i = 0; i < 64; ++i) b.qh[i] = uint8_t(rng() & 0xFFu);
    }
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    std::vector<uint8_t> hsoa(size_t(vocab) * stride);
    if (ult_quant_repack_q6k_to_soa(hw.data(), hsoa.data(), vocab, K) != ULT_OK) return false;
    std::vector<uint16_t> hx(K);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hx) v = ult::f32_to_bf16(dist(rng));

    uint8_t* dsoa = nullptr; uint16_t* dx = nullptr; BlockQ8_1* dxq = nullptr;
    float* dpv = nullptr; int32_t* dpi = nullptr; uint32_t* ddone = nullptr;
    int32_t *dout_r = nullptr, *dout_f = nullptr, *dpos_r = nullptr, *dpos_f = nullptr;
    int32_t *dch_r = nullptr, *dch_f = nullptr, *dring_r = nullptr, *dring_f = nullptr, *dgi_r = nullptr, *dgi_f = nullptr;
    cudaMalloc(&dsoa, hsoa.size()); cudaMalloc(&dx, K * 2); cudaMalloc(&dxq, (K / 32) * sizeof(BlockQ8_1));
    cudaMalloc(&dpv, 256 * sizeof(float)); cudaMalloc(&dpi, 256 * sizeof(int32_t)); cudaMalloc(&ddone, sizeof(uint32_t));
    cudaMalloc(&dout_r, 4); cudaMalloc(&dout_f, 4); cudaMalloc(&dpos_r, 4); cudaMalloc(&dpos_f, 4);
    cudaMalloc(&dch_r, 4); cudaMalloc(&dch_f, 4); cudaMalloc(&dring_r, 64 * 4); cudaMalloc(&dring_f, 64 * 4);
    cudaMalloc(&dgi_r, 4); cudaMalloc(&dgi_f, 4);
    cudaMemcpy(dsoa, hsoa.data(), hsoa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice);
    ult_quantize_bf16_to_q8_1(dx, dxq, 1, K, nullptr);
    cudaMemset(ddone, 0, 4); cudaMemset(dpos_r, 0, 4); cudaMemset(dpos_f, 0, 4);
    cudaMemset(dgi_r, 0, 4); cudaMemset(dgi_f, 0, 4);
    const int n_ctas = ult_quant_lm_head_ctas();
    for (int i = 0; i < 20; ++i) {
        ult_quant_gemv_q6k_soa_argmax_stage1(dsoa, dxq, nullptr, dpv, dpi, vocab, K, nullptr);
        ult::runtime::ops::launch_argmax_stage2(dpv, dpi, dout_r, dpos_r, dch_r, dring_r, dgi_r, 64, n_ctas, nullptr);
        ult_quant_gemv_q6k_soa_argmax_fused(dsoa, dxq, nullptr, dpv, dpi, ddone, dout_f, dpos_f, dch_f, dring_f, dgi_f, 64, vocab, K, nullptr);
    }
    cudaDeviceSynchronize();
    int32_t tr = -1, tf = -2, pr = -1, pf = -2, cr = -1, cf = -2, gr = -1, gf = -2;
    uint32_t hd = 99u;
    std::vector<int32_t> hrr(20), hrf(20);
    cudaMemcpy(&tr, dout_r, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&tf, dout_f, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&pr, dpos_r, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&pf, dpos_f, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&cr, dch_r, 4, cudaMemcpyDeviceToHost);  cudaMemcpy(&cf, dch_f, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&gr, dgi_r, 4, cudaMemcpyDeviceToHost);  cudaMemcpy(&gf, dgi_f, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hd, ddone, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hrr.data(), dring_r, 20 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hrf.data(), dring_f, 20 * 4, cudaMemcpyDeviceToHost);
    const bool ok = (tr == tf) && (pr == 20 && pf == 20) && (cr == cf) && (gr == 20 && gf == 20) && (hd == 0u) && (hrr == hrf);
    if (!ok) {
        std::fprintf(stderr, "  FAIL w37b K=%d tok=%d/%d pos=%d/%d gi=%d/%d done=%u\n", K, tr, tf, pr, pf, gr, gf, hd);
    }
    cudaFree(dsoa); cudaFree(dx); cudaFree(dxq); cudaFree(dpv); cudaFree(dpi); cudaFree(ddone);
    cudaFree(dout_r); cudaFree(dout_f); cudaFree(dpos_r); cudaFree(dpos_f);
    cudaFree(dch_r); cudaFree(dch_f); cudaFree(dring_r); cudaFree(dring_f); cudaFree(dgi_r); cudaFree(dgi_f);
    return ok;
}

void run_wave37_mega_fusion_exact_tests(int& pass, int& fail) {
    bool ok_a = true;
    for (bool q8 : {false, true}) {
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64,   -1,  256,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64,    0, 1024,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64,   17, 1024,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64,  128, 1024,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64,  300, 1024,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 8,  64, 1024, 1536,   0,    0, q8, false);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 4, 128,   -1,  256,   0,    0, q8, true);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 4, 128,    0, 1024,   0,    0, q8, true);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 4, 128,  128, 1024,   0,    0, q8, true);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 4, 128,  300, 1024,   0,    0, q8, true);
        ok_a = ok_a && run_w37a_b1_fused_attn_case(16, 4, 128, 2500, 4096, 256, 2048, q8, true);
    }
    check_op(ok_a, "wave37a_b1_fused_attn_exact_and_counter_reset", pass, fail);

    bool ok_b = true;
    ok_b = ok_b && run_w37b_lm_fused_case(1024, 1024);
    ok_b = ok_b && run_w37b_lm_fused_case(1024, 2048);
    ok_b = ok_b && run_w37b_lm_fused_case(1024, 4096);
    check_op(ok_b, "wave37b_lm_head_fused_argmax_exact_and_counter_reset", pass, fail);

}

void run_wave38_exact_tests(int& pass, int& fail) {
    /* 1. TC-B Fused QKV+Gate M=16 (0-ULP bit-exact vs B=1; Q4_K V and Q6_K_SoA V). */
    bool ok_qkvg = true;
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(1024, 512,  0, 256,  9, false);
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(1024, 512,  0, 256, 13, true);
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(1024, 512,  0, 256, 16, true);
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 256,  9, false);
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 256, 13, true);
    ok_qkvg = ok_qkvg && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 256, 16, true);
    check_op(ok_qkvg, "wave38_fused_qkvg_m16_tcb_exact", pass, fail);

    /* 2. 512t Q4_K/QKVG 128x128 + Q6_K_SoA 128x128 raw cp.async scales + FlashAttn Q8Kv double-buf. */
    bool ok_pf = true;
    ok_pf = ok_pf && run_wave17_tc_q4k_case(2048, 1024, 1024, false);
    ok_pf = ok_pf && run_wave17_tc_q4k_case(2048, 1024, 1024, true);
    ok_pf = ok_pf && run_wave17_tc_qkv_gate_case(2048, 1024, 512, 0, 1024);
    ok_pf = ok_pf && run_wave17_tc_qkv_gate_case(2048, 2048, 512, 16, 2048);
    ok_pf = ok_pf && run_wave17_tc_q6k_case(2048, 1024, 2048, false);
    ok_pf = ok_pf && run_wave17_tc_q6k_case(2048, 1024, 2048, true);
    ok_pf = ok_pf && run_wave28_flash_q8_case(16, 8,  64, 512,   0, 256,   0, false,   0);
    ok_pf = ok_pf && run_wave28_flash_q8_case(16, 4, 128, 512,   0, 256,   0, true,    0);
    ok_pf = ok_pf && run_wave28_flash_q8_case(16, 4, 128, 768, 128, 512, 256, true,  512);
    check_op(ok_pf, "wave38_prefill_tc_512t_and_q8_flash_exact", pass, fail);
}

__global__ void wave40a_xor80_byteperm_test_kernel(int* out_diffs) {
    int diffs = 0;
    for (int s = -128; s <= 127; ++s) {
        const float expected = static_cast<float>(s);
        const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(s)));
        const uint32_t packed = b | (b << 8) | (b << 16) | (b << 24);
        const uint32_t u_xor80 = packed ^ 0x80808080u;
        for (int i = 0; i < 4; ++i) {
            const float got = __uint_as_float(__byte_perm(u_xor80, 0x4B000000u, 0x7650u + static_cast<uint32_t>(i))) - 8388736.0f;
            if (__float_as_uint(got) != __float_as_uint(expected)) ++diffs;
        }
    }
    *out_diffs = diffs;
}

void run_wave40_exact_tests(int& pass, int& fail) {
    /* 40A: Exhaustive GPU PTX __byte_perm + ^0x80808080 s8->f32 (256x4 = 1,024 checks) + Q6_K_SoA 128x128. */
    int* d_diffs = nullptr;
    int h_diffs = -1;
    cudaMalloc(&d_diffs, sizeof(int));
    wave40a_xor80_byteperm_test_kernel<<<1, 1>>>(d_diffs);
    const cudaError_t ce = cudaDeviceSynchronize();
    cudaMemcpy(&h_diffs, d_diffs, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_diffs);
    bool ok_a = (ce == cudaSuccess && h_diffs == 0);
    if (!ok_a) std::fprintf(stderr, "  FAIL wave40a byte_perm diffs=%d ce=%d\n", h_diffs, static_cast<int>(ce));
    ok_a = ok_a && run_wave17_tc_q6k_case(2048, 2048, 7680, false);
    ok_a = ok_a && run_wave17_tc_q6k_case(2048, 1024, 2048, false);
    ok_a = ok_a && run_wave17_tc_q6k_case( 137, 1024,  512, false);
    ok_a = ok_a && run_wave17_tc_q6k_case( 137, 1024,  512, true);
    check_op(ok_a, "wave40a_q6k_s8_xor80_byteperm_and_prefill_exact", pass, fail);

    /* 40B: Exhaustive snake/zig-zag CTA swizzle bijection + Q4_K / SwiGLU / QKV+Gate 128x128. */
    struct SwzCfg { int gx, gy, kswz; };
    const SwzCfg cfgs[] = { {16, 16, 4}, {60, 16, 4}, {16, 16, 8}, {17, 13, 4}, {7, 5, 8}, {1, 8, 4}, {8, 1, 4} };
    bool ok_b = true;
    for (const auto& cfg : cfgs) {
        std::vector<uint8_t> seen(static_cast<size_t>(cfg.gx) * static_cast<size_t>(cfg.gy), 0u);
        for (int by_in = 0; by_in < cfg.gy && ok_b; ++by_in) {
            for (int bx_in = 0; bx_in < cfg.gx && ok_b; ++bx_in) {
                int out_bx = 0, out_by = 0;
                if (cfg.gy <= 1 || cfg.gx <= cfg.kswz) {
                    out_bx = bx_in; out_by = by_in;
                } else {
                    const int lin        = by_in * cfg.gx + bx_in;
                    const int group_size = cfg.kswz * cfg.gy;
                    const int gid        = lin / group_size;
                    const int n0         = gid * cfg.kswz;
                    const int gw         = std::min(cfg.kswz, cfg.gx - n0);
                    const int in_g       = lin - gid * group_size;
                    const int row_in_g   = in_g / gw;
                    out_bx = n0 + (in_g - row_in_g * gw);
                    out_by = (gid & 1) ? (cfg.gy - 1 - row_in_g) : row_in_g;
                }
                if (out_bx < 0 || out_bx >= cfg.gx || out_by < 0 || out_by >= cfg.gy) { ok_b = false; break; }
                uint8_t& slot = seen[static_cast<size_t>(out_by) * static_cast<size_t>(cfg.gx) + static_cast<size_t>(out_bx)];
                if (slot != 0u) { ok_b = false; break; }
                slot = 1u;
            }
        }
        for (uint8_t v : seen) if (v != 1u) { ok_b = false; break; }
    }
    ok_b = ok_b && run_wave17_tc_q4k_case(2048, 2048, 2048, false);
    ok_b = ok_b && run_wave17_tc_swiglu_case(2048, 4608, 1024, false);
    ok_b = ok_b && run_wave17_tc_qkv_gate_case(2048, 2048, 512, 16, 2048);
    check_op(ok_b, "wave40b_snake_swizzle_bijection_and_prefill_exact", pass, fail);
}

static bool run_wave41d_conv_commit_hole_case() {
    const int H = 1024, L = 7, hist = L - 1, base_pos = 10, accept_k = 5;
    ult::runtime::ops::DeviceCommitMeta hcm{};
    hcm.base_pos = base_pos;
    hcm.accept_k = accept_k;
    /* Deliberate invalid entry at d=2 to verify hoisted ring slot still advances identically. */
    hcm.win_path[0] = 0; hcm.win_path[1] = 3; hcm.win_path[2] = -1; hcm.win_path[3] = 7; hcm.win_path[4] = 12;
    std::vector<float> hbx(static_cast<size_t>(ult::runtime::ops::kMaxTreeNodes) * H);
    std::vector<float> hst_init(static_cast<size_t>(hist) * H);
    for (size_t i = 0; i < hbx.size(); ++i) hbx[i] = static_cast<float>((i % 97) + 1) * 0.125f;
    for (size_t i = 0; i < hst_init.size(); ++i) hst_init[i] = -static_cast<float>((i % 53) + 1) * 0.25f;

    std::vector<float> href = hst_init;
    for (int d = 0; d < accept_k; ++d) {
        const int node = hcm.win_path[d];
        if (node < 0 || node >= ult::runtime::ops::kMaxTreeNodes) continue;
        const int slot = (((base_pos + d) % hist) + hist) % hist;
        std::copy_n(&hbx[static_cast<size_t>(node) * H], H, &href[static_cast<size_t>(slot) * H]);
    }

    float *dbx = nullptr, *dst = nullptr;
    float **dbxp = nullptr, **dstp = nullptr;
    ult::runtime::ops::DeviceCommitMeta* dcm = nullptr;
    int32_t* dpos = nullptr;
    cudaMalloc(&dbx, hbx.size() * sizeof(float));
    cudaMalloc(&dst, hst_init.size() * sizeof(float));
    cudaMalloc(&dbxp, sizeof(float*));
    cudaMalloc(&dstp, sizeof(float*));
    cudaMalloc(&dcm, sizeof(hcm));
    cudaMalloc(&dpos, sizeof(int32_t));
    cudaMemcpy(dbx, hbx.data(), hbx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst_init.data(), hst_init.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dbxp, &dbx, sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(dstp, &dst, sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(dcm, &hcm, sizeof(hcm), cudaMemcpyHostToDevice);
    cudaMemset(dpos, 0, sizeof(int32_t));

    ult::runtime::ops::launch_commit_tree_conv_all(dbxp, dstp, dcm, dpos, 1, H, L, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();
    std::vector<float> hgot(hst_init.size());
    int32_t pos_got = -1;
    cudaMemcpy(hgot.data(), dst, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&pos_got, dpos, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(dbx); cudaFree(dst); cudaFree(dbxp); cudaFree(dstp); cudaFree(dcm); cudaFree(dpos);
    return ce == cudaSuccess && pos_got == base_pos + accept_k &&
           std::memcmp(hgot.data(), href.data(), href.size() * sizeof(float)) == 0;
}

void run_wave41_exact_tests(int& pass, int& fail) {
    /* 41A: M=16 warp-interleaved slot rebalancing (0-ULP bit-exact vs B=1, incl. non-mult-64 & tail pass). */
    bool ok_a = true;
    ok_a = ok_a && run_wave13_q4k_m16_case(2048, 2048, 16);
    ok_a = ok_a && run_wave13_q4k_m16_case(6144, 2048, 16);
    ok_a = ok_a && run_wave13_q4k_m16_case(2050, 2048, 16);
    ok_a = ok_a && run_wave13_q4k_m16_case(3072, 1024, 16);
    ok_a = ok_a && run_wave13_q6k_m16_case(2048, 2048, 16);
    ok_a = ok_a && run_wave13_q6k_m16_case(1024, 1024, 16);
    ok_a = ok_a && run_wave13_q6k_m16_case(1030, 2048, 16);
    ok_a = ok_a && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 7680, 16, true);
    ok_a = ok_a && run_wave13_qkv_and_swiglu_m16_case(1024, 512,  0, 4608, 16, false);
    ok_a = ok_a && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 2048, 16, false);
    ok_a = ok_a && run_wave13_qkv_and_swiglu_m16_case(2048, 512, 16, 1024, 16, true);
    check_op(ok_a, "wave41a_m16_warp_interleaved_exact", pass, fail);

    /* 41B/C/D: Loop 1B Q8_0 scale hoist + packed multi-head Tree Stage 2 + hoisted conv ring slot. */
    bool ok_bcd = true;
    ok_bcd = ok_bcd && run_wave14_gqa_tree_splitk_case(16, 8,  64, 16, 512,   0, false, true);
    ok_bcd = ok_bcd && run_wave14_gqa_tree_splitk_case(16, 8,  64, 16, 512, 256, false, true);
    ok_bcd = ok_bcd && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 512,   0, true,  true);
    ok_bcd = ok_bcd && run_wave14_gqa_tree_splitk_case(16, 4, 128, 16, 512, 256, true,  true);
    ok_bcd = ok_bcd && run_wave27_wg2_q8_tree_vs_b1_case(16, 8,  64, 16, 512,   0, false);
    ok_bcd = ok_bcd && run_wave27_wg2_q8_tree_vs_b1_case(16, 8,  64, 16, 512, 256, false);
    ok_bcd = ok_bcd && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 16, 512,   0, true);
    ok_bcd = ok_bcd && run_wave27_wg2_q8_tree_vs_b1_case(16, 4, 128, 16, 512, 256, true);
    ok_bcd = ok_bcd && run_wave41d_conv_commit_hole_case();
    check_op(ok_bcd, "wave41bcd_tree_q8_hoist_packed_stage2_and_conv_commit_exact", pass, fail);
}

static void w42_swizzle_lin_host(int lin, int gx, int gy, int kswz, int& out_bx, int& out_by) {
    if (gy <= 1 || gx <= kswz) {
        out_by = lin / gx;
        out_bx = lin - out_by * gx;
        return;
    }
    const int group_size = kswz * gy;
    const int gid        = lin / group_size;
    const int n0         = gid * kswz;
    const int gw         = std::min(kswz, gx - n0);
    const int in_g       = lin - gid * group_size;
    const int row_in_g   = in_g / gw;
    out_bx = n0 + (in_g - row_in_g * gw);
    out_by = (gid & 1) ? (gy - 1 - row_in_g) : row_in_g;
}

static bool w42_check_tiles_and_ulp(
    const std::vector<uint16_t>& h_sk,
    const std::vector<uint16_t>& h_dp,
    const std::vector<uint16_t>& h_sk2,
    int M, int N, int K, int kswz, int num_sms, const char* tag
) {
    if (std::memcmp(h_sk.data(), h_sk2.data(), h_sk.size() * sizeof(uint16_t)) != 0) {
        std::fprintf(stderr, "  FAIL %s: non-deterministic run-to-run output\n", tag);
        return false;
    }
    const int gx = (N + 127) / 128;
    const int gy = (M + 127) / 128;
    const int total = gx * gy;
    const int nb_k256 = K / 256;
    const int dp_waves = (total / num_sms) - 1;
    const int dp_tiles = dp_waves * num_sms;
    const int R = total - dp_tiles;
    const int W = R * nb_k256;
    const int q_sm = W / num_sms;
    const int r_sm = W - q_sm * num_sms;

    std::vector<uint8_t> tile_split(static_cast<size_t>(total), 0u);
    for (int p = 0; p < num_sms; ++p) {
        const int ws = p * q_sm + std::min(p, r_sm);
        const int we = (p + 1) * q_sm + std::min(p + 1, r_sm);
        if ((ws % nb_k256) != 0) tile_split[static_cast<size_t>(dp_tiles + ws / nb_k256)] = 1u;
        if ((we % nb_k256) != 0 && we < W) tile_split[static_cast<size_t>(dp_tiles + we / nb_k256)] = 1u;
    }

    int unsplit_diffs = 0;
    int split_tol_fails = 0;
    double max_abs_diff = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int lin = 0; lin < total; ++lin) {
        int bx = 0, by = 0;
        w42_swizzle_lin_host(lin, gx, gy, kswz, bx, by);
        const int m0 = by * 128, m1 = std::min(M, m0 + 128);
        const int n0 = bx * 128, n1 = std::min(N, n0 + 128);
        for (int m = m0; m < m1; ++m) {
            for (int n = n0; n < n1; ++n) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
                const uint16_t a = h_sk[idx], b = h_dp[idx];
                const float fa = ult::bf16_to_f32(a), fb = ult::bf16_to_f32(b);
                dot += static_cast<double>(fa) * static_cast<double>(fb);
                na += static_cast<double>(fa) * static_cast<double>(fa);
                nb += static_cast<double>(fb) * static_cast<double>(fb);
                if (a != b) {
                    if (!tile_split[static_cast<size_t>(lin)]) {
                        ++unsplit_diffs;
                    } else {
                        const double ad = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
                        if (ad > max_abs_diff) max_abs_diff = ad;
                        const double mag = std::max(std::fabs(static_cast<double>(fa)), std::fabs(static_cast<double>(fb)));
                        const double tol = std::max(1e-3, 0.008 * mag);
                        if (ad > tol) ++split_tol_fails;
                    }
                }
            }
        }
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    if (unsplit_diffs != 0 || split_tol_fails != 0 || cos_sim < 0.999999) {
        std::fprintf(stderr, "  FAIL %s: M=%d N=%d K=%d unsplit_diffs=%d split_tol_fails=%d max_abs=%.6g cos=%.9f\n",
                     tag, M, N, K, unsplit_diffs, split_tol_fails, max_abs_diff, cos_sim);
        return false;
    }
    return true;
}

static bool run_wave42_q4k_sk_case(int M, int N, int K, bool unaligned_a, float* d_sk_p, uint32_t* d_sk_f, int num_sms) {
    std::mt19937 rng(42100 + M * 11 + N * 3 + K + (unaligned_a ? 1 : 0));
    const int nb256 = K / 256, nb32 = K / 32;
    std::vector<BlockQ4_K> hw(static_cast<size_t>(N) * nb256);
    fill_rand_q4k(hw, rng, 0.5f);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += static_cast<float>(v); }
        const float d = 0.03f; blk.d_f16 = ult::f32_to_f16(d); blk.s_f16 = ult::f32_to_f16(d * s);
    }
    const size_t pad = unaligned_a ? 1u : 0u;
    std::vector<uint8_t> hx_raw(pad + hx.size() * sizeof(BlockQ8_1), 0u);
    std::memcpy(hx_raw.data() + pad, hx.data(), hx.size() * sizeof(BlockQ8_1));

    BlockQ4_K* dw = nullptr; uint8_t* dx_raw = nullptr; uint16_t *dy_dp = nullptr, *dy_sk = nullptr, *dy_sk2 = nullptr;
    const size_t out_n = static_cast<size_t>(M) * static_cast<size_t>(N);
    cudaMalloc(&dw, hw.size() * sizeof(BlockQ4_K));
    cudaMalloc(&dx_raw, hx_raw.size());
    cudaMalloc(&dy_dp, out_n * 2); cudaMalloc(&dy_sk, out_n * 2); cudaMalloc(&dy_sk2, out_n * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_raw, hx_raw.data(), hx_raw.size(), cudaMemcpyHostToDevice);
    const BlockQ8_1* dx = reinterpret_cast<const BlockQ8_1*>(dx_raw + pad);

    bool ok = (ult_prefill_tc_q4k(dx, dw, dy_dp, M, N, K, nullptr) == ULT_OK) &&
              (ult_prefill_tc_q4k_sk(dx, dw, dy_sk, d_sk_p, d_sk_f, num_sms, M, N, K, nullptr) == ULT_OK) &&
              (ult_prefill_tc_q4k_sk(dx, dw, dy_sk2, d_sk_p, d_sk_f, num_sms, M, N, K, nullptr) == ULT_OK);
    const cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_dp(out_n), h_sk(out_n), h_sk2(out_n);
    cudaMemcpy(h_dp.data(), dy_dp, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sk.data(), dy_sk, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sk2.data(), dy_sk2, out_n * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx_raw); cudaFree(dy_dp); cudaFree(dy_sk); cudaFree(dy_sk2);
    return ok && ce == cudaSuccess && w42_check_tiles_and_ulp(h_sk, h_dp, h_sk2, M, N, K, 8, num_sms, "w42_q4k_sk");
}

static bool run_wave42_q6k_sk_case(int M, int N, int K, bool unaligned_a, float* d_sk_p, uint32_t* d_sk_f, int num_sms) {
    std::mt19937 rng(42500 + M * 13 + N * 5 + K + (unaligned_a ? 1 : 0));
    const int nb32 = K / 32;
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, N, K / 256, stride, rng);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    std::uniform_int_distribution<int> i8(-32, 32);
    for (auto& blk : hx) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) { const int v = i8(rng); blk.qs[i] = static_cast<int8_t>(v); s += static_cast<float>(v); }
        const float d = 0.03f; blk.d_f16 = ult::f32_to_f16(d); blk.s_f16 = ult::f32_to_f16(d * s);
    }
    const size_t pad = unaligned_a ? 1u : 0u;
    std::vector<uint8_t> hx_raw(pad + hx.size() * sizeof(BlockQ8_1), 0u);
    std::memcpy(hx_raw.data() + pad, hx.data(), hx.size() * sizeof(BlockQ8_1));

    uint8_t *dw = nullptr, *dx_raw = nullptr; uint16_t *dy_dp = nullptr, *dy_sk = nullptr, *dy_sk2 = nullptr;
    const size_t out_n = static_cast<size_t>(M) * static_cast<size_t>(N);
    cudaMalloc(&dw, hw.size()); cudaMalloc(&dx_raw, hx_raw.size());
    cudaMalloc(&dy_dp, out_n * 2); cudaMalloc(&dy_sk, out_n * 2); cudaMalloc(&dy_sk2, out_n * 2);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx_raw, hx_raw.data(), hx_raw.size(), cudaMemcpyHostToDevice);
    const BlockQ8_1* dx = reinterpret_cast<const BlockQ8_1*>(dx_raw + pad);

    bool ok = (ult_prefill_tc_q6k_soa(dx, dw, dy_dp, M, N, K, nullptr) == ULT_OK) &&
              (ult_prefill_tc_q6k_soa_sk(dx, dw, dy_sk, d_sk_p, d_sk_f, num_sms, M, N, K, nullptr) == ULT_OK) &&
              (ult_prefill_tc_q6k_soa_sk(dx, dw, dy_sk2, d_sk_p, d_sk_f, num_sms, M, N, K, nullptr) == ULT_OK);
    const cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_dp(out_n), h_sk(out_n), h_sk2(out_n);
    cudaMemcpy(h_dp.data(), dy_dp, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sk.data(), dy_sk, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sk2.data(), dy_sk2, out_n * 2, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx_raw); cudaFree(dy_dp); cudaFree(dy_sk); cudaFree(dy_sk2);
    return ok && ce == cudaSuccess && w42_check_tiles_and_ulp(h_sk, h_dp, h_sk2, M, N, K, 4, num_sms, "w42_q6k_sk");
}

void run_wave42_exact_tests(int& pass, int& fail) {
    float* d_sk_p = nullptr;
    uint32_t* d_sk_f = nullptr;
    cudaMalloc(&d_sk_p, 32u * 128u * 128u * sizeof(float));
    cudaMalloc(&d_sk_f, 32u * sizeof(uint32_t));
    cudaMemset(d_sk_p, 0, 32u * 128u * 128u * sizeof(float));
    cudaMemset(d_sk_f, 0, 32u * sizeof(uint32_t));

    bool ok_q4 = true;
    ok_q4 = ok_q4 && run_wave42_q4k_sk_case(2048, 2048, 2048, false, d_sk_p, d_sk_f, 28);
    ok_q4 = ok_q4 && run_wave42_q4k_sk_case(1850, 1900, 2048, false, d_sk_p, d_sk_f, 28);
    ok_q4 = ok_q4 && run_wave42_q4k_sk_case(2048, 2048, 2048, true,  d_sk_p, d_sk_f, 28);
    check_op(ok_q4, "wave42_tail_sk_q4k_exact_0ulp_dp_and_edge", pass, fail);

    bool ok_q6 = true;
    ok_q6 = ok_q6 && run_wave42_q6k_sk_case(2048, 2048, 7680, false, d_sk_p, d_sk_f, 28);
    ok_q6 = ok_q6 && run_wave42_q6k_sk_case(1850, 1900, 2048, false, d_sk_p, d_sk_f, 28);
    ok_q6 = ok_q6 && run_wave42_q6k_sk_case(2048, 2048, 2048, true,  d_sk_p, d_sk_f, 28);
    check_op(ok_q6, "wave42_tail_sk_q6k_soa_exact_0ulp_dp_and_edge", pass, fail);

    /* 100 back-to-back alternating launches sharing d_sk_partial_/d_sk_flags_ without memset */
    const int M = 2048, N = 2048, K = 2048;
    const int nb256 = K / 256, nb32 = K / 32;
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    std::mt19937 rng(42999);
    std::vector<BlockQ4_K> hw4(static_cast<size_t>(N) * nb256); fill_rand_q4k(hw4, rng, 0.5f);
    std::vector<uint8_t> hw6; fill_rand_q6k_soa(hw6, N, nb256, stride, rng);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nb32);
    for (auto& b : hx) { for (int i = 0; i < 32; ++i) b.qs[i] = 1; b.d_f16 = ult::f32_to_f16(0.03f); b.s_f16 = ult::f32_to_f16(0.96f); }
    BlockQ4_K* dw4 = nullptr; uint8_t* dw6 = nullptr; BlockQ8_1* dx = nullptr; uint16_t* dy = nullptr;
    cudaMalloc(&dw4, hw4.size() * sizeof(BlockQ4_K)); cudaMalloc(&dw6, hw6.size());
    cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1)); cudaMalloc(&dy, static_cast<size_t>(M) * N * 2);
    cudaMemcpy(dw4, hw4.data(), hw4.size() * sizeof(BlockQ4_K), cudaMemcpyHostToDevice);
    cudaMemcpy(dw6, hw6.data(), hw6.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);

    bool ok_stress = true;
    for (int it = 0; it < 50 && ok_stress; ++it) {
        ok_stress = ok_stress && (ult_prefill_tc_q4k_sk(dx, dw4, dy, d_sk_p, d_sk_f, 28, M, N, K, nullptr) == ULT_OK);
        ok_stress = ok_stress && (ult_prefill_tc_q6k_soa_sk(dx, dw6, dy, d_sk_p, d_sk_f, 28, M, N, K, nullptr) == ULT_OK);
    }
    const cudaError_t ce = cudaDeviceSynchronize();
    uint32_t h_flags[32] = {};
    cudaMemcpy(h_flags, d_sk_f, sizeof(h_flags), cudaMemcpyDeviceToHost);
    int nonzero_flags = 0;
    for (int i = 0; i < 32; ++i) if (h_flags[i] != 0u) ++nonzero_flags;
    cudaFree(dw4); cudaFree(dw6); cudaFree(dx); cudaFree(dy);
    cudaFree(d_sk_p); cudaFree(d_sk_f);
    check_op(ok_stress && ce == cudaSuccess && nonzero_flags == 0,
             "wave42_tail_sk_100launch_flag_self_reset_stress", pass, fail);
}

/* =========================================================================
 * Wave 46 (v0.2.46): Fused M=16 LM-Head Stage 2 + HD=64 FlashAttn kQHeadsLoop=2
 * ========================================================================= */
static bool run_wave46_lm_head_fused_case(int vocab, int K, int M, bool stress_100) {
    const int nb256 = K / 256;
    const int nq8 = K / 32;
    const size_t stride = ult_quant_q6k_soa_row_stride(K);
    std::mt19937 rng(46000 + vocab + K + M);
    std::vector<uint8_t> hw;
    fill_rand_q6k_soa(hw, vocab, nb256, stride, rng);
    std::vector<BlockQ8_1> hx(static_cast<size_t>(M) * nq8);
    std::uniform_int_distribution<int> qi(-32, 32);
    for (auto& b : hx) {
        int s = 0;
        for (int i = 0; i < 32; ++i) { b.qs[i] = static_cast<int8_t>(qi(rng)); s += b.qs[i]; }
        b.d_f16 = ult::f32_to_f16(0.02f);
        b.s_f16 = ult::f32_to_f16(0.02f * static_cast<float>(s));
    }
    uint8_t* dw = nullptr;
    BlockQ8_1* dx = nullptr;
    float* dpv = nullptr;
    int32_t *dpi = nullptr, *dout_ref = nullptr, *dout_f = nullptr;
    uint32_t* d_done = nullptr;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dx, hx.size() * sizeof(BlockQ8_1));
    cudaMalloc(&dpv, 16u * 128u * sizeof(float));
    cudaMalloc(&dpi, 16u * 128u * sizeof(int32_t));
    cudaMalloc(&dout_ref, static_cast<size_t>(M) * sizeof(int32_t));
    cudaMalloc(&dout_f, static_cast<size_t>(M) * sizeof(int32_t));
    cudaMalloc(&d_done, sizeof(uint32_t));
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice);
    cudaMemset(d_done, 0, sizeof(uint32_t));

    bool ok = (ult_quant_gemv_q6k_soa_argmax_batch(dw, dx, dpv, dpi, dout_ref, vocab, K, M, nullptr) == ULT_OK);
    const int reps = stress_100 ? 100 : 1;
    for (int r = 0; r < reps && ok; ++r) {
        ok = ok && (ult_quant_gemv_q6k_soa_argmax_batch_fused(dw, dx, dpv, dpi, dout_f, vocab, K, M, d_done, nullptr) == ULT_OK);
    }
    const cudaError_t ce = cudaDeviceSynchronize();
    std::vector<int32_t> h_ref(M), h_f(M);
    uint32_t h_done = 999u;
    cudaMemcpy(h_ref.data(), dout_ref, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_f.data(), dout_f, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_done, d_done, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    int diffs = 0;
    for (int m = 0; m < M; ++m) if (h_ref[m] != h_f[m]) ++diffs;
    cudaFree(dw); cudaFree(dx); cudaFree(dpv); cudaFree(dpi); cudaFree(dout_ref); cudaFree(dout_f); cudaFree(d_done);
    if (!ok || ce != cudaSuccess || diffs != 0 || h_done != 0u) {
        std::fprintf(stderr, "  FAIL w46 lm_fused V=%d K=%d M=%d diffs=%d done=%u err=%d\n",
                     vocab, K, M, diffs, h_done, static_cast<int>(ce));
        return false;
    }
    return true;
}

static bool run_wave46_flash_hd64_q8_gqa2_case(int M, int base_pos, int swa, bool use_gate, bool use_qnorm) {
    constexpr int n_q = 16, n_kv = 8, hd = 64, g_ratio = 2;
    const int max_ctx = base_pos + M;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float eps = 1e-5f;
    std::mt19937 rng(46500 + M + base_pos + swa + (use_gate ? 1 : 0) + (use_qnorm ? 2 : 0));
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<uint16_t> q_bf16(static_cast<size_t>(M) * n_q * hd);
    std::vector<float> q_f32(q_bf16.size());
    for (size_t i = 0; i < q_bf16.size(); ++i) {
        q_bf16[i] = ult::f32_to_bf16(dist(rng));
        q_f32[i] = ult::bf16_to_f32(q_bf16[i]);
    }
    std::vector<float> qn_w(hd, 1.0f);
    std::vector<float2> rope(static_cast<size_t>(max_ctx) * (hd / 2));
    if (use_qnorm) {
        for (int d = 0; d < hd; ++d) qn_w[d] = 0.7f + 0.6f * (static_cast<float>(d) / hd);
        for (int p = 0; p < max_ctx; ++p) {
            for (int d = 0; d < hd / 2; ++d) {
                const float ang = static_cast<float>(p) * std::pow(10000.0f, -2.0f * d / hd);
                rope[static_cast<size_t>(p) * (hd / 2) + d] = make_float2(std::cos(ang), std::sin(ang));
            }
        }
        for (int m = 0; m < M; ++m) {
            const int p = base_pos + m;
            for (int qh = 0; qh < n_q; ++qh) {
                float* qp = q_f32.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
                double sq = 0.0;
                for (int d = 0; d < hd; ++d) sq += static_cast<double>(qp[d]) * qp[d];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hd) + eps);
                std::vector<float> tmp(hd);
                for (int d = 0; d < hd; ++d) tmp[d] = qp[d] * inv * qn_w[d];
                for (int d = 0; d < hd / 2; ++d) {
                    const float2 cs = rope[static_cast<size_t>(p) * (hd / 2) + d];
                    qp[d]          = tmp[d] * cs.x - tmp[d + 32] * cs.y;
                    qp[d + 32]     = tmp[d] * cs.y + tmp[d + 32] * cs.x;
                }
            }
        }
    }

    const size_t kv_toks = static_cast<size_t>(n_kv) * max_ctx;
    std::vector<int8_t> k_q8(kv_toks * hd), v_q8(kv_toks * hd);
    std::vector<uint16_t> k_sc(kv_toks), v_sc(kv_toks);
    std::vector<float> k_f32(kv_toks * hd), v_f32(kv_toks * hd);
    for (size_t t = 0; t < kv_toks; ++t) {
        const float ks = 0.008f + 0.004f * (t & 7), vs = 0.008f + 0.004f * ((t + 3) & 7);
        k_sc[t] = ult::f32_to_f16(ks);
        v_sc[t] = ult::f32_to_f16(vs);
        const float ksf = ult::f16_to_f32(k_sc[t]), vsf = ult::f16_to_f32(v_sc[t]);
        for (int d = 0; d < hd; ++d) {
            const int8_t kb = static_cast<int8_t>(((t * 13 + d * 7) % 127) - 63);
            const int8_t vb = static_cast<int8_t>(((t * 17 + d * 11) % 127) - 63);
            k_q8[t * hd + d] = kb; v_q8[t * hd + d] = vb;
            k_f32[t * hd + d] = ksf * kb; v_f32[t * hd + d] = vsf * vb;
        }
    }
    std::vector<uint16_t> gate_bf16(static_cast<size_t>(M) * n_q, ult::f32_to_bf16(0.0f));
    std::vector<float> gate_f32(gate_bf16.size(), 1.0f);
    if (use_gate) {
        for (size_t i = 0; i < gate_bf16.size(); ++i) {
            gate_bf16[i] = ult::f32_to_bf16(dist(rng) * 2.0f);
            gate_f32[i] = 1.0f / (1.0f + std::exp(-ult::bf16_to_f32(gate_bf16[i])));
        }
    }

    /* Spot-check 64 rows spread across tile boundaries + tail to keep runtime fast */
    std::vector<int> check_rows;
    for (int r = 0; r < M; r += 31) check_rows.push_back(r);
    if (check_rows.back() != M - 1) check_rows.push_back(M - 1);

    const size_t n_q8 = static_cast<size_t>(M) * n_q * (hd / 32);
    uint16_t *dq = nullptr, *dks = nullptr, *dvs = nullptr, *dg = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr;
    float* dqn = nullptr; float2* drope = nullptr;
    BlockQ8_1* dout = nullptr;
    cudaMalloc(&dq, q_bf16.size() * 2);
    cudaMalloc(&dkq, k_q8.size()); cudaMalloc(&dvq, v_q8.size());
    cudaMalloc(&dks, k_sc.size() * 2); cudaMalloc(&dvs, v_sc.size() * 2);
    cudaMalloc(&dout, n_q8 * sizeof(BlockQ8_1));
    cudaMemcpy(dq, q_bf16.data(), q_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkq, k_q8.data(), k_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dvq, v_q8.data(), v_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dks, k_sc.data(), k_sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, v_sc.data(), v_sc.size() * 2, cudaMemcpyHostToDevice);
    if (use_gate) { cudaMalloc(&dg, gate_bf16.size() * 2); cudaMemcpy(dg, gate_bf16.data(), gate_bf16.size() * 2, cudaMemcpyHostToDevice); }
    if (use_qnorm) {
        cudaMalloc(&dqn, qn_w.size() * 4); cudaMemcpy(dqn, qn_w.data(), qn_w.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&drope, rope.size() * sizeof(float2)); cudaMemcpy(drope, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice);
    }
    const bool ok_l = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(
        dq, dkq, dvq, dks, dvs, dg, dout, base_pos, max_ctx, n_q, n_kv, hd, swa, scale, M, nullptr, 0, 0, dqn, drope, eps);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> h_out(n_q8);
    cudaMemcpy(h_out.data(), dout, n_q8 * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (dg) cudaFree(dg);
    if (dqn) cudaFree(dqn);
    if (drope) cudaFree(drope);
    if (!ok_l || err != cudaSuccess) return false;

    std::vector<float> got_all;
    dequant_q8_1(h_out, got_all);
    std::vector<float> sub_got, sub_ref;
    sub_got.reserve(check_rows.size() * n_q * hd);
    sub_ref.reserve(check_rows.size() * n_q * hd);
    for (int m : check_rows) {
        const int seq_len = base_pos + m + 1;
        const int t_lo = (swa > 0 && seq_len > swa) ? (seq_len - swa) : 0;
        for (int qh = 0; qh < n_q; ++qh) {
            const int kvh = qh / g_ratio;
            const float* qp = q_f32.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
            std::vector<double> scores(seq_len - t_lo);
            double mx = -1e300;
            for (int t = t_lo; t < seq_len; ++t) {
                const float* kp = k_f32.data() + (static_cast<size_t>(kvh) * max_ctx + t) * hd;
                double s = 0.0;
                for (int d = 0; d < hd; ++d) s += qp[d] * kp[d];
                s *= scale; scores[t - t_lo] = s; if (s > mx) mx = s;
            }
            double denom = 0.0;
            for (double& s : scores) { s = std::exp(s - mx); denom += s; }
            const double mult = (denom > 0.0 ? 1.0 / denom : 0.0) * gate_f32[static_cast<size_t>(m) * n_q + qh];
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int t = t_lo; t < seq_len; ++t) acc += scores[t - t_lo] * v_f32[(static_cast<size_t>(kvh) * max_ctx + t) * hd + d];
                sub_ref.push_back(static_cast<float>(acc * mult));
                sub_got.push_back(got_all[(static_cast<size_t>(m) * n_q + qh) * hd + d]);
            }
        }
    }
    const double cos = cosine_f32(sub_got, sub_ref);
    std::printf("  [w46 flash_q8 hd=64 gqa2 M=%d base=%d swa=%d gate=%d qn=%d] cos=%.6f\n",
                M, base_pos, swa, use_gate ? 1 : 0, use_qnorm ? 1 : 0, cos);
    return cos >= 0.999;
}

void run_wave46_exact_tests(int& pass, int& fail) {
    bool ok_lm = true;
    for (int K : {1024, 2048}) {
        for (int M : {9, 13, 16}) {
            ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, K, M, false);
        }
    }
    ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, 2048, 16, true);
    ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, 1024, 16, true);
    check_op(ok_lm, "wave46_lm_head_m16_fused_exact_and_100launch_stress", pass, fail);

    bool ok_fa = true;
    ok_fa = ok_fa && run_flash_tc_case(16, 8, 64, 1024, 0, 1024, 0, false);
    ok_fa = ok_fa && run_flash_tc_case(16, 8, 64, 1037, 0, 1037, 256, true);
    ok_fa = ok_fa && run_wave46_flash_hd64_q8_gqa2_case(1024, 0, 0, false, false);
    ok_fa = ok_fa && run_wave46_flash_hd64_q8_gqa2_case(1037, 0, 256, true, true);
    check_op(ok_fa, "wave46_flash_tc_hd64_gqa_loop2_exact", pass, fail);
}

/* =========================================================================
 * Wave 47 (v0.2.47): Fused M<=8 LM-Head Stage 2 (47A/47B reverted per A/B)
 * ========================================================================= */
void run_wave47_exact_tests(int& pass, int& fail) {
    bool ok_lm = true;
    for (int K : {1024, 2048}) {
        for (int M : {1, 2, 4, 5, 7, 8}) {
            ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, K, M, false);
        }
    }
    ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, 2048, 4, true);
    ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, 2048, 8, true);
    ok_lm = ok_lm && run_wave46_lm_head_fused_case(8197, 1024, 8, true);
    check_op(ok_lm, "wave47_lm_head_m4_m8_fused_exact_and_100launch_stress", pass, fail);
}

/* =========================================================================
 * Wave 48 (v0.2.48): Shared-bk HD=64 FlashAttn, ctx2048 Q8_0 HD=128 & 48E ALU
 * ========================================================================= */
void run_wave48_exact_tests(int& pass, int& fail) {
    bool ok_hd64 = true;
    ok_hd64 = ok_hd64 && run_flash_tc_case(16, 8, 64, 1024, 0, 1024, 0, false);
    ok_hd64 = ok_hd64 && run_flash_tc_case(16, 8, 64, 1037, 0, 1037, 256, true);
    ok_hd64 = ok_hd64 && run_flash_tc_case(16, 8, 64, 2048, 0, 2048, 0, true);
    ok_hd64 = ok_hd64 && run_wave46_flash_hd64_q8_gqa2_case(1024, 0, 0, false, false);
    ok_hd64 = ok_hd64 && run_wave46_flash_hd64_q8_gqa2_case(1037, 0, 256, true, true);
    ok_hd64 = ok_hd64 && run_wave46_flash_hd64_q8_gqa2_case(2048, 0, 0, true, false);
    check_op(ok_hd64, "wave48_flash_tc_hd64_shared_bk_and_tanh_gate_exact", pass, fail);
}

/* =========================================================================
 * Wave 50 (v0.2.50): HD=64 hoist + HD=128 Q8Kv kQHeads=2 (tag 9, G=2)
 * ========================================================================= */
void run_wave50_exact_tests(int& pass, int& fail) {
    bool ok = true;
    ok = ok && run_wave46_flash_hd64_q8_gqa2_case(1024, 512, 256, true, true);
    /* Exercise kQHeads=2 fallback (n_q=8, n_kv=4 -> G=2, G%4!=0, tag 9) */
    constexpr int n_q = 8, n_kv = 4, hd = 128, M = 256, g_ratio = 2;
    const int max_ctx = M;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(50901u);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<uint16_t> q_bf16(static_cast<size_t>(M) * n_q * hd);
    std::vector<float> q_f32(q_bf16.size());
    for (size_t i = 0; i < q_bf16.size(); ++i) { q_bf16[i] = ult::f32_to_bf16(dist(rng)); q_f32[i] = ult::bf16_to_f32(q_bf16[i]); }
    const size_t kv_toks = static_cast<size_t>(n_kv) * max_ctx;
    std::vector<int8_t> k_q8(kv_toks * hd), v_q8(kv_toks * hd);
    std::vector<uint16_t> k_sc(kv_toks), v_sc(kv_toks);
    std::vector<float> k_f32(kv_toks * hd), v_f32(kv_toks * hd);
    for (size_t t = 0; t < kv_toks; ++t) {
        k_sc[t] = ult::f32_to_f16(0.01f + 0.002f * (t & 7));
        v_sc[t] = ult::f32_to_f16(0.01f + 0.002f * ((t + 5) & 7));
        const float ksf = ult::f16_to_f32(k_sc[t]), vsf = ult::f16_to_f32(v_sc[t]);
        for (int d = 0; d < hd; ++d) {
            const int8_t kb = static_cast<int8_t>(((t * 13 + d * 7) % 127) - 63);
            const int8_t vb = static_cast<int8_t>(((t * 17 + d * 11) % 127) - 63);
            k_q8[t * hd + d] = kb; v_q8[t * hd + d] = vb;
            k_f32[t * hd + d] = ksf * kb; v_f32[t * hd + d] = vsf * vb;
        }
    }
    const size_t n_q8 = static_cast<size_t>(M) * n_q * (hd / 32);
    uint16_t *dq = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr; BlockQ8_1* dout = nullptr;
    cudaMalloc(&dq, q_bf16.size() * 2); cudaMalloc(&dkq, k_q8.size()); cudaMalloc(&dvq, v_q8.size());
    cudaMalloc(&dks, k_sc.size() * 2); cudaMalloc(&dvs, v_sc.size() * 2); cudaMalloc(&dout, n_q8 * sizeof(BlockQ8_1));
    cudaMemcpy(dq, q_bf16.data(), q_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkq, k_q8.data(), k_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dvq, v_q8.data(), v_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dks, k_sc.data(), k_sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvs, v_sc.data(), v_sc.size() * 2, cudaMemcpyHostToDevice);
    const bool ok_l = ult::runtime::ops::launch_gqa_prefill_flash_q8_q8_1(
        dq, dkq, dvq, dks, dvs, nullptr, dout, 0, max_ctx, n_q, n_kv, hd, 0, scale, M, nullptr);
    const cudaError_t err = cudaDeviceSynchronize();
    std::vector<BlockQ8_1> h_out(n_q8);
    cudaMemcpy(h_out.data(), dout, n_q8 * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (!ok_l || err != cudaSuccess) { ok = false; }
    else {
        std::vector<float> got_all, sub_got, sub_ref;
        dequant_q8_1(h_out, got_all);
        for (int m = 0; m < M; m += 19) {
            for (int qh = 0; qh < n_q; ++qh) {
                const int kvh = qh / g_ratio;
                const float* qp = q_f32.data() + (static_cast<size_t>(m) * n_q + qh) * hd;
                std::vector<double> sc(m + 1); double mx = -1e300;
                for (int t = 0; t <= m; ++t) {
                    const float* kp = k_f32.data() + (static_cast<size_t>(kvh) * max_ctx + t) * hd;
                    double s = 0.0; for (int d = 0; d < hd; ++d) s += qp[d] * kp[d];
                    s *= scale; sc[t] = s; if (s > mx) mx = s;
                }
                double dn = 0.0; for (double& s : sc) { s = std::exp(s - mx); dn += s; }
                const double inv = dn > 0.0 ? 1.0 / dn : 0.0;
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= m; ++t) acc += sc[t] * v_f32[(static_cast<size_t>(kvh) * max_ctx + t) * hd + d];
                    sub_ref.push_back(static_cast<float>(acc * inv));
                    sub_got.push_back(got_all[(static_cast<size_t>(m) * n_q + qh) * hd + d]);
                }
            }
        }
        const double cos = cosine_f32(sub_got, sub_ref);
        std::printf("  [w50d flash_q8 hd=128 kQHeads=2 G=2 M=%d] cos=%.6f\n", M, cos);
        ok = ok && (cos >= 0.999);
    }
    check_op(ok, "wave50_flash_tc_hd64_hoist_and_hd128_kqheads2_exact", pass, fail);
}
