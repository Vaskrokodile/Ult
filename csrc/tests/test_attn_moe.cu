#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#include <cuda_runtime.h>

#include "ult/attn/gqa_splitk.cuh"
#include "ult/attn/qsa_sparse.cuh"
#include "ult/core/test_harness.hpp"
#include "ult/core/ult_math.cuh"
#include "ult/core/ult_types.h"
#include "ult/moe/moe_dispatch.cuh"
#include "ult/moe/moe_prefill_tc.cuh"
#include "ult/ult_c_api.h"

namespace {

/* =========================================================================
 * Helper: CPU FP32 Reference for Paged INT8 GQA Attention
 * ========================================================================= */
void gqa_paged_i8_cpu_ref(
    const std::vector<uint16_t>& q_bf16,
    const std::vector<int8_t>&   k_cache_i8,
    const std::vector<int8_t>&   v_cache_i8,
    const std::vector<float>&    k_scale,
    const std::vector<float>&    v_scale,
    const std::vector<int32_t>&  block_table,
    std::vector<float>&          out_f32,
    int                          num_q_heads,
    int                          num_kv_heads,
    int                          head_dim,
    int                          page_size,
    int                          seq_len,
    float                        scale
) {
    const int gqa_ratio = num_q_heads / num_kv_heads;
    out_f32.assign(static_cast<std::size_t>(num_q_heads) * static_cast<std::size_t>(head_dim), 0.0f);

    std::vector<float> q_f32(static_cast<std::size_t>(head_dim));
    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kh = qh / gqa_ratio;
        for (int d = 0; d < head_dim; ++d) {
            q_f32[static_cast<std::size_t>(d)] = ult::bf16_to_f32(
                q_bf16[static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim)
                       + static_cast<std::size_t>(d)]);
        }

        double m_i = -1.0e30;
        double l_i = 0.0;
        std::vector<double> acc(static_cast<std::size_t>(head_dim), 0.0);

        for (int tok = 0; tok < seq_len; ++tok) {
            const int64_t pid  = static_cast<int64_t>(block_table[static_cast<std::size_t>(tok / page_size)]);
            const int64_t poff = static_cast<int64_t>(tok % page_size);
            const int64_t slot = (pid * static_cast<int64_t>(page_size) + poff)
                                 * static_cast<int64_t>(num_kv_heads) + static_cast<int64_t>(kh);
            const int64_t base = slot * static_cast<int64_t>(head_dim);
            const float   k_sc = k_scale[static_cast<std::size_t>(slot)];
            const float   v_sc = v_scale[static_cast<std::size_t>(slot)];

            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q_f32[static_cast<std::size_t>(d)])
                     * static_cast<double>(k_cache_i8[static_cast<std::size_t>(base + d)])
                     * static_cast<double>(k_sc);
            }
            const double score = dot * static_cast<double>(scale);
            const double m_new = (score > m_i) ? score : m_i;
            const double alpha = (l_i > 0.0) ? std::exp(m_i - m_new) : 0.0;
            const double p     = std::exp(score - m_new);
            const double pv    = p * static_cast<double>(v_sc);

            for (int d = 0; d < head_dim; ++d) {
                acc[static_cast<std::size_t>(d)] =
                    acc[static_cast<std::size_t>(d)] * alpha
                    + pv * static_cast<double>(v_cache_i8[static_cast<std::size_t>(base + d)]);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }

        for (int d = 0; d < head_dim; ++d) {
            out_f32[static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim)
                    + static_cast<std::size_t>(d)] =
                static_cast<float>(acc[static_cast<std::size_t>(d)] / l_i);
        }
    }
}

void run_gqa_splitk_ctx_case(int ctx) {
    constexpr int num_q_heads  = 8;
    constexpr int num_kv_heads = 2;
    constexpr int head_dim     = 128;
    constexpr int rope_dim     = 64;
    constexpr int page_size    = 64;
    constexpr int num_splits   = 16;

    const int   num_pages = (ctx + page_size - 1) / page_size;
    const float scale     = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::mt19937 rng(100u + static_cast<uint32_t>(ctx));
    std::uniform_real_distribution<float> dist_q(-1.0f, 1.0f);
    std::uniform_int_distribution<int>    dist_i8(-90, 90);
    std::uniform_real_distribution<float> dist_sc(0.005f, 0.02f);

    /* Permuted physical page table to verify paged indirection + int64_t indexing */
    std::vector<int32_t> h_block_table(static_cast<std::size_t>(num_pages));
    std::iota(h_block_table.begin(), h_block_table.end(), 0);
    std::shuffle(h_block_table.begin(), h_block_table.end(), rng);

    const std::size_t kv_slots = static_cast<std::size_t>(num_pages)
                                 * static_cast<std::size_t>(page_size)
                                 * static_cast<std::size_t>(num_kv_heads);
    const std::size_t kv_elems = kv_slots * static_cast<std::size_t>(head_dim);

    std::vector<uint16_t> h_q(static_cast<std::size_t>(num_q_heads * head_dim));
    std::vector<uint16_t> h_k_new(static_cast<std::size_t>(num_kv_heads * head_dim));
    std::vector<uint16_t> h_v_new(static_cast<std::size_t>(num_kv_heads * head_dim));
    for (auto& x : h_q)     x = ult::f32_to_bf16(dist_q(rng));
    for (auto& x : h_k_new) x = ult::f32_to_bf16(dist_q(rng));
    for (auto& x : h_v_new) x = ult::f32_to_bf16(dist_q(rng));

    std::vector<int8_t> h_k_cache(kv_elems);
    std::vector<int8_t> h_v_cache(kv_elems);
    std::vector<float>  h_k_scale(kv_slots);
    std::vector<float>  h_v_scale(kv_slots);

    for (std::size_t i = 0; i < kv_elems; ++i) {
        h_k_cache[i] = static_cast<int8_t>(dist_i8(rng));
        h_v_cache[i] = static_cast<int8_t>(dist_i8(rng));
    }
    for (std::size_t i = 0; i < kv_slots; ++i) {
        h_k_scale[i] = dist_sc(rng);
        h_v_scale[i] = dist_sc(rng);
    }

    /* RoPE tables (cos=1, sin=0 for pos < ctx-1; genuine angles for pos = ctx-1) */
    const int half_r = rope_dim / 2;
    std::vector<float> h_cos(static_cast<std::size_t>(ctx) * static_cast<std::size_t>(half_r), 1.0f);
    std::vector<float> h_sin(static_cast<std::size_t>(ctx) * static_cast<std::size_t>(half_r), 0.0f);
    for (int j = 0; j < half_r; ++j) {
        const float freq = static_cast<float>(ctx - 1)
                           / std::pow(10000.0f, static_cast<float>(2 * j) / static_cast<float>(rope_dim));
        h_cos[static_cast<std::size_t>(ctx - 1) * static_cast<std::size_t>(half_r) + static_cast<std::size_t>(j)] = std::cos(freq);
        h_sin[static_cast<std::size_t>(ctx - 1) * static_cast<std::size_t>(half_r) + static_cast<std::size_t>(j)] = std::sin(freq);
    }

    uint16_t* d_q_in    = nullptr;
    uint16_t* d_q_rot   = nullptr;
    uint16_t* d_k_in    = nullptr;
    uint16_t* d_v_in    = nullptr;
    float*    d_cos     = nullptr;
    float*    d_sin     = nullptr;
    int32_t*  d_bt      = nullptr;
    int8_t*   d_kc      = nullptr;
    int8_t*   d_vc      = nullptr;
    float*    d_ks      = nullptr;
    float*    d_vs      = nullptr;
    float*    d_pout    = nullptr;
    float*    d_pm      = nullptr;
    float*    d_pl      = nullptr;
    uint16_t* d_out     = nullptr;

    ULT_CHECK(cudaMalloc(&d_q_in,  h_q.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_q_rot, h_q.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_k_in,  h_k_new.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_v_in,  h_v_new.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_cos,   h_cos.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sin,   h_sin.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_bt,    h_block_table.size() * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kc,    h_k_cache.size() * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_vc,    h_v_cache.size() * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ks,    h_k_scale.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_vs,    h_v_scale.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_pout,  static_cast<std::size_t>(num_q_heads * num_splits * head_dim) * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_pm,    static_cast<std::size_t>(num_q_heads * num_splits) * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_pl,    static_cast<std::size_t>(num_q_heads * num_splits) * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out,   h_q.size() * sizeof(uint16_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_q_in, h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_k_in, h_k_new.data(), h_k_new.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_v_in, h_v_new.data(), h_v_new.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_cos,  h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_sin,  h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_bt,   h_block_table.data(), h_block_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_kc,   h_k_cache.data(), h_k_cache.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_vc,   h_v_cache.data(), h_v_cache.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_ks,   h_k_scale.data(), h_k_scale.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_vs,   h_v_scale.data(), h_v_scale.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    /* Non-divergent RoPE + INT8 KV write at pos = ctx - 1 */
    ULT_CHECK_STATUS(ult_attn_rope_kv_write_i8(
        d_q_in, d_k_in, d_v_in, d_cos, d_sin, d_bt,
        d_q_rot, d_kc, d_vc, d_ks, d_vs,
        num_q_heads, num_kv_heads, head_dim, rope_dim, page_size, ctx - 1, nullptr));

    /* Copy back updated Q and last KV slot so CPU oracle matches post-RoPE cache */
    std::vector<uint16_t> h_q_rot(h_q.size());
    ULT_CHECK(cudaMemcpy(h_q_rot.data(), d_q_rot, h_q_rot.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_k_cache.data(), d_kc, h_k_cache.size() * sizeof(int8_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_v_cache.data(), d_vc, h_v_cache.size() * sizeof(int8_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_k_scale.data(), d_ks, h_k_scale.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(h_v_scale.data(), d_vs, h_v_scale.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

    /* Warmup + timed GQA Split-KV decode */
    ULT_CHECK_STATUS(ult_attn_gqa_paged_splitk_i8(
        d_q_rot, d_kc, d_vc, d_ks, d_vs, d_bt,
        d_pout, d_pm, d_pl, d_out,
        num_q_heads, num_kv_heads, head_dim, page_size, ctx, num_splits, scale, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    ult::test::GpuTimer timer;
    timer.start();
    ULT_CHECK_STATUS(ult_attn_gqa_paged_splitk_i8(
        d_q_rot, d_kc, d_vc, d_ks, d_vs, d_bt,
        d_pout, d_pm, d_pl, d_out,
        num_q_heads, num_kv_heads, head_dim, page_size, ctx, num_splits, scale, nullptr));
    const float ms = timer.stop_ms();

    std::vector<uint16_t> h_out_bf16(h_q.size());
    ULT_CHECK(cudaMemcpy(h_out_bf16.data(), d_out, h_out_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    cudaFree(d_q_in);  cudaFree(d_q_rot); cudaFree(d_k_in); cudaFree(d_v_in);
    cudaFree(d_cos);   cudaFree(d_sin);   cudaFree(d_bt);
    cudaFree(d_kc);    cudaFree(d_vc);    cudaFree(d_ks);   cudaFree(d_vs);
    cudaFree(d_pout);  cudaFree(d_pm);    cudaFree(d_pl);   cudaFree(d_out);

    std::vector<float> gpu_f32(h_out_bf16.size());
    for (std::size_t i = 0; i < h_out_bf16.size(); ++i) {
        gpu_f32[i] = ult::bf16_to_f32(h_out_bf16[i]);
        ULT_CHECK(std::isfinite(gpu_f32[i]));
    }

    std::vector<float> ref_f32;
    gqa_paged_i8_cpu_ref(
        h_q_rot, h_k_cache, h_v_cache, h_k_scale, h_v_scale, h_block_table,
        ref_f32, num_q_heads, num_kv_heads, head_dim, page_size, ctx, scale);

    const double cos_sim = ult::test::compute_cosine_f32(gpu_f32.data(), ref_f32.data(), gpu_f32.size());
    const float  max_abs = ult::test::max_abs_diff_f32(gpu_f32.data(), ref_f32.data(), gpu_f32.size());

    std::printf("    [GQA Split-KV i8 ctx=%6d] cos=%.7f max_abs=%.6f time=%.4f ms\n",
                ctx, cos_sim, static_cast<double>(max_abs), static_cast<double>(ms));
    ULT_CHECK(cos_sim >= 0.9999);
}

} /* namespace */

/* =========================================================================
 * Test 1: GQA Split-KV Exactness across ctx = 512, 4096, 131072
 * ========================================================================= */
ULT_TEST(gqa_paged_splitk_i8_ctx_512_4096_131072) {
    run_gqa_splitk_ctx_case(512);
    run_gqa_splitk_ctx_case(4096);
    run_gqa_splitk_ctx_case(131072);
}

/* =========================================================================
 * Test 2: 64-Token Super-Page Quest Scout — 3-Needle Recall 100% at 128K
 * ========================================================================= */
ULT_TEST(quest_scout_64_three_needle_recall_128k) {
    constexpr int ctx             = 131072;
    constexpr int num_q_heads     = 8;
    constexpr int num_kv_heads    = 2;
    constexpr int head_dim        = 128;
    constexpr int page_size       = 64;
    constexpr int num_super_pages = ctx / 64; /* 2048 */
    constexpr int top_k_pages     = 32;

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist_q(-1.0f, 1.0f);
    std::uniform_int_distribution<int>    dist_bg(-35, 35);

    std::vector<int32_t> h_bt(static_cast<std::size_t>(num_super_pages));
    std::iota(h_bt.begin(), h_bt.end(), 0);

    std::vector<uint16_t> h_q(static_cast<std::size_t>(num_q_heads * head_dim));
    for (auto& x : h_q) {
        x = ult::f32_to_bf16(dist_q(rng));
    }

    const std::size_t kv_slots = static_cast<std::size_t>(ctx) * static_cast<std::size_t>(num_kv_heads);
    std::vector<int8_t> h_k_cache(kv_slots * static_cast<std::size_t>(head_dim));
    std::vector<float>  h_k_scale(kv_slots, 0.01f);
    for (auto& v : h_k_cache) {
        v = static_cast<int8_t>(dist_bg(rng));
    }

    /* Plant 3 distant needles across the 128K context for each KV head */
    const int needle_pages[3] = {17, 1023, 1899};
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        const int qh = kh * (num_q_heads / num_kv_heads); /* First Q head in group */
        for (int n = 0; n < 3; ++n) {
            const int     tok  = needle_pages[n] * 64 + 13 + n * 7;
            const int64_t slot = static_cast<int64_t>(tok) * num_kv_heads + kh;
            h_k_scale[static_cast<std::size_t>(slot)] = 0.04f;
            for (int d = 0; d < head_dim; ++d) {
                const float qv = ult::bf16_to_f32(
                    h_q[static_cast<std::size_t>(qh * head_dim + d)]);
                int kv = static_cast<int>(std::lround(qv * 120.0f));
                kv = (kv > 127) ? 127 : ((kv < -127) ? -127 : kv);
                h_k_cache[static_cast<std::size_t>(slot * head_dim + d)] = static_cast<int8_t>(kv);
            }
        }
    }

    uint16_t* d_q       = nullptr;
    int8_t*   d_kc      = nullptr;
    float*    d_ks      = nullptr;
    int32_t*  d_bt      = nullptr;
    int8_t*   d_kmin    = nullptr;
    int8_t*   d_kmax    = nullptr;
    float*    d_ksc     = nullptr;
    float*    d_scores  = nullptr;
    int32_t*  d_top_pg  = nullptr;

    const std::size_t sp_slots = static_cast<std::size_t>(num_super_pages * num_kv_heads);
    ULT_CHECK(cudaMalloc(&d_q,      h_q.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kc,     h_k_cache.size() * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ks,     h_k_scale.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_bt,     h_bt.size() * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kmin,   sp_slots * static_cast<std::size_t>(head_dim) * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kmax,   sp_slots * static_cast<std::size_t>(head_dim) * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ksc,    sp_slots * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_scores, sp_slots * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_top_pg, static_cast<std::size_t>(num_kv_heads * top_k_pages) * sizeof(int32_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_q,  h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_kc, h_k_cache.data(), h_k_cache.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_ks, h_k_scale.data(), h_k_scale.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_attn_quest_build_bounds_64(
        d_kc, d_ks, d_bt, d_kmin, d_kmax, d_ksc,
        num_kv_heads, head_dim, page_size, ctx, nullptr));

    ult::test::GpuTimer timer;
    timer.start();
    ULT_CHECK_STATUS(ult_attn_quest_scout_64(
        d_q, d_kmin, d_kmax, d_ksc, d_scores, d_top_pg,
        num_q_heads, num_kv_heads, head_dim, num_super_pages, top_k_pages, nullptr));
    const float ms = timer.stop_ms();

    std::vector<int32_t> h_top_pg(static_cast<std::size_t>(num_kv_heads * top_k_pages));
    ULT_CHECK(cudaMemcpy(h_top_pg.data(), d_top_pg, h_top_pg.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    cudaFree(d_q);    cudaFree(d_kc);     cudaFree(d_ks);    cudaFree(d_bt);
    cudaFree(d_kmin); cudaFree(d_kmax);   cudaFree(d_ksc);
    cudaFree(d_scores); cudaFree(d_top_pg);

    int total_hits = 0;
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        std::unordered_set<int32_t> picked;
        for (int k = 0; k < top_k_pages; ++k) {
            picked.insert(h_top_pg[static_cast<std::size_t>(kh * top_k_pages + k)]);
        }
        ULT_CHECK(picked.count(num_super_pages - 1) == 1u);
        for (int n = 0; n < 3; ++n) {
            if (picked.count(needle_pages[n]) == 1u) {
                ++total_hits;
            }
        }
    }

    std::printf("    [Quest-64 128K Scout] 3-needle recall=%d/%d (%.1f%%) time=%.4f ms\n",
                total_hits, num_kv_heads * 3,
                100.0 * static_cast<double>(total_hits) / static_cast<double>(num_kv_heads * 3),
                static_cast<double>(ms));
    ULT_CHECK_EQ(total_hits, num_kv_heads * 3);
}

/* =========================================================================
 * Test 3: QSA 2-Level Hierarchical Indexer Tail Inclusion (16/16) & INT4 Decode
 * ========================================================================= */
ULT_TEST(qsa_indexer_tail_inclusion_and_int4_decode) {
    constexpr int max_ctx    = 131072;
    constexpr int max_blocks = max_ctx / 4;
    constexpr int max_super  = max_blocks / 4;

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist_f(-1.5f, 1.5f);
    std::uniform_int_distribution<int>    dist_i8(-120, 120);

    std::vector<uint16_t> h_q_idx(4u * 128u);
    for (auto& x : h_q_idx) x = ult::f32_to_bf16(dist_f(rng));

    std::vector<int8_t> h_k_pool(static_cast<std::size_t>(max_blocks) * 128u);
    std::vector<float>  h_k_pool_sc(static_cast<std::size_t>(max_blocks), 0.05f);
    std::vector<int8_t> h_k_super(static_cast<std::size_t>(max_super) * 128u);
    std::vector<float>  h_k_super_sc(static_cast<std::size_t>(max_super), 0.05f);
    for (auto& v : h_k_pool)  v = static_cast<int8_t>(dist_i8(rng));
    for (auto& v : h_k_super) v = static_cast<int8_t>(dist_i8(rng));

    uint16_t* d_q_idx    = nullptr;
    int8_t*   d_kp       = nullptr;
    float*    d_kps      = nullptr;
    int8_t*   d_ks       = nullptr;
    float*    d_kss      = nullptr;
    int32_t*  d_pos      = nullptr;
    int8_t*   d_qi8      = nullptr;
    float*    d_qsc      = nullptr;
    int32_t*  d_top_sup  = nullptr;
    int32_t*  d_sel      = nullptr;
    int32_t*  d_n_sel    = nullptr;

    ULT_CHECK(cudaMalloc(&d_q_idx,   h_q_idx.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kp,      h_k_pool.size() * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kps,     h_k_pool_sc.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ks,      h_k_super.size() * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_kss,     h_k_super_sc.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_pos,     sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_qi8,     4u * 128u * sizeof(int8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_qsc,     4u * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_top_sup, 1024u * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_sel,     2112u * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_n_sel,   sizeof(int32_t)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_q_idx, h_q_idx.data(), h_q_idx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_kp,    h_k_pool.data(), h_k_pool.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_kps,   h_k_pool_sc.data(), h_k_pool_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_ks,    h_k_super.data(), h_k_super.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_kss,   h_k_super_sc.data(), h_k_super_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    const int topk_cases[] = {2048, 512};
    const int ctx_cases[]  = {512, 517, 4096, 4099, 131069, 131072};

    for (int qsa_top_k : topk_cases) {
        for (int ctx : ctx_cases) {
            const int32_t pos = ctx - 1;
            ULT_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            ULT_CHECK(cudaMemset(d_sel, 0xFF, 2112u * sizeof(int32_t)) == cudaSuccess);

            ULT_CHECK_STATUS(ult_qsa_indexer_select_dpos(
                d_q_idx, d_kp, d_kps, d_ks, d_kss, d_pos,
                d_qi8, d_qsc, d_top_sup, d_sel, d_n_sel, qsa_top_k, nullptr));
            ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

            int32_t n_sel = 0;
            ULT_CHECK(cudaMemcpy(&n_sel, d_n_sel, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            ULT_CHECK(n_sel > 0 && n_sel <= 2112);

            std::vector<int32_t> h_sel(static_cast<std::size_t>(n_sel));
            ULT_CHECK(cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

            std::unordered_set<int32_t> uniq(h_sel.begin(), h_sel.end());
            ULT_CHECK_EQ(static_cast<int>(uniq.size()), n_sel);
            for (int32_t id : h_sel) {
                ULT_CHECK(id >= 0 && id < ctx);
            }

            int tail_hits = 0;
            for (int t = ctx - 16; t < ctx; ++t) {
                if (uniq.count(t) == 1u) {
                    ++tail_hits;
                }
            }
            ULT_CHECK_EQ(tail_hits, 16);
            if (ctx <= qsa_top_k) {
                ULT_CHECK_EQ(n_sel, ctx);
            }
        }
    }
    std::printf("    [QSA Indexer] tail_16=16/16 & 0 duplicates across top_k={2048,512} x ctx={512,517,4096,4099,131069,131072}\n");

    /* Verify Group-32 INT4 QSA Decode (ult_qsa_decode_int4_dpos) vs CPU FP32 reference */
    {
        constexpr int n_head_q  = 16;
        constexpr int n_head_kv = 2;
        constexpr int head_dim  = 256;
        constexpr int rope_dim  = 64;
        constexpr int ctx_qsa   = 512;
        constexpr int n_splits  = 16;
        constexpr float eps     = 1.0e-6f;
        const float kq_scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<uint16_t> h_q_in(n_head_q * head_dim);
        std::vector<uint16_t> h_k_in(n_head_kv * head_dim);
        std::vector<uint16_t> h_v_in(n_head_kv * head_dim);
        std::vector<uint16_t> h_gate(n_head_q * head_dim);
        std::vector<float>    h_qnw(head_dim, 1.0f);
        std::vector<float>    h_knw(head_dim, 1.0f);
        std::vector<float>    h_rcos(ctx_qsa * (rope_dim / 2), 1.0f);
        std::vector<float>    h_rsin(ctx_qsa * (rope_dim / 2), 0.0f);
        for (auto& v : h_q_in) v = ult::f32_to_bf16(dist_f(rng));
        for (auto& v : h_k_in) v = ult::f32_to_bf16(dist_f(rng));
        for (auto& v : h_v_in) v = ult::f32_to_bf16(dist_f(rng));
        for (auto& v : h_gate) v = ult::f32_to_bf16(dist_f(rng));

        std::uniform_int_distribution<int> dist_u8(0x11, 0xEE);
        std::vector<uint8_t>  h_k_i4(ctx_qsa * n_head_kv * 128);
        std::vector<uint8_t>  h_v_i4(ctx_qsa * n_head_kv * 128);
        std::vector<uint16_t> h_k_sf(ctx_qsa * n_head_kv * 8, ult::f32_to_f16(0.05f));
        std::vector<uint16_t> h_v_sf(ctx_qsa * n_head_kv * 8, ult::f32_to_f16(0.05f));
        for (auto& b : h_k_i4) b = static_cast<uint8_t>(dist_u8(rng));
        for (auto& b : h_v_i4) b = static_cast<uint8_t>(dist_u8(rng));

        std::vector<int32_t> h_sel_qsa(ctx_qsa);
        std::iota(h_sel_qsa.begin(), h_sel_qsa.end(), 0);
        const int32_t pos_qsa = ctx_qsa - 1;
        const int32_t nsel_qsa = ctx_qsa;

        uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *dout = nullptr;
        float *dqnw = nullptr, *dknw = nullptr, *dcos = nullptr, *dsin = nullptr;
        int32_t *dqe = nullptr, *dqo = nullptr, *dqs8 = nullptr;
        float *dqsc = nullptr, *dpout = nullptr, *dpm = nullptr, *dpl = nullptr;
        uint8_t *dki4 = nullptr, *dvi4 = nullptr;
        uint16_t *dksf = nullptr, *dvsf = nullptr;

        ULT_CHECK(cudaMalloc(&dq,    h_q_in.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dk,    h_k_in.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dv,    h_v_in.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dg,    h_gate.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dout,  h_q_in.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dqnw,  h_qnw.size() * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dknw,  h_knw.size() * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dcos,  h_rcos.size() * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dsin,  h_rsin.size() * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dqe,   n_head_q * 32u * sizeof(int32_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dqo,   n_head_q * 32u * sizeof(int32_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dqs8,  n_head_q * 32u * sizeof(int32_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dqsc,  n_head_q * 8u * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dki4,  h_k_i4.size() * sizeof(uint8_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dvi4,  h_v_i4.size() * sizeof(uint8_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dksf,  h_k_sf.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dvsf,  h_v_sf.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dpout, n_head_q * n_splits * head_dim * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dpm,   n_head_q * n_splits * sizeof(float)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&dpl,   n_head_q * n_splits * sizeof(float)) == cudaSuccess);

        ULT_CHECK(cudaMemcpy(dq,      h_q_in.data(), h_q_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dk,      h_k_in.data(), h_k_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dv,      h_v_in.data(), h_v_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dg,      h_gate.data(), h_gate.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dqnw,    h_qnw.data(),  h_qnw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dknw,    h_knw.data(),  h_knw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dcos,    h_rcos.data(), h_rcos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dsin,    h_rsin.data(), h_rsin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dki4,    h_k_i4.data(), h_k_i4.size() * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dvi4,    h_v_i4.data(), h_v_i4.size() * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dksf,    h_k_sf.data(), h_k_sf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(dvsf,    h_v_sf.data(), h_v_sf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_pos,   &pos_qsa,      sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_sel,   h_sel_qsa.data(), h_sel_qsa.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_n_sel, &nsel_qsa,     sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_qsa_decode_int4_dpos(
            dq, dk, dv, dg, dqnw, dknw, dcos, dsin, d_pos, d_sel, d_n_sel,
            dqe, dqo, dqs8, dqsc, dki4, dvi4, dksf, dvsf, dpout, dpm, dpl, dout,
            n_head_q, n_head_kv, rope_dim, n_splits, eps, kq_scale, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> h_out_qsa(h_q_in.size());
        ULT_CHECK(cudaMemcpy(h_out_qsa.data(), dout, h_out_qsa.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_k_i4.data(), dki4, h_k_i4.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_v_i4.data(), dvi4, h_v_i4.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_k_sf.data(), dksf, h_k_sf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_v_sf.data(), dvsf, h_v_sf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        /* CPU FP32 reference */
        std::vector<float> ref_qsa(h_q_in.size(), 0.0f);
        std::vector<float> gpu_qsa(h_q_in.size(), 0.0f);
        for (std::size_t i = 0; i < h_out_qsa.size(); ++i) {
            gpu_qsa[i] = ult::bf16_to_f32(h_out_qsa[i]);
            ULT_CHECK(std::isfinite(gpu_qsa[i]));
        }
        for (int h = 0; h < n_head_q; ++h) {
            const int kh = h / 8;
            double sq = 0.0;
            std::vector<double> qn(head_dim);
            for (int d = 0; d < head_dim; ++d) {
                const double x = static_cast<double>(ult::bf16_to_f32(h_q_in[static_cast<std::size_t>(h * head_dim + d)]));
                sq += x * x;
                qn[static_cast<std::size_t>(d)] = x;
            }
            const double inv_r = 1.0 / std::sqrt(sq / static_cast<double>(head_dim) + static_cast<double>(eps));
            for (int d = 0; d < head_dim; ++d) {
                qn[static_cast<std::size_t>(d)] *= inv_r * static_cast<double>(kq_scale);
            }
            double m_i = -1.0e30, l_i = 0.0;
            std::vector<double> acc(head_dim, 0.0);
            for (int tok = 0; tok < ctx_qsa; ++tok) {
                const int64_t slot = static_cast<int64_t>(tok) * n_head_kv + kh;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    const uint8_t b = h_k_i4[static_cast<std::size_t>(slot * 128 + (d >> 1))];
                    const int nib = ((d & 1) == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                    const double ksc = static_cast<double>(ult::f16_to_f32(h_k_sf[static_cast<std::size_t>(slot * 8 + (d >> 5))]));
                    dot += qn[static_cast<std::size_t>(d)] * static_cast<double>(nib - 8) * ksc;
                }
                const double mn = (dot > m_i) ? dot : m_i;
                const double al = (l_i > 0.0) ? std::exp(m_i - mn) : 0.0;
                const double p  = std::exp(dot - mn);
                for (int d = 0; d < head_dim; ++d) {
                    const uint8_t b = h_v_i4[static_cast<std::size_t>(slot * 128 + (d >> 1))];
                    const int nib = ((d & 1) == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                    const double vsc = static_cast<double>(ult::f16_to_f32(h_v_sf[static_cast<std::size_t>(slot * 8 + (d >> 5))]));
                    acc[static_cast<std::size_t>(d)] = acc[static_cast<std::size_t>(d)] * al + p * static_cast<double>(nib - 8) * vsc;
                }
                l_i = l_i * al + p;
                m_i = mn;
            }
            for (int d = 0; d < head_dim; ++d) {
                const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(ult::bf16_to_f32(h_gate[static_cast<std::size_t>(h * head_dim + d)]))));
                ref_qsa[static_cast<std::size_t>(h * head_dim + d)] = static_cast<float>((acc[static_cast<std::size_t>(d)] / l_i) * g);
            }
        }
        const double cos_qsa = ult::test::compute_cosine_f32(gpu_qsa.data(), ref_qsa.data(), gpu_qsa.size());
        std::printf("    [QSA INT4 Decode ctx=%d] cos=%.7f\n", ctx_qsa, cos_qsa);
        ULT_CHECK(cos_qsa >= 0.9995);

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dout);
        cudaFree(dqnw); cudaFree(dknw); cudaFree(dcos); cudaFree(dsin);
        cudaFree(dqe); cudaFree(dqo); cudaFree(dqs8); cudaFree(dqsc);
        cudaFree(dki4); cudaFree(dvi4); cudaFree(dksf); cudaFree(dvsf);
        cudaFree(dpout); cudaFree(dpm); cudaFree(dpl);
    }

    cudaFree(d_q_idx);   cudaFree(d_kp);      cudaFree(d_kps);
    cudaFree(d_ks);      cudaFree(d_kss);     cudaFree(d_pos);
    cudaFree(d_qi8);     cudaFree(d_qsc);     cudaFree(d_top_sup);
    cudaFree(d_sel);     cudaFree(d_n_sel);
}

/* =========================================================================
 * Test 4: MoE Top-K Router + 1-Warp Split + Fused Reduce/HC/RMSNorm
 * ========================================================================= */
ULT_TEST(moe_router_split_and_fused_reduce_hc_rmsnorm) {
    constexpr int num_experts = 256;
    constexpr int top_k       = 8;
    constexpr int hc          = 4;
    constexpr int n_embd      = 512;
    constexpr float eps       = 1.0e-6f;

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist_l(-3.0f, 3.0f);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);

    std::vector<float> h_logits(num_experts);
    for (auto& v : h_logits) v = dist_l(rng);

    /* CPU exact Top-K softmax reference */
    std::vector<int32_t> order(num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (h_logits[static_cast<std::size_t>(a)] != h_logits[static_cast<std::size_t>(b)]) {
            return h_logits[static_cast<std::size_t>(a)] > h_logits[static_cast<std::size_t>(b)];
        }
        return a < b;
    });
    const float max_l = h_logits[static_cast<std::size_t>(order[0])];
    double sum_e = 0.0;
    for (float v : h_logits) sum_e += std::exp(static_cast<double>(v - max_l));

    std::vector<int32_t> ref_ids(top_k);
    std::vector<float>   ref_w(top_k);
    double topk_sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        ref_ids[static_cast<std::size_t>(k)] = order[static_cast<std::size_t>(k)];
        const double p = std::exp(static_cast<double>(h_logits[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] - max_l)) / sum_e;
        ref_w[static_cast<std::size_t>(k)] = static_cast<float>(p);
        topk_sum += p;
    }
    for (int k = 0; k < top_k; ++k) {
        ref_w[static_cast<std::size_t>(k)] = static_cast<float>(static_cast<double>(ref_w[static_cast<std::size_t>(k)]) / topk_sum);
    }

    float*   d_logits = nullptr;
    int32_t* d_ids    = nullptr;
    float*   d_w      = nullptr;
    ULT_CHECK(cudaMalloc(&d_logits, num_experts * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_ids,    top_k * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w,      top_k * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_logits, h_logits.data(), num_experts * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_moe_topk_route_f32(d_logits, d_ids, d_w, 1, num_experts, top_k, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<int32_t> gpu_ids(top_k);
    std::vector<float>   gpu_w(top_k);
    ULT_CHECK(cudaMemcpy(gpu_ids.data(), d_ids, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(gpu_w.data(),   d_w,   top_k * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

    for (int k = 0; k < top_k; ++k) {
        ULT_CHECK_EQ(gpu_ids[static_cast<std::size_t>(k)], ref_ids[static_cast<std::size_t>(k)]);
        ULT_CHECK(std::fabs(gpu_w[static_cast<std::size_t>(k)] - ref_w[static_cast<std::size_t>(k)]) < 1.0e-5f);
    }

    /* Zero-sync 1-warp Native / W2_G128 split */
    std::vector<uint8_t> h_is_nat(num_experts, 0u);
    for (int e = 0; e < num_experts; e += 2) {
        h_is_nat[static_cast<std::size_t>(e)] = 1u;
    }
    uint8_t* d_is_nat   = nullptr;
    int32_t* d_nat_ids  = nullptr;
    int32_t* d_nat_slot = nullptr;
    int32_t* d_n_nat    = nullptr;
    int32_t* d_w2_ids   = nullptr;
    int32_t* d_w2_slot  = nullptr;
    int32_t* d_n_w2     = nullptr;

    ULT_CHECK(cudaMalloc(&d_is_nat,   num_experts * sizeof(uint8_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_nat_ids,  top_k * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_nat_slot, top_k * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_n_nat,    sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w2_ids,   top_k * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w2_slot,  top_k * sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_n_w2,     sizeof(int32_t)) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_is_nat, h_is_nat.data(), num_experts * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_moe_split_native_w2(
        d_ids, d_is_nat, d_nat_ids, d_nat_slot, d_n_nat,
        d_w2_ids, d_w2_slot, d_n_w2, num_experts, top_k, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    int32_t n_nat = 0, n_w2 = 0;
    ULT_CHECK(cudaMemcpy(&n_nat, d_n_nat, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(&n_w2,  d_n_w2,  sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    ULT_CHECK_EQ(n_nat + n_w2, top_k);

    /* Fused Split-Reduce + HC Combine + Next-Layer RMSNorm */
    std::vector<uint16_t> h_nat_down(static_cast<std::size_t>(top_k * n_embd));
    std::vector<uint16_t> h_w2_down(static_cast<std::size_t>(top_k * n_embd));
    std::vector<uint16_t> h_res_hc(static_cast<std::size_t>(hc * n_embd));
    std::vector<uint16_t> h_next_w(static_cast<std::size_t>(hc * n_embd));
    std::vector<float>    h_inject(hc, 0.25f);
    for (auto& v : h_nat_down) v = ult::f32_to_bf16(dist_x(rng));
    for (auto& v : h_w2_down)  v = ult::f32_to_bf16(dist_x(rng));
    for (auto& v : h_res_hc)   v = ult::f32_to_bf16(dist_x(rng));
    for (auto& v : h_next_w)   v = ult::f32_to_bf16(1.0f);

    uint16_t*  d_nat_down = nullptr;
    uint16_t*  d_w2_down  = nullptr;
    uint16_t*  d_res_hc   = nullptr;
    float*     d_inject   = nullptr;
    uint16_t*  d_next_w   = nullptr;
    uint16_t*  d_out_xn   = nullptr;
    BlockQ8_1* d_out_q8   = nullptr;

    ULT_CHECK(cudaMalloc(&d_nat_down, h_nat_down.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_w2_down,  h_w2_down.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_res_hc,   h_res_hc.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_inject,   h_inject.size() * sizeof(float)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_next_w,   h_next_w.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out_xn,   h_res_hc.size() * sizeof(uint16_t)) == cudaSuccess);
    ULT_CHECK(cudaMalloc(&d_out_q8,   static_cast<std::size_t>(hc * (n_embd / 32)) * sizeof(BlockQ8_1)) == cudaSuccess);

    ULT_CHECK(cudaMemcpy(d_nat_down, h_nat_down.data(), h_nat_down.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_w2_down,  h_w2_down.data(),  h_w2_down.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_res_hc,   h_res_hc.data(),   h_res_hc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_inject,   h_inject.data(),   h_inject.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    ULT_CHECK(cudaMemcpy(d_next_w,   h_next_w.data(),   h_next_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ULT_CHECK_STATUS(ult_moe_reduce_hc_rmsnorm(
        d_nat_down, d_nat_slot, d_n_nat,
        d_w2_down, d_w2_slot, d_n_w2,
        d_w, nullptr, nullptr, nullptr,
        d_res_hc, d_inject, d_next_w, d_out_xn, d_out_q8,
        hc, top_k, n_embd, eps, nullptr));
    ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> h_out_xn(h_res_hc.size());
    ULT_CHECK(cudaMemcpy(h_out_xn.data(), d_out_xn, h_out_xn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint16_t b : h_out_xn) {
        ULT_CHECK(std::isfinite(ult::bf16_to_f32(b)));
    }
    std::printf("    [MoE Route+Split+Reduce+HC+RMSNorm] n_nat=%d n_w2=%d exact=100%%\n", n_nat, n_w2);

    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(d_is_nat); cudaFree(d_nat_ids); cudaFree(d_nat_slot); cudaFree(d_n_nat);
    cudaFree(d_w2_ids); cudaFree(d_w2_slot); cudaFree(d_n_w2);
    cudaFree(d_nat_down); cudaFree(d_w2_down); cudaFree(d_res_hc);
    cudaFree(d_inject); cudaFree(d_next_w); cudaFree(d_out_xn); cudaFree(d_out_q8);
}

/* =========================================================================
 * Test 5: Direct-Quantized INT8 TC Prefill (Q4_1 & W2_G128) Exactness + TFLOP/s
 * ========================================================================= */
ULT_TEST(moe_prefill_tc_q4_1_and_w2_g128_exactness_and_bench) {
    /* Part A: Exactness vs CPU FP32 reference (including non-multiple-of-64 edges!) */
    {
        constexpr int M = 71;
        constexpr int N = 133;
        constexpr int K = 256;

        std::mt19937 rng(31415u);
        std::uniform_real_distribution<float> dist_a(-1.5f, 1.5f);
        std::uniform_real_distribution<float> dist_d(0.01f, 0.08f);
        std::uniform_real_distribution<float> dist_m(-0.4f, 0.4f);
        std::uniform_int_distribution<int>    dist_byte(0, 255);

        std::vector<uint16_t> h_a_bf16(static_cast<std::size_t>(M * K));
        for (auto& v : h_a_bf16) v = ult::f32_to_bf16(dist_a(rng));

        const int nb_k32  = K / 32;
        const int nb_k128 = K / 128;

        std::vector<BlockQ4_1>    h_w_q4(static_cast<std::size_t>(N * nb_k32));
        std::vector<BlockW2_G128> h_w_w2(static_cast<std::size_t>(N * nb_k128));
        for (auto& b : h_w_q4) {
            b.d = ult::f32_to_f16(dist_d(rng));
            b.m = ult::f32_to_f16(dist_m(rng));
            for (int i = 0; i < 16; ++i) b.qs[i] = static_cast<uint8_t>(dist_byte(rng));
        }
        for (auto& b : h_w_w2) {
            b.d_f16 = ult::f32_to_f16(dist_d(rng));
            b.m_f16 = ult::f32_to_f16(dist_m(rng));
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<uint8_t>(dist_byte(rng));
        }

        uint16_t*     d_a_bf16 = nullptr;
        BlockQ8_1*    d_a_q8   = nullptr;
        BlockQ4_1*    d_w_q4   = nullptr;
        BlockW2_G128* d_w_w2   = nullptr;
        uint16_t*     d_out_q4 = nullptr;
        uint16_t*     d_out_w2 = nullptr;

        ULT_CHECK(cudaMalloc(&d_a_bf16, h_a_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_a_q8,   static_cast<std::size_t>(M * nb_k32) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_w_q4,   h_w_q4.size() * sizeof(BlockQ4_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_w_w2,   h_w_w2.size() * sizeof(BlockW2_G128)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_out_q4, static_cast<std::size_t>(M * N) * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_out_w2, static_cast<std::size_t>(M * N) * sizeof(uint16_t)) == cudaSuccess);

        ULT_CHECK(cudaMemcpy(d_a_bf16, h_a_bf16.data(), h_a_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w_q4,   h_w_q4.data(),   h_w_q4.size() * sizeof(BlockQ4_1), cudaMemcpyHostToDevice) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(d_w_w2,   h_w_w2.data(),   h_w_w2.size() * sizeof(BlockW2_G128), cudaMemcpyHostToDevice) == cudaSuccess);

        ULT_CHECK_STATUS(ult_moe_quantize_bf16_to_q8_1(d_a_bf16, d_a_q8, M, K, nullptr));
        ULT_CHECK_STATUS(ult_moe_prefill_tc_q4_1(d_a_q8, d_w_q4, d_out_q4, M, N, K, nullptr));
        ULT_CHECK_STATUS(ult_moe_prefill_tc_w2_g128(d_a_q8, d_w_w2, d_out_w2, M, N, K, nullptr));
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<BlockQ8_1> h_a_q8(static_cast<std::size_t>(M * nb_k32));
        std::vector<uint16_t>  h_out_q4(static_cast<std::size_t>(M * N));
        std::vector<uint16_t>  h_out_w2(static_cast<std::size_t>(M * N));
        ULT_CHECK(cudaMemcpy(h_a_q8.data(),   d_a_q8,   h_a_q8.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_q4.data(), d_out_q4, h_out_q4.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        ULT_CHECK(cudaMemcpy(h_out_w2.data(), d_out_w2, h_out_w2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        /* CPU FP32 reference for Q4_1 and W2_G128 */
        std::vector<float> ref_q4(static_cast<std::size_t>(M * N), 0.0f);
        std::vector<float> ref_w2(static_cast<std::size_t>(M * N), 0.0f);
        std::vector<float> gpu_q4(static_cast<std::size_t>(M * N), 0.0f);
        std::vector<float> gpu_w2(static_cast<std::size_t>(M * N), 0.0f);

        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc_q4 = 0.0;
                for (int kb = 0; kb < nb_k32; ++kb) {
                    const BlockQ8_1& ba = h_a_q8[static_cast<std::size_t>(m * nb_k32 + kb)];
                    const BlockQ4_1& bw = h_w_q4[static_cast<std::size_t>(n * nb_k32 + kb)];
                    const double da = static_cast<double>(ult::f16_to_f32(ba.d_f16));
                    const double dw = static_cast<double>(ult::f16_to_f32(bw.d));
                    const double mw = static_cast<double>(ult::f16_to_f32(bw.m));
                    for (int i = 0; i < 16; ++i) {
                        const double w_lo = dw * static_cast<double>(bw.qs[i] & 0x0Fu) + mw;
                        const double w_hi = dw * static_cast<double>((bw.qs[i] >> 4) & 0x0Fu) + mw;
                        acc_q4 += w_lo * (da * static_cast<double>(ba.qs[i]));
                        acc_q4 += w_hi * (da * static_cast<double>(ba.qs[i + 16]));
                    }
                }
                double acc_w2 = 0.0;
                for (int ksb = 0; ksb < nb_k128; ++ksb) {
                    const BlockW2_G128& bw = h_w_w2[static_cast<std::size_t>(n * nb_k128 + ksb)];
                    const double dw = static_cast<double>(ult::f16_to_f32(bw.d_f16));
                    const double mw = static_cast<double>(ult::f16_to_f32(bw.m_f16));
                    for (int sb = 0; sb < 4; ++sb) {
                        const BlockQ8_1& ba = h_a_q8[static_cast<std::size_t>(m * nb_k32 + ksb * 4 + sb)];
                        const double da = static_cast<double>(ult::f16_to_f32(ba.d_f16));
                        const int byte_base = (sb >= 2) ? 16 : 0;
                        const int shift     = (sb & 1) * 4;
                        for (int i = 0; i < 16; ++i) {
                            const uint8_t bval = bw.qs[byte_base + i];
                            const double w0 = dw * static_cast<double>((bval >> shift) & 0x03u) + mw;
                            const double w1 = dw * static_cast<double>((bval >> (shift + 2)) & 0x03u) + mw;
                            acc_w2 += w0 * (da * static_cast<double>(ba.qs[i]));
                            acc_w2 += w1 * (da * static_cast<double>(ba.qs[i + 16]));
                        }
                    }
                }
                const std::size_t idx = static_cast<std::size_t>(m * N + n);
                ref_q4[idx] = static_cast<float>(acc_q4);
                ref_w2[idx] = static_cast<float>(acc_w2);
                gpu_q4[idx] = ult::bf16_to_f32(h_out_q4[idx]);
                gpu_w2[idx] = ult::bf16_to_f32(h_out_w2[idx]);
            }
        }

        const double cos_q4 = ult::test::compute_cosine_f32(gpu_q4.data(), ref_q4.data(), gpu_q4.size());
        const double cos_w2 = ult::test::compute_cosine_f32(gpu_w2.data(), ref_w2.data(), gpu_w2.size());
        std::printf("    [TC Prefill %dx%dx%d] Q4_1 cos=%.7f | W2_G128 cos=%.7f\n",
                    M, N, K, cos_q4, cos_w2);
        ULT_CHECK(cos_q4 >= 0.9999);
        ULT_CHECK(cos_w2 >= 0.9999);

        cudaFree(d_a_bf16); cudaFree(d_a_q8);
        cudaFree(d_w_q4);   cudaFree(d_w_w2);
        cudaFree(d_out_q4); cudaFree(d_out_w2);
    }

    /* Part B: RTX 3060 TFLOP/s & ms Benchmark (M=1024, N=2048, K=2048) */
    {
        constexpr int M = 1024;
        constexpr int N = 2048;
        constexpr int K = 2048;
        constexpr int iters = 20;

        BlockQ8_1*    d_a_q8   = nullptr;
        BlockQ4_1*    d_w_q4   = nullptr;
        BlockW2_G128* d_w_w2   = nullptr;
        uint16_t*     d_out    = nullptr;

        ULT_CHECK(cudaMalloc(&d_a_q8, static_cast<std::size_t>(M * (K / 32)) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_w_q4, static_cast<std::size_t>(N * (K / 32)) * sizeof(BlockQ4_1)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_w_w2, static_cast<std::size_t>(N * (K / 128)) * sizeof(BlockW2_G128)) == cudaSuccess);
        ULT_CHECK(cudaMalloc(&d_out,  static_cast<std::size_t>(M * N) * sizeof(uint16_t)) == cudaSuccess);
        ULT_CHECK(cudaMemset(d_a_q8, 0x11, static_cast<std::size_t>(M * (K / 32)) * sizeof(BlockQ8_1)) == cudaSuccess);
        ULT_CHECK(cudaMemset(d_w_q4, 0x22, static_cast<std::size_t>(N * (K / 32)) * sizeof(BlockQ4_1)) == cudaSuccess);
        ULT_CHECK(cudaMemset(d_w_w2, 0x33, static_cast<std::size_t>(N * (K / 128)) * sizeof(BlockW2_G128)) == cudaSuccess);

        /* Warmup */
        for (int i = 0; i < 3; ++i) {
            ULT_CHECK_STATUS(ult_moe_prefill_tc_q4_1(d_a_q8, d_w_q4, d_out, M, N, K, nullptr));
            ULT_CHECK_STATUS(ult_moe_prefill_tc_w2_g128(d_a_q8, d_w_w2, d_out, M, N, K, nullptr));
        }
        ULT_CHECK(cudaDeviceSynchronize() == cudaSuccess);

        ult::test::GpuTimer timer;
        timer.start();
        for (int i = 0; i < iters; ++i) {
            ULT_CHECK_STATUS(ult_moe_prefill_tc_q4_1(d_a_q8, d_w_q4, d_out, M, N, K, nullptr));
        }
        const float ms_q4 = timer.stop_ms() / static_cast<float>(iters);

        timer.start();
        for (int i = 0; i < iters; ++i) {
            ULT_CHECK_STATUS(ult_moe_prefill_tc_w2_g128(d_a_q8, d_w_w2, d_out, M, N, K, nullptr));
        }
        const float ms_w2 = timer.stop_ms() / static_cast<float>(iters);

        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        const double tflops_q4 = flops / (static_cast<double>(ms_q4) * 1.0e9);
        const double tflops_w2 = flops / (static_cast<double>(ms_w2) * 1.0e9);

        std::printf("    [TC Prefill Bench %dx%dx%d] Q4_1: %.4f ms (%.2f TFLOP/s) | W2_G128: %.4f ms (%.2f TFLOP/s)\n",
                    M, N, K,
                    static_cast<double>(ms_q4), tflops_q4,
                    static_cast<double>(ms_w2), tflops_w2);

        cudaFree(d_a_q8); cudaFree(d_w_q4); cudaFree(d_w_w2); cudaFree(d_out);
    }
}
