#ifndef ULT_RUNTIME_LFM_OPS_TREE_CUH
#define ULT_RUNTIME_LFM_OPS_TREE_CUH

#include "ult/core/ult_types.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

static constexpr int kMaxTreeNodes = 16;

/* Device-resident tree metadata uploaded once per verify step so the ENTIRE
 * M=4 / M=8 / M=16 Ult-Pulse speculative verify pass runs inside a captured CUDA Graph. */
struct alignas(16) DeviceTreeMeta {
    int32_t  base_pos;
    int32_t  tokens[kMaxTreeNodes];
    int32_t  win_path[kMaxTreeNodes];
    int32_t  accept_k;
    int8_t   parent[kMaxTreeNodes];                         /* parent[0] = -1, 0 <= parent[m] < m */
    int8_t   depth[kMaxTreeNodes];                          /* depth[0] = 0, depth[m] = depth[parent[m]] + 1 */
    uint16_t anc_mask[kMaxTreeNodes];                       /* bit j set iff j is ancestor of m or j == m */
    int8_t   path_slot[kMaxTreeNodes][kMaxTreeNodes];       /* path_slot[m][d] = tree node at depth d on root->m path */
    int32_t  pad[2];
};
static_assert(sizeof(DeviceTreeMeta) == 464, "DeviceTreeMeta must be 464 B (29x16B)");

void launch_embed_lookup_q6k_soa_tree(
    const uint8_t*        embd_soa,
    const DeviceTreeMeta* d_meta,
    uint16_t*             out_bf16,
    int                   n_embd,
    int                   vocab_size,
    size_t                row_stride,
    int                   M,
    cudaStream_t          s
);

/* Wave 11: Fused Tree Q6_K_SoA Embedding Lookup + Layer-0 RMSNorm -> Direct BlockQ8_1. */
void launch_embed_lookup_q6k_soa_tree_rmsnorm_q8_1(
    const uint8_t*        embd_soa,
    const DeviceTreeMeta* d_meta,
    const float*          w_next_f32,
    uint16_t*             out_bf16,
    BlockQ8_1*            out_q8,
    int                   n_embd,
    int                   vocab_size,
    size_t                row_stride,
    float                 eps,
    int                   M,
    cudaStream_t          s
);

/* Tree-masked ShortConv: reads conv_state WITHOUT mutating it, writes bx_out[m, h],
 * and walks L-1 parent pointers per node m to produce exact causal outputs in BlockQ8_1. */
void launch_shortconv_tree_q8_1(
    const uint16_t*       bcx,
    const float*          w_conv,
    const float*          state,
    float*                bx_out,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   H,
    int                   L,
    int                   M,
    cudaStream_t          s
);

/* Depth-indexed QK RMSNorm + NEOX RoPE LUT + tentative KV write at slot (base_pos + m). */
void launch_qk_norm_rope_tree_kv(
    uint16_t*             q_bf16,
    const uint16_t*       k_bf16,
    const uint16_t*       v_bf16,
    const float*          q_norm,
    const float*          k_norm,
    const float2*         rope_lut,
    uint16_t*             k_cache,
    uint16_t*             v_cache,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    float                 eps,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

void launch_qk_norm_rope_tree_kv_q8(
    uint16_t*             q_bf16,
    const uint16_t*       k_bf16,
    const uint16_t*       v_bf16,
    const float*          q_norm,
    const float*          k_norm,
    const float2*         rope_lut,
    int8_t*               k_cache_q8,
    int8_t*               v_cache_q8,
    uint16_t*             k_scale,
    uint16_t*             v_scale,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    float                 eps,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

/* Tree-masked Causal GQA FP16 Attention with depth-anchored SWA + optional attn_gate + Q8_1 epilogue.
 * Returns false if hd not in {64, 128}. */
bool launch_gqa_tree_f16_q8_1(
    const uint16_t*       q_bf16,
    const uint16_t*       k_cache,
    const uint16_t*       v_cache,
    const uint16_t*       attn_gate_bf16,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

/* Wave 14: 2-Stage Bit-Exact GQA-Shared Multi-Token Split-KV Tree Attention (default 48 KiB SMEM,
 * zero s_sacc, warp-sharded (m, l), 3-path Lockstep / SWA-Ring / Cohort dispatch).
 * Falls back to launch_gqa_tree_f16_q8_1 for unsupported (hd, G, max_splits). */
bool launch_gqa_tree_splitk_f16_q8_1(
    const uint16_t*       q_bf16,
    const uint16_t*       k_cache,
    const uint16_t*       v_cache,
    const uint16_t*       attn_gate_bf16,
    float*                part_acc,
    float*                part_m,
    float*                part_l,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   max_splits,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

bool launch_gqa_tree_splitk_q8_q8_1(
    const uint16_t*       q_bf16,
    const int8_t*         k_cache_q8,
    const int8_t*         v_cache_q8,
    const uint16_t*       k_scale,
    const uint16_t*       v_scale,
    const uint16_t*       attn_gate_bf16,
    float*                part_acc,
    float*                part_m,
    float*                part_l,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   max_splits,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

bool launch_gqa_tree_q8_q8_1(
    const uint16_t*       q_bf16,
    const int8_t*         k_cache_q8,
    const int8_t*         v_cache_q8,
    const uint16_t*       k_scale,
    const uint16_t*       v_scale,
    const uint16_t*       attn_gate_bf16,
    BlockQ8_1*            out_q8,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_q,
    int                   n_kv,
    int                   hd,
    int                   swa_window,
    float                 scale,
    int                   M,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

/* Commits winning path bx_out[win_path[0..accept_k-1]] directly into ShortConv ring buffer. */
void launch_commit_tree_conv(
    const float*          bx_in,
    float*                state,
    const DeviceTreeMeta* d_meta,
    int                   H,
    int                   L,
    cudaStream_t          s
);

struct alignas(16) DeviceCommitMeta {
    int32_t base_pos;
    int32_t accept_k;
    int32_t win_path[kMaxTreeNodes];
    int32_t pad[2];
};
static_assert(sizeof(DeviceCommitMeta) == 80, "DeviceCommitMeta must be 80 B (5x16B)");

/* Alias-free ascending KV compaction: k/v[base_pos + win_path[d]] -> k/v[base_pos + d]. */
void launch_commit_tree_kv(
    uint16_t*             k_cache,
    uint16_t*             v_cache,
    const DeviceTreeMeta* d_meta,
    int                   max_ctx,
    int                   n_kv,
    int                   hd,
    cudaStream_t          s,
    int                   kv_cap = 0,
    int                   kv_ring_mask = 0
);

/* Fused multi-layer ShortConv commit + GPU *d_pos update (1 CUDA-Graph node for ALL conv layers). */
void launch_commit_tree_conv_all(
    float* const*           d_bx_ptrs,
    float* const*           d_state_ptrs,
    const DeviceCommitMeta* d_cmeta,
    int32_t*                d_pos,
    int                     n_conv,
    int                     H,
    int                     L,
    cudaStream_t            s
);

/* Fused multi-layer head-major KV compaction (1 CUDA-Graph node for ALL attention layers). */
void launch_commit_tree_kv_all(
    uint16_t* const*        d_k_ptrs,
    uint16_t* const*        d_v_ptrs,
    const int32_t*          d_n_kv_arr,
    const DeviceCommitMeta* d_cmeta,
    int                     n_attn,
    int                     max_ctx,
    int                     max_n_kv,
    int                     hd,
    cudaStream_t            s,
    const int32_t*          d_kv_cap_arr = nullptr,
    const int32_t*          d_kv_mask_arr = nullptr
);

void launch_commit_tree_kv_all_q8(
    int8_t* const*          d_k_ptrs,
    int8_t* const*          d_v_ptrs,
    uint16_t* const*        d_ks_ptrs,
    uint16_t* const*        d_vs_ptrs,
    const int32_t*          d_n_kv_arr,
    const DeviceCommitMeta* d_cmeta,
    int                     n_attn,
    int                     max_ctx,
    int                     max_n_kv,
    int                     hd,
    cudaStream_t            s,
    const int32_t*          d_kv_cap_arr = nullptr,
    const int32_t*          d_kv_mask_arr = nullptr
);

} /* namespace ult::runtime::ops */

#endif /* ULT_RUNTIME_LFM_OPS_TREE_CUH */
