//! Pure Native Rust `Qwen4-35B-A3B` Wave 11D Gold (`128K` Context, 2-Graph Zero-Split `CUDAGraph`)
//! Inference Runtime!
//!
//! Zero Python, zero PyTorch, zero external crates — direct `nvcuda.dll` CUDA Driver API!
//! Frees ~450-500 MB PyTorch CUDA context VRAM -> +40 MORE Zipfian hot experts/layer in VRAM
//! (~205-210/256 = 99.5%+ VRAM hit rate!) with < 5 us host launch overhead!

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use crate::cuda_driver::{
    CUcontext, CUdeviceptr, CUfunction, CUgraph, CUgraphExec, CUmodule, CUstream, CudaDriver,
    CU_STREAM_CAPTURE_MODE_RELAXED, CU_STREAM_NON_BLOCKING,
};

#[path = "qwen4_mtp.rs"]
pub mod mtp;

const Q8_1_BLOCK_BYTES: usize = 36;
const GGML_TYPE_F32: i32 = 0;
const GGML_TYPE_Q4_K: i32 = 12;
const GGML_TYPE_Q5_K: i32 = 13;
const GGML_TYPE_Q6_K: i32 = 14;
const GGML_TYPE_Q8_0: i32 = 8;
const GGML_TYPE_IQ2_S: i32 = 22;
const GGML_TYPE_IQ3_XXS: i32 = 18;
const GGML_TYPE_IQ3_S: i32 = 21;
const GGML_TYPE_BF16: i32 = 30;

#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub n_layers: usize,
    pub n_embd: i32,
    pub hc: i32,
    pub hc_lr: i32,
    pub n_experts: usize,
    pub top_k: i32,
    pub n_ff_exp: i32,
    pub n_ff_shexp: i32,
    pub ssm_num_k_heads: i32,
    pub ssm_num_v_heads: i32,
    pub ssm_head_dim: i32,
    pub ssm_conv_dim: i32,
    pub n_head_q: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub n_idx_head: i32,
    pub idx_dim: i32,
    pub rope_dim: i32,
    pub vocab_size: i32,
    pub max_ctx: usize,
    pub eps: f32,
    pub cold_prune_tau: f32,
    pub top6_mass: f32,
    pub top6_min_k: i32,
    pub keep_exact_top: i32,
    pub qsa_top_k: i32,
    pub ple_ngram: i32,
    pub ple_kern: i32,
    pub ple_eos_id: i64,
    pub ple_heads_per_ngram: usize,
    pub lm_head_ggml_type: i32,
    pub layer_is_qsa: Vec<bool>,
}

impl Default for Qwen4Config {
    fn default() -> Self {
        Self {
            n_layers: 40,
            n_embd: 2048,
            hc: 4,
            hc_lr: 256,
            n_experts: 256,
            top_k: 8,
            n_ff_exp: 512,
            n_ff_shexp: 512,
            ssm_num_k_heads: 16,
            ssm_num_v_heads: 32,
            ssm_head_dim: 128,
            ssm_conv_dim: 8192,
            n_head_q: 16,
            n_head_kv: 2,
            head_dim: 256,
            n_idx_head: 4,
            idx_dim: 128,
            rope_dim: 64,
            vocab_size: 248320,
            max_ctx: 131072,
            eps: 1e-6,
            cold_prune_tau: 0.14,
            top6_mass: 0.0,
            top6_min_k: 6,
            keep_exact_top: 1,
            qsa_top_k: 2048,
            ple_ngram: 3,
            ple_kern: 4,
            ple_eos_id: 248044,
            ple_heads_per_ngram: 8,
            lm_head_ggml_type: GGML_TYPE_Q5_K,
            layer_is_qsa: (0..40).map(|i| (i + 1) % 4 == 0).collect(),
        }
    }
}

struct Q4Kernels {
    // qwen4_dp4a.ptx
    quantize_x_q8_1: CUfunction,
    dp4a_q4_k_t1: CUfunction,
    dp4a_q5_k_t1: CUfunction,
    dp4a_q6_k_t1: CUfunction,
    dp4a_q8_0_t1: CUfunction,
    dp4a_iq2_s_t1: CUfunction,
    dp4a_iq3_xxs_t1: CUfunction,
    dp4a_iq3_s_t1: CUfunction,
    // qwen4_ops.ptx
    hc_rms_norm: CUfunction,
    advance_d_pos: CUfunction,
    qsa_indexer_update_pool_dpos: CUfunction,
    qsa_idx_prep_q_int8_dpos: CUfunction,
    qsa_idx_hier_stage1: CUfunction,
    qsa_idx_hier_stage2: CUfunction,
    ple_gate_norm: CUfunction,
    ple_dilated_conv_silu_add: CUfunction,
    // qwen4_fused_arch.ptx
    gdn_decode_step_bf16_fused: CUfunction,
    hc_combine_and_rmsnorm_q8_1: CUfunction,
    hc_w4_up_and_mix_pre: CUfunction,
    moe_router_topk_vram_aware: CUfunction,
    // qwen4_fused_moe.ptx
    moe_fused_iq2_s: CUfunction,
    moe_fused_iq3_xxs: CUfunction,
    moe_fused_iq3_s: CUfunction,
    // qwen4_wave10.ptx
    hc_w4_down_silu_q8_1: CUfunction,
    shexp_q5k_dual_gate_up_swiglu_q8_1: CUfunction,
    moe_reduce_and_hc_combine_rmsnorm_q8_1: CUfunction,
    // qwen4_qsa_fast.ptx
    qsa_prep_kv_int4_fast_dpos: CUfunction,
    qsa_sparse_attn_split_int4_gqa8_dp4a: CUfunction,
    qsa_sparse_attn_combine_gate_fast: CUfunction,
    // qwen4_aux.ptx
    router_mv_bf16_f32: CUfunction,
    gather_moe_ptrs_k8: CUfunction,
    split_qsa_qfull: CUfunction,
    argmax_f32_i32_stage1: CUfunction,
    argmax_f32_i32_stage2: CUfunction,
    gemv_f32_bf16_small: CUfunction,
    seed_qsa_128k: CUfunction,
    embed_lookup_hc4_and_record: Option<CUfunction>,
}

impl Q4Kernels {
    fn load(
        drv: &CudaDriver,
        m_dp4a: CUmodule,
        m_ops: CUmodule,
        m_arch: CUmodule,
        m_moe: CUmodule,
        m_w10: CUmodule,
        m_qsa: CUmodule,
        m_aux: CUmodule,
    ) -> Result<Self, String> {
        Ok(Self {
            quantize_x_q8_1: drv.module_get_function(m_dp4a, "quantize_x_q8_1_kernel")?,
            dp4a_q4_k_t1: drv.module_get_function(m_dp4a, "dp4a_q4_k_t1_kernel")?,
            dp4a_q5_k_t1: drv.module_get_function(m_dp4a, "dp4a_q5_k_t1_kernel")?,
            dp4a_q6_k_t1: drv.module_get_function(m_dp4a, "dp4a_q6_k_t1_kernel")?,
            dp4a_q8_0_t1: drv.module_get_function(m_dp4a, "dp4a_q8_0_t1_kernel")?,
            dp4a_iq2_s_t1: drv.module_get_function(m_dp4a, "dp4a_iq2_s_t1_kernel")?,
            dp4a_iq3_xxs_t1: drv.module_get_function(m_dp4a, "dp4a_iq3_xxs_t1_kernel")?,
            dp4a_iq3_s_t1: drv.module_get_function(m_dp4a, "dp4a_iq3_s_t1_kernel")?,

            hc_rms_norm: drv.module_get_function(m_ops, "hc_rms_norm_kernel")?,
            advance_d_pos: drv.module_get_function(m_ops, "advance_d_pos_kernel")?,
            qsa_indexer_update_pool_dpos: drv
                .module_get_function(m_ops, "qsa_indexer_update_pool_dpos_kernel")?,
            qsa_idx_prep_q_int8_dpos: drv
                .module_get_function(m_ops, "qsa_idx_prep_q_int8_dpos_kernel")?,
            qsa_idx_hier_stage1: drv.module_get_function(m_ops, "qsa_idx_hier_stage1_kernel")?,
            qsa_idx_hier_stage2: drv.module_get_function(m_ops, "qsa_idx_hier_stage2_kernel")?,
            ple_gate_norm: drv.module_get_function(m_ops, "ple_gate_norm_kernel")?,
            ple_dilated_conv_silu_add: drv
                .module_get_function(m_ops, "ple_dilated_conv_silu_add_kernel")?,

            gdn_decode_step_bf16_fused: drv
                .module_get_function(m_arch, "gdn_decode_step_bf16_fused_kernel")?,
            hc_combine_and_rmsnorm_q8_1: drv
                .module_get_function(m_arch, "hc_combine_and_rmsnorm_q8_1_kernel")?,
            hc_w4_up_and_mix_pre: drv.module_get_function(m_arch, "hc_w4_up_and_mix_pre_kernel")?,
            moe_router_topk_vram_aware: drv
                .module_get_function(m_arch, "moe_router_topk_vram_aware_kernel")?,

            moe_fused_iq2_s: drv
                .module_get_function(m_moe, "moe_fused_gate_up_swiglu_q8_1_iq2_s_kernel")?,
            moe_fused_iq3_xxs: drv
                .module_get_function(m_moe, "moe_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel")?,
            moe_fused_iq3_s: drv
                .module_get_function(m_moe, "moe_fused_gate_up_swiglu_q8_1_iq3_s_kernel")?,

            hc_w4_down_silu_q8_1: drv.module_get_function(m_w10, "hc_w4_down_silu_q8_1_kernel")?,
            shexp_q5k_dual_gate_up_swiglu_q8_1: drv
                .module_get_function(m_w10, "shexp_q5k_dual_gate_up_swiglu_q8_1_kernel")?,
            moe_reduce_and_hc_combine_rmsnorm_q8_1: drv
                .module_get_function(m_w10, "moe_reduce_and_hc_combine_rmsnorm_q8_1_kernel")?,

            qsa_prep_kv_int4_fast_dpos: drv
                .module_get_function(m_qsa, "qsa_prep_kv_int4_fast_dpos_kernel")?,
            qsa_sparse_attn_split_int4_gqa8_dp4a: drv
                .module_get_function(m_qsa, "qsa_sparse_attn_split_int4_gqa8_dp4a_kernel")?,
            qsa_sparse_attn_combine_gate_fast: drv
                .module_get_function(m_qsa, "qsa_sparse_attn_combine_gate_fast_kernel")?,

            router_mv_bf16_f32: drv.module_get_function(m_aux, "router_mv_bf16_f32_kernel")?,
            gather_moe_ptrs_k8: drv.module_get_function(m_aux, "gather_moe_ptrs_k8_kernel")?,
            split_qsa_qfull: drv.module_get_function(m_aux, "split_qsa_qfull_kernel")?,
            argmax_f32_i32_stage1: drv.module_get_function(m_aux, "argmax_f32_i32_stage1_kernel")?,
            argmax_f32_i32_stage2: drv.module_get_function(m_aux, "argmax_f32_i32_stage2_kernel")?,
            gemv_f32_bf16_small: drv.module_get_function(m_aux, "gemv_f32_bf16_small_kernel")?,
            seed_qsa_128k: drv.module_get_function(m_aux, "seed_qsa_128k_kernel")?,
            embed_lookup_hc4_and_record: drv
                .module_get_function(m_aux, "embed_lookup_hc4_and_record_kernel")
                .ok(),
        })
    }
}

#[derive(Clone, Copy)]
struct GgmlW {
    ptr: CUdeviceptr,
    tid: i32,
}

#[derive(Clone, Copy)]
struct HcW4 {
    q4: CUdeviceptr,
    sc: CUdeviceptr,
}

enum Qwen4BlockW {
    DeltaNet {
        gdn_idx: usize,
        attn_qkv_gate: GgmlW,
        ssm_beta_alpha: GgmlW,
        ssm_dt_bias: CUdeviceptr,
        ssm_a: CUdeviceptr,
        ssm_conv_w: CUdeviceptr,
        ssm_norm: CUdeviceptr,
        ssm_out: GgmlW,
    },
    Qsa {
        qsa_idx: usize,
        idx_k_proj: GgmlW,
        idx_q_proj: GgmlW,
        idx_k_norm: CUdeviceptr,
        idx_q_norm: CUdeviceptr,
        attn_q: GgmlW,
        attn_k: GgmlW,
        attn_v: GgmlW,
        attn_q_norm: CUdeviceptr,
        attn_k_norm: CUdeviceptr,
        attn_output: GgmlW,
    },
}

struct Qwen4LayerW {
    hc_attn_norm: CUdeviceptr,
    hc_attn_down: HcW4,
    hc_attn_up: HcW4,
    hc_ffn_norm: CUdeviceptr,
    hc_ffn_down: HcW4,
    hc_ffn_up: HcW4,
    block: Qwen4BlockW,
    router_w_bf16: CUdeviceptr,
    sh_gate_w: CUdeviceptr,
    sh_gate_exp: GgmlW,
    sh_up_exp: GgmlW,
    sh_down_exp: GgmlW,
    exp_gate_tid: i32,
    exp_down_tid: i32,
    gate_ptr_table: CUdeviceptr, // [256] u64
    up_ptr_table: CUdeviceptr,   // [256] u64
    down_ptr_table: CUdeviceptr, // [256] u64
    is_vram_u8: CUdeviceptr,     // [256] u8
}

struct PleLayer1W {
    ple_key: GgmlW,
    ple_value: GgmlW,
    norm_key: CUdeviceptr,
    norm_query: CUdeviceptr,
    norm_conv: CUdeviceptr,
    conv_w: CUdeviceptr,
    conv_state: CUdeviceptr,
    gated_buf: CUdeviceptr,
    normed_buf: CUdeviceptr,
}

struct GdnState {
    conv_state: CUdeviceptr, // [3, 8192] FP32
    state_s: CUdeviceptr,    // [32, 128, 128] BF16
}

struct QsaState {
    idx_k_ring: CUdeviceptr,   // [4, 128] FP32
    k_pool_int8: CUdeviceptr,  // [max_blocks, 128] int8
    k_pool_scale: CUdeviceptr, // [max_blocks] FP32
    k_super_int8: CUdeviceptr, // [max_super, 128] int8
    k_super_scale: CUdeviceptr,// [max_super] FP32
    k_int4: CUdeviceptr,       // [max_ctx, 2, 128] uint8
    v_int4: CUdeviceptr,       // [max_ctx, 2, 128] uint8
    k_scale_f16: CUdeviceptr,  // [max_ctx, 2, 8] FP16
    v_scale_f16: CUdeviceptr,  // [max_ctx, 2, 8] FP16
}

struct Q4Scratch {
    d_pos: CUdeviceptr,
    res_hc: CUdeviceptr,         // [4, 2048] BF16
    hc_xn: CUdeviceptr,          // [4, 2048] BF16
    hc_inject: CUdeviceptr,      // [4] FP32
    cur: CUdeviceptr,            // [2048] BF16
    block_out: CUdeviceptr,      // [2048] BF16
    x_q8_8192: CUdeviceptr,
    x_q8_256: CUdeviceptr,
    x_q8_2048: CUdeviceptr,
    x_q8_4096: CUdeviceptr,
    x_q8_512: CUdeviceptr,
    gdn_qkvz: CUdeviceptr,       // [12288] BF16
    gdn_ba: CUdeviceptr,         // [64] FP32
    gdn_out: CUdeviceptr,        // [4096] BF16
    idx_k_raw: CUdeviceptr,      // [128] FP32
    idx_q: CUdeviceptr,          // [512] FP32
    idx_q_i8: CUdeviceptr,       // [4, 128] int8
    idx_q_sc: CUdeviceptr,       // [4] FP32
    idx_top_super: CUdeviceptr,  // [1024] int32
    sel_tokens: CUdeviceptr,     // [2064] int32
    d_n_sel: CUdeviceptr,        // [1] int32
    qsa_qfull: CUdeviceptr,      // [16, 2, 256] BF16
    qsa_q_in: CUdeviceptr,       // [16, 256] BF16
    qsa_gate: CUdeviceptr,       // [16, 256] BF16
    qsa_k: CUdeviceptr,          // [2, 256] BF16
    qsa_v: CUdeviceptr,          // [2, 256] BF16
    qsa_out: CUdeviceptr,        // [16, 256] BF16
    qsa_q_i8_even: CUdeviceptr,  // [16, 32] int32
    qsa_q_i8_odd: CUdeviceptr,   // [16, 32] int32
    qsa_q_sum8: CUdeviceptr,     // [16, 32] int32
    qsa_q_sc: CUdeviceptr,       // [16, 8] FP32
    qsa_partial_out: CUdeviceptr,// [16, 16, 256] FP32
    qsa_partial_m: CUdeviceptr,  // [16, 16] FP32
    qsa_partial_l: CUdeviceptr,  // [16, 16] FP32
    router_logits: CUdeviceptr,  // [256] FP32
    topk_ids: CUdeviceptr,       // [8] int32
    topk_weights: CUdeviceptr,   // [8] FP32
    d_k_active: CUdeviceptr,     // [1] int32
    d_k_accum: CUdeviceptr,      // [1] int32
    moe_ptrs_g: CUdeviceptr,     // [8] u64
    moe_ptrs_u: CUdeviceptr,     // [8] u64
    moe_ptrs_d: CUdeviceptr,     // [8] u64
    moe_act_q8: CUdeviceptr,     // [8, 16*36] u8
    moe_down: CUdeviceptr,       // [8, 2048] BF16
    sh_down: CUdeviceptr,        // [2048] BF16
    ple_emb_gpu: CUdeviceptr,    // [2048] BF16
    ple_key: CUdeviceptr,        // [8192] FP32
    ple_val: CUdeviceptr,        // [2048] FP32
    logits: CUdeviceptr,         // [vocab_size] FP32
    argmax_vals: CUdeviceptr,    // [128] FP32
    argmax_idxs: CUdeviceptr,    // [128] int32
    argmax_out: CUdeviceptr,     // [1] int32
    out_ring: CUdeviceptr,       // [4096] int32 (autonomous U=4 zero-sync ring)
    d_ring_idx: CUdeviceptr,     // [1] int32
    all_allocs: Vec<CUdeviceptr>,
}

pub struct Qwen4Stats {
    pub tokens: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub tok_s_gpu: f64,
    pub tok_s_wall: f64,
    pub k_avg: f64,
    pub vram_experts_per_layer: usize,
    pub host_us_per_token: f64,
}

struct C2fLmHeadState {
    rank: i32,
    n_cand: i32,
    n_hot: i32,
    n_total: i32,
    v_64: CUdeviceptr,
    u_qweight: CUdeviceptr,
    u_scales: CUdeviceptr,
    u_zeros: CUdeviceptr,
    perm_ids: CUdeviceptr,
    hot_ids: CUdeviceptr,
    hot_rows_vram: CUdeviceptr,
    z_buf: CUdeviceptr,
    x_q8_buf: CUdeviceptr,
    cand_ids: CUdeviceptr,
    stage2_tok_ids: CUdeviceptr,
    stage2_logits: CUdeviceptr,
    top1_val: CUdeviceptr,
    f_proj: CUfunction,
    f_stage1: CUfunction,
    f_stage2_pinned: CUfunction,
    f_argmax: CUfunction,
}

struct W2ColdLayer {
    w2_gate_ptr_table: CUdeviceptr, // [256] u64
    w2_up_ptr_table: CUdeviceptr,   // [256] u64
    w2_down_ptr_table: CUdeviceptr, // [256] u64
    is_w2_u8: CUdeviceptr,          // [256] u8
}

struct W2ColdState {
    group_shift: i32, // 0 for G64, 1 for G128
    n_w2_per_layer: usize,
    f_split: CUfunction,
    f_merge: CUfunction,
    f_w2_gemv: CUfunction,
    f_w2_fused: Option<CUfunction>,
    f_swiglu: CUfunction,
    layers: Vec<W2ColdLayer>,
    nat_ptrs_g: CUdeviceptr,
    nat_ptrs_u: CUdeviceptr,
    nat_ptrs_d: CUdeviceptr,
    nat_slot_map: CUdeviceptr,
    d_n_nat: CUdeviceptr,
    w2_ptrs_g: CUdeviceptr,
    w2_ptrs_u: CUdeviceptr,
    w2_ptrs_d: CUdeviceptr,
    w2_slot_map: CUdeviceptr,
    d_n_w2: CUdeviceptr,
    d_w2_hits_accum: CUdeviceptr,
    nat_down: CUdeviceptr,
    w2_gate: CUdeviceptr,
    w2_up: CUdeviceptr,
    w2_act: CUdeviceptr,
    w2_act_q8: CUdeviceptr,
    w2_down: CUdeviceptr,
}

struct W2Manifest {
    bin_path: String,
    group_size: i32,
    start_rank: usize,
    n_cold: usize,
    cids_by_layer: Vec<Vec<usize>>,
    entries: HashMap<(usize, String), (u64, usize)>,
}

fn parse_w2_cold_manifest(path: &Path) -> Result<W2Manifest, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read W2 manifest {}: {}", path.display(), e))?;
    let mut bin_path = String::new();
    let mut group_size = 128i32;
    let mut start_rank = 100usize;
    let mut n_cold = 96usize;
    let mut cids_by_layer: Vec<Vec<usize>> = Vec::new();
    let mut entries: HashMap<(usize, String), (u64, usize)> = HashMap::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("cfg ") {
            if let Some((k, v)) = rest.split_once(' ') {
                let v = v.trim();
                match k {
                    "w2_bin_path" => bin_path = v.to_string(),
                    "group_size" => group_size = v.parse().unwrap_or(128),
                    "n_layers" => {
                        let nl: usize = v.parse().unwrap_or(40);
                        if cids_by_layer.len() < nl {
                            cids_by_layer.resize(nl, Vec::new());
                        }
                    }
                    "start_rank" => start_rank = v.parse().unwrap_or(100),
                    "n_cold" => n_cold = v.parse().unwrap_or(96),
                    _ => {}
                }
            }
        } else if let Some(rest) = line.strip_prefix("cids ") {
            if let Some((il_s, csv)) = rest.split_once(' ') {
                let il: usize = il_s.parse().map_err(|_| format!("Bad cids layer: {}", line))?;
                if cids_by_layer.len() <= il {
                    cids_by_layer.resize(il + 1, Vec::new());
                }
                cids_by_layer[il] = csv
                    .split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .collect();
            }
        } else if let Some(rest) = line.strip_prefix("entry ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() == 4 {
                let il: usize = parts[0].parse().map_err(|_| format!("Bad entry il: {}", line))?;
                let proj = parts[1].to_string();
                let off: u64 = parts[2].parse().map_err(|_| format!("Bad entry off: {}", line))?;
                let stride: usize = parts[3].parse().map_err(|_| format!("Bad entry stride: {}", line))?;
                entries.insert((il, proj), (off, stride));
            }
        }
    }
    if bin_path.is_empty() {
        return Err("Missing `cfg w2_bin_path` in w2_cold_manifest.txt".to_string());
    }
    Ok(W2Manifest {
        bin_path,
        group_size,
        start_rank,
        n_cold,
        cids_by_layer,
        entries,
    })
}

/// Zero-crate parser for the embedded JSON header inside `cold_experts_w2*.bin`
/// (`magic[8] + u32_le hdr_len + utf8 JSON`, payload starts at `12 + hdr_len`).
fn parse_w2_cold_bin_header(bin_path: &Path) -> Result<W2Manifest, String> {
    let mut f = File::open(bin_path)
        .map_err(|e| format!("Failed to open W2 bin {}: {}", bin_path.display(), e))?;
    let mut prefix = [0u8; 12];
    f.read_exact(&mut prefix)
        .map_err(|e| format!("Failed to read W2 header prefix: {}", e))?;
    let hdr_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    let payload_base = (12 + hdr_len) as u64;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("Failed to read W2 JSON header: {}", e))?;
    let json = String::from_utf8(hdr_bytes)
        .map_err(|e| format!("Invalid UTF-8 in W2 header: {}", e))?;

    let find_int = |s: &str, key: &str, default: i64| -> i64 {
        let pat = format!("\"{}\"", key);
        if let Some(pos) = s.find(&pat) {
            let rest = &s[pos + pat.len()..];
            if let Some(colon) = rest.find(':') {
                let tail = rest[colon + 1..].trim_start();
                let num_s: String = tail
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '-')
                    .collect();
                if let Ok(v) = num_s.parse::<i64>() {
                    return v;
                }
            }
        }
        default
    };

    let group_size = find_int(&json, "group_size", 128) as i32;
    let start_rank = find_int(&json, "start_rank", 100) as usize;
    let n_cold = find_int(&json, "n_cold", 96) as usize;

    // Parse "cold_ids_by_layer": [[...], [...], ...]
    let mut cids_by_layer: Vec<Vec<usize>> = Vec::new();
    if let Some(p0) = json.find("\"cold_ids_by_layer\"") {
        let after = &json[p0..];
        if let Some(b0) = after.find('[') {
            let slice = &after[b0 + 1..];
            let mut depth = 1i32;
            let mut cur_start: Option<usize> = None;
            for (idx, ch) in slice.char_indices() {
                match ch {
                    '[' => {
                        depth += 1;
                        if depth == 2 {
                            cur_start = Some(idx + 1);
                        }
                    }
                    ']' => {
                        if depth == 2 {
                            if let Some(st) = cur_start.take() {
                                let nums: Vec<usize> = slice[st..idx]
                                    .split(',')
                                    .filter_map(|x| x.trim().parse::<usize>().ok())
                                    .collect();
                                cids_by_layer.push(nums);
                            }
                        }
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Parse "entries": [{ "layer": ..., "proj": "...", "w2_stride_bytes": ..., "offset_bytes": ... }, ...]
    let mut entries: HashMap<(usize, String), (u64, usize)> = HashMap::new();
    if let Some(p0) = json.find("\"entries\"") {
        let after = &json[p0..];
        if let Some(b0) = after.find('[') {
            let slice = &after[b0 + 1..];
            let mut obj_start: Option<usize> = None;
            for (idx, ch) in slice.char_indices() {
                match ch {
                    '{' => obj_start = Some(idx),
                    '}' => {
                        if let Some(st) = obj_start.take() {
                            let obj = &slice[st..=idx];
                            let il = find_int(obj, "layer", -1);
                            let stride = find_int(obj, "w2_stride_bytes", 0) as usize;
                            let off_rel = find_int(obj, "offset_bytes", 0) as u64;
                            let proj = if let Some(pp) = obj.find("\"proj\"") {
                                let r = &obj[pp + 6..];
                                if let Some(q1) = r.find('"') {
                                    let r2 = &r[q1 + 1..];
                                    r2.find('"').map(|q2| r2[..q2].to_string()).unwrap_or_default()
                                } else {
                                    String::new()
                                }
                            } else {
                                String::new()
                            };
                            if il >= 0 && !proj.is_empty() && stride > 0 {
                                entries.insert((il as usize, proj), (payload_base + off_rel, stride));
                            }
                        }
                    }
                    ']' if obj_start.is_none() => break,
                    _ => {}
                }
            }
        }
    }

    if cids_by_layer.is_empty() || entries.is_empty() {
        return Err(format!("Failed to parse W2 JSON header from {}", bin_path.display()));
    }
    Ok(W2Manifest {
        bin_path: bin_path.to_string_lossy().to_string(),
        group_size,
        start_rank,
        n_cold,
        cids_by_layer,
        entries,
    })
}

pub struct Qwen4RustEngine {
    pub drv: CudaDriver,
    pub device_name: String,
    ctx: CUcontext,
    mods: Vec<CUmodule>,
    stream: CUstream,
    pub config: Qwen4Config,
    k: Q4Kernels,
    backbone_base: CUdeviceptr,
    vram_exps_allocs: Vec<CUdeviceptr>,
    pinned_exps_host: Vec<*mut c_void>,
    vram_experts_per_layer: usize,
    iq2s_lut: CUdeviceptr,
    iq3xxs_lut: CUdeviceptr,
    iq3s_lut: CUdeviceptr,
    rope_cos: CUdeviceptr,
    rope_sin: CUdeviceptr,
    output_hc_norm: CUdeviceptr,
    output_hc_down: HcW4,
    output_hc_up: HcW4,
    lm_head: GgmlW,
    c2f: Option<C2fLmHeadState>,
    w2_cold: Option<W2ColdState>,
    layers: Vec<Qwen4LayerW>,
    ple1: Option<PleLayer1W>,
    gdn_states: Vec<GdnState>,
    qsa_states: Vec<QsaState>,
    sc: Q4Scratch,
    emb_file: Option<File>,
    emb_stage_host: *mut c_void,
    emb_stage_dptr: CUdeviceptr,
    g_l0: Option<(CUgraph, CUgraphExec)>,
    g_l1_to_39: Option<(CUgraph, CUgraphExec)>,
    g_step: Option<(CUgraph, CUgraphExec)>,
    cur_pos: usize,
    debug_sync: bool,
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn parse_manifest(
    path: &Path,
) -> Result<(HashMap<String, String>, HashMap<String, (usize, usize, i32)>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read manifest {}: {}", path.display(), e))?;
    let mut kv = HashMap::new();
    let mut tensors = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("tensor ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 3 {
                let off: usize = parts[1].parse().map_err(|_| format!("Bad off: {}", line))?;
                let len: usize = parts[2].parse().map_err(|_| format!("Bad len: {}", line))?;
                let tid: i32 = parts.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
                tensors.insert(parts[0].to_string(), (off, len, tid));
            }
        } else if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    Ok((kv, tensors))
}

fn kv_i32(kv: &HashMap<String, String>, key: &str, default: i32) -> i32 {
    kv.get(key).and_then(|s| s.parse::<i32>().ok()).unwrap_or(default)
}

fn kv_f32(kv: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    kv.get(key).and_then(|s| s.parse::<f32>().ok()).unwrap_or(default)
}

impl Qwen4RustEngine {
    pub fn load(
        model_dir: &Path,
        vram_expert_budget_gb: f64,
        max_ctx_override: Option<usize>,
        cold_prune_tau_override: Option<f32>,
        top6_mass: f32,
        top6_min_k: i32,
        use_c2f: bool,
        use_w2_cold: bool,
        w2_bin_override: Option<&Path>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let drv = CudaDriver::load()?;
        drv.init()?;
        let dev = drv.device_get(0)?;
        let device_name = drv.device_name(dev)?;
        let ctx = drv.ctx_create(dev)?;
        let stream = drv.stream_create(CU_STREAM_NON_BLOCKING)?;

        let load_mod = |fname: &str| -> Result<CUmodule, String> {
            let p = model_dir.join(fname);
            let bytes = std::fs::read(&p)
                .map_err(|e| format!("Failed to read PTX {}: {}", p.display(), e))?;
            drv.module_load_data(&bytes)
        };
        let m_dp4a = load_mod("qwen4_dp4a.ptx")?;
        let m_ops = load_mod("qwen4_ops.ptx")?;
        let m_arch = load_mod("qwen4_fused_arch.ptx")?;
        let m_moe = load_mod("qwen4_fused_moe.ptx")?;
        let m_w10 = load_mod("qwen4_wave10.ptx")?;
        let m_qsa = load_mod("qwen4_qsa_fast.ptx")?;
        let m_aux = load_mod("qwen4_aux.ptx")?;
        let mut mods = vec![m_dp4a, m_ops, m_arch, m_moe, m_w10, m_qsa, m_aux];
        let k = Q4Kernels::load(&drv, m_dp4a, m_ops, m_arch, m_moe, m_w10, m_qsa, m_aux)?;

        let (kv_map, tensors) = parse_manifest(&model_dir.join("manifest.txt"))?;
        let mut cfg = Qwen4Config::default();
        cfg.n_layers = kv_i32(&kv_map, "n_layers", 40) as usize;
        cfg.n_embd = kv_i32(&kv_map, "n_embd", 2048);
        cfg.vocab_size = kv_i32(&kv_map, "vocab_size", 248320);
        let exp_max_ctx = kv_i32(&kv_map, "max_ctx", 131072) as usize;
        cfg.max_ctx = max_ctx_override.map(|m| m.min(exp_max_ctx)).unwrap_or(exp_max_ctx);
        cfg.cold_prune_tau = cold_prune_tau_override.unwrap_or_else(|| kv_f32(&kv_map, "cold_prune_tau", 0.14));
        cfg.top6_mass = top6_mass;
        cfg.top6_min_k = top6_min_k.clamp(1, cfg.top_k);
        cfg.keep_exact_top = kv_i32(&kv_map, "keep_exact_top", 1);
        cfg.eps = kv_f32(&kv_map, "eps", 1e-6);

        // 1. Stream backbone.bin into ONE contiguous GPU allocation
        //    In `--c2f` mode, carve out `lm_head` (333.4 MiB Q5_K) into CUDA Mapped Pinned RAM!
        let bb_path = model_dir.join("backbone.bin");
        let bb_bytes = std::fs::metadata(&bb_path)
            .map_err(|e| format!("Failed to stat {}: {}", bb_path.display(), e))?
            .len() as usize;

        let mut pinned_exps_host: Vec<*mut c_void> = Vec::new();
        let (lm_off, lm_len, lm_tid) = *tensors
            .get("lm_head")
            .ok_or_else(|| "Missing `lm_head` in manifest.txt".to_string())?;
        let lm_skip_end = if use_c2f {
            tensors
                .values()
                .filter(|&&(o, _, _)| o > lm_off)
                .map(|&(o, _, _)| o)
                .min()
                .unwrap_or(bb_bytes)
        } else {
            lm_off
        };
        let lm_carved_bytes = lm_skip_end - lm_off;
        let vram_bb_bytes = bb_bytes - lm_carved_bytes;
        let backbone_base = drv.mem_alloc(vram_bb_bytes)?;

        let mut lm_pinned_host: *mut c_void = std::ptr::null_mut();
        let mut lm_pinned_dptr: CUdeviceptr = 0;
        {
            let file = File::open(&bb_path)
                .map_err(|e| format!("Failed to open {}: {}", bb_path.display(), e))?;
            let mut reader = BufReader::new(file);
            let mut buf = vec![0u8; (64 * 1024 * 1024).min(bb_bytes.max(1))];
            let stream_to_gpu = |rdr: &mut BufReader<File>, dst_base: CUdeviceptr, total: usize, b: &mut [u8]| -> Result<(), String> {
                let mut done = 0usize;
                while done < total {
                    let n = (total - done).min(b.len());
                    rdr.read_exact(&mut b[..n]).map_err(|e| format!("backbone.bin read: {}", e))?;
                    drv.memcpy_htod(dst_base + done as u64, &b[..n])?;
                    done += n;
                }
                Ok(())
            };
            if use_c2f {
                stream_to_gpu(&mut reader, backbone_base, lm_off, &mut buf)?;
                let (hp, dp) = drv.mem_host_alloc_mapped(lm_len)?;
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(hp as *mut u8, lm_len) };
                reader.read_exact(dst_slice).map_err(|e| format!("backbone.bin lm_head read: {}", e))?;
                lm_pinned_host = hp;
                lm_pinned_dptr = dp;
                pinned_exps_host.push(hp);
                let pad_after = lm_skip_end - (lm_off + lm_len);
                if pad_after > 0 {
                    let mut skip = vec![0u8; pad_after];
                    reader.read_exact(&mut skip).map_err(|e| format!("backbone.bin pad read: {}", e))?;
                }
                stream_to_gpu(&mut reader, backbone_base + lm_off as u64, bb_bytes - lm_skip_end, &mut buf)?;
            } else {
                stream_to_gpu(&mut reader, backbone_base, bb_bytes, &mut buf)?;
            }
        }

        let map_off = |off: usize| -> CUdeviceptr {
            if use_c2f && off >= lm_skip_end {
                backbone_base + (off - lm_carved_bytes) as u64
            } else {
                backbone_base + off as u64
            }
        };
        let ptr_of = |name: &str| -> Result<CUdeviceptr, String> {
            let &(off, _, _) = tensors
                .get(name)
                .ok_or_else(|| format!("Missing backbone tensor `{}`", name))?;
            Ok(map_off(off))
        };
        let ggml_of = |name: &str| -> Result<GgmlW, String> {
            let &(off, _, tid) = tensors
                .get(name)
                .ok_or_else(|| format!("Missing ggml tensor `{}`", name))?;
            Ok(GgmlW {
                ptr: map_off(off),
                tid,
            })
        };

        let iq2s_lut = ptr_of("lut.iq2_s")?;
        let iq3xxs_lut = ptr_of("lut.iq3_xxs")?;
        let iq3s_lut = ptr_of("lut.iq3_s")?;
        let rope_cos = ptr_of("rope_cos")?;
        let rope_sin = ptr_of("rope_sin")?;
        let output_hc_norm = ptr_of("output_hc_norm")?;
        let output_hc_down = HcW4 {
            q4: ptr_of("output_hc_down.q4")?,
            sc: ptr_of("output_hc_down.sc")?,
        };
        let output_hc_up = HcW4 {
            q4: ptr_of("output_hc_up.q4")?,
            sc: ptr_of("output_hc_up.sc")?,
        };
        let lm_head = if use_c2f {
            GgmlW { ptr: lm_pinned_dptr, tid: lm_tid }
        } else {
            ggml_of("lm_head")?
        };
        cfg.lm_head_ggml_type = lm_head.tid;

        // 2. Allocate scratch & KV states BEFORE expert budget sizing
        let mut sc = Self::alloc_scratch(&drv, &cfg)?;

        // 2b. Optional C2F-128 LM Head (17.55 MiB + 1.44 MiB Hot-1024 VRAM cache)
        let c2f = if use_c2f {
            let m_c2f = load_mod("qwen4_c2f.ptx")?;
            mods.push(m_c2f);
            let (c2f_kv, c2f_tensors) = parse_manifest(&model_dir.join("c2f_manifest.txt"))?;
            let rank = kv_i32(&c2f_kv, "rank", 128);
            let n_hot = kv_i32(&c2f_kv, "n_hot", 1024);
            let s1_per_blk = kv_i32(&c2f_kv, "stage1_per_block", 2);
            let n_cand = 256 * s1_per_blk;
            let n_total = n_cand + n_hot;

            let c2f_bin = std::fs::read(model_dir.join("c2f_lm_head.bin"))
                .map_err(|e| format!("Failed to read c2f_lm_head.bin: {}", e))?;
            let c2f_base = drv.mem_alloc(c2f_bin.len())?;
            drv.memcpy_htod(c2f_base, &c2f_bin)?;
            sc.all_allocs.push(c2f_base);

            let cptr = |name: &str| -> Result<CUdeviceptr, String> {
                let &(off, _, _) = c2f_tensors
                    .get(name)
                    .ok_or_else(|| format!("Missing c2f tensor `{}`", name))?;
                Ok(c2f_base + off as u64)
            };

            // Build Hot-1024 Q5_K row cache (~1.44 MiB) in VRAM directly from pinned lm_head!
            let &(hot_off, hot_len, _) = c2f_tensors
                .get("hot_ids")
                .ok_or_else(|| "Missing `hot_ids` in c2f_manifest.txt".to_string())?;
            let hot_slice = &c2f_bin[hot_off..hot_off + hot_len];
            let row_bytes = lm_len / (cfg.vocab_size as usize);
            let mut hot_rows_cpu = vec![0u8; (n_hot as usize) * row_bytes];
            let lm_src = unsafe { std::slice::from_raw_parts(lm_pinned_host as *const u8, lm_len) };
            for hi in 0..(n_hot as usize) {
                let tok_id = i32::from_le_bytes([
                    hot_slice[hi * 4],
                    hot_slice[hi * 4 + 1],
                    hot_slice[hi * 4 + 2],
                    hot_slice[hi * 4 + 3],
                ]) as usize;
                let src_off = tok_id * row_bytes;
                hot_rows_cpu[hi * row_bytes..(hi + 1) * row_bytes]
                    .copy_from_slice(&lm_src[src_off..src_off + row_bytes]);
            }
            let hot_rows_vram = drv.mem_alloc(hot_rows_cpu.len())?;
            drv.memcpy_htod(hot_rows_vram, &hot_rows_cpu)?;
            sc.all_allocs.push(hot_rows_vram);

            let s1_name = if s1_per_blk == 4 {
                "c2f_stage1_int4_top1024_kernel"
            } else {
                "c2f_stage1_int4_top512_kernel"
            };
            Some(C2fLmHeadState {
                rank,
                n_cand,
                n_hot,
                n_total,
                v_64: cptr("V_64")?,
                u_qweight: cptr("U_qweight")?,
                u_scales: cptr("U_scales")?,
                u_zeros: cptr("U_zeros")?,
                perm_ids: cptr("perm_ids")?,
                hot_ids: cptr("hot_ids")?,
                hot_rows_vram,
                z_buf: Self::alloc_zero(&drv, (rank as usize) * 4, &mut sc.all_allocs)?,
                x_q8_buf: Self::alloc_zero(&drv, ((cfg.n_embd as usize) / 32) * Q8_1_BLOCK_BYTES, &mut sc.all_allocs)?,
                cand_ids: Self::alloc_zero(&drv, (n_cand as usize) * 4, &mut sc.all_allocs)?,
                stage2_tok_ids: Self::alloc_zero(&drv, (n_total as usize) * 4, &mut sc.all_allocs)?,
                stage2_logits: Self::alloc_zero(&drv, (n_total as usize) * 4, &mut sc.all_allocs)?,
                top1_val: Self::alloc_zero(&drv, 4, &mut sc.all_allocs)?,
                f_proj: drv.module_get_function(m_c2f, "c2f_project_z_q8_kernel")?,
                f_stage1: drv.module_get_function(m_c2f, s1_name)?,
                f_stage2_pinned: drv.module_get_function(m_c2f, "c2f_stage2_q5_k_dp4a_pinned_kernel")?,
                f_argmax: drv.module_get_function(m_c2f, "c2f_argmax_kernel")?,
            })
        } else {
            None
        };
        let mut gdn_states = Vec::new();
        let mut qsa_states = Vec::new();
        let max_blocks = (cfg.max_ctx + 3) / 4;
        let max_super = (max_blocks + 3) / 4;

        for il in 0..cfg.n_layers {
            if cfg.layer_is_qsa[il] {
                qsa_states.push(QsaState {
                    idx_k_ring: Self::alloc_zero(&drv, 4 * 128 * 4, &mut sc.all_allocs)?,
                    k_pool_int8: Self::alloc_zero(&drv, max_blocks * 128, &mut sc.all_allocs)?,
                    k_pool_scale: Self::alloc_zero(&drv, max_blocks * 4, &mut sc.all_allocs)?,
                    k_super_int8: Self::alloc_zero(&drv, max_super * 128, &mut sc.all_allocs)?,
                    k_super_scale: Self::alloc_zero(&drv, max_super * 4, &mut sc.all_allocs)?,
                    k_int4: Self::alloc_zero(&drv, cfg.max_ctx * 2 * 128, &mut sc.all_allocs)?,
                    v_int4: Self::alloc_zero(&drv, cfg.max_ctx * 2 * 128, &mut sc.all_allocs)?,
                    k_scale_f16: Self::alloc_zero(&drv, cfg.max_ctx * 2 * 8 * 2, &mut sc.all_allocs)?,
                    v_scale_f16: Self::alloc_zero(&drv, cfg.max_ctx * 2 * 8 * 2, &mut sc.all_allocs)?,
                });
            } else {
                gdn_states.push(GdnState {
                    conv_state: Self::alloc_zero(&drv, 3 * 8192 * 4, &mut sc.all_allocs)?,
                    state_s: Self::alloc_zero(&drv, 32 * 128 * 128 * 2, &mut sc.all_allocs)?,
                });
            }
        }

        // 3. Load Zipfian-sorted routed experts:
        //    - Default mode: HOT experts in GPU VRAM (up to budget), COLD experts in CUDA Pinned Host RAM.
        //    - `--w2-cold` mode (Wave 17 3-Tier, ZERO Pinned-RAM OOM!):
        //        Tier 1 (ranks 0..n_vram-1, ~100/L): Native UD-IQ2_S in GPU VRAM
        //        Tier 2 (96/L from cold_experts_w2.bin): W2_G128 in GPU VRAM (SKIPPED from Pinned RAM!)
        //        Tier 3 (~60 coldest/L): Native UD-IQ2_S in Mapped Pinned RAM (~2.5 GiB total!)
        let (exp_kv, _) = parse_manifest(&model_dir.join("experts_manifest.txt"))?;
        let exp_bytes_per_e: usize = kv_i32(&exp_kv, "bytes_per_expert_triple", 3 * 512 * 824) as usize;
        let budget_bytes = (vram_expert_budget_gb * 1024.0 * 1024.0 * 1024.0) as usize;

        let mut w2_man: Option<W2Manifest> = None;
        let mut w2_file: Option<File> = None;
        let mut w2_funcs: Option<(CUfunction, CUfunction, CUfunction, Option<CUfunction>, CUfunction)> = None;
        let mut w2_layers_vec: Vec<W2ColdLayer> = Vec::new();
        let mut total_w2_loaded = 0usize;

        let max_vram_e_per_layer = if use_w2_cold {
            let man = if let Some(wp) = w2_bin_override {
                parse_w2_cold_bin_header(wp)?
            } else {
                let man_path = model_dir.join("w2_cold_manifest.txt");
                if man_path.is_file() {
                    parse_w2_cold_manifest(&man_path)?
                } else {
                    parse_w2_cold_bin_header(Path::new(r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\cold_experts_w2.bin"))?
                }
            };
            let m_w2 = load_mod("qwen4_cold_w2.ptx")?;
            let m_w2d = load_mod("qwen4_w2_dispatch.ptx")?;
            mods.push(m_w2);
            mods.push(m_w2d);
            let f_w2_gemv = drv.module_get_function(m_w2, "moe_batched_gemv_w2_dp4a_kernel")?;
            let f_w2_fused = drv
                .module_get_function(m_w2, "moe_batched_fused_gate_up_swiglu_w2_dp4a_kernel")
                .ok();
            let f_split = drv.module_get_function(m_w2d, "moe_split_native_w2_kernel")?;
            let f_merge = drv.module_get_function(m_w2d, "moe_merge_native_w2_down_kernel")?;
            let f_swiglu = drv.module_get_function(m_ops, "moe_swiglu_fuse_kernel")?;
            w2_funcs = Some((f_split, f_merge, f_w2_gemv, f_w2_fused, f_swiglu));

            let wf = File::open(&man.bin_path)
                .map_err(|e| format!("Failed to open W2 bin {}: {}", man.bin_path, e))?;
            w2_file = Some(wf);

            // Exact W2 byte size across all layers (96 experts/layer = ~2.988 GiB)
            let mut w2_total_bytes = 0usize;
            for il in 0..cfg.n_layers {
                for proj in &["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if let Some(&(_, stride)) = man.entries.get(&(il, proj.to_string())) {
                        w2_total_bytes += man.n_cold * stride;
                    }
                }
            }
            let nat_budget = budget_bytes.saturating_sub(w2_total_bytes);
            let n_nat = (nat_budget / (cfg.n_layers * exp_bytes_per_e))
                .min(man.start_rank)
                .min(cfg.n_experts);
            w2_man = Some(man);
            n_nat
        } else {
            (budget_bytes / (cfg.n_layers * exp_bytes_per_e)).min(cfg.n_experts)
        };

        let mut vram_exps_allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut gdn_i = 0usize;
        let mut qsa_i = 0usize;

        let mut exp_file = File::open(model_dir.join("experts_zipf.bin"))
            .map_err(|e| format!("Failed to open experts_zipf.bin: {}", e))?;

        let upload_u64 = |dst: CUdeviceptr, v: &[u64]| -> Result<(), String> {
            let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
            drv.memcpy_htod(dst, b)
        };

        for il in 0..cfg.n_layers {
            let p = format!("l{}", il);
            let exp_gate_tid = kv_i32(&exp_kv, &format!("l{}.gate_tid", il), GGML_TYPE_IQ2_S);
            let exp_down_tid = kv_i32(&exp_kv, &format!("l{}.down_tid", il), GGML_TYPE_IQ3_S);
            let g_stride = kv_i32(&exp_kv, &format!("l{}.gate_stride", il), 512 * 824) as usize;
            let u_stride = kv_i32(&exp_kv, &format!("l{}.up_stride", il), 512 * 824) as usize;
            let d_stride = kv_i32(&exp_kv, &format!("l{}.down_stride", il), 2048 * 276) as usize;
            let triple_stride = g_stride + u_stride + d_stride;

            // Parse Zipfian hot->orig expert ID permutation for this layer
            let perm: Vec<usize> = exp_kv
                .get(&format!("l{}.zipf_order", il))
                .map(|s| s.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).collect())
                .unwrap_or_else(|| (0..cfg.n_experts).collect());

            let n_vram = max_vram_e_per_layer.min(cfg.n_experts);

            // Tier 1: Native VRAM experts (ranks 0..n_vram)
            let vram_bytes = n_vram * triple_stride;
            let vram_ptr = if vram_bytes > 0 {
                let dp = drv.mem_alloc(vram_bytes)?;
                let mut tmp = vec![0u8; vram_bytes];
                exp_file.read_exact(&mut tmp).map_err(|e| format!("experts_zipf read vram L{}: {}", il, e))?;
                drv.memcpy_htod(dp, &tmp)?;
                vram_exps_allocs.push(dp);
                dp
            } else {
                0
            };

            let mut g_ptrs = vec![0u64; cfg.n_experts];
            let mut u_ptrs = vec![0u64; cfg.n_experts];
            let mut d_ptrs = vec![0u64; cfg.n_experts];
            let mut vram_mask = vec![0u8; cfg.n_experts];
            let mut nat_is_vram = vec![false; cfg.n_experts];

            for (rank, &orig_id) in perm.iter().take(n_vram).enumerate() {
                vram_mask[orig_id] = 1;
                nat_is_vram[orig_id] = true;
                let base = vram_ptr + (rank * triple_stride) as u64;
                g_ptrs[orig_id] = base;
                u_ptrs[orig_id] = base + g_stride as u64;
                d_ptrs[orig_id] = base + (g_stride + u_stride) as u64;
            }

            if let (Some(ref man), Some(ref mut wf)) = (&w2_man, &mut w2_file) {
                // Tier 2: W2_G128 experts in GPU VRAM (NOT pinned in host RAM!)
                let mut is_w2_cpu = vec![0u8; cfg.n_experts];
                let mut keep_pairs: Vec<(usize, usize)> = Vec::with_capacity(man.n_cold);
                if il < man.cids_by_layer.len() {
                    for (f_idx, &eid) in man.cids_by_layer[il].iter().enumerate() {
                        if eid < cfg.n_experts && !nat_is_vram[eid] {
                            keep_pairs.push((f_idx, eid));
                            is_w2_cpu[eid] = 1;
                            vram_mask[eid] = 1; // Router treats both Native & W2 VRAM experts as fast VRAM!
                        }
                    }
                }
                let n_keep = keep_pairs.len();
                total_w2_loaded += n_keep;

                // Tier 3: ONLY pin the ~60 coldest experts that are neither Tier-1 Native nor Tier-2 W2!
                let n_tier3 = perm
                    .iter()
                    .skip(n_vram)
                    .take(cfg.n_experts - n_vram)
                    .filter(|&&eid| is_w2_cpu[eid] == 0)
                    .count();
                let pin_bytes = n_tier3 * triple_stride;
                let (pin_hptr, pin_dptr) = if pin_bytes > 0 {
                    let (hp, dp) = drv.mem_host_alloc_mapped(pin_bytes)?;
                    pinned_exps_host.push(hp);
                    (hp, dp)
                } else {
                    (std::ptr::null_mut(), 0)
                };

                let mut tier3_slot = 0usize;
                for &orig_id in perm.iter().skip(n_vram).take(cfg.n_experts - n_vram) {
                    if is_w2_cpu[orig_id] != 0 {
                        // Skip Tier-2 expert in experts_zipf.bin (ZERO pinned RAM used!)
                        exp_file
                            .seek(SeekFrom::Current(triple_stride as i64))
                            .map_err(|e| format!("experts_zipf seek skip L{}: {}", il, e))?;
                    } else {
                        let dst_off = tier3_slot * triple_stride;
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (pin_hptr as *mut u8).add(dst_off),
                                triple_stride,
                            )
                        };
                        exp_file
                            .read_exact(dst_slice)
                            .map_err(|e| format!("experts_zipf read tier3 L{}: {}", il, e))?;
                        let base = pin_dptr + dst_off as u64;
                        g_ptrs[orig_id] = base;
                        u_ptrs[orig_id] = base + g_stride as u64;
                        d_ptrs[orig_id] = base + (g_stride + u_stride) as u64;
                        tier3_slot += 1;
                    }
                }

                // Load Tier-2 W2_G128 payloads from cold_experts_w2.bin into GPU VRAM
                let mut w2_tbls = [0u64; 3];
                let projs = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
                for (pi, proj) in projs.iter().enumerate() {
                    let &(off_0, stride) = man
                        .entries
                        .get(&(il, proj.to_string()))
                        .ok_or_else(|| format!("Missing W2 entry L{} {}", il, proj))?;
                    let mut w2_ptrs = vec![0u64; cfg.n_experts];
                    if n_keep > 0 {
                        let mut buf_cpu = vec![0u8; n_keep * stride];
                        for (slot_i, &(f_idx, _eid)) in keep_pairs.iter().enumerate() {
                            wf.seek(SeekFrom::Start(off_0 + (f_idx * stride) as u64))
                                .map_err(|e| format!("w2_bin seek L{} {}: {}", il, proj, e))?;
                            wf.read_exact(&mut buf_cpu[slot_i * stride..(slot_i + 1) * stride])
                                .map_err(|e| format!("w2_bin read L{} {}: {}", il, proj, e))?;
                        }
                        let dp = drv.mem_alloc(buf_cpu.len())?;
                        drv.memcpy_htod(dp, &buf_cpu)?;
                        vram_exps_allocs.push(dp);
                        for (slot_i, &(_f_idx, eid)) in keep_pairs.iter().enumerate() {
                            w2_ptrs[eid] = dp + (slot_i * stride) as u64;
                        }
                    }
                    let tbl_dp = Self::alloc_zero(&drv, cfg.n_experts * 8, &mut sc.all_allocs)?;
                    upload_u64(tbl_dp, &w2_ptrs)?;
                    w2_tbls[pi] = tbl_dp;
                }
                let is_w2_u8 = Self::alloc_zero(&drv, cfg.n_experts, &mut sc.all_allocs)?;
                drv.memcpy_htod(is_w2_u8, &is_w2_cpu)?;
                w2_layers_vec.push(W2ColdLayer {
                    w2_gate_ptr_table: w2_tbls[0],
                    w2_up_ptr_table: w2_tbls[1],
                    w2_down_ptr_table: w2_tbls[2],
                    is_w2_u8,
                });
            } else {
                // Default 2-tier mode: pin all remaining cold experts
                let n_pin = cfg.n_experts - n_vram;
                let pin_bytes = n_pin * triple_stride;
                let pin_dptr = if pin_bytes > 0 {
                    let (hptr, dptr) = drv.mem_host_alloc_mapped(pin_bytes)?;
                    let dst_slice = unsafe { std::slice::from_raw_parts_mut(hptr as *mut u8, pin_bytes) };
                    exp_file.read_exact(dst_slice).map_err(|e| format!("experts_zipf read pin L{}: {}", il, e))?;
                    pinned_exps_host.push(hptr);
                    dptr
                } else {
                    0
                };
                for (rank, &orig_id) in perm.iter().skip(n_vram).take(n_pin).enumerate() {
                    vram_mask[orig_id] = 0;
                    let base = pin_dptr + (rank * triple_stride) as u64;
                    g_ptrs[orig_id] = base;
                    u_ptrs[orig_id] = base + g_stride as u64;
                    d_ptrs[orig_id] = base + (g_stride + u_stride) as u64;
                }
            }

            let gate_ptr_table = Self::alloc_zero(&drv, cfg.n_experts * 8, &mut sc.all_allocs)?;
            let up_ptr_table = Self::alloc_zero(&drv, cfg.n_experts * 8, &mut sc.all_allocs)?;
            let down_ptr_table = Self::alloc_zero(&drv, cfg.n_experts * 8, &mut sc.all_allocs)?;
            let is_vram_u8 = Self::alloc_zero(&drv, cfg.n_experts, &mut sc.all_allocs)?;
            upload_u64(gate_ptr_table, &g_ptrs)?;
            upload_u64(up_ptr_table, &u_ptrs)?;
            upload_u64(down_ptr_table, &d_ptrs)?;
            drv.memcpy_htod(is_vram_u8, &vram_mask)?;

            let block = if cfg.layer_is_qsa[il] {
                let qi = qsa_i;
                qsa_i += 1;
                Qwen4BlockW::Qsa {
                    qsa_idx: qi,
                    idx_k_proj: ggml_of(&format!("{}.idx_k_proj", p))?,
                    idx_q_proj: ggml_of(&format!("{}.idx_q_proj", p))?,
                    idx_k_norm: ptr_of(&format!("{}.idx_k_norm", p))?,
                    idx_q_norm: ptr_of(&format!("{}.idx_q_norm", p))?,
                    attn_q: ggml_of(&format!("{}.attn_q", p))?,
                    attn_k: ggml_of(&format!("{}.attn_k", p))?,
                    attn_v: ggml_of(&format!("{}.attn_v", p))?,
                    attn_q_norm: ptr_of(&format!("{}.attn_q_norm", p))?,
                    attn_k_norm: ptr_of(&format!("{}.attn_k_norm", p))?,
                    attn_output: ggml_of(&format!("{}.attn_output", p))?,
                }
            } else {
                let gi = gdn_i;
                gdn_i += 1;
                Qwen4BlockW::DeltaNet {
                    gdn_idx: gi,
                    attn_qkv_gate: ggml_of(&format!("{}.attn_qkv_gate", p))?,
                    ssm_beta_alpha: ggml_of(&format!("{}.ssm_beta_alpha", p))?,
                    ssm_dt_bias: ptr_of(&format!("{}.ssm_dt_bias", p))?,
                    ssm_a: ptr_of(&format!("{}.ssm_a", p))?,
                    ssm_conv_w: ptr_of(&format!("{}.ssm_conv_w", p))?,
                    ssm_norm: ptr_of(&format!("{}.ssm_norm", p))?,
                    ssm_out: ggml_of(&format!("{}.ssm_out", p))?,
                }
            };

            layers.push(Qwen4LayerW {
                hc_attn_norm: ptr_of(&format!("{}.hc_attn_norm", p))?,
                hc_attn_down: HcW4 {
                    q4: ptr_of(&format!("{}.hc_attn_down.q4", p))?,
                    sc: ptr_of(&format!("{}.hc_attn_down.sc", p))?,
                },
                hc_attn_up: HcW4 {
                    q4: ptr_of(&format!("{}.hc_attn_up.q4", p))?,
                    sc: ptr_of(&format!("{}.hc_attn_up.sc", p))?,
                },
                hc_ffn_norm: ptr_of(&format!("{}.hc_ffn_norm", p))?,
                hc_ffn_down: HcW4 {
                    q4: ptr_of(&format!("{}.hc_ffn_down.q4", p))?,
                    sc: ptr_of(&format!("{}.hc_ffn_down.sc", p))?,
                },
                hc_ffn_up: HcW4 {
                    q4: ptr_of(&format!("{}.hc_ffn_up.q4", p))?,
                    sc: ptr_of(&format!("{}.hc_ffn_up.sc", p))?,
                },
                block,
                router_w_bf16: ptr_of(&format!("{}.router_w_bf16", p))?,
                sh_gate_w: ptr_of(&format!("{}.sh_gate_w", p))?,
                sh_gate_exp: ggml_of(&format!("{}.sh_gate_exp", p))?,
                sh_up_exp: ggml_of(&format!("{}.sh_up_exp", p))?,
                sh_down_exp: ggml_of(&format!("{}.sh_down_exp", p))?,
                exp_gate_tid,
                exp_down_tid,
                gate_ptr_table,
                up_ptr_table,
                down_ptr_table,
                is_vram_u8,
            });
        }

        let ple1 = if tensors.contains_key("l1.ple_key") {
            Some(PleLayer1W {
                ple_key: ggml_of("l1.ple_key")?,
                ple_value: ggml_of("l1.ple_value")?,
                norm_key: ptr_of("l1.ple_norm_key")?,
                norm_query: ptr_of("l1.ple_norm_query")?,
                norm_conv: ptr_of("l1.ple_norm_conv")?,
                conv_w: ptr_of("l1.ple_conv_w")?,
                conv_state: Self::alloc_zero(
                    &drv,
                    (cfg.ple_kern as usize - 1) * (cfg.ple_ngram as usize) * 8192 * 4,
                    &mut sc.all_allocs,
                )?,
                gated_buf: Self::alloc_zero(&drv, 8192 * 4, &mut sc.all_allocs)?,
                normed_buf: Self::alloc_zero(&drv, 8192 * 4, &mut sc.all_allocs)?,
            })
        } else {
            None
        };

        let emb_path = model_dir.join("token_embd.bin");
        let emb_file = File::open(&emb_path).ok();
        // Tiny 16 KB Mapped Pinned staging buffer (0 MB extra RAM!) for fast async token embedding upload
        let (emb_stage_host, emb_stage_dptr) = drv.mem_host_alloc_mapped(16 * 1024)?;
        pinned_exps_host.push(emb_stage_host);

        let w2_cold = if let (Some(man), Some((f_split, f_merge, f_w2_gemv, f_w2_fused, f_swiglu))) = (w2_man, w2_funcs) {
            let k_max = cfg.top_k as usize;
            let n_ff = cfg.n_ff_exp as usize;
            let d_emb = cfg.n_embd as usize;
            let gshift = if man.group_size == 128 { 1 } else { 0 };
            Some(W2ColdState {
                group_shift: gshift,
                n_w2_per_layer: total_w2_loaded / cfg.n_layers.max(1),
                f_split,
                f_merge,
                f_w2_gemv,
                f_w2_fused,
                f_swiglu,
                layers: w2_layers_vec,
                nat_ptrs_g: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                nat_ptrs_u: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                nat_ptrs_d: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                nat_slot_map: Self::alloc_zero(&drv, k_max * 4, &mut sc.all_allocs)?,
                d_n_nat: Self::alloc_zero(&drv, 4, &mut sc.all_allocs)?,
                w2_ptrs_g: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                w2_ptrs_u: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                w2_ptrs_d: Self::alloc_zero(&drv, k_max * 8, &mut sc.all_allocs)?,
                w2_slot_map: Self::alloc_zero(&drv, k_max * 4, &mut sc.all_allocs)?,
                d_n_w2: Self::alloc_zero(&drv, 4, &mut sc.all_allocs)?,
                d_w2_hits_accum: Self::alloc_zero(&drv, 4, &mut sc.all_allocs)?,
                nat_down: Self::alloc_zero(&drv, k_max * d_emb * 2, &mut sc.all_allocs)?,
                w2_gate: Self::alloc_zero(&drv, k_max * n_ff * 2, &mut sc.all_allocs)?,
                w2_up: Self::alloc_zero(&drv, k_max * n_ff * 2, &mut sc.all_allocs)?,
                w2_act: Self::alloc_zero(&drv, k_max * n_ff * 2, &mut sc.all_allocs)?,
                w2_act_q8: Self::alloc_zero(&drv, k_max * (n_ff / 32) * Q8_1_BLOCK_BYTES, &mut sc.all_allocs)?,
                w2_down: Self::alloc_zero(&drv, k_max * d_emb * 2, &mut sc.all_allocs)?,
            })
        } else {
            None
        };
        let total_vram_e_per_layer = max_vram_e_per_layer + w2_cold.as_ref().map(|w| w.n_w2_per_layer).unwrap_or(0);

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_str = if let Some((free_b, total_b)) = drv.mem_get_info() {
            format!(
                "{:.3} / {:.2} GiB",
                (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
                total_b as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        } else {
            "N/A".to_string()
        };
        let tier_str = if let Some(ref w2) = w2_cold {
            format!("{}/256/L ({} nat + {} W2_G128)", total_vram_e_per_layer, max_vram_e_per_layer, w2.n_w2_per_layer)
        } else {
            format!("{}/256/L", max_vram_e_per_layer)
        };
        println!(
            "[rust_polyinfer::qwen4] Loaded Qwen4-35B-A3B {} on {} | max_ctx={} | VRAM experts={} | tau={} | top6_mass={} (min_k={}) | lm_head={} | VRAM={} | {:.1} ms",
            if w2_cold.is_some() { "Wave 17 W2-Cold" } else { "Wave 11D Gold" },
            device_name,
            cfg.max_ctx,
            tier_str,
            cfg.cold_prune_tau,
            cfg.top6_mass,
            cfg.top6_min_k,
            if c2f.is_some() { "C2F-128+PinnedQ5_K" } else { "FullQ5_K" },
            vram_str,
            load_ms,
        );

        Ok(Self {
            drv,
            device_name,
            ctx,
            mods,
            stream,
            config: cfg,
            k,
            backbone_base,
            vram_exps_allocs,
            pinned_exps_host,
            vram_experts_per_layer: total_vram_e_per_layer,
            iq2s_lut,
            iq3xxs_lut,
            iq3s_lut,
            rope_cos,
            rope_sin,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            lm_head,
            c2f,
            w2_cold,
            layers,
            ple1,
            gdn_states,
            qsa_states,
            sc,
            emb_file,
            emb_stage_host,
            emb_stage_dptr,
            g_l0: None,
            g_l1_to_39: None,
            g_step: None,
            cur_pos: 0,
            debug_sync: false,
        })
    }

    fn alloc_zero(
        drv: &CudaDriver,
        bytes: usize,
        all: &mut Vec<CUdeviceptr>,
    ) -> Result<CUdeviceptr, String> {
        let p = drv.mem_alloc(bytes)?;
        drv.memset_d8(p, 0, bytes)?;
        all.push(p);
        Ok(p)
    }

    fn alloc_scratch(drv: &CudaDriver, cfg: &Qwen4Config) -> Result<Q4Scratch, String> {
        let mut all = Vec::new();
        let d = cfg.n_embd as usize;
        let hc = cfg.hc as usize;
        Ok(Q4Scratch {
            d_pos: Self::alloc_zero(drv, 4, &mut all)?,
            res_hc: Self::alloc_zero(drv, hc * d * 2, &mut all)?,
            hc_xn: Self::alloc_zero(drv, hc * d * 2, &mut all)?,
            hc_inject: Self::alloc_zero(drv, hc * 4, &mut all)?,
            cur: Self::alloc_zero(drv, d * 2, &mut all)?,
            block_out: Self::alloc_zero(drv, d * 2, &mut all)?,
            x_q8_8192: Self::alloc_zero(drv, (8192 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_256: Self::alloc_zero(drv, (256 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_2048: Self::alloc_zero(drv, (2048 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_4096: Self::alloc_zero(drv, (4096 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_512: Self::alloc_zero(drv, (512 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            gdn_qkvz: Self::alloc_zero(drv, 12288 * 2, &mut all)?,
            gdn_ba: Self::alloc_zero(drv, 64 * 4, &mut all)?,
            gdn_out: Self::alloc_zero(drv, 4096 * 2, &mut all)?,
            idx_k_raw: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            idx_q: Self::alloc_zero(drv, 512 * 4, &mut all)?,
            idx_q_i8: Self::alloc_zero(drv, 4 * 128, &mut all)?,
            idx_q_sc: Self::alloc_zero(drv, 4 * 4, &mut all)?,
            idx_top_super: Self::alloc_zero(drv, 1024 * 4, &mut all)?,
            sel_tokens: Self::alloc_zero(drv, 2064 * 4, &mut all)?,
            d_n_sel: Self::alloc_zero(drv, 4, &mut all)?,
            qsa_qfull: Self::alloc_zero(drv, 16 * 2 * 256 * 2, &mut all)?,
            qsa_q_in: Self::alloc_zero(drv, 16 * 256 * 2, &mut all)?,
            qsa_gate: Self::alloc_zero(drv, 16 * 256 * 2, &mut all)?,
            qsa_k: Self::alloc_zero(drv, 2 * 256 * 2, &mut all)?,
            qsa_v: Self::alloc_zero(drv, 2 * 256 * 2, &mut all)?,
            qsa_out: Self::alloc_zero(drv, 16 * 256 * 2, &mut all)?,
            qsa_q_i8_even: Self::alloc_zero(drv, 16 * 32 * 4, &mut all)?,
            qsa_q_i8_odd: Self::alloc_zero(drv, 16 * 32 * 4, &mut all)?,
            qsa_q_sum8: Self::alloc_zero(drv, 16 * 32 * 4, &mut all)?,
            qsa_q_sc: Self::alloc_zero(drv, 16 * 8 * 4, &mut all)?,
            qsa_partial_out: Self::alloc_zero(drv, 16 * 16 * 256 * 4, &mut all)?,
            qsa_partial_m: Self::alloc_zero(drv, 16 * 16 * 4, &mut all)?,
            qsa_partial_l: Self::alloc_zero(drv, 16 * 16 * 4, &mut all)?,
            router_logits: Self::alloc_zero(drv, 256 * 4, &mut all)?,
            topk_ids: Self::alloc_zero(drv, 8 * 4, &mut all)?,
            topk_weights: Self::alloc_zero(drv, 8 * 4, &mut all)?,
            d_k_active: Self::alloc_zero(drv, 4, &mut all)?,
            d_k_accum: Self::alloc_zero(drv, 4, &mut all)?,
            moe_ptrs_g: Self::alloc_zero(drv, 8 * 8, &mut all)?,
            moe_ptrs_u: Self::alloc_zero(drv, 8 * 8, &mut all)?,
            moe_ptrs_d: Self::alloc_zero(drv, 8 * 8, &mut all)?,
            moe_act_q8: Self::alloc_zero(drv, 8 * (512 / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            moe_down: Self::alloc_zero(drv, 8 * d * 2, &mut all)?,
            sh_down: Self::alloc_zero(drv, d * 2, &mut all)?,
            ple_emb_gpu: Self::alloc_zero(drv, d * 2, &mut all)?,
            ple_key: Self::alloc_zero(drv, 8192 * 4, &mut all)?,
            ple_val: Self::alloc_zero(drv, d * 4, &mut all)?,
            logits: Self::alloc_zero(drv, (cfg.vocab_size as usize) * 4, &mut all)?,
            argmax_vals: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            argmax_idxs: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            argmax_out: Self::alloc_zero(drv, 4, &mut all)?,
            out_ring: Self::alloc_zero(drv, 4096 * 4, &mut all)?,
            d_ring_idx: Self::alloc_zero(drv, 4, &mut all)?,
            all_allocs: all,
        })
    }

    fn dp4a_func_and_lut(&self, tid: i32) -> Result<(CUfunction, Option<CUdeviceptr>), String> {
        match tid {
            GGML_TYPE_Q4_K => Ok((self.k.dp4a_q4_k_t1, None)),
            GGML_TYPE_Q5_K => Ok((self.k.dp4a_q5_k_t1, None)),
            GGML_TYPE_Q6_K => Ok((self.k.dp4a_q6_k_t1, None)),
            GGML_TYPE_Q8_0 => Ok((self.k.dp4a_q8_0_t1, None)),
            GGML_TYPE_IQ2_S => Ok((self.k.dp4a_iq2_s_t1, Some(self.iq2s_lut))),
            GGML_TYPE_IQ3_XXS => Ok((self.k.dp4a_iq3_xxs_t1, Some(self.iq3xxs_lut))),
            GGML_TYPE_IQ3_S => Ok((self.k.dp4a_iq3_s_t1, Some(self.iq3s_lut))),
            other => Err(format!("Unsupported GGML dp4a tid={}", other)),
        }
    }

    pub fn set_debug_sync(&mut self, enabled: bool) {
        self.debug_sync = enabled;
    }

    #[inline]
    fn sync_dbg(&self, active: bool, tag: &str) -> Result<(), String> {
        if active {
            self.drv
                .stream_synchronize(self.stream)
                .map_err(|e| format!("{} -> {}", tag, e))?;
            eprintln!("[debug-sync] OK: {}", tag);
        }
        Ok(())
    }

    fn launch_gemv_auto(
        &self,
        w: GgmlW,
        x_bf16: CUdeviceptr,
        x_q8: CUdeviceptr,
        out: CUdeviceptr,
        m: i32,
        k_dim: i32,
        out_is_bf16: i32,
    ) -> Result<(), String> {
        if w.tid == GGML_TYPE_BF16 && out_is_bf16 == 0 {
            let mut p_w = w.ptr;
            let mut p_x = x_bf16;
            let mut p_o = out;
            let mut mv = m;
            let mut kv = k_dim;
            let gx = ((m as u32) + 7) / 8;
            let mut params = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut mv), arg_ptr(&mut kv)];
            return self.drv.launch_kernel(self.k.router_mv_bf16_f32, (gx, 1, 1), (256, 1, 1), 0, self.stream, &mut params);
        }
        if w.tid == GGML_TYPE_F32 && out_is_bf16 == 0 {
            let mut p_w = w.ptr;
            let mut p_x = x_bf16;
            let mut p_o = out;
            let mut mv = m;
            let mut kv = k_dim;
            let gx = ((m as u32) + 7) / 8;
            let mut params = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut mv), arg_ptr(&mut kv)];
            return self.drv.launch_kernel(self.k.gemv_f32_bf16_small, (gx, 1, 1), (256, 1, 1), 0, self.stream, &mut params);
        }
        self.launch_dp4a_gemv(w, x_q8, out, m, k_dim, out_is_bf16)
    }

    fn launch_dp4a_gemv(
        &self,
        w: GgmlW,
        x_q8: CUdeviceptr,
        out: CUdeviceptr,
        m: i32,
        k_dim: i32,
        out_is_bf16: i32,
    ) -> Result<(), String> {
        let (func, opt_lut) = self.dp4a_func_and_lut(w.tid)?;
        let mut p_w = w.ptr;
        let mut p_pt: u64 = 0;
        let mut p_eid: u64 = 0;
        let mut p_x = x_q8;
        let mut p_o = out;
        let mut mv = m;
        let mut kv = k_dim;
        let mut tv: i32 = 1;
        let mut tk: i32 = 1;
        let mut es: i64 = 0;
        let mut xs: i64 = 0;
        let mut xt: i64 = (k_dim / 32) as i64;
        let mut ob = out_is_bf16;
        let mut dk: u64 = 0;
        let gx = ((m as u32) + 3) / 4;
        if let Some(mut lut) = opt_lut {
            let mut params = [
                arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut lut),
                arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                arg_ptr(&mut dk),
            ];
            self.drv.launch_kernel(func, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
        } else {
            let mut params = [
                arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                arg_ptr(&mut dk),
            ];
            self.drv.launch_kernel(func, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
        }
    }

    fn enqueue_hc_pre(&self, down: HcW4, up: HcW4, write_inject: bool) -> Result<(), String> {
        let s = self.stream;
        let sc = &self.sc;
        let mut hc = self.config.hc;
        let mut hc_lr = self.config.hc_lr;
        let mut k_dim: i32 = 8192;
        let mut p_dq4 = down.q4;
        let mut p_dsc = down.sc;
        let mut p_x = sc.x_q8_8192;
        let mut p_lo = sc.x_q8_256;
        let mut p_inj: u64 = if write_inject { sc.hc_inject } else { 0 };
        let n_grps = ((hc_lr / 32) + if write_inject { 1 } else { 0 }) as u32;
        let mut p1 = [
            arg_ptr(&mut p_dq4), arg_ptr(&mut p_dsc), arg_ptr(&mut p_x),
            arg_ptr(&mut p_lo), arg_ptr(&mut p_inj), arg_ptr(&mut hc),
            arg_ptr(&mut hc_lr), arg_ptr(&mut k_dim),
        ];
        self.drv.launch_kernel(self.k.hc_w4_down_silu_q8_1, (n_grps, 1, 1), (1024, 1, 1), 0, s, &mut p1)?;

        let mut p_uq4 = up.q4;
        let mut p_usc = up.sc;
        let mut p_xn = sc.hc_xn;
        let mut p_cur = sc.cur;
        let mut p_cur_q8 = sc.x_q8_2048;
        let mut n_embd = self.config.n_embd;
        let mut n_grps_k: i32 = 8; // 256 / 32
        let mut p2 = [
            arg_ptr(&mut p_uq4), arg_ptr(&mut p_usc), arg_ptr(&mut p_lo),
            arg_ptr(&mut p_xn), arg_ptr(&mut p_cur), arg_ptr(&mut p_cur_q8),
            arg_ptr(&mut hc), arg_ptr(&mut n_embd), arg_ptr(&mut n_grps_k),
        ];
        self.drv.launch_kernel(self.k.hc_w4_up_and_mix_pre, (((n_embd as u32) + 63) / 64, 1, 1), (64, 1, 1), 0, s, &mut p2)
    }

    fn enqueue_layer(&self, il: usize, dbg_trace: bool) -> Result<(), String> {
        let s = self.stream;
        let cfg = &self.config;
        let sc = &self.sc;
        let lw = &self.layers[il];
        let mut d = cfg.n_embd;
        let mut eps = cfg.eps;
        let dbg = dbg_trace && (il == 0 || il == 1 || il == 3);

        // 1. Pre-Attn HC
        self.enqueue_hc_pre(lw.hc_attn_down, lw.hc_attn_up, true)?;
        self.sync_dbg(dbg, &format!("L{} pre_attn_hc", il))?;

        // 2. DeltaNet OR QSA
        match &lw.block {
            Qwen4BlockW::DeltaNet {
                gdn_idx,
                attn_qkv_gate,
                ssm_beta_alpha,
                ssm_dt_bias,
                ssm_a,
                ssm_conv_w,
                ssm_norm,
                ssm_out,
            } => {
                let st = &self.gdn_states[*gdn_idx];
                self.launch_dp4a_gemv(*attn_qkv_gate, sc.x_q8_2048, sc.gdn_qkvz, 12288, d, 1)?;
                // ssm_beta_alpha [64, 2048] FP32 -> gdn_ba [64] FP32
                {
                    let mut p_w = ssm_beta_alpha.ptr;
                    let mut p_x = sc.cur;
                    let mut p_o = sc.gdn_ba;
                    let mut m: i32 = 64;
                    let mut params = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut m), arg_ptr(&mut d)];
                    self.drv.launch_kernel(self.k.gemv_f32_bf16_small, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_qkv = sc.gdn_qkvz;
                    let mut p_cs = st.conv_state;
                    let mut p_cw = *ssm_conv_w;
                    let mut p_beta = sc.gdn_ba;
                    let mut p_alpha = sc.gdn_ba + 32 * 4;
                    let mut p_dt = *ssm_dt_bias;
                    let mut p_a = *ssm_a;
                    let mut p_z = sc.gdn_qkvz + 8192 * 2;
                    let mut p_sn = *ssm_norm;
                    let mut p_ss = st.state_s;
                    let mut p_out = sc.gdn_out;
                    let mut nk = cfg.ssm_num_k_heads;
                    let mut nv = cfg.ssm_num_v_heads;
                    let mut params = [
                        arg_ptr(&mut p_qkv), arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                        arg_ptr(&mut p_beta), arg_ptr(&mut p_alpha), arg_ptr(&mut p_dt),
                        arg_ptr(&mut p_a), arg_ptr(&mut p_z), arg_ptr(&mut p_sn),
                        arg_ptr(&mut p_ss), arg_ptr(&mut p_out),
                        arg_ptr(&mut nk), arg_ptr(&mut nv), arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(self.k.gdn_decode_step_bf16_fused, (nk as u32, 1, 1), (512, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_x = sc.gdn_out;
                    let mut p_o = sc.x_q8_4096;
                    let mut nb: i32 = 4096 / 32;
                    let mut is_bf16: i32 = 1;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                    self.drv.launch_kernel(self.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
                }
                self.launch_dp4a_gemv(*ssm_out, sc.x_q8_4096, sc.block_out, d, 4096, 1)?;
                self.sync_dbg(dbg, &format!("L{} deltanet_block", il))?;
            }
            Qwen4BlockW::Qsa {
                qsa_idx,
                idx_k_proj,
                idx_q_proj,
                idx_k_norm,
                idx_q_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
            } => {
                let st = &self.qsa_states[*qsa_idx];
                self.launch_gemv_auto(*idx_k_proj, sc.cur, sc.x_q8_2048, sc.idx_k_raw, 128, d, 0)?;
                self.launch_gemv_auto(*idx_q_proj, sc.cur, sc.x_q8_2048, sc.idx_q, 512, d, 0)?;
                self.sync_dbg(dbg, &format!("L{} qsa_idx_proj", il))?;
                self.launch_dp4a_gemv(*attn_q, sc.x_q8_2048, sc.qsa_qfull, 8192, d, 1)?;
                self.launch_dp4a_gemv(*attn_k, sc.x_q8_2048, sc.qsa_k, 512, d, 1)?;
                self.launch_dp4a_gemv(*attn_v, sc.x_q8_2048, sc.qsa_v, 512, d, 1)?;
                self.sync_dbg(dbg, &format!("L{} qsa_qkv", il))?;

                // Split qfull [16, 2, 256] -> q_in [16, 256] & gate [16, 256]
                {
                    let mut p_qf = sc.qsa_qfull;
                    let mut p_qi = sc.qsa_q_in;
                    let mut p_ga = sc.qsa_gate;
                    let mut params = [arg_ptr(&mut p_qf), arg_ptr(&mut p_qi), arg_ptr(&mut p_ga)];
                    self.drv.launch_kernel(self.k.split_qsa_qfull, (16, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }

                // Indexer pool update + 2-level select
                let mut rope_dim = cfg.rope_dim;
                {
                    let mut p_kr = sc.idx_k_raw;
                    let mut p_ring = st.idx_k_ring;
                    let mut p_kn = *idx_k_norm;
                    let mut p_rc = self.rope_cos;
                    let mut p_rs = self.rope_sin;
                    let mut p_kp = st.k_pool_int8;
                    let mut p_kps = st.k_pool_scale;
                    let mut p_ks = st.k_super_int8;
                    let mut p_kss = st.k_super_scale;
                    let mut p_pos = sc.d_pos;
                    let mut params = [
                        arg_ptr(&mut p_kr), arg_ptr(&mut p_ring), arg_ptr(&mut p_kn),
                        arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                        arg_ptr(&mut p_kp), arg_ptr(&mut p_kps), arg_ptr(&mut p_ks), arg_ptr(&mut p_kss),
                        arg_ptr(&mut p_pos), arg_ptr(&mut rope_dim), arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(self.k.qsa_indexer_update_pool_dpos, (1, 1, 1), (128, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_qi = sc.idx_q;
                    let mut p_qn = *idx_q_norm;
                    let mut p_rc = self.rope_cos;
                    let mut p_rs = self.rope_sin;
                    let mut p_pos = sc.d_pos;
                    let mut p_qi8 = sc.idx_q_i8;
                    let mut p_qsc = sc.idx_q_sc;
                    let mut do_nr: i32 = 1;
                    let mut p1 = [
                        arg_ptr(&mut p_qi), arg_ptr(&mut p_qn), arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                        arg_ptr(&mut p_pos), arg_ptr(&mut p_qi8), arg_ptr(&mut p_qsc),
                        arg_ptr(&mut do_nr), arg_ptr(&mut rope_dim), arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(self.k.qsa_idx_prep_q_int8_dpos, (4, 1, 1), (128, 1, 1), 0, s, &mut p1)?;

                    let mut p_kp = st.k_pool_int8;
                    let mut p_kps = st.k_pool_scale;
                    let mut p_ks = st.k_super_int8;
                    let mut p_kss = st.k_super_scale;
                    let mut p_ts = sc.idx_top_super;
                    let mut p_st = sc.sel_tokens;
                    let mut p_ns = sc.d_n_sel;
                    let mut p2 = [
                        arg_ptr(&mut p_qi8), arg_ptr(&mut p_qsc), arg_ptr(&mut p_kp), arg_ptr(&mut p_kps),
                        arg_ptr(&mut p_ks), arg_ptr(&mut p_kss), arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_ts), arg_ptr(&mut p_st), arg_ptr(&mut p_ns),
                    ];
                    self.drv.launch_kernel(self.k.qsa_idx_hier_stage1, (256, 1, 1), (128, 1, 1), 0, s, &mut p2)?;

                    let mut p3 = [
                        arg_ptr(&mut p_qi8), arg_ptr(&mut p_qsc), arg_ptr(&mut p_kp), arg_ptr(&mut p_kps),
                        arg_ptr(&mut p_pos), arg_ptr(&mut p_ts), arg_ptr(&mut p_st), arg_ptr(&mut p_ns),
                    ];
                    self.drv.launch_kernel(self.k.qsa_idx_hier_stage2, (256, 1, 1), (128, 1, 1), 0, s, &mut p3)?;
                }

                // Fast INT4 QSA Decode (GQA 8:1)
                {
                    let mut p_qi = sc.qsa_q_in;
                    let mut p_ki = sc.qsa_k;
                    let mut p_vi = sc.qsa_v;
                    let mut p_qn = *attn_q_norm;
                    let mut p_kn = *attn_k_norm;
                    let mut p_rc = self.rope_cos;
                    let mut p_rs = self.rope_sin;
                    let mut p_pos = sc.d_pos;
                    let mut p_qe = sc.qsa_q_i8_even;
                    let mut p_qo = sc.qsa_q_i8_odd;
                    let mut p_qs = sc.qsa_q_sum8;
                    let mut p_qsc = sc.qsa_q_sc;
                    let mut p_ki4 = st.k_int4;
                    let mut p_vi4 = st.v_int4;
                    let mut p_ksc = st.k_scale_f16;
                    let mut p_vsc = st.v_scale_f16;
                    let mut nq = cfg.n_head_q;
                    let mut nkv = cfg.n_head_kv;
                    let mut kq_sc: f32 = 1.0 / (cfg.head_dim as f32).sqrt();
                    let mut p1 = [
                        arg_ptr(&mut p_qi), arg_ptr(&mut p_ki), arg_ptr(&mut p_vi),
                        arg_ptr(&mut p_qn), arg_ptr(&mut p_kn), arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                        arg_ptr(&mut p_pos), arg_ptr(&mut p_qe), arg_ptr(&mut p_qo), arg_ptr(&mut p_qs), arg_ptr(&mut p_qsc),
                        arg_ptr(&mut p_ki4), arg_ptr(&mut p_vi4), arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc),
                        arg_ptr(&mut nq), arg_ptr(&mut nkv), arg_ptr(&mut rope_dim), arg_ptr(&mut eps), arg_ptr(&mut kq_sc),
                    ];
                    self.drv.launch_kernel(self.k.qsa_prep_kv_int4_fast_dpos, ((nq + nkv) as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;

                    let mut p_st = sc.sel_tokens;
                    let mut p_ns = sc.d_n_sel;
                    let mut p_po = sc.qsa_partial_out;
                    let mut p_pm = sc.qsa_partial_m;
                    let mut p_pl = sc.qsa_partial_l;
                    let mut n_sp: i32 = 16;
                    let mut p2 = [
                        arg_ptr(&mut p_qe), arg_ptr(&mut p_qo), arg_ptr(&mut p_qs), arg_ptr(&mut p_qsc),
                        arg_ptr(&mut p_ki4), arg_ptr(&mut p_vi4), arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_st), arg_ptr(&mut p_ns),
                        arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl),
                        arg_ptr(&mut nkv), arg_ptr(&mut n_sp),
                    ];
                    self.drv.launch_kernel(self.k.qsa_sparse_attn_split_int4_gqa8_dp4a, (nkv as u32, 16, 1), (256, 1, 1), 0, s, &mut p2)?;

                    let mut p_ga = sc.qsa_gate;
                    let mut p_out = sc.qsa_out;
                    let mut p3 = [arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl), arg_ptr(&mut p_ga), arg_ptr(&mut p_out), arg_ptr(&mut n_sp)];
                    self.drv.launch_kernel(self.k.qsa_sparse_attn_combine_gate_fast, (nq as u32, 1, 1), (256, 1, 1), 0, s, &mut p3)?;
                }
                {
                    let mut p_x = sc.qsa_out;
                    let mut p_o = sc.x_q8_4096;
                    let mut nb: i32 = 4096 / 32;
                    let mut is_bf16: i32 = 1;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                    self.drv.launch_kernel(self.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
                }
                self.launch_dp4a_gemv(*attn_output, sc.x_q8_4096, sc.block_out, d, 4096, 1)?;
                self.sync_dbg(dbg, &format!("L{} qsa_block", il))?;
            }
        }

        // 3. Post-Attn HC combine + Pre-FFN RMSNorm + Q8_1
        {
            let mut p_rh = sc.res_hc;
            let mut p_bo = sc.block_out;
            let mut p_inj = sc.hc_inject;
            let mut p_nw = lw.hc_ffn_norm;
            let mut p_ox = sc.hc_xn;
            let mut p_oq = sc.x_q8_8192;
            let mut params = [
                arg_ptr(&mut p_rh), arg_ptr(&mut p_bo), arg_ptr(&mut p_inj),
                arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut p_oq),
                arg_ptr(&mut d), arg_ptr(&mut eps),
            ];
            self.drv.launch_kernel(self.k.hc_combine_and_rmsnorm_q8_1, (cfg.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }

        // 4. Pre-FFN HC
        self.enqueue_hc_pre(lw.hc_ffn_down, lw.hc_ffn_up, true)?;

        // 5. MoE Router + Precision Cold-Tail Prune + Pointer Gather
        {
            let mut p_w = lw.router_w_bf16;
            let mut p_x = sc.cur;
            let mut p_o = sc.router_logits;
            let mut n_e: i32 = 256;
            let mut pr = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_e), arg_ptr(&mut d)];
            self.drv.launch_kernel(self.k.router_mv_bf16_f32, (32, 1, 1), (256, 1, 1), 0, s, &mut pr)?;

            let mut p_mask = lw.is_vram_u8;
            let mut p_ids = sc.topk_ids;
            let mut p_wts = sc.topk_weights;
            let mut p_dk = sc.d_k_active;
            let mut p_acc = sc.d_k_accum;
            let mut tk = cfg.top_k;
            let mut min_k: i32 = if cfg.top6_mass > 0.0 { cfg.top6_min_k } else { 1 };
            let mut tau_cum: f32 = if cfg.top6_mass > 0.0 { cfg.top6_mass } else { 1.0 };
            let mut vram_tail: i32 = 0;
            let mut keep1: i32 = 1;
            let mut vbonus: f32 = 0.0;
            let mut ctau = cfg.cold_prune_tau;
            let mut ke = cfg.keep_exact_top;
            let mut ptk = [
                arg_ptr(&mut p_o), arg_ptr(&mut p_mask), arg_ptr(&mut p_ids), arg_ptr(&mut p_wts),
                arg_ptr(&mut p_dk), arg_ptr(&mut p_acc), arg_ptr(&mut tk), arg_ptr(&mut min_k),
                arg_ptr(&mut tau_cum), arg_ptr(&mut vram_tail), arg_ptr(&mut keep1),
                arg_ptr(&mut vbonus), arg_ptr(&mut ctau), arg_ptr(&mut ke),
            ];
            self.drv.launch_kernel(self.k.moe_router_topk_vram_aware, (1, 1, 1), (256, 1, 1), 0, s, &mut ptk)?;

            if let Some(ref w2) = self.w2_cold {
                let wl = &w2.layers[il];
                let mut p_isw2 = wl.is_w2_u8;
                let mut p_ng = lw.gate_ptr_table;
                let mut p_nu = lw.up_ptr_table;
                let mut p_nd = lw.down_ptr_table;
                let mut p_wg = wl.w2_gate_ptr_table;
                let mut p_wu = wl.w2_up_ptr_table;
                let mut p_wd = wl.w2_down_ptr_table;
                let mut p_ong = w2.nat_ptrs_g;
                let mut p_onu = w2.nat_ptrs_u;
                let mut p_ond = w2.nat_ptrs_d;
                let mut p_ons = w2.nat_slot_map;
                let mut p_dnn = w2.d_n_nat;
                let mut p_owg = w2.w2_ptrs_g;
                let mut p_owu = w2.w2_ptrs_u;
                let mut p_owd = w2.w2_ptrs_d;
                let mut p_ows = w2.w2_slot_map;
                let mut p_dnw = w2.d_n_w2;
                let mut p_acc_w2 = w2.d_w2_hits_accum;
                let mut ps = [
                    arg_ptr(&mut p_ids), arg_ptr(&mut p_dk), arg_ptr(&mut p_isw2),
                    arg_ptr(&mut p_ng), arg_ptr(&mut p_nu), arg_ptr(&mut p_nd),
                    arg_ptr(&mut p_wg), arg_ptr(&mut p_wu), arg_ptr(&mut p_wd),
                    arg_ptr(&mut p_ong), arg_ptr(&mut p_onu), arg_ptr(&mut p_ond),
                    arg_ptr(&mut p_ons), arg_ptr(&mut p_dnn),
                    arg_ptr(&mut p_owg), arg_ptr(&mut p_owu), arg_ptr(&mut p_owd),
                    arg_ptr(&mut p_ows), arg_ptr(&mut p_dnw),
                    arg_ptr(&mut p_acc_w2), arg_ptr(&mut tk),
                ];
                self.drv.launch_kernel(w2.f_split, (1, 1, 1), (32, 1, 1), 0, s, &mut ps)?;
            } else {
                let mut p_gt = lw.gate_ptr_table;
                let mut p_ut = lw.up_ptr_table;
                let mut p_dt = lw.down_ptr_table;
                let mut p_og = sc.moe_ptrs_g;
                let mut p_ou = sc.moe_ptrs_u;
                let mut p_od = sc.moe_ptrs_d;
                let mut pg = [
                    arg_ptr(&mut p_gt), arg_ptr(&mut p_ut), arg_ptr(&mut p_dt),
                    arg_ptr(&mut p_ids), arg_ptr(&mut p_og), arg_ptr(&mut p_ou), arg_ptr(&mut p_od),
                    arg_ptr(&mut tk),
                ];
                self.drv.launch_kernel(self.k.gather_moe_ptrs_k8, (1, 1, 1), (32, 1, 1), 0, s, &mut pg)?;
            }
            self.sync_dbg(dbg, &format!("L{} router_gather", il))?;
        }

        // 6. Routed Experts: Fused Gate+Up+SwiGLU+Q8_1 + Batched Down (+ Wave 17 W2_G128 tier when `--w2-cold`)
        if let Some(ref w2) = self.w2_cold {
            // 6A. Native experts (d_n_nat)
            {
                let (f_fused, mut lut) = match lw.exp_gate_tid {
                    GGML_TYPE_IQ2_S => (self.k.moe_fused_iq2_s, self.iq2s_lut),
                    GGML_TYPE_IQ3_XXS => (self.k.moe_fused_iq3_xxs, self.iq3xxs_lut),
                    _ => (self.k.moe_fused_iq3_s, self.iq3s_lut),
                };
                let mut p_pg = w2.nat_ptrs_g;
                let mut p_pu = w2.nat_ptrs_u;
                let mut p_x = sc.x_q8_2048;
                let mut p_act = sc.moe_act_q8;
                let mut p_dk = w2.d_n_nat;
                let mut n_out = cfg.n_ff_exp;
                let mut params = [
                    arg_ptr(&mut p_pg), arg_ptr(&mut p_pu), arg_ptr(&mut p_x), arg_ptr(&mut p_act),
                    arg_ptr(&mut p_dk), arg_ptr(&mut lut), arg_ptr(&mut n_out), arg_ptr(&mut d),
                ];
                self.drv.launch_kernel(f_fused, ((n_out / 32) as u32, cfg.top_k as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let (f_down, opt_lut) = self.dp4a_func_and_lut(lw.exp_down_tid)?;
                let mut p_w: u64 = 0;
                let mut p_pt = w2.nat_ptrs_d;
                let mut p_eid: u64 = 0;
                let mut p_x = sc.moe_act_q8;
                let mut p_o = w2.nat_down;
                let mut mv = d;
                let mut kv = cfg.n_ff_exp;
                let mut tv: i32 = 1;
                let mut tk = cfg.top_k;
                let mut es: i64 = 0;
                let mut xs: i64 = (kv / 32) as i64;
                let mut xt: i64 = (tk * (kv / 32)) as i64;
                let mut ob: i32 = 1;
                let mut dk = w2.d_n_nat;
                let gx = ((mv as u32) + 3) / 4;
                if let Some(mut lut) = opt_lut {
                    let mut params = [
                        arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                        arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut lut),
                        arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                        arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                        arg_ptr(&mut dk),
                    ];
                    self.drv.launch_kernel(f_down, (gx, tk as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                } else {
                    let mut params = [
                        arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                        arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                        arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                        arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                        arg_ptr(&mut dk),
                    ];
                    self.drv.launch_kernel(f_down, (gx, tk as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                }
            }
            // 6B. W2_G128 experts (v2: 1-launch fused Gate+Up+SwiGLU+Q8_1 + 8-lane sub-warp Down!)
            {
                let mut p_wg = w2.w2_ptrs_g;
                let mut p_wu = w2.w2_ptrs_u;
                let mut p_wd = w2.w2_ptrs_d;
                let mut p_x = sc.x_q8_2048;
                let mut p_act_q8 = w2.w2_act_q8;
                let mut p_dout = w2.w2_down;
                let mut p_dk = w2.d_n_w2;
                let mut n_ff = cfg.n_ff_exp;
                let mut k_d = d;
                let mut x_ps1: i32 = 1;
                let mut gshift = w2.group_shift;
                let mut ob1: i32 = 1;
                let tk_u = cfg.top_k as u32;

                if let Some(f_fused) = w2.f_w2_fused {
                    // Wave 17 v2: 1-launch fused Gate+Up+SwiGLU+Q8_1 (-120 launches/tok across 40L!)
                    let mut pf = [
                        arg_ptr(&mut p_wg), arg_ptr(&mut p_wu), arg_ptr(&mut p_x), arg_ptr(&mut p_act_q8),
                        arg_ptr(&mut p_dk), arg_ptr(&mut n_ff), arg_ptr(&mut k_d), arg_ptr(&mut gshift),
                    ];
                    self.drv.launch_kernel(f_fused, (((n_ff as u32) + 31) / 32, tk_u, 1), (256, 1, 1), 0, s, &mut pf)?;
                    // Wave 17 v2 Down: 8-lane sub-warp fast path for K=512 (16 rows/CTA!)
                    let rows_per_cta: u32 = if n_ff == 512 { 16 } else { 4 };
                    let gx_dn = ((k_d as u32) + rows_per_cta - 1) / rows_per_cta;
                    let mut pd = [
                        arg_ptr(&mut p_wd), arg_ptr(&mut p_act_q8), arg_ptr(&mut p_dout), arg_ptr(&mut p_dk),
                        arg_ptr(&mut k_d), arg_ptr(&mut n_ff), arg_ptr(&mut x_ps1), arg_ptr(&mut gshift), arg_ptr(&mut ob1),
                    ];
                    self.drv.launch_kernel(w2.f_w2_gemv, (gx_dn, tk_u, 1), (128, 1, 1), 0, s, &mut pd)?;
                } else {
                    let mut p_gout = w2.w2_gate;
                    let mut p_uout = w2.w2_up;
                    let mut p_act = w2.w2_act;
                    let mut x_ps0: i32 = 0;
                    let gx_gu = ((n_ff as u32) + 3) / 4;
                    let mut pg = [
                        arg_ptr(&mut p_wg), arg_ptr(&mut p_x), arg_ptr(&mut p_gout), arg_ptr(&mut p_dk),
                        arg_ptr(&mut n_ff), arg_ptr(&mut k_d), arg_ptr(&mut x_ps0), arg_ptr(&mut gshift), arg_ptr(&mut ob1),
                    ];
                    self.drv.launch_kernel(w2.f_w2_gemv, (gx_gu, tk_u, 1), (128, 1, 1), 0, s, &mut pg)?;
                    let mut pu = [
                        arg_ptr(&mut p_wu), arg_ptr(&mut p_x), arg_ptr(&mut p_uout), arg_ptr(&mut p_dk),
                        arg_ptr(&mut n_ff), arg_ptr(&mut k_d), arg_ptr(&mut x_ps0), arg_ptr(&mut gshift), arg_ptr(&mut ob1),
                    ];
                    self.drv.launch_kernel(w2.f_w2_gemv, (gx_gu, tk_u, 1), (128, 1, 1), 0, s, &mut pu)?;

                    let mut numel = cfg.top_k * cfg.n_ff_exp;
                    let mut psw = [arg_ptr(&mut p_gout), arg_ptr(&mut p_uout), arg_ptr(&mut p_act), arg_ptr(&mut numel)];
                    self.drv.launch_kernel(w2.f_swiglu, (((numel as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut psw)?;

                    let mut nb = numel / 32;
                    let mut is_bf16: i32 = 1;
                    let mut pq = [arg_ptr(&mut p_act), arg_ptr(&mut p_act_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                    self.drv.launch_kernel(self.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut pq)?;

                    let gx_dn = ((k_d as u32) + 3) / 4;
                    let mut pd = [
                        arg_ptr(&mut p_wd), arg_ptr(&mut p_act_q8), arg_ptr(&mut p_dout), arg_ptr(&mut p_dk),
                        arg_ptr(&mut k_d), arg_ptr(&mut n_ff), arg_ptr(&mut x_ps1), arg_ptr(&mut gshift), arg_ptr(&mut ob1),
                    ];
                    self.drv.launch_kernel(w2.f_w2_gemv, (gx_dn, tk_u, 1), (128, 1, 1), 0, s, &mut pd)?;
                }
            }
            // 6C. Scatter-merge nat_down + w2_down -> sc.moe_down
            {
                let mut p_nd = w2.nat_down;
                let mut p_ns = w2.nat_slot_map;
                let mut p_nn = w2.d_n_nat;
                let mut p_wd = w2.w2_down;
                let mut p_ws = w2.w2_slot_map;
                let mut p_nw = w2.d_n_w2;
                let mut p_md = sc.moe_down;
                let mut n_u4 = (d * 2) / 16;
                let mut pm = [
                    arg_ptr(&mut p_nd), arg_ptr(&mut p_ns), arg_ptr(&mut p_nn),
                    arg_ptr(&mut p_wd), arg_ptr(&mut p_ws), arg_ptr(&mut p_nw),
                    arg_ptr(&mut p_md), arg_ptr(&mut n_u4),
                ];
                self.drv.launch_kernel(w2.f_merge, (((n_u4 as u32) + 31) / 32, cfg.top_k as u32, 1), (32, 1, 1), 0, s, &mut pm)?;
            }
            self.sync_dbg(dbg, &format!("L{} w2_moe_merge", il))?;
        } else {
            {
                let (f_fused, mut lut) = match lw.exp_gate_tid {
                    GGML_TYPE_IQ2_S => (self.k.moe_fused_iq2_s, self.iq2s_lut),
                    GGML_TYPE_IQ3_XXS => (self.k.moe_fused_iq3_xxs, self.iq3xxs_lut),
                    _ => (self.k.moe_fused_iq3_s, self.iq3s_lut),
                };
                let mut p_pg = sc.moe_ptrs_g;
                let mut p_pu = sc.moe_ptrs_u;
                let mut p_x = sc.x_q8_2048;
                let mut p_act = sc.moe_act_q8;
                let mut p_dk = sc.d_k_active;
                let mut n_out = cfg.n_ff_exp;
                let mut params = [
                    arg_ptr(&mut p_pg), arg_ptr(&mut p_pu), arg_ptr(&mut p_x), arg_ptr(&mut p_act),
                    arg_ptr(&mut p_dk), arg_ptr(&mut lut), arg_ptr(&mut n_out), arg_ptr(&mut d),
                ];
                self.drv.launch_kernel(f_fused, ((n_out / 32) as u32, cfg.top_k as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let (f_down, opt_lut) = self.dp4a_func_and_lut(lw.exp_down_tid)?;
                let mut p_w: u64 = 0;
                let mut p_pt = sc.moe_ptrs_d;
                let mut p_eid: u64 = 0;
                let mut p_x = sc.moe_act_q8;
                let mut p_o = sc.moe_down;
                let mut mv = d;
                let mut kv = cfg.n_ff_exp;
                let mut tv: i32 = 1;
                let mut tk = cfg.top_k;
                let mut es: i64 = 0;
                let mut xs: i64 = (kv / 32) as i64;
                let mut xt: i64 = (tk * (kv / 32)) as i64;
                let mut ob: i32 = 1;
                let mut dk = sc.d_k_active;
                let gx = ((mv as u32) + 3) / 4;
                if let Some(mut lut) = opt_lut {
                    let mut params = [
                        arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                        arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut lut),
                        arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                        arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                        arg_ptr(&mut dk),
                    ];
                    self.drv.launch_kernel(f_down, (gx, tk as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                } else {
                    let mut params = [
                        arg_ptr(&mut p_w), arg_ptr(&mut p_pt), arg_ptr(&mut p_eid),
                        arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                        arg_ptr(&mut mv), arg_ptr(&mut kv), arg_ptr(&mut tv), arg_ptr(&mut tk),
                        arg_ptr(&mut es), arg_ptr(&mut xs), arg_ptr(&mut xt), arg_ptr(&mut ob),
                        arg_ptr(&mut dk),
                    ];
                    self.drv.launch_kernel(f_down, (gx, tk as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                }
            }
        }

        // 7. Native Q5_K Dual Shared Expert + Down + 1-Launch Fused MoE Reduce & HC Combine!
        {
            let mut p_g = lw.sh_gate_exp.ptr;
            let mut p_u = lw.sh_up_exp.ptr;
            let mut p_x = sc.x_q8_2048;
            let mut p_o = sc.x_q8_512;
            let mut p_bf: u64 = 0;
            let mut n_out = cfg.n_ff_shexp;
            let mut params = [
                arg_ptr(&mut p_g), arg_ptr(&mut p_u), arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                arg_ptr(&mut p_bf), arg_ptr(&mut n_out), arg_ptr(&mut d),
            ];
            self.drv.launch_kernel(self.k.shexp_q5k_dual_gate_up_swiglu_q8_1, ((n_out / 32) as u32, 1, 1), (1024, 1, 1), 0, s, &mut params)?;
        }
        self.launch_dp4a_gemv(lw.sh_down_exp, sc.x_q8_512, sc.sh_down, d, cfg.n_ff_shexp, 1)?;
        {
            let (mut nw, mut ox, mut oq) = if il == 0 {
                (0u64, 0u64, 0u64)
            } else if il + 1 < cfg.n_layers {
                (self.layers[il + 1].hc_attn_norm, sc.hc_xn, sc.x_q8_8192)
            } else {
                (self.output_hc_norm, sc.hc_xn, sc.x_q8_8192)
            };
            let mut p_md = sc.moe_down;
            let mut p_tw = sc.topk_weights;
            let mut p_sd = sc.sh_down;
            let mut p_sg = lw.sh_gate_w;
            let mut p_cur = sc.cur;
            let mut p_rh = sc.res_hc;
            let mut p_inj = sc.hc_inject;
            let mut p_dk = sc.d_k_active;
            let mut tk = cfg.top_k;
            let mut params = [
                arg_ptr(&mut p_md), arg_ptr(&mut p_tw), arg_ptr(&mut p_sd), arg_ptr(&mut p_sg),
                arg_ptr(&mut p_cur), arg_ptr(&mut p_rh), arg_ptr(&mut p_inj),
                arg_ptr(&mut nw), arg_ptr(&mut ox), arg_ptr(&mut oq), arg_ptr(&mut p_dk),
                arg_ptr(&mut tk), arg_ptr(&mut d), arg_ptr(&mut eps),
            ];
            self.drv.launch_kernel(self.k.moe_reduce_and_hc_combine_rmsnorm_q8_1, (cfg.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            self.sync_dbg(dbg, &format!("L{} moe_reduce_hc", il))?;
        }
        Ok(())
    }

    pub fn capture_graphs(&mut self) -> Result<(), String> {
        if self.g_l0.is_some() && self.g_l1_to_39.is_some() {
            return Ok(());
        }
        let s = self.stream;

        let run_l0 = |this: &Self, dbg: bool| -> Result<(), String> {
            let mut d = this.config.n_embd;
            let mut eps = this.config.eps;
            let mut p_rh = this.sc.res_hc;
            let mut p_nw = this.layers[0].hc_attn_norm;
            let mut p_ox = this.sc.hc_xn;
            let mut p1 = [arg_ptr(&mut p_rh), arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut d), arg_ptr(&mut eps)];
            this.drv.launch_kernel(this.k.hc_rms_norm, (this.config.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
            let mut p_q8 = this.sc.x_q8_8192;
            let mut nb: i32 = 8192 / 32;
            let mut is_bf16: i32 = 1;
            let mut p2 = [arg_ptr(&mut p_ox), arg_ptr(&mut p_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            this.drv.launch_kernel(this.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p2)?;
            this.sync_dbg(dbg, "L0 rmsnorm_q8_1")?;
            this.enqueue_layer(0, dbg)
        };

        let run_l1_39 = |this: &Self, dbg: bool| -> Result<(), String> {
            let mut d = this.config.n_embd;
            let mut eps = this.config.eps;
            if let Some(ref ple) = this.ple1 {
                let mut p_emb = this.sc.ple_emb_gpu;
                let mut p_pk = ple.ple_key.ptr;
                let mut p_pv = ple.ple_value.ptr;
                let mut p_ko = this.sc.ple_key;
                let mut p_vo = this.sc.ple_val;
                let mut m8: i32 = 8192;
                let mut m2: i32 = 2048;
                let mut p1 = [arg_ptr(&mut p_pk), arg_ptr(&mut p_emb), arg_ptr(&mut p_ko), arg_ptr(&mut m8), arg_ptr(&mut d)];
                this.drv.launch_kernel(this.k.gemv_f32_bf16_small, (1024, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                let mut p2 = [arg_ptr(&mut p_pv), arg_ptr(&mut p_emb), arg_ptr(&mut p_vo), arg_ptr(&mut m2), arg_ptr(&mut d)];
                this.drv.launch_kernel(this.k.gemv_f32_bf16_small, (256, 1, 1), (256, 1, 1), 0, s, &mut p2)?;

                let mut p_h = this.sc.res_hc;
                let mut p_nk = ple.norm_key;
                let mut p_nq = ple.norm_query;
                let mut p_nc = ple.norm_conv;
                let mut p_gb = ple.gated_buf;
                let mut p_nb = ple.normed_buf;
                let mut p3 = [
                    arg_ptr(&mut p_h), arg_ptr(&mut p_ko), arg_ptr(&mut p_vo),
                    arg_ptr(&mut p_nk), arg_ptr(&mut p_nq), arg_ptr(&mut p_nc),
                    arg_ptr(&mut p_gb), arg_ptr(&mut p_nb), arg_ptr(&mut d), arg_ptr(&mut eps),
                ];
                this.drv.launch_kernel(this.k.ple_gate_norm, (this.config.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut p3)?;

                let mut p_cs = ple.conv_state;
                let mut p_cw = ple.conv_w;
                let mut hc_dim: i32 = 8192;
                let mut kern = this.config.ple_kern;
                let mut dil = this.config.ple_ngram;
                let mut p4 = [
                    arg_ptr(&mut p_h), arg_ptr(&mut p_gb), arg_ptr(&mut p_nb),
                    arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                    arg_ptr(&mut hc_dim), arg_ptr(&mut kern), arg_ptr(&mut dil),
                ];
                this.drv.launch_kernel(this.k.ple_dilated_conv_silu_add, (32, 1, 1), (256, 1, 1), 0, s, &mut p4)?;
            }

            // Layer 1 Pre-Attn RMSNorm + Q8_1
            {
                let mut p_rh = this.sc.res_hc;
                let mut p_nw = this.layers[1].hc_attn_norm;
                let mut p_ox = this.sc.hc_xn;
                let mut p1 = [arg_ptr(&mut p_rh), arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut d), arg_ptr(&mut eps)];
                this.drv.launch_kernel(this.k.hc_rms_norm, (this.config.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                let mut p_q8 = this.sc.x_q8_8192;
                let mut nb: i32 = 8192 / 32;
                let mut is_bf16: i32 = 1;
                let mut p2 = [arg_ptr(&mut p_ox), arg_ptr(&mut p_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                this.drv.launch_kernel(this.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p2)?;
                this.sync_dbg(dbg, "L1 ple_and_rmsnorm")?;
            }

            for il in 1..this.config.n_layers {
                this.enqueue_layer(il, dbg)?;
            }

            // Advance d_pos + Final Output HC + Full Q5_K LM Head + Argmax
            {
                let mut p_pos = this.sc.d_pos;
                let mut pa = [arg_ptr(&mut p_pos)];
                this.drv.launch_kernel(this.k.advance_d_pos, (1, 1, 1), (1, 1, 1), 0, s, &mut pa)?;
            }
            this.enqueue_hc_pre(this.output_hc_down, this.output_hc_up, false)?;
            if let Some(ref c2f) = this.c2f {
                let mut p_v64 = c2f.v_64;
                let mut p_x = this.sc.cur;
                let mut p_z = c2f.z_buf;
                let mut p_q8 = c2f.x_q8_buf;
                let mut rank = c2f.rank;
                let mut x_is_bf16: i32 = 1;
                let g_proj = (rank.max(d / 32)) as u32;
                let mut p1 = [
                    arg_ptr(&mut p_v64), arg_ptr(&mut p_x), arg_ptr(&mut p_z), arg_ptr(&mut p_q8),
                    arg_ptr(&mut rank), arg_ptr(&mut d), arg_ptr(&mut x_is_bf16),
                ];
                this.drv.launch_kernel(c2f.f_proj, (g_proj, 1, 1), (128, 1, 1), 0, s, &mut p1)?;

                let mut p_uq = c2f.u_qweight;
                let mut p_us = c2f.u_scales;
                let mut p_uz = c2f.u_zeros;
                let mut p_perm = c2f.perm_ids;
                let mut p_cand = c2f.cand_ids;
                let mut v = this.config.vocab_size;
                let mut p2 = [
                    arg_ptr(&mut p_uq), arg_ptr(&mut p_us), arg_ptr(&mut p_uz), arg_ptr(&mut p_perm),
                    arg_ptr(&mut p_z), arg_ptr(&mut p_cand), arg_ptr(&mut v), arg_ptr(&mut rank),
                ];
                this.drv.launch_kernel(c2f.f_stage1, (256, 1, 1), (256, 1, 1), 0, s, &mut p2)?;

                let mut p_wlm = this.lm_head.ptr;
                let mut p_hot_vram = c2f.hot_rows_vram;
                let mut p_hot_ids = c2f.hot_ids;
                let mut p_s2_ids = c2f.stage2_tok_ids;
                let mut p_s2_log = c2f.stage2_logits;
                let mut n_cand = c2f.n_cand;
                let mut n_hot = c2f.n_hot;
                let g_s2 = (((c2f.n_total as u32) + 3) / 4) as u32;
                let mut p3 = [
                    arg_ptr(&mut p_wlm), arg_ptr(&mut p_hot_vram), arg_ptr(&mut p_q8),
                    arg_ptr(&mut p_cand), arg_ptr(&mut p_hot_ids),
                    arg_ptr(&mut p_s2_ids), arg_ptr(&mut p_s2_log),
                    arg_ptr(&mut d), arg_ptr(&mut n_cand), arg_ptr(&mut n_hot),
                ];
                this.drv.launch_kernel(c2f.f_stage2_pinned, (g_s2, 1, 1), (128, 1, 1), 0, s, &mut p3)?;

                let mut p_top1_id = this.sc.argmax_out;
                let mut p_top1_val = c2f.top1_val;
                let mut n_total = c2f.n_total;
                let mut p4 = [
                    arg_ptr(&mut p_s2_ids), arg_ptr(&mut p_s2_log),
                    arg_ptr(&mut p_top1_id), arg_ptr(&mut p_top1_val), arg_ptr(&mut n_total),
                ];
                this.drv.launch_kernel(c2f.f_argmax, (1, 1, 1), (256, 1, 1), 0, s, &mut p4)?;
            } else {
                this.launch_dp4a_gemv(this.lm_head, this.sc.x_q8_2048, this.sc.logits, this.config.vocab_size, d, 0)?;
                {
                    let mut p_log = this.sc.logits;
                    let mut p_bv = this.sc.argmax_vals;
                    let mut p_bi = this.sc.argmax_idxs;
                    let mut v = this.config.vocab_size;
                    let mut p1 = [arg_ptr(&mut p_log), arg_ptr(&mut p_bv), arg_ptr(&mut p_bi), arg_ptr(&mut v)];
                    this.drv.launch_kernel(this.k.argmax_f32_i32_stage1, (128, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                    let mut p_out = this.sc.argmax_out;
                    let mut nb: i32 = 128;
                    let mut p2 = [arg_ptr(&mut p_bv), arg_ptr(&mut p_bi), arg_ptr(&mut p_out), arg_ptr(&mut nb)];
                    this.drv.launch_kernel(this.k.argmax_f32_i32_stage2, (1, 1, 1), (128, 1, 1), 0, s, &mut p2)?;
                }
            }
            this.sync_dbg(dbg, "final_lm_head_argmax")?;
            Ok(())
        };

        // Warmup
        self.reset_state()?;
        for wi in 0..2 {
            let dbg = self.debug_sync && wi == 0;
            self.drv.memset_d8(self.sc.d_pos, 0, 4)?;
            run_l0(self, dbg)?;
            run_l1_39(self, dbg)?;
            self.drv.stream_synchronize(s)?;
        }

        // Capture Graph 0 (Layer 0)
        self.reset_state()?;
        self.drv.stream_begin_capture(s, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        run_l0(self, false)?;
        let g0 = self.drv.stream_end_capture(s)?;
        let e0 = self.drv.graph_instantiate(g0)?;

        // Capture Graph 1 (Layers 1..39 + LM Head)
        self.drv.stream_begin_capture(s, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        run_l1_39(self, false)?;
        let g1 = self.drv.stream_end_capture(s)?;
        let e1 = self.drv.graph_instantiate(g1)?;

        // Capture single fused 1-token CUDAGraph (L0 + L1..39 + LM Head = ~800 nodes, fits cleanly in 1 WDDM buffer!)
        self.reset_state()?;
        self.drv.stream_begin_capture(s, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        run_l0(self, false)?;
        run_l1_39(self, false)?;
        let gs = self.drv.stream_end_capture(s)?;
        let es = self.drv.graph_instantiate(gs)?;

        self.drv.stream_synchronize(s)?;
        self.reset_state()?;
        self.g_l0 = Some((g0, e0));
        self.g_l1_to_39 = Some((g1, e1));
        self.g_step = Some((gs, es));
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), String> {
        self.drv.memset_d8(self.sc.d_pos, 0, 4)?;
        self.drv.memset_d8(self.sc.d_k_accum, 0, 4)?;
        self.drv.memset_d8(self.sc.ple_emb_gpu, 0, (self.config.n_embd as usize) * 2)?;
        for gs in &self.gdn_states {
            self.drv.memset_d8(gs.conv_state, 0, 3 * 8192 * 4)?;
            self.drv.memset_d8(gs.state_s, 0, 32 * 128 * 128 * 2)?;
        }
        if let Some(ref ple) = self.ple1 {
            self.drv.memset_d8(
                ple.conv_state,
                0,
                (self.config.ple_kern as usize - 1) * (self.config.ple_ngram as usize) * 8192 * 4,
            )?;
        }
        self.cur_pos = 0;
        Ok(())
    }

    pub fn seed_qsa_context(&mut self, target_ctx: usize) -> Result<(), String> {
        let ctx_eff = target_ctx.min(self.config.max_ctx.saturating_sub(128));
        self.reset_state()?;
        if ctx_eff == 0 {
            return Ok(());
        }
        let n_blocks = (ctx_eff + 3) / 4;
        let n_super = (n_blocks + 3) / 4;
        let s = self.stream;
        for qs in &self.qsa_states {
            let mut p_ki = qs.k_int4;
            let mut p_vi = qs.v_int4;
            let mut p_ks = qs.k_scale_f16;
            let mut p_vs = qs.v_scale_f16;
            let mut p_kp = qs.k_pool_int8;
            let mut p_kps = qs.k_pool_scale;
            let mut p_ku = qs.k_super_int8;
            let mut p_kus = qs.k_super_scale;
            let mut nc = ctx_eff as i32;
            let mut nb = n_blocks as i32;
            let mut ns = n_super as i32;
            let mut params = [
                arg_ptr(&mut p_ki), arg_ptr(&mut p_vi), arg_ptr(&mut p_ks), arg_ptr(&mut p_vs),
                arg_ptr(&mut p_kp), arg_ptr(&mut p_kps), arg_ptr(&mut p_ku), arg_ptr(&mut p_kus),
                arg_ptr(&mut nc), arg_ptr(&mut nb), arg_ptr(&mut ns),
            ];
            self.drv.launch_kernel(self.k.seed_qsa_128k, (((ctx_eff as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        let pos_b = (ctx_eff as i32).to_le_bytes();
        self.drv.memcpy_htod(self.sc.d_pos, &pos_b)?;
        self.drv.stream_synchronize(s)?;
        self.cur_pos = ctx_eff;
        Ok(())
    }

    fn upload_token_embed(&mut self, token_id: i32) -> Result<(), String> {
        let row_bytes = (self.config.n_embd as usize) * 2;
        let hc = self.config.hc as usize;
        let stage = unsafe { std::slice::from_raw_parts_mut(self.emb_stage_host as *mut u8, row_bytes * hc) };
        if let Some(ref mut f) = self.emb_file {
            let off = (token_id.max(0) as u64) * (row_bytes as u64);
            let _ = f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut stage[..row_bytes]));
        } else {
            stage[..row_bytes].fill(0);
        }
        for c in 1..hc {
            stage.copy_within(0..row_bytes, c * row_bytes);
        }
        self.drv.memcpy_dtod_async(self.sc.res_hc, self.emb_stage_dptr, row_bytes * hc, self.stream)
    }

    pub fn bench_decode_steps(&mut self, start_tok: i32, n_steps: usize) -> Result<(Vec<i32>, Qwen4Stats), String> {
        self.capture_graphs()?;
        let e_step = self.g_step.as_ref().unwrap().1;
        self.drv.memset_d8(self.sc.d_k_accum, 0, 4)?;

        let ev0 = self.drv.event_create()?;
        let ev1 = self.drv.event_create()?;
        self.drv.stream_synchronize(self.stream)?;
        let t_wall0 = Instant::now();
        self.drv.event_record(ev0, self.stream)?;

        let mut tok = start_tok;
        let mut out = Vec::with_capacity(n_steps);
        let mut host_sub_ns = 0u128;
        let mut id_bytes = [0u8; 4];

        for _ in 0..n_steps {
            self.upload_token_embed(tok)?;
            let ts = Instant::now();
            self.drv.graph_launch(e_step, self.stream)?;
            host_sub_ns += ts.elapsed().as_nanos();
            self.drv.memcpy_dtoh_async(&mut id_bytes, self.sc.argmax_out, self.stream)?;
            self.drv.stream_synchronize(self.stream)?;
            tok = i32::from_le_bytes(id_bytes);
            out.push(tok);
            self.cur_pos += 1;
        }

        self.drv.event_record(ev1, self.stream)?;
        self.drv.event_synchronize(ev1)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev0, ev1)? as f64;
        self.drv.event_destroy(ev0)?;
        self.drv.event_destroy(ev1)?;

        let mut k_acc_b = [0u8; 4];
        self.drv.memcpy_dtoh(&mut k_acc_b, self.sc.d_k_accum)?;
        let k_acc = i32::from_le_bytes(k_acc_b) as f64;
        let k_avg = k_acc / ((n_steps.max(1) * self.config.n_layers) as f64);

        Ok((
            out,
            Qwen4Stats {
                tokens: n_steps,
                gpu_ms,
                wall_ms,
                tok_s_gpu: (n_steps as f64) / (gpu_ms / 1000.0).max(1e-9),
                tok_s_wall: (n_steps as f64) / (wall_ms / 1000.0).max(1e-9),
                k_avg,
                vram_experts_per_layer: self.vram_experts_per_layer,
                host_us_per_token: (host_sub_ns as f64 / 1000.0) / (n_steps.max(1) as f64),
            },
        ))
    }
}

impl Drop for Qwen4RustEngine {
    fn drop(&mut self) {
        let _ = self.drv.stream_synchronize(self.stream);
        if let Some((g, e)) = self.g_l0.take() {
            let _ = self.drv.graph_exec_destroy(e);
            let _ = self.drv.graph_destroy(g);
        }
        if let Some((g, e)) = self.g_l1_to_39.take() {
            let _ = self.drv.graph_exec_destroy(e);
            let _ = self.drv.graph_destroy(g);
        }
        if let Some((g, e)) = self.g_step.take() {
            let _ = self.drv.graph_exec_destroy(e);
            let _ = self.drv.graph_destroy(g);
        }
        for &p in &self.sc.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &p in &self.vram_exps_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &hp in &self.pinned_exps_host {
            let _ = self.drv.mem_free_host(hp);
        }
        let _ = self.drv.mem_free(self.backbone_base);
        for &m in &self.mods {
            let _ = self.drv.module_unload(m);
        }
        let _ = self.drv.stream_destroy(self.stream);
        let _ = self.drv.ctx_destroy(self.ctx);
    }
}
