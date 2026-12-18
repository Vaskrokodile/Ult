//! Pure Native Rust `Nanbeige4.3-3B` Wave 6C `DFlash2` (`Block-8 Parallel Diffusion + M=8 INT8 Tensor Core Verify`)
//! Runtime @ `128K` Context!
//!
//! Zero Python, zero PyTorch, zero cuBLAS, zero external crates — direct `nvcuda.dll` CUDA Driver API!
//! Captures the ENTIRE speculative cycle (`Draft Block-8 -> Verify M=8 -> CtxAppend M=8 -> AcceptDecide -> CommitCtxKV`)
//! into ONE SINGLE `CUDAGraph` (`graph_cycle_m8`) — `< 5 us` host overhead per cycle!

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::Instant;

use crate::cuda_driver::{
    CUcontext, CUdeviceptr, CUfunction, CUgraph, CUgraphExec, CUmodule, CUstream, CudaDriver,
    CU_STREAM_CAPTURE_MODE_RELAXED, CU_STREAM_NON_BLOCKING,
};

const Q8_1_BLOCK_BYTES: usize = 36;
const BLOCK_SIZE: usize = 8;
const N_TARGET_FEATS: usize = 5;
const VERIFY_N_SPLITS: i32 = 8;
const PREFILL_N_SPLITS: i32 = 16;

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub num_layers: usize,
    pub num_loops: usize,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub n_head_q: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub max_ctx: usize,
    pub max_draft_ctx: usize,
    pub eps: f32,
    pub quest_top_p: i32,
    pub quest_sink_pages: i32,
    pub quest_local_pages: i32,
    pub df_num_layers: usize,
    pub mask_token_id: i32,
    pub eos_token_id: i32,
    pub selector_rank: i32,
    pub selector_top_k: i32,
    pub sc_is_f16: i32,
    pub n_q3_mlp: i32,
    pub use_dflash2_superfuse: i32,
    pub drafter_vocab_limit: i32,
    pub drafter_shortlist_hi_off: i32,
    pub drafter_shortlist_hi_len: i32,
    pub quest_stride: usize,
    pub target_layer_ids: [usize; N_TARGET_FEATS],
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            num_layers: 22,
            num_loops: 2,
            hidden_size: 3072,
            intermediate_size: 10752,
            n_head_q: 48,
            n_head_kv: 8,
            head_dim: 128,
            vocab_size: 166144,
            max_ctx: 131072,
            max_draft_ctx: 1024,
            eps: 1e-5,
            quest_top_p: 32,
            quest_sink_pages: 2,
            quest_local_pages: 6,
            df_num_layers: 5,
            mask_token_id: 166143,
            eos_token_id: 166101,
            selector_rank: 256,
            selector_top_k: 16,
            sc_is_f16: 1,
            n_q3_mlp: 0,
            use_dflash2_superfuse: 0,
            drafter_vocab_limit: 0,
            drafter_shortlist_hi_off: 0,
            drafter_shortlist_hi_len: 0,
            quest_stride: 1,
            target_layer_ids: [1, 10, 22, 32, 40],
        }
    }
}

impl DFlash2Config {
    #[inline]
    pub fn q_dim(&self) -> i32 {
        self.n_head_q * self.head_dim
    }
    #[inline]
    pub fn kv_dim(&self) -> i32 {
        self.n_head_kv * self.head_dim
    }
    #[inline]
    pub fn num_kv_layers(&self) -> usize {
        self.num_layers * self.num_loops
    }
    #[inline]
    pub fn max_pages(&self) -> usize {
        (self.max_ctx + 31) / 32
    }
    #[inline]
    pub fn max_sel_pages(&self) -> usize {
        (self.quest_top_p + self.quest_sink_pages + self.quest_local_pages) as usize
    }
}

struct DfKernels {
    // base (nanbeige_kernels.ptx)
    embed_q4_1_lookup: CUfunction,
    q4_1_fused_qkv_t1: CUfunction,
    q4_1_gemv_add_res_t1: CUfunction,
    q4_1_fused_gate_up_swiglu_q8_1_t1: CUfunction,
    q4_1_gemv_t1: CUfunction,
    gqa6_int4_sparse_attn_split: CUfunction,
    rmsnorm_bf16_nb: CUfunction,
    quantize_x_q8_1_nb: CUfunction,
    advance_d_pos_nb: CUfunction,
    build_quest_pages_from_k_int4: CUfunction,
    // wave4 (nanbeige_wave4_kernels.ptx)
    rmsnorm_q8_1_vec4: CUfunction,
    q3_1_g64_fused_qkv_t1: CUfunction,
    q3_1_g64_gemv_add_res_t1: CUfunction,
    q3_1_g64_fused_gate_up_swiglu_q8_1_t1: CUfunction,
    q3_1_g64_gemv_t1_s16: CUfunction,
    rope_kv_int4_write_quest_quant_q_dpos: CUfunction,
    quest_page_score_fast: CUfunction,
    quest_page_merge_fast: CUfunction,
    gqa6_int4_combine_q8_1: CUfunction,
    // m8 (nanbeige_m8_kernels.ptx — sm_86 cp.async INT8 Tensor Core!)
    q4_1_gemv_tc_t8: CUfunction,
    q4_1_gemv_add_res_tc_t8: CUfunction,
    q4_1_fused_qkv_tc_t8: CUfunction,
    q4_1_fused_gate_up_swiglu_q8_1_tc_t8: CUfunction,
    q3_1_g64_gemv_tc_t8: CUfunction,
    q3_1_g64_gemv_add_res_tc_t8: CUfunction,
    q3_1_g64_fused_qkv_tc_t8: CUfunction,
    q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8: CUfunction,
    rope_kv_int4_write_t8_parallel: CUfunction,
    quest_update_t8_chronological: CUfunction,
    gqa6_quant_q_i8_m8: CUfunction,
    gqa6_int4_verify_m8_split_v2: CUfunction,
    gqa6_int4_verify_m8_combine_q8_1: CUfunction,
    dflash2_noncausal_gqa6_attn_dctx: CUfunction,
    dflash2_candidate_select_greedy: CUfunction,
    topk16_bf16_stage1: CUfunction,
    topk16_bf16_stage2: CUfunction,
    dflash2_grouped_conv_q8: CUfunction,
    dflash2_grouped_conv_add_res: CUfunction,
    quest_update_accepted_all_layers: Option<CUfunction>,
    // fused_cycle (nanbeige_fused_cycle.ptx)
    embed_q4_1_lookup_t8: CUfunction,
    fused_dflash2_qknorm_rope_dpos_t8: CUfunction,
    fused_dflash2_knorm_rope_ctx_dpos_t8: CUfunction,
    dflash2_accept_decide: CUfunction,
    dflash2_commit_ctx_kv: CUfunction,
    // lm_argmax_t8 (nanbeige_lm_argmax_t8.ptx)
    q4_1_lm_argmax_stage1: CUfunction,
    q3_1_g64_lm_argmax_stage1: CUfunction,
    lm_argmax_stage2: CUfunction,
    // attn_tc_m8 (nanbeige_attn_tc_m8.ptx — Wave 7B 4.69x INT8 Tensor Core M=8 Attention!)
    gqa6_int4_verify_m8_tc_split: Option<CUfunction>,
    gqa6_int4_verify_m8_tc_combine_q8_1: Option<CUfunction>,
    // superfuse (nanbeige_dflash2_superfuse.ptx — opt-in via --superfuse)
    sf_rmsnorm_bf16_b8: Option<CUfunction>,
    sf_bf16_convproj_tc: Option<CUfunction>,
    sf_grouped_conv_q8: Option<CUfunction>,
    // turbo_down_qkv (nanbeige_m8_turbo.ptx — +4.25 ms/cyc high-occupancy 32-row/CTA Q4_1/Q3_1 QKV + O_proj+Res+RMSNorm + Down+Res!)
    turbo_q4_fused_qkv: Option<CUfunction>,
    turbo_q3_fused_qkv: Option<CUfunction>,
    turbo_q4_down_o_res: Option<CUfunction>,
    turbo_q3_down_res: Option<CUfunction>,
    turbo_rmsnorm_from_ss: Option<CUfunction>,
    // Optional nanbeige_dflash2_turbo_t8.ptx (1.30x DFlash2 O_proj turbo!)
    df_turbo_o_proj: Option<CUfunction>,
    // Optional nanbeige_shortlist_topk16_t7.ptx (2.39x fused 2-slice Top-16 Shortlist, zero BF16 logit writes!)
    shortlist_topk16_s1: Option<CUfunction>,
    shortlist_topk16_s2: Option<CUfunction>,
    // aux (nanbeige_dflash2_aux.ptx)
    bf16_gemm_t8_split2: CUfunction,
    bf16_gemm_t7_f32: CUfunction,
    scatter_target_feat_t8: CUfunction,
    argmax_bf16_i32_stage1: CUfunction,
    argmax_bf16_i32_stage2: CUfunction,
    merge_2slice_topk16: Option<CUfunction>,
    fill_u16_pattern: CUfunction,
    seed_kv_i4_layer0: CUfunction,
}

impl DfKernels {
    fn load(
        drv: &CudaDriver,
        m_base: CUmodule,
        m_w4: CUmodule,
        m_m8: CUmodule,
        m_fc: CUmodule,
        m_lm: CUmodule,
        m_attn_tc: Option<CUmodule>,
        m_superfuse: Option<CUmodule>,
        m_turbo: Option<CUmodule>,
        m_df_turbo: Option<CUmodule>,
        m_shortlist: Option<CUmodule>,
        m_aux: CUmodule,
    ) -> Result<Self, String> {
        Ok(Self {
            embed_q4_1_lookup: drv.module_get_function(m_base, "embed_q4_1_lookup_kernel")?,
            q4_1_fused_qkv_t1: drv.module_get_function(m_base, "q4_1_fused_qkv_t1_kernel")?,
            q4_1_gemv_add_res_t1: drv.module_get_function(m_base, "q4_1_gemv_add_res_t1_kernel")?,
            q4_1_fused_gate_up_swiglu_q8_1_t1: drv
                .module_get_function(m_base, "q4_1_fused_gate_up_swiglu_q8_1_t1_kernel")?,
            q4_1_gemv_t1: drv.module_get_function(m_base, "q4_1_gemv_t1_kernel")?,
            gqa6_int4_sparse_attn_split: drv
                .module_get_function(m_base, "gqa6_int4_sparse_attn_split_kernel")?,
            rmsnorm_bf16_nb: drv.module_get_function(m_base, "rmsnorm_bf16_nb_kernel")?,
            quantize_x_q8_1_nb: drv.module_get_function(m_base, "quantize_x_q8_1_nb_kernel")?,
            advance_d_pos_nb: drv.module_get_function(m_base, "advance_d_pos_nb_kernel")?,
            build_quest_pages_from_k_int4: drv
                .module_get_function(m_base, "build_quest_pages_from_k_int4_kernel")?,

            rmsnorm_q8_1_vec4: drv.module_get_function(m_w4, "rmsnorm_q8_1_vec4_kernel")?,
            q3_1_g64_fused_qkv_t1: drv.module_get_function(m_w4, "q3_1_g64_fused_qkv_t1_kernel")?,
            q3_1_g64_gemv_add_res_t1: drv
                .module_get_function(m_w4, "q3_1_g64_gemv_add_res_t1_kernel")?,
            q3_1_g64_fused_gate_up_swiglu_q8_1_t1: drv
                .module_get_function(m_w4, "q3_1_g64_fused_gate_up_swiglu_q8_1_t1_kernel")?,
            q3_1_g64_gemv_t1_s16: drv.module_get_function(m_w4, "q3_1_g64_gemv_t1_s16_kernel")?,
            rope_kv_int4_write_quest_quant_q_dpos: drv
                .module_get_function(m_w4, "rope_kv_int4_write_quest_quant_q_dpos_kernel")?,
            quest_page_score_fast: drv.module_get_function(m_w4, "quest_page_score_fast_kernel")?,
            quest_page_merge_fast: drv.module_get_function(m_w4, "quest_page_merge_fast_kernel")?,
            gqa6_int4_combine_q8_1: drv
                .module_get_function(m_w4, "gqa6_int4_combine_q8_1_kernel")?,

            q4_1_gemv_tc_t8: drv.module_get_function(m_m8, "q4_1_gemv_tc_t8_kernel")?,
            q4_1_gemv_add_res_tc_t8: drv
                .module_get_function(m_m8, "q4_1_gemv_add_res_tc_t8_kernel")?,
            q4_1_fused_qkv_tc_t8: drv.module_get_function(m_m8, "q4_1_fused_qkv_tc_t8_kernel")?,
            q4_1_fused_gate_up_swiglu_q8_1_tc_t8: drv
                .module_get_function(m_m8, "q4_1_fused_gate_up_swiglu_q8_1_tc_t8_kernel")?,
            q3_1_g64_gemv_tc_t8: drv.module_get_function(m_m8, "q3_1_g64_gemv_tc_t8_kernel")?,
            q3_1_g64_gemv_add_res_tc_t8: drv
                .module_get_function(m_m8, "q3_1_g64_gemv_add_res_tc_t8_kernel")?,
            q3_1_g64_fused_qkv_tc_t8: drv
                .module_get_function(m_m8, "q3_1_g64_fused_qkv_tc_t8_kernel")?,
            q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8: drv
                .module_get_function(m_m8, "q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8_kernel")?,
            rope_kv_int4_write_t8_parallel: drv
                .module_get_function(m_m8, "rope_kv_int4_write_t8_parallel_kernel")?,
            quest_update_t8_chronological: drv
                .module_get_function(m_m8, "quest_update_t8_chronological_kernel")?,
            gqa6_quant_q_i8_m8: drv.module_get_function(m_m8, "gqa6_quant_q_i8_m8_kernel")?,
            gqa6_int4_verify_m8_split_v2: drv
                .module_get_function(m_m8, "gqa6_int4_verify_m8_split_v2_kernel")?,
            gqa6_int4_verify_m8_combine_q8_1: drv
                .module_get_function(m_m8, "gqa6_int4_verify_m8_combine_q8_1_kernel")?,
            dflash2_noncausal_gqa6_attn_dctx: drv
                .module_get_function(m_m8, "dflash2_noncausal_gqa6_attn_dctx_kernel")?,
            dflash2_candidate_select_greedy: drv
                .module_get_function(m_m8, "dflash2_candidate_select_greedy_kernel")?,
            topk16_bf16_stage1: drv.module_get_function(m_m8, "topk16_bf16_stage1_kernel")?,
            topk16_bf16_stage2: drv.module_get_function(m_m8, "topk16_bf16_stage2_kernel")?,
            dflash2_grouped_conv_q8: drv
                .module_get_function(m_m8, "dflash2_grouped_conv_q8_kernel")?,
            dflash2_grouped_conv_add_res: drv
                .module_get_function(m_m8, "dflash2_grouped_conv_add_res_kernel")?,
            quest_update_accepted_all_layers: drv
                .module_get_function(m_m8, "quest_update_accepted_all_layers_kernel")
                .ok(),

            embed_q4_1_lookup_t8: drv.module_get_function(m_fc, "embed_q4_1_lookup_t8_kernel")?,
            fused_dflash2_qknorm_rope_dpos_t8: drv
                .module_get_function(m_fc, "fused_dflash2_qknorm_rope_dpos_t8_kernel")?,
            fused_dflash2_knorm_rope_ctx_dpos_t8: drv
                .module_get_function(m_fc, "fused_dflash2_knorm_rope_ctx_dpos_t8_kernel")?,
            dflash2_accept_decide: drv.module_get_function(m_fc, "dflash2_accept_decide_kernel")?,
            dflash2_commit_ctx_kv: drv.module_get_function(m_fc, "dflash2_commit_ctx_kv_kernel")?,

            q4_1_lm_argmax_stage1: drv
                .module_get_function(m_lm, "q4_1_lm_argmax_stage1_kernel")?,
            q3_1_g64_lm_argmax_stage1: drv
                .module_get_function(m_lm, "q3_1_g64_lm_argmax_stage1_kernel")?,
            lm_argmax_stage2: drv.module_get_function(m_lm, "lm_argmax_stage2_kernel")?,

            gqa6_int4_verify_m8_tc_split: match m_attn_tc {
                Some(m) => Some(drv.module_get_function(m, "gqa6_int4_verify_m8_tc_split_kernel")?),
                None => None,
            },
            gqa6_int4_verify_m8_tc_combine_q8_1: match m_attn_tc {
                Some(m) => {
                    Some(drv.module_get_function(m, "gqa6_int4_verify_m8_tc_combine_q8_1_kernel")?)
                }
                None => None,
            },
            sf_rmsnorm_bf16_b8: match m_superfuse {
                Some(m) => Some(drv.module_get_function(m, "dflash2_rmsnorm_bf16_b8_kernel")?),
                None => None,
            },
            sf_bf16_convproj_tc: match m_superfuse {
                Some(m) => Some(drv.module_get_function(m, "dflash2_bf16_convproj_tc_kernel")?),
                None => None,
            },
            sf_grouped_conv_q8: match m_superfuse {
                Some(m) => Some(drv.module_get_function(m, "dflash2_grouped_conv_q8_sf_kernel")?),
                None => None,
            },
            turbo_q4_fused_qkv: match m_turbo {
                Some(m) => Some(drv.module_get_function(m, "q4_1_fused_qkv_turbo_t8_kernel")?),
                None => None,
            },
            turbo_q3_fused_qkv: match m_turbo {
                Some(m) => Some(drv.module_get_function(m, "q3_1_g64_fused_qkv_turbo_t8_kernel")?),
                None => None,
            },
            turbo_q4_down_o_res: match m_turbo {
                Some(m) => Some(drv.module_get_function(m, "q4_1_down_o_turbo_add_res_t8_kernel")?),
                None => None,
            },
            turbo_q3_down_res: match m_turbo {
                Some(m) => Some(drv.module_get_function(m, "q3_1_g64_down_turbo_add_res_t8_kernel")?),
                None => None,
            },
            turbo_rmsnorm_from_ss: match m_turbo {
                Some(m) => Some(drv.module_get_function(m, "rmsnorm_q8_1_from_ss_t8_kernel")?),
                None => None,
            },
            df_turbo_o_proj: match m_df_turbo {
                Some(m) => drv.module_get_function(m, "q3_1_g64_dflash2_o_proj_turbo_t8_kernel").ok(),
                None => None,
            },
            shortlist_topk16_s1: match m_shortlist {
                Some(m) => drv.module_get_function(m, "q4_1_shortlist_topk16_t7_stage1_kernel").ok(),
                None => None,
            },
            shortlist_topk16_s2: match m_shortlist {
                Some(m) => drv.module_get_function(m, "shortlist_topk16_t7_stage2_kernel").ok(),
                None => None,
            },

            bf16_gemm_t8_split2: drv.module_get_function(m_aux, "bf16_gemm_t8_split2_kernel")?,
            bf16_gemm_t7_f32: drv.module_get_function(m_aux, "bf16_gemm_t7_f32_kernel")?,
            scatter_target_feat_t8: drv
                .module_get_function(m_aux, "scatter_target_feat_t8_kernel")?,
            argmax_bf16_i32_stage1: drv
                .module_get_function(m_aux, "argmax_bf16_i32_stage1_kernel")?,
            argmax_bf16_i32_stage2: drv
                .module_get_function(m_aux, "argmax_bf16_i32_stage2_kernel")?,
            merge_2slice_topk16: drv.module_get_function(m_aux, "merge_2slice_topk16_kernel").ok(),
            fill_u16_pattern: drv.module_get_function(m_aux, "fill_u16_pattern_kernel")?,
            seed_kv_i4_layer0: drv.module_get_function(m_aux, "seed_kv_i4_layer0_kernel")?,
        })
    }
}

#[derive(Clone, Copy)]
struct Q4W {
    q4: CUdeviceptr,
    sc: CUdeviceptr,
    mn: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct Q3W {
    lo2: CUdeviceptr,
    hi1: CUdeviceptr,
    sc: CUdeviceptr,
    mn: CUdeviceptr,
}

#[derive(Clone, Copy)]
enum QuantW {
    Q4(Q4W),
    Q3(Q3W),
}

struct TargetLayerW {
    input_layernorm: CUdeviceptr,
    post_attn_layernorm: CUdeviceptr,
    wq: QuantW,
    wk: QuantW,
    wv: QuantW,
    wo: QuantW,
    wg: QuantW,
    wu: QuantW,
    wd: QuantW,
}

struct DraftLayerW {
    input_layernorm: CUdeviceptr,
    post_attn_layernorm: CUdeviceptr,
    q_norm: CUdeviceptr,
    k_norm: CUdeviceptr,
    attn_conv_base_0: CUdeviceptr, // [2, 3072] BF16
    attn_conv_base_1: CUdeviceptr, // [2, 3072] BF16
    attn_conv_proj: CUdeviceptr,   // [768, 3072] BF16
    mlp_conv_base_0: CUdeviceptr,  // [2, 3072] BF16
    mlp_conv_base_1: CUdeviceptr,  // [2, 3072] BF16
    mlp_conv_proj: CUdeviceptr,    // [768, 3072] BF16
    wq: QuantW,
    wk: QuantW,
    wv: QuantW,
    wo: QuantW,
    wg: QuantW,
    wu: QuantW,
    wd: QuantW,
}

struct DfScratch {
    // Target scalars & M=8 verification buffers
    d_pos: CUdeviceptr,
    d_tok_id: CUdeviceptr,
    d_next_tok: CUdeviceptr,
    d_block_ids_8: CUdeviceptr,
    argmax_m8: CUdeviceptr,
    h_t1: CUdeviceptr,
    h_m8: CUdeviceptr,
    x_q8_3072_m8: CUdeviceptr,
    x_q8_6144_m8: CUdeviceptr,
    mlp_q8_m8: CUdeviceptr,
    q_m8: CUdeviceptr,
    k_m8: CUdeviceptr,
    v_m8: CUdeviceptr,
    q_rot_m8: CUdeviceptr,
    // Verify M=8 attention scratch
    v_q_i8_4: CUdeviceptr,
    v_q_sum8: CUdeviceptr,
    v_q_sc: CUdeviceptr,
    v_partial_out: CUdeviceptr,
    v_partial_m: CUdeviceptr,
    v_partial_l: CUdeviceptr,
    // Prefill T=1 attention scratch
    p_partial_out: CUdeviceptr,
    p_partial_m: CUdeviceptr,
    p_partial_l: CUdeviceptr,
    quest_cand_scores: CUdeviceptr,
    quest_cand_ids: CUdeviceptr,
    sel_pages_loop0: Vec<CUdeviceptr>,
    d_n_pages_loop0: Vec<CUdeviceptr>,
    // LM Head fused argmax scratch
    lm_blk_vals: CUdeviceptr,
    lm_blk_ids: CUdeviceptr,
    // Target 5-layer feature capture [8, 15360] BF16
    target_feat_m8: CUdeviceptr,
    // DFlash2 drafter scratch
    d_df_ctx_len: CUdeviceptr,
    df_ids_8: CUdeviceptr,
    df_h_8: CUdeviceptr,
    df_h_in_8: CUdeviceptr,
    df_proj_0: CUdeviceptr, // [8, 384] BF16
    df_proj_1: CUdeviceptr, // [8, 384] BF16
    df_q_8: CUdeviceptr,
    df_k_8: CUdeviceptr,
    df_v_8: CUdeviceptr,
    df_q_rot_8: CUdeviceptr,
    df_k_rot_8: CUdeviceptr,
    df_attn_raw_8: CUdeviceptr,
    df_attn_out_8: CUdeviceptr,
    df_mlp_out_8: CUdeviceptr,
    df_x_q8_3072_8: CUdeviceptr,
    df_x_q8_6144_8: CUdeviceptr,
    df_mlp_q8_8: CUdeviceptr,
    df_x_q8_15360_8: CUdeviceptr,
    df_ctx_h_8: CUdeviceptr,
    df_ctx_k_8: CUdeviceptr,
    df_ctx_v_8: CUdeviceptr,
    df_ctx_k_5x8: CUdeviceptr,
    df_ctx_v_5x8: CUdeviceptr,
    df_logits_7: CUdeviceptr, // [7, V] BF16
    df_topk_vals_s1: CUdeviceptr, // [7, 128*16] FP32
    df_topk_ids_s1: CUdeviceptr,  // [7, 128*16] int32
    df_cand_ids_7: CUdeviceptr,      // [7, 16] int32
    df_cand_vals_7: CUdeviceptr,     // [7, 16] FP32
    df_cand_ids_hi_7: CUdeviceptr,   // [7, 16] int32 (2-slice shortlist hi bank)
    df_cand_vals_hi_7: CUdeviceptr,  // [7, 16] FP32
    sl_blk_vals: CUdeviceptr,        // [9216, 8] FP32 (fused 2-slice shortlist scratch)
    sl_blk_ids: CUdeviceptr,         // [9216, 8] int32
    df_pred_h_sel_7: CUdeviceptr,    // [7, 256] FP32
    // Prefill argmax scratch
    pf_argmax_vals: CUdeviceptr,
    pf_argmax_idxs: CUdeviceptr,
    // Autonomous GPU ring output & commit metadata
    d_out_ring: CUdeviceptr,
    d_out_count: CUdeviceptr,
    d_commit_meta: CUdeviceptr, // [3] int32: [n_acc, w0, eos_seen]
    d_ss_8: CUdeviceptr,        // [8] FP32 (turbo O_proj/Down fused RMSNorm sum-of-squares)
    all_allocs: Vec<CUdeviceptr>,
}

struct DfKvCache {
    // Target 44L INT4 KV + 22L shared Quest
    k_int4_base: CUdeviceptr,
    v_int4_base: CUdeviceptr,
    k_sc_base: CUdeviceptr,
    v_sc_base: CUdeviceptr,
    kv_i4_layer_stride: usize,
    kv_sc_layer_stride: usize,
    k_pmin_base: CUdeviceptr,
    k_pmax_base: CUdeviceptr,
    k_psc_base: CUdeviceptr,
    quest_pm_layer_stride: usize,
    quest_psc_layer_stride: usize,
    dummy_pmin: CUdeviceptr,
    dummy_pmax: CUdeviceptr,
    dummy_psc: CUdeviceptr,
    // Drafter 5L BF16 Context KV Cache [5, max_draft_ctx, 8, 128]
    draft_k_base: CUdeviceptr,
    draft_v_base: CUdeviceptr,
    draft_kv_layer_stride: usize,
    all_allocs: Vec<CUdeviceptr>,
}

pub struct DFlash2GenResult {
    pub generated_ids: Vec<i32>,
    pub cycles: usize,
    pub tau: f64,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub tok_s_gpu: f64,
    pub tok_s_wall: f64,
    pub host_us_per_cycle: f64,
}

pub struct NanbeigeDFlash2RustEngine {
    pub drv: CudaDriver,
    pub device_name: String,
    ctx: CUcontext,
    m_base: CUmodule,
    m_w4: CUmodule,
    m_m8: CUmodule,
    m_fc: CUmodule,
    m_lm: CUmodule,
    m_attn_tc: Option<CUmodule>,
    m_superfuse: Option<CUmodule>,
    m_turbo: Option<CUmodule>,
    m_df_turbo: Option<CUmodule>,
    m_shortlist: Option<CUmodule>,
    m_aux: CUmodule,
    stream: CUstream,
    pub config: DFlash2Config,
    k: DfKernels,
    weights_base: CUdeviceptr,
    weights_bytes: usize,
    // Target global weights
    emb: Q4W,
    final_norm: CUdeviceptr,
    lm_head: QuantW,
    rope_cos: CUdeviceptr,
    rope_sin: CUdeviceptr,
    target_layers: Vec<TargetLayerW>,
    // Drafter weights
    df_fc: Q4W,
    df_hidden_norm: CUdeviceptr,
    df_final_norm: CUdeviceptr,
    df_layers: Vec<DraftLayerW>,
    df_sel_hidden_proj: CUdeviceptr,
    df_pred_cb_i8: CUdeviceptr,
    df_pred_cb_sc: CUdeviceptr,
    df_succ_cb_i8: CUdeviceptr,
    df_succ_cb_sc: CUdeviceptr,
    // State
    sc: DfScratch,
    kv: DfKvCache,
    cycle_graphs: HashMap<usize, (CUgraph, CUgraphExec)>,
    verify_commit_graph: Option<(CUgraph, CUgraphExec)>,
    ring_cap: usize,
}

/// `< 2 us` Native Rust Suffix-Trie (`n = 8..3`) for Hybrid Suffix + DFlash2 speculative drafting.
struct DFlash2SuffixTrie {
    min_n: usize,
    max_n: usize,
    tables: Vec<HashMap<u64, usize>>,
}

impl DFlash2SuffixTrie {
    fn new(min_n: usize, max_n: usize) -> Self {
        let mut tables = Vec::with_capacity(max_n + 1);
        for _ in 0..=max_n {
            tables.push(HashMap::with_capacity(1024));
        }
        Self { min_n, max_n, tables }
    }

    #[inline]
    fn hash_slice(s: &[i32]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in s {
            h ^= v as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    #[inline]
    fn index_at(&mut self, seq: &[i32], end_idx: usize) {
        for n in self.min_n..=self.max_n {
            if end_idx >= n {
                let h = Self::hash_slice(&seq[end_idx - n..end_idx]);
                self.tables[n].insert(h, end_idx);
            }
        }
    }

    fn index_prefix(&mut self, seq: &[i32]) {
        for end_idx in self.min_n..=seq.len() {
            self.index_at(seq, end_idx);
        }
    }

    /// Returns `[d1..d7]` if a suffix match (`n = max_n..min_n`) yields `>= 3` continuation tokens.
    #[inline]
    fn match_draft7(&self, seq: &[i32], mask_id: i32) -> Option<[i32; BLOCK_SIZE - 1]> {
        let cur_len = seq.len();
        for n in (self.min_n..=self.max_n).rev() {
            if cur_len < n {
                continue;
            }
            let h = Self::hash_slice(&seq[cur_len - n..cur_len]);
            if let Some(&hit_end) = self.tables[n].get(&h) {
                if hit_end >= cur_len || hit_end < n {
                    continue;
                }
                if seq[hit_end - n..hit_end] != seq[cur_len - n..cur_len] {
                    continue;
                }
                let avail = cur_len - hit_end;
                if avail >= 3 {
                    let mut out = [mask_id; BLOCK_SIZE - 1];
                    for i in 0..(BLOCK_SIZE - 1) {
                        out[i] = seq[hit_end + (i % avail)];
                    }
                    return Some(out);
                }
            }
        }
        None
    }
}

pub struct HybridSuffixStats {
    pub gen: DFlash2GenResult,
    pub suffix_hits: usize,
    pub dflash_hits: usize,
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn parse_manifest(
    path: &Path,
) -> Result<(HashMap<String, String>, HashMap<String, (usize, usize)>), String> {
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
                tensors.insert(parts[0].to_string(), (off, len));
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

impl NanbeigeDFlash2RustEngine {
    pub fn load(
        model_dir: &Path,
        max_ctx_override: Option<usize>,
        max_draft_ctx_override: Option<usize>,
        quest_stride_override: Option<usize>,
        enable_superfuse: bool,
        disable_shortlist: bool,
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
        let m_base = load_mod("nanbeige_kernels.ptx")?;
        let m_w4 = load_mod("nanbeige_wave4_kernels.ptx")?;
        let m_m8 = load_mod("nanbeige_m8_kernels.ptx")?;
        let m_fc = load_mod("nanbeige_fused_cycle.ptx")?;
        let m_lm = load_mod("nanbeige_lm_argmax_t8.ptx")?;
        let m_attn_tc = if model_dir.join("nanbeige_attn_tc_m8.ptx").is_file() {
            Some(load_mod("nanbeige_attn_tc_m8.ptx")?)
        } else {
            None
        };
        let m_superfuse = if model_dir.join("nanbeige_dflash2_superfuse.ptx").is_file() {
            Some(load_mod("nanbeige_dflash2_superfuse.ptx")?)
        } else {
            None
        };
        let m_turbo = if model_dir.join("nanbeige_m8_turbo.ptx").is_file() {
            Some(load_mod("nanbeige_m8_turbo.ptx")?)
        } else {
            None
        };
        let m_df_turbo = if model_dir.join("nanbeige_dflash2_turbo_t8.ptx").is_file() {
            Some(load_mod("nanbeige_dflash2_turbo_t8.ptx")?)
        } else {
            None
        };
        let m_shortlist = if model_dir.join("nanbeige_shortlist_topk16_t7.ptx").is_file() {
            Some(load_mod("nanbeige_shortlist_topk16_t7.ptx")?)
        } else {
            None
        };
        let m_aux = load_mod("nanbeige_dflash2_aux.ptx")?;
        let k = DfKernels::load(&drv, m_base, m_w4, m_m8, m_fc, m_lm, m_attn_tc, m_superfuse, m_turbo, m_df_turbo, m_shortlist, m_aux)?;

        let (kv_map, tensors) = parse_manifest(&model_dir.join("manifest.txt"))?;
        let mut cfg = DFlash2Config::default();
        cfg.num_layers = kv_i32(&kv_map, "num_layers", 22) as usize;
        cfg.num_loops = kv_i32(&kv_map, "num_loops", 2) as usize;
        cfg.hidden_size = kv_i32(&kv_map, "hidden_size", 3072);
        cfg.intermediate_size = kv_i32(&kv_map, "intermediate_size", 10752);
        cfg.n_head_q = kv_i32(&kv_map, "n_head_q", 48);
        cfg.n_head_kv = kv_i32(&kv_map, "n_head_kv", 8);
        cfg.head_dim = kv_i32(&kv_map, "head_dim", 128);
        cfg.vocab_size = kv_i32(&kv_map, "vocab_size", 166144);
        let exp_max_ctx = kv_i32(&kv_map, "max_ctx", 131072) as usize;
        cfg.max_ctx = max_ctx_override.map(|m| m.min(exp_max_ctx)).unwrap_or(exp_max_ctx);
        cfg.max_draft_ctx = max_draft_ctx_override
            .unwrap_or_else(|| kv_i32(&kv_map, "max_draft_ctx", 1024) as usize);
        cfg.eps = kv_f32(&kv_map, "eps", 1e-5);
        cfg.quest_top_p = kv_i32(&kv_map, "quest_top_p", 32);
        cfg.quest_stride = quest_stride_override.unwrap_or(1).max(1);
        cfg.quest_sink_pages = kv_i32(&kv_map, "quest_sink_pages", 2);
        cfg.quest_local_pages = kv_i32(&kv_map, "quest_local_pages", 6);
        cfg.df_num_layers = kv_i32(&kv_map, "df_num_layers", 5) as usize;
        cfg.mask_token_id = kv_i32(&kv_map, "mask_token_id", 166143);
        cfg.eos_token_id = kv_i32(&kv_map, "eos_token_id", 166101);
        cfg.selector_rank = kv_i32(&kv_map, "selector_rank", 256);
        cfg.selector_top_k = kv_i32(&kv_map, "selector_top_k", 16);
        cfg.sc_is_f16 = kv_i32(&kv_map, "sc_is_f16", 1);
        cfg.n_q3_mlp = kv_i32(&kv_map, "n_q3_mlp", 0);
        // Default superfuse OFF (opt-in via --superfuse) because A/B proved full tau=2.321 parity without it!
        cfg.use_dflash2_superfuse = if enable_superfuse { 1 } else { 0 };
        cfg.drafter_vocab_limit = if disable_shortlist { 0 } else { kv_i32(&kv_map, "drafter_vocab_limit", 0) };
        cfg.drafter_shortlist_hi_off = kv_i32(&kv_map, "drafter_shortlist_hi_off", 0);
        cfg.drafter_shortlist_hi_len = if disable_shortlist { 0 } else { kv_i32(&kv_map, "drafter_shortlist_hi_len", 0) };

        // Stream weights.bin into ONE contiguous 256-byte-aligned GPU allocation
        let w_path = model_dir.join("weights.bin");
        let weights_bytes = std::fs::metadata(&w_path)
            .map_err(|e| format!("Failed to stat {}: {}", w_path.display(), e))?
            .len() as usize;
        let weights_base = drv.mem_alloc(weights_bytes)?;
        {
            let file = File::open(&w_path)
                .map_err(|e| format!("Failed to open {}: {}", w_path.display(), e))?;
            let mut reader = BufReader::new(file);
            let mut buf = vec![0u8; (64 * 1024 * 1024).min(weights_bytes.max(1))];
            let mut off = 0usize;
            while off < weights_bytes {
                let n = (weights_bytes - off).min(buf.len());
                reader
                    .read_exact(&mut buf[..n])
                    .map_err(|e| format!("weights.bin read error: {}", e))?;
                drv.memcpy_htod(weights_base + off as u64, &buf[..n])?;
                off += n;
            }
        }

        let ptr_of = |name: &str| -> Result<CUdeviceptr, String> {
            let (off, _) = tensors
                .get(name)
                .ok_or_else(|| format!("Missing tensor `{}` in manifest", name))?;
            Ok(weights_base + *off as u64)
        };
        let load_qw = |prefix: &str| -> Result<QuantW, String> {
            if tensors.contains_key(&format!("{}.lo2", prefix)) {
                Ok(QuantW::Q3(Q3W {
                    lo2: ptr_of(&format!("{}.lo2", prefix))?,
                    hi1: ptr_of(&format!("{}.hi1", prefix))?,
                    sc: ptr_of(&format!("{}.sc", prefix))?,
                    mn: ptr_of(&format!("{}.mn", prefix))?,
                }))
            } else {
                Ok(QuantW::Q4(Q4W {
                    q4: ptr_of(&format!("{}.q4", prefix))?,
                    sc: ptr_of(&format!("{}.sc", prefix))?,
                    mn: ptr_of(&format!("{}.mn", prefix))?,
                }))
            }
        };

        let emb = Q4W {
            q4: ptr_of("emb.q4")?,
            sc: ptr_of("emb.sc")?,
            mn: ptr_of("emb.mn")?,
        };
        let final_norm = ptr_of("final_norm")?;
        let lm_head = load_qw("lm")?;
        let rope_cos = ptr_of("rope_cos")?;
        let rope_sin = ptr_of("rope_sin")?;

        let mut target_layers = Vec::with_capacity(cfg.num_layers);
        for il in 0..cfg.num_layers {
            let p = format!("l{}", il);
            target_layers.push(TargetLayerW {
                input_layernorm: ptr_of(&format!("{}.input_layernorm", p))?,
                post_attn_layernorm: ptr_of(&format!("{}.post_attn_layernorm", p))?,
                wq: load_qw(&format!("{}.wq", p))?,
                wk: load_qw(&format!("{}.wk", p))?,
                wv: load_qw(&format!("{}.wv", p))?,
                wo: load_qw(&format!("{}.wo", p))?,
                wg: load_qw(&format!("{}.wg", p))?,
                wu: load_qw(&format!("{}.wu", p))?,
                wd: load_qw(&format!("{}.wd", p))?,
            });
        }

        let df_fc = Q4W {
            q4: ptr_of("df.fc.q4")?,
            sc: ptr_of("df.fc.sc")?,
            mn: ptr_of("df.fc.mn")?,
        };
        let df_hidden_norm = ptr_of("df.hidden_norm")?;
        let df_final_norm = ptr_of("df.final_norm")?;
        let df_sel_hidden_proj = ptr_of("df.sel.hidden_proj")?;
        let df_pred_cb_i8 = ptr_of("df.sel.pred_cb_i8")?;
        let df_pred_cb_sc = ptr_of("df.sel.pred_cb_sc")?;
        let df_succ_cb_i8 = ptr_of("df.sel.succ_cb_i8")?;
        let df_succ_cb_sc = ptr_of("df.sel.succ_cb_sc")?;

        let conv_base_half_bytes = (2 * (cfg.hidden_size as usize) * 2) as u64;
        let mut df_layers = Vec::with_capacity(cfg.df_num_layers);
        for l in 0..cfg.df_num_layers {
            let p = format!("df.l{}", l);
            let ab = ptr_of(&format!("{}.attn_conv_base", p))?;
            let mb = ptr_of(&format!("{}.mlp_conv_base", p))?;
            df_layers.push(DraftLayerW {
                input_layernorm: ptr_of(&format!("{}.input_layernorm", p))?,
                post_attn_layernorm: ptr_of(&format!("{}.post_attn_layernorm", p))?,
                q_norm: ptr_of(&format!("{}.q_norm", p))?,
                k_norm: ptr_of(&format!("{}.k_norm", p))?,
                attn_conv_base_0: ab,
                attn_conv_base_1: ab + conv_base_half_bytes,
                attn_conv_proj: ptr_of(&format!("{}.attn_conv_proj", p))?,
                mlp_conv_base_0: mb,
                mlp_conv_base_1: mb + conv_base_half_bytes,
                mlp_conv_proj: ptr_of(&format!("{}.mlp_conv_proj", p))?,
                wq: load_qw(&format!("{}.wq", p))?,
                wk: load_qw(&format!("{}.wk", p))?,
                wv: load_qw(&format!("{}.wv", p))?,
                wo: load_qw(&format!("{}.wo", p))?,
                wg: load_qw(&format!("{}.wg", p))?,
                wu: load_qw(&format!("{}.wu", p))?,
                wd: load_qw(&format!("{}.wd", p))?,
            });
        }

        let ring_cap = 2048usize;
        let sc = Self::alloc_scratch(&drv, &cfg, ring_cap)?;
        let kv = Self::alloc_kv(&drv, &cfg)?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_str = if let Some((free_b, total_b)) = drv.mem_get_info() {
            let used = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
            let total = total_b as f64 / (1024.0 * 1024.0 * 1024.0);
            format!("{:.3} / {:.2} GiB", used, total)
        } else {
            "N/A".to_string()
        };
        println!(
            "[rust_polyinfer::dflash2] Loaded Wave 7B on {} | max_ctx={} | draft_ctx={} | attn_tc={} | quest={}pg | weights={:.2} GiB | VRAM={} | {:.1} ms",
            device_name,
            cfg.max_ctx,
            cfg.max_draft_ctx,
            m_attn_tc.is_some(),
            cfg.max_sel_pages(),
            weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_str,
            load_ms,
        );

        Ok(Self {
            drv,
            device_name,
            ctx,
            m_base,
            m_w4,
            m_m8,
            m_fc,
            m_lm,
            m_attn_tc,
            m_superfuse,
            m_turbo,
            m_df_turbo,
            m_shortlist,
            m_aux,
            stream,
            config: cfg,
            k,
            weights_base,
            weights_bytes,
            emb,
            final_norm,
            lm_head,
            rope_cos,
            rope_sin,
            target_layers,
            df_fc,
            df_hidden_norm,
            df_final_norm,
            df_layers,
            df_sel_hidden_proj,
            df_pred_cb_i8,
            df_pred_cb_sc,
            df_succ_cb_i8,
            df_succ_cb_sc,
            sc,
            kv,
            cycle_graphs: HashMap::new(),
            verify_commit_graph: None,
            ring_cap,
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

    fn alloc_scratch(
        drv: &CudaDriver,
        cfg: &DFlash2Config,
        ring_cap: usize,
    ) -> Result<DfScratch, String> {
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let n_q = cfg.n_head_q as usize;
        let n_kv = cfg.n_head_kv as usize;
        let hd = cfg.head_dim as usize;
        let q_dim = cfg.q_dim() as usize;
        let kv_dim = cfg.kv_dim() as usize;
        let v = cfg.vocab_size as usize;
        let max_sel = cfg.max_sel_pages();
        let lm_n_blocks = (v + 63) / 64;
        let mut all = Vec::new();

        let mut sel_pages_loop0 = Vec::with_capacity(cfg.num_layers);
        let mut d_n_pages_loop0 = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            sel_pages_loop0.push(Self::alloc_zero(drv, n_kv * max_sel * 4, &mut all)?);
            d_n_pages_loop0.push(Self::alloc_zero(drv, 4, &mut all)?);
        }

        Ok(DfScratch {
            d_pos: Self::alloc_zero(drv, 4, &mut all)?,
            d_tok_id: Self::alloc_zero(drv, 4, &mut all)?,
            d_next_tok: Self::alloc_zero(drv, 4, &mut all)?,
            d_block_ids_8: Self::alloc_zero(drv, BLOCK_SIZE * 4, &mut all)?,
            argmax_m8: Self::alloc_zero(drv, BLOCK_SIZE * 4, &mut all)?,
            h_t1: Self::alloc_zero(drv, h * 2, &mut all)?,
            h_m8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            x_q8_3072_m8: Self::alloc_zero(drv, BLOCK_SIZE * (h / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_6144_m8: Self::alloc_zero(drv, BLOCK_SIZE * (q_dim / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            mlp_q8_m8: Self::alloc_zero(drv, BLOCK_SIZE * (inter / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            q_m8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * hd * 2, &mut all)?,
            k_m8: Self::alloc_zero(drv, BLOCK_SIZE * n_kv * hd * 2, &mut all)?,
            v_m8: Self::alloc_zero(drv, BLOCK_SIZE * n_kv * hd * 2, &mut all)?,
            q_rot_m8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * hd * 4, &mut all)?,
            v_q_i8_4: Self::alloc_zero(drv, BLOCK_SIZE * n_q * 32 * 4, &mut all)?,
            v_q_sum8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * 32 * 4, &mut all)?,
            v_q_sc: Self::alloc_zero(drv, BLOCK_SIZE * n_q * 4 * 4, &mut all)?,
            v_partial_out: Self::alloc_zero(drv, BLOCK_SIZE * n_q * (VERIFY_N_SPLITS as usize) * hd * 4, &mut all)?,
            v_partial_m: Self::alloc_zero(drv, BLOCK_SIZE * n_q * (VERIFY_N_SPLITS as usize) * 4, &mut all)?,
            v_partial_l: Self::alloc_zero(drv, BLOCK_SIZE * n_q * (VERIFY_N_SPLITS as usize) * 4, &mut all)?,
            p_partial_out: Self::alloc_zero(drv, n_q * (PREFILL_N_SPLITS as usize) * hd * 4, &mut all)?,
            p_partial_m: Self::alloc_zero(drv, n_q * (PREFILL_N_SPLITS as usize) * 4, &mut all)?,
            p_partial_l: Self::alloc_zero(drv, n_q * (PREFILL_N_SPLITS as usize) * 4, &mut all)?,
            quest_cand_scores: Self::alloc_zero(drv, n_kv * 128 * 4, &mut all)?,
            quest_cand_ids: Self::alloc_zero(drv, n_kv * 128 * 4, &mut all)?,
            sel_pages_loop0,
            d_n_pages_loop0,
            lm_blk_vals: Self::alloc_zero(drv, lm_n_blocks * 8 * 4, &mut all)?,
            lm_blk_ids: Self::alloc_zero(drv, lm_n_blocks * 8 * 4, &mut all)?,
            target_feat_m8: Self::alloc_zero(drv, BLOCK_SIZE * N_TARGET_FEATS * h * 2, &mut all)?,
            d_df_ctx_len: Self::alloc_zero(drv, 4, &mut all)?,
            df_ids_8: Self::alloc_zero(drv, BLOCK_SIZE * 4, &mut all)?,
            df_h_8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            df_h_in_8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            df_proj_0: Self::alloc_zero(drv, BLOCK_SIZE * 384 * 2, &mut all)?,
            df_proj_1: Self::alloc_zero(drv, BLOCK_SIZE * 384 * 2, &mut all)?,
            df_q_8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * hd * 2, &mut all)?,
            df_k_8: Self::alloc_zero(drv, BLOCK_SIZE * n_kv * hd * 2, &mut all)?,
            df_v_8: Self::alloc_zero(drv, BLOCK_SIZE * n_kv * hd * 2, &mut all)?,
            df_q_rot_8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * hd * 2, &mut all)?,
            df_k_rot_8: Self::alloc_zero(drv, BLOCK_SIZE * n_kv * hd * 2, &mut all)?,
            df_attn_raw_8: Self::alloc_zero(drv, BLOCK_SIZE * n_q * hd * 2, &mut all)?,
            df_attn_out_8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            df_mlp_out_8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            df_x_q8_3072_8: Self::alloc_zero(drv, BLOCK_SIZE * (h / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            df_x_q8_6144_8: Self::alloc_zero(drv, BLOCK_SIZE * (q_dim / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            df_mlp_q8_8: Self::alloc_zero(drv, BLOCK_SIZE * (inter / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            df_x_q8_15360_8: Self::alloc_zero(
                drv,
                BLOCK_SIZE * ((N_TARGET_FEATS * h) / 32) * Q8_1_BLOCK_BYTES,
                &mut all,
            )?,
            df_ctx_h_8: Self::alloc_zero(drv, BLOCK_SIZE * h * 2, &mut all)?,
            df_ctx_k_8: Self::alloc_zero(drv, BLOCK_SIZE * kv_dim * 2, &mut all)?,
            df_ctx_v_8: Self::alloc_zero(drv, BLOCK_SIZE * kv_dim * 2, &mut all)?,
            df_ctx_k_5x8: Self::alloc_zero(drv, cfg.df_num_layers * BLOCK_SIZE * kv_dim * 2, &mut all)?,
            df_ctx_v_5x8: Self::alloc_zero(drv, cfg.df_num_layers * BLOCK_SIZE * kv_dim * 2, &mut all)?,
            df_logits_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * v * 2, &mut all)?,
            df_topk_vals_s1: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * 128 * 16 * 4, &mut all)?,
            df_topk_ids_s1: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * 128 * 16 * 4, &mut all)?,
            df_cand_ids_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * (cfg.selector_top_k as usize) * 4, &mut all)?,
            df_cand_vals_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * (cfg.selector_top_k as usize) * 4, &mut all)?,
            df_cand_ids_hi_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * (cfg.selector_top_k as usize) * 4, &mut all)?,
            df_cand_vals_hi_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * (cfg.selector_top_k as usize) * 4, &mut all)?,
            sl_blk_vals: Self::alloc_zero(drv, 9216 * 8 * 4, &mut all)?,
            sl_blk_ids: Self::alloc_zero(drv, 9216 * 8 * 4, &mut all)?,
            df_pred_h_sel_7: Self::alloc_zero(drv, (BLOCK_SIZE - 1) * (cfg.selector_rank as usize) * 4, &mut all)?,
            pf_argmax_vals: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            pf_argmax_idxs: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            d_out_ring: Self::alloc_zero(drv, ring_cap * 4, &mut all)?,
            d_out_count: Self::alloc_zero(drv, 4, &mut all)?,
            d_commit_meta: Self::alloc_zero(drv, 3 * 4, &mut all)?,
            d_ss_8: Self::alloc_zero(drv, 8 * 4, &mut all)?,
            all_allocs: all,
        })
    }

    fn alloc_kv(drv: &CudaDriver, cfg: &DFlash2Config) -> Result<DfKvCache, String> {
        let n_kv_layers = cfg.num_kv_layers();
        let n_quest_layers = cfg.num_layers;
        let n_kv = cfg.n_head_kv as usize;
        let hd = cfg.head_dim as usize;
        let max_ctx = cfg.max_ctx;
        let max_pages = cfg.max_pages();

        let kv_i4_layer_stride = max_ctx * n_kv * (hd / 2);
        let kv_sc_layer_stride = max_ctx * n_kv * (hd / 32) * 2;
        let quest_pm_layer_stride = max_pages * n_kv * hd;
        let quest_psc_layer_stride = max_pages * n_kv * 2;
        let draft_kv_layer_stride = cfg.max_draft_ctx * n_kv * hd * 2;

        let mut all = Vec::new();
        Ok(DfKvCache {
            k_int4_base: Self::alloc_zero(drv, n_kv_layers * kv_i4_layer_stride, &mut all)?,
            v_int4_base: Self::alloc_zero(drv, n_kv_layers * kv_i4_layer_stride, &mut all)?,
            k_sc_base: Self::alloc_zero(drv, n_kv_layers * kv_sc_layer_stride, &mut all)?,
            v_sc_base: Self::alloc_zero(drv, n_kv_layers * kv_sc_layer_stride, &mut all)?,
            kv_i4_layer_stride,
            kv_sc_layer_stride,
            k_pmin_base: Self::alloc_zero(drv, n_quest_layers * quest_pm_layer_stride, &mut all)?,
            k_pmax_base: Self::alloc_zero(drv, n_quest_layers * quest_pm_layer_stride, &mut all)?,
            k_psc_base: Self::alloc_zero(drv, n_quest_layers * quest_psc_layer_stride, &mut all)?,
            quest_pm_layer_stride,
            quest_psc_layer_stride,
            dummy_pmin: Self::alloc_zero(drv, quest_pm_layer_stride, &mut all)?,
            dummy_pmax: Self::alloc_zero(drv, quest_pm_layer_stride, &mut all)?,
            dummy_psc: Self::alloc_zero(drv, quest_psc_layer_stride, &mut all)?,
            draft_k_base: Self::alloc_zero(drv, cfg.df_num_layers * draft_kv_layer_stride, &mut all)?,
            draft_v_base: Self::alloc_zero(drv, cfg.df_num_layers * draft_kv_layer_stride, &mut all)?,
            draft_kv_layer_stride,
            all_allocs: all,
        })
    }

    fn write_i32_slice(&self, dst: CUdeviceptr, vals: &[i32]) -> Result<(), String> {
        let b = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.drv.memcpy_htod(dst, b)
    }

    fn read_i32_vec(&self, src: CUdeviceptr, count: usize) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; count];
        let b = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4) };
        self.drv.memcpy_dtoh(b, src)?;
        Ok(out)
    }

    pub fn reset_state(&self) -> Result<(), String> {
        self.write_i32_slice(self.sc.d_pos, &[0])?;
        self.write_i32_slice(self.sc.d_df_ctx_len, &[0])?;
        self.write_i32_slice(self.sc.d_out_count, &[0])?;
        self.write_i32_slice(self.sc.d_commit_meta, &[0, 0, 0])?;
        let mut init_df = [self.config.mask_token_id; BLOCK_SIZE];
        init_df[0] = 1;
        self.write_i32_slice(self.sc.df_ids_8, &init_df)?;
        Ok(())
    }

    fn launch_gemv_tc_t8(
        &self,
        w: QuantW,
        x_q8: CUdeviceptr,
        out_bf16: CUdeviceptr,
        n: i32,
        k_dim: i32,
        t: i32,
        add_res: bool,
    ) -> Result<(), String> {
        let mut p_x = x_q8;
        let mut p_o = out_bf16;
        let mut n_v = n;
        let mut k_v = k_dim;
        let mut t_v = t;
        let gx = ((n as u32) + 63) / 64;
        match w {
            QuantW::Q4(q) => {
                if add_res {
                    if let Some(f_turbo) = self.k.turbo_q4_down_o_res {
                        let (mut a, mut b, mut c) = (q.q4, q.sc, q.mn);
                        let mut p_ss: u64 = 0;
                        let gx_t = ((n as u32) + 31) / 32;
                        let mut params = [
                            arg_ptr(&mut a), arg_ptr(&mut b), arg_ptr(&mut c),
                            arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut p_ss),
                            arg_ptr(&mut n_v), arg_ptr(&mut k_v), arg_ptr(&mut t_v),
                        ];
                        return self.drv.launch_kernel(f_turbo, (gx_t, 1, 1), (64, 1, 1), 0, self.stream, &mut params);
                    }
                }
                let (mut a, mut b, mut c) = (q.q4, q.sc, q.mn);
                let mut params = [
                    arg_ptr(&mut a),
                    arg_ptr(&mut b),
                    arg_ptr(&mut c),
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_o),
                    arg_ptr(&mut n_v),
                    arg_ptr(&mut k_v),
                    arg_ptr(&mut t_v),
                ];
                let f = if add_res {
                    self.k.q4_1_gemv_add_res_tc_t8
                } else {
                    self.k.q4_1_gemv_tc_t8
                };
                self.drv.launch_kernel(f, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
            }
            QuantW::Q3(q) => {
                // Keep Q3_1 Down on faster v6 (`nanbeige_m8_kernels.ptx`, 96.96 us vs 121.77 us turbo)
                let (mut a, mut b, mut c, mut d) = (q.lo2, q.hi1, q.sc, q.mn);
                let mut params = [
                    arg_ptr(&mut a),
                    arg_ptr(&mut b),
                    arg_ptr(&mut c),
                    arg_ptr(&mut d),
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_o),
                    arg_ptr(&mut n_v),
                    arg_ptr(&mut k_v),
                    arg_ptr(&mut t_v),
                ];
                let f = if add_res {
                    self.k.q3_1_g64_gemv_add_res_tc_t8
                } else {
                    self.k.q3_1_g64_gemv_tc_t8
                };
                self.drv.launch_kernel(f, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
            }
        }
    }

    fn launch_qkv_tc_t8(
        &self,
        wq: QuantW,
        wk: QuantW,
        wv: QuantW,
        x_q8: CUdeviceptr,
        q_out: CUdeviceptr,
        k_out: CUdeviceptr,
        v_out: CUdeviceptr,
        t: i32,
    ) -> Result<(), String> {
        let mut qd = self.config.q_dim();
        let mut kvd = self.config.kv_dim();
        let mut h = self.config.hidden_size;
        let mut tv = t;
        let mut p_x = x_q8;
        let mut p_qo = q_out;
        let mut p_ko = k_out;
        let mut p_vo = v_out;
        let gx = (((qd + 2 * kvd) as u32) + 63) / 64;
        match (wq, wk, wv) {
            (QuantW::Q4(q), QuantW::Q4(kk), QuantW::Q4(v)) => {
                let (mut q1, mut q2, mut q3) = (q.q4, q.sc, q.mn);
                let (mut k1, mut k2, mut k3) = (kk.q4, kk.sc, kk.mn);
                let (mut v1, mut v2, mut v3) = (v.q4, v.sc, v.mn);
                let mut params = [
                    arg_ptr(&mut q1), arg_ptr(&mut q2), arg_ptr(&mut q3),
                    arg_ptr(&mut k1), arg_ptr(&mut k2), arg_ptr(&mut k3),
                    arg_ptr(&mut v1), arg_ptr(&mut v2), arg_ptr(&mut v3),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_qo), arg_ptr(&mut p_ko), arg_ptr(&mut p_vo),
                    arg_ptr(&mut qd), arg_ptr(&mut kvd), arg_ptr(&mut h), arg_ptr(&mut tv),
                ];
                if let Some(ft) = self.k.turbo_q4_fused_qkv {
                    let gx_t = (((qd + 2 * kvd) as u32) + 31) / 32;
                    self.drv.launch_kernel(ft, (gx_t, 1, 1), (64, 1, 1), 0, self.stream, &mut params)
                } else {
                    self.drv.launch_kernel(self.k.q4_1_fused_qkv_tc_t8, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
                }
            }
            (QuantW::Q3(q), QuantW::Q3(kk), QuantW::Q3(v)) => {
                let (mut q1, mut q2, mut q3, mut q4) = (q.lo2, q.hi1, q.sc, q.mn);
                let (mut k1, mut k2, mut k3, mut k4) = (kk.lo2, kk.hi1, kk.sc, kk.mn);
                let (mut v1, mut v2, mut v3, mut v4) = (v.lo2, v.hi1, v.sc, v.mn);
                let mut params = [
                    arg_ptr(&mut q1), arg_ptr(&mut q2), arg_ptr(&mut q3), arg_ptr(&mut q4),
                    arg_ptr(&mut k1), arg_ptr(&mut k2), arg_ptr(&mut k3), arg_ptr(&mut k4),
                    arg_ptr(&mut v1), arg_ptr(&mut v2), arg_ptr(&mut v3), arg_ptr(&mut v4),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_qo), arg_ptr(&mut p_ko), arg_ptr(&mut p_vo),
                    arg_ptr(&mut qd), arg_ptr(&mut kvd), arg_ptr(&mut h), arg_ptr(&mut tv),
                ];
                if let Some(ft) = self.k.turbo_q3_fused_qkv {
                    let gx_t = (((qd + 2 * kvd) as u32) + 31) / 32;
                    self.drv.launch_kernel(ft, (gx_t, 1, 1), (64, 1, 1), 0, self.stream, &mut params)
                } else {
                    self.drv.launch_kernel(self.k.q3_1_g64_fused_qkv_tc_t8, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
                }
            }
            _ => Err("Mismatched QKV quant types".to_string()),
        }
    }

    fn launch_gate_up_tc_t8(
        &self,
        wg: QuantW,
        wu: QuantW,
        x_q8: CUdeviceptr,
        out_q8: CUdeviceptr,
        t: i32,
    ) -> Result<(), String> {
        let mut inter = self.config.intermediate_size;
        let mut h = self.config.hidden_size;
        let mut tv = t;
        let mut p_x = x_q8;
        let mut p_o = out_q8;
        let gx = ((inter as u32) + 63) / 64;
        match (wg, wu) {
            (QuantW::Q4(g), QuantW::Q4(u)) => {
                let (mut g1, mut g2, mut g3) = (g.q4, g.sc, g.mn);
                let (mut u1, mut u2, mut u3) = (u.q4, u.sc, u.mn);
                let mut params = [
                    arg_ptr(&mut g1), arg_ptr(&mut g2), arg_ptr(&mut g3),
                    arg_ptr(&mut u1), arg_ptr(&mut u2), arg_ptr(&mut u3),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                    arg_ptr(&mut inter), arg_ptr(&mut h), arg_ptr(&mut tv),
                ];
                self.drv.launch_kernel(self.k.q4_1_fused_gate_up_swiglu_q8_1_tc_t8, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
            }
            (QuantW::Q3(g), QuantW::Q3(u)) => {
                let (mut g1, mut g2, mut g3, mut g4) = (g.lo2, g.hi1, g.sc, g.mn);
                let (mut u1, mut u2, mut u3, mut u4) = (u.lo2, u.hi1, u.sc, u.mn);
                let mut params = [
                    arg_ptr(&mut g1), arg_ptr(&mut g2), arg_ptr(&mut g3), arg_ptr(&mut g4),
                    arg_ptr(&mut u1), arg_ptr(&mut u2), arg_ptr(&mut u3), arg_ptr(&mut u4),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                    arg_ptr(&mut inter), arg_ptr(&mut h), arg_ptr(&mut tv),
                ];
                self.drv.launch_kernel(self.k.q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8, (gx, 1, 1), (128, 1, 1), 0, self.stream, &mut params)
            }
            _ => Err("Mismatched Gate/Up quant types".to_string()),
        }
    }

    /// Stage A: 5-Layer Block-8 Parallel Diffusion Draft -> writes `[anchor, d0..d6]` into `d_block_ids_8`
    fn enqueue_draft_block8(&self) -> Result<(), String> {
        let s = self.stream;
        let cfg = &self.config;
        let sc = &self.sc;
        let mut h = cfg.hidden_size;
        let mut eps = cfg.eps;
        let mut n_q = cfg.n_head_q;
        let mut n_kv = cfg.n_head_kv;
        let mut attn_scale: f32 = 1.0 / (cfg.head_dim as f32).sqrt();

        // 1. Embed 8 tokens (anchor + 7 masks)
        {
            let (mut e1, mut e2, mut e3) = (self.emb.q4, self.emb.sc, self.emb.mn);
            let mut p_ids = sc.df_ids_8;
            let mut p_out = sc.df_h_8;
            let mut params = [
                arg_ptr(&mut e1), arg_ptr(&mut e2), arg_ptr(&mut e3),
                arg_ptr(&mut p_ids), arg_ptr(&mut p_out), arg_ptr(&mut h),
            ];
            self.drv.launch_kernel(
                self.k.embed_q4_1_lookup_t8,
                (((h as u32) + 255) / 256, BLOCK_SIZE as u32, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        // 2. 5 Drafter layers (Wave 9/10 BF16 TC Superfuse when available!)
        let use_sf = cfg.use_dflash2_superfuse != 0
            && self.k.sf_rmsnorm_bf16_b8.is_some()
            && self.k.sf_bf16_convproj_tc.is_some()
            && self.k.sf_grouped_conv_q8.is_some();
        for (l, lw) in self.df_layers.iter().enumerate() {
            if use_sf {
                let f_rms = self.k.sf_rmsnorm_bf16_b8.unwrap();
                let f_cp = self.k.sf_bf16_convproj_tc.unwrap();
                let f_gc = self.k.sf_grouped_conv_q8.unwrap();
                let mut p_x = sc.df_h_8;
                let mut p_w = lw.input_layernorm;
                let mut p_in = sc.df_h_in_8;
                let mut p1 = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_in), arg_ptr(&mut h), arg_ptr(&mut eps)];
                self.drv.launch_kernel(f_rms, (BLOCK_SIZE as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                let mut p_cp = lw.attn_conv_proj;
                let mut p_o0 = sc.df_proj_0;
                let mut p_o1 = sc.df_proj_1;
                let mut p2 = [arg_ptr(&mut p_in), arg_ptr(&mut p_cp), arg_ptr(&mut p_o0), arg_ptr(&mut p_o1), arg_ptr(&mut h)];
                self.drv.launch_kernel(f_cp, (48, 1, 1), (64, 1, 1), 0, s, &mut p2)?;
                let mut p_b = lw.attn_conv_base_0;
                let mut p_q8 = sc.df_x_q8_3072_8;
                let mut p3 = [arg_ptr(&mut p_in), arg_ptr(&mut p_o0), arg_ptr(&mut p_b), arg_ptr(&mut p_q8), arg_ptr(&mut h)];
                self.drv.launch_kernel(f_gc, (((h as u32 / 32) + 3) / 4, BLOCK_SIZE as u32, 1), (128, 1, 1), 0, s, &mut p3)?;
            } else {
                // Pre-attn RMSNorm [8, 3072] -> df_h_in_8
                {
                    let mut p_x = sc.df_h_8;
                    let mut p_w = lw.input_layernorm;
                    let mut p_o = sc.df_h_in_8;
                    let mut params = [
                        arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o),
                        arg_ptr(&mut h), arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(self.k.rmsnorm_bf16_nb, (BLOCK_SIZE as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                // attn_conv_proj: [8, 3072] x [768, 3072]^T -> df_proj_0 [8, 384] & df_proj_1 [8, 384]
                {
                    let mut p_x = sc.df_h_in_8;
                    let mut p_w = lw.attn_conv_proj;
                    let mut p_o0 = sc.df_proj_0;
                    let mut p_o1 = sc.df_proj_1;
                    let mut half_n: i32 = 384;
                    let mut params = [
                        arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o0), arg_ptr(&mut p_o1),
                        arg_ptr(&mut half_n), arg_ptr(&mut h),
                    ];
                    self.drv.launch_kernel(self.k.bf16_gemm_t8_split2, ((768 + 7) / 8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                // Grouped conv + Q8_1
                {
                    let mut p_x = sc.df_h_in_8;
                    let mut p_d = sc.df_proj_0;
                    let mut p_b = lw.attn_conv_base_0;
                    let mut p_o = sc.df_x_q8_3072_8;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_d), arg_ptr(&mut p_b), arg_ptr(&mut p_o), arg_ptr(&mut h)];
                    self.drv.launch_kernel(self.k.dflash2_grouped_conv_q8, (((h as u32 / 32) + 3) / 4, BLOCK_SIZE as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                }
            }
            // Fused QKV (T=8 TC)
            self.launch_qkv_tc_t8(lw.wq, lw.wk, lw.wv, sc.df_x_q8_3072_8, sc.df_q_8, sc.df_k_8, sc.df_v_8, 8)?;
            // Fused QK-Norm + NeoX RoPE reading GPU d_pos
            {
                let mut p_q = sc.df_q_8;
                let mut p_k = sc.df_k_8;
                let mut p_qn = lw.q_norm;
                let mut p_kn = lw.k_norm;
                let mut p_rc = self.rope_cos;
                let mut p_rs = self.rope_sin;
                let mut p_pos = sc.d_pos;
                let mut p_qo = sc.df_q_rot_8;
                let mut p_ko = sc.df_k_rot_8;
                let mut params = [
                    arg_ptr(&mut p_q), arg_ptr(&mut p_k), arg_ptr(&mut p_qn), arg_ptr(&mut p_kn),
                    arg_ptr(&mut p_rc), arg_ptr(&mut p_rs), arg_ptr(&mut p_pos),
                    arg_ptr(&mut p_qo), arg_ptr(&mut p_ko),
                    arg_ptr(&mut eps), arg_ptr(&mut n_q), arg_ptr(&mut n_kv),
                ];
                self.drv.launch_kernel(
                    self.k.fused_dflash2_qknorm_rope_dpos_t8,
                    ((n_q + n_kv) as u32, BLOCK_SIZE as u32, 1),
                    (128, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
            }
            // Non-causal GQA-6 attention over context KV [0..d_df_ctx_len) + 8 block tokens
            {
                let mut p_q = sc.df_q_rot_8;
                let mut p_kb = self.kv.draft_k_base + (l * self.kv.draft_kv_layer_stride) as u64;
                let mut p_vb = self.kv.draft_v_base + (l * self.kv.draft_kv_layer_stride) as u64;
                let mut p_kblk = sc.df_k_rot_8;
                let mut p_vblk = sc.df_v_8;
                let mut p_cl = sc.d_df_ctx_len;
                let mut p_out = sc.df_attn_raw_8;
                let mut params = [
                    arg_ptr(&mut p_q), arg_ptr(&mut p_kb), arg_ptr(&mut p_vb),
                    arg_ptr(&mut p_kblk), arg_ptr(&mut p_vblk), arg_ptr(&mut p_cl),
                    arg_ptr(&mut p_out), arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut attn_scale),
                ];
                self.drv.launch_kernel(
                    self.k.dflash2_noncausal_gqa6_attn_dctx,
                    (n_q as u32, BLOCK_SIZE as u32, 1),
                    (32, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
            }
            // Quantize attn_raw -> Q8_1 + O_proj + grouped conv residual
            {
                let mut p_x = sc.df_attn_raw_8;
                let mut p_o = sc.df_x_q8_6144_8;
                let mut n_blks = (BLOCK_SIZE as i32) * (cfg.q_dim() / 32);
                let mut is_bf16: i32 = 1;
                let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_blks), arg_ptr(&mut is_bf16)];
                self.drv.launch_kernel(self.k.quantize_x_q8_1_nb, (((n_blks as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
            }
            if let (QuantW::Q3(q), Some(f_df_o)) = (lw.wo, self.k.df_turbo_o_proj) {
                let (mut a, mut b, mut c, mut d_mn) = (q.lo2, q.hi1, q.sc, q.mn);
                let mut p_x = sc.df_x_q8_6144_8;
                let mut p_o = sc.df_attn_out_8;
                let mut n_v = h;
                let mut k_v = cfg.q_dim();
                let mut t_v: i32 = 8;
                let mut params = [
                    arg_ptr(&mut a), arg_ptr(&mut b), arg_ptr(&mut c), arg_ptr(&mut d_mn),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                    arg_ptr(&mut n_v), arg_ptr(&mut k_v), arg_ptr(&mut t_v),
                ];
                self.drv.launch_kernel(f_df_o, (((h as u32) + 31) / 32, 1, 1), (64, 1, 1), 0, s, &mut params)?;
            } else {
                self.launch_gemv_tc_t8(lw.wo, sc.df_x_q8_6144_8, sc.df_attn_out_8, h, cfg.q_dim(), 8, false)?;
            }
            {
                let mut p_x = sc.df_attn_out_8;
                let mut p_d = sc.df_proj_1;
                let mut p_b = lw.attn_conv_base_1;
                let mut p_r = sc.df_h_8;
                let mut p_o = sc.df_h_8;
                let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_d), arg_ptr(&mut p_b), arg_ptr(&mut p_r), arg_ptr(&mut p_o), arg_ptr(&mut h)];
                self.drv.launch_kernel(self.k.dflash2_grouped_conv_add_res, (((h as u32) + 255) / 256, BLOCK_SIZE as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }

            // Post-attn RMSNorm -> mlp_conv_proj -> grouped conv Q8 -> MLP -> grouped conv residual
            if use_sf {
                let f_rms = self.k.sf_rmsnorm_bf16_b8.unwrap();
                let f_cp = self.k.sf_bf16_convproj_tc.unwrap();
                let f_gc = self.k.sf_grouped_conv_q8.unwrap();
                let mut p_x = sc.df_h_8;
                let mut p_w = lw.post_attn_layernorm;
                let mut p_in = sc.df_h_in_8;
                let mut p1 = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_in), arg_ptr(&mut h), arg_ptr(&mut eps)];
                self.drv.launch_kernel(f_rms, (BLOCK_SIZE as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                let mut p_cp = lw.mlp_conv_proj;
                let mut p_o0 = sc.df_proj_0;
                let mut p_o1 = sc.df_proj_1;
                let mut p2 = [arg_ptr(&mut p_in), arg_ptr(&mut p_cp), arg_ptr(&mut p_o0), arg_ptr(&mut p_o1), arg_ptr(&mut h)];
                self.drv.launch_kernel(f_cp, (48, 1, 1), (64, 1, 1), 0, s, &mut p2)?;
                let mut p_b = lw.mlp_conv_base_0;
                let mut p_q8 = sc.df_x_q8_3072_8;
                let mut p3 = [arg_ptr(&mut p_in), arg_ptr(&mut p_o0), arg_ptr(&mut p_b), arg_ptr(&mut p_q8), arg_ptr(&mut h)];
                self.drv.launch_kernel(f_gc, (((h as u32 / 32) + 3) / 4, BLOCK_SIZE as u32, 1), (128, 1, 1), 0, s, &mut p3)?;
            } else {
                {
                    let mut p_x = sc.df_h_8;
                    let mut p_w = lw.post_attn_layernorm;
                    let mut p_o = sc.df_h_in_8;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
                    self.drv.launch_kernel(self.k.rmsnorm_bf16_nb, (BLOCK_SIZE as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_x = sc.df_h_in_8;
                    let mut p_w = lw.mlp_conv_proj;
                    let mut p_o0 = sc.df_proj_0;
                    let mut p_o1 = sc.df_proj_1;
                    let mut half_n: i32 = 384;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o0), arg_ptr(&mut p_o1), arg_ptr(&mut half_n), arg_ptr(&mut h)];
                    self.drv.launch_kernel(self.k.bf16_gemm_t8_split2, ((768 + 7) / 8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_x = sc.df_h_in_8;
                    let mut p_d = sc.df_proj_0;
                    let mut p_b = lw.mlp_conv_base_0;
                    let mut p_o = sc.df_x_q8_3072_8;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_d), arg_ptr(&mut p_b), arg_ptr(&mut p_o), arg_ptr(&mut h)];
                    self.drv.launch_kernel(self.k.dflash2_grouped_conv_q8, (((h as u32 / 32) + 3) / 4, BLOCK_SIZE as u32, 1), (128, 1, 1), 0, s, &mut params)?;
                }
            }
            self.launch_gate_up_tc_t8(lw.wg, lw.wu, sc.df_x_q8_3072_8, sc.df_mlp_q8_8, 8)?;
            self.launch_gemv_tc_t8(lw.wd, sc.df_mlp_q8_8, sc.df_mlp_out_8, h, cfg.intermediate_size, 8, false)?;
            {
                let mut p_x = sc.df_mlp_out_8;
                let mut p_d = sc.df_proj_1;
                let mut p_b = lw.mlp_conv_base_1;
                let mut p_r = sc.df_h_8;
                let mut p_o = sc.df_h_8;
                let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_d), arg_ptr(&mut p_b), arg_ptr(&mut p_r), arg_ptr(&mut p_o), arg_ptr(&mut h)];
                self.drv.launch_kernel(self.k.dflash2_grouped_conv_add_res, (((h as u32) + 255) / 256, BLOCK_SIZE as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }
        }

        // 3. Drafter final norm -> rows 1..8 (T=7) -> LM Head -> Top-16 -> CandidateSelector -> d_block_ids_8!
        {
            let mut p_x = sc.df_h_8;
            let mut p_w = self.df_final_norm;
            let mut p_o = sc.df_h_8;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
            self.drv.launch_kernel(self.k.rmsnorm_bf16_nb, (BLOCK_SIZE as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        let pred_h_7 = sc.df_h_8 + ((h as usize) * 2) as u64; // row 1..7 of df_h_8!
        {
            let mut p_x = pred_h_7;
            let mut p_o = sc.df_x_q8_3072_8;
            let mut n_blks = 7 * (h / 32);
            let mut is_bf16: i32 = 1;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_blks), arg_ptr(&mut is_bf16)];
            self.drv.launch_kernel(self.k.quantize_x_q8_1_nb, (((n_blks as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        // Wave 21: 2.39x Fused Single-Pass 2-Slice Top-16 Shortlist (ZERO BF16 logit HBM writes!)
        let n_lo = if cfg.drafter_vocab_limit > 0 && cfg.drafter_vocab_limit < cfg.vocab_size {
            cfg.drafter_vocab_limit
        } else {
            cfg.vocab_size
        };
        let n_hi = if n_lo < cfg.vocab_size
            && cfg.drafter_shortlist_hi_len > 0
            && cfg.drafter_shortlist_hi_off + cfg.drafter_shortlist_hi_len <= cfg.vocab_size
        {
            cfg.drafter_shortlist_hi_len
        } else {
            0
        };
        let use_fused_sl = n_lo < cfg.vocab_size
            && (n_lo + n_hi) <= 36864
            && (n_lo % 32 == 0)
            && (n_hi % 32 == 0)
            && self.k.shortlist_topk16_s1.is_some()
            && self.k.shortlist_topk16_s2.is_some()
            && matches!(self.lm_head, QuantW::Q4(_));

        if use_fused_sl {
            if let (QuantW::Q4(q), Some(f_s1), Some(f_s2)) =
                (self.lm_head, self.k.shortlist_topk16_s1, self.k.shortlist_topk16_s2)
            {
                let (mut wq, mut ws, mut wm) = (q.q4, q.sc, q.mn);
                let mut p_x = sc.df_x_q8_3072_8;
                let mut p_bv = sc.sl_blk_vals;
                let mut p_bi = sc.sl_blk_ids;
                let mut n_lo_v = n_lo;
                let mut hi_off_v = cfg.drafter_shortlist_hi_off;
                let mut n_hi_v = n_hi;
                let mut k_v = h;
                let mut t7: i32 = 7;
                let n_blocks = ((n_lo + n_hi + 31) / 32) as u32;
                let mut n_cand = (n_blocks * 8) as i32;
                let mut p1 = [
                    arg_ptr(&mut wq), arg_ptr(&mut ws), arg_ptr(&mut wm), arg_ptr(&mut p_x),
                    arg_ptr(&mut p_bv), arg_ptr(&mut p_bi),
                    arg_ptr(&mut n_lo_v), arg_ptr(&mut hi_off_v), arg_ptr(&mut n_hi_v),
                    arg_ptr(&mut k_v), arg_ptr(&mut t7),
                ];
                self.drv.launch_kernel(f_s1, (n_blocks, 1, 1), (64, 1, 1), 0, s, &mut p1)?;
                let mut p_oids = sc.df_cand_ids_7;
                let mut p_ovals = sc.df_cand_vals_7;
                let mut p2 = [
                    arg_ptr(&mut p_bv), arg_ptr(&mut p_bi),
                    arg_ptr(&mut p_oids), arg_ptr(&mut p_ovals), arg_ptr(&mut n_cand),
                ];
                self.drv.launch_kernel(f_s2, (7, 1, 1), (256, 1, 1), 0, s, &mut p2)?;
            }
        } else {
            self.launch_gemv_tc_t8(self.lm_head, sc.df_x_q8_3072_8, sc.df_logits_7, n_lo, h, 7, false)?;
            // Top-16 over 7 rows (Slice 1)
            {
                let mut p_log = sc.df_logits_7;
                let mut p_cv = sc.df_topk_vals_s1;
                let mut p_ci = sc.df_topk_ids_s1;
                let mut v = n_lo;
                let mut p1 = [arg_ptr(&mut p_log), arg_ptr(&mut p_cv), arg_ptr(&mut p_ci), arg_ptr(&mut v)];
                self.drv.launch_kernel(self.k.topk16_bf16_stage1, (128, 7, 1), (256, 1, 1), 0, s, &mut p1)?;
                let mut p_oids = sc.df_cand_ids_7;
                let mut p_ovals = sc.df_cand_vals_7;
                let mut p2 = [arg_ptr(&mut p_cv), arg_ptr(&mut p_ci), arg_ptr(&mut p_oids), arg_ptr(&mut p_ovals)];
                self.drv.launch_kernel(self.k.topk16_bf16_stage2, (7, 1, 1), (256, 1, 1), 0, s, &mut p2)?;
            }
            // Slice 2: ASCII/punct/digit high bank [HI_OFF..HI_OFF+N_hi) + 1-warp Top-16 merge!
            if n_hi > 0 {
                if let Some(f_merge) = self.k.merge_2slice_topk16 {
                    let hi_off = cfg.drafter_shortlist_hi_off as usize;
                    let hu = h as usize;
                    let lm_hi = match self.lm_head {
                        QuantW::Q4(q) => QuantW::Q4(Q4W {
                            q4: q.q4 + (hi_off * (hu / 2)) as u64,
                            sc: q.sc + (hi_off * (hu / 32) * 2) as u64,
                            mn: q.mn + (hi_off * (hu / 32) * 2) as u64,
                        }),
                        QuantW::Q3(q) => QuantW::Q3(Q3W {
                            lo2: q.lo2 + (hi_off * (hu / 4)) as u64,
                            hi1: q.hi1 + (hi_off * (hu / 8)) as u64,
                            sc: q.sc + (hi_off * (hu / 64) * 2) as u64,
                            mn: q.mn + (hi_off * (hu / 64) * 2) as u64,
                        }),
                    };
                    self.launch_gemv_tc_t8(lm_hi, sc.df_x_q8_3072_8, sc.df_logits_7, n_hi, h, 7, false)?;
                    let mut p_log = sc.df_logits_7;
                    let mut p_cv = sc.df_topk_vals_s1;
                    let mut p_ci = sc.df_topk_ids_s1;
                    let mut v_hi = n_hi;
                    let mut p1 = [arg_ptr(&mut p_log), arg_ptr(&mut p_cv), arg_ptr(&mut p_ci), arg_ptr(&mut v_hi)];
                    self.drv.launch_kernel(self.k.topk16_bf16_stage1, (128, 7, 1), (256, 1, 1), 0, s, &mut p1)?;
                    let mut p_hi_ids = sc.df_cand_ids_hi_7;
                    let mut p_hi_vals = sc.df_cand_vals_hi_7;
                    let mut p2 = [arg_ptr(&mut p_cv), arg_ptr(&mut p_ci), arg_ptr(&mut p_hi_ids), arg_ptr(&mut p_hi_vals)];
                    self.drv.launch_kernel(self.k.topk16_bf16_stage2, (7, 1, 1), (256, 1, 1), 0, s, &mut p2)?;
                    let mut p_lo_ids = sc.df_cand_ids_7;
                    let mut p_lo_vals = sc.df_cand_vals_7;
                    let mut hi_off_i32 = cfg.drafter_shortlist_hi_off;
                    let mut pm = [
                        arg_ptr(&mut p_lo_ids), arg_ptr(&mut p_lo_vals),
                        arg_ptr(&mut p_hi_ids), arg_ptr(&mut p_hi_vals),
                        arg_ptr(&mut hi_off_i32),
                    ];
                    self.drv.launch_kernel(f_merge, (7, 1, 1), (32, 1, 1), 0, s, &mut pm)?;
                }
            }
        }
        // sel_hidden_proj: [7, 3072] x [256, 3072]^T -> FP32 [7, 256]
        {
            let mut p_x = pred_h_7;
            let mut p_w = self.df_sel_hidden_proj;
            let mut p_o = sc.df_pred_h_sel_7;
            let mut r = cfg.selector_rank;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o), arg_ptr(&mut r), arg_ptr(&mut h)];
            self.drv.launch_kernel(self.k.bf16_gemm_t7_f32, (((r as u32) + 7) / 8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        // CandidateSelector greedy -> d_block_ids_8
        {
            let mut p_anc = sc.df_ids_8;
            let mut p_hsel = sc.df_pred_h_sel_7;
            let mut p_cids = sc.df_cand_ids_7;
            let mut p_cvals = sc.df_cand_vals_7;
            let mut p_pi8 = self.df_pred_cb_i8;
            let mut p_psc = self.df_pred_cb_sc;
            let mut p_si8 = self.df_succ_cb_i8;
            let mut p_ssc = self.df_succ_cb_sc;
            let mut p_out = sc.d_block_ids_8;
            let mut d_rank = cfg.selector_rank;
            let mut c_topk = cfg.selector_top_k;
            let mut anc_i64: i32 = 0;
            let mut out_i64: i32 = 0;
            let mut sc_f16 = cfg.sc_is_f16;
            let mut params = [
                arg_ptr(&mut p_anc), arg_ptr(&mut p_hsel), arg_ptr(&mut p_cids), arg_ptr(&mut p_cvals),
                arg_ptr(&mut p_pi8), arg_ptr(&mut p_psc), arg_ptr(&mut p_si8), arg_ptr(&mut p_ssc),
                arg_ptr(&mut p_out), arg_ptr(&mut d_rank), arg_ptr(&mut c_topk),
                arg_ptr(&mut anc_i64), arg_ptr(&mut out_i64), arg_ptr(&mut sc_f16),
            ];
            self.drv.launch_kernel(self.k.dflash2_candidate_select_greedy, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        Ok(())
    }

    /// Stage B: 1-Read M=8 Full 44-Layer Target Verification + 5L Feature Capture + Fused TC LM-Argmax
    fn enqueue_verify_m8(&self, refresh_quest: bool) -> Result<(), String> {
        let s = self.stream;
        let cfg = &self.config;
        let sc = &self.sc;
        let kv = &self.kv;
        let mut h = cfg.hidden_size;
        let mut eps = cfg.eps;
        let mut n_q = cfg.n_head_q;
        let mut n_kv = cfg.n_head_kv;
        let mut top_p = cfg.quest_top_p;
        let mut sink_p = cfg.quest_sink_pages;
        let mut local_p = cfg.quest_local_pages;
        let mut max_sel = cfg.max_sel_pages() as i32;
        let mut n_splits = VERIFY_N_SPLITS;
        let mut kq_scale: f32 = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut t8: i32 = 8;

        // 1. Embed 8 block tokens
        {
            let (mut e1, mut e2, mut e3) = (self.emb.q4, self.emb.sc, self.emb.mn);
            let mut p_ids = sc.d_block_ids_8;
            let mut p_out = sc.h_m8;
            let mut params = [arg_ptr(&mut e1), arg_ptr(&mut e2), arg_ptr(&mut e3), arg_ptr(&mut p_ids), arg_ptr(&mut p_out), arg_ptr(&mut h)];
            self.drv.launch_kernel(self.k.embed_q4_1_lookup_t8, (((h as u32) + 255) / 256, 8, 1), (256, 1, 1), 0, s, &mut params)?;
        }

        // 2. Loop 0 (0..21) & Loop 1 (22..43)
        for loop_idx in 0..cfg.num_loops {
            let kv_base = loop_idx * cfg.num_layers;
            for il in 0..cfg.num_layers {
                let lw = &self.target_layers[il];
                let kv_l = kv_base + il;
                let k_i4_ptr = kv.k_int4_base + (kv_l * kv.kv_i4_layer_stride) as u64;
                let v_i4_ptr = kv.v_int4_base + (kv_l * kv.kv_i4_layer_stride) as u64;
                let k_sc_ptr = kv.k_sc_base + (kv_l * kv.kv_sc_layer_stride) as u64;
                let v_sc_ptr = kv.v_sc_base + (kv_l * kv.kv_sc_layer_stride) as u64;
                let (pmin_ptr, pmax_ptr, psc_ptr, upd_quest) = if loop_idx > 0 {
                    (kv.dummy_pmin, kv.dummy_pmax, kv.dummy_psc, false)
                } else {
                    (
                        kv.k_pmin_base + (il * kv.quest_pm_layer_stride) as u64,
                        kv.k_pmax_base + (il * kv.quest_pm_layer_stride) as u64,
                        kv.k_psc_base + (il * kv.quest_psc_layer_stride) as u64,
                        true,
                    )
                };

                // Pre-attn RMSNorm + Q8_1 (8 rows)
                {
                    let mut p_x = sc.h_m8;
                    let mut p_nw = lw.input_layernorm;
                    let mut p_o = sc.x_q8_3072_m8;
                    let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_nw), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
                    self.drv.launch_kernel(self.k.rmsnorm_q8_1_vec4, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                // Fused QKV TC T=8
                self.launch_qkv_tc_t8(lw.wq, lw.wk, lw.wv, sc.x_q8_3072_m8, sc.q_m8, sc.k_m8, sc.v_m8, 8)?;
                // RoPE + INT4 KV write + Quest update
                {
                    let mut p_q = sc.q_m8;
                    let mut p_k = sc.k_m8;
                    let mut p_v = sc.v_m8;
                    let mut p_rc = self.rope_cos;
                    let mut p_rs = self.rope_sin;
                    let mut p_ki4 = k_i4_ptr;
                    let mut p_vi4 = v_i4_ptr;
                    let mut p_ksc = k_sc_ptr;
                    let mut p_vsc = v_sc_ptr;
                    let mut p_pos = sc.d_pos;
                    let mut p_qrot = sc.q_rot_m8;
                    let mut params = [
                        arg_ptr(&mut p_q), arg_ptr(&mut p_k), arg_ptr(&mut p_v),
                        arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                        arg_ptr(&mut p_ki4), arg_ptr(&mut p_vi4), arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_pos), arg_ptr(&mut p_qrot), arg_ptr(&mut n_q), arg_ptr(&mut n_kv),
                    ];
                    self.drv.launch_kernel(self.k.rope_kv_int4_write_t8_parallel, ((8 * (n_q + n_kv)) as u32, 1, 1), (128, 1, 1), 0, s, &mut params)?;
                }
                // Red-Team CRITICAL #6 fix: Do NOT widen Quest super-page min/max bounds
                // with unverified speculative candidate keys before acceptance (rejected
                // candidates would permanently pollute k_pmin_i8 / k_pmax_i8).
                let _ = upd_quest;

                // Loop-0 Fast Quest Page Selection (using q_rot_m8[0]; skipped on odd cycles when quest_stride > 1!)
                let sel_pages = sc.sel_pages_loop0[il];
                let d_n_pages = sc.d_n_pages_loop0[il];
                if loop_idx == 0 && refresh_quest {
                    let mut p_qr = sc.q_rot_m8;
                    let mut p_pmn = pmin_ptr;
                    let mut p_pmx = pmax_ptr;
                    let mut p_psc = psc_ptr;
                    let mut p_pos = sc.d_pos;
                    let mut p_cs = sc.quest_cand_scores;
                    let mut p_ci = sc.quest_cand_ids;
                    let mut p1 = [
                        arg_ptr(&mut p_qr), arg_ptr(&mut p_pmn), arg_ptr(&mut p_pmx), arg_ptr(&mut p_psc),
                        arg_ptr(&mut p_pos), arg_ptr(&mut p_cs), arg_ptr(&mut p_ci),
                        arg_ptr(&mut n_kv), arg_ptr(&mut top_p), arg_ptr(&mut sink_p), arg_ptr(&mut local_p),
                    ];
                    self.drv.launch_kernel(self.k.quest_page_score_fast, (n_kv as u32, 16, 1), (256, 1, 1), 0, s, &mut p1)?;
                    let mut p_sp = sel_pages;
                    let mut p_np = d_n_pages;
                    let mut p2 = [
                        arg_ptr(&mut p_cs), arg_ptr(&mut p_ci), arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_sp), arg_ptr(&mut p_np),
                        arg_ptr(&mut top_p), arg_ptr(&mut sink_p), arg_ptr(&mut local_p),
                    ];
                    self.drv.launch_kernel(self.k.quest_page_merge_fast, (n_kv as u32, 1, 1), (32, 1, 1), 0, s, &mut p2)?;
                }

                // M=8 Causal Verification Attention -> x_q8_6144_m8 (Wave 7B 4.69x INT8 Tensor Core MMA!)
                if let (Some(f_tc_split), Some(f_tc_comb)) = (
                    self.k.gqa6_int4_verify_m8_tc_split,
                    self.k.gqa6_int4_verify_m8_tc_combine_q8_1,
                ) {
                    let mut p_qr = sc.q_rot_m8;
                    let mut p_ki4 = k_i4_ptr;
                    let mut p_vi4 = v_i4_ptr;
                    let mut p_ksc = k_sc_ptr;
                    let mut p_vsc = v_sc_ptr;
                    let mut p_sp = sel_pages;
                    let mut p_np = d_n_pages;
                    let mut p_pos = sc.d_pos;
                    let mut p_po = sc.v_partial_out;
                    let mut p_pm = sc.v_partial_m;
                    let mut p_pl = sc.v_partial_l;
                    let mut ps = [
                        arg_ptr(&mut p_qr),
                        arg_ptr(&mut p_ki4), arg_ptr(&mut p_vi4), arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_sp), arg_ptr(&mut p_np), arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl),
                        arg_ptr(&mut kq_scale), arg_ptr(&mut n_q), arg_ptr(&mut n_kv),
                        arg_ptr(&mut max_sel), arg_ptr(&mut n_splits),
                    ];
                    self.drv.launch_kernel(f_tc_split, (n_kv as u32, n_splits as u32, 1), (96, 1, 1), 0, s, &mut ps)?;

                    let mut p_oq8 = sc.x_q8_6144_m8;
                    let mut pc = [arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl), arg_ptr(&mut p_oq8), arg_ptr(&mut n_q), arg_ptr(&mut n_splits)];
                    self.drv.launch_kernel(f_tc_comb, (n_q as u32, 8, 1), (128, 1, 1), 0, s, &mut pc)?;
                } else {
                    let mut p_qr = sc.q_rot_m8;
                    let mut p_qi8 = sc.v_q_i8_4;
                    let mut p_qs = sc.v_q_sum8;
                    let mut p_qsc = sc.v_q_sc;
                    let mut pq = [arg_ptr(&mut p_qr), arg_ptr(&mut p_qi8), arg_ptr(&mut p_qs), arg_ptr(&mut p_qsc), arg_ptr(&mut kq_scale), arg_ptr(&mut n_q)];
                    self.drv.launch_kernel(self.k.gqa6_quant_q_i8_m8, (n_q as u32, 8, 1), (128, 1, 1), 0, s, &mut pq)?;

                    let mut p_ki4 = k_i4_ptr;
                    let mut p_vi4 = v_i4_ptr;
                    let mut p_ksc = k_sc_ptr;
                    let mut p_vsc = v_sc_ptr;
                    let mut p_sp = sel_pages;
                    let mut p_np = d_n_pages;
                    let mut p_pos = sc.d_pos;
                    let mut p_po = sc.v_partial_out;
                    let mut p_pm = sc.v_partial_m;
                    let mut p_pl = sc.v_partial_l;
                    let mut ps = [
                        arg_ptr(&mut p_qi8), arg_ptr(&mut p_qs), arg_ptr(&mut p_qsc),
                        arg_ptr(&mut p_ki4), arg_ptr(&mut p_vi4), arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_sp), arg_ptr(&mut p_np), arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl),
                        arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut max_sel), arg_ptr(&mut n_splits),
                    ];
                    self.drv.launch_kernel(self.k.gqa6_int4_verify_m8_split_v2, (n_kv as u32, n_splits as u32, 2), (192, 1, 1), 0, s, &mut ps)?;

                    let mut p_oq8 = sc.x_q8_6144_m8;
                    let mut pc = [arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl), arg_ptr(&mut p_oq8), arg_ptr(&mut n_q), arg_ptr(&mut n_splits)];
                    self.drv.launch_kernel(self.k.gqa6_int4_verify_m8_combine_q8_1, (n_q as u32, 8, 1), (128, 1, 1), 0, s, &mut pc)?;
                }

                // O_proj + residual add + Post-attn RMSNorm + Q8_1 (Fused Turbo d_ss when available!)
                if let (QuantW::Q4(q), Some(f_o), Some(f_rms)) = (lw.wo, self.k.turbo_q4_down_o_res, self.k.turbo_rmsnorm_from_ss) {
                    let (mut a, mut b, mut c) = (q.q4, q.sc, q.mn);
                    let mut p_x = sc.x_q8_6144_m8;
                    let mut p_res = sc.h_m8;
                    let mut p_ss = sc.d_ss_8;
                    let mut qd = cfg.q_dim();
                    let mut p1 = [
                        arg_ptr(&mut a), arg_ptr(&mut b), arg_ptr(&mut c),
                        arg_ptr(&mut p_x), arg_ptr(&mut p_res), arg_ptr(&mut p_ss),
                        arg_ptr(&mut h), arg_ptr(&mut qd), arg_ptr(&mut t8),
                    ];
                    self.drv.launch_kernel(f_o, (((h as u32) + 31) / 32, 1, 1), (64, 1, 1), 0, s, &mut p1)?;
                    let mut p_nw = lw.post_attn_layernorm;
                    let mut p_oq = sc.x_q8_3072_m8;
                    let mut p2 = [
                        arg_ptr(&mut p_res), arg_ptr(&mut p_nw), arg_ptr(&mut p_ss),
                        arg_ptr(&mut p_oq), arg_ptr(&mut h), arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(f_rms, (8, 1, 1), (256, 1, 1), 0, s, &mut p2)?;
                } else {
                    self.launch_gemv_tc_t8(lw.wo, sc.x_q8_6144_m8, sc.h_m8, h, cfg.q_dim(), 8, true)?;
                    {
                        let mut p_x = sc.h_m8;
                        let mut p_nw = lw.post_attn_layernorm;
                        let mut p_o = sc.x_q8_3072_m8;
                        let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_nw), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
                        self.drv.launch_kernel(self.k.rmsnorm_q8_1_vec4, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                }
                // MLP Gate+Up+SwiGLU+Q8 + Down+Res
                self.launch_gate_up_tc_t8(lw.wg, lw.wu, sc.x_q8_3072_m8, sc.mlp_q8_m8, 8)?;
                self.launch_gemv_tc_t8(lw.wd, sc.mlp_q8_m8, sc.h_m8, h, cfg.intermediate_size, 8, true)?;

                // Capture 5 target layer hidden states into target_feat_m8 [8, 5*3072]
                if let Some(slot) = cfg.target_layer_ids.iter().position(|&id| id == kv_l) {
                    let mut p_src = sc.h_m8;
                    let mut p_dst = sc.target_feat_m8;
                    let mut sl = slot as i32;
                    let mut nf = N_TARGET_FEATS as i32;
                    let mut params = [arg_ptr(&mut p_src), arg_ptr(&mut p_dst), arg_ptr(&mut sl), arg_ptr(&mut nf), arg_ptr(&mut h)];
                    self.drv.launch_kernel(self.k.scatter_target_feat_t8, (((h as u32 / 8) + 255) / 256, 8, 1), (256, 1, 1), 0, s, &mut params)?;
                }
            }

            // Final RMSNorm after Loop 0 & Loop 1
            {
                let mut p_x = sc.h_m8;
                let mut p_nw = self.final_norm;
                let mut p_o = sc.h_m8;
                let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_nw), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
                self.drv.launch_kernel(self.k.rmsnorm_bf16_nb, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
        }

        // 3. Fused Tensor Core LM-Head + Online Argmax -> argmax_m8 [8]
        {
            let mut p_x = sc.h_m8;
            let mut p_o = sc.x_q8_3072_m8;
            let mut n_blks = 8 * (h / 32);
            let mut is_bf16: i32 = 1;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_blks), arg_ptr(&mut is_bf16)];
            self.drv.launch_kernel(self.k.quantize_x_q8_1_nb, (((n_blks as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        let mut n_blocks = (cfg.vocab_size + 63) / 64;
        let mut v = cfg.vocab_size;
        let mut p_x = sc.x_q8_3072_m8;
        let mut p_bv = sc.lm_blk_vals;
        let mut p_bi = sc.lm_blk_ids;
        match self.lm_head {
            QuantW::Q4(q) => {
                let (mut a, mut b, mut c) = (q.q4, q.sc, q.mn);
                let mut p1 = [
                    arg_ptr(&mut a), arg_ptr(&mut b), arg_ptr(&mut c),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_bv), arg_ptr(&mut p_bi),
                    arg_ptr(&mut v), arg_ptr(&mut h), arg_ptr(&mut t8),
                ];
                self.drv.launch_kernel(self.k.q4_1_lm_argmax_stage1, (n_blocks as u32, 1, 1), (128, 1, 1), 0, s, &mut p1)?;
            }
            QuantW::Q3(q) => {
                let (mut a, mut b, mut c, mut d) = (q.lo2, q.hi1, q.sc, q.mn);
                let mut p1 = [
                    arg_ptr(&mut a), arg_ptr(&mut b), arg_ptr(&mut c), arg_ptr(&mut d),
                    arg_ptr(&mut p_x), arg_ptr(&mut p_bv), arg_ptr(&mut p_bi),
                    arg_ptr(&mut v), arg_ptr(&mut h), arg_ptr(&mut t8),
                ];
                self.drv.launch_kernel(self.k.q3_1_g64_lm_argmax_stage1, (n_blocks as u32, 1, 1), (128, 1, 1), 0, s, &mut p1)?;
            }
        }
        {
            let mut p_out = sc.argmax_m8;
            let mut out_i64: i32 = 0;
            let mut p2 = [arg_ptr(&mut p_bv), arg_ptr(&mut p_bi), arg_ptr(&mut p_out), arg_ptr(&mut n_blocks), arg_ptr(&mut out_i64)];
            self.drv.launch_kernel(self.k.lm_argmax_stage2, (8, 1, 1), (256, 1, 1), 0, s, &mut p2)?;
        }
        Ok(())
    }

    /// Stage C: Project M=8 Target Features -> 5L DFlash2 Context K/V + AcceptDecide + CommitCtxKV!
    fn enqueue_ctx_append_and_commit(&self) -> Result<(), String> {
        let s = self.stream;
        let cfg = &self.config;
        let sc = &self.sc;
        let mut h = cfg.hidden_size;
        let feat_dim = (N_TARGET_FEATS as i32) * h;
        let kv_dim = cfg.kv_dim();
        let mut eps = cfg.eps;
        let mut n_kv = cfg.n_head_kv;

        // 1. fc(target_feat_m8 [8, 15360]) -> df_ctx_h_8 [8, 3072] -> hidden_norm -> Q8_1
        {
            let mut p_x = sc.target_feat_m8;
            let mut p_o = sc.df_x_q8_15360_8;
            let mut n_blks = 8 * (feat_dim / 32);
            let mut is_bf16: i32 = 1;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_blks), arg_ptr(&mut is_bf16)];
            self.drv.launch_kernel(self.k.quantize_x_q8_1_nb, (((n_blks as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        self.launch_gemv_tc_t8(QuantW::Q4(self.df_fc), sc.df_x_q8_15360_8, sc.df_ctx_h_8, h, feat_dim, 8, false)?;
        {
            let mut p_x = sc.df_ctx_h_8;
            let mut p_w = self.df_hidden_norm;
            let mut p_o = sc.df_ctx_h_8;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o), arg_ptr(&mut h), arg_ptr(&mut eps)];
            self.drv.launch_kernel(self.k.rmsnorm_bf16_nb, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_x = sc.df_ctx_h_8;
            let mut p_o = sc.df_x_q8_3072_8;
            let mut n_blks = 8 * (h / 32);
            let mut is_bf16: i32 = 1;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_blks), arg_ptr(&mut is_bf16)];
            self.drv.launch_kernel(self.k.quantize_x_q8_1_nb, (((n_blks as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }

        // 2. 5L K/V projections + K-Norm/RoPE into df_ctx_k_5x8 / df_ctx_v_5x8
        let layer_bytes = (BLOCK_SIZE * (kv_dim as usize) * 2) as u64;
        for (l, lw) in self.df_layers.iter().enumerate() {
            let dst_k = sc.df_ctx_k_5x8 + (l as u64) * layer_bytes;
            let dst_v = sc.df_ctx_v_5x8 + (l as u64) * layer_bytes;
            self.launch_gemv_tc_t8(lw.wk, sc.df_x_q8_3072_8, sc.df_ctx_k_8, kv_dim, h, 8, false)?;
            {
                let mut p_k = sc.df_ctx_k_8;
                let mut p_kn = lw.k_norm;
                let mut p_rc = self.rope_cos;
                let mut p_rs = self.rope_sin;
                let mut p_pos = sc.d_pos;
                let mut p_ok = dst_k;
                let mut params = [
                    arg_ptr(&mut p_k), arg_ptr(&mut p_kn), arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                    arg_ptr(&mut p_pos), arg_ptr(&mut p_ok), arg_ptr(&mut eps), arg_ptr(&mut n_kv),
                ];
                self.drv.launch_kernel(self.k.fused_dflash2_knorm_rope_ctx_dpos_t8, (n_kv as u32, 8, 1), (128, 1, 1), 0, s, &mut params)?;
            }
            self.launch_gemv_tc_t8(lw.wv, sc.df_x_q8_3072_8, dst_v, kv_dim, h, 8, false)?;
        }

        // 3. GPU-only Exact Rejection Sampling + State Advance + Vectorized 5L Context KV Commit!
        {
            let mut p_blk = sc.d_block_ids_8;
            let mut p_arg = sc.argmax_m8;
            let mut p_pos = sc.d_pos;
            let mut p_cl = sc.d_df_ctx_len;
            let mut p_dfids = sc.df_ids_8;
            let mut p_ring = sc.d_out_ring;
            let mut p_ocnt = sc.d_out_count;
            let mut p_meta = sc.d_commit_meta;
            let mut ring_cap_i32 = self.ring_cap as i32;
            let mut max_dc = cfg.max_draft_ctx as i32;
            let mut eos = cfg.eos_token_id;
            let mut params = [
                arg_ptr(&mut p_blk), arg_ptr(&mut p_arg), arg_ptr(&mut p_pos), arg_ptr(&mut p_cl),
                arg_ptr(&mut p_dfids), arg_ptr(&mut p_ring), arg_ptr(&mut p_ocnt), arg_ptr(&mut p_meta),
                arg_ptr(&mut ring_cap_i32), arg_ptr(&mut max_dc), arg_ptr(&mut eos),
            ];
            self.drv.launch_kernel(self.k.dflash2_accept_decide, (1, 1, 1), (1, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_sk = sc.df_ctx_k_5x8;
            let mut p_sv = sc.df_ctx_v_5x8;
            let mut p_dk = self.kv.draft_k_base;
            let mut p_dv = self.kv.draft_v_base;
            let mut p_meta = sc.d_commit_meta;
            let mut max_dc = cfg.max_draft_ctx as i32;
            let mut kv_st = kv_dim;
            let mut params = [
                arg_ptr(&mut p_sk), arg_ptr(&mut p_sv), arg_ptr(&mut p_dk), arg_ptr(&mut p_dv),
                arg_ptr(&mut p_meta), arg_ptr(&mut max_dc), arg_ptr(&mut kv_st),
            ];
            self.drv.launch_kernel(self.k.dflash2_commit_ctx_kv, (cfg.df_num_layers as u32, 8, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        // 4. Red-Team CRITICAL-6 fix: 1-launch post-acceptance Quest super-page update
        //    over ONLY the accepted tokens `[d_pos - n_acc .. d_pos - 1]` across all 22 Quest layers!
        if let Some(f_quest_acc) = self.k.quest_update_accepted_all_layers {
            let mut p_ki4 = self.kv.k_int4_base;
            let mut p_ksc = self.kv.k_sc_base;
            let mut p_pmn = self.kv.k_pmin_base;
            let mut p_pmx = self.kv.k_pmax_base;
            let mut p_psc = self.kv.k_psc_base;
            let mut p_pos = sc.d_pos;
            let mut p_meta = sc.d_commit_meta;
            let mut host_n_acc: i32 = 0;
            let mut max_ctx_i32 = cfg.max_ctx as i32;
            let mut max_pages_i32 = ((cfg.max_ctx + 31) / 32) as i32;
            let mut n_kv_i32 = n_kv;
            let mut params = [
                arg_ptr(&mut p_ki4), arg_ptr(&mut p_ksc),
                arg_ptr(&mut p_pmn), arg_ptr(&mut p_pmx), arg_ptr(&mut p_psc),
                arg_ptr(&mut p_pos), arg_ptr(&mut p_meta), arg_ptr(&mut host_n_acc),
                arg_ptr(&mut max_ctx_i32), arg_ptr(&mut max_pages_i32), arg_ptr(&mut n_kv_i32),
            ];
            self.drv.launch_kernel(
                f_quest_acc,
                (n_kv as u32, cfg.num_layers as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Capture ONE SINGLE fused CUDAGraph (`graph_cycle_m8`) executing `unroll_cycles` (1 or 4)
    /// consecutive autonomous speculative cycles (`Draft -> Verify M=8 TC -> CtxAppend -> Accept -> Commit`)!
    pub fn capture_cycle_graph(&mut self, unroll_cycles: usize) -> Result<(), String> {
        let u = unroll_cycles.max(1);
        if self.cycle_graphs.contains_key(&u) {
            return Ok(());
        }
        self.reset_state()?;
        for _ in 0..2 {
            self.reset_state()?;
            self.enqueue_draft_block8()?;
            self.enqueue_verify_m8(true)?;
            self.enqueue_ctx_append_and_commit()?;
            self.drv.stream_synchronize(self.stream)?;
        }

        self.reset_state()?;
        self.drv.stream_synchronize(self.stream)?;
        self.drv
            .stream_begin_capture(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let q_stride = self.config.quest_stride.max(1);
        for c_idx in 0..u {
            self.enqueue_draft_block8()?;
            self.enqueue_verify_m8(c_idx % q_stride == 0)?;
            self.enqueue_ctx_append_and_commit()?;
        }
        let graph = self.drv.stream_end_capture(self.stream)?;
        let exec = self.drv.graph_instantiate(graph)?;
        self.drv.stream_synchronize(self.stream)?;
        self.reset_state()?;
        self.cycle_graphs.insert(u, (graph, exec));
        Ok(())
    }

    /// Capture Verify+CtxAppend+Commit ONLY graph (skips `graph_draft_block8` = `-3.6 ms/cycle` on Suffix-Trie hit!).
    pub fn capture_verify_commit_graph(&mut self) -> Result<(), String> {
        if self.verify_commit_graph.is_some() {
            return Ok(());
        }
        self.reset_state()?;
        for _ in 0..2 {
            self.reset_state()?;
            self.enqueue_verify_m8(true)?;
            self.enqueue_ctx_append_and_commit()?;
            self.drv.stream_synchronize(self.stream)?;
        }
        self.reset_state()?;
        self.drv.stream_synchronize(self.stream)?;
        self.drv
            .stream_begin_capture(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        self.enqueue_verify_m8(true)?;
        self.enqueue_ctx_append_and_commit()?;
        let graph = self.drv.stream_end_capture(self.stream)?;
        let exec = self.drv.graph_instantiate(graph)?;
        self.drv.stream_synchronize(self.stream)?;
        self.reset_state()?;
        self.verify_commit_graph = Some((graph, exec));
        Ok(())
    }

    /// Hybrid `< 2 us` Suffix-Trie (`n=8..3`) + DFlash2 speculative decode:
    /// on suffix hit (`>= 3` continuation tokens), skips `graph_draft_block8` (`-3.6 ms/cyc`)
    /// and replays `verify_commit_graph` directly!
    pub fn generate_cycles_hybrid_suffix(
        &mut self,
        start_anchor: i32,
        start_pos: i32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        seed_history: &[i32],
    ) -> Result<HybridSuffixStats, String> {
        self.capture_cycle_graph(1)?;
        self.capture_verify_commit_graph()?;
        let exec_full = self.cycle_graphs[&1].1;
        let exec_vc = self.verify_commit_graph.ok_or("verify_commit_graph missing")?.1;

        let mut init_df = [self.config.mask_token_id; BLOCK_SIZE];
        init_df[0] = start_anchor;
        self.write_i32_slice(self.sc.df_ids_8, &init_df)?;
        self.write_i32_slice(self.sc.d_pos, &[start_pos])?;
        self.write_i32_slice(self.sc.d_out_count, &[0])?;
        self.write_i32_slice(self.sc.d_commit_meta, &[0, 0, 0])?;
        self.drv.stream_synchronize(self.stream)?;

        let mut history: Vec<i32> = Vec::with_capacity(seed_history.len() + max_new_tokens + 8);
        history.extend_from_slice(seed_history);
        history.push(start_anchor);
        let mut trie = DFlash2SuffixTrie::new(3, 8);
        if history.len() > 1 {
            trie.index_prefix(&history[..history.len() - 1]);
        }

        let target_spec = max_new_tokens.saturating_sub(1).min(self.ring_cap - 32);
        let ev0 = self.drv.event_create()?;
        let ev1 = self.drv.event_create()?;
        let t_wall0 = Instant::now();
        self.drv.event_record(ev0, self.stream)?;

        let mut cycles = 0usize;
        let mut suffix_hits = 0usize;
        let mut dflash_hits = 0usize;
        let mut host_submit_ns = 0u128;
        let mut out_cnt = 0usize;
        let mut cur_anchor = start_anchor;
        let mut df_buf = [self.config.mask_token_id; BLOCK_SIZE];

        while out_cnt < target_spec {
            let ts = Instant::now();
            if let Some(d7) = trie.match_draft7(&history, self.config.mask_token_id) {
                df_buf[0] = cur_anchor;
                for i in 0..(BLOCK_SIZE - 1) {
                    df_buf[i + 1] = d7[i];
                }
                self.write_i32_slice(self.sc.df_ids_8, &df_buf)?;
                self.drv.graph_launch(exec_vc, self.stream)?;
                suffix_hits += 1;
            } else {
                self.drv.graph_launch(exec_full, self.stream)?;
                dflash_hits += 1;
            }
            host_submit_ns += ts.elapsed().as_nanos();
            cycles += 1;

            let meta = self.read_i32_vec(self.sc.d_commit_meta, 3)?;
            let cnt_v = self.read_i32_vec(self.sc.d_out_count, 1)?;
            let new_cnt = cnt_v[0] as usize;
            if new_cnt > out_cnt {
                let delta = new_cnt - out_cnt;
                let emitted = self.read_i32_vec(self.sc.d_out_ring + (out_cnt * 4) as u64, delta)?;
                for &tok in &emitted {
                    trie.index_at(&history, history.len());
                    history.push(tok);
                    cur_anchor = tok;
                }
                out_cnt = new_cnt;
            }
            if stop_on_eos && meta[2] != 0 {
                break;
            }
            if (start_pos as usize) + out_cnt + BLOCK_SIZE >= self.config.max_ctx {
                break;
            }
        }

        self.drv.event_record(ev1, self.stream)?;
        self.drv.event_synchronize(ev1)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev0, ev1)? as f64;
        self.drv.event_destroy(ev0)?;
        self.drv.event_destroy(ev1)?;

        let raw_emitted = self.read_i32_vec(self.sc.d_out_ring, out_cnt)?;
        let mut gen_ids = Vec::with_capacity(1 + out_cnt);
        gen_ids.push(start_anchor);
        for &t in &raw_emitted {
            gen_ids.push(t);
            if gen_ids.len() >= max_new_tokens || (stop_on_eos && t == self.config.eos_token_id) {
                break;
            }
        }
        let spec_toks = gen_ids.len().saturating_sub(1).max(1);
        Ok(HybridSuffixStats {
            gen: DFlash2GenResult {
                generated_ids: gen_ids,
                cycles,
                tau: (out_cnt as f64) / (cycles.max(1) as f64),
                gpu_ms,
                wall_ms,
                tok_s_gpu: (spec_toks as f64) / (gpu_ms / 1000.0).max(1e-9),
                tok_s_wall: (spec_toks as f64) / (wall_ms / 1000.0).max(1e-9),
                host_us_per_cycle: (host_submit_ns as f64 / 1000.0) / (cycles.max(1) as f64),
            },
            suffix_hits,
            dflash_hits,
        })
    }

    /// Run `max_new_tokens` speculative decode using `U=unroll_cycles` (1 or 4) autonomous CUDAGraph!
    pub fn generate_cycles(
        &mut self,
        start_anchor: i32,
        start_pos: i32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        unroll_cycles: usize,
    ) -> Result<DFlash2GenResult, String> {
        let u = unroll_cycles.max(1);
        self.capture_cycle_graph(u)?;
        let exec = self.cycle_graphs[&u].1;

        let mut init_df = [self.config.mask_token_id; BLOCK_SIZE];
        init_df[0] = start_anchor;
        self.write_i32_slice(self.sc.df_ids_8, &init_df)?;
        self.write_i32_slice(self.sc.d_pos, &[start_pos])?;
        self.write_i32_slice(self.sc.d_out_count, &[0])?;
        self.write_i32_slice(self.sc.d_commit_meta, &[0, 0, 0])?;
        self.drv.stream_synchronize(self.stream)?;

        // Red-Team HIGH #2 fix: reserve >= u * BLOCK_SIZE (min 64) ring headroom
        // so U=8 (up to 64 emitted tokens/launch) can never overflow d_out_ring.
        let headroom = (u * BLOCK_SIZE).max(64);
        let target_spec = max_new_tokens.saturating_sub(1).min(self.ring_cap.saturating_sub(headroom));
        let ev0 = self.drv.event_create()?;
        let ev1 = self.drv.event_create()?;
        let t_wall0 = Instant::now();
        self.drv.event_record(ev0, self.stream)?;

        let mut cycles = 0usize;
        let mut launches = 0usize;
        let mut host_submit_ns = 0u128;
        let mut out_cnt = 0usize;

        while out_cnt < target_spec && out_cnt + u * BLOCK_SIZE <= self.ring_cap {
            let ts = Instant::now();
            self.drv.graph_launch(exec, self.stream)?;
            host_submit_ns += ts.elapsed().as_nanos();
            launches += 1;
            cycles += u;

            let meta = self.read_i32_vec(self.sc.d_commit_meta, 3)?;
            let cnt_v = self.read_i32_vec(self.sc.d_out_count, 1)?;
            out_cnt = cnt_v[0] as usize;
            if stop_on_eos && meta[2] != 0 {
                break;
            }
            if (start_pos as usize) + out_cnt + u * BLOCK_SIZE >= self.config.max_ctx {
                break;
            }
        }

        self.drv.event_record(ev1, self.stream)?;
        self.drv.event_synchronize(ev1)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev0, ev1)? as f64;
        self.drv.event_destroy(ev0)?;
        self.drv.event_destroy(ev1)?;

        let raw_emitted = self.read_i32_vec(self.sc.d_out_ring, out_cnt)?;
        let mut gen_ids = Vec::with_capacity(1 + out_cnt);
        gen_ids.push(start_anchor);
        for &t in &raw_emitted {
            gen_ids.push(t);
            if gen_ids.len() >= max_new_tokens || (stop_on_eos && t == self.config.eos_token_id) {
                break;
            }
        }
        let spec_toks = gen_ids.len().saturating_sub(1).max(1);
        Ok(DFlash2GenResult {
            generated_ids: gen_ids,
            cycles,
            tau: (out_cnt as f64) / (cycles.max(1) as f64),
            gpu_ms,
            wall_ms,
            tok_s_gpu: (spec_toks as f64) / (gpu_ms / 1000.0).max(1e-9),
            tok_s_wall: (spec_toks as f64) / (wall_ms / 1000.0).max(1e-9),
            host_us_per_cycle: (host_submit_ns as f64 / 1000.0) / (launches.max(1) as f64),
        })
    }

    /// Seed target 44L INT4 KV + 22L Quest up to `target_ctx` (< 50 ms at 128K!) for context-sweep benchmarking.
    pub fn seed_kv_context(&self, target_ctx: usize) -> Result<(), String> {
        let ctx_eff = target_ctx.min(self.config.max_ctx.saturating_sub(64));
        self.reset_state()?;
        if ctx_eff == 0 {
            return Ok(());
        }
        let n_kv = self.config.n_head_kv as usize;
        let hd = self.config.head_dim as usize;
        let bytes_i4 = ctx_eff * n_kv * (hd / 2);
        let n_u32 = (bytes_i4 / 4) as i32;
        let elems_sc = (ctx_eff * n_kv * (hd / 32)) as i32;
        let s = self.stream;

        let mut n = n_u32;
        let mut pk0 = self.kv.k_int4_base;
        let mut sk: u32 = 0x1234_5678;
        let mut p_k = [arg_ptr(&mut pk0), arg_ptr(&mut sk), arg_ptr(&mut n)];
        self.drv.launch_kernel(self.k.seed_kv_i4_layer0, (((n_u32 as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut p_k)?;
        let mut pv0 = self.kv.v_int4_base;
        let mut sv: u32 = 0x8765_4321;
        let mut p_v = [arg_ptr(&mut pv0), arg_ptr(&mut sv), arg_ptr(&mut n)];
        self.drv.launch_kernel(self.k.seed_kv_i4_layer0, (((n_u32 as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut p_v)?;

        let mut val_fp16: u32 = 0x291F;
        let mut nsc = elems_sc;
        let mut pks0 = self.kv.k_sc_base;
        let mut p1 = [arg_ptr(&mut pks0), arg_ptr(&mut val_fp16), arg_ptr(&mut nsc)];
        self.drv.launch_kernel(self.k.fill_u16_pattern, (((elems_sc as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
        let mut pvs0 = self.kv.v_sc_base;
        let mut p2 = [arg_ptr(&mut pvs0), arg_ptr(&mut val_fp16), arg_ptr(&mut nsc)];
        self.drv.launch_kernel(self.k.fill_u16_pattern, (((elems_sc as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut p2)?;

        let bytes_sc = (elems_sc as usize) * 2;
        for kv_l in 1..self.config.num_kv_layers() {
            let oi = (kv_l * self.kv.kv_i4_layer_stride) as u64;
            let os = (kv_l * self.kv.kv_sc_layer_stride) as u64;
            self.drv.memcpy_dtod_async(self.kv.k_int4_base + oi, self.kv.k_int4_base, bytes_i4, s)?;
            self.drv.memcpy_dtod_async(self.kv.v_int4_base + oi, self.kv.v_int4_base, bytes_i4, s)?;
            self.drv.memcpy_dtod_async(self.kv.k_sc_base + os, self.kv.k_sc_base, bytes_sc, s)?;
            self.drv.memcpy_dtod_async(self.kv.v_sc_base + os, self.kv.v_sc_base, bytes_sc, s)?;
        }

        let n_pages = (ctx_eff + 31) / 32;
        let mut p_k0 = self.kv.k_int4_base;
        let mut p_ksc0 = self.kv.k_sc_base;
        let mut p_pmn0 = self.kv.k_pmin_base;
        let mut p_pmx0 = self.kv.k_pmax_base;
        let mut p_psc0 = self.kv.k_psc_base;
        let mut ntok = ctx_eff as i32;
        let mut nhkv = self.config.n_head_kv;
        let mut pb = [
            arg_ptr(&mut p_k0), arg_ptr(&mut p_ksc0), arg_ptr(&mut p_pmn0),
            arg_ptr(&mut p_pmx0), arg_ptr(&mut p_psc0), arg_ptr(&mut ntok), arg_ptr(&mut nhkv),
        ];
        self.drv.launch_kernel(self.k.build_quest_pages_from_k_int4, (n_pages as u32, nhkv as u32, 1), (128, 1, 1), 0, s, &mut pb)?;

        let pm_bytes = n_pages * n_kv * hd;
        let psc_bytes = n_pages * n_kv * 2;
        for ql in 1..self.config.num_layers {
            let opm = (ql * self.kv.quest_pm_layer_stride) as u64;
            let ops = (ql * self.kv.quest_psc_layer_stride) as u64;
            self.drv.memcpy_dtod_async(self.kv.k_pmin_base + opm, self.kv.k_pmin_base, pm_bytes, s)?;
            self.drv.memcpy_dtod_async(self.kv.k_pmax_base + opm, self.kv.k_pmax_base, pm_bytes, s)?;
            self.drv.memcpy_dtod_async(self.kv.k_psc_base + ops, self.kv.k_psc_base, psc_bytes, s)?;
        }
        self.drv.stream_synchronize(s)?;
        self.write_i32_slice(self.sc.d_pos, &[ctx_eff as i32])?;
        Ok(())
    }

    /// Upload post-prefill target KV + Quest + DFlash2 Context KV snapshot for 0-diff parity verification!
    pub fn load_and_restore_ref_state(&self, model_dir: &Path) -> Result<(i32, i32, Vec<i32>, String), String> {
        let (kv_map, tensors) = parse_manifest(&model_dir.join("ref_manifest.txt"))?;
        let anchor_tok = kv_i32(&kv_map, "anchor_tok", 1);
        let start_pos = kv_i32(&kv_map, "start_pos", 0);
        let df_ctx_len = kv_i32(&kv_map, "df_ctx_len", 0);
        let py_tok_s = kv_map.get("py_tok_s").cloned().unwrap_or_else(|| "N/A".to_string());
        let ref_tokens: Vec<i32> = kv_map
            .get("ref_tokens")
            .ok_or("Missing ref_tokens in ref_manifest.txt")?
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();

        let raw = std::fs::read(model_dir.join("ref_state.bin"))
            .map_err(|e| format!("Failed to read ref_state.bin: {}", e))?;
        let upload = |name: &str, dst: CUdeviceptr| -> Result<(), String> {
            let &(off, len) = tensors
                .get(name)
                .ok_or_else(|| format!("Missing ref tensor `{}`", name))?;
            self.drv.memcpy_htod(dst, &raw[off..off + len])
        };

        for kv_l in 0..self.config.num_kv_layers() {
            let oi = (kv_l * self.kv.kv_i4_layer_stride) as u64;
            let os = (kv_l * self.kv.kv_sc_layer_stride) as u64;
            upload(&format!("k_i4.{}", kv_l), self.kv.k_int4_base + oi)?;
            upload(&format!("v_i4.{}", kv_l), self.kv.v_int4_base + oi)?;
            upload(&format!("k_sc.{}", kv_l), self.kv.k_sc_base + os)?;
            upload(&format!("v_sc.{}", kv_l), self.kv.v_sc_base + os)?;
        }
        for ql in 0..self.config.num_layers {
            let opm = (ql * self.kv.quest_pm_layer_stride) as u64;
            let ops = (ql * self.kv.quest_psc_layer_stride) as u64;
            upload(&format!("k_pmin.{}", ql), self.kv.k_pmin_base + opm)?;
            upload(&format!("k_pmax.{}", ql), self.kv.k_pmax_base + opm)?;
            upload(&format!("k_psc.{}", ql), self.kv.k_psc_base + ops)?;
        }
        for l in 0..self.config.df_num_layers {
            let od = (l * self.kv.draft_kv_layer_stride) as u64;
            upload(&format!("draft_k.{}", l), self.kv.draft_k_base + od)?;
            upload(&format!("draft_v.{}", l), self.kv.draft_v_base + od)?;
        }

        self.write_i32_slice(self.sc.d_pos, &[start_pos])?;
        self.write_i32_slice(self.sc.d_df_ctx_len, &[df_ctx_len])?;
        self.drv.stream_synchronize(self.stream)?;
        Ok((anchor_tok, start_pos, ref_tokens, py_tok_s))
    }
}

impl Drop for NanbeigeDFlash2RustEngine {
    fn drop(&mut self) {
        let _ = self.drv.stream_synchronize(self.stream);
        for (_, (g, e)) in self.cycle_graphs.drain() {
            let _ = self.drv.graph_exec_destroy(e);
            let _ = self.drv.graph_destroy(g);
        }
        if let Some((g, e)) = self.verify_commit_graph.take() {
            let _ = self.drv.graph_exec_destroy(e);
            let _ = self.drv.graph_destroy(g);
        }
        for &p in &self.sc.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &p in &self.kv.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        let _ = self.drv.mem_free(self.weights_base);
        let _ = self.drv.module_unload(self.m_aux);
        if let Some(m) = self.m_shortlist {
            let _ = self.drv.module_unload(m);
        }
        if let Some(m) = self.m_df_turbo {
            let _ = self.drv.module_unload(m);
        }
        if let Some(m) = self.m_turbo {
            let _ = self.drv.module_unload(m);
        }
        if let Some(m) = self.m_superfuse {
            let _ = self.drv.module_unload(m);
        }
        if let Some(m) = self.m_attn_tc {
            let _ = self.drv.module_unload(m);
        }
        let _ = self.drv.module_unload(self.m_lm);
        let _ = self.drv.module_unload(self.m_fc);
        let _ = self.drv.module_unload(self.m_m8);
        let _ = self.drv.module_unload(self.m_w4);
        let _ = self.drv.module_unload(self.m_base);
        let _ = self.drv.stream_destroy(self.stream);
        let _ = self.drv.ctx_destroy(self.ctx);
    }
}
