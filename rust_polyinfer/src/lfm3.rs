//! Pure Native Rust LFM3-1.7B (`alien_v8_bitplane_lop3`) Inference Runtime.
//!
//! Zero Python, zero PyTorch, zero external crates — direct `nvcuda.dll` CUDA Driver API
//! executing the exact 24-layer Hybrid Conv/GQA + 2-bit BitPlane-LOP3 FFN + Coarse-to-Fine
//! LM-Head + U=16/U=32 Autonomous GPU-Feedback CUDAGraph decode loop.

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

#[path = "lfm3_suffix_m5.rs"]
pub mod suffix_m5;
#[path = "lfm3_suffix_m8.rs"]
pub mod suffix_m8;

pub const NUM_LAYERS: usize = 24;
pub const NUM_CONV_LAYERS: usize = 13;
pub const NUM_FULL_LAYERS: usize = 6;
pub const NUM_SLIDING_LAYERS: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerKind {
    Conv,
    FullAttn,
    SlidingAttn,
}

#[derive(Clone, Debug)]
pub struct Lfm3Config {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_layers: usize,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub conv_l_cache: i32,
    pub sliding_window: i32,
    pub block_size: i32,
    pub max_seq_len: i32,
    pub norm_eps: f32,
    pub cascaded_gate_thresh: f32,
    pub outer_gate_thresh: f32,
    pub use_poly_swiglu: i32,
    pub layer_kinds: Vec<LayerKind>,
}

impl Default for Lfm3Config {
    fn default() -> Self {
        use LayerKind::*;
        Self {
            vocab_size: 128000,
            hidden_size: 2048,
            intermediate_size: 7680,
            num_layers: 24,
            num_q_heads: 16,
            num_kv_heads: 4,
            head_dim: 128,
            conv_l_cache: 7,
            sliding_window: 256,
            block_size: 16,
            max_seq_len: 1024,
            norm_eps: 1e-5,
            cascaded_gate_thresh: 0.15,
            outer_gate_thresh: 0.06,
            use_poly_swiglu: 1,
            layer_kinds: vec![
                Conv, Conv, FullAttn, Conv, SlidingAttn, Conv, FullAttn, Conv, SlidingAttn, Conv,
                FullAttn, Conv, SlidingAttn, Conv, FullAttn, Conv, SlidingAttn, Conv, FullAttn,
                Conv, SlidingAttn, Conv, FullAttn, Conv,
            ],
        }
    }
}

struct KernelSet {
    fused_embed_rope_gather_b1: CUfunction,
    zero_int32: CUfunction,
    rmsnorm_bf16_vec8: CUfunction,
    fused_conv_inproj_shortconv_l7_w4a16: CUfunction,
    fused_conv_ampere: Option<CUfunction>,
    fused_conv_sparse: Option<CUfunction>,
    fused_conv_sparse_w3: Option<CUfunction>,
    int4_gemv_bf16_b1_k2048: CUfunction,
    int4_gemv_ampere: Option<CUfunction>,
    sandwich_norm_residual_b1_2048: CUfunction,
    fused_qk_norm_partial_rope_kv_write_int8: CUfunction,
    fused_paged_gqa_decode_gated_int8_d128: CUfunction,
    fused_paged_gqa4_splitk_dp4a_stage1: Option<CUfunction>,
    fused_paged_gqa4_splitk_reduce_gated: Option<CUfunction>,
    fused_paged_gqa4_quest_scout: Option<CUfunction>,
    fused_paged_gqa4_quest_topk: Option<CUfunction>,
    fused_paged_gqa4_quest_attend_stage1: Option<CUfunction>,
    cascaded_w1_hi_scout_2bit_lop3: CUfunction,
    fused_w1_lo_refine_w3_w4a16: CUfunction,
    fused_bitplane_1pass: Option<CUfunction>,
    ktransposed_sparse_w2_stage1: CUfunction,
    ktransposed_sparse_w2_sandwich_epilogue: CUfunction,
    c2f_proj_128_b1: CUfunction,
    coarse_lm_head_r128_top2: CUfunction,
    fine_lm_head_768: CUfunction,
    argmax_768_cand: CUfunction,
    advance_b1_decode_state_gpu: CUfunction,
}

impl KernelSet {
    fn load(
        drv: &CudaDriver,
        module: CUmodule,
        module_bp1: Option<CUmodule>,
        module_ampere: Option<CUmodule>,
        module_v9: Option<CUmodule>,
    ) -> Result<Self, String> {
        let fused_bitplane_1pass = if let Some(m1) = module_bp1 {
            Some(drv.module_get_function(m1, "fused_bitplane_w1_hi_lo_w3_1pass_w4a16_kernel")?)
        } else {
            None
        };
        let (fused_conv_ampere, int4_gemv_ampere) = if let Some(ma) = module_ampere {
            (
                Some(drv.module_get_function(ma, "fused_conv_inproj_shortconv_l7_ampere_w4a16_kernel")?),
                Some(drv.module_get_function(ma, "int4_gemv_bf16_b1_k2048_ampere_kernel")?),
            )
        } else {
            (None, None)
        };
        let fused_conv_sparse = if let Some(mv9) = module_v9 {
            Some(drv.module_get_function(mv9, "fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel")?)
        } else {
            None
        };
        let fused_conv_sparse_w3 = if let Some(mv9) = module_v9 {
            drv.module_get_function(mv9, "fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel").ok()
        } else {
            None
        };
        Ok(Self {
            fused_embed_rope_gather_b1: drv
                .module_get_function(module, "fused_embed_rope_gather_b1_kernel")?,
            zero_int32: drv.module_get_function(module, "zero_int32_kernel")?,
            rmsnorm_bf16_vec8: drv.module_get_function(module, "rmsnorm_bf16_vec8_kernel")?,
            fused_conv_inproj_shortconv_l7_w4a16: drv
                .module_get_function(module, "fused_conv_inproj_shortconv_l7_w4a16_kernel")?,
            fused_conv_ampere,
            fused_conv_sparse,
            fused_conv_sparse_w3,
            int4_gemv_bf16_b1_k2048: drv
                .module_get_function(module, "int4_gemv_bf16_b1_k2048_kernel")?,
            int4_gemv_ampere,
            sandwich_norm_residual_b1_2048: drv
                .module_get_function(module, "sandwich_norm_residual_b1_2048_kernel")?,
            fused_qk_norm_partial_rope_kv_write_int8: drv.module_get_function(
                module,
                "fused_qk_norm_partial_rope_kv_write_int8_kernel",
            )?,
            fused_paged_gqa_decode_gated_int8_d128: drv
                .module_get_function(module, "fused_paged_gqa_decode_gated_int8_d128_kernel")?,
            fused_paged_gqa4_splitk_dp4a_stage1: drv
                .module_get_function(module, "fused_paged_gqa4_splitk_dp4a_int8_d128_stage1_kernel")
                .ok(),
            fused_paged_gqa4_splitk_reduce_gated: drv
                .module_get_function(module, "fused_paged_gqa4_splitk_reduce_gated_kernel")
                .ok(),
            fused_paged_gqa4_quest_scout: drv
                .module_get_function(module, "fused_paged_gqa4_quest_scout_kernel")
                .ok(),
            fused_paged_gqa4_quest_topk: drv
                .module_get_function(module, "fused_paged_gqa4_quest_topk_kernel")
                .ok(),
            fused_paged_gqa4_quest_attend_stage1: drv
                .module_get_function(module, "fused_paged_gqa4_quest_attend_dp4a_int8_d128_stage1_kernel")
                .ok(),
            cascaded_w1_hi_scout_2bit_lop3: drv
                .module_get_function(module, "cascaded_w1_hi_scout_2bit_lop3_kernel")?,
            fused_w1_lo_refine_w3_w4a16: drv
                .module_get_function(module, "fused_w1_lo_refine_w3_w4a16_kernel")?,
            fused_bitplane_1pass,
            ktransposed_sparse_w2_stage1: drv
                .module_get_function(module, "ktransposed_sparse_w2_stage1_kernel")?,
            ktransposed_sparse_w2_sandwich_epilogue: drv
                .module_get_function(module, "ktransposed_sparse_w2_sandwich_epilogue_kernel")?,
            c2f_proj_128_b1: drv.module_get_function(module, "c2f_proj_128_b1_kernel")?,
            coarse_lm_head_r128_top2: drv
                .module_get_function(module, "coarse_lm_head_r128_top2_kernel")?,
            fine_lm_head_768: drv.module_get_function(module, "fine_lm_head_768_kernel")?,
            argmax_768_cand: drv.module_get_function(module, "argmax_768_cand_kernel")?,
            advance_b1_decode_state_gpu: drv
                .module_get_function(module, "advance_b1_decode_state_gpu_kernel")?,
        })
    }
}

#[derive(Clone, Copy)]
struct Int4Weight {
    qw: CUdeviceptr,
    sc: CUdeviceptr,
    zr: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct BitplaneLop3Weights {
    w1_hi: CUdeviceptr,
    w1_lo: CUdeviceptr,
    w1_sc: CUdeviceptr,
    w1_zr: CUdeviceptr,
    w3_qw: CUdeviceptr,
    w3_sc: CUdeviceptr,
    w3_zr: CUdeviceptr,
    w2_t_qw: CUdeviceptr,
    w2_t_sc: CUdeviceptr,
    w2_t_zr: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct W3SplitWeight {
    q_lo: CUdeviceptr,
    q_hi: CUdeviceptr,
    sc: CUdeviceptr,
    zr: CUdeviceptr,
}

enum OpWeights {
    Conv {
        conv_idx: usize,
        conv_weight: CUdeviceptr,
        in_proj: Int4Weight,
        in_proj_w3: Option<W3SplitWeight>,
        out_proj: Int4Weight,
        out_proj_t: Option<Int4Weight>,
        conv_thresh: f32,
    },
    Attn {
        is_sliding: bool,
        kv_idx: usize,
        q_norm: CUdeviceptr,
        k_norm: CUdeviceptr,
        qkvg: Int4Weight,
        o_proj: Int4Weight,
    },
}

struct LayerWeights {
    operator_norm: CUdeviceptr,
    post_operator_norm: CUdeviceptr,
    ffn_norm: CUdeviceptr,
    post_ffn_norm: CUdeviceptr,
    op: OpWeights,
    bp: BitplaneLop3Weights,
}

struct C2fLmHeadWeights {
    v_proj: CUdeviceptr,
    u_qw: CUdeviceptr,
    u_sc: CUdeviceptr,
    u_zr: CUdeviceptr,
    full_qw: CUdeviceptr,
    full_sc: CUdeviceptr,
    full_zr: CUdeviceptr,
    perm_ids: CUdeviceptr, // 0 if unused
}

struct ScratchBuffers {
    h_buf: CUdeviceptr,             // (1, 2048) BF16
    h_norm_buf: CUdeviceptr,        // (1, 2048) BF16
    op_tmp_buf: CUdeviceptr,        // (1, 2048) BF16
    gemv_2048_tmp: CUdeviceptr,     // (1, 2048) BF16
    qkvg_buf: CUdeviceptr,          // (1, 3088) BF16
    q_rot_buf: CUdeviceptr,         // (1, 16, 128) BF16
    gate_buf: CUdeviceptr,          // (1, 16) BF16
    fcos_buf: CUdeviceptr,          // (1, 128) FP32
    fsin_buf: CUdeviceptr,          // (1, 128) FP32
    scos_buf: CUdeviceptr,          // (1, 128) FP32
    ssin_buf: CUdeviceptr,          // (1, 128) FP32
    next_op_norm_buf: CUdeviceptr,  // (1, 2048) BF16
    casc_x_norm: CUdeviceptr,       // (1, 2048) BF16
    casc_active_ids: CUdeviceptr,   // (7680,) int32
    casc_active_act: CUdeviceptr,   // (7680,) BF16
    casc_active_count: CUdeviceptr, // (1,) int32
    bp_msb_partial: CUdeviceptr,    // (7680,) FP32
    w2_partial_out: CUdeviceptr,    // (14, 2048) FP32
    c2f_q_buf: CUdeviceptr,         // (1, 128) BF16
    c2f_q_partial: CUdeviceptr,     // (16, 128) FP32
    c2f_done_cnt: CUdeviceptr,      // (1,) int32
    c2f_cand_ids: CUdeviceptr,      // (1, 512) int32
    c2f_cand_scores: CUdeviceptr,   // (1, 768) FP32
    next_tok_buf: CUdeviceptr,      // (1,) int64
    g_token_ids: CUdeviceptr,       // (1,) int64
    g_out_tokens: CUdeviceptr,      // (max_unroll,) int64
    all_allocs: Vec<CUdeviceptr>,
}

struct KvConvCache {
    num_full_blocks: usize,
    num_sliding_blocks: usize,
    max_blocks_per_seq: usize,
    full_k_i8: Vec<CUdeviceptr>,     // 6 x (num_full_blocks, 16, 4, 128) int8
    full_v_i8: Vec<CUdeviceptr>,     // 6 x (num_full_blocks, 16, 4, 128) int8
    full_k_sc: Vec<CUdeviceptr>,     // 6 x (num_full_blocks, 16, 4) BF16
    full_v_sc: Vec<CUdeviceptr>,     // 6 x (num_full_blocks, 16, 4) BF16
    sliding_k_i8: Vec<CUdeviceptr>,  // 5 x (num_sliding_blocks, 16, 4, 128) int8
    sliding_v_i8: Vec<CUdeviceptr>,  // 5 x (num_sliding_blocks, 16, 4, 128) int8
    sliding_k_sc: Vec<CUdeviceptr>,  // 5 x (num_sliding_blocks, 16, 4) BF16
    sliding_v_sc: Vec<CUdeviceptr>,  // 5 x (num_sliding_blocks, 16, 4) BF16
    conv_states: Vec<CUdeviceptr>,   // 13 x (1, 2048, 7) BF16
    full_block_table: CUdeviceptr,   // (max_blocks_per_seq,) int32
    sliding_block_table: CUdeviceptr,// (max_blocks_per_seq,) int32
    full_slot_mapping: CUdeviceptr,  // (1,) int32
    sliding_slot_mapping: CUdeviceptr,// (1,) int32
    positions: CUdeviceptr,          // (1,) int32
    seq_lens: CUdeviceptr,           // (1,) int32
    splitk_part_m: CUdeviceptr,      // (16 * 28,) FP32
    splitk_part_l: CUdeviceptr,      // (16 * 28,) FP32
    splitk_part_o: CUdeviceptr,      // (16 * 28 * 128,) FP32
    max_sp_per_seq: usize,
    quest_top_k_sp: usize,
    full_k_sp_min_i8: Vec<CUdeviceptr>, // 6 x (max_sp, 4, 128) int8
    full_k_sp_max_i8: Vec<CUdeviceptr>, // 6 x (max_sp, 4, 128) int8
    full_k_sp_sc: Vec<CUdeviceptr>,     // 6 x (max_sp, 4) BF16
    quest_sp_scores: CUdeviceptr,       // (4, max_sp) FP32
    quest_sel_ids: CUdeviceptr,         // (4, top_k_sp) int32
    all_allocs: Vec<CUdeviceptr>,
}

pub struct UnrolledGraph {
    pub unroll: usize,
    graph: CUgraph,
    exec: CUgraphExec,
}

pub struct RefStateInfo {
    pub prompt_len: usize,
    pub first_tok: i64,
    pub ref_tokens: Vec<i64>, // length = decode_tokens (includes first_tok at index 0)
    pub start_pos: i32,
    pub start_seq_len: i32,
    pub full_slot_0: i32,
    pub sliding_slot_0: i32,
    pub full_bt: Vec<i32>,
    pub sliding_bt: Vec<i32>,
    pub tensors: HashMap<String, (usize, usize)>,
}

pub struct DecodeStats {
    pub tokens_generated: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub tok_per_sec_gpu: f64,
    pub tok_per_sec_wall: f64,
    pub tpot_ms_gpu: f64,
    pub host_overhead_us_per_graph: f64,
    pub graph_launches: usize,
}

pub struct Lfm3Engine {
    pub drv: CudaDriver,
    pub device_name: String,
    ctx: CUcontext,
    module: CUmodule,
    module_bp1: Option<CUmodule>,
    module_ampere: Option<CUmodule>,
    module_v9: Option<CUmodule>,
    v9_base: Option<CUdeviceptr>,
    w3_conv_base: Option<CUdeviceptr>,
    stream: CUstream,
    pub config: Lfm3Config,
    kernels: KernelSet,
    weights_base: CUdeviceptr,
    weights_bytes: usize,
    embed_tokens: CUdeviceptr,
    embedding_norm: CUdeviceptr,
    full_cos: CUdeviceptr,
    full_sin: CUdeviceptr,
    sliding_cos: CUdeviceptr,
    sliding_sin: CUdeviceptr,
    extra_rope_allocs: Vec<CUdeviceptr>,
    c2f: C2fLmHeadWeights,
    layers: Vec<LayerWeights>,
    scratch: ScratchBuffers,
    cache: KvConvCache,
    graphs: HashMap<usize, UnrolledGraph>,
    max_unroll_cap: usize,
}

#[inline]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn parse_manifest(path: &Path) -> Result<(HashMap<String, String>, HashMap<String, (usize, usize)>), String> {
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
                let name = parts[0].to_string();
                let off: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("Bad offset in manifest line: {}", line))?;
                let len: usize = parts[2]
                    .parse()
                    .map_err(|_| format!("Bad len in manifest line: {}", line))?;
                tensors.insert(name, (off, len));
            }
        } else if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    Ok((kv, tensors))
}

fn parse_kv_i32(kv: &HashMap<String, String>, key: &str, default: i32) -> i32 {
    kv.get(key)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(default)
}

fn parse_kv_f32(kv: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    kv.get(key)
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(default)
}

impl Lfm3Engine {
    fn build_rope_tables_host(
        head_dim: usize,
        max_seq_len: usize,
        theta: f64,
        partial_rotary_factor: f64,
    ) -> (Vec<f32>, Vec<f32>) {
        let rot_dim = ((head_dim as f64) * partial_rotary_factor).round() as usize;
        let half_hd = head_dim / 2;
        let half_rot = rot_dim / 2;
        let mut inv_freq = vec![0.0f64; half_hd];
        for i in 0..half_rot {
            inv_freq[i] = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
        }
        let mut cos_t = vec![1.0f32; max_seq_len * head_dim];
        let mut sin_t = vec![0.0f32; max_seq_len * head_dim];
        for pos in 0..max_seq_len {
            let p = pos as f64;
            let base = pos * head_dim;
            for i in 0..half_rot {
                let ang = p * inv_freq[i];
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                cos_t[base + i] = c;
                cos_t[base + half_hd + i] = c;
                sin_t[base + i] = s;
                sin_t[base + half_hd + i] = s;
            }
        }
        (cos_t, sin_t)
    }

    pub fn load(
        model_dir: &Path,
        max_unroll_cap: usize,
        use_bp_1pass: bool,
        use_ampere_conv: bool,
        use_v9_conv_sparse: bool,
        use_w3_conv: bool,
        max_ctx_override: Option<usize>,
        quest_top_k_sp: usize,
    ) -> Result<Self, String> {
        let use_v9_conv_sparse = use_v9_conv_sparse || use_w3_conv;
        let t0 = Instant::now();
        let drv = CudaDriver::load()?;
        drv.init()?;
        let dev = drv.device_get(0)?;
        let device_name = drv.device_name(dev)?;
        let ctx = drv.ctx_create(dev)?;
        let stream = drv.stream_create(CU_STREAM_NON_BLOCKING)?;

        let ptx_path = model_dir.join("lfm3_megakernels.ptx");
        let ptx_bytes = std::fs::read(&ptx_path)
            .map_err(|e| format!("Failed to read PTX {}: {}", ptx_path.display(), e))?;
        let module = drv.module_load_data(&ptx_bytes)?;
        let bp1_path = model_dir.join("lfm3_bitplane_1pass.ptx");
        let module_bp1 = if use_bp_1pass && bp1_path.is_file() {
            let b = std::fs::read(&bp1_path)
                .map_err(|e| format!("Failed to read PTX {}: {}", bp1_path.display(), e))?;
            Some(drv.module_load_data(&b)?)
        } else {
            None
        };
        let amp_path = model_dir.join("lfm3_ampere_conv_attn.ptx");
        let module_ampere = if use_ampere_conv && amp_path.is_file() {
            let b = std::fs::read(&amp_path)
                .map_err(|e| format!("Failed to read PTX {}: {}", amp_path.display(), e))?;
            Some(drv.module_load_data(&b)?)
        } else {
            None
        };
        let v9_ptx_path = model_dir.join("lfm3_v9_conv_sparse.ptx");
        let module_v9 = if use_v9_conv_sparse {
            let b = std::fs::read(&v9_ptx_path)
                .map_err(|e| format!("Failed to read PTX {}: {}", v9_ptx_path.display(), e))?;
            Some(drv.module_load_data(&b)?)
        } else {
            None
        };
        let kernels = KernelSet::load(&drv, module, module_bp1, module_ampere, module_v9)?;

        let manifest_path = model_dir.join("manifest.txt");
        let (kv, tensors) = parse_manifest(&manifest_path)?;

        let mut config = Lfm3Config::default();
        config.vocab_size = parse_kv_i32(&kv, "vocab_size", config.vocab_size);
        config.hidden_size = parse_kv_i32(&kv, "hidden_size", config.hidden_size);
        config.intermediate_size = parse_kv_i32(&kv, "intermediate_size", config.intermediate_size);
        config.num_q_heads = parse_kv_i32(&kv, "num_q_heads", config.num_q_heads);
        config.num_kv_heads = parse_kv_i32(&kv, "num_kv_heads", config.num_kv_heads);
        config.head_dim = parse_kv_i32(&kv, "head_dim", config.head_dim);
        config.conv_l_cache = parse_kv_i32(&kv, "conv_l_cache", config.conv_l_cache);
        config.sliding_window = parse_kv_i32(&kv, "sliding_window", config.sliding_window);
        config.block_size = parse_kv_i32(&kv, "block_size", config.block_size);
        config.max_seq_len = parse_kv_i32(&kv, "max_seq_len", config.max_seq_len);
        config.norm_eps = parse_kv_f32(&kv, "norm_eps", config.norm_eps);
        config.cascaded_gate_thresh =
            parse_kv_f32(&kv, "cascaded_gate_thresh", config.cascaded_gate_thresh);
        config.outer_gate_thresh =
            parse_kv_f32(&kv, "outer_gate_thresh", config.outer_gate_thresh);
        config.use_poly_swiglu = parse_kv_i32(&kv, "use_poly_swiglu", config.use_poly_swiglu);

        if let Some(lt_str) = kv.get("layer_types") {
            let mut kinds = Vec::new();
            for tok in lt_str.split(',') {
                match tok.trim() {
                    "conv" => kinds.push(LayerKind::Conv),
                    "full_attention" => kinds.push(LayerKind::FullAttn),
                    "sliding_attention" => kinds.push(LayerKind::SlidingAttn),
                    other => return Err(format!("Unknown layer_type: {}", other)),
                }
            }
            if !kinds.is_empty() {
                config.num_layers = kinds.len();
                config.layer_kinds = kinds;
            }
        }

        // Stream weights.bin into ONE contiguous 256-byte-aligned GPU allocation
        let weights_path = model_dir.join("weights.bin");
        let w_meta = std::fs::metadata(&weights_path)
            .map_err(|e| format!("Failed to stat {}: {}", weights_path.display(), e))?;
        let weights_bytes = w_meta.len() as usize;
        let weights_base = drv.mem_alloc(weights_bytes)?;

        {
            let file = File::open(&weights_path)
                .map_err(|e| format!("Failed to open {}: {}", weights_path.display(), e))?;
            let mut reader = BufReader::new(file);
            let chunk_size = 64 * 1024 * 1024;
            let mut buf = vec![0u8; chunk_size.min(weights_bytes.max(1))];
            let mut offset = 0usize;
            while offset < weights_bytes {
                let to_read = (weights_bytes - offset).min(buf.len());
                reader
                    .read_exact(&mut buf[..to_read])
                    .map_err(|e| format!("Read error in weights.bin at {}: {}", offset, e))?;
                drv.memcpy_htod(weights_base + offset as u64, &buf[..to_read])?;
                offset += to_read;
            }
        }

        let ptr_of = |name: &str| -> Result<CUdeviceptr, String> {
            let (off, _len) = tensors
                .get(name)
                .ok_or_else(|| format!("Missing weight tensor `{}` in manifest", name))?;
            Ok(weights_base + *off as u64)
        };
        let opt_ptr_of = |name: &str| -> CUdeviceptr {
            tensors
                .get(name)
                .map(|(off, _)| weights_base + *off as u64)
                .unwrap_or(0)
        };

        let embed_tokens = ptr_of("embed_tokens")?;
        let embedding_norm = ptr_of("embedding_norm")?;
        let mut full_cos = ptr_of("full_cos")?;
        let mut full_sin = ptr_of("full_sin")?;
        let mut sliding_cos = ptr_of("sliding_cos")?;
        let mut sliding_sin = ptr_of("sliding_sin")?;
        let mut extra_rope_allocs: Vec<CUdeviceptr> = Vec::new();

        if let Some(mc) = max_ctx_override {
            let target_seq = (mc + 256) as i32;
            if target_seq > config.max_seq_len {
                config.max_seq_len = target_seq;
                let hd = config.head_dim as usize;
                let msl = config.max_seq_len as usize;
                let (fc, fs) = Self::build_rope_tables_host(hd, msl, 1_000_000.0, 0.5);
                let (sc, ss) = Self::build_rope_tables_host(hd, msl, 10_000.0, 1.0);
                let upload_f32 = |v: &[f32], allocs: &mut Vec<CUdeviceptr>| -> Result<CUdeviceptr, String> {
                    let bytes = v.len() * 4;
                    let p = drv.mem_alloc(bytes)?;
                    let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, bytes) };
                    drv.memcpy_htod(p, slice)?;
                    allocs.push(p);
                    Ok(p)
                };
                full_cos = upload_f32(&fc, &mut extra_rope_allocs)?;
                full_sin = upload_f32(&fs, &mut extra_rope_allocs)?;
                sliding_cos = upload_f32(&sc, &mut extra_rope_allocs)?;
                sliding_sin = upload_f32(&ss, &mut extra_rope_allocs)?;
            }
        }

        let c2f = C2fLmHeadWeights {
            v_proj: ptr_of("c2f.v_proj")?,
            u_qw: ptr_of("c2f.u_qweight")?,
            u_sc: ptr_of("c2f.u_scales")?,
            u_zr: ptr_of("c2f.u_zeros")?,
            full_qw: ptr_of("c2f.full_qweight")?,
            full_sc: ptr_of("c2f.full_scales")?,
            full_zr: ptr_of("c2f.full_zeros")?,
            perm_ids: opt_ptr_of("c2f.perm_ids"),
        };

        // Optional v9_conv_sparse sidecar (27.62 MiB K-transposed out_proj_t + per-layer calibrated thresholds)
        let (v9_base, v9_tensors, v9_thresh) = if use_v9_conv_sparse {
            let (v9_kv, v9_t) = parse_manifest(&model_dir.join("v9_manifest.txt"))?;
            let v9_bytes = std::fs::read(model_dir.join("v9_conv_sparse.bin"))
                .map_err(|e| format!("Failed to read v9_conv_sparse.bin: {}", e))?;
            let vb = drv.mem_alloc(v9_bytes.len())?;
            drv.memcpy_htod(vb, &v9_bytes)?;
            let th: Vec<f32> = v9_kv
                .get("layer_conv_thresh")
                .map(|s| s.split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect())
                .unwrap_or_default();
            (Some(vb), Some(v9_t), th)
        } else {
            (None, None, Vec::new())
        };

        // Optional w3_conv_inproj sidecar (52.5 MiB W3A16 G64 split-plane for inner conv layers 3,5,7,9,11,13,15,17,19,21)
        let (w3_conv_base, w3_conv_tensors) = if use_w3_conv {
            let (_, w3_t) = parse_manifest(&model_dir.join("w3_conv_manifest.txt"))?;
            let w3_bytes = std::fs::read(model_dir.join("w3_conv_inproj.bin"))
                .map_err(|e| format!("Failed to read w3_conv_inproj.bin: {}", e))?;
            let wb = drv.mem_alloc(w3_bytes.len())?;
            drv.memcpy_htod(wb, &w3_bytes)?;
            (Some(wb), Some(w3_t))
        } else {
            (None, None)
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut conv_idx = 0usize;
        let mut full_idx = 0usize;
        let mut slid_idx = 0usize;

        for (i, &kind) in config.layer_kinds.iter().enumerate() {
            let pfx = format!("l{}", i);
            let op = match kind {
                LayerKind::Conv => {
                    let c = conv_idx;
                    conv_idx += 1;
                    let out_proj_t = if let (Some(vb), Some(ref vt)) = (v9_base, &v9_tensors) {
                        let v9_ptr = |nm: &str| -> Result<CUdeviceptr, String> {
                            let &(off, _) = vt
                                .get(nm)
                                .ok_or_else(|| format!("Missing v9 tensor `{}` in v9_manifest.txt", nm))?;
                            Ok(vb + off as u64)
                        };
                        Some(Int4Weight {
                            qw: v9_ptr(&format!("{}.out_proj_t.qw", pfx))?,
                            sc: v9_ptr(&format!("{}.out_proj_t.sc", pfx))?,
                            zr: v9_ptr(&format!("{}.out_proj_t.zr", pfx))?,
                        })
                    } else {
                        None
                    };
                    let in_proj_w3 = if let (Some(wb), Some(ref wt)) = (w3_conv_base, &w3_conv_tensors) {
                        let k_lo = format!("{}.in_proj_w3.q_lo", pfx);
                        if wt.contains_key(&k_lo) {
                            let w3_ptr = |nm: &str| -> Result<CUdeviceptr, String> {
                                let &(off, _) = wt
                                    .get(nm)
                                    .ok_or_else(|| format!("Missing w3 tensor `{}` in w3_conv_manifest.txt", nm))?;
                                Ok(wb + off as u64)
                            };
                            Some(W3SplitWeight {
                                q_lo: w3_ptr(&k_lo)?,
                                q_hi: w3_ptr(&format!("{}.in_proj_w3.q_hi", pfx))?,
                                sc: w3_ptr(&format!("{}.in_proj_w3.sc", pfx))?,
                                zr: w3_ptr(&format!("{}.in_proj_w3.zr", pfx))?,
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let conv_thresh = v9_thresh.get(i).copied().unwrap_or(0.0);
                    OpWeights::Conv {
                        conv_idx: c,
                        conv_weight: ptr_of(&format!("{}.conv_weight", pfx))?,
                        in_proj: Int4Weight {
                            qw: ptr_of(&format!("{}.in_proj.qw", pfx))?,
                            sc: ptr_of(&format!("{}.in_proj.sc", pfx))?,
                            zr: ptr_of(&format!("{}.in_proj.zr", pfx))?,
                        },
                        in_proj_w3,
                        out_proj: Int4Weight {
                            qw: ptr_of(&format!("{}.out_proj.qw", pfx))?,
                            sc: ptr_of(&format!("{}.out_proj.sc", pfx))?,
                            zr: ptr_of(&format!("{}.out_proj.zr", pfx))?,
                        },
                        out_proj_t,
                        conv_thresh,
                    }
                }
                LayerKind::FullAttn => {
                    let f = full_idx;
                    full_idx += 1;
                    OpWeights::Attn {
                        is_sliding: false,
                        kv_idx: f,
                        q_norm: ptr_of(&format!("{}.q_norm", pfx))?,
                        k_norm: ptr_of(&format!("{}.k_norm", pfx))?,
                        qkvg: Int4Weight {
                            qw: ptr_of(&format!("{}.qkvg.qw", pfx))?,
                            sc: ptr_of(&format!("{}.qkvg.sc", pfx))?,
                            zr: ptr_of(&format!("{}.qkvg.zr", pfx))?,
                        },
                        o_proj: Int4Weight {
                            qw: ptr_of(&format!("{}.o_proj.qw", pfx))?,
                            sc: ptr_of(&format!("{}.o_proj.sc", pfx))?,
                            zr: ptr_of(&format!("{}.o_proj.zr", pfx))?,
                        },
                    }
                }
                LayerKind::SlidingAttn => {
                    let s = slid_idx;
                    slid_idx += 1;
                    OpWeights::Attn {
                        is_sliding: true,
                        kv_idx: s,
                        q_norm: ptr_of(&format!("{}.q_norm", pfx))?,
                        k_norm: ptr_of(&format!("{}.k_norm", pfx))?,
                        qkvg: Int4Weight {
                            qw: ptr_of(&format!("{}.qkvg.qw", pfx))?,
                            sc: ptr_of(&format!("{}.qkvg.sc", pfx))?,
                            zr: ptr_of(&format!("{}.qkvg.zr", pfx))?,
                        },
                        o_proj: Int4Weight {
                            qw: ptr_of(&format!("{}.o_proj.qw", pfx))?,
                            sc: ptr_of(&format!("{}.o_proj.sc", pfx))?,
                            zr: ptr_of(&format!("{}.o_proj.zr", pfx))?,
                        },
                    }
                }
            };
            let bp = BitplaneLop3Weights {
                w1_hi: ptr_of(&format!("{}.bp.w1_hi", pfx))?,
                w1_lo: ptr_of(&format!("{}.bp.w1_lo", pfx))?,
                w1_sc: ptr_of(&format!("{}.bp.w1_sc", pfx))?,
                w1_zr: ptr_of(&format!("{}.bp.w1_zr", pfx))?,
                w3_qw: ptr_of(&format!("{}.bp.w3_qw", pfx))?,
                w3_sc: ptr_of(&format!("{}.bp.w3_sc", pfx))?,
                w3_zr: ptr_of(&format!("{}.bp.w3_zr", pfx))?,
                w2_t_qw: ptr_of(&format!("{}.bp.w2_t_qw", pfx))?,
                w2_t_sc: ptr_of(&format!("{}.bp.w2_t_sc", pfx))?,
                w2_t_zr: ptr_of(&format!("{}.bp.w2_t_zr", pfx))?,
            };
            layers.push(LayerWeights {
                operator_norm: ptr_of(&format!("{}.operator_norm", pfx))?,
                post_operator_norm: ptr_of(&format!("{}.post_operator_norm", pfx))?,
                ffn_norm: ptr_of(&format!("{}.ffn_norm", pfx))?,
                post_ffn_norm: ptr_of(&format!("{}.post_ffn_norm", pfx))?,
                op,
                bp,
            });
        }

        let scratch = Self::alloc_scratch(&drv, &config, max_unroll_cap)?;
        let cache = Self::alloc_cache(&drv, &config, conv_idx, full_idx, slid_idx, quest_top_k_sp, stream)?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[rust_polyinfer] Loaded LFM3-1.7B on {} ({:.1} MB weights, {} layers, bp_1pass={}, ampere_cp_async={}, v9_conv_sparse={}, w3_conv={}) in {:.1} ms",
            device_name,
            weights_bytes as f64 / (1024.0 * 1024.0),
            config.num_layers,
            kernels.fused_bitplane_1pass.is_some(),
            kernels.fused_conv_ampere.is_some(),
            kernels.fused_conv_sparse.is_some(),
            w3_conv_base.is_some(),
            load_ms
        );

        Ok(Self {
            drv,
            device_name,
            ctx,
            module,
            module_bp1,
            module_ampere,
            module_v9,
            v9_base,
            w3_conv_base,
            stream,
            config,
            kernels,
            weights_base,
            weights_bytes,
            embed_tokens,
            embedding_norm,
            full_cos,
            full_sin,
            sliding_cos,
            sliding_sin,
            extra_rope_allocs,
            c2f,
            layers,
            scratch,
            cache,
            graphs: HashMap::new(),
            max_unroll_cap,
        })
    }

    fn alloc_zero(drv: &CudaDriver, bytes: usize, list: &mut Vec<CUdeviceptr>) -> Result<CUdeviceptr, String> {
        let p = drv.mem_alloc(bytes)?;
        drv.memset_d8(p, 0, bytes)?;
        list.push(p);
        Ok(p)
    }

    fn alloc_scratch(
        drv: &CudaDriver,
        cfg: &Lfm3Config,
        max_unroll_cap: usize,
    ) -> Result<ScratchBuffers, String> {
        let d = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let hd = cfg.head_dim as usize;
        let n_q = cfg.num_q_heads as usize;
        let mut all = Vec::new();

        Ok(ScratchBuffers {
            h_buf: Self::alloc_zero(drv, d * 2, &mut all)?,
            h_norm_buf: Self::alloc_zero(drv, d * 2, &mut all)?,
            op_tmp_buf: Self::alloc_zero(drv, d * 2, &mut all)?,
            gemv_2048_tmp: Self::alloc_zero(drv, d * 2, &mut all)?,
            qkvg_buf: Self::alloc_zero(drv, 3088 * 2, &mut all)?,
            q_rot_buf: Self::alloc_zero(drv, n_q * hd * 2, &mut all)?,
            gate_buf: Self::alloc_zero(drv, n_q * 2, &mut all)?,
            fcos_buf: Self::alloc_zero(drv, hd * 4, &mut all)?,
            fsin_buf: Self::alloc_zero(drv, hd * 4, &mut all)?,
            scos_buf: Self::alloc_zero(drv, hd * 4, &mut all)?,
            ssin_buf: Self::alloc_zero(drv, hd * 4, &mut all)?,
            next_op_norm_buf: Self::alloc_zero(drv, d * 2, &mut all)?,
            casc_x_norm: Self::alloc_zero(drv, d * 2, &mut all)?,
            casc_active_ids: Self::alloc_zero(drv, inter * 4, &mut all)?,
            casc_active_act: Self::alloc_zero(drv, inter * 2, &mut all)?,
            casc_active_count: Self::alloc_zero(drv, 4, &mut all)?,
            bp_msb_partial: Self::alloc_zero(drv, inter * 4, &mut all)?,
            w2_partial_out: Self::alloc_zero(drv, 14 * d * 4, &mut all)?,
            c2f_q_buf: Self::alloc_zero(drv, 128 * 2, &mut all)?,
            c2f_q_partial: Self::alloc_zero(drv, 16 * 128 * 4, &mut all)?,
            c2f_done_cnt: Self::alloc_zero(drv, 4, &mut all)?,
            c2f_cand_ids: Self::alloc_zero(drv, 512 * 4, &mut all)?,
            c2f_cand_scores: Self::alloc_zero(drv, 768 * 4, &mut all)?,
            next_tok_buf: Self::alloc_zero(drv, 8, &mut all)?,
            g_token_ids: Self::alloc_zero(drv, 8, &mut all)?,
            g_out_tokens: Self::alloc_zero(drv, max_unroll_cap.max(32) * 8, &mut all)?,
            all_allocs: all,
        })
    }

    fn alloc_cache(
        drv: &CudaDriver,
        cfg: &Lfm3Config,
        n_conv: usize,
        n_full: usize,
        n_slid: usize,
        quest_top_k_sp: usize,
        stream: CUstream,
    ) -> Result<KvConvCache, String> {
        let bs = cfg.block_size as usize;
        let max_blocks = ((cfg.max_seq_len as usize) + bs - 1) / bs;
        let num_full_blocks = max_blocks + 2; // block 0 is scratch sink
        let num_sliding_blocks = ((cfg.sliding_window as usize) / bs) + 3; // 19 blocks
        let n_kv = cfg.num_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let d = cfg.hidden_size as usize;
        let conv_l = cfg.conv_l_cache as usize;

        let mut all = Vec::new();
        let full_kv_bytes = num_full_blocks * bs * n_kv * hd;
        let full_sc_bytes = num_full_blocks * bs * n_kv * 2;
        let slid_kv_bytes = num_sliding_blocks * bs * n_kv * hd;
        let slid_sc_bytes = num_sliding_blocks * bs * n_kv * 2;
        let conv_bytes = d * conv_l * 2;

        let mut full_k_i8 = Vec::with_capacity(n_full);
        let mut full_v_i8 = Vec::with_capacity(n_full);
        let mut full_k_sc = Vec::with_capacity(n_full);
        let mut full_v_sc = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            full_k_i8.push(Self::alloc_zero(drv, full_kv_bytes, &mut all)?);
            full_v_i8.push(Self::alloc_zero(drv, full_kv_bytes, &mut all)?);
            full_k_sc.push(Self::alloc_zero(drv, full_sc_bytes, &mut all)?);
            full_v_sc.push(Self::alloc_zero(drv, full_sc_bytes, &mut all)?);
        }

        let mut sliding_k_i8 = Vec::with_capacity(n_slid);
        let mut sliding_v_i8 = Vec::with_capacity(n_slid);
        let mut sliding_k_sc = Vec::with_capacity(n_slid);
        let mut sliding_v_sc = Vec::with_capacity(n_slid);
        for _ in 0..n_slid {
            sliding_k_i8.push(Self::alloc_zero(drv, slid_kv_bytes, &mut all)?);
            sliding_v_i8.push(Self::alloc_zero(drv, slid_kv_bytes, &mut all)?);
            sliding_k_sc.push(Self::alloc_zero(drv, slid_sc_bytes, &mut all)?);
            sliding_v_sc.push(Self::alloc_zero(drv, slid_sc_bytes, &mut all)?);
        }

        let mut conv_states = Vec::with_capacity(n_conv);
        for _ in 0..n_conv {
            let p = Self::alloc_zero(drv, conv_bytes, &mut all)?;
            let _ = drv.pin_l2_window(p, conv_bytes, stream);
            conv_states.push(p);
        }

        let full_block_table = Self::alloc_zero(drv, max_blocks * 4, &mut all)?;
        let sliding_block_table = Self::alloc_zero(drv, max_blocks * 4, &mut all)?;
        let full_slot_mapping = Self::alloc_zero(drv, 4, &mut all)?;
        let sliding_slot_mapping = Self::alloc_zero(drv, 4, &mut all)?;
        let positions = Self::alloc_zero(drv, 4, &mut all)?;
        let seq_lens = Self::alloc_zero(drv, 4, &mut all)?;
        let n_q = cfg.num_q_heads as usize;
        let splitk_part_m = Self::alloc_zero(drv, n_q * 28 * 4, &mut all)?;
        let splitk_part_l = Self::alloc_zero(drv, n_q * 28 * 4, &mut all)?;
        let splitk_part_o = Self::alloc_zero(drv, n_q * 28 * hd * 4, &mut all)?;

        let max_sp_per_seq = ((cfg.max_seq_len as usize) + 63) / 64;
        let mut full_k_sp_min_i8 = Vec::new();
        let mut full_k_sp_max_i8 = Vec::new();
        let mut full_k_sp_sc = Vec::new();
        let (quest_sp_scores, quest_sel_ids) = if quest_top_k_sp > 0 {
            let sp_kv_bytes = max_sp_per_seq * n_kv * hd;
            let sp_sc_bytes = max_sp_per_seq * n_kv * 2;
            for _ in 0..n_full {
                full_k_sp_min_i8.push(Self::alloc_zero(drv, sp_kv_bytes, &mut all)?);
                full_k_sp_max_i8.push(Self::alloc_zero(drv, sp_kv_bytes, &mut all)?);
                full_k_sp_sc.push(Self::alloc_zero(drv, sp_sc_bytes, &mut all)?);
            }
            (
                Self::alloc_zero(drv, n_kv * max_sp_per_seq * 4, &mut all)?,
                Self::alloc_zero(drv, n_kv * quest_top_k_sp * 4, &mut all)?,
            )
        } else {
            (0, 0)
        };

        Ok(KvConvCache {
            num_full_blocks,
            num_sliding_blocks,
            max_blocks_per_seq: max_blocks,
            full_k_i8,
            full_v_i8,
            full_k_sc,
            full_v_sc,
            sliding_k_i8,
            sliding_v_i8,
            sliding_k_sc,
            sliding_v_sc,
            conv_states,
            full_block_table,
            sliding_block_table,
            full_slot_mapping,
            sliding_slot_mapping,
            positions,
            seq_lens,
            splitk_part_m,
            splitk_part_l,
            splitk_part_o,
            max_sp_per_seq,
            quest_top_k_sp,
            full_k_sp_min_i8,
            full_k_sp_max_i8,
            full_k_sp_sc,
            quest_sp_scores,
            quest_sel_ids,
            all_allocs: all,
        })
    }

    /// Initialize default B=1 sequential block tables (`logical b -> physical b + 1`, leaving block 0 as scratch sink).
    pub fn reset_for_fresh_sequence(&self) -> Result<(), String> {
        let bs = self.config.block_size as usize;
        let n_kv = self.config.num_kv_heads as usize;
        let hd = self.config.head_dim as usize;
        let d = self.config.hidden_size as usize;
        let conv_l = self.config.conv_l_cache as usize;

        for &p in &self.cache.conv_states {
            self.drv.memset_d8(p, 0, d * conv_l * 2)?;
        }
        let full_kv_bytes = self.cache.num_full_blocks * bs * n_kv * hd;
        for (&pk, &pv) in self.cache.full_k_i8.iter().zip(&self.cache.full_v_i8) {
            self.drv.memset_d8(pk, 0, full_kv_bytes)?;
            self.drv.memset_d8(pv, 0, full_kv_bytes)?;
        }
        let slid_kv_bytes = self.cache.num_sliding_blocks * bs * n_kv * hd;
        for (&pk, &pv) in self.cache.sliding_k_i8.iter().zip(&self.cache.sliding_v_i8) {
            self.drv.memset_d8(pk, 0, slid_kv_bytes)?;
            self.drv.memset_d8(pv, 0, slid_kv_bytes)?;
        }

        let mut fbt = vec![0i32; self.cache.max_blocks_per_seq];
        for (i, v) in fbt.iter_mut().enumerate() {
            *v = (i + 1) as i32;
        }
        let mut sbt = vec![0i32; self.cache.max_blocks_per_seq];
        // +2 headroom blocks (18 blocks = 288 slots for w=256) so speculative M=5 writes never clobber live window!
        let max_slid = ((self.config.sliding_window / self.config.block_size) as usize) + 2;
        for (i, v) in sbt.iter_mut().enumerate() {
            *v = ((i % max_slid) + 1) as i32;
        }
        self.write_i32_slice(self.cache.full_block_table, &fbt)?;
        self.write_i32_slice(self.cache.sliding_block_table, &sbt)?;
        self.write_i32_slice(self.cache.positions, &[0])?;
        self.write_i32_slice(self.cache.seq_lens, &[1])?;
        self.write_i32_slice(self.cache.full_slot_mapping, &[self.config.block_size])?;
        self.write_i32_slice(self.cache.sliding_slot_mapping, &[self.config.block_size])?;
        self.drv.memset_d8(self.scratch.casc_active_count, 0, 4)?;
        self.drv.memset_d8(self.scratch.c2f_done_cnt, 0, 4)?;
        Ok(())
    }

    fn write_i32_slice(&self, dst: CUdeviceptr, data: &[i32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.drv.memcpy_htod(dst, bytes)
    }

    fn write_i64_slice(&self, dst: CUdeviceptr, data: &[i64]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8)
        };
        self.drv.memcpy_htod(dst, bytes)
    }

    fn read_i64_slice(&self, src: CUdeviceptr, count: usize) -> Result<Vec<i64>, String> {
        let mut out = vec![0i64; count];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 8)
        };
        self.drv.memcpy_dtoh(bytes, src)?;
        Ok(out)
    }

    /// Enqueue ONE complete B=1 decode step (embed -> 24 layers -> final RMSNorm -> C2F LM-Head -> next_tok)
    /// onto `self.stream`. 100% CUDAGraph-capturable!
    fn enqueue_decode_step(&self) -> Result<(), String> {
        let s = self.stream;
        let k = &self.kernels;
        let cfg = &self.config;
        let sc = &self.scratch;
        let ca = &self.cache;

        // 1. Fused embed + 4x RoPE gather
        {
            let mut p_tok = sc.g_token_ids;
            let mut p_pos = ca.positions;
            let mut p_emb = self.embed_tokens;
            let mut p_fc = self.full_cos;
            let mut p_fs = self.full_sin;
            let mut p_sc = self.sliding_cos;
            let mut p_ss = self.sliding_sin;
            let mut p_oh = sc.h_buf;
            let mut p_ofc = sc.fcos_buf;
            let mut p_ofs = sc.fsin_buf;
            let mut p_osc = sc.scos_buf;
            let mut p_oss = sc.ssin_buf;
            let mut rope_dim = cfg.head_dim;
            let mut params = [
                arg_ptr(&mut p_tok),
                arg_ptr(&mut p_pos),
                arg_ptr(&mut p_emb),
                arg_ptr(&mut p_fc),
                arg_ptr(&mut p_fs),
                arg_ptr(&mut p_sc),
                arg_ptr(&mut p_ss),
                arg_ptr(&mut p_oh),
                arg_ptr(&mut p_ofc),
                arg_ptr(&mut p_ofs),
                arg_ptr(&mut p_osc),
                arg_ptr(&mut p_oss),
                arg_ptr(&mut rope_dim),
            ];
            self.drv.launch_kernel(
                k.fused_embed_rope_gather_b1,
                (1, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        // 2. Ensure active_count[0] == 0
        {
            let mut p_cnt = sc.casc_active_count;
            let mut params = [arg_ptr(&mut p_cnt)];
            self.drv
                .launch_kernel(k.zero_int32, (1, 1, 1), (1, 1, 1), 0, s, &mut params)?;
        }

        let mut h_ptr = sc.h_buf;
        let mut precomputed_op_norm: Option<CUdeviceptr> = None;
        let num_layers = self.layers.len();
        let mut eps = cfg.norm_eps;
        let mut d_i32 = cfg.hidden_size;
        let mut inter_i32 = cfg.intermediate_size;
        let mut use_poly = cfg.use_poly_swiglu;
        let mut split_k: i32 = 14;
        let mut self_reset: i32 = 1;
        let mut n_q = cfg.num_q_heads;
        let mut n_kv = cfg.num_kv_heads;
        let mut hd = cfg.head_dim;
        let mut max_blocks = ca.max_blocks_per_seq as i32;
        let mut block_size = cfg.block_size;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = h_ptr;

            // Pre-operator RMSNorm (only layer 0; layers 1..23 use precomputed_op_norm from prev FFN epilogue!)
            let h_norm = if let Some(pre) = precomputed_op_norm.take() {
                pre
            } else {
                let mut p_x = h_ptr;
                let mut p_w = layer.operator_norm;
                let mut p_o = sc.h_norm_buf;
                let mut params = [
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_w),
                    arg_ptr(&mut p_o),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut eps),
                ];
                self.drv.launch_kernel(
                    k.rmsnorm_bf16_vec8,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
                sc.h_norm_buf
            };

            // Operator: Conv OR Attention
            match &layer.op {
                OpWeights::Conv {
                    conv_idx,
                    conv_weight,
                    in_proj,
                    in_proj_w3,
                    out_proj,
                    out_proj_t,
                    conv_thresh,
                } => {
                    if let (Some(f_sparse), Some(opt)) = (k.fused_conv_sparse, out_proj_t) {
                        // v9 Calibrated Conv-Sparse (with optional W3A16 Split-Plane G64 on inner conv layers!)
                        if let (Some(f_w3), Some(w3)) = (k.fused_conv_sparse_w3, in_proj_w3) {
                            let mut p_xn = h_norm;
                            let mut p_lo = w3.q_lo;
                            let mut p_hi = w3.q_hi;
                            let mut p_sc = w3.sc;
                            let mut p_zr = w3.zr;
                            let mut p_cs = ca.conv_states[*conv_idx];
                            let mut p_cw = *conv_weight;
                            let mut p_ids = sc.casc_active_ids;
                            let mut p_vals = sc.casc_active_act;
                            let mut p_cnt = sc.casc_active_count;
                            let mut cth = *conv_thresh;
                            let mut params = [
                                arg_ptr(&mut p_xn), arg_ptr(&mut p_lo), arg_ptr(&mut p_hi),
                                arg_ptr(&mut p_sc), arg_ptr(&mut p_zr),
                                arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                                arg_ptr(&mut p_ids), arg_ptr(&mut p_vals), arg_ptr(&mut p_cnt),
                                arg_ptr(&mut d_i32), arg_ptr(&mut cth),
                            ];
                            self.drv.launch_kernel(f_w3, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                        } else {
                            let mut p_xn = h_norm;
                            let mut p_qw = in_proj.qw;
                            let mut p_sc = in_proj.sc;
                            let mut p_zr = in_proj.zr;
                            let mut p_cs = ca.conv_states[*conv_idx];
                            let mut p_cw = *conv_weight;
                            let mut p_ids = sc.casc_active_ids;
                            let mut p_vals = sc.casc_active_act;
                            let mut p_cnt = sc.casc_active_count;
                            let mut cth = *conv_thresh;
                            let mut params = [
                                arg_ptr(&mut p_xn), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc), arg_ptr(&mut p_zr),
                                arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                                arg_ptr(&mut p_ids), arg_ptr(&mut p_vals), arg_ptr(&mut p_cnt),
                                arg_ptr(&mut d_i32), arg_ptr(&mut cth),
                            ];
                            self.drv.launch_kernel(f_sparse, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                        }
                        {
                            let mut p_ids = sc.casc_active_ids;
                            let mut p_vals = sc.casc_active_act;
                            let mut p_cnt = sc.casc_active_count;
                            let mut p_qw = opt.qw;
                            let mut p_sc = opt.sc;
                            let mut p_zr = opt.zr;
                            let mut p_part = sc.w2_partial_out;
                            let mut params = [
                                arg_ptr(&mut p_ids), arg_ptr(&mut p_vals), arg_ptr(&mut p_cnt),
                                arg_ptr(&mut p_qw), arg_ptr(&mut p_sc), arg_ptr(&mut p_zr),
                                arg_ptr(&mut p_part),
                            ];
                            self.drv.launch_kernel(k.ktransposed_sparse_w2_stage1, (8, 14, 1), (256, 1, 1), 0, s, &mut params)?;
                        }
                        {
                            let mut p_part = sc.w2_partial_out;
                            let mut p_res = residual;
                            let mut p_pw = layer.post_operator_norm;
                            let mut p_nw: u64 = 0;
                            let mut p_out = sc.h_buf;
                            let mut p_xno: u64 = 0;
                            let mut p_cnt = sc.casc_active_count;
                            let mut n_sp: i32 = 14;
                            let mut self_rst: i32 = 1;
                            let mut params = [
                                arg_ptr(&mut p_part), arg_ptr(&mut p_res), arg_ptr(&mut p_pw),
                                arg_ptr(&mut p_nw), arg_ptr(&mut p_out), arg_ptr(&mut p_xno),
                                arg_ptr(&mut p_cnt), arg_ptr(&mut n_sp), arg_ptr(&mut eps), arg_ptr(&mut self_rst),
                            ];
                            self.drv.launch_kernel(k.ktransposed_sparse_w2_sandwich_epilogue, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                        }
                    } else {
                        // Fused Conv in_proj + ShortConv L=7
                        {
                            let mut p_xn = h_norm;
                            let mut p_qw = in_proj.qw;
                            let mut p_sc = in_proj.sc;
                            let mut p_zr = in_proj.zr;
                            let mut p_cs = ca.conv_states[*conv_idx];
                            let mut p_cw = *conv_weight;
                            let mut p_out = sc.op_tmp_buf;
                            let mut params = [
                                arg_ptr(&mut p_xn),
                                arg_ptr(&mut p_qw),
                                arg_ptr(&mut p_sc),
                                arg_ptr(&mut p_zr),
                                arg_ptr(&mut p_cs),
                                arg_ptr(&mut p_cw),
                                arg_ptr(&mut p_out),
                                arg_ptr(&mut d_i32),
                            ];
                            let (f_conv, g_conv, b_conv) = if let Some(fa) = k.fused_conv_ampere {
                                (fa, (56, 1, 1), (256, 1, 1))
                            } else {
                                (k.fused_conv_inproj_shortconv_l7_w4a16, (112, 1, 1), (128, 1, 1))
                            };
                            self.drv.launch_kernel(
                                f_conv,
                                g_conv,
                                b_conv,
                                0,
                                s,
                                &mut params,
                            )?;
                        }
                        // out_proj (2048x2048 INT4 GEMV) + L2-resident Sandwich Norm Residual
                        {
                            let mut p_x = sc.op_tmp_buf;
                            let mut p_qw = out_proj.qw;
                            let mut p_sc = out_proj.sc;
                            let mut p_zr = out_proj.zr;
                            let mut p_tmp = sc.gemv_2048_tmp;
                            let mut n_2048: i32 = 2048;
                            let mut params = [
                                arg_ptr(&mut p_x),
                                arg_ptr(&mut p_qw),
                                arg_ptr(&mut p_sc),
                                arg_ptr(&mut p_zr),
                                arg_ptr(&mut p_tmp),
                                arg_ptr(&mut n_2048),
                            ];
                            let (f_out, g_out) = if let Some(fa) = k.int4_gemv_ampere {
                                (fa, (56, 1, 1))
                            } else {
                                (k.int4_gemv_bf16_b1_k2048, (84, 1, 1))
                            };
                            self.drv.launch_kernel(
                                f_out,
                                g_out,
                                (256, 1, 1),
                                0,
                                s,
                                &mut params,
                            )?;
                        }
                        {
                            let mut p_tmp = sc.gemv_2048_tmp;
                            let mut p_pw = layer.post_operator_norm;
                            let mut p_res = residual;
                            let mut p_out = sc.h_buf;
                            let mut params = [
                                arg_ptr(&mut p_tmp),
                                arg_ptr(&mut p_pw),
                                arg_ptr(&mut p_res),
                                arg_ptr(&mut p_out),
                                arg_ptr(&mut eps),
                            ];
                            self.drv.launch_kernel(
                                k.sandwich_norm_residual_b1_2048,
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                s,
                                &mut params,
                            )?;
                        }
                    }
                    h_ptr = sc.h_buf;
                }
                OpWeights::Attn {
                    is_sliding,
                    kv_idx,
                    q_norm,
                    k_norm,
                    qkvg,
                    o_proj,
                } => {
                    // QKVG INT4 GEMV (3088 x 2048)
                    {
                        let mut p_x = h_norm;
                        let mut p_qw = qkvg.qw;
                        let mut p_sc = qkvg.sc;
                        let mut p_zr = qkvg.zr;
                        let mut p_out = sc.qkvg_buf;
                        let mut n_qkvg: i32 = 3088;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_out),
                            arg_ptr(&mut n_qkvg),
                        ];
                        self.drv.launch_kernel(
                            k.int4_gemv_bf16_b1_k2048,
                            (84, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }

                    let (k_ci8, v_ci8, k_sc, v_sc, cos_b, sin_b, slots, bt, mut window) =
                        if *is_sliding {
                            (
                                ca.sliding_k_i8[*kv_idx],
                                ca.sliding_v_i8[*kv_idx],
                                ca.sliding_k_sc[*kv_idx],
                                ca.sliding_v_sc[*kv_idx],
                                sc.scos_buf,
                                sc.ssin_buf,
                                ca.sliding_slot_mapping,
                                ca.sliding_block_table,
                                cfg.sliding_window,
                            )
                        } else {
                            (
                                ca.full_k_i8[*kv_idx],
                                ca.full_v_i8[*kv_idx],
                                ca.full_k_sc[*kv_idx],
                                ca.full_v_sc[*kv_idx],
                                sc.fcos_buf,
                                sc.fsin_buf,
                                ca.full_slot_mapping,
                                ca.full_block_table,
                                0i32,
                            )
                        };

                    // Fused QK-Norm + Partial-RoPE + INT8 KV Cache Write
                    {
                        let mut p_qkvg = sc.qkvg_buf;
                        let mut p_qn = *q_norm;
                        let mut p_kn = *k_norm;
                        let mut p_cos = cos_b;
                        let mut p_sin = sin_b;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_slots = slots;
                        let mut p_qout = sc.q_rot_buf;
                        let mut p_gout = sc.gate_buf;
                        let mut params = [
                            arg_ptr(&mut p_qkvg),
                            arg_ptr(&mut p_qn),
                            arg_ptr(&mut p_kn),
                            arg_ptr(&mut p_cos),
                            arg_ptr(&mut p_sin),
                            arg_ptr(&mut p_ki8),
                            arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc),
                            arg_ptr(&mut p_vsc),
                            arg_ptr(&mut p_slots),
                            arg_ptr(&mut p_qout),
                            arg_ptr(&mut p_gout),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut hd),
                            arg_ptr(&mut eps),
                        ];
                        self.drv.launch_kernel(
                            k.fused_qk_norm_partial_rope_kv_write_int8,
                            (1, (n_q + n_kv) as u32, 1),
                            ((hd / 2) as u32, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }

                    // Paged GQA Decode Gated (INT8 KV — Exp 12 Quest / dp4a Split-KV for long-ctx full attn)
                    if !*is_sliding
                        && cfg.max_seq_len > 2048
                        && ca.quest_top_k_sp > 0
                        && k.fused_paged_gqa4_quest_scout.is_some()
                        && k.fused_paged_gqa4_quest_topk.is_some()
                        && k.fused_paged_gqa4_quest_attend_stage1.is_some()
                        && k.fused_paged_gqa4_splitk_reduce_gated.is_some()
                    {
                        let mut p_q = sc.q_rot_buf;
                        let mut p_sp_min = ca.full_k_sp_min_i8[*kv_idx];
                        let mut p_sp_max = ca.full_k_sp_max_i8[*kv_idx];
                        let mut p_sp_sc = ca.full_k_sp_sc[*kv_idx];
                        let mut p_sl = ca.seq_lens;
                        let mut p_scores = ca.quest_sp_scores;
                        let mut p_sel = ca.quest_sel_ids;
                        let mut max_sp = ca.max_sp_per_seq as i32;
                        let mut top_k_sp = ca.quest_top_k_sp as i32;
                        let mut num_scout_splits: i32 = 7;
                        let mut num_attn_splits: i32 = 7;

                        let mut params_scout = [
                            arg_ptr(&mut p_q),
                            arg_ptr(&mut p_sp_min),
                            arg_ptr(&mut p_sp_max),
                            arg_ptr(&mut p_sp_sc),
                            arg_ptr(&mut p_sl),
                            arg_ptr(&mut p_scores),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut max_sp),
                            arg_ptr(&mut num_scout_splits),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_quest_scout.unwrap(),
                            (n_kv as u32, num_scout_splits as u32, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params_scout,
                        )?;

                        let mut params_topk = [
                            arg_ptr(&mut p_scores),
                            arg_ptr(&mut p_sl),
                            arg_ptr(&mut p_sel),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut max_sp),
                            arg_ptr(&mut top_k_sp),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_quest_topk.unwrap(),
                            (n_kv as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params_topk,
                        )?;

                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_pm = ca.splitk_part_m;
                        let mut p_pl = ca.splitk_part_l;
                        let mut p_po = ca.splitk_part_o;
                        let mut params_att = [
                            arg_ptr(&mut p_q),
                            arg_ptr(&mut p_ki8),
                            arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc),
                            arg_ptr(&mut p_vsc),
                            arg_ptr(&mut p_bt),
                            arg_ptr(&mut p_sl),
                            arg_ptr(&mut p_sel),
                            arg_ptr(&mut p_pm),
                            arg_ptr(&mut p_pl),
                            arg_ptr(&mut p_po),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut max_blocks),
                            arg_ptr(&mut block_size),
                            arg_ptr(&mut top_k_sp),
                            arg_ptr(&mut num_attn_splits),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_quest_attend_stage1.unwrap(),
                            (n_kv as u32, num_attn_splits as u32, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params_att,
                        )?;

                        let mut p_g = sc.gate_buf;
                        let mut p_out = sc.op_tmp_buf;
                        let mut params_red = [
                            arg_ptr(&mut p_pm),
                            arg_ptr(&mut p_pl),
                            arg_ptr(&mut p_po),
                            arg_ptr(&mut p_g),
                            arg_ptr(&mut p_out),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut num_attn_splits),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_splitk_reduce_gated.unwrap(),
                            (n_q as u32, 1, 1),
                            (32, 1, 1),
                            0,
                            s,
                            &mut params_red,
                        )?;
                    } else if !*is_sliding
                        && cfg.max_seq_len > 2048
                        && k.fused_paged_gqa4_splitk_dp4a_stage1.is_some()
                        && k.fused_paged_gqa4_splitk_reduce_gated.is_some()
                    {
                        let mut p_q = sc.q_rot_buf;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_sl = ca.seq_lens;
                        let mut p_pm = ca.splitk_part_m;
                        let mut p_pl = ca.splitk_part_l;
                        let mut p_po = ca.splitk_part_o;
                        let mut num_splits: i32 = 28;
                        let mut params1 = [
                            arg_ptr(&mut p_q),
                            arg_ptr(&mut p_ki8),
                            arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc),
                            arg_ptr(&mut p_vsc),
                            arg_ptr(&mut p_bt),
                            arg_ptr(&mut p_sl),
                            arg_ptr(&mut p_pm),
                            arg_ptr(&mut p_pl),
                            arg_ptr(&mut p_po),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut max_blocks),
                            arg_ptr(&mut block_size),
                            arg_ptr(&mut num_splits),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_splitk_dp4a_stage1.unwrap(),
                            (n_kv as u32, num_splits as u32, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params1,
                        )?;

                        let mut p_g = sc.gate_buf;
                        let mut p_out = sc.op_tmp_buf;
                        let mut params2 = [
                            arg_ptr(&mut p_pm),
                            arg_ptr(&mut p_pl),
                            arg_ptr(&mut p_po),
                            arg_ptr(&mut p_g),
                            arg_ptr(&mut p_out),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut num_splits),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa4_splitk_reduce_gated.unwrap(),
                            (n_q as u32, 1, 1),
                            (32, 1, 1),
                            0,
                            s,
                            &mut params2,
                        )?;
                    } else {
                        let mut p_q = sc.q_rot_buf;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_sl = ca.seq_lens;
                        let mut p_g = sc.gate_buf;
                        let mut p_out = sc.op_tmp_buf;
                        let mut params = [
                            arg_ptr(&mut p_q),
                            arg_ptr(&mut p_ki8),
                            arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc),
                            arg_ptr(&mut p_vsc),
                            arg_ptr(&mut p_bt),
                            arg_ptr(&mut p_sl),
                            arg_ptr(&mut p_g),
                            arg_ptr(&mut p_out),
                            arg_ptr(&mut n_q),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut max_blocks),
                            arg_ptr(&mut block_size),
                            arg_ptr(&mut window),
                        ];
                        self.drv.launch_kernel(
                            k.fused_paged_gqa_decode_gated_int8_d128,
                            (n_q as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }

                    // o_proj (2048x2048 INT4 GEMV) + L2-resident Sandwich Norm Residual
                    {
                        let mut p_x = sc.op_tmp_buf;
                        let mut p_qw = o_proj.qw;
                        let mut p_sc = o_proj.sc;
                        let mut p_zr = o_proj.zr;
                        let mut p_tmp = sc.gemv_2048_tmp;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_tmp),
                            arg_ptr(&mut n_2048),
                        ];
                        let (f_o, g_o) = if let Some(fa) = k.int4_gemv_ampere {
                            (fa, (56, 1, 1))
                        } else {
                            (k.int4_gemv_bf16_b1_k2048, (84, 1, 1))
                        };
                        self.drv.launch_kernel(
                            f_o,
                            g_o,
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    {
                        let mut p_tmp = sc.gemv_2048_tmp;
                        let mut p_pw = layer.post_operator_norm;
                        let mut p_res = residual;
                        let mut p_out = sc.h_buf;
                        let mut params = [
                            arg_ptr(&mut p_tmp),
                            arg_ptr(&mut p_pw),
                            arg_ptr(&mut p_res),
                            arg_ptr(&mut p_out),
                            arg_ptr(&mut eps),
                        ];
                        self.drv.launch_kernel(
                            k.sandwich_norm_residual_b1_2048,
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    h_ptr = sc.h_buf;
                }
            }

            // FFN: Zero-Fence 1-Pass BitPlane-LOP3 (if available) OR 2-Pass Fallback -> K-Transposed Sparse W2 + Sandwich Residual + Next PreNorm
            let is_outer = layer_idx == 0 || layer_idx + 1 == num_layers;
            let mut gate_thresh = if is_outer {
                cfg.outer_gate_thresh
            } else {
                cfg.cascaded_gate_thresh
            };
            if let Some(f_1pass) = k.fused_bitplane_1pass {
                let mut p_x = h_ptr;
                let mut p_nw = layer.ffn_norm;
                let mut p_w1hi = layer.bp.w1_hi;
                let mut p_w1lo = layer.bp.w1_lo;
                let mut p_w1sc = layer.bp.w1_sc;
                let mut p_w1zr = layer.bp.w1_zr;
                let mut p_w3qw = layer.bp.w3_qw;
                let mut p_w3sc = layer.bp.w3_sc;
                let mut p_w3zr = layer.bp.w3_zr;
                let mut p_ids = sc.casc_active_ids;
                let mut p_act = sc.casc_active_act;
                let mut p_cnt = sc.casc_active_count;
                let mut params = [
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_nw),
                    arg_ptr(&mut p_w1hi),
                    arg_ptr(&mut p_w1lo),
                    arg_ptr(&mut p_w1sc),
                    arg_ptr(&mut p_w1zr),
                    arg_ptr(&mut p_w3qw),
                    arg_ptr(&mut p_w3sc),
                    arg_ptr(&mut p_w3zr),
                    arg_ptr(&mut p_ids),
                    arg_ptr(&mut p_act),
                    arg_ptr(&mut p_cnt),
                    arg_ptr(&mut inter_i32),
                    arg_ptr(&mut eps),
                    arg_ptr(&mut gate_thresh),
                    arg_ptr(&mut use_poly),
                ];
                self.drv.launch_kernel(
                    f_1pass,
                    (84, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
            } else {
                {
                    let mut p_x = h_ptr;
                    let mut p_nw = layer.ffn_norm;
                    let mut p_w1hi = layer.bp.w1_hi;
                    let mut p_w1sc = layer.bp.w1_sc;
                    let mut p_w1zr = layer.bp.w1_zr;
                    let mut p_ids = sc.casc_active_ids;
                    let mut p_msb = sc.bp_msb_partial;
                    let mut p_cnt = sc.casc_active_count;
                    let mut p_xn = sc.casc_x_norm;
                    let mut params = [
                        arg_ptr(&mut p_x),
                        arg_ptr(&mut p_nw),
                        arg_ptr(&mut p_w1hi),
                        arg_ptr(&mut p_w1sc),
                        arg_ptr(&mut p_w1zr),
                        arg_ptr(&mut p_ids),
                        arg_ptr(&mut p_msb),
                        arg_ptr(&mut p_cnt),
                        arg_ptr(&mut p_xn),
                        arg_ptr(&mut inter_i32),
                        arg_ptr(&mut eps),
                        arg_ptr(&mut gate_thresh),
                        arg_ptr(&mut use_poly),
                    ];
                    self.drv.launch_kernel(
                        k.cascaded_w1_hi_scout_2bit_lop3,
                        (84, 1, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }
                {
                    let mut p_xn = sc.casc_x_norm;
                    let mut p_ids = sc.casc_active_ids;
                    let mut p_msb = sc.bp_msb_partial;
                    let mut p_cnt = sc.casc_active_count;
                    let mut p_w1lo = layer.bp.w1_lo;
                    let mut p_w1sc = layer.bp.w1_sc;
                    let mut p_w3qw = layer.bp.w3_qw;
                    let mut p_w3sc = layer.bp.w3_sc;
                    let mut p_w3zr = layer.bp.w3_zr;
                    let mut p_act = sc.casc_active_act;
                    let mut params = [
                        arg_ptr(&mut p_xn),
                        arg_ptr(&mut p_ids),
                        arg_ptr(&mut p_msb),
                        arg_ptr(&mut p_cnt),
                        arg_ptr(&mut p_w1lo),
                        arg_ptr(&mut p_w1sc),
                        arg_ptr(&mut p_w3qw),
                        arg_ptr(&mut p_w3sc),
                        arg_ptr(&mut p_w3zr),
                        arg_ptr(&mut p_act),
                        arg_ptr(&mut use_poly),
                    ];
                    self.drv.launch_kernel(
                        k.fused_w1_lo_refine_w3_w4a16,
                        (84, 1, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }
            }
            {
                let mut p_ids = sc.casc_active_ids;
                let mut p_act = sc.casc_active_act;
                let mut p_cnt = sc.casc_active_count;
                let mut p_w2qw = layer.bp.w2_t_qw;
                let mut p_w2sc = layer.bp.w2_t_sc;
                let mut p_w2zr = layer.bp.w2_t_zr;
                let mut p_part = sc.w2_partial_out;
                let mut params = [
                    arg_ptr(&mut p_ids),
                    arg_ptr(&mut p_act),
                    arg_ptr(&mut p_cnt),
                    arg_ptr(&mut p_w2qw),
                    arg_ptr(&mut p_w2sc),
                    arg_ptr(&mut p_w2zr),
                    arg_ptr(&mut p_part),
                ];
                self.drv.launch_kernel(
                    k.ktransposed_sparse_w2_stage1,
                    (8, 14, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
            }
            {
                let mut p_part = sc.w2_partial_out;
                let mut p_res = h_ptr;
                let mut p_pw = layer.post_ffn_norm;
                let (mut p_nw, mut p_xno) = if layer_idx + 1 < num_layers {
                    (
                        self.layers[layer_idx + 1].operator_norm,
                        sc.next_op_norm_buf,
                    )
                } else {
                    (0u64, 0u64)
                };
                let mut p_out = sc.h_buf;
                let mut p_cnt = sc.casc_active_count;
                let mut params = [
                    arg_ptr(&mut p_part),
                    arg_ptr(&mut p_res),
                    arg_ptr(&mut p_pw),
                    arg_ptr(&mut p_nw),
                    arg_ptr(&mut p_out),
                    arg_ptr(&mut p_xno),
                    arg_ptr(&mut p_cnt),
                    arg_ptr(&mut split_k),
                    arg_ptr(&mut eps),
                    arg_ptr(&mut self_reset),
                ];
                self.drv.launch_kernel(
                    k.ktransposed_sparse_w2_sandwich_epilogue,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
                h_ptr = sc.h_buf;
                if layer_idx + 1 < num_layers {
                    precomputed_op_norm = Some(sc.next_op_norm_buf);
                }
            }
        }

        // 3. Final RMSNorm (embedding_norm) -> h_norm_buf
        {
            let mut p_x = h_ptr;
            let mut p_w = self.embedding_norm;
            let mut p_o = sc.h_norm_buf;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_w),
                arg_ptr(&mut p_o),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut eps),
            ];
            self.drv.launch_kernel(
                k.rmsnorm_bf16_vec8,
                (1, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        // 4. Coarse-to-Fine SVD LM-Head Argmax (rank-128) -> next_tok_buf
        {
            let mut p_x = sc.h_norm_buf;
            let mut p_v = self.c2f.v_proj;
            let mut p_q = sc.c2f_q_buf;
            let mut p_qp = sc.c2f_q_partial;
            let mut p_dc = sc.c2f_done_cnt;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_v),
                arg_ptr(&mut p_q),
                arg_ptr(&mut p_qp),
                arg_ptr(&mut p_dc),
            ];
            self.drv.launch_kernel(
                k.c2f_proj_128_b1,
                (16, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_q = sc.c2f_q_buf;
            let mut p_uqw = self.c2f.u_qw;
            let mut p_usc = self.c2f.u_sc;
            let mut p_uzr = self.c2f.u_zr;
            let mut p_cids = sc.c2f_cand_ids;
            let mut p_perm = self.c2f.perm_ids;
            let mut vocab = cfg.vocab_size;
            let mut params = [
                arg_ptr(&mut p_q),
                arg_ptr(&mut p_uqw),
                arg_ptr(&mut p_usc),
                arg_ptr(&mut p_uzr),
                arg_ptr(&mut p_cids),
                arg_ptr(&mut p_perm),
                arg_ptr(&mut vocab),
            ];
            self.drv.launch_kernel(
                k.coarse_lm_head_r128_top2,
                (256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_x = sc.h_norm_buf;
            let mut p_cids = sc.c2f_cand_ids;
            let mut p_fqw = self.c2f.full_qw;
            let mut p_fsc = self.c2f.full_sc;
            let mut p_fzr = self.c2f.full_zr;
            let mut p_cscores = sc.c2f_cand_scores;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_cids),
                arg_ptr(&mut p_fqw),
                arg_ptr(&mut p_fsc),
                arg_ptr(&mut p_fzr),
                arg_ptr(&mut p_cscores),
            ];
            self.drv.launch_kernel(
                k.fine_lm_head_768,
                (192, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_cscores = sc.c2f_cand_scores;
            let mut p_cids = sc.c2f_cand_ids;
            let mut p_out = sc.next_tok_buf;
            let mut params = [
                arg_ptr(&mut p_cscores),
                arg_ptr(&mut p_cids),
                arg_ptr(&mut p_out),
            ];
            self.drv.launch_kernel(
                k.argmax_768_cand,
                (1, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        Ok(())
    }

    fn enqueue_advance_state(&self, step_offset: i32) -> Result<(), String> {
        let mut p_next = self.scratch.next_tok_buf;
        let mut p_gtok = self.scratch.g_token_ids;
        let mut p_out = self.scratch.g_out_tokens;
        let mut p_pos = self.cache.positions;
        let mut p_sl = self.cache.seq_lens;
        let mut p_fsm = self.cache.full_slot_mapping;
        let mut p_ssm = self.cache.sliding_slot_mapping;
        let mut p_fbt = self.cache.full_block_table;
        let mut p_sbt = self.cache.sliding_block_table;
        let mut off = step_offset;
        let mut bs = self.config.block_size;
        let mut sw = self.config.sliding_window;
        let mut params = [
            arg_ptr(&mut p_next),
            arg_ptr(&mut p_gtok),
            arg_ptr(&mut p_out),
            arg_ptr(&mut p_pos),
            arg_ptr(&mut p_sl),
            arg_ptr(&mut p_fsm),
            arg_ptr(&mut p_ssm),
            arg_ptr(&mut p_fbt),
            arg_ptr(&mut p_sbt),
            arg_ptr(&mut off),
            arg_ptr(&mut bs),
            arg_ptr(&mut sw),
        ];
        self.drv.launch_kernel(
            self.kernels.advance_b1_decode_state_gpu,
            (1, 1, 1),
            (1, 1, 1),
            0,
            self.stream,
            &mut params,
        )
    }

    /// Capture an autonomous GPU-feedback CUDAGraph executing `unroll` consecutive B=1 decode steps!
    pub fn capture_unrolled_graph(&mut self, unroll: usize) -> Result<(), String> {
        if self.graphs.contains_key(&unroll) {
            return Ok(());
        }
        if unroll == 0 || unroll > self.max_unroll_cap {
            return Err(format!(
                "Invalid unroll={} (must be 1..={})",
                unroll, self.max_unroll_cap
            ));
        }

        // Point metadata safely at scratch block 0 during warmup + capture
        let zeros = vec![0i32; self.cache.max_blocks_per_seq];
        self.write_i32_slice(self.cache.full_block_table, &zeros)?;
        self.write_i32_slice(self.cache.sliding_block_table, &zeros)?;
        self.write_i32_slice(self.cache.full_slot_mapping, &[0])?;
        self.write_i32_slice(self.cache.sliding_slot_mapping, &[0])?;
        self.write_i32_slice(self.cache.positions, &[0])?;
        self.write_i32_slice(self.cache.seq_lens, &[1])?;
        self.write_i64_slice(self.scratch.g_token_ids, &[0])?;
        self.drv.memset_d8(self.scratch.casc_active_count, 0, 4)?;
        self.drv.memset_d8(self.scratch.c2f_done_cnt, 0, 4)?;

        // Warmup 2 steps
        for _ in 0..2 {
            self.write_i32_slice(self.cache.positions, &[0])?;
            self.write_i32_slice(self.cache.seq_lens, &[1])?;
            self.write_i32_slice(self.cache.full_slot_mapping, &[0])?;
            self.write_i32_slice(self.cache.sliding_slot_mapping, &[0])?;
            self.enqueue_decode_step()?;
            self.enqueue_advance_state(0)?;
            self.drv.stream_synchronize(self.stream)?;
        }

        // Reset scratch state to pos=0 before capture
        self.write_i32_slice(self.cache.positions, &[0])?;
        self.write_i32_slice(self.cache.seq_lens, &[1])?;
        self.write_i32_slice(self.cache.full_slot_mapping, &[0])?;
        self.write_i32_slice(self.cache.sliding_slot_mapping, &[0])?;
        self.drv.stream_synchronize(self.stream)?;

        // Capture U consecutive steps into ONE CUDAGraph
        self.drv
            .stream_begin_capture(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        for u in 0..unroll {
            self.enqueue_decode_step()?;
            self.enqueue_advance_state(u as i32)?;
        }
        let graph = self.drv.stream_end_capture(self.stream)?;
        let exec = self.drv.graph_instantiate(graph)?;
        self.drv.stream_synchronize(self.stream)?;

        self.graphs.insert(unroll, UnrolledGraph { unroll, graph, exec });
        Ok(())
    }

    /// Load post-prefill KV cache + conv states + reference tokens exported by `export_rust_lfm3.py`.
    pub fn load_ref_state(&self, model_dir: &Path) -> Result<RefStateInfo, String> {
        let ref_manifest = model_dir.join("ref_manifest.txt");
        let (kv, tensors) = parse_manifest(&ref_manifest)?;

        let prompt_len = parse_kv_i32(&kv, "prompt_len", 0) as usize;
        let first_tok: i64 = kv
            .get("first_tok")
            .and_then(|s| s.parse().ok())
            .ok_or("Missing first_tok in ref_manifest.txt")?;
        let start_pos = parse_kv_i32(&kv, "start_pos", prompt_len as i32);
        let start_seq_len = parse_kv_i32(&kv, "start_seq_len", prompt_len as i32 + 1);
        let full_slot_0 = parse_kv_i32(&kv, "full_slot_0", 0);
        let sliding_slot_0 = parse_kv_i32(&kv, "sliding_slot_0", 0);

        let ref_tokens: Vec<i64> = kv
            .get("ref_tokens")
            .ok_or("Missing ref_tokens in ref_manifest.txt")?
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<i64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Bad ref_tokens: {}", e))?;

        let full_bt: Vec<i32> = kv
            .get("full_block_table")
            .ok_or("Missing full_block_table in ref_manifest.txt")?
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<i32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Bad full_block_table: {}", e))?;

        let sliding_bt: Vec<i32> = kv
            .get("sliding_block_table")
            .ok_or("Missing sliding_block_table in ref_manifest.txt")?
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<i32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Bad sliding_block_table: {}", e))?;

        Ok(RefStateInfo {
            prompt_len,
            first_tok,
            ref_tokens,
            start_pos,
            start_seq_len,
            full_slot_0,
            sliding_slot_0,
            full_bt,
            sliding_bt,
            tensors,
        })
    }

    pub fn restore_ref_state(&self, model_dir: &Path, info: &RefStateInfo) -> Result<(), String> {
        let bin_path = model_dir.join("ref_state.bin");
        let raw = std::fs::read(&bin_path)
            .map_err(|e| format!("Failed to read {}: {}", bin_path.display(), e))?;

        let upload = |name: &str, dst: CUdeviceptr| -> Result<(), String> {
            let &(off, len) = info
                .tensors
                .get(name)
                .ok_or_else(|| format!("Missing ref tensor `{}`", name))?;
            self.drv.memcpy_htod(dst, &raw[off..off + len])
        };

        for c in 0..self.cache.conv_states.len() {
            upload(&format!("conv_state.{}", c), self.cache.conv_states[c])?;
        }
        for f in 0..self.cache.full_k_i8.len() {
            upload(&format!("full_k_i8.{}", f), self.cache.full_k_i8[f])?;
            upload(&format!("full_v_i8.{}", f), self.cache.full_v_i8[f])?;
            upload(&format!("full_k_sc.{}", f), self.cache.full_k_sc[f])?;
            upload(&format!("full_v_sc.{}", f), self.cache.full_v_sc[f])?;
        }
        for s_idx in 0..self.cache.sliding_k_i8.len() {
            upload(&format!("sliding_k_i8.{}", s_idx), self.cache.sliding_k_i8[s_idx])?;
            upload(&format!("sliding_v_i8.{}", s_idx), self.cache.sliding_v_i8[s_idx])?;
            upload(&format!("sliding_k_sc.{}", s_idx), self.cache.sliding_k_sc[s_idx])?;
            upload(&format!("sliding_v_sc.{}", s_idx), self.cache.sliding_v_sc[s_idx])?;
        }

        // Write block tables (padded to max_blocks_per_seq)
        let mut fbt = vec![0i32; self.cache.max_blocks_per_seq];
        for (i, &v) in info.full_bt.iter().take(fbt.len()).enumerate() {
            fbt[i] = v;
        }
        let mut sbt = vec![0i32; self.cache.max_blocks_per_seq];
        for (i, &v) in info.sliding_bt.iter().take(sbt.len()).enumerate() {
            sbt[i] = v;
        }
        self.write_i32_slice(self.cache.full_block_table, &fbt)?;
        self.write_i32_slice(self.cache.sliding_block_table, &sbt)?;
        self.write_i32_slice(self.cache.positions, &[info.start_pos])?;
        self.write_i32_slice(self.cache.seq_lens, &[info.start_seq_len])?;
        self.write_i32_slice(self.cache.full_slot_mapping, &[info.full_slot_0])?;
        self.write_i32_slice(self.cache.sliding_slot_mapping, &[info.sliding_slot_0])?;
        self.write_i64_slice(self.scratch.g_token_ids, &[info.first_tok])?;
        self.drv.memset_d8(self.scratch.casc_active_count, 0, 4)?;
        self.drv.memset_d8(self.scratch.c2f_done_cnt, 0, 4)?;
        self.drv.stream_synchronize(self.stream)?;
        Ok(())
    }

    /// Run `num_steps` greedy decode steps using the captured `U=unroll` (+ `U=1` tail) CUDAGraphs.
    /// Returns `(generated_tokens, DecodeStats)`.
    pub fn decode_steps_graphed(
        &mut self,
        num_steps: usize,
        unroll: usize,
    ) -> Result<(Vec<i64>, DecodeStats), String> {
        self.capture_unrolled_graph(unroll)?;
        let tail = num_steps % unroll;
        if tail > 0 {
            self.capture_unrolled_graph(1)?;
        }

        let n_chunks = num_steps / unroll;
        let exec_u = self.graphs[&unroll].exec;
        let exec_1 = if tail > 0 {
            Some(self.graphs[&1].exec)
        } else {
            None
        };

        let mut out_tokens = Vec::with_capacity(num_steps);
        let mut host_chunk = vec![0i64; unroll];

        let ev_start = self.drv.event_create()?;
        let ev_end = self.drv.event_create()?;

        self.drv.stream_synchronize(self.stream)?;
        let t_wall0 = Instant::now();
        self.drv.event_record(ev_start, self.stream)?;

        let mut graph_launches = 0usize;
        let mut host_submit_ns = 0u128;

        for _ in 0..n_chunks {
            let ts = Instant::now();
            self.drv.graph_launch(exec_u, self.stream)?;
            host_submit_ns += ts.elapsed().as_nanos();
            graph_launches += 1;

            // Async copy chunk to host buffer (overlap with next graph or collect)
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(host_chunk.as_mut_ptr() as *mut u8, unroll * 8)
            };
            self.drv
                .memcpy_dtoh_async(bytes, self.scratch.g_out_tokens, self.stream)?;
            self.drv.stream_synchronize(self.stream)?;
            out_tokens.extend_from_slice(&host_chunk);
        }

        if let Some(e1) = exec_1 {
            for _ in 0..tail {
                let ts = Instant::now();
                self.drv.graph_launch(e1, self.stream)?;
                host_submit_ns += ts.elapsed().as_nanos();
                graph_launches += 1;

                let tok = self.read_i64_slice(self.scratch.g_out_tokens, 1)?[0];
                out_tokens.push(tok);
            }
        }

        self.drv.event_record(ev_end, self.stream)?;
        self.drv.event_synchronize(ev_end)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev_start, ev_end)? as f64;

        self.drv.event_destroy(ev_start)?;
        self.drv.event_destroy(ev_end)?;

        let stats = DecodeStats {
            tokens_generated: num_steps,
            gpu_ms,
            wall_ms,
            tok_per_sec_gpu: (num_steps as f64) / (gpu_ms / 1000.0).max(1e-9),
            tok_per_sec_wall: (num_steps as f64) / (wall_ms / 1000.0).max(1e-9),
            tpot_ms_gpu: gpu_ms / (num_steps.max(1) as f64),
            host_overhead_us_per_graph: (host_submit_ns as f64 / 1000.0)
                / (graph_launches.max(1) as f64),
            graph_launches,
        };
        Ok((out_tokens, stats))
    }

    /// Zero-sync pure-GPU benchmark: launches all `n_chunks` U-step CUDAGraphs back-to-back with
    /// ZERO intermediate DtoH copies or syncs, measuring peak hardware throughput!
    pub fn decode_steps_zero_sync_bench(
        &mut self,
        num_steps: usize,
        unroll: usize,
    ) -> Result<(Vec<i64>, DecodeStats), String> {
        self.capture_unrolled_graph(unroll)?;
        let tail = num_steps % unroll;
        if tail > 0 {
            self.capture_unrolled_graph(1)?;
        }

        // Allocate a device output collector for all `num_steps` tokens so ZERO host syncs happen!
        let dev_all_out = self.drv.mem_alloc(num_steps.max(1) * 8)?;

        let n_chunks = num_steps / unroll;
        let exec_u = self.graphs[&unroll].exec;
        let exec_1 = if tail > 0 {
            Some(self.graphs[&1].exec)
        } else {
            None
        };

        let ev_start = self.drv.event_create()?;
        let ev_end = self.drv.event_create()?;

        self.drv.stream_synchronize(self.stream)?;
        let t_wall0 = Instant::now();
        self.drv.event_record(ev_start, self.stream)?;

        let mut graph_launches = 0usize;
        let mut cursor = 0usize;
        let t_sub0 = Instant::now();
        for _ in 0..n_chunks {
            self.drv.graph_launch(exec_u, self.stream)?;
            self.drv.memcpy_dtod_async(
                dev_all_out + (cursor * 8) as u64,
                self.scratch.g_out_tokens,
                unroll * 8,
                self.stream,
            )?;
            cursor += unroll;
            graph_launches += 1;
        }
        if let Some(e1) = exec_1 {
            for _ in 0..tail {
                self.drv.graph_launch(e1, self.stream)?;
                self.drv.memcpy_dtod_async(
                    dev_all_out + (cursor * 8) as u64,
                    self.scratch.g_out_tokens,
                    8,
                    self.stream,
                )?;
                cursor += 1;
                graph_launches += 1;
            }
        }
        let host_submit_us = t_sub0.elapsed().as_secs_f64() * 1e6;

        self.drv.event_record(ev_end, self.stream)?;
        self.drv.event_synchronize(ev_end)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev_start, ev_end)? as f64;

        let out_tokens = self.read_i64_slice(dev_all_out, num_steps)?;
        self.drv.mem_free(dev_all_out)?;
        self.drv.event_destroy(ev_start)?;
        self.drv.event_destroy(ev_end)?;

        let stats = DecodeStats {
            tokens_generated: num_steps,
            gpu_ms,
            wall_ms,
            tok_per_sec_gpu: (num_steps as f64) / (gpu_ms / 1000.0).max(1e-9),
            tok_per_sec_wall: (num_steps as f64) / (wall_ms / 1000.0).max(1e-9),
            tpot_ms_gpu: gpu_ms / (num_steps.max(1) as f64),
            host_overhead_us_per_graph: host_submit_us / (graph_launches.max(1) as f64),
            graph_launches,
        };
        Ok((out_tokens, stats))
    }

    /// Standalone token-by-token prefill in pure Rust (zero Python!) using the U=1 CUDAGraph.
    pub fn prefill_prompt_ids(&mut self, prompt_ids: &[i64]) -> Result<i64, String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids must not be empty".to_string());
        }
        self.capture_unrolled_graph(1)?;
        self.reset_for_fresh_sequence()?;
        let exec_1 = self.graphs[&1].exec;

        for &tok in prompt_ids {
            self.write_i64_slice(self.scratch.g_token_ids, &[tok])?;
            self.drv.graph_launch(exec_1, self.stream)?;
            self.drv.stream_synchronize(self.stream)?;
        }
        let first_next = self.read_i64_slice(self.scratch.g_token_ids, 1)?[0];
        Ok(first_next)
    }

    /// Seed slot 0 at exact `target_ctx` tokens for Synthetic-KV Attention Bandwidth Microbenchmark (up to 128K).
    /// Populates realistic non-zero INT8 K/V + BF16 scales across all active full & sliding blocks AND
    /// mathematically exact Quest 64-token super-page min/max/scale tables when Quest is enabled.
    pub fn seed_long_context(&self, target_ctx: usize) -> Result<(), String> {
        self.reset_for_fresh_sequence()?;
        let bs = self.config.block_size as usize;
        let n_kv = self.config.num_kv_heads as usize;
        let hd = self.config.head_dim as usize;
        // +2 headroom blocks (18 blocks = 288 slots for w=256) so speculative M=5 writes never clobber live window!
        let max_slid = ((self.config.sliding_window / self.config.block_size) as usize) + 2;
        let target_blocks = ((target_ctx + bs - 1) / bs)
            .max(1)
            .min(self.cache.max_blocks_per_seq);

        // Build a deterministic 64-block (1,024-token = 16 super-pages) realistic non-zero INT8 K/V template
        // with distinct per-super-page and per-head distributions so Quest top-k does genuine scoring.
        const CHUNK_BLKS: usize = 64;
        const SP_PER_CHUNK: usize = CHUNK_BLKS / 4; // 4 blocks = 64 tokens per super-page
        let blk_kv_bytes = bs * n_kv * hd;
        let blk_sc_bytes = bs * n_kv * 2;
        let mut k_chunk = vec![0u8; CHUNK_BLKS * blk_kv_bytes];
        let mut v_chunk = vec![0u8; CHUNK_BLKS * blk_kv_bytes];
        let mut k_sc_chunk = vec![0u8; CHUNK_BLKS * blk_sc_bytes];
        let mut v_sc_chunk = vec![0u8; CHUNK_BLKS * blk_sc_bytes];

        let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };
        let mut rng: u32 = 0x9E37_79B9;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };

        for b in 0..CHUNK_BLKS {
            let sp_local = b / 4;
            for t in 0..bs {
                for h in 0..n_kv {
                    // Distinct realistic BF16 scales per super-page & KV head (~0.016 .. 0.038)
                    let k_sc_f = 0.016 + 0.0012 * (sp_local as f32) + 0.0015 * (h as f32);
                    let v_sc_f = 0.015 + 0.0010 * (sp_local as f32) + 0.0012 * (h as f32);
                    let k_sc_b = f32_to_bf16(k_sc_f);
                    let v_sc_b = f32_to_bf16(v_sc_f);
                    let sc_off = (b * bs * n_kv + t * n_kv + h) * 2;
                    k_sc_chunk[sc_off..sc_off + 2].copy_from_slice(&k_sc_b.to_le_bytes());
                    v_sc_chunk[sc_off..sc_off + 2].copy_from_slice(&v_sc_b.to_le_bytes());

                    let kv_base = (b * bs * n_kv + t * n_kv + h) * hd;
                    let sp_bias = ((sp_local as i32) - 8) * 3;
                    for d in 0..hd {
                        let r1 = (next_u32() & 0xFF) as i32;
                        let r2 = (next_u32() & 0xFF) as i32;
                        let k_val = (((r1 % 141) - 70) + sp_bias).clamp(-120, 120) as i8;
                        let v_val = ((r2 % 141) - 70).clamp(-120, 120) as i8;
                        k_chunk[kv_base + d] = k_val as u8;
                        v_chunk[kv_base + d] = v_val as u8;
                    }
                }
            }
        }

        // Upload non-zero INT8 K/V + BF16 scales to active physical full blocks 1..=target_blocks
        let full_layers = self.cache.full_k_i8.len();
        for li in 0..full_layers {
            let mut done = 0usize;
            while done < target_blocks {
                let n_copy = (target_blocks - done).min(CHUNK_BLKS);
                let phys_start = done + 1; // block 0 is scratch sink
                let kv_off = (phys_start * blk_kv_bytes) as u64;
                let sc_off = (phys_start * blk_sc_bytes) as u64;
                let kv_len = n_copy * blk_kv_bytes;
                let sc_len = n_copy * blk_sc_bytes;
                self.drv.memcpy_htod_async(
                    self.cache.full_k_i8[li] + kv_off,
                    &k_chunk[..kv_len],
                    self.stream,
                )?;
                self.drv.memcpy_htod_async(
                    self.cache.full_v_i8[li] + kv_off,
                    &v_chunk[..kv_len],
                    self.stream,
                )?;
                self.drv.memcpy_htod_async(
                    self.cache.full_k_sc[li] + sc_off,
                    &k_sc_chunk[..sc_len],
                    self.stream,
                )?;
                self.drv.memcpy_htod_async(
                    self.cache.full_v_sc[li] + sc_off,
                    &v_sc_chunk[..sc_len],
                    self.stream,
                )?;
                done += n_copy;
            }
        }

        // Upload non-zero INT8 K/V + BF16 scales to active sliding blocks 1..=max_slid
        let slid_copy = max_slid.min(CHUNK_BLKS);
        let slid_kv_len = slid_copy * blk_kv_bytes;
        let slid_sc_len = slid_copy * blk_sc_bytes;
        for li in 0..self.cache.sliding_k_i8.len() {
            let kv_off = blk_kv_bytes as u64;
            let sc_off = blk_sc_bytes as u64;
            self.drv.memcpy_htod_async(
                self.cache.sliding_k_i8[li] + kv_off,
                &k_chunk[..slid_kv_len],
                self.stream,
            )?;
            self.drv.memcpy_htod_async(
                self.cache.sliding_v_i8[li] + kv_off,
                &v_chunk[..slid_kv_len],
                self.stream,
            )?;
            self.drv.memcpy_htod_async(
                self.cache.sliding_k_sc[li] + sc_off,
                &k_sc_chunk[..slid_sc_len],
                self.stream,
            )?;
            self.drv.memcpy_htod_async(
                self.cache.sliding_v_sc[li] + sc_off,
                &v_sc_chunk[..slid_sc_len],
                self.stream,
            )?;
        }

        // Populate exact Quest 64-token super-page min/max/scale tables when Quest is enabled!
        if self.cache.quest_top_k_sp > 0 && !self.cache.full_k_sp_min_i8.is_empty() {
            let num_sp = ((target_ctx + 63) / 64).max(1).min(self.cache.max_sp_per_seq);
            let sp_kv_stride = n_kv * hd;
            let sp_sc_stride = n_kv * 2;
            let mut tmpl_min = vec![0u8; SP_PER_CHUNK * sp_kv_stride];
            let mut tmpl_max = vec![0u8; SP_PER_CHUNK * sp_kv_stride];
            let mut tmpl_sc = vec![0u8; SP_PER_CHUNK * sp_sc_stride];

            for sp_l in 0..SP_PER_CHUNK {
                for h in 0..n_kv {
                    let mut dmin = vec![f32::INFINITY; hd];
                    let mut dmax = vec![f32::NEG_INFINITY; hd];
                    for b_off in 0..4 {
                        let b = sp_l * 4 + b_off;
                        for t in 0..bs {
                            let sc_off = (b * bs * n_kv + t * n_kv + h) * 2;
                            let sc_bits = u16::from_le_bytes([k_sc_chunk[sc_off], k_sc_chunk[sc_off + 1]]);
                            let sc = bf16_to_f32(sc_bits);
                            let kv_base = (b * bs * n_kv + t * n_kv + h) * hd;
                            for d in 0..hd {
                                let v = (k_chunk[kv_base + d] as i8) as f32 * sc;
                                if v < dmin[d] {
                                    dmin[d] = v;
                                }
                                if v > dmax[d] {
                                    dmax[d] = v;
                                }
                            }
                        }
                    }
                    let mut abs_max = 1e-6f32;
                    for d in 0..hd {
                        abs_max = abs_max.max(dmin[d].abs()).max(dmax[d].abs());
                    }
                    let sp_sc_f = abs_max / 127.0;
                    let sp_sc_b = f32_to_bf16(sp_sc_f);
                    let sp_sc_q = bf16_to_f32(sp_sc_b).max(1e-6);
                    let sc_dst = sp_l * sp_sc_stride + h * 2;
                    tmpl_sc[sc_dst..sc_dst + 2].copy_from_slice(&sp_sc_b.to_le_bytes());

                    let kv_dst = sp_l * sp_kv_stride + h * hd;
                    for d in 0..hd {
                        let qmin = (dmin[d] / sp_sc_q).floor().clamp(-127.0, 127.0) as i8;
                        let qmax = (dmax[d] / sp_sc_q).ceil().clamp(-127.0, 127.0) as i8;
                        tmpl_min[kv_dst + d] = qmin as u8;
                        tmpl_max[kv_dst + d] = qmax as u8;
                    }
                }
            }

            let mut full_sp_min = vec![0u8; num_sp * sp_kv_stride];
            let mut full_sp_max = vec![0u8; num_sp * sp_kv_stride];
            let mut full_sp_sc = vec![0u8; num_sp * sp_sc_stride];
            for sp in 0..num_sp {
                let src_sp = sp % SP_PER_CHUNK;
                full_sp_min[sp * sp_kv_stride..(sp + 1) * sp_kv_stride]
                    .copy_from_slice(&tmpl_min[src_sp * sp_kv_stride..(src_sp + 1) * sp_kv_stride]);
                full_sp_max[sp * sp_kv_stride..(sp + 1) * sp_kv_stride]
                    .copy_from_slice(&tmpl_max[src_sp * sp_kv_stride..(src_sp + 1) * sp_kv_stride]);
                full_sp_sc[sp * sp_sc_stride..(sp + 1) * sp_sc_stride]
                    .copy_from_slice(&tmpl_sc[src_sp * sp_sc_stride..(src_sp + 1) * sp_sc_stride]);
            }

            for li in 0..full_layers {
                self.drv.memcpy_htod_async(
                    self.cache.full_k_sp_min_i8[li],
                    &full_sp_min,
                    self.stream,
                )?;
                self.drv.memcpy_htod_async(
                    self.cache.full_k_sp_max_i8[li],
                    &full_sp_max,
                    self.stream,
                )?;
                self.drv.memcpy_htod_async(
                    self.cache.full_k_sp_sc[li],
                    &full_sp_sc,
                    self.stream,
                )?;
            }
        }

        let lb = target_ctx / bs;
        let off = target_ctx % bs;
        let full_phys = (lb + 1) as i32;
        let full_slot = full_phys * (bs as i32) + (off as i32);
        let slid_phys = ((lb % max_slid) + 1) as i32;
        let slid_slot = slid_phys * (bs as i32) + (off as i32);

        self.write_i32_slice(self.cache.positions, &[target_ctx as i32])?;
        self.write_i32_slice(self.cache.seq_lens, &[(target_ctx + 1) as i32])?;
        self.write_i32_slice(self.cache.full_slot_mapping, &[full_slot])?;
        self.write_i32_slice(self.cache.sliding_slot_mapping, &[slid_slot])?;
        self.write_i64_slice(self.scratch.g_token_ids, &[124894])?;
        self.drv.stream_synchronize(self.stream)?;
        Ok(())
    }
}

impl Drop for Lfm3Engine {
    fn drop(&mut self) {
        let _ = self.drv.stream_synchronize(self.stream);
        for (_, g) in self.graphs.drain() {
            let _ = self.drv.graph_exec_destroy(g.exec);
            let _ = self.drv.graph_destroy(g.graph);
        }
        for &p in &self.extra_rope_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &p in &self.scratch.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &p in &self.cache.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        if let Some(wb) = self.w3_conv_base {
            let _ = self.drv.mem_free(wb);
        }
        if let Some(vb) = self.v9_base {
            let _ = self.drv.mem_free(vb);
        }
        let _ = self.drv.mem_free(self.weights_base);
        if let Some(mv9) = self.module_v9 {
            let _ = self.drv.module_unload(mv9);
        }
        if let Some(m1) = self.module_bp1 {
            let _ = self.drv.module_unload(m1);
        }
        if let Some(ma) = self.module_ampere {
            let _ = self.drv.module_unload(ma);
        }
        let _ = self.drv.module_unload(self.module);
        let _ = self.drv.stream_destroy(self.stream);
        let _ = self.drv.ctx_destroy(self.ctx);
    }
}
