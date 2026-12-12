//! Pure Native Rust `Nanbeige4.3-3B` Wave 5A (`U=16` @ `128K` Context) Inference Runtime.
//!
//! Zero Python, zero PyTorch, zero external crates — direct `nvcuda.dll` CUDA Driver API
//! executing the exact 22L x 2 Loops (= 44 logical layers) Hybrid Q3_1/Q4_1 + Native INT4 KV
//! Cache + Shared-Loop Fast Quest (`40pg`, `stride=4`) + Q3_1 LM-Head + `U=16` Autonomous
//! GPU-Feedback `CUDAGraph` decode loop!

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
const N_SPLITS: i32 = 16;

#[derive(Clone, Debug)]
pub struct NanbeigeConfig {
    pub num_layers: usize,
    pub num_loops: usize,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub n_head_q: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub max_ctx: usize,
    pub eps: f32,
    pub skip_loop_final_norm: bool,
    pub share_quest_across_loops: bool,
    pub quest_top_p: i32,
    pub quest_sink_pages: i32,
    pub quest_local_pages: i32,
    pub quest_refresh_stride: usize,
}

impl Default for NanbeigeConfig {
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
            eps: 1e-5,
            skip_loop_final_norm: false,
            share_quest_across_loops: true,
            quest_top_p: 32,
            quest_sink_pages: 2,
            quest_local_pages: 6,
            quest_refresh_stride: 4,
        }
    }
}

impl NanbeigeConfig {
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

struct NbKernels {
    // From nanbeige_kernels.ptx
    embed_q4_1_lookup: CUfunction,
    q4_1_fused_qkv_t1: CUfunction,
    q4_1_gemv_add_res_t1: CUfunction,
    q4_1_fused_gate_up_swiglu_q8_1_t1: CUfunction,
    gqa6_int4_sparse_attn_split: CUfunction,
    rmsnorm_bf16_nb: CUfunction,
    quantize_x_q8_1_nb: CUfunction,
    advance_d_pos_nb: CUfunction,
    build_quest_pages_from_k_int4: CUfunction,
    // From nanbeige_wave4_kernels.ptx
    rmsnorm_q8_1_vec4: CUfunction,
    q3_1_g64_fused_qkv_t1: CUfunction,
    q3_1_g64_gemv_add_res_t1: CUfunction,
    q3_1_g64_fused_gate_up_swiglu_q8_1_t1: CUfunction,
    q3_1_g64_gemv_t1_s16: CUfunction,
    rope_kv_int4_write_quest_quant_q_dpos: CUfunction,
    quest_page_score_fast: CUfunction,
    quest_page_merge_fast: CUfunction,
    gqa6_int4_combine_q8_1: CUfunction,
    // From nanbeige_aux.ptx
    argmax_bf16_i32_stage1: CUfunction,
    argmax_bf16_i32_stage2: CUfunction,
    copy_tok_u_step: CUfunction,
    fill_u16_pattern: CUfunction,
    seed_kv_i4_layer0: CUfunction,
}

impl NbKernels {
    fn load(
        drv: &CudaDriver,
        m_base: CUmodule,
        m_w4: CUmodule,
        m_aux: CUmodule,
    ) -> Result<Self, String> {
        Ok(Self {
            embed_q4_1_lookup: drv.module_get_function(m_base, "embed_q4_1_lookup_kernel")?,
            q4_1_fused_qkv_t1: drv.module_get_function(m_base, "q4_1_fused_qkv_t1_kernel")?,
            q4_1_gemv_add_res_t1: drv.module_get_function(m_base, "q4_1_gemv_add_res_t1_kernel")?,
            q4_1_fused_gate_up_swiglu_q8_1_t1: drv
                .module_get_function(m_base, "q4_1_fused_gate_up_swiglu_q8_1_t1_kernel")?,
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

            argmax_bf16_i32_stage1: drv
                .module_get_function(m_aux, "argmax_bf16_i32_stage1_kernel")?,
            argmax_bf16_i32_stage2: drv
                .module_get_function(m_aux, "argmax_bf16_i32_stage2_kernel")?,
            copy_tok_u_step: drv.module_get_function(m_aux, "copy_tok_u_step_kernel")?,
            fill_u16_pattern: drv.module_get_function(m_aux, "fill_u16_pattern_kernel")?,
            seed_kv_i4_layer0: drv.module_get_function(m_aux, "seed_kv_i4_layer0_kernel")?,
        })
    }
}

#[derive(Clone, Copy)]
struct Q4Weight {
    q4: CUdeviceptr,
    sc: CUdeviceptr,
    mn: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct Q3Weight {
    lo2: CUdeviceptr,
    hi1: CUdeviceptr,
    sc: CUdeviceptr,
    mn: CUdeviceptr,
}

enum AttnWeights {
    Q4 {
        wq: Q4Weight,
        wk: Q4Weight,
        wv: Q4Weight,
        wo: Q4Weight,
    },
    Q3 {
        wq: Q3Weight,
        wk: Q3Weight,
        wv: Q3Weight,
        wo: Q3Weight,
    },
}

enum MlpWeights {
    Q4 {
        wg: Q4Weight,
        wu: Q4Weight,
        wd: Q4Weight,
    },
    Q3 {
        wg: Q3Weight,
        wu: Q3Weight,
        wd: Q3Weight,
    },
}

struct NbLayerWeights {
    input_layernorm: CUdeviceptr,
    post_attn_layernorm: CUdeviceptr,
    attn: AttnWeights,
    mlp: MlpWeights,
}

struct NbScratch {
    d_pos: CUdeviceptr,          // (1,) int32
    d_tok_id: CUdeviceptr,       // (1,) int32
    d_next_tok: CUdeviceptr,     // (1,) int32
    h: CUdeviceptr,              // (3072,) BF16
    h_tmp: CUdeviceptr,          // (3072,) BF16
    x_q8_3072: CUdeviceptr,      // (3072/32)*36 bytes
    x_q8_6144: CUdeviceptr,      // (6144/32)*36 bytes
    mlp_q8: CUdeviceptr,         // (10752/32)*36 bytes
    q_bf16: CUdeviceptr,         // (48, 128) BF16
    k_bf16: CUdeviceptr,         // (8, 128) BF16
    v_bf16: CUdeviceptr,         // (8, 128) BF16
    q_rot: CUdeviceptr,          // (48, 128) FP32
    q_i8_4: CUdeviceptr,         // (48, 32) int32
    q_sum8_lane: CUdeviceptr,    // (48, 32) int32
    q_scale_f32: CUdeviceptr,    // (48, 4) FP32
    partial_out: CUdeviceptr,    // (48, 16, 128) FP32
    partial_m: CUdeviceptr,      // (48, 16) FP32
    partial_l: CUdeviceptr,      // (48, 16) FP32
    quest_cand_scores: CUdeviceptr, // (8, 128) FP32
    quest_cand_ids: CUdeviceptr,    // (8, 128) int32
    sel_pages_loop0: Vec<CUdeviceptr>, // 22 x (8, max_sel_pages) int32
    d_n_pages_loop0: Vec<CUdeviceptr>, // 22 x (1,) int32
    logits_bf16: CUdeviceptr,    // (166144,) BF16
    argmax_vals: CUdeviceptr,    // (128,) FP32
    argmax_idxs: CUdeviceptr,    // (128,) int32
    u_out_tokens: CUdeviceptr,   // (max_unroll,) int32
    all_allocs: Vec<CUdeviceptr>,
}

struct NbKvCache {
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
    all_allocs: Vec<CUdeviceptr>,
}

struct NbGraph {
    graph: CUgraph,
    exec: CUgraphExec,
}

pub struct NbDecodeStats {
    pub tokens: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub tok_s_gpu: f64,
    pub tok_s_wall: f64,
    pub ms_tok_gpu: f64,
    pub host_us_per_graph: f64,
}

pub struct NanbeigeRustEngine {
    pub drv: CudaDriver,
    pub device_name: String,
    ctx: CUcontext,
    m_base: CUmodule,
    m_w4: CUmodule,
    m_aux: CUmodule,
    stream: CUstream,
    pub config: NanbeigeConfig,
    kernels: NbKernels,
    weights_base: CUdeviceptr,
    weights_bytes: usize,
    emb: Q4Weight,
    final_norm: CUdeviceptr,
    lm_q3: Q3Weight,
    rope_cos: CUdeviceptr,
    rope_sin: CUdeviceptr,
    layers: Vec<NbLayerWeights>,
    scratch: NbScratch,
    kv: NbKvCache,
    graphs: HashMap<usize, NbGraph>,
    max_unroll_cap: usize,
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
                let name = parts[0].to_string();
                let off: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("Bad offset: {}", line))?;
                let len: usize = parts[2]
                    .parse()
                    .map_err(|_| format!("Bad len: {}", line))?;
                tensors.insert(name, (off, len));
            }
        } else if let Some((k, v)) = line.split_once('=') {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    Ok((kv, tensors))
}

fn kv_i32(kv: &HashMap<String, String>, key: &str, default: i32) -> i32 {
    kv.get(key)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(default)
}

fn kv_f32(kv: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    kv.get(key)
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(default)
}

impl NanbeigeRustEngine {
    pub fn load(
        model_dir: &Path,
        max_ctx_override: Option<usize>,
        quest_stride_override: Option<usize>,
        max_unroll_cap: usize,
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
        let m_aux = load_mod("nanbeige_aux.ptx")?;
        let kernels = NbKernels::load(&drv, m_base, m_w4, m_aux)?;

        let (kv_map, tensors) = parse_manifest(&model_dir.join("manifest.txt"))?;
        let mut cfg = NanbeigeConfig::default();
        cfg.num_layers = kv_i32(&kv_map, "num_layers", cfg.num_layers as i32) as usize;
        cfg.num_loops = kv_i32(&kv_map, "num_loops", cfg.num_loops as i32) as usize;
        cfg.hidden_size = kv_i32(&kv_map, "hidden_size", cfg.hidden_size);
        cfg.intermediate_size = kv_i32(&kv_map, "intermediate_size", cfg.intermediate_size);
        cfg.n_head_q = kv_i32(&kv_map, "n_head_q", cfg.n_head_q);
        cfg.n_head_kv = kv_i32(&kv_map, "n_head_kv", cfg.n_head_kv);
        cfg.head_dim = kv_i32(&kv_map, "head_dim", cfg.head_dim);
        cfg.vocab_size = kv_i32(&kv_map, "vocab_size", cfg.vocab_size);
        let export_max_ctx = kv_i32(&kv_map, "max_ctx", cfg.max_ctx as i32) as usize;
        cfg.max_ctx = max_ctx_override
            .map(|m| m.min(export_max_ctx))
            .unwrap_or(export_max_ctx);
        cfg.eps = kv_f32(&kv_map, "eps", cfg.eps);
        cfg.quest_top_p = kv_i32(&kv_map, "quest_top_p", cfg.quest_top_p);
        cfg.quest_sink_pages = kv_i32(&kv_map, "quest_sink_pages", cfg.quest_sink_pages);
        cfg.quest_local_pages = kv_i32(&kv_map, "quest_local_pages", cfg.quest_local_pages);
        cfg.quest_refresh_stride = quest_stride_override
            .unwrap_or_else(|| kv_i32(&kv_map, "quest_refresh_stride", 4) as usize)
            .max(1);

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
                    .map_err(|e| format!("weights.bin read error at {}: {}", off, e))?;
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
        let has_t = |name: &str| -> bool { tensors.contains_key(name) };

        let emb = Q4Weight {
            q4: ptr_of("emb.q4")?,
            sc: ptr_of("emb.sc")?,
            mn: ptr_of("emb.mn")?,
        };
        let final_norm = ptr_of("final_norm")?;
        let lm_q3 = Q3Weight {
            lo2: ptr_of("lm.lo2")?,
            hi1: ptr_of("lm.hi1")?,
            sc: ptr_of("lm.sc")?,
            mn: ptr_of("lm.mn")?,
        };
        let rope_cos = ptr_of("rope_cos")?;
        let rope_sin = ptr_of("rope_sin")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for il in 0..cfg.num_layers {
            let p = format!("l{}", il);
            let attn = if has_t(&format!("{}.wq.lo2", p)) {
                AttnWeights::Q3 {
                    wq: Q3Weight {
                        lo2: ptr_of(&format!("{}.wq.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wq.hi1", p))?,
                        sc: ptr_of(&format!("{}.wq.sc", p))?,
                        mn: ptr_of(&format!("{}.wq.mn", p))?,
                    },
                    wk: Q3Weight {
                        lo2: ptr_of(&format!("{}.wk.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wk.hi1", p))?,
                        sc: ptr_of(&format!("{}.wk.sc", p))?,
                        mn: ptr_of(&format!("{}.wk.mn", p))?,
                    },
                    wv: Q3Weight {
                        lo2: ptr_of(&format!("{}.wv.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wv.hi1", p))?,
                        sc: ptr_of(&format!("{}.wv.sc", p))?,
                        mn: ptr_of(&format!("{}.wv.mn", p))?,
                    },
                    wo: Q3Weight {
                        lo2: ptr_of(&format!("{}.wo.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wo.hi1", p))?,
                        sc: ptr_of(&format!("{}.wo.sc", p))?,
                        mn: ptr_of(&format!("{}.wo.mn", p))?,
                    },
                }
            } else {
                AttnWeights::Q4 {
                    wq: Q4Weight {
                        q4: ptr_of(&format!("{}.wq.q4", p))?,
                        sc: ptr_of(&format!("{}.wq.sc", p))?,
                        mn: ptr_of(&format!("{}.wq.mn", p))?,
                    },
                    wk: Q4Weight {
                        q4: ptr_of(&format!("{}.wk.q4", p))?,
                        sc: ptr_of(&format!("{}.wk.sc", p))?,
                        mn: ptr_of(&format!("{}.wk.mn", p))?,
                    },
                    wv: Q4Weight {
                        q4: ptr_of(&format!("{}.wv.q4", p))?,
                        sc: ptr_of(&format!("{}.wv.sc", p))?,
                        mn: ptr_of(&format!("{}.wv.mn", p))?,
                    },
                    wo: Q4Weight {
                        q4: ptr_of(&format!("{}.wo.q4", p))?,
                        sc: ptr_of(&format!("{}.wo.sc", p))?,
                        mn: ptr_of(&format!("{}.wo.mn", p))?,
                    },
                }
            };

            let mlp = if has_t(&format!("{}.wg.lo2", p)) {
                MlpWeights::Q3 {
                    wg: Q3Weight {
                        lo2: ptr_of(&format!("{}.wg.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wg.hi1", p))?,
                        sc: ptr_of(&format!("{}.wg.sc", p))?,
                        mn: ptr_of(&format!("{}.wg.mn", p))?,
                    },
                    wu: Q3Weight {
                        lo2: ptr_of(&format!("{}.wu.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wu.hi1", p))?,
                        sc: ptr_of(&format!("{}.wu.sc", p))?,
                        mn: ptr_of(&format!("{}.wu.mn", p))?,
                    },
                    wd: Q3Weight {
                        lo2: ptr_of(&format!("{}.wd.lo2", p))?,
                        hi1: ptr_of(&format!("{}.wd.hi1", p))?,
                        sc: ptr_of(&format!("{}.wd.sc", p))?,
                        mn: ptr_of(&format!("{}.wd.mn", p))?,
                    },
                }
            } else {
                MlpWeights::Q4 {
                    wg: Q4Weight {
                        q4: ptr_of(&format!("{}.wg.q4", p))?,
                        sc: ptr_of(&format!("{}.wg.sc", p))?,
                        mn: ptr_of(&format!("{}.wg.mn", p))?,
                    },
                    wu: Q4Weight {
                        q4: ptr_of(&format!("{}.wu.q4", p))?,
                        sc: ptr_of(&format!("{}.wu.sc", p))?,
                        mn: ptr_of(&format!("{}.wu.mn", p))?,
                    },
                    wd: Q4Weight {
                        q4: ptr_of(&format!("{}.wd.q4", p))?,
                        sc: ptr_of(&format!("{}.wd.sc", p))?,
                        mn: ptr_of(&format!("{}.wd.mn", p))?,
                    },
                }
            };

            layers.push(NbLayerWeights {
                input_layernorm: ptr_of(&format!("{}.input_layernorm", p))?,
                post_attn_layernorm: ptr_of(&format!("{}.post_attn_layernorm", p))?,
                attn,
                mlp,
            });
        }

        let scratch = Self::alloc_scratch(&drv, &cfg, max_unroll_cap)?;
        let kv = Self::alloc_kv(&drv, &cfg)?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_str = if let Some((free_b, total_b)) = drv.mem_get_info() {
            let used_gib = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gib = total_b as f64 / (1024.0 * 1024.0 * 1024.0);
            format!("{:.3} / {:.2} GiB", used_gib, total_gib)
        } else {
            "N/A".to_string()
        };
        println!(
            "[rust_polyinfer::nanbeige] Loaded Nanbeige4.3-3B Wave 5A on {} | max_ctx={} | weights={:.2} GiB | VRAM={} | {:.1} ms",
            device_name,
            cfg.max_ctx,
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
            m_aux,
            stream,
            config: cfg,
            kernels,
            weights_base,
            weights_bytes,
            emb,
            final_norm,
            lm_q3,
            rope_cos,
            rope_sin,
            layers,
            scratch,
            kv,
            graphs: HashMap::new(),
            max_unroll_cap,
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
        cfg: &NanbeigeConfig,
        max_unroll_cap: usize,
    ) -> Result<NbScratch, String> {
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let n_q = cfg.n_head_q as usize;
        let n_kv = cfg.n_head_kv as usize;
        let hd = cfg.head_dim as usize;
        let q_dim = cfg.q_dim() as usize;
        let max_sel = cfg.max_sel_pages();
        let mut all = Vec::new();

        let mut sel_pages_loop0 = Vec::with_capacity(cfg.num_layers);
        let mut d_n_pages_loop0 = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            sel_pages_loop0.push(Self::alloc_zero(drv, n_kv * max_sel * 4, &mut all)?);
            d_n_pages_loop0.push(Self::alloc_zero(drv, 4, &mut all)?);
        }

        Ok(NbScratch {
            d_pos: Self::alloc_zero(drv, 4, &mut all)?,
            d_tok_id: Self::alloc_zero(drv, 4, &mut all)?,
            d_next_tok: Self::alloc_zero(drv, 4, &mut all)?,
            h: Self::alloc_zero(drv, h * 2, &mut all)?,
            h_tmp: Self::alloc_zero(drv, h * 2, &mut all)?,
            x_q8_3072: Self::alloc_zero(drv, (h / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            x_q8_6144: Self::alloc_zero(drv, (q_dim / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            mlp_q8: Self::alloc_zero(drv, (inter / 32) * Q8_1_BLOCK_BYTES, &mut all)?,
            q_bf16: Self::alloc_zero(drv, n_q * hd * 2, &mut all)?,
            k_bf16: Self::alloc_zero(drv, n_kv * hd * 2, &mut all)?,
            v_bf16: Self::alloc_zero(drv, n_kv * hd * 2, &mut all)?,
            q_rot: Self::alloc_zero(drv, n_q * hd * 4, &mut all)?,
            q_i8_4: Self::alloc_zero(drv, n_q * 32 * 4, &mut all)?,
            q_sum8_lane: Self::alloc_zero(drv, n_q * 32 * 4, &mut all)?,
            q_scale_f32: Self::alloc_zero(drv, n_q * 4 * 4, &mut all)?,
            partial_out: Self::alloc_zero(drv, n_q * (N_SPLITS as usize) * hd * 4, &mut all)?,
            partial_m: Self::alloc_zero(drv, n_q * (N_SPLITS as usize) * 4, &mut all)?,
            partial_l: Self::alloc_zero(drv, n_q * (N_SPLITS as usize) * 4, &mut all)?,
            quest_cand_scores: Self::alloc_zero(drv, n_kv * 128 * 4, &mut all)?,
            quest_cand_ids: Self::alloc_zero(drv, n_kv * 128 * 4, &mut all)?,
            sel_pages_loop0,
            d_n_pages_loop0,
            logits_bf16: Self::alloc_zero(drv, (cfg.vocab_size as usize) * 2, &mut all)?,
            argmax_vals: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            argmax_idxs: Self::alloc_zero(drv, 128 * 4, &mut all)?,
            u_out_tokens: Self::alloc_zero(drv, max_unroll_cap.max(32) * 4, &mut all)?,
            all_allocs: all,
        })
    }

    fn alloc_kv(drv: &CudaDriver, cfg: &NanbeigeConfig) -> Result<NbKvCache, String> {
        let n_kv_layers = cfg.num_kv_layers();
        let n_quest_layers = cfg.num_layers; // share_quest_across_loops = true
        let n_kv = cfg.n_head_kv as usize;
        let hd = cfg.head_dim as usize;
        let max_ctx = cfg.max_ctx;
        let max_pages = cfg.max_pages();

        let kv_i4_layer_stride = max_ctx * n_kv * (hd / 2);
        let kv_sc_layer_stride = max_ctx * n_kv * (hd / 32) * 2;
        let quest_pm_layer_stride = max_pages * n_kv * hd;
        let quest_psc_layer_stride = max_pages * n_kv * 2;

        let mut all = Vec::new();
        let k_int4_base = Self::alloc_zero(drv, n_kv_layers * kv_i4_layer_stride, &mut all)?;
        let v_int4_base = Self::alloc_zero(drv, n_kv_layers * kv_i4_layer_stride, &mut all)?;
        let k_sc_base = Self::alloc_zero(drv, n_kv_layers * kv_sc_layer_stride, &mut all)?;
        let v_sc_base = Self::alloc_zero(drv, n_kv_layers * kv_sc_layer_stride, &mut all)?;

        let k_pmin_base = Self::alloc_zero(drv, n_quest_layers * quest_pm_layer_stride, &mut all)?;
        let k_pmax_base = Self::alloc_zero(drv, n_quest_layers * quest_pm_layer_stride, &mut all)?;
        let k_psc_base = Self::alloc_zero(drv, n_quest_layers * quest_psc_layer_stride, &mut all)?;

        let dummy_pmin = Self::alloc_zero(drv, quest_pm_layer_stride, &mut all)?;
        let dummy_pmax = Self::alloc_zero(drv, quest_pm_layer_stride, &mut all)?;
        let dummy_psc = Self::alloc_zero(drv, quest_psc_layer_stride, &mut all)?;

        Ok(NbKvCache {
            k_int4_base,
            v_int4_base,
            k_sc_base,
            v_sc_base,
            kv_i4_layer_stride,
            kv_sc_layer_stride,
            k_pmin_base,
            k_pmax_base,
            k_psc_base,
            quest_pm_layer_stride,
            quest_psc_layer_stride,
            dummy_pmin,
            dummy_pmax,
            dummy_psc,
            all_allocs: all,
        })
    }

    fn write_i32(&self, dst: CUdeviceptr, val: i32) -> Result<(), String> {
        let bytes = val.to_le_bytes();
        self.drv.memcpy_htod(dst, &bytes)
    }

    fn read_i32_vec(&self, src: CUdeviceptr, count: usize) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; count];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4)
        };
        self.drv.memcpy_dtoh(bytes, src)?;
        Ok(out)
    }

    pub fn reset_state(&self) -> Result<(), String> {
        self.write_i32(self.scratch.d_pos, 0)
    }

    /// Populate realistic INT4 KV + Block-32 Quest INT8 bounds up to `target_ctx` on GPU (< 50 ms at 128K!).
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

        // Fill layer 0 K/V INT4 deterministically on GPU
        {
            let mut p_k0 = self.kv.k_int4_base;
            let mut seed_k: u32 = 0x1234_5678;
            let mut n = n_u32;
            let mut params = [arg_ptr(&mut p_k0), arg_ptr(&mut seed_k), arg_ptr(&mut n)];
            self.drv.launch_kernel(
                self.kernels.seed_kv_i4_layer0,
                (((n_u32 as u32) + 255) / 256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
            let mut p_v0 = self.kv.v_int4_base;
            let mut seed_v: u32 = 0x8765_4321;
            let mut params_v = [arg_ptr(&mut p_v0), arg_ptr(&mut seed_v), arg_ptr(&mut n)];
            self.drv.launch_kernel(
                self.kernels.seed_kv_i4_layer0,
                (((n_u32 as u32) + 255) / 256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params_v,
            )?;
        }
        // Fill layer 0 K/V scales with FP16 0.04 (0x291F)
        {
            let mut val_fp16: u32 = 0x291Fu32;
            let mut n = elems_sc;
            let mut p_ks0 = self.kv.k_sc_base;
            let mut pk = [arg_ptr(&mut p_ks0), arg_ptr(&mut val_fp16), arg_ptr(&mut n)];
            self.drv.launch_kernel(
                self.kernels.fill_u16_pattern,
                (((elems_sc as u32) + 255) / 256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut pk,
            )?;
            let mut p_vs0 = self.kv.v_sc_base;
            let mut pv = [arg_ptr(&mut p_vs0), arg_ptr(&mut val_fp16), arg_ptr(&mut n)];
            self.drv.launch_kernel(
                self.kernels.fill_u16_pattern,
                (((elems_sc as u32) + 255) / 256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut pv,
            )?;
        }

        // Broadcast layer 0 to layers 1..43 via fast async DtoD
        let bytes_sc = (elems_sc as usize) * 2;
        for kv_l in 1..self.config.num_kv_layers() {
            let off_i4 = (kv_l * self.kv.kv_i4_layer_stride) as u64;
            let off_sc = (kv_l * self.kv.kv_sc_layer_stride) as u64;
            self.drv
                .memcpy_dtod_async(self.kv.k_int4_base + off_i4, self.kv.k_int4_base, bytes_i4, s)?;
            self.drv
                .memcpy_dtod_async(self.kv.v_int4_base + off_i4, self.kv.v_int4_base, bytes_i4, s)?;
            self.drv
                .memcpy_dtod_async(self.kv.k_sc_base + off_sc, self.kv.k_sc_base, bytes_sc, s)?;
            self.drv
                .memcpy_dtod_async(self.kv.v_sc_base + off_sc, self.kv.v_sc_base, bytes_sc, s)?;
        }

        // Build Quest INT8 page bounds for layer 0 and broadcast to layers 1..21
        let n_pages = (ctx_eff + 31) / 32;
        {
            let mut p_k = self.kv.k_int4_base;
            let mut p_ksc = self.kv.k_sc_base;
            let mut p_pmin = self.kv.k_pmin_base;
            let mut p_pmax = self.kv.k_pmax_base;
            let mut p_psc = self.kv.k_psc_base;
            let mut n_tok = ctx_eff as i32;
            let mut nhkv = self.config.n_head_kv;
            let mut params = [
                arg_ptr(&mut p_k),
                arg_ptr(&mut p_ksc),
                arg_ptr(&mut p_pmin),
                arg_ptr(&mut p_pmax),
                arg_ptr(&mut p_psc),
                arg_ptr(&mut n_tok),
                arg_ptr(&mut nhkv),
            ];
            self.drv.launch_kernel(
                self.kernels.build_quest_pages_from_k_int4,
                (n_pages as u32, self.config.n_head_kv as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        let pm_bytes = n_pages * n_kv * hd;
        let psc_bytes = n_pages * n_kv * 2;
        for ql in 1..self.config.num_layers {
            let off_pm = (ql * self.kv.quest_pm_layer_stride) as u64;
            let off_psc = (ql * self.kv.quest_psc_layer_stride) as u64;
            self.drv.memcpy_dtod_async(
                self.kv.k_pmin_base + off_pm,
                self.kv.k_pmin_base,
                pm_bytes,
                s,
            )?;
            self.drv.memcpy_dtod_async(
                self.kv.k_pmax_base + off_pm,
                self.kv.k_pmax_base,
                pm_bytes,
                s,
            )?;
            self.drv.memcpy_dtod_async(
                self.kv.k_psc_base + off_psc,
                self.kv.k_psc_base,
                psc_bytes,
                s,
            )?;
        }

        self.drv.stream_synchronize(s)?;
        self.write_i32(self.scratch.d_pos, ctx_eff as i32)?;
        Ok(())
    }

    /// Enqueue ONE complete Nanbeige4.3-3B Wave 5A decode step onto `self.stream` (100% CUDAGraph-safe!).
    fn enqueue_step(&self, run_quest: bool) -> Result<(), String> {
        let s = self.stream;
        let k = &self.kernels;
        let cfg = &self.config;
        let sc = &self.scratch;
        let kv = &self.kv;

        let mut h_dim = cfg.hidden_size;
        let mut inter_dim = cfg.intermediate_size;
        let mut q_dim = cfg.q_dim();
        let mut kv_dim = cfg.kv_dim();
        let mut n_q = cfg.n_head_q;
        let mut n_kv = cfg.n_head_kv;
        let mut eps = cfg.eps;
        let mut t1: i32 = 1;
        let mut kq_scale: f32 = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut top_p = cfg.quest_top_p;
        let mut sink_p = cfg.quest_sink_pages;
        let mut local_p = cfg.quest_local_pages;
        let mut max_sel = cfg.max_sel_pages() as i32;
        let mut n_splits = N_SPLITS;

        // 1. Q4_1 Embedding lookup via GPU d_tok_id[0]
        {
            let mut p_q4 = self.emb.q4;
            let mut p_sc = self.emb.sc;
            let mut p_mn = self.emb.mn;
            let mut p_tid = sc.d_tok_id;
            let mut p_h = sc.h;
            let mut params = [
                arg_ptr(&mut p_q4),
                arg_ptr(&mut p_sc),
                arg_ptr(&mut p_mn),
                arg_ptr(&mut p_tid),
                arg_ptr(&mut p_h),
                arg_ptr(&mut h_dim),
            ];
            self.drv.launch_kernel(
                k.embed_q4_1_lookup,
                (((h_dim as u32) + 255) / 256, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        // 2. Loop 0 (kv_l = 0..21) and Loop 1 (kv_l = 22..43)
        for loop_idx in 0..cfg.num_loops {
            let kv_base = loop_idx * cfg.num_layers;
            for il in 0..cfg.num_layers {
                let lw = &self.layers[il];
                let kv_l = kv_base + il;

                let k_i4_ptr = kv.k_int4_base + (kv_l * kv.kv_i4_layer_stride) as u64;
                let v_i4_ptr = kv.v_int4_base + (kv_l * kv.kv_i4_layer_stride) as u64;
                let k_sc_ptr = kv.k_sc_base + (kv_l * kv.kv_sc_layer_stride) as u64;
                let v_sc_ptr = kv.v_sc_base + (kv_l * kv.kv_sc_layer_stride) as u64;

                let (pmin_ptr, pmax_ptr, psc_ptr) = if loop_idx > 0 {
                    (kv.dummy_pmin, kv.dummy_pmax, kv.dummy_psc)
                } else {
                    (
                        kv.k_pmin_base + (il * kv.quest_pm_layer_stride) as u64,
                        kv.k_pmax_base + (il * kv.quest_pm_layer_stride) as u64,
                        kv.k_psc_base + (il * kv.quest_psc_layer_stride) as u64,
                    )
                };

                // Pre-Attention RMSNorm + Q8_1
                {
                    let mut p_x = sc.h;
                    let mut p_nw = lw.input_layernorm;
                    let mut p_o = sc.x_q8_3072;
                    let mut params = [
                        arg_ptr(&mut p_x),
                        arg_ptr(&mut p_nw),
                        arg_ptr(&mut p_o),
                        arg_ptr(&mut h_dim),
                        arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(
                        k.rmsnorm_q8_1_vec4,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }

                // Fused QKV GEMV (Q3_1 on middle 16L, Q4_1 on outer 6L)
                let total_qkv_rows = (q_dim + 2 * kv_dim) as u32;
                match &lw.attn {
                    AttnWeights::Q3 { wq, wk, wv, .. } => {
                        let (mut q_l, mut q_h, mut q_s, mut q_m) = (wq.lo2, wq.hi1, wq.sc, wq.mn);
                        let (mut k_l, mut k_h, mut k_s, mut k_m) = (wk.lo2, wk.hi1, wk.sc, wk.mn);
                        let (mut v_l, mut v_h, mut v_s, mut v_m) = (wv.lo2, wv.hi1, wv.sc, wv.mn);
                        let mut p_x = sc.x_q8_3072;
                        let mut p_qo = sc.q_bf16;
                        let mut p_ko = sc.k_bf16;
                        let mut p_vo = sc.v_bf16;
                        let mut params = [
                            arg_ptr(&mut q_l),
                            arg_ptr(&mut q_h),
                            arg_ptr(&mut q_s),
                            arg_ptr(&mut q_m),
                            arg_ptr(&mut k_l),
                            arg_ptr(&mut k_h),
                            arg_ptr(&mut k_s),
                            arg_ptr(&mut k_m),
                            arg_ptr(&mut v_l),
                            arg_ptr(&mut v_h),
                            arg_ptr(&mut v_s),
                            arg_ptr(&mut v_m),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qo),
                            arg_ptr(&mut p_ko),
                            arg_ptr(&mut p_vo),
                            arg_ptr(&mut q_dim),
                            arg_ptr(&mut kv_dim),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q3_1_g64_fused_qkv_t1,
                            ((total_qkv_rows + 7) / 8, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    AttnWeights::Q4 { wq, wk, wv, .. } => {
                        let (mut q_q, mut q_s, mut q_m) = (wq.q4, wq.sc, wq.mn);
                        let (mut k_q, mut k_s, mut k_m) = (wk.q4, wk.sc, wk.mn);
                        let (mut v_q, mut v_s, mut v_m) = (wv.q4, wv.sc, wv.mn);
                        let mut p_x = sc.x_q8_3072;
                        let mut p_qo = sc.q_bf16;
                        let mut p_ko = sc.k_bf16;
                        let mut p_vo = sc.v_bf16;
                        let mut params = [
                            arg_ptr(&mut q_q),
                            arg_ptr(&mut q_s),
                            arg_ptr(&mut q_m),
                            arg_ptr(&mut k_q),
                            arg_ptr(&mut k_s),
                            arg_ptr(&mut k_m),
                            arg_ptr(&mut v_q),
                            arg_ptr(&mut v_s),
                            arg_ptr(&mut v_m),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qo),
                            arg_ptr(&mut p_ko),
                            arg_ptr(&mut p_vo),
                            arg_ptr(&mut q_dim),
                            arg_ptr(&mut kv_dim),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q4_1_fused_qkv_t1,
                            ((total_qkv_rows + 3) / 4, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                }

                // Fused RoPE + INT4 KV Write + Quest Update + GQA-6 Q INT8 Quant
                {
                    let mut p_q = sc.q_bf16;
                    let mut p_k = sc.k_bf16;
                    let mut p_v = sc.v_bf16;
                    let mut p_rc = self.rope_cos;
                    let mut p_rs = self.rope_sin;
                    let mut p_ki4 = k_i4_ptr;
                    let mut p_vi4 = v_i4_ptr;
                    let mut p_ksc = k_sc_ptr;
                    let mut p_vsc = v_sc_ptr;
                    let mut p_pmn = pmin_ptr;
                    let mut p_pmx = pmax_ptr;
                    let mut p_psc = psc_ptr;
                    let mut p_pos = sc.d_pos;
                    let mut p_qrot = sc.q_rot;
                    let mut p_qi8 = sc.q_i8_4;
                    let mut p_qsum = sc.q_sum8_lane;
                    let mut p_qsc = sc.q_scale_f32;
                    let mut params = [
                        arg_ptr(&mut p_q),
                        arg_ptr(&mut p_k),
                        arg_ptr(&mut p_v),
                        arg_ptr(&mut p_rc),
                        arg_ptr(&mut p_rs),
                        arg_ptr(&mut p_ki4),
                        arg_ptr(&mut p_vi4),
                        arg_ptr(&mut p_ksc),
                        arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_pmn),
                        arg_ptr(&mut p_pmx),
                        arg_ptr(&mut p_psc),
                        arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_qrot),
                        arg_ptr(&mut p_qi8),
                        arg_ptr(&mut p_qsum),
                        arg_ptr(&mut p_qsc),
                        arg_ptr(&mut kq_scale),
                        arg_ptr(&mut n_q),
                        arg_ptr(&mut n_kv),
                    ];
                    self.drv.launch_kernel(
                        k.rope_kv_int4_write_quest_quant_q_dpos,
                        ((n_q + n_kv) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }

                // Shared-Loop Fast Quest Page Selection (Loop 0 only, refreshed every quest_refresh_stride steps!)
                let sel_pages = sc.sel_pages_loop0[il];
                let d_n_pages = sc.d_n_pages_loop0[il];
                if loop_idx == 0 && run_quest {
                    {
                        let mut p_qr = sc.q_rot;
                        let mut p_pmn = pmin_ptr;
                        let mut p_pmx = pmax_ptr;
                        let mut p_psc = psc_ptr;
                        let mut p_pos = sc.d_pos;
                        let mut p_cs = sc.quest_cand_scores;
                        let mut p_ci = sc.quest_cand_ids;
                        let mut params = [
                            arg_ptr(&mut p_qr),
                            arg_ptr(&mut p_pmn),
                            arg_ptr(&mut p_pmx),
                            arg_ptr(&mut p_psc),
                            arg_ptr(&mut p_pos),
                            arg_ptr(&mut p_cs),
                            arg_ptr(&mut p_ci),
                            arg_ptr(&mut n_kv),
                            arg_ptr(&mut top_p),
                            arg_ptr(&mut sink_p),
                            arg_ptr(&mut local_p),
                        ];
                        self.drv.launch_kernel(
                            k.quest_page_score_fast,
                            (n_kv as u32, 16, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    {
                        let mut p_cs = sc.quest_cand_scores;
                        let mut p_ci = sc.quest_cand_ids;
                        let mut p_pos = sc.d_pos;
                        let mut p_sp = sel_pages;
                        let mut p_np = d_n_pages;
                        let mut params = [
                            arg_ptr(&mut p_cs),
                            arg_ptr(&mut p_ci),
                            arg_ptr(&mut p_pos),
                            arg_ptr(&mut p_sp),
                            arg_ptr(&mut p_np),
                            arg_ptr(&mut top_p),
                            arg_ptr(&mut sink_p),
                            arg_ptr(&mut local_p),
                        ];
                        self.drv.launch_kernel(
                            k.quest_page_merge_fast,
                            (n_kv as u32, 1, 1),
                            (32, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                }

                // GQA 6:1 Sparse INT4 Flash-Decode -> BlockQ8_1 output
                {
                    let mut p_qi8 = sc.q_i8_4;
                    let mut p_qsum = sc.q_sum8_lane;
                    let mut p_qsc = sc.q_scale_f32;
                    let mut p_ki4 = k_i4_ptr;
                    let mut p_vi4 = v_i4_ptr;
                    let mut p_ksc = k_sc_ptr;
                    let mut p_vsc = v_sc_ptr;
                    let mut p_sp = sel_pages;
                    let mut p_np = d_n_pages;
                    let mut p_pos = sc.d_pos;
                    let mut p_po = sc.partial_out;
                    let mut p_pm = sc.partial_m;
                    let mut p_pl = sc.partial_l;
                    let mut params = [
                        arg_ptr(&mut p_qi8),
                        arg_ptr(&mut p_qsum),
                        arg_ptr(&mut p_qsc),
                        arg_ptr(&mut p_ki4),
                        arg_ptr(&mut p_vi4),
                        arg_ptr(&mut p_ksc),
                        arg_ptr(&mut p_vsc),
                        arg_ptr(&mut p_sp),
                        arg_ptr(&mut p_np),
                        arg_ptr(&mut p_pos),
                        arg_ptr(&mut p_po),
                        arg_ptr(&mut p_pm),
                        arg_ptr(&mut p_pl),
                        arg_ptr(&mut n_kv),
                        arg_ptr(&mut max_sel),
                        arg_ptr(&mut n_splits),
                    ];
                    self.drv.launch_kernel(
                        k.gqa6_int4_sparse_attn_split,
                        (n_kv as u32, n_splits as u32, 1),
                        (192, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }
                {
                    let mut p_po = sc.partial_out;
                    let mut p_pm = sc.partial_m;
                    let mut p_pl = sc.partial_l;
                    let mut p_oq8 = sc.x_q8_6144;
                    let mut params = [
                        arg_ptr(&mut p_po),
                        arg_ptr(&mut p_pm),
                        arg_ptr(&mut p_pl),
                        arg_ptr(&mut p_oq8),
                        arg_ptr(&mut n_splits),
                    ];
                    self.drv.launch_kernel(
                        k.gqa6_int4_combine_q8_1,
                        (n_q as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }

                // O Projection + in-place residual add
                match &lw.attn {
                    AttnWeights::Q3 { wo, .. } => {
                        let (mut l, mut hi, mut scw, mut mn) = (wo.lo2, wo.hi1, wo.sc, wo.mn);
                        let mut p_x = sc.x_q8_6144;
                        let mut p_h = sc.h;
                        let mut params = [
                            arg_ptr(&mut l),
                            arg_ptr(&mut hi),
                            arg_ptr(&mut scw),
                            arg_ptr(&mut mn),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_h),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut q_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q3_1_g64_gemv_add_res_t1,
                            (((h_dim as u32) + 3) / 4, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    AttnWeights::Q4 { wo, .. } => {
                        let (mut q4, mut scw, mut mn) = (wo.q4, wo.sc, wo.mn);
                        let mut p_x = sc.x_q8_6144;
                        let mut p_h = sc.h;
                        let mut params = [
                            arg_ptr(&mut q4),
                            arg_ptr(&mut scw),
                            arg_ptr(&mut mn),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_h),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut q_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q4_1_gemv_add_res_t1,
                            (((h_dim as u32) + 3) / 4, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                }

                // Post-Attention RMSNorm + Q8_1
                {
                    let mut p_x = sc.h;
                    let mut p_nw = lw.post_attn_layernorm;
                    let mut p_o = sc.x_q8_3072;
                    let mut params = [
                        arg_ptr(&mut p_x),
                        arg_ptr(&mut p_nw),
                        arg_ptr(&mut p_o),
                        arg_ptr(&mut h_dim),
                        arg_ptr(&mut eps),
                    ];
                    self.drv.launch_kernel(
                        k.rmsnorm_q8_1_vec4,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }

                // Fused Gate+Up+SwiGLU+Q8_1 + Down Proj + Residual Add
                match &lw.mlp {
                    MlpWeights::Q3 { wg, wu, wd } => {
                        let (mut gl, mut gh, mut gs, mut gm) = (wg.lo2, wg.hi1, wg.sc, wg.mn);
                        let (mut ul, mut uh, mut us, mut um) = (wu.lo2, wu.hi1, wu.sc, wu.mn);
                        let mut p_x = sc.x_q8_3072;
                        let mut p_o = sc.mlp_q8;
                        let mut params = [
                            arg_ptr(&mut gl),
                            arg_ptr(&mut gh),
                            arg_ptr(&mut gs),
                            arg_ptr(&mut gm),
                            arg_ptr(&mut ul),
                            arg_ptr(&mut uh),
                            arg_ptr(&mut us),
                            arg_ptr(&mut um),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut inter_dim),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q3_1_g64_fused_gate_up_swiglu_q8_1_t1,
                            ((inter_dim / 32) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;

                        let (mut dl, mut dh, mut ds, mut dm) = (wd.lo2, wd.hi1, wd.sc, wd.mn);
                        let mut p_mx = sc.mlp_q8;
                        let mut p_h = sc.h;
                        let mut params_d = [
                            arg_ptr(&mut dl),
                            arg_ptr(&mut dh),
                            arg_ptr(&mut ds),
                            arg_ptr(&mut dm),
                            arg_ptr(&mut p_mx),
                            arg_ptr(&mut p_h),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut inter_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q3_1_g64_gemv_add_res_t1,
                            (((h_dim as u32) + 3) / 4, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params_d,
                        )?;
                    }
                    MlpWeights::Q4 { wg, wu, wd } => {
                        let (mut gq, mut gs, mut gm) = (wg.q4, wg.sc, wg.mn);
                        let (mut uq, mut us, mut um) = (wu.q4, wu.sc, wu.mn);
                        let mut p_x = sc.x_q8_3072;
                        let mut p_o = sc.mlp_q8;
                        let mut params = [
                            arg_ptr(&mut gq),
                            arg_ptr(&mut gs),
                            arg_ptr(&mut gm),
                            arg_ptr(&mut uq),
                            arg_ptr(&mut us),
                            arg_ptr(&mut um),
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut inter_dim),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q4_1_fused_gate_up_swiglu_q8_1_t1,
                            ((inter_dim / 32) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;

                        let (mut dq, mut ds, mut dm) = (wd.q4, wd.sc, wd.mn);
                        let mut p_mx = sc.mlp_q8;
                        let mut p_h = sc.h;
                        let mut params_d = [
                            arg_ptr(&mut dq),
                            arg_ptr(&mut ds),
                            arg_ptr(&mut dm),
                            arg_ptr(&mut p_mx),
                            arg_ptr(&mut p_h),
                            arg_ptr(&mut h_dim),
                            arg_ptr(&mut inter_dim),
                            arg_ptr(&mut t1),
                        ];
                        self.drv.launch_kernel(
                            k.q4_1_gemv_add_res_t1,
                            (((h_dim as u32) + 3) / 4, 1, 1),
                            (128, 1, 1),
                            0,
                            s,
                            &mut params_d,
                        )?;
                    }
                }
            }

            // Final RMSNorm after Loop 0 AND after Loop 1
            if (!cfg.skip_loop_final_norm) || (loop_idx + 1 == cfg.num_loops) {
                let mut p_x = sc.h;
                let mut p_nw = self.final_norm;
                let mut p_o = sc.h_tmp;
                let mut params = [
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_nw),
                    arg_ptr(&mut p_o),
                    arg_ptr(&mut h_dim),
                    arg_ptr(&mut eps),
                ];
                self.drv.launch_kernel(
                    k.rmsnorm_bf16_nb,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
                self.drv
                    .memcpy_dtod_async(sc.h, sc.h_tmp, (h_dim as usize) * 2, s)?;
            }
        }

        // 3. Q3_1 LM Head -> logits_bf16 -> 2-stage Argmax -> d_next_tok[0]
        {
            let mut p_x = sc.h;
            let mut p_q8 = sc.x_q8_3072;
            let mut n_blks = h_dim / 32;
            let mut is_bf16: i32 = 1;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_q8),
                arg_ptr(&mut n_blks),
                arg_ptr(&mut is_bf16),
            ];
            self.drv.launch_kernel(
                k.quantize_x_q8_1_nb,
                (((n_blks as u32) + 3) / 4, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let (mut l, mut hi, mut scw, mut mn) =
                (self.lm_q3.lo2, self.lm_q3.hi1, self.lm_q3.sc, self.lm_q3.mn);
            let mut p_x = sc.x_q8_3072;
            let mut p_o = sc.logits_bf16;
            let mut v = cfg.vocab_size;
            let mut params = [
                arg_ptr(&mut l),
                arg_ptr(&mut hi),
                arg_ptr(&mut scw),
                arg_ptr(&mut mn),
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_o),
                arg_ptr(&mut v),
                arg_ptr(&mut h_dim),
                arg_ptr(&mut t1),
            ];
            self.drv.launch_kernel(
                k.q3_1_g64_gemv_t1_s16,
                (((v as u32) + 7) / 8, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_log = sc.logits_bf16;
            let mut p_bv = sc.argmax_vals;
            let mut p_bi = sc.argmax_idxs;
            let mut v = cfg.vocab_size;
            let mut p1 = [
                arg_ptr(&mut p_log),
                arg_ptr(&mut p_bv),
                arg_ptr(&mut p_bi),
                arg_ptr(&mut v),
            ];
            self.drv.launch_kernel(
                k.argmax_bf16_i32_stage1,
                (128, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut p1,
            )?;

            let mut p_out = sc.d_next_tok;
            let mut nb: i32 = 128;
            let mut p2 = [
                arg_ptr(&mut p_bv),
                arg_ptr(&mut p_bi),
                arg_ptr(&mut p_out),
                arg_ptr(&mut nb),
            ];
            self.drv.launch_kernel(
                k.argmax_bf16_i32_stage2,
                (1, 1, 1),
                (128, 1, 1),
                0,
                s,
                &mut p2,
            )?;
        }

        // 4. Advance GPU position counter d_pos[0] += 1
        {
            let mut p_pos = sc.d_pos;
            let mut params = [arg_ptr(&mut p_pos)];
            self.drv.launch_kernel(
                k.advance_d_pos_nb,
                (1, 1, 1),
                (1, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        Ok(())
    }

    pub fn capture_graph(&mut self, unroll: usize) -> Result<(), String> {
        if self.graphs.contains_key(&unroll) {
            return Ok(());
        }
        if unroll == 0 || unroll > self.max_unroll_cap {
            return Err(format!("Invalid unroll={}", unroll));
        }
        self.reset_state()?;
        self.write_i32(self.scratch.d_tok_id, 100)?;
        for _ in 0..2 {
            self.enqueue_step(true)?;
            self.drv.stream_synchronize(self.stream)?;
        }

        self.reset_state()?;
        self.drv.stream_synchronize(self.stream)?;

        let stride = self.config.quest_refresh_stride;
        self.drv
            .stream_begin_capture(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        for u in 0..unroll {
            let do_quest = unroll == 1 || (u % stride == 0);
            self.enqueue_step(do_quest)?;
            if unroll > 1 {
                let mut p_nt = self.scratch.d_next_tok;
                let mut p_tid = self.scratch.d_tok_id;
                let mut p_uout = self.scratch.u_out_tokens;
                let mut u_idx = u as i32;
                let mut params = [
                    arg_ptr(&mut p_nt),
                    arg_ptr(&mut p_tid),
                    arg_ptr(&mut p_uout),
                    arg_ptr(&mut u_idx),
                ];
                self.drv.launch_kernel(
                    self.kernels.copy_tok_u_step,
                    (1, 1, 1),
                    (1, 1, 1),
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        let graph = self.drv.stream_end_capture(self.stream)?;
        let exec = self.drv.graph_instantiate(graph)?;
        self.drv.stream_synchronize(self.stream)?;
        self.reset_state()?;
        self.graphs.insert(unroll, NbGraph { graph, exec });
        Ok(())
    }

    pub fn prefill_ids(&mut self, prompt_ids: &[i32]) -> Result<i32, String> {
        self.capture_graph(1)?;
        self.reset_state()?;
        let exec1 = self.graphs[&1].exec;
        for &tid in prompt_ids {
            self.write_i32(self.scratch.d_tok_id, tid)?;
            self.drv.graph_launch(exec1, self.stream)?;
            self.drv.stream_synchronize(self.stream)?;
        }
        Ok(self.read_i32_vec(self.scratch.d_next_tok, 1)?[0])
    }

    pub fn decode_u_chunks(
        &mut self,
        start_tok: i32,
        n_chunks: usize,
        unroll: usize,
    ) -> Result<(Vec<i32>, NbDecodeStats), String> {
        self.capture_graph(unroll)?;
        let exec_u = self.graphs[&unroll].exec;
        let total_toks = n_chunks * unroll;
        let dev_all = self.drv.mem_alloc(total_toks.max(1) * 4)?;

        self.write_i32(self.scratch.d_tok_id, start_tok)?;
        let ev0 = self.drv.event_create()?;
        let ev1 = self.drv.event_create()?;
        self.drv.stream_synchronize(self.stream)?;

        let t_wall0 = Instant::now();
        self.drv.event_record(ev0, self.stream)?;
        let t_sub0 = Instant::now();
        for c in 0..n_chunks {
            self.drv.graph_launch(exec_u, self.stream)?;
            self.drv.memcpy_dtod_async(
                dev_all + (c * unroll * 4) as u64,
                self.scratch.u_out_tokens,
                unroll * 4,
                self.stream,
            )?;
        }
        let host_sub_us = t_sub0.elapsed().as_secs_f64() * 1e6;
        self.drv.event_record(ev1, self.stream)?;
        self.drv.event_synchronize(ev1)?;

        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = self.drv.event_elapsed_ms(ev0, ev1)? as f64;
        let toks = self.read_i32_vec(dev_all, total_toks)?;
        self.drv.mem_free(dev_all)?;
        self.drv.event_destroy(ev0)?;
        self.drv.event_destroy(ev1)?;

        let stats = NbDecodeStats {
            tokens: total_toks,
            gpu_ms,
            wall_ms,
            tok_s_gpu: (total_toks as f64) / (gpu_ms / 1000.0).max(1e-9),
            tok_s_wall: (total_toks as f64) / (wall_ms / 1000.0).max(1e-9),
            ms_tok_gpu: gpu_ms / (total_toks.max(1) as f64),
            host_us_per_graph: host_sub_us / (n_chunks.max(1) as f64),
        };
        Ok((toks, stats))
    }
}

impl Drop for NanbeigeRustEngine {
    fn drop(&mut self) {
        let _ = self.drv.stream_synchronize(self.stream);
        for (_, g) in self.graphs.drain() {
            let _ = self.drv.graph_exec_destroy(g.exec);
            let _ = self.drv.graph_destroy(g.graph);
        }
        for &p in &self.scratch.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        for &p in &self.kv.all_allocs {
            let _ = self.drv.mem_free(p);
        }
        let _ = self.drv.mem_free(self.weights_base);
        let _ = self.drv.module_unload(self.m_aux);
        let _ = self.drv.module_unload(self.m_w4);
        let _ = self.drv.module_unload(self.m_base);
        let _ = self.drv.stream_destroy(self.stream);
        let _ = self.drv.ctx_destroy(self.ctx);
    }
}
