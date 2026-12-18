//! Pure Native Rust `LFM3-1.7B` Zero-VRAM `Suffix-Trie M=5` (deterministic 0-`atomicAdd` M=5 FFN;
//! note `B=1` `v8` uses `atomicAdd` compaction with ~1-ULP FP order variance across runs)
//! Speculative Decoder!
//!
//! - `< 2 us` Native Rust `SuffixTrieMatcher` (`n = 8..2`, longest-match-first, periodic continuation)
//! - 1-Read `M=5` `CUDAGraph` Verification (`int4_gemv_m5_lop3_k2048_kernel` + 1-launch fused
//!   `lfm3_shortconv_l7_interleaved_m5_kernel` + batched INT8 Paged GQA + exact `v8` BitPlane-LOP3 MLP
//!   + batched `C2F-128` LM Head) with `0 MB` extra model weights!
//! - O(1) zero-replay `conv_state` + KV `cur_len` rollback on partial acceptance!

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use super::{arg_ptr, Lfm3Engine, OpWeights, NUM_CONV_LAYERS};
use crate::cuda_driver::{
    CUdeviceptr, CUfunction, CUgraph, CUgraphExec, CUmodule, CU_STREAM_CAPTURE_MODE_RELAXED,
};

const M_VERIFY: usize = 5;
const DRAFT_K: usize = 4;

/// `< 2 us` O(1) Longest-Suffix (`n = max_n..min_n`) Prompt+Output N-Gram Draft Matcher.
pub struct SuffixTrieMatcher {
    min_n: usize,
    max_n: usize,
    tables: Vec<HashMap<u64, usize>>,
}

impl SuffixTrieMatcher {
    pub fn new(min_n: usize, max_n: usize) -> Self {
        let mut tables = Vec::with_capacity(max_n + 1);
        for _ in 0..=max_n {
            tables.push(HashMap::with_capacity(1024));
        }
        Self {
            min_n,
            max_n,
            tables,
        }
    }

    #[inline]
    fn hash_slice(s: &[i64]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in s {
            h ^= v as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    pub fn index_prefix(&mut self, seq: &[i64]) {
        let cur_len = seq.len();
        for end_idx in self.min_n..=cur_len {
            self.index_at(seq, end_idx);
        }
    }

    #[inline]
    pub fn index_at(&mut self, seq: &[i64], end_idx: usize) {
        for n in self.min_n..=self.max_n {
            if end_idx >= n {
                let h = Self::hash_slice(&seq[end_idx - n..end_idx]);
                self.tables[n].insert(h, end_idx);
            }
        }
    }

    #[inline]
    pub fn match_draft(&self, seq: &[i64], draft_k: usize) -> Option<[i64; DRAFT_K]> {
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
                // Verify exact slice equality (zero hash-collision risk!)
                if seq[hit_end - n..hit_end] != seq[cur_len - n..cur_len] {
                    continue;
                }
                let avail = cur_len - hit_end;
                let mut out = [0i64; DRAFT_K];
                if avail >= draft_k {
                    for i in 0..draft_k {
                        out[i] = seq[hit_end + i];
                    }
                    return Some(out);
                } else if avail >= 2 {
                    for i in 0..draft_k {
                        out[i] = seq[hit_end + (i % avail)];
                    }
                    return Some(out);
                }
            }
        }
        None
    }
}

pub struct SuffixM5Stats {
    pub prompt_len: usize,
    pub new_tokens: usize,
    pub verify_calls: usize,
    pub b1_fallbacks: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub alpha: f64,
    pub tau_verify: f64,
    pub tau_overall: f64,
    pub avg_match_us: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
}

pub struct Lfm3SuffixM5Runner {
    m_m5: CUmodule,
    m_ffn_m5: Option<CUmodule>,
    f_embed_rope_m5: CUfunction,
    f_shortconv_m5: CUfunction,
    f_gemv_m5_k2048: CUfunction,
    f_sandwich_vec8: CUfunction,
    f_ffn_w13_m5: Option<CUfunction>,
    f_ffn_w2_s1_m5: Option<CUfunction>,
    f_ffn_w2_epi_m5: Option<CUfunction>,
    f_ffn_w13_m1: Option<CUfunction>,
    f_ffn_w2_s1_m1: Option<CUfunction>,
    f_ffn_w2_epi_m1: Option<CUfunction>,
    f_c2f_proj_m5: Option<CUfunction>,
    f_coarse_lm_m5: Option<CUfunction>,
    // 4 KB Pinned Host staging page (for 1-shot async DMA into fast VRAM v_meta_dev!)
    pinned_meta_host: *mut c_void,
    v_meta_dev: CUdeviceptr,
    // Static M=5 scratch buffers (< 4 MiB VRAM total — all in fast VRAM/L2!)
    v_tok_ids: CUdeviceptr,     // [5] i64 (VRAM v_meta_dev + 0)
    v_positions: CUdeviceptr,   // [5] i32 (VRAM v_meta_dev + 64)
    v_seq_lens: CUdeviceptr,    // [5] i32 (VRAM v_meta_dev + 128)
    v_full_slots: CUdeviceptr,  // [5] i32 (VRAM v_meta_dev + 192)
    v_slid_slots: CUdeviceptr,  // [5] i32 (VRAM v_meta_dev + 256)
    v_full_bt: CUdeviceptr,     // [5, max_blocks] i32
    v_slid_bt: CUdeviceptr,     // [5, max_blocks] i32
    fcos_m5: CUdeviceptr,       // [5, 128] f32
    fsin_m5: CUdeviceptr,       // [5, 128] f32
    scos_m5: CUdeviceptr,       // [5, 128] f32
    ssin_m5: CUdeviceptr,       // [5, 128] f32
    h_m5: CUdeviceptr,          // [5, 2048] bf16
    h_norm_m5: CUdeviceptr,     // [5, 2048] bf16
    bcx_m5: CUdeviceptr,        // [5, 6144] bf16
    qkvg_m5: CUdeviceptr,       // [5, 3088] bf16
    q_rot_m5: CUdeviceptr,      // [5, 16, 128] bf16
    gate_m5: CUdeviceptr,       // [5, 16] bf16
    op_out_m5: CUdeviceptr,     // [5, 2048] bf16
    act_m5: CUdeviceptr,        // [5, 7680] bf16
    w2_partial_m5: CUdeviceptr, // [14, 5, 2048] f32
    conv_hist: Vec<CUdeviceptr>,// 13 x [5, 2048, 7] bf16
    c2f_q_m5: CUdeviceptr,      // [5, 128] bf16
    c2f_q_partial_m5: CUdeviceptr, // [16, 5, 128] f32
    c2f_cand_ids: CUdeviceptr,  // [5, 512] i32
    c2f_cand_sc: CUdeviceptr,   // [5, 768] f32
    v_next_toks: CUdeviceptr,   // [5] i64 (mapped pinned +320)
    all_allocs: Vec<CUdeviceptr>,
    graph_m5: Option<(CUgraph, CUgraphExec)>,
    graph_b1_det: Option<(CUgraph, CUgraphExec)>,
}

impl Lfm3SuffixM5Runner {
    fn alloc_zero(
        eng: &Lfm3Engine,
        bytes: usize,
        all: &mut Vec<CUdeviceptr>,
    ) -> Result<CUdeviceptr, String> {
        let p = eng.drv.mem_alloc(bytes)?;
        eng.drv.memset_d8(p, 0, bytes)?;
        all.push(p);
        Ok(p)
    }

    pub fn load(eng: &Lfm3Engine, model_dir: &Path) -> Result<Self, String> {
        let ptx_path = model_dir.join("lfm3_m5_verify.ptx");
        let ptx_bytes = std::fs::read(&ptx_path)
            .map_err(|e| format!("Failed to read {}: {}", ptx_path.display(), e))?;
        let m_m5 = eng.drv.module_load_data(&ptx_bytes)?;

        let f_embed_rope_m5 = eng
            .drv
            .module_get_function(m_m5, "lfm3_embed_rope_gather_m5_kernel")?;
        let f_shortconv_m5 = eng
            .drv
            .module_get_function(m_m5, "lfm3_shortconv_l7_interleaved_m5_kernel")?;
        let f_gemv_m5_k2048 = eng
            .drv
            .module_get_function(eng.module, "int4_gemv_m5_lop3_k2048_kernel")?;
        let f_sandwich_vec8 = eng
            .drv
            .module_get_function(eng.module, "sandwich_norm_residual_bf16_vec8_kernel")?;

        let ffn_ptx_path = model_dir.join("lfm3_m5_ffn.ptx");
        let (m_ffn_m5, f_ffn_w13_m5, f_ffn_w2_s1_m5, f_ffn_w2_epi_m5, f_ffn_w13_m1, f_ffn_w2_s1_m1, f_ffn_w2_epi_m1, f_c2f_proj_m5, f_coarse_lm_m5) =
            if ffn_ptx_path.is_file() {
                let bytes = std::fs::read(&ffn_ptx_path)
                    .map_err(|e| format!("Failed to read {}: {}", ffn_ptx_path.display(), e))?;
                let mf = eng.drv.module_load_data(&bytes)?;
                let fw13 = eng
                    .drv
                    .module_get_function(mf, "fused_norm_bp_w1_w3_swiglu_m5_kernel")?;
                let fw2s1 = eng
                    .drv
                    .module_get_function(mf, "ktransposed_w2_m5_stage1_kernel")?;
                let fw2epi = eng
                    .drv
                    .module_get_function(mf, "ktransposed_w2_m5_sandwich_epilogue_kernel")?;
                let fw13_1 = eng
                    .drv
                    .module_get_function(mf, "fused_norm_bp_w1_w3_swiglu_m1_kernel")
                    .ok();
                let fw2s1_1 = eng
                    .drv
                    .module_get_function(mf, "ktransposed_w2_m1_stage1_kernel")
                    .ok();
                let fw2epi_1 = eng
                    .drv
                    .module_get_function(mf, "ktransposed_w2_m1_sandwich_epilogue_kernel")
                    .ok();
                let fc2f5 = eng
                    .drv
                    .module_get_function(mf, "c2f_proj_128_m5_kernel")
                    .ok();
                let fclm5 = eng
                    .drv
                    .module_get_function(mf, "coarse_lm_head_r128_top2_m5_kernel")
                    .ok();
                (Some(mf), Some(fw13), Some(fw2s1), Some(fw2epi), fw13_1, fw2s1_1, fw2epi_1, fc2f5, fclm5)
            } else {
                (None, None, None, None, None, None, None, None, None)
            };

        let d = eng.config.hidden_size as usize;
        let inter = eng.config.intermediate_size as usize;
        let hd = eng.config.head_dim as usize;
        let n_q = eng.config.num_q_heads as usize;
        let l_c = eng.config.conv_l_cache as usize;
        let max_blks = eng.cache.max_blocks_per_seq;

        let (pinned_meta_host, _unused_dptr) = eng.drv.mem_host_alloc_mapped(4096)?;
        unsafe {
            std::ptr::write_bytes(pinned_meta_host as *mut u8, 0, 4096);
        }

        let mut all = Vec::new();
        // Contiguous 384-byte VRAM metadata block (fast GPU L2/VRAM reads + 1-shot pinned async DMA!)
        let v_meta_dev = Self::alloc_zero(eng, 384, &mut all)?;
        let v_tok_ids = v_meta_dev + 0;
        let v_positions = v_meta_dev + 64;
        let v_seq_lens = v_meta_dev + 128;
        let v_full_slots = v_meta_dev + 192;
        let v_slid_slots = v_meta_dev + 256;
        let v_next_toks = v_meta_dev + 320;
        let v_full_bt = Self::alloc_zero(eng, M_VERIFY * max_blks * 4, &mut all)?;
        let v_slid_bt = Self::alloc_zero(eng, M_VERIFY * max_blks * 4, &mut all)?;
        let fcos_m5 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let fsin_m5 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let scos_m5 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let ssin_m5 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let h_m5 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let h_norm_m5 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let bcx_m5 = Self::alloc_zero(eng, M_VERIFY * (3 * d) * 2, &mut all)?;
        let qkvg_m5 = Self::alloc_zero(eng, M_VERIFY * 3088 * 2, &mut all)?;
        let q_rot_m5 = Self::alloc_zero(eng, M_VERIFY * n_q * hd * 2, &mut all)?;
        let gate_m5 = Self::alloc_zero(eng, M_VERIFY * n_q * 2, &mut all)?;
        let op_out_m5 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let act_m5 = Self::alloc_zero(eng, M_VERIFY * inter * 2, &mut all)?;
        let w2_partial_m5 = Self::alloc_zero(eng, 14 * M_VERIFY * d * 4, &mut all)?;
        let mut conv_hist = Vec::with_capacity(NUM_CONV_LAYERS);
        for _ in 0..NUM_CONV_LAYERS {
            conv_hist.push(Self::alloc_zero(eng, M_VERIFY * d * l_c * 2, &mut all)?);
        }
        let c2f_q_m5 = Self::alloc_zero(eng, M_VERIFY * 128 * 2, &mut all)?;
        let c2f_q_partial_m5 = Self::alloc_zero(eng, 16 * M_VERIFY * 128 * 4, &mut all)?;
        let c2f_cand_ids = Self::alloc_zero(eng, M_VERIFY * 512 * 4, &mut all)?;
        let c2f_cand_sc = Self::alloc_zero(eng, M_VERIFY * 768 * 4, &mut all)?;

        // Pre-populate static block tables [5, max_blocks] matching reset_for_fresh_sequence()
        // (logical b -> physical b + 1 for full; (b % slid_ring_blocks) + 1 for sliding; block 0 is scratch sink).
        // slid_ring_blocks = (sliding_window / bs) + 2 = 18 blocks (288 slots > 256 + M_VERIFY) so rejected
        // speculative draft tokens NEVER overwrite live in-window KV slots past cur_len >= 256!
        let mut fbt_5 = vec![0i32; M_VERIFY * max_blks];
        let mut sbt_5 = vec![0i32; M_VERIFY * max_blks];
        let max_slid = (((eng.config.sliding_window / eng.config.block_size) as usize) + 2)
            .min(eng.cache.num_sliding_blocks.saturating_sub(1))
            .max(1);
        for m in 0..M_VERIFY {
            for b in 0..max_blks {
                fbt_5[m * max_blks + b] = (b + 1) as i32;
                sbt_5[m * max_blks + b] = ((b % max_slid) + 1) as i32;
            }
        }
        eng.write_i32_slice(v_full_bt, &fbt_5)?;
        eng.write_i32_slice(v_slid_bt, &sbt_5)?;

        Ok(Self {
            m_m5,
            m_ffn_m5,
            f_embed_rope_m5,
            f_shortconv_m5,
            f_gemv_m5_k2048,
            f_sandwich_vec8,
            f_ffn_w13_m5,
            f_ffn_w2_s1_m5,
            f_ffn_w2_epi_m5,
            f_ffn_w13_m1,
            f_ffn_w2_s1_m1,
            f_ffn_w2_epi_m1,
            f_c2f_proj_m5,
            f_coarse_lm_m5,
            pinned_meta_host,
            v_meta_dev,
            v_tok_ids,
            v_positions,
            v_seq_lens,
            v_full_slots,
            v_slid_slots,
            v_full_bt,
            v_slid_bt,
            fcos_m5,
            fsin_m5,
            scos_m5,
            ssin_m5,
            h_m5,
            h_norm_m5,
            bcx_m5,
            qkvg_m5,
            q_rot_m5,
            gate_m5,
            op_out_m5,
            act_m5,
            w2_partial_m5,
            conv_hist,
            c2f_q_m5,
            c2f_q_partial_m5,
            c2f_cand_ids,
            c2f_cand_sc,
            v_next_toks,
            all_allocs: all,
            graph_m5: None,
            graph_b1_det: None,
        })
    }

    /// 0-ULP Deterministic M=1 Forward (ZERO atomicAdd — bit-exact with M=5 verify!).
    fn enqueue_step_b1_det(&self, eng: &Lfm3Engine) -> Result<(), String> {
        let s = eng.stream;
        let k = &eng.kernels;
        let cfg = &eng.config;
        let sc = &eng.scratch;
        let ca = &eng.cache;

        let fw13 = self.f_ffn_w13_m1.ok_or("Missing fused_norm_bp_w1_w3_swiglu_m1_kernel")?;
        let fw2s1 = self.f_ffn_w2_s1_m1.ok_or("Missing ktransposed_w2_m1_stage1_kernel")?;
        let fw2epi = self.f_ffn_w2_epi_m1.ok_or("Missing ktransposed_w2_m1_sandwich_epilogue_kernel")?;

        let mut d_i32 = cfg.hidden_size;
        let mut hd_i32 = cfg.head_dim;
        let mut eps = cfg.norm_eps;
        let mut n_q = cfg.num_q_heads;
        let mut n_kv = cfg.num_kv_heads;
        let mut max_blks = ca.max_blocks_per_seq as i32;
        let mut blk_sz = cfg.block_size;
        let mut inter = cfg.intermediate_size;
        let mut use_poly = cfg.use_poly_swiglu;
        let mut split_k: i32 = 14;
        let mut m1_i32: i32 = 1;
        let num_layers = eng.layers.len();

        // 0. Embed + 4x RoPE Gather (M=1)
        {
            let mut p_tok = self.v_tok_ids;
            let mut p_pos = self.v_positions;
            let mut p_emb = eng.embed_tokens;
            let mut p_fc = eng.full_cos;
            let mut p_fs = eng.full_sin;
            let mut p_sc = eng.sliding_cos;
            let mut p_ss = eng.sliding_sin;
            let mut p_oh = self.h_m5;
            let mut p_ofc = self.fcos_m5;
            let mut p_ofs = self.fsin_m5;
            let mut p_osc = self.scos_m5;
            let mut p_oss = self.ssin_m5;
            let mut params = [
                arg_ptr(&mut p_tok), arg_ptr(&mut p_pos), arg_ptr(&mut p_emb),
                arg_ptr(&mut p_fc), arg_ptr(&mut p_fs), arg_ptr(&mut p_sc), arg_ptr(&mut p_ss),
                arg_ptr(&mut p_oh), arg_ptr(&mut p_ofc), arg_ptr(&mut p_ofs),
                arg_ptr(&mut p_osc), arg_ptr(&mut p_oss), arg_ptr(&mut d_i32), arg_ptr(&mut hd_i32),
            ];
            eng.drv.launch_kernel(self.f_embed_rope_m5, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }

        for (layer_idx, layer) in eng.layers.iter().enumerate() {
            {
                let mut p_x = self.h_m5;
                let mut p_w = layer.operator_norm;
                let mut p_o = self.h_norm_m5;
                let mut params = [
                    arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o),
                    arg_ptr(&mut d_i32), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(k.rmsnorm_bf16_vec8, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }

            match &layer.op {
                OpWeights::Conv { conv_idx, conv_weight, in_proj, out_proj, .. } => {
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = in_proj.qw;
                        let mut p_sc = in_proj.sc;
                        let mut p_zr = in_proj.zr;
                        let mut p_o = self.bcx_m5;
                        let mut n_6144: i32 = 6144;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut n_6144),
                        ];
                        eng.drv.launch_kernel(k.int4_gemv_bf16_b1_k2048, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_bcx = self.bcx_m5;
                        let mut p_cs = ca.conv_states[*conv_idx];
                        let mut p_cw = *conv_weight;
                        let mut p_ch = self.conv_hist[*conv_idx];
                        let mut p_y = self.h_norm_m5;
                        let mut params = [
                            arg_ptr(&mut p_bcx), arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                            arg_ptr(&mut p_ch), arg_ptr(&mut p_y), arg_ptr(&mut m1_i32), arg_ptr(&mut d_i32),
                        ];
                        eng.drv.launch_kernel(self.f_shortconv_m5, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = out_proj.qw;
                        let mut p_sc = out_proj.sc;
                        let mut p_zr = out_proj.zr;
                        let mut p_o = self.op_out_m5;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(k.int4_gemv_bf16_b1_k2048, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                }
                OpWeights::Attn { is_sliding, kv_idx, q_norm, k_norm, qkvg, o_proj } => {
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = qkvg.qw;
                        let mut p_sc = qkvg.sc;
                        let mut p_zr = qkvg.zr;
                        let mut p_o = self.qkvg_m5;
                        let mut n_3088: i32 = 3088;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut n_3088),
                        ];
                        eng.drv.launch_kernel(k.int4_gemv_bf16_b1_k2048, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    let (k_ci8, v_ci8, k_sc, v_sc, cos_b, sin_b, slots, bt, mut window) = if *is_sliding {
                        (ca.sliding_k_i8[*kv_idx], ca.sliding_v_i8[*kv_idx], ca.sliding_k_sc[*kv_idx], ca.sliding_v_sc[*kv_idx],
                         self.scos_m5, self.ssin_m5, self.v_slid_slots, self.v_slid_bt, cfg.sliding_window)
                    } else {
                        (ca.full_k_i8[*kv_idx], ca.full_v_i8[*kv_idx], ca.full_k_sc[*kv_idx], ca.full_v_sc[*kv_idx],
                         self.fcos_m5, self.fsin_m5, self.v_full_slots, self.v_full_bt, 0i32)
                    };
                    {
                        let mut p_qkvg = self.qkvg_m5;
                        let mut p_qn = *q_norm;
                        let mut p_kn = *k_norm;
                        let mut p_cos = cos_b;
                        let mut p_sin = sin_b;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_slots = slots;
                        let mut p_qout = self.q_rot_m5;
                        let mut p_gout = self.gate_m5;
                        let mut params = [
                            arg_ptr(&mut p_qkvg), arg_ptr(&mut p_qn), arg_ptr(&mut p_kn),
                            arg_ptr(&mut p_cos), arg_ptr(&mut p_sin), arg_ptr(&mut p_ki8), arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc), arg_ptr(&mut p_slots),
                            arg_ptr(&mut p_qout), arg_ptr(&mut p_gout),
                            arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut hd_i32), arg_ptr(&mut eps),
                        ];
                        eng.drv.launch_kernel(k.fused_qk_norm_partial_rope_kv_write_int8, (1, (n_q + n_kv) as u32, 1), ((hd_i32 / 2) as u32, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_q = self.q_rot_m5;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_sl = self.v_seq_lens;
                        let mut p_g = self.gate_m5;
                        let mut p_out = self.h_norm_m5;
                        let mut params = [
                            arg_ptr(&mut p_q), arg_ptr(&mut p_ki8), arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc), arg_ptr(&mut p_bt),
                            arg_ptr(&mut p_sl), arg_ptr(&mut p_g), arg_ptr(&mut p_out),
                            arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut max_blks),
                            arg_ptr(&mut blk_sz), arg_ptr(&mut window),
                        ];
                        eng.drv.launch_kernel(k.fused_paged_gqa_decode_gated_int8_d128, (n_q as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = o_proj.qw;
                        let mut p_sc = o_proj.sc;
                        let mut p_zr = o_proj.zr;
                        let mut p_o = self.op_out_m5;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(k.int4_gemv_bf16_b1_k2048, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                }
            }

            {
                let mut p_op = self.op_out_m5;
                let mut p_pw = layer.post_operator_norm;
                let mut p_res = self.h_m5;
                let mut p_out = self.h_m5;
                let mut params = [
                    arg_ptr(&mut p_op), arg_ptr(&mut p_pw), arg_ptr(&mut p_res),
                    arg_ptr(&mut p_out), arg_ptr(&mut d_i32), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(self.f_sandwich_vec8, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }

            let is_outer = layer_idx == 0 || layer_idx + 1 == num_layers;
            let mut gate_thresh = if is_outer { cfg.outer_gate_thresh } else { cfg.cascaded_gate_thresh };
            {
                let mut p_h = self.h_m5;
                let mut p_nw = layer.ffn_norm;
                let mut p_hi = layer.bp.w1_hi;
                let mut p_lo = layer.bp.w1_lo;
                let mut p_w1sc = layer.bp.w1_sc;
                let mut p_w1zr = layer.bp.w1_zr;
                let mut p_w3qw = layer.bp.w3_qw;
                let mut p_w3sc = layer.bp.w3_sc;
                let mut p_w3zr = layer.bp.w3_zr;
                let mut p_act = self.act_m5;
                let mut params = [
                    arg_ptr(&mut p_h), arg_ptr(&mut p_nw), arg_ptr(&mut p_hi), arg_ptr(&mut p_lo),
                    arg_ptr(&mut p_w1sc), arg_ptr(&mut p_w1zr), arg_ptr(&mut p_w3qw),
                    arg_ptr(&mut p_w3sc), arg_ptr(&mut p_w3zr), arg_ptr(&mut p_act),
                    arg_ptr(&mut inter), arg_ptr(&mut eps), arg_ptr(&mut gate_thresh), arg_ptr(&mut use_poly),
                ];
                eng.drv.launch_kernel(fw13, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let mut p_act = self.act_m5;
                let mut p_w2qw = layer.bp.w2_t_qw;
                let mut p_w2sc = layer.bp.w2_t_sc;
                let mut p_w2zr = layer.bp.w2_t_zr;
                let mut p_part = self.w2_partial_m5;
                let mut params = [
                    arg_ptr(&mut p_act), arg_ptr(&mut p_w2qw), arg_ptr(&mut p_w2sc),
                    arg_ptr(&mut p_w2zr), arg_ptr(&mut p_part), arg_ptr(&mut inter),
                ];
                eng.drv.launch_kernel(fw2s1, (8, split_k as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let mut p_part = self.w2_partial_m5;
                let mut p_pw = layer.post_ffn_norm;
                let mut p_h = self.h_m5;
                let mut params = [
                    arg_ptr(&mut p_part), arg_ptr(&mut p_pw), arg_ptr(&mut p_h),
                    arg_ptr(&mut split_k), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(fw2epi, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
        }

        // Final RMSNorm + C2F-128 LM Head (M=1)
        {
            let mut p_x = self.h_m5;
            let mut p_w = eng.embedding_norm;
            let mut p_o = self.h_norm_m5;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o),
                arg_ptr(&mut d_i32), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(k.rmsnorm_bf16_vec8, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_x = self.h_norm_m5;
            let mut p_v = eng.c2f.v_proj;
            let mut p_q = self.c2f_q_m5;
            let mut p_qp = sc.c2f_q_partial;
            let mut p_dc = sc.c2f_done_cnt;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_v), arg_ptr(&mut p_q),
                arg_ptr(&mut p_qp), arg_ptr(&mut p_dc),
            ];
            eng.drv.launch_kernel(k.c2f_proj_128_b1, (16, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_q = self.c2f_q_m5;
            let mut p_uqw = eng.c2f.u_qw;
            let mut p_usc = eng.c2f.u_sc;
            let mut p_uzr = eng.c2f.u_zr;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_perm = eng.c2f.perm_ids;
            let mut vocab = cfg.vocab_size;
            let mut params = [
                arg_ptr(&mut p_q), arg_ptr(&mut p_uqw), arg_ptr(&mut p_usc), arg_ptr(&mut p_uzr),
                arg_ptr(&mut p_cids), arg_ptr(&mut p_perm), arg_ptr(&mut vocab),
            ];
            eng.drv.launch_kernel(k.coarse_lm_head_r128_top2, (256, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_x = self.h_norm_m5;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_fqw = eng.c2f.full_qw;
            let mut p_fsc = eng.c2f.full_sc;
            let mut p_fzr = eng.c2f.full_zr;
            let mut p_cscores = self.c2f_cand_sc;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_cids), arg_ptr(&mut p_fqw),
                arg_ptr(&mut p_fsc), arg_ptr(&mut p_fzr), arg_ptr(&mut p_cscores),
            ];
            eng.drv.launch_kernel(k.fine_lm_head_768, (192, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_cscores = self.c2f_cand_sc;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_out = self.v_next_toks;
            let mut params = [
                arg_ptr(&mut p_cscores), arg_ptr(&mut p_cids), arg_ptr(&mut p_out),
            ];
            eng.drv.launch_kernel(k.argmax_768_cand, (1, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        Ok(())
    }

    fn enqueue_verify_m5(&self, eng: &Lfm3Engine, dbg_sync: bool) -> Result<(), String> {
        let s = eng.stream;
        let k = &eng.kernels;
        let cfg = &eng.config;
        let sc = &eng.scratch;
        let ca = &eng.cache;

        let check_dbg = |tag: &str| -> Result<(), String> {
            if dbg_sync {
                eng.drv
                    .stream_synchronize(s)
                    .map_err(|e| format!("[M5 warmup fault at {}] {}", tag, e))?;
            }
            Ok(())
        };

        let mut d_i32 = cfg.hidden_size;
        let mut hd_i32 = cfg.head_dim;
        let mut eps = cfg.norm_eps;
        let mut n_q = cfg.num_q_heads;
        let mut n_kv = cfg.num_kv_heads;
        let mut max_blks = ca.max_blocks_per_seq as i32;
        let mut blk_sz = cfg.block_size;
        let mut inter = cfg.intermediate_size;
        let mut use_poly = cfg.use_poly_swiglu;
        let mut self_reset: i32 = 1;
        let mut split_k: i32 = 14;
        let mut m5_i32: i32 = M_VERIFY as i32;
        let smem_m5_lop3: u32 = (M_VERIFY * 4352) as u32;
        let num_layers = eng.layers.len();
        let row_bytes_h: u64 = (cfg.hidden_size as u64) * 2;

        // 0. Embed + 4x RoPE Gather (M=5 in 1 launch!)
        {
            let mut p_tok = self.v_tok_ids;
            let mut p_pos = self.v_positions;
            let mut p_emb = eng.embed_tokens;
            let mut p_fc = eng.full_cos;
            let mut p_fs = eng.full_sin;
            let mut p_sc = eng.sliding_cos;
            let mut p_ss = eng.sliding_sin;
            let mut p_oh = self.h_m5;
            let mut p_ofc = self.fcos_m5;
            let mut p_ofs = self.fsin_m5;
            let mut p_osc = self.scos_m5;
            let mut p_oss = self.ssin_m5;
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
                arg_ptr(&mut d_i32),
                arg_ptr(&mut hd_i32), // stride = 128 floats per position!
            ];
            eng.drv
                .launch_kernel(self.f_embed_rope_m5, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            check_dbg("embed_rope_m5")?;
        }

        // 1. 24-Layer Forward (1-Read M=5 Conv/Attn + 1-Read M=5 BitPlane-LOP3 FFN w/ Fused Next-Layer RMSNorm!)
        let mut h_norm_ready = false;
        for (layer_idx, layer) in eng.layers.iter().enumerate() {
            // 1a. Pre-Operator RMSNorm [5, 2048] (skipped on layers 1..23 when fused into previous FFN epilogue!)
            if !h_norm_ready {
                let mut p_x = self.h_m5;
                let mut p_w = layer.operator_norm;
                let mut p_o = self.h_norm_m5;
                let mut params = [
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_w),
                    arg_ptr(&mut p_o),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(
                    k.rmsnorm_bf16_vec8,
                    (M_VERIFY as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
            }
            h_norm_ready = false;

            // 1b. Conv or Attention Operator
            match &layer.op {
                OpWeights::Conv {
                    conv_idx,
                    conv_weight,
                    in_proj,
                    out_proj,
                    ..
                } => {
                    // 1-Read M=5 Conv in_proj (6144 x 2048)
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = in_proj.qw;
                        let mut p_sc = in_proj.sc;
                        let mut p_zr = in_proj.zr;
                        let mut p_o = self.bcx_m5;
                        let mut n_6144: i32 = 6144;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut n_6144),
                        ];
                        eng.drv.launch_kernel(
                            self.f_gemv_m5_k2048,
                            (84, 1, 1),
                            (256, 1, 1),
                            smem_m5_lop3,
                            s,
                            &mut params,
                        )?;
                    }
                    // 1-Launch M=5 Sequential ShortConv L=7 + conv_hist snapshot
                    {
                        let mut p_bcx = self.bcx_m5;
                        let mut p_cs = ca.conv_states[*conv_idx];
                        let mut p_cw = *conv_weight;
                        let mut p_ch = self.conv_hist[*conv_idx];
                        let mut p_y = self.h_norm_m5;
                        let mut params = [
                            arg_ptr(&mut p_bcx),
                            arg_ptr(&mut p_cs),
                            arg_ptr(&mut p_cw),
                            arg_ptr(&mut p_ch),
                            arg_ptr(&mut p_y),
                            arg_ptr(&mut m5_i32),
                            arg_ptr(&mut d_i32),
                        ];
                        eng.drv.launch_kernel(
                            self.f_shortconv_m5,
                            (8, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    // 1-Read M=5 Conv out_proj (2048 x 2048)
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = out_proj.qw;
                        let mut p_sc = out_proj.sc;
                        let mut p_zr = out_proj.zr;
                        let mut p_o = self.op_out_m5;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(
                            self.f_gemv_m5_k2048,
                            (84, 1, 1),
                            (256, 1, 1),
                            smem_m5_lop3,
                            s,
                            &mut params,
                        )?;
                    }
                }
                OpWeights::Attn {
                    is_sliding,
                    kv_idx,
                    q_norm,
                    k_norm,
                    qkvg,
                    o_proj,
                } => {
                    // 1-Read M=5 QKVG (3088 x 2048)
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = qkvg.qw;
                        let mut p_sc = qkvg.sc;
                        let mut p_zr = qkvg.zr;
                        let mut p_o = self.qkvg_m5;
                        let mut n_3088: i32 = 3088;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut n_3088),
                        ];
                        eng.drv.launch_kernel(
                            self.f_gemv_m5_k2048,
                            (84, 1, 1),
                            (256, 1, 1),
                            smem_m5_lop3,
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
                                self.scos_m5,
                                self.ssin_m5,
                                self.v_slid_slots,
                                self.v_slid_bt,
                                cfg.sliding_window,
                            )
                        } else {
                            (
                                ca.full_k_i8[*kv_idx],
                                ca.full_v_i8[*kv_idx],
                                ca.full_k_sc[*kv_idx],
                                ca.full_v_sc[*kv_idx],
                                self.fcos_m5,
                                self.fsin_m5,
                                self.v_full_slots,
                                self.v_full_bt,
                                0i32,
                            )
                        };

                    // Batched M=5 QK-Norm + Partial-RoPE + INT8 KV Write
                    {
                        let mut p_qkvg = self.qkvg_m5;
                        let mut p_qn = *q_norm;
                        let mut p_kn = *k_norm;
                        let mut p_cos = cos_b;
                        let mut p_sin = sin_b;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_slots = slots;
                        let mut p_qout = self.q_rot_m5;
                        let mut p_gout = self.gate_m5;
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
                            arg_ptr(&mut hd_i32),
                            arg_ptr(&mut eps),
                        ];
                        eng.drv.launch_kernel(
                            k.fused_qk_norm_partial_rope_kv_write_int8,
                            (M_VERIFY as u32, (n_q + n_kv) as u32, 1),
                            ((hd_i32 / 2) as u32, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }

                    // Batched M=5 Paged GQA Decode Gated (INT8 KV)
                    {
                        let mut p_q = self.q_rot_m5;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_sl = self.v_seq_lens;
                        let mut p_g = self.gate_m5;
                        let mut p_out = self.h_norm_m5;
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
                            arg_ptr(&mut max_blks),
                            arg_ptr(&mut blk_sz),
                            arg_ptr(&mut window),
                        ];
                        eng.drv.launch_kernel(
                            k.fused_paged_gqa_decode_gated_int8_d128,
                            (n_q as u32, M_VERIFY as u32, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }

                    // 1-Read M=5 Attn o_proj (2048 x 2048)
                    {
                        let mut p_x = self.h_norm_m5;
                        let mut p_qw = o_proj.qw;
                        let mut p_sc = o_proj.sc;
                        let mut p_zr = o_proj.zr;
                        let mut p_o = self.op_out_m5;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_qw),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_o),
                            arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(
                            self.f_gemv_m5_k2048,
                            (84, 1, 1),
                            (256, 1, 1),
                            smem_m5_lop3,
                            s,
                            &mut params,
                        )?;
                    }
                }
            }

            // 1c. Post-Operator Sandwich RMSNorm + Residual [5, 2048]
            {
                let mut p_op = self.op_out_m5;
                let mut p_pw = layer.post_operator_norm;
                let mut p_res = self.h_m5;
                let mut p_out = self.h_m5;
                let mut params = [
                    arg_ptr(&mut p_op),
                    arg_ptr(&mut p_pw),
                    arg_ptr(&mut p_res),
                    arg_ptr(&mut p_out),
                    arg_ptr(&mut d_i32),
                    arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(
                    self.f_sandwich_vec8,
                    (M_VERIFY as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    s,
                    &mut params,
                )?;
                check_dbg(&format!("L{}_post_op", layer_idx))?;
            }

            // 1d. 1-Read M=5 BitPlane-LOP3 FFN (3 launches/layer, deterministic ZERO atomicAdd)
            let is_outer = layer_idx == 0 || layer_idx + 1 == num_layers;
            let mut gate_thresh = if is_outer {
                cfg.outer_gate_thresh
            } else {
                cfg.cascaded_gate_thresh
            };
            if let (Some(fw13), Some(fw2s1), Some(fw2epi)) =
                (self.f_ffn_w13_m5, self.f_ffn_w2_s1_m5, self.f_ffn_w2_epi_m5)
            {
                {
                    let mut p_h = self.h_m5;
                    let mut p_nw = layer.ffn_norm;
                    let mut p_hi = layer.bp.w1_hi;
                    let mut p_lo = layer.bp.w1_lo;
                    let mut p_w1sc = layer.bp.w1_sc;
                    let mut p_w1zr = layer.bp.w1_zr;
                    let mut p_w3qw = layer.bp.w3_qw;
                    let mut p_w3sc = layer.bp.w3_sc;
                    let mut p_w3zr = layer.bp.w3_zr;
                    let mut p_act = self.act_m5;
                    let mut params = [
                        arg_ptr(&mut p_h),
                        arg_ptr(&mut p_nw),
                        arg_ptr(&mut p_hi),
                        arg_ptr(&mut p_lo),
                        arg_ptr(&mut p_w1sc),
                        arg_ptr(&mut p_w1zr),
                        arg_ptr(&mut p_w3qw),
                        arg_ptr(&mut p_w3sc),
                        arg_ptr(&mut p_w3zr),
                        arg_ptr(&mut p_act),
                        arg_ptr(&mut inter),
                        arg_ptr(&mut eps),
                        arg_ptr(&mut gate_thresh),
                        arg_ptr(&mut use_poly),
                    ];
                    eng.drv
                        .launch_kernel(fw13, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                }
                {
                    let mut p_act = self.act_m5;
                    let mut p_w2qw = layer.bp.w2_t_qw;
                    let mut p_w2sc = layer.bp.w2_t_sc;
                    let mut p_w2zr = layer.bp.w2_t_zr;
                    let mut p_part = self.w2_partial_m5;
                    let mut params = [
                        arg_ptr(&mut p_act),
                        arg_ptr(&mut p_w2qw),
                        arg_ptr(&mut p_w2sc),
                        arg_ptr(&mut p_w2zr),
                        arg_ptr(&mut p_part),
                        arg_ptr(&mut inter),
                    ];
                    eng.drv.launch_kernel(
                        fw2s1,
                        (8, split_k as u32, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                }
                {
                    let mut p_part = self.w2_partial_m5;
                    let mut p_pw = layer.post_ffn_norm;
                    let mut p_h = self.h_m5;
                    let mut p_next_norm = if layer_idx + 1 < num_layers {
                        eng.layers[layer_idx + 1].operator_norm
                    } else {
                        eng.embedding_norm
                    };
                    let mut p_out_hn = self.h_norm_m5;
                    let mut params = [
                        arg_ptr(&mut p_part),
                        arg_ptr(&mut p_pw),
                        arg_ptr(&mut p_h),
                        arg_ptr(&mut p_next_norm),
                        arg_ptr(&mut p_out_hn),
                        arg_ptr(&mut split_k),
                        arg_ptr(&mut eps),
                    ];
                    eng.drv.launch_kernel(
                        fw2epi,
                        (M_VERIFY as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        s,
                        &mut params,
                    )?;
                    h_norm_ready = true;
                }
            } else {
                for t in 0..M_VERIFY {
                    let h_t = self.h_m5 + (t as u64) * row_bytes_h;
                    {
                        let mut p_x = h_t;
                        let mut p_nw = layer.ffn_norm;
                        let mut p_hi = layer.bp.w1_hi;
                        let mut p_sc = layer.bp.w1_sc;
                        let mut p_zr = layer.bp.w1_zr;
                        let mut p_ids = sc.casc_active_ids;
                        let mut p_msb = sc.bp_msb_partial;
                        let mut p_cnt = sc.casc_active_count;
                        let mut p_xn = sc.casc_x_norm;
                        let mut params = [
                            arg_ptr(&mut p_x),
                            arg_ptr(&mut p_nw),
                            arg_ptr(&mut p_hi),
                            arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr),
                            arg_ptr(&mut p_ids),
                            arg_ptr(&mut p_msb),
                            arg_ptr(&mut p_cnt),
                            arg_ptr(&mut p_xn),
                            arg_ptr(&mut inter),
                            arg_ptr(&mut eps),
                            arg_ptr(&mut gate_thresh),
                            arg_ptr(&mut use_poly),
                        ];
                        eng.drv.launch_kernel(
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
                        let mut p_lo = layer.bp.w1_lo;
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
                            arg_ptr(&mut p_lo),
                            arg_ptr(&mut p_w1sc),
                            arg_ptr(&mut p_w3qw),
                            arg_ptr(&mut p_w3sc),
                            arg_ptr(&mut p_w3zr),
                            arg_ptr(&mut p_act),
                            arg_ptr(&mut use_poly),
                        ];
                        eng.drv.launch_kernel(
                            k.fused_w1_lo_refine_w3_w4a16,
                            (84, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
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
                        eng.drv.launch_kernel(
                            k.ktransposed_sparse_w2_stage1,
                            (8, split_k as u32, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                    {
                        let mut p_part = sc.w2_partial_out;
                        let mut p_res = h_t;
                        let mut p_pw = layer.post_ffn_norm;
                        let mut p_nw: u64 = 0;
                        let mut p_out = h_t;
                        let mut p_xno: u64 = 0;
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
                        eng.drv.launch_kernel(
                            k.ktransposed_sparse_w2_sandwich_epilogue,
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            s,
                            &mut params,
                        )?;
                    }
                }
            }
            check_dbg(&format!("L{}_ffn", layer_idx))?;
        }

        // 2. Final RMSNorm [5, 2048] (already fused into Layer 23 FFN epilogue when h_norm_ready!)
        if !h_norm_ready {
            let mut p_x = self.h_m5;
            let mut p_w = eng.embedding_norm;
            let mut p_o = self.h_norm_m5;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_w),
                arg_ptr(&mut p_o),
                arg_ptr(&mut d_i32),
                arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(
                k.rmsnorm_bf16_vec8,
                (M_VERIFY as u32, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }

        // 3. Batched M=5 C2F-128 LM Head -> v_next_toks [5] i64 (1-launch 1-read V_proj!)
        if let Some(fc2f5) = self.f_c2f_proj_m5 {
            let mut p_x = self.h_norm_m5;
            let mut p_v = eng.c2f.v_proj;
            let mut p_q = self.c2f_q_m5;
            let mut p_qp = self.c2f_q_partial_m5;
            let mut p_dc = sc.c2f_done_cnt;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_v),
                arg_ptr(&mut p_q),
                arg_ptr(&mut p_qp),
                arg_ptr(&mut p_dc),
            ];
            eng.drv
                .launch_kernel(fc2f5, (16, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        } else {
            for t in 0..M_VERIFY {
                let mut p_x = self.h_norm_m5 + (t as u64) * row_bytes_h;
                let mut p_v = eng.c2f.v_proj;
                let mut p_q = self.c2f_q_m5 + (t as u64) * 128 * 2;
                let mut p_qp = sc.c2f_q_partial;
                let mut p_dc = sc.c2f_done_cnt;
                let mut params = [
                    arg_ptr(&mut p_x),
                    arg_ptr(&mut p_v),
                    arg_ptr(&mut p_q),
                    arg_ptr(&mut p_qp),
                    arg_ptr(&mut p_dc),
                ];
                eng.drv.launch_kernel(k.c2f_proj_128_b1, (16, 1, 1), (128, 1, 1), 0, s, &mut params)?;
            }
        }
        {
            let mut p_q = self.c2f_q_m5;
            let mut p_uqw = eng.c2f.u_qw;
            let mut p_usc = eng.c2f.u_sc;
            let mut p_uzr = eng.c2f.u_zr;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_perm = eng.c2f.perm_ids;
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
            let (f_coarse, g_coarse) = if let Some(f5) = self.f_coarse_lm_m5 {
                (f5, (256u32, 1u32, 1u32))
            } else {
                (k.coarse_lm_head_r128_top2, (256u32, M_VERIFY as u32, 1u32))
            };
            eng.drv.launch_kernel(
                f_coarse,
                g_coarse,
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_x = self.h_norm_m5;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_fqw = eng.c2f.full_qw;
            let mut p_fsc = eng.c2f.full_sc;
            let mut p_fzr = eng.c2f.full_zr;
            let mut p_cscores = self.c2f_cand_sc;
            let mut params = [
                arg_ptr(&mut p_x),
                arg_ptr(&mut p_cids),
                arg_ptr(&mut p_fqw),
                arg_ptr(&mut p_fsc),
                arg_ptr(&mut p_fzr),
                arg_ptr(&mut p_cscores),
            ];
            eng.drv.launch_kernel(
                k.fine_lm_head_768,
                (192, M_VERIFY as u32, 1),
                (128, 1, 1),
                0,
                s,
                &mut params,
            )?;
        }
        {
            let mut p_cscores = self.c2f_cand_sc;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_out = self.v_next_toks;
            let mut params = [
                arg_ptr(&mut p_cscores),
                arg_ptr(&mut p_cids),
                arg_ptr(&mut p_out),
            ];
            eng.drv.launch_kernel(
                k.argmax_768_cand,
                (M_VERIFY as u32, 1, 1),
                (256, 1, 1),
                0,
                s,
                &mut params,
            )?;
            check_dbg("c2f_lm_head")?;
        }
        Ok(())
    }

    pub fn capture_graph(&mut self, eng: &mut Lfm3Engine) -> Result<(), String> {
        if self.graph_m5.is_some() {
            return Ok(());
        }
        // Ensure U=1 graph is also captured for B=1 fallback
        eng.capture_unrolled_graph(1)?;

        // Warmup with safe dummy metadata (first pass uses per-stage sync for instant fault pinpointing)
        eng.reset_for_fresh_sequence()?;
        eng.write_i64_slice(self.v_tok_ids, &[1, 1, 1, 1, 1])?;
        eng.write_i32_slice(self.v_positions, &[0, 1, 2, 3, 4])?;
        eng.write_i32_slice(self.v_seq_lens, &[1, 2, 3, 4, 5])?;
        eng.write_i32_slice(self.v_full_slots, &[0, 1, 2, 3, 4])?;
        eng.write_i32_slice(self.v_slid_slots, &[0, 1, 2, 3, 4])?;
        self.enqueue_verify_m5(eng, true)?;
        self.enqueue_verify_m5(eng, false)?;
        eng.drv.stream_synchronize(eng.stream)?;

        eng.drv
            .stream_begin_capture(eng.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let res = self.enqueue_verify_m5(eng, false);
        let graph = eng.drv.stream_end_capture(eng.stream)?;
        res?;
        let exec = eng.drv.graph_instantiate(graph)?;
        eng.drv.stream_synchronize(eng.stream)?;
        self.graph_m5 = Some((graph, exec));

        // Capture 0-ULP deterministic B=1 CUDAGraph (matches M=5 bit-for-bit!)
        if self.graph_b1_det.is_none() && self.f_ffn_w13_m1.is_some() {
            eng.reset_for_fresh_sequence()?;
            for _ in 0..2 {
                self.enqueue_step_b1_det(eng)?;
            }
            eng.drv.stream_synchronize(eng.stream)?;
            eng.drv
                .stream_begin_capture(eng.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
            let res1 = self.enqueue_step_b1_det(eng);
            let g1 = eng.drv.stream_end_capture(eng.stream)?;
            res1?;
            let e1 = eng.drv.graph_instantiate(g1)?;
            eng.drv.stream_synchronize(eng.stream)?;
            self.graph_b1_det = Some((g1, e1));
        }
        Ok(())
    }

    #[inline]
    fn slot_mappings_for_pos(pos: usize, bs: usize, max_slid: usize) -> (i32, i32) {
        let lb = pos / bs;
        let off = pos % bs;
        let full_slot = ((lb + 1) * bs + off) as i32;
        let slid_slot = (((lb % max_slid) + 1) * bs + off) as i32;
        (full_slot, slid_slot)
    }

    /// Automated Degeneration Gate on token IDs: fails if any 4-gram repeats > 3 times.
    pub fn check_token_degeneration(gen_ids: &[i64]) -> (bool, usize) {
        if gen_ids.len() < 4 {
            return (false, 0);
        }
        let mut counts: HashMap<[i64; 4], usize> = HashMap::new();
        let mut max_rep = 0usize;
        for w in gen_ids.windows(4) {
            let key = [w[0], w[1], w[2], w[3]];
            let c = counts.entry(key).or_insert(0);
            *c += 1;
            if *c > max_rep {
                max_rep = *c;
            }
        }
        (max_rep <= 3, max_rep)
    }

    /// 0-ULP deterministic prefill using `graph_b1_det` (1-shot pinned async DMA).
    fn prefill_det(&mut self, eng: &mut Lfm3Engine, prompt_ids: &[i64]) -> Result<i64, String> {
        let exec_b1 = self.graph_b1_det.ok_or("graph_b1_det not captured")?.1;
        eng.reset_for_fresh_sequence()?;
        let bs = eng.config.block_size as usize;
        let max_slid = (((eng.config.sliding_window / eng.config.block_size) as usize) + 2)
            .min(eng.cache.num_sliding_blocks.saturating_sub(1))
            .max(1);
        let hp = self.pinned_meta_host as *mut u8;
        let h_meta_in_bytes = unsafe { std::slice::from_raw_parts(hp as *const u8, 280) };
        let h_tok_ids = unsafe { std::slice::from_raw_parts_mut(hp as *mut i64, M_VERIFY) };
        let h_positions = unsafe { std::slice::from_raw_parts_mut(hp.add(64) as *mut i32, M_VERIFY) };
        let h_seq_lens = unsafe { std::slice::from_raw_parts_mut(hp.add(128) as *mut i32, M_VERIFY) };
        let h_full_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(192) as *mut i32, M_VERIFY) };
        let h_slid_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(256) as *mut i32, M_VERIFY) };
        let h_next_toks_bytes = unsafe { std::slice::from_raw_parts_mut(hp.add(320), 8) };

        for (i, &tok) in prompt_ids.iter().enumerate() {
            let pos = i as i32;
            let (f_slot, s_slot) = Self::slot_mappings_for_pos(i, bs, max_slid);
            h_tok_ids[0] = tok;
            h_positions[0] = pos;
            h_seq_lens[0] = pos + 1;
            h_full_slots[0] = f_slot;
            h_slid_slots[0] = s_slot;
            eng.drv.memcpy_htod_async(self.v_meta_dev, h_meta_in_bytes, eng.stream)?;
            eng.drv.graph_launch(exec_b1, eng.stream)?;
            eng.drv.stream_synchronize(eng.stream)?;
        }
        eng.drv.memcpy_dtoh_async(h_next_toks_bytes, self.v_next_toks, eng.stream)?;
        eng.drv.stream_synchronize(eng.stream)?;
        let first_tok = unsafe { *(hp.add(320) as *const i64) };
        Ok(first_tok)
    }

    /// 0-ULP deterministic B=1 reference generator (returns `(gen_ids, tok_per_sec)`).
    pub fn generate_b1_det(
        &mut self,
        eng: &mut Lfm3Engine,
        prompt_ids: &[i64],
        max_new_tokens: usize,
    ) -> Result<(Vec<i64>, f64), String> {
        self.capture_graph(eng)?;
        let exec_b1 = self.graph_b1_det.ok_or("graph_b1_det not captured")?.1;
        let first_tok = self.prefill_det(eng, prompt_ids)?;
        let bs = eng.config.block_size as usize;
        let max_slid = (((eng.config.sliding_window / eng.config.block_size) as usize) + 2)
            .min(eng.cache.num_sliding_blocks.saturating_sub(1))
            .max(1);
        let hp = self.pinned_meta_host as *mut u8;
        let h_meta_in_bytes = unsafe { std::slice::from_raw_parts(hp as *const u8, 280) };
        let h_tok_ids = unsafe { std::slice::from_raw_parts_mut(hp as *mut i64, M_VERIFY) };
        let h_positions = unsafe { std::slice::from_raw_parts_mut(hp.add(64) as *mut i32, M_VERIFY) };
        let h_seq_lens = unsafe { std::slice::from_raw_parts_mut(hp.add(128) as *mut i32, M_VERIFY) };
        let h_full_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(192) as *mut i32, M_VERIFY) };
        let h_slid_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(256) as *mut i32, M_VERIFY) };
        let h_next_toks_bytes = unsafe { std::slice::from_raw_parts_mut(hp.add(320), 8) };

        let mut gen = Vec::with_capacity(max_new_tokens);
        gen.push(first_tok);
        let mut cur_tok = first_tok;
        let mut cur_len = prompt_ids.len();

        eng.drv.stream_synchronize(eng.stream)?;
        let t0 = Instant::now();
        while gen.len() < max_new_tokens {
            let pos = cur_len as i32;
            let (f_slot, s_slot) = Self::slot_mappings_for_pos(cur_len, bs, max_slid);
            h_tok_ids[0] = cur_tok;
            h_positions[0] = pos;
            h_seq_lens[0] = pos + 1;
            h_full_slots[0] = f_slot;
            h_slid_slots[0] = s_slot;
            eng.drv.memcpy_htod_async(self.v_meta_dev, h_meta_in_bytes, eng.stream)?;
            eng.drv.graph_launch(exec_b1, eng.stream)?;
            eng.drv.memcpy_dtoh_async(h_next_toks_bytes, self.v_next_toks, eng.stream)?;
            eng.drv.stream_synchronize(eng.stream)?;
            cur_tok = unsafe { *(hp.add(320) as *const i64) };
            gen.push(cur_tok);
            cur_len += 1;
        }
        let dec_s = t0.elapsed().as_secs_f64().max(1e-9);
        let steps = gen.len().saturating_sub(1).max(1);
        Ok((gen, (steps as f64) / dec_s))
    }

    pub fn generate_suffix_m5(
        &mut self,
        eng: &mut Lfm3Engine,
        prompt_ids: &[i64],
        max_new_tokens: usize,
    ) -> Result<(Vec<i64>, SuffixM5Stats), String> {
        self.capture_graph(eng)?;
        let exec_m5 = self.graph_m5.ok_or("M=5 graph not captured")?.1;
        let exec_b1_det = self.graph_b1_det.map(|(_, e)| e);
        let exec_b1_fallback = eng.graphs[&1].exec;

        let first_tok = if exec_b1_det.is_some() {
            self.prefill_det(eng, prompt_ids)?
        } else {
            eng.prefill_prompt_ids(prompt_ids)?
        };
        let prompt_len = prompt_ids.len();
        let mut cur_len = prompt_len; // KV cache currently holds positions 0..prompt_len-1
        let bs = eng.config.block_size as usize;
        let max_slid = (((eng.config.sliding_window / eng.config.block_size) as usize) + 2)
            .min(eng.cache.num_sliding_blocks.saturating_sub(1))
            .max(1);
        let conv_bytes = (eng.config.hidden_size as usize) * (eng.config.conv_l_cache as usize) * 2;

        let mut seq: Vec<i64> = Vec::with_capacity(prompt_len + max_new_tokens);
        seq.extend_from_slice(prompt_ids);
        seq.push(first_tok);

        let mut matcher = SuffixTrieMatcher::new(2, 8);
        matcher.index_prefix(&seq[..seq.len() - 1]);

        let mut verify_calls = 0usize;
        let mut b1_fallbacks = 0usize;
        let mut total_proposed = 0usize;
        let mut total_accepted = 0usize;
        let mut total_emitted_verify = 0usize;
        let mut match_ns: u128 = 0;

        // Direct pointers into the 4 KB Pinned Host staging page (1-shot async DMA -> fast VRAM!)
        let hp = self.pinned_meta_host as *mut u8;
        let h_meta_in_bytes = unsafe { std::slice::from_raw_parts(hp as *const u8, 280) };
        let h_tok_ids = unsafe { std::slice::from_raw_parts_mut(hp as *mut i64, M_VERIFY) };
        let h_positions = unsafe { std::slice::from_raw_parts_mut(hp.add(64) as *mut i32, M_VERIFY) };
        let h_seq_lens = unsafe { std::slice::from_raw_parts_mut(hp.add(128) as *mut i32, M_VERIFY) };
        let h_full_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(192) as *mut i32, M_VERIFY) };
        let h_slid_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(256) as *mut i32, M_VERIFY) };
        let h_next_toks_bytes = unsafe { std::slice::from_raw_parts_mut(hp.add(320), M_VERIFY * 8) };
        let h_b1_out = unsafe { std::slice::from_raw_parts_mut(hp.add(384), 8) };

        eng.drv.stream_synchronize(eng.stream)?;
        let t_dec0 = Instant::now();

        while seq.len() < prompt_len + max_new_tokens {
            let remaining = prompt_len + max_new_tokens - seq.len();
            let draft_opt = if remaining >= M_VERIFY {
                let tm0 = Instant::now();
                let d = matcher.match_draft(&seq, DRAFT_K);
                match_ns += tm0.elapsed().as_nanos();
                d
            } else {
                None
            };

            if let Some(draft) = draft_opt {
                let base_len = cur_len;
                h_tok_ids[0] = *seq.last().unwrap();
                for j in 0..DRAFT_K {
                    h_tok_ids[j + 1] = draft[j];
                }
                for m in 0..M_VERIFY {
                    let pos_u = base_len + m;
                    let pos = pos_u as i32;
                    let (f_slot, s_slot) = Self::slot_mappings_for_pos(pos_u, bs, max_slid);
                    h_positions[m] = pos;
                    h_seq_lens[m] = pos + 1;
                    h_full_slots[m] = f_slot;
                    h_slid_slots[m] = s_slot;
                }

                // 1-shot pinned async DMA (280 bytes) -> fast VRAM -> M=5 CUDAGraph -> 1-shot pinned async DMA back!
                eng.drv
                    .memcpy_htod_async(self.v_meta_dev, h_meta_in_bytes, eng.stream)?;
                eng.drv.graph_launch(exec_m5, eng.stream)?;
                eng.drv
                    .memcpy_dtoh_async(h_next_toks_bytes, self.v_next_toks, eng.stream)?;
                eng.drv.stream_synchronize(eng.stream)?;

                let preds = unsafe {
                    std::slice::from_raw_parts(hp.add(320) as *const i64, M_VERIFY)
                };
                let mut n_accept = 0usize;
                for j in 0..DRAFT_K {
                    if preds[j] == draft[j] {
                        n_accept += 1;
                    } else {
                        break;
                    }
                }
                let bonus_tok = preds[n_accept];

                verify_calls += 1;
                total_proposed += DRAFT_K;
                total_accepted += n_accept;
                total_emitted_verify += n_accept + 1;

                // O(1) Zero-Replay Rollback on partial acceptance
                if n_accept < DRAFT_K {
                    let hist_off = (n_accept * conv_bytes) as u64;
                    for c in 0..NUM_CONV_LAYERS {
                        eng.drv.memcpy_dtod_async(
                            eng.cache.conv_states[c],
                            self.conv_hist[c] + hist_off,
                            conv_bytes,
                            eng.stream,
                        )?;
                    }
                }
                cur_len = base_len + n_accept + 1;

                for j in 0..n_accept {
                    if seq.len() < prompt_len + max_new_tokens {
                        matcher.index_at(&seq, seq.len());
                        seq.push(draft[j]);
                    }
                }
                if seq.len() < prompt_len + max_new_tokens {
                    matcher.index_at(&seq, seq.len());
                    seq.push(bonus_tok);
                }
            } else {
                // 0-ULP deterministic B=1 fallback on Trie miss (exact block-table & slot parity with M=5!)
                let pos = cur_len as i32;
                let last_tok = *seq.last().unwrap();
                let (f_slot, s_slot) = Self::slot_mappings_for_pos(cur_len, bs, max_slid);
                let next_tok = if let Some(exec_b1) = exec_b1_det {
                    h_tok_ids[0] = last_tok;
                    h_positions[0] = pos;
                    h_seq_lens[0] = pos + 1;
                    h_full_slots[0] = f_slot;
                    h_slid_slots[0] = s_slot;
                    eng.drv
                        .memcpy_htod_async(self.v_meta_dev, h_meta_in_bytes, eng.stream)?;
                    eng.drv.graph_launch(exec_b1, eng.stream)?;
                    eng.drv
                        .memcpy_dtoh_async(&mut h_next_toks_bytes[..8], self.v_next_toks, eng.stream)?;
                    eng.drv.stream_synchronize(eng.stream)?;
                    unsafe { *(hp.add(320) as *const i64) }
                } else {
                    eng.write_i64_slice(eng.scratch.g_token_ids, &[last_tok])?;
                    eng.write_i32_slice(eng.cache.positions, &[pos])?;
                    eng.write_i32_slice(eng.cache.seq_lens, &[pos + 1])?;
                    eng.write_i32_slice(eng.cache.full_slot_mapping, &[f_slot])?;
                    eng.write_i32_slice(eng.cache.sliding_slot_mapping, &[s_slot])?;
                    eng.drv.graph_launch(exec_b1_fallback, eng.stream)?;
                    eng.drv
                        .memcpy_dtoh_async(h_b1_out, eng.scratch.g_out_tokens, eng.stream)?;
                    eng.drv.stream_synchronize(eng.stream)?;
                    i64::from_le_bytes([
                        h_b1_out[0], h_b1_out[1], h_b1_out[2], h_b1_out[3],
                        h_b1_out[4], h_b1_out[5], h_b1_out[6], h_b1_out[7],
                    ])
                };

                matcher.index_at(&seq, seq.len());
                seq.push(next_tok);
                cur_len += 1;
                b1_fallbacks += 1;
            }
        }

        eng.drv.stream_synchronize(eng.stream)?;
        let decode_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let gen_ids = seq[prompt_len..prompt_len + max_new_tokens].to_vec();
        let (degen_pass, max_4gram_rep) = Self::check_token_degeneration(&gen_ids);
        if !degen_pass && max_new_tokens >= 64 {
            eprintln!(
                "[DEGEN_GATE FAIL] suffix_m5 output repeated a token 4-gram {}x (>3) over {} tokens!",
                max_4gram_rep, max_new_tokens
            );
        }
        let decode_steps = gen_ids.len().saturating_sub(1).max(1);
        let total_calls = (verify_calls + b1_fallbacks).max(1);

        Ok((
            gen_ids,
            SuffixM5Stats {
                prompt_len,
                new_tokens: max_new_tokens,
                verify_calls,
                b1_fallbacks,
                proposed: total_proposed,
                accepted: total_accepted,
                alpha: (total_accepted as f64) / (total_proposed.max(1) as f64),
                tau_verify: (total_emitted_verify as f64) / (verify_calls.max(1) as f64),
                tau_overall: (decode_steps as f64) / (total_calls as f64),
                avg_match_us: (match_ns as f64 / 1000.0) / (total_calls as f64),
                decode_ms: decode_s * 1000.0,
                tok_per_sec: (decode_steps as f64) / decode_s,
            },
        ))
    }

    pub fn destroy(&mut self, eng: &Lfm3Engine) {
        let _ = eng.drv.stream_synchronize(eng.stream);
        if let Some((g, ge)) = self.graph_m5.take() {
            let _ = eng.drv.graph_exec_destroy(ge);
            let _ = eng.drv.graph_destroy(g);
        }
        if let Some((g, ge)) = self.graph_b1_det.take() {
            let _ = eng.drv.graph_exec_destroy(ge);
            let _ = eng.drv.graph_destroy(g);
        }
        for &p in &self.all_allocs {
            let _ = eng.drv.mem_free(p);
        }
        self.all_allocs.clear();
        if !self.pinned_meta_host.is_null() {
            let _ = eng.drv.mem_free_host(self.pinned_meta_host);
            self.pinned_meta_host = std::ptr::null_mut();
        }
        if let Some(mf) = self.m_ffn_m5.take() {
            let _ = eng.drv.module_unload(mf);
        }
        let _ = eng.drv.module_unload(self.m_m5);
    }
}

/// Parse `E:\models\lfm3_rust_bin\suffix_prompts.txt` (`<name> <num_tokens> <csv>`).
pub fn load_suffix_prompts(path: &Path) -> Result<Vec<(String, Vec<i64>)>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 {
            let name = parts[0].to_string();
            let ids: Vec<i64> = parts[2]
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("Bad prompt id in {}: {}", name, e))?;
            out.push((name, ids));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_sliding_ring_headroom_past_256() {
        let bs = 16usize;
        let sliding_window = 256usize;
        let max_slid = (sliding_window / bs) + 2; // 18 blocks = 288 slots
        assert_eq!(max_slid * bs, 288);

        // Verify at cur_len = 300 > 256 (and every cur_len in 256..=1024) that M=5 speculative
        // writes [cur_len .. cur_len + 4] NEVER collide with ANY live in-window slot [cur_len - 255 .. cur_len - 1].
        for cur_len in 256usize..=1024 {
            let mut live_slots: HashSet<i32> = HashSet::with_capacity(sliding_window);
            let win_start = cur_len.saturating_sub(sliding_window - 1);
            for p in win_start..cur_len {
                let (_, s_slot) = Lfm3SuffixM5Runner::slot_mappings_for_pos(p, bs, max_slid);
                assert!(s_slot >= (bs as i32), "block 0 is scratch sink");
                live_slots.insert(s_slot);
            }
            for m in 0..M_VERIFY {
                let (_, spec_slot) =
                    Lfm3SuffixM5Runner::slot_mappings_for_pos(cur_len + m, bs, max_slid);
                assert!(
                    !live_slots.contains(&spec_slot),
                    "Speculative write at cur_len={} m={} clobbered live sliding slot {}",
                    cur_len,
                    m,
                    spec_slot
                );
            }
        }
    }
}
