//! Pure Native Rust `LFM3-1.7B` Zero-VRAM `Suffix-Trie M=8` (`K=7` drafts, 1-Read `M=8` Verify!)
//! Speculative Decoder — targeting `850-1,000+ tok/s` (`>130x` HF BF16) in a 1.1 MB zero-Python EXE!

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use super::{arg_ptr, Lfm3Engine, OpWeights, NUM_CONV_LAYERS};
use crate::cuda_driver::{
    CUdeviceptr, CUfunction, CUgraph, CUgraphExec, CUmodule, CU_STREAM_CAPTURE_MODE_RELAXED,
};

const M_VERIFY: usize = 8;
const DRAFT_K: usize = 7;

pub struct SuffixTrieMatcherM8 {
    min_n: usize,
    max_n: usize,
    tables: Vec<HashMap<u64, usize>>,
}

impl SuffixTrieMatcherM8 {
    pub fn new(min_n: usize, max_n: usize) -> Self {
        let mut tables = Vec::with_capacity(max_n + 1);
        for _ in 0..=max_n {
            tables.push(HashMap::with_capacity(1024));
        }
        Self { min_n, max_n, tables }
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
        for end_idx in self.min_n..=seq.len() {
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
    pub fn match_draft(&self, seq: &[i64]) -> Option<[i64; DRAFT_K]> {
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
                let mut out = [0i64; DRAFT_K];
                if avail >= DRAFT_K {
                    for i in 0..DRAFT_K {
                        out[i] = seq[hit_end + i];
                    }
                    return Some(out);
                } else if avail >= 2 {
                    for i in 0..DRAFT_K {
                        out[i] = seq[hit_end + (i % avail)];
                    }
                    return Some(out);
                }
            }
        }
        None
    }
}

pub struct SuffixM8Stats {
    pub verify_calls: usize,
    pub b1_fallbacks: usize,
    pub alpha: f64,
    pub tau_verify: f64,
    pub tau_overall: f64,
    pub avg_match_us: f64,
    pub tok_per_sec: f64,
}

pub struct Lfm3SuffixM8Runner {
    m_m5_helpers: CUmodule,
    m_m8: CUmodule,
    f_embed_rope: CUfunction,
    f_shortconv: CUfunction,
    f_gemv_m_k2048: CUfunction,
    f_sandwich_vec8: CUfunction,
    f_bp_w1_m8: CUfunction,
    f_bp_w3_m8: CUfunction,
    f_w2_s1_m8: CUfunction,
    f_w2_epi_m8: CUfunction,
    f_c2f_proj_m8: CUfunction,
    pinned_meta_host: *mut c_void,
    v_meta_dev: CUdeviceptr,
    v_tok_ids: CUdeviceptr,
    v_positions: CUdeviceptr,
    v_seq_lens: CUdeviceptr,
    v_full_slots: CUdeviceptr,
    v_slid_slots: CUdeviceptr,
    v_next_toks: CUdeviceptr,
    v_full_bt: CUdeviceptr,
    v_slid_bt: CUdeviceptr,
    fcos_m8: CUdeviceptr,
    fsin_m8: CUdeviceptr,
    scos_m8: CUdeviceptr,
    ssin_m8: CUdeviceptr,
    h_m8: CUdeviceptr,
    h_norm_m8: CUdeviceptr,
    bcx_m8: CUdeviceptr,
    qkvg_m8: CUdeviceptr,
    q_rot_m8: CUdeviceptr,
    gate_m8: CUdeviceptr,
    op_out_m8: CUdeviceptr,
    ffn_gate_m8: CUdeviceptr,
    ffn_act_m8: CUdeviceptr,
    w2_partial_m8: CUdeviceptr,
    conv_hist: Vec<CUdeviceptr>,
    c2f_q_m8: CUdeviceptr,
    c2f_q_partial_m8: CUdeviceptr,
    c2f_cand_ids: CUdeviceptr,
    c2f_cand_sc: CUdeviceptr,
    all_allocs: Vec<CUdeviceptr>,
    graph_m8: Option<(CUgraph, CUgraphExec)>,
}

impl Lfm3SuffixM8Runner {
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
        let m5_bytes = std::fs::read(model_dir.join("lfm3_m5_verify.ptx"))
            .map_err(|e| format!("Failed to read lfm3_m5_verify.ptx: {}", e))?;
        let m_m5_helpers = eng.drv.module_load_data(&m5_bytes)?;

        let m8_bytes = std::fs::read(model_dir.join("lfm3_m8_verify.ptx"))
            .map_err(|e| format!("Failed to read lfm3_m8_verify.ptx: {}", e))?;
        let m_m8 = eng.drv.module_load_data(&m8_bytes)?;

        let f_embed_rope = eng.drv.module_get_function(m_m5_helpers, "lfm3_embed_rope_gather_m5_kernel")?;
        let f_shortconv = eng.drv.module_get_function(m_m5_helpers, "lfm3_shortconv_l7_interleaved_m5_kernel")?;
        let f_gemv_m_k2048 = eng.drv.module_get_function(eng.module, "int4_gemv_m_lop3_k2048_kernel")?;
        let f_sandwich_vec8 = eng.drv.module_get_function(eng.module, "sandwich_norm_residual_bf16_vec8_kernel")?;
        let f_bp_w1_m8 = eng.drv.module_get_function(m_m8, "bp_w1_hi_lo_m8_kernel")?;
        let f_bp_w3_m8 = eng.drv.module_get_function(m_m8, "bp_w3_mul_m8_kernel")?;
        let f_w2_s1_m8 = eng.drv.module_get_function(m_m8, "ktransposed_w2_m8_stage1_kernel")?;
        let f_w2_epi_m8 = eng.drv.module_get_function(m_m8, "ktransposed_w2_m8_sandwich_epilogue_kernel")?;
        let f_c2f_proj_m8 = eng.drv.module_get_function(m_m8, "c2f_proj_128_m8_kernel")?;

        let d = eng.config.hidden_size as usize;
        let inter = eng.config.intermediate_size as usize;
        let hd = eng.config.head_dim as usize;
        let n_q = eng.config.num_q_heads as usize;
        let l_c = eng.config.conv_l_cache as usize;
        let max_blks = eng.cache.max_blocks_per_seq;

        let (pinned_meta_host, _) = eng.drv.mem_host_alloc_mapped(4096)?;
        unsafe { std::ptr::write_bytes(pinned_meta_host as *mut u8, 0, 4096); }

        let mut all = Vec::new();
        let v_meta_dev = Self::alloc_zero(eng, 512, &mut all)?;
        let v_tok_ids = v_meta_dev + 0;
        let v_positions = v_meta_dev + 64;
        let v_seq_lens = v_meta_dev + 128;
        let v_full_slots = v_meta_dev + 192;
        let v_slid_slots = v_meta_dev + 256;
        let v_next_toks = v_meta_dev + 320;

        let v_full_bt = Self::alloc_zero(eng, M_VERIFY * max_blks * 4, &mut all)?;
        let v_slid_bt = Self::alloc_zero(eng, M_VERIFY * max_blks * 4, &mut all)?;
        let fcos_m8 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let fsin_m8 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let scos_m8 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let ssin_m8 = Self::alloc_zero(eng, M_VERIFY * hd * 4, &mut all)?;
        let h_m8 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let h_norm_m8 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let bcx_m8 = Self::alloc_zero(eng, M_VERIFY * (3 * d) * 2, &mut all)?;
        let qkvg_m8 = Self::alloc_zero(eng, M_VERIFY * 3088 * 2, &mut all)?;
        let q_rot_m8 = Self::alloc_zero(eng, M_VERIFY * n_q * hd * 2, &mut all)?;
        let gate_m8 = Self::alloc_zero(eng, M_VERIFY * n_q * 2, &mut all)?;
        let op_out_m8 = Self::alloc_zero(eng, M_VERIFY * d * 2, &mut all)?;
        let ffn_gate_m8 = Self::alloc_zero(eng, M_VERIFY * inter * 2, &mut all)?;
        let ffn_act_m8 = Self::alloc_zero(eng, M_VERIFY * inter * 2, &mut all)?;
        let w2_partial_m8 = Self::alloc_zero(eng, 14 * M_VERIFY * d * 4, &mut all)?;
        let mut conv_hist = Vec::with_capacity(NUM_CONV_LAYERS);
        for _ in 0..NUM_CONV_LAYERS {
            conv_hist.push(Self::alloc_zero(eng, M_VERIFY * d * l_c * 2, &mut all)?);
        }
        let c2f_q_m8 = Self::alloc_zero(eng, M_VERIFY * 128 * 2, &mut all)?;
        let c2f_q_partial_m8 = Self::alloc_zero(eng, 16 * M_VERIFY * 128 * 4, &mut all)?;
        let c2f_cand_ids = Self::alloc_zero(eng, M_VERIFY * 512 * 4, &mut all)?;
        let c2f_cand_sc = Self::alloc_zero(eng, M_VERIFY * 768 * 4, &mut all)?;

        let mut fbt_8 = vec![0i32; M_VERIFY * max_blks];
        let mut sbt_8 = vec![0i32; M_VERIFY * max_blks];
        let n_slid_blks = eng.cache.num_sliding_blocks as i32;
        for m in 0..M_VERIFY {
            for b in 0..max_blks {
                fbt_8[m * max_blks + b] = b as i32;
                sbt_8[m * max_blks + b] = (b as i32) % n_slid_blks;
            }
        }
        eng.write_i32_slice(v_full_bt, &fbt_8)?;
        eng.write_i32_slice(v_slid_bt, &sbt_8)?;

        Ok(Self {
            m_m5_helpers,
            m_m8,
            f_embed_rope,
            f_shortconv,
            f_gemv_m_k2048,
            f_sandwich_vec8,
            f_bp_w1_m8,
            f_bp_w3_m8,
            f_w2_s1_m8,
            f_w2_epi_m8,
            f_c2f_proj_m8,
            pinned_meta_host,
            v_meta_dev,
            v_tok_ids,
            v_positions,
            v_seq_lens,
            v_full_slots,
            v_slid_slots,
            v_next_toks,
            v_full_bt,
            v_slid_bt,
            fcos_m8,
            fsin_m8,
            scos_m8,
            ssin_m8,
            h_m8,
            h_norm_m8,
            bcx_m8,
            qkvg_m8,
            q_rot_m8,
            gate_m8,
            op_out_m8,
            ffn_gate_m8,
            ffn_act_m8,
            w2_partial_m8,
            conv_hist,
            c2f_q_m8,
            c2f_q_partial_m8,
            c2f_cand_ids,
            c2f_cand_sc,
            all_allocs: all,
            graph_m8: None,
        })
    }

    fn enqueue_verify_m8(&self, eng: &Lfm3Engine, dbg_sync: bool) -> Result<(), String> {
        let s = eng.stream;
        let k = &eng.kernels;
        let cfg = &eng.config;
        let sc = &eng.scratch;
        let ca = &eng.cache;

        let check_dbg = |tag: &str| -> Result<(), String> {
            if dbg_sync {
                eng.drv
                    .stream_synchronize(s)
                    .map_err(|e| format!("[M8 warmup fault at {}] {}", tag, e))?;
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
        let mut split_k: i32 = 14;
        let mut m8_i32: i32 = M_VERIFY as i32;
        let smem_m8_lop3: u32 = (M_VERIFY * 4352) as u32;
        let num_layers = eng.layers.len();

        // 0. Embed + 4x RoPE Gather (M=8)
        {
            let mut p_tok = self.v_tok_ids;
            let mut p_pos = self.v_positions;
            let mut p_emb = eng.embed_tokens;
            let mut p_fc = eng.full_cos;
            let mut p_fs = eng.full_sin;
            let mut p_sc = eng.sliding_cos;
            let mut p_ss = eng.sliding_sin;
            let mut p_oh = self.h_m8;
            let mut p_ofc = self.fcos_m8;
            let mut p_ofs = self.fsin_m8;
            let mut p_osc = self.scos_m8;
            let mut p_oss = self.ssin_m8;
            let mut params = [
                arg_ptr(&mut p_tok), arg_ptr(&mut p_pos), arg_ptr(&mut p_emb),
                arg_ptr(&mut p_fc), arg_ptr(&mut p_fs), arg_ptr(&mut p_sc), arg_ptr(&mut p_ss),
                arg_ptr(&mut p_oh), arg_ptr(&mut p_ofc), arg_ptr(&mut p_ofs),
                arg_ptr(&mut p_osc), arg_ptr(&mut p_oss), arg_ptr(&mut d_i32), arg_ptr(&mut hd_i32),
            ];
            eng.drv.launch_kernel(self.f_embed_rope, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            check_dbg("embed_rope_m8")?;
        }

        // 1. 24-Layer 1-Read M=8 Forward
        for (layer_idx, layer) in eng.layers.iter().enumerate() {
            {
                let mut p_x = self.h_m8;
                let mut p_w = layer.operator_norm;
                let mut p_o = self.h_norm_m8;
                let mut params = [
                    arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o),
                    arg_ptr(&mut d_i32), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(k.rmsnorm_bf16_vec8, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }

            match &layer.op {
                OpWeights::Conv { conv_idx, conv_weight, in_proj, out_proj, .. } => {
                    {
                        let mut p_x = self.h_norm_m8;
                        let mut p_qw = in_proj.qw;
                        let mut p_sc = in_proj.sc;
                        let mut p_zr = in_proj.zr;
                        let mut p_o = self.bcx_m8;
                        let mut n_6144: i32 = 6144;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut m8_i32), arg_ptr(&mut n_6144),
                        ];
                        eng.drv.launch_kernel(self.f_gemv_m_k2048, (84, 1, 1), (256, 1, 1), smem_m8_lop3, s, &mut params)?;
                    }
                    {
                        let mut p_bcx = self.bcx_m8;
                        let mut p_cs = ca.conv_states[*conv_idx];
                        let mut p_cw = *conv_weight;
                        let mut p_ch = self.conv_hist[*conv_idx];
                        let mut p_y = self.h_norm_m8;
                        let mut params = [
                            arg_ptr(&mut p_bcx), arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                            arg_ptr(&mut p_ch), arg_ptr(&mut p_y), arg_ptr(&mut m8_i32), arg_ptr(&mut d_i32),
                        ];
                        eng.drv.launch_kernel(self.f_shortconv, (8, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_x = self.h_norm_m8;
                        let mut p_qw = out_proj.qw;
                        let mut p_sc = out_proj.sc;
                        let mut p_zr = out_proj.zr;
                        let mut p_o = self.op_out_m8;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut m8_i32), arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(self.f_gemv_m_k2048, (84, 1, 1), (256, 1, 1), smem_m8_lop3, s, &mut params)?;
                    }
                }
                OpWeights::Attn { is_sliding, kv_idx, q_norm, k_norm, qkvg, o_proj } => {
                    {
                        let mut p_x = self.h_norm_m8;
                        let mut p_qw = qkvg.qw;
                        let mut p_sc = qkvg.sc;
                        let mut p_zr = qkvg.zr;
                        let mut p_o = self.qkvg_m8;
                        let mut n_3088: i32 = 3088;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut m8_i32), arg_ptr(&mut n_3088),
                        ];
                        eng.drv.launch_kernel(self.f_gemv_m_k2048, (84, 1, 1), (256, 1, 1), smem_m8_lop3, s, &mut params)?;
                    }
                    let (k_ci8, v_ci8, k_sc, v_sc, cos_b, sin_b, slots, bt, mut window) = if *is_sliding {
                        (ca.sliding_k_i8[*kv_idx], ca.sliding_v_i8[*kv_idx], ca.sliding_k_sc[*kv_idx], ca.sliding_v_sc[*kv_idx],
                         self.scos_m8, self.ssin_m8, self.v_slid_slots, self.v_slid_bt, cfg.sliding_window)
                    } else {
                        (ca.full_k_i8[*kv_idx], ca.full_v_i8[*kv_idx], ca.full_k_sc[*kv_idx], ca.full_v_sc[*kv_idx],
                         self.fcos_m8, self.fsin_m8, self.v_full_slots, self.v_full_bt, 0i32)
                    };
                    {
                        let mut p_qkvg = self.qkvg_m8;
                        let mut p_qn = *q_norm;
                        let mut p_kn = *k_norm;
                        let mut p_cos = cos_b;
                        let mut p_sin = sin_b;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_slots = slots;
                        let mut p_qout = self.q_rot_m8;
                        let mut p_gout = self.gate_m8;
                        let mut params = [
                            arg_ptr(&mut p_qkvg), arg_ptr(&mut p_qn), arg_ptr(&mut p_kn),
                            arg_ptr(&mut p_cos), arg_ptr(&mut p_sin), arg_ptr(&mut p_ki8), arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc), arg_ptr(&mut p_slots),
                            arg_ptr(&mut p_qout), arg_ptr(&mut p_gout),
                            arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut hd_i32), arg_ptr(&mut eps),
                        ];
                        eng.drv.launch_kernel(k.fused_qk_norm_partial_rope_kv_write_int8, (M_VERIFY as u32, (n_q + n_kv) as u32, 1), ((hd_i32 / 2) as u32, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_q = self.q_rot_m8;
                        let mut p_ki8 = k_ci8;
                        let mut p_vi8 = v_ci8;
                        let mut p_ksc = k_sc;
                        let mut p_vsc = v_sc;
                        let mut p_bt = bt;
                        let mut p_sl = self.v_seq_lens;
                        let mut p_g = self.gate_m8;
                        let mut p_out = self.h_norm_m8;
                        let mut params = [
                            arg_ptr(&mut p_q), arg_ptr(&mut p_ki8), arg_ptr(&mut p_vi8),
                            arg_ptr(&mut p_ksc), arg_ptr(&mut p_vsc), arg_ptr(&mut p_bt),
                            arg_ptr(&mut p_sl), arg_ptr(&mut p_g), arg_ptr(&mut p_out),
                            arg_ptr(&mut n_q), arg_ptr(&mut n_kv), arg_ptr(&mut max_blks),
                            arg_ptr(&mut blk_sz), arg_ptr(&mut window),
                        ];
                        eng.drv.launch_kernel(k.fused_paged_gqa_decode_gated_int8_d128, (n_q as u32, M_VERIFY as u32, 1), (256, 1, 1), 0, s, &mut params)?;
                    }
                    {
                        let mut p_x = self.h_norm_m8;
                        let mut p_qw = o_proj.qw;
                        let mut p_sc = o_proj.sc;
                        let mut p_zr = o_proj.zr;
                        let mut p_o = self.op_out_m8;
                        let mut n_2048: i32 = 2048;
                        let mut params = [
                            arg_ptr(&mut p_x), arg_ptr(&mut p_qw), arg_ptr(&mut p_sc),
                            arg_ptr(&mut p_zr), arg_ptr(&mut p_o), arg_ptr(&mut m8_i32), arg_ptr(&mut n_2048),
                        ];
                        eng.drv.launch_kernel(self.f_gemv_m_k2048, (84, 1, 1), (256, 1, 1), smem_m8_lop3, s, &mut params)?;
                    }
                }
            }

            {
                let mut p_op = self.op_out_m8;
                let mut p_pw = layer.post_operator_norm;
                let mut p_res = self.h_m8;
                let mut p_out = self.h_m8;
                let mut params = [
                    arg_ptr(&mut p_op), arg_ptr(&mut p_pw), arg_ptr(&mut p_res),
                    arg_ptr(&mut p_out), arg_ptr(&mut d_i32), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(self.f_sandwich_vec8, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
                check_dbg(&format!("L{}_post_op", layer_idx))?;
            }

            // 1-Read M=8 BitPlane-LOP3 FFN (<= 34.8 KB SMEM, ZERO atomicAdd, union-sparse!)
            let is_outer = layer_idx == 0 || layer_idx + 1 == num_layers;
            let mut gate_thresh = if is_outer { cfg.outer_gate_thresh } else { cfg.cascaded_gate_thresh };
            {
                let mut p_h = self.h_m8;
                let mut p_nw = layer.ffn_norm;
                let mut p_hi = layer.bp.w1_hi;
                let mut p_lo = layer.bp.w1_lo;
                let mut p_sc = layer.bp.w1_sc;
                let mut p_zr = layer.bp.w1_zr;
                let mut p_hn = self.h_norm_m8;
                let mut p_g = self.ffn_gate_m8;
                let mut params = [
                    arg_ptr(&mut p_h), arg_ptr(&mut p_nw), arg_ptr(&mut p_hi), arg_ptr(&mut p_lo),
                    arg_ptr(&mut p_sc), arg_ptr(&mut p_zr), arg_ptr(&mut p_hn), arg_ptr(&mut p_g),
                    arg_ptr(&mut inter), arg_ptr(&mut eps), arg_ptr(&mut gate_thresh), arg_ptr(&mut use_poly),
                ];
                eng.drv.launch_kernel(self.f_bp_w1_m8, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let mut p_hn = self.h_norm_m8;
                let mut p_g = self.ffn_gate_m8;
                let mut p_w3qw = layer.bp.w3_qw;
                let mut p_w3sc = layer.bp.w3_sc;
                let mut p_w3zr = layer.bp.w3_zr;
                let mut p_act = self.ffn_act_m8;
                let mut params = [
                    arg_ptr(&mut p_hn), arg_ptr(&mut p_g), arg_ptr(&mut p_w3qw),
                    arg_ptr(&mut p_w3sc), arg_ptr(&mut p_w3zr), arg_ptr(&mut p_act), arg_ptr(&mut inter),
                ];
                eng.drv.launch_kernel(self.f_bp_w3_m8, (84, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let mut p_act = self.ffn_act_m8;
                let mut p_w2qw = layer.bp.w2_t_qw;
                let mut p_w2sc = layer.bp.w2_t_sc;
                let mut p_w2zr = layer.bp.w2_t_zr;
                let mut p_part = self.w2_partial_m8;
                let mut params = [
                    arg_ptr(&mut p_act), arg_ptr(&mut p_w2qw), arg_ptr(&mut p_w2sc),
                    arg_ptr(&mut p_w2zr), arg_ptr(&mut p_part), arg_ptr(&mut inter),
                ];
                eng.drv.launch_kernel(self.f_w2_s1_m8, (8, split_k as u32, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            {
                let mut p_part = self.w2_partial_m8;
                let mut p_pw = layer.post_ffn_norm;
                let mut p_h = self.h_m8;
                let mut params = [
                    arg_ptr(&mut p_part), arg_ptr(&mut p_pw), arg_ptr(&mut p_h),
                    arg_ptr(&mut split_k), arg_ptr(&mut eps),
                ];
                eng.drv.launch_kernel(self.f_w2_epi_m8, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            }
            check_dbg(&format!("L{}_ffn_m8", layer_idx))?;
        }

        // 2. Final RMSNorm + 1-Launch Batched M=8 C2F-128 LM Head
        {
            let mut p_x = self.h_m8;
            let mut p_w = eng.embedding_norm;
            let mut p_o = self.h_norm_m8;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_w), arg_ptr(&mut p_o),
                arg_ptr(&mut d_i32), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(k.rmsnorm_bf16_vec8, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_x = self.h_norm_m8;
            let mut p_v = eng.c2f.v_proj;
            let mut p_q = self.c2f_q_m8;
            let mut p_qp = self.c2f_q_partial_m8;
            let mut p_dc = sc.c2f_done_cnt;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_v), arg_ptr(&mut p_q),
                arg_ptr(&mut p_qp), arg_ptr(&mut p_dc),
            ];
            eng.drv.launch_kernel(self.f_c2f_proj_m8, (16, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_q = self.c2f_q_m8;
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
            eng.drv.launch_kernel(k.coarse_lm_head_r128_top2, (256, M_VERIFY as u32, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_x = self.h_norm_m8;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_fqw = eng.c2f.full_qw;
            let mut p_fsc = eng.c2f.full_sc;
            let mut p_fzr = eng.c2f.full_zr;
            let mut p_cscores = self.c2f_cand_sc;
            let mut params = [
                arg_ptr(&mut p_x), arg_ptr(&mut p_cids), arg_ptr(&mut p_fqw),
                arg_ptr(&mut p_fsc), arg_ptr(&mut p_fzr), arg_ptr(&mut p_cscores),
            ];
            eng.drv.launch_kernel(k.fine_lm_head_768, (192, M_VERIFY as u32, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_cscores = self.c2f_cand_sc;
            let mut p_cids = self.c2f_cand_ids;
            let mut p_out = self.v_next_toks;
            let mut params = [
                arg_ptr(&mut p_cscores), arg_ptr(&mut p_cids), arg_ptr(&mut p_out),
            ];
            eng.drv.launch_kernel(k.argmax_768_cand, (M_VERIFY as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?;
            check_dbg("c2f_lm_head_m8")?;
        }
        Ok(())
    }

    pub fn capture_graph(&mut self, eng: &mut Lfm3Engine) -> Result<(), String> {
        if self.graph_m8.is_some() {
            return Ok(());
        }
        eng.capture_unrolled_graph(1)?;
        eng.reset_for_fresh_sequence()?;
        eng.write_i64_slice(self.v_tok_ids, &[1; M_VERIFY])?;
        eng.write_i32_slice(self.v_positions, &[0, 1, 2, 3, 4, 5, 6, 7])?;
        eng.write_i32_slice(self.v_seq_lens, &[1, 2, 3, 4, 5, 6, 7, 8])?;
        eng.write_i32_slice(self.v_full_slots, &[0, 1, 2, 3, 4, 5, 6, 7])?;
        eng.write_i32_slice(self.v_slid_slots, &[0, 1, 2, 3, 4, 5, 6, 7])?;
        self.enqueue_verify_m8(eng, true)?;
        self.enqueue_verify_m8(eng, false)?;
        eng.drv.stream_synchronize(eng.stream)?;

        eng.drv.stream_begin_capture(eng.stream, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let res = self.enqueue_verify_m8(eng, false);
        let graph = eng.drv.stream_end_capture(eng.stream)?;
        res?;
        let exec = eng.drv.graph_instantiate(graph)?;
        eng.drv.stream_synchronize(eng.stream)?;
        self.graph_m8 = Some((graph, exec));
        Ok(())
    }

    pub fn generate_suffix_m8(
        &mut self,
        eng: &mut Lfm3Engine,
        prompt_ids: &[i64],
        max_new_tokens: usize,
    ) -> Result<(Vec<i64>, SuffixM8Stats), String> {
        self.capture_graph(eng)?;
        let exec_m8 = self.graph_m8.ok_or("M=8 graph not captured")?.1;
        let exec_b1 = eng.graphs[&1].exec;

        let first_tok = eng.prefill_prompt_ids(prompt_ids)?;
        let prompt_len = prompt_ids.len();
        let mut cur_len = prompt_len;
        let slid_cap = (eng.cache.num_sliding_blocks * (eng.config.block_size as usize)) as i32;
        let conv_bytes = (eng.config.hidden_size as usize) * (eng.config.conv_l_cache as usize) * 2;

        let mut seq: Vec<i64> = Vec::with_capacity(prompt_len + max_new_tokens);
        seq.extend_from_slice(prompt_ids);
        seq.push(first_tok);

        let mut matcher = SuffixTrieMatcherM8::new(2, 8);
        matcher.index_prefix(&seq[..seq.len() - 1]);

        let mut verify_calls = 0usize;
        let mut b1_fallbacks = 0usize;
        let mut total_proposed = 0usize;
        let mut total_accepted = 0usize;
        let mut total_emitted_verify = 0usize;
        let mut match_ns: u128 = 0;

        let hp = self.pinned_meta_host as *mut u8;
        let h_meta_in_bytes = unsafe { std::slice::from_raw_parts(hp as *const u8, 288) };
        let h_tok_ids = unsafe { std::slice::from_raw_parts_mut(hp as *mut i64, M_VERIFY) };
        let h_positions = unsafe { std::slice::from_raw_parts_mut(hp.add(64) as *mut i32, M_VERIFY) };
        let h_seq_lens = unsafe { std::slice::from_raw_parts_mut(hp.add(128) as *mut i32, M_VERIFY) };
        let h_full_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(192) as *mut i32, M_VERIFY) };
        let h_slid_slots = unsafe { std::slice::from_raw_parts_mut(hp.add(256) as *mut i32, M_VERIFY) };
        let h_next_toks_bytes = unsafe { std::slice::from_raw_parts_mut(hp.add(320), M_VERIFY * 8) };
        let h_b1_out = unsafe { std::slice::from_raw_parts_mut(hp.add(400), 8) };

        eng.drv.stream_synchronize(eng.stream)?;
        let t_dec0 = Instant::now();

        while seq.len() < prompt_len + max_new_tokens {
            let remaining = prompt_len + max_new_tokens - seq.len();
            let draft_opt = if remaining >= M_VERIFY {
                let tm0 = Instant::now();
                let d = matcher.match_draft(&seq);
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
                    let pos = (base_len + m) as i32;
                    h_positions[m] = pos;
                    h_seq_lens[m] = pos + 1;
                    h_full_slots[m] = pos;
                    h_slid_slots[m] = pos % slid_cap;
                }

                eng.drv.memcpy_htod_async(self.v_meta_dev, h_meta_in_bytes, eng.stream)?;
                eng.drv.graph_launch(exec_m8, eng.stream)?;
                eng.drv.memcpy_dtoh_async(h_next_toks_bytes, self.v_next_toks, eng.stream)?;
                eng.drv.stream_synchronize(eng.stream)?;

                let preds = unsafe { std::slice::from_raw_parts(hp.add(320) as *const i64, M_VERIFY) };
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
                let pos = cur_len as i32;
                let last_tok = *seq.last().unwrap();
                eng.write_i64_slice(eng.scratch.g_token_ids, &[last_tok])?;
                eng.write_i32_slice(eng.cache.positions, &[pos])?;
                eng.write_i32_slice(eng.cache.seq_lens, &[pos + 1])?;
                eng.write_i32_slice(eng.cache.full_slot_mapping, &[pos])?;
                eng.write_i32_slice(eng.cache.sliding_slot_mapping, &[pos % slid_cap])?;
                eng.drv.graph_launch(exec_b1, eng.stream)?;
                eng.drv.memcpy_dtoh_async(h_b1_out, eng.scratch.g_out_tokens, eng.stream)?;
                eng.drv.stream_synchronize(eng.stream)?;
                let next_tok = i64::from_le_bytes([
                    h_b1_out[0], h_b1_out[1], h_b1_out[2], h_b1_out[3],
                    h_b1_out[4], h_b1_out[5], h_b1_out[6], h_b1_out[7],
                ]);
                matcher.index_at(&seq, seq.len());
                seq.push(next_tok);
                cur_len += 1;
                b1_fallbacks += 1;
            }
        }

        eng.drv.stream_synchronize(eng.stream)?;
        let decode_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
        let gen_ids = seq[prompt_len..prompt_len + max_new_tokens].to_vec();
        let decode_steps = gen_ids.len().saturating_sub(1).max(1);
        let total_calls = (verify_calls + b1_fallbacks).max(1);

        Ok((
            gen_ids,
            SuffixM8Stats {
                verify_calls,
                b1_fallbacks,
                alpha: (total_accepted as f64) / (total_proposed.max(1) as f64),
                tau_verify: (total_emitted_verify as f64) / (verify_calls.max(1) as f64),
                tau_overall: (decode_steps as f64) / (total_calls as f64),
                avg_match_us: (match_ns as f64 / 1000.0) / (total_calls as f64),
                tok_per_sec: (decode_steps as f64) / decode_s,
            },
        ))
    }

    pub fn destroy(&mut self, eng: &Lfm3Engine) {
        let _ = eng.drv.stream_synchronize(eng.stream);
        if let Some((g, ge)) = self.graph_m8.take() {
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
        let _ = eng.drv.module_unload(self.m_m8);
        let _ = eng.drv.module_unload(self.m_m5_helpers);
    }
}
