// Pure Native Rust `Qwen4-35B-A3B` Native `blk.40` MTP (`K=2, M=3`) + GPU-Coalesced `M=3` MoE Verification
// Included as child module `pub mod mtp` of `qwen4.rs` (zero visibility boilerplate, zero external crates!).

use super::*;

const MTP_K: usize = 2;
const MTP_M: usize = 3; // 1 accepted + K=2 draft tokens verified in 1 trunk pass
const MTP_MAX_CTX: usize = 4096;

pub struct MtpBenchStats {
    pub tokens_emitted: usize,
    pub cycles: usize,
    pub drafted: usize,
    pub accepted_drafts: usize,
    pub mean_accepted_per_cycle: f64,
    pub acceptance_rate: f64,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub tok_s_gpu: f64,
    pub tok_s_wall: f64,
    pub vram_experts_per_layer: usize,
}

struct MtpKernels {
    eh_norm_cat: CUfunction,
    pad_pruned_topk: CUfunction,
    moe_swiglu_fuse: CUfunction,
    moe_coalesce_m4: CUfunction,
    m4_fused_iq2_s: CUfunction,
    m4_fused_iq3_xxs: CUfunction,
    m4_fused_iq3_s: CUfunction,
    m4_fused_q4_k: CUfunction,
    m4_down_iq2_s: CUfunction,
    m4_down_iq3_xxs: CUfunction,
    m4_down_iq3_s: CUfunction,
    m4_down_q4_k: CUfunction,
}

struct Blk40Weights {
    enorm: CUdeviceptr,
    hnorm: CUdeviceptr,
    eh_proj: GgmlW,
    hc_attn_norm: CUdeviceptr,
    hc_attn_down: HcW4,
    hc_attn_up: HcW4,
    hc_ffn_norm: CUdeviceptr,
    hc_ffn_down: HcW4,
    hc_ffn_up: HcW4,
    hc_head_norm: CUdeviceptr,
    hc_head_down: HcW4,
    hc_head_up: HcW4,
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
    router_w_bf16: CUdeviceptr,
    sh_gate_w: CUdeviceptr,
    sh_gate_exp: GgmlW,
    sh_up_exp: GgmlW,
    sh_down_exp: GgmlW,
    gate_ptr_table: CUdeviceptr,
    up_ptr_table: CUdeviceptr,
    down_ptr_table: CUdeviceptr,
    is_vram_u8: CUdeviceptr,
    exp_gate_tid: i32,
    exp_down_tid: i32,
}

pub struct Qwen4MtpRunner {
    mk: MtpKernels,
    b40: Blk40Weights,
    b40_qsa: QsaState,
    // blk.40 scratch
    d_pos_mtp: CUdeviceptr,
    mtp_emb_in: CUdeviceptr,     // [2048] BF16
    mtp_h_in: CUdeviceptr,       // [4, 2048] BF16
    mtp_eh_cat: CUdeviceptr,     // [4, 4096] BF16
    mtp_res_hc: CUdeviceptr,     // [4, 2048] BF16
    mtp_sh_gate: CUdeviceptr,    // [512] BF16
    mtp_sh_up: CUdeviceptr,      // [512] BF16
    mtp_sh_act: CUdeviceptr,     // [512] BF16
    mtp_out_tok: CUdeviceptr,    // [1] i32
    // M=3 verify scratch
    res_hc_m: CUdeviceptr,       // [M, 4, 2048] BF16
    hc_xn_m: CUdeviceptr,        // [M, 4, 2048] BF16
    x_q8_8192_m: CUdeviceptr,    // [M, 256*36]
    cur_m: CUdeviceptr,          // [M, 2048] BF16
    x_q8_2048_m: CUdeviceptr,    // [M, 64*36]
    hc_inj_m: CUdeviceptr,       // [M, 4] FP32
    topk_ids_m: CUdeviceptr,     // [M, 8] i32
    topk_wts_m: CUdeviceptr,     // [M, 8] FP32
    unique_eids: CUdeviceptr,    // [32] i32
    tok_mask: CUdeviceptr,       // [32] i32
    tok_slot_map: CUdeviceptr,   // [32, 4] i32
    d_n_unique: CUdeviceptr,     // [1] i32
    moe_act_q8_m: CUdeviceptr,   // [M, 8, 16*36]
    moe_down_m: CUdeviceptr,     // [M, 8, 2048] BF16
    d_pos_work: CUdeviceptr,     // [1] i32 (per-token working pos inside M=3 graph)
    verify_toks: CUdeviceptr,    // [M] i32
    // Exact GPU rollback checkpoints for m=0, m=1 (M-1 = 2 slots)
    ckpt_gdn_conv: Vec<[CUdeviceptr; 2]>, // [30][2] x (3*8192*4)
    ckpt_gdn_s: Vec<[CUdeviceptr; 2]>,    // [30][2] x (32*128*128*2)
    ckpt_qsa_ring: Vec<[CUdeviceptr; 2]>, // [10][2] x (4*128*4)
    ckpt_ple_conv: [CUdeviceptr; 2],      // [2] x ((ple_kern-1)*ple_ngram*8192*4)
    ckpt_b40_ring: CUdeviceptr,           // [4*128*4] blk.40 idx_k_ring rollback after k=0
    ple_emb_m: CUdeviceptr,               // [M, 2048] BF16 Layer-1 PLE embeddings
    // Pinned host staging buffer (eliminates dangling pageable Vecs in HtoDAsync)
    stage_host: *mut c_void,
    stage_dptr: CUdeviceptr,
    // Graphs
    g_draft: Option<(CUgraph, CUgraphExec)>,
    g_verify: Option<(CUgraph, CUgraphExec)>,
    // Ownership tracking
    allocs: Vec<CUdeviceptr>,
    pinned_hosts: Vec<*mut c_void>,
    extra_mods: Vec<CUmodule>,
}

impl Qwen4MtpRunner {
    pub fn load(eng: &mut Qwen4RustEngine, model_dir: &Path) -> Result<Self, String> {
        let drv = &eng.drv;
        let load_mod = |fname: &str| -> Result<CUmodule, String> {
            let p = model_dir.join(fname);
            let bytes = std::fs::read(&p).map_err(|e| format!("Failed to read PTX {}: {}", p.display(), e))?;
            drv.module_load_data(&bytes)
        };
        let m_m4 = load_mod("qwen4_moe_m4.ptx")?;
        let m_aux = load_mod("qwen4_mtp_aux.ptx")?;
        let extra_mods = vec![m_m4, m_aux];

        let mk = MtpKernels {
            eh_norm_cat: drv.module_get_function(m_aux, "mtp_eh_norm_cat_kernel")?,
            pad_pruned_topk: drv.module_get_function(m_aux, "pad_pruned_topk_slot_kernel")?,
            moe_swiglu_fuse: drv.module_get_function(eng.mods[1], "moe_swiglu_fuse_kernel")?,
            moe_coalesce_m4: drv.module_get_function(m_m4, "moe_coalesce_m4_kernel")?,
            m4_fused_iq2_s: drv.module_get_function(m_m4, "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq2_s_kernel")?,
            m4_fused_iq3_xxs: drv.module_get_function(m_m4, "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel")?,
            m4_fused_iq3_s: drv.module_get_function(m_m4, "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_s_kernel")?,
            m4_fused_q4_k: drv.module_get_function(m_m4, "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_q4_k_kernel")?,
            m4_down_iq2_s: drv.module_get_function(m_m4, "moe_coalesced_m4_iq2_s_kernel")?,
            m4_down_iq3_xxs: drv.module_get_function(m_m4, "moe_coalesced_m4_iq3_xxs_kernel")?,
            m4_down_iq3_s: drv.module_get_function(m_m4, "moe_coalesced_m4_iq3_s_kernel")?,
            m4_down_q4_k: drv.module_get_function(m_m4, "moe_coalesced_m4_q4_k_kernel")?,
        };

        let mut allocs = Vec::new();
        let mut pinned_hosts = Vec::new();

        // 1. Load mtp_blk40.bin (~31 MiB VRAM)
        let (_, mtp_tensors) = parse_manifest(&model_dir.join("mtp_manifest.txt"))?;
        let b40_bytes = std::fs::read(model_dir.join("mtp_blk40.bin"))
            .map_err(|e| format!("Failed to read mtp_blk40.bin: {}", e))?;
        let b40_base = drv.mem_alloc(b40_bytes.len())?;
        drv.memcpy_htod(b40_base, &b40_bytes)?;
        allocs.push(b40_base);

        let ptr_of = |name: &str| -> Result<CUdeviceptr, String> {
            let &(off, _, _) = mtp_tensors
                .get(name)
                .ok_or_else(|| format!("Missing mtp tensor `{}`", name))?;
            Ok(b40_base + off as u64)
        };
        let ggml_of = |name: &str| -> Result<GgmlW, String> {
            let &(off, _, tid) = mtp_tensors
                .get(name)
                .ok_or_else(|| format!("Missing mtp ggml tensor `{}`", name))?;
            Ok(GgmlW { ptr: b40_base + off as u64, tid })
        };

        // 2. Load blk.40 routed experts into CUDA Mapped Pinned RAM (0 MB VRAM!)
        let (exp_kv, _) = parse_manifest(&model_dir.join("mtp_experts_manifest.txt"))?;
        let exp_gate_tid = kv_i32(&exp_kv, "gate_tid", GGML_TYPE_Q4_K);
        let exp_down_tid = kv_i32(&exp_kv, "down_tid", GGML_TYPE_Q4_K);
        let g_stride = kv_i32(&exp_kv, "gate_stride", 589824) as usize;
        let u_stride = kv_i32(&exp_kv, "up_stride", 589824) as usize;
        let d_stride = kv_i32(&exp_kv, "down_stride", 589824) as usize;
        let triple_stride = g_stride + u_stride + d_stride;
        let n_exp = eng.config.n_experts;
        let total_exp_bytes = n_exp * triple_stride;
        let (hptr, dptr) = drv.mem_host_alloc_mapped(total_exp_bytes)?;
        {
            let mut f = File::open(model_dir.join("mtp_experts.bin"))
                .map_err(|e| format!("Failed to open mtp_experts.bin: {}", e))?;
            let dst = unsafe { std::slice::from_raw_parts_mut(hptr as *mut u8, total_exp_bytes) };
            f.read_exact(dst).map_err(|e| format!("Read mtp_experts.bin: {}", e))?;
        }
        pinned_hosts.push(hptr);

        let mut g_ptrs = vec![0u64; n_exp];
        let mut u_ptrs = vec![0u64; n_exp];
        let mut d_ptrs = vec![0u64; n_exp];
        let ones_mask = vec![1u8; n_exp];
        for eid in 0..n_exp {
            let base = dptr + (eid * triple_stride) as u64;
            g_ptrs[eid] = base;
            u_ptrs[eid] = base + g_stride as u64;
            d_ptrs[eid] = base + (g_stride + u_stride) as u64;
        }
        let gate_ptr_table = Qwen4RustEngine::alloc_zero(drv, n_exp * 8, &mut allocs)?;
        let up_ptr_table = Qwen4RustEngine::alloc_zero(drv, n_exp * 8, &mut allocs)?;
        let down_ptr_table = Qwen4RustEngine::alloc_zero(drv, n_exp * 8, &mut allocs)?;
        let is_vram_u8 = Qwen4RustEngine::alloc_zero(drv, n_exp, &mut allocs)?;
        let up_u64 = |dst: CUdeviceptr, v: &[u64]| -> Result<(), String> {
            let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
            drv.memcpy_htod(dst, b)
        };
        up_u64(gate_ptr_table, &g_ptrs)?;
        up_u64(up_ptr_table, &u_ptrs)?;
        up_u64(down_ptr_table, &d_ptrs)?;
        drv.memcpy_htod(is_vram_u8, &ones_mask)?;

        let b40 = Blk40Weights {
            enorm: ptr_of("enorm")?,
            hnorm: ptr_of("hnorm")?,
            eh_proj: ggml_of("eh_proj")?,
            hc_attn_norm: ptr_of("hc_attn_norm")?,
            hc_attn_down: HcW4 { q4: ptr_of("hc_attn_down.q4")?, sc: ptr_of("hc_attn_down.sc")? },
            hc_attn_up: HcW4 { q4: ptr_of("hc_attn_up.q4")?, sc: ptr_of("hc_attn_up.sc")? },
            hc_ffn_norm: ptr_of("hc_ffn_norm")?,
            hc_ffn_down: HcW4 { q4: ptr_of("hc_ffn_down.q4")?, sc: ptr_of("hc_ffn_down.sc")? },
            hc_ffn_up: HcW4 { q4: ptr_of("hc_ffn_up.q4")?, sc: ptr_of("hc_ffn_up.sc")? },
            hc_head_norm: ptr_of("hc_head_norm")?,
            hc_head_down: HcW4 { q4: ptr_of("hc_head_down.q4")?, sc: ptr_of("hc_head_down.sc")? },
            hc_head_up: HcW4 { q4: ptr_of("hc_head_up.q4")?, sc: ptr_of("hc_head_up.sc")? },
            idx_k_proj: ggml_of("idx_k_proj")?,
            idx_q_proj: ggml_of("idx_q_proj")?,
            idx_k_norm: ptr_of("idx_k_norm")?,
            idx_q_norm: ptr_of("idx_q_norm")?,
            attn_q: ggml_of("attn_q")?,
            attn_k: ggml_of("attn_k")?,
            attn_v: ggml_of("attn_v")?,
            attn_q_norm: ptr_of("attn_q_norm")?,
            attn_k_norm: ptr_of("attn_k_norm")?,
            attn_output: ggml_of("attn_output")?,
            router_w_bf16: ptr_of("router_w_bf16")?,
            sh_gate_w: ptr_of("sh_gate_w")?,
            sh_gate_exp: ggml_of("sh_gate_exp")?,
            sh_up_exp: ggml_of("sh_up_exp")?,
            sh_down_exp: ggml_of("sh_down_exp")?,
            gate_ptr_table,
            up_ptr_table,
            down_ptr_table,
            is_vram_u8,
            exp_gate_tid,
            exp_down_tid,
        };

        // 3. Allocate blk.40 4K INT4 KV cache (~2 MiB VRAM) + M=3 scratch + rollback checkpoints
        let max_blocks = (MTP_MAX_CTX + 3) / 4;
        let max_super = (max_blocks + 3) / 4;
        let b40_qsa = QsaState {
            idx_k_ring: Qwen4RustEngine::alloc_zero(drv, 4 * 128 * 4, &mut allocs)?,
            k_pool_int8: Qwen4RustEngine::alloc_zero(drv, max_blocks * 128, &mut allocs)?,
            k_pool_scale: Qwen4RustEngine::alloc_zero(drv, max_blocks * 4, &mut allocs)?,
            k_super_int8: Qwen4RustEngine::alloc_zero(drv, max_super * 128, &mut allocs)?,
            k_super_scale: Qwen4RustEngine::alloc_zero(drv, max_super * 4, &mut allocs)?,
            k_int4: Qwen4RustEngine::alloc_zero(drv, MTP_MAX_CTX * 2 * 128, &mut allocs)?,
            v_int4: Qwen4RustEngine::alloc_zero(drv, MTP_MAX_CTX * 2 * 128, &mut allocs)?,
            k_scale_f16: Qwen4RustEngine::alloc_zero(drv, MTP_MAX_CTX * 2 * 8 * 2, &mut allocs)?,
            v_scale_f16: Qwen4RustEngine::alloc_zero(drv, MTP_MAX_CTX * 2 * 8 * 2, &mut allocs)?,
        };

        let d = eng.config.n_embd as usize;
        let hc_dim = (eng.config.hc * eng.config.n_embd) as usize;
        let d_pos_mtp = Qwen4RustEngine::alloc_zero(drv, 4, &mut allocs)?;
        let mtp_emb_in = Qwen4RustEngine::alloc_zero(drv, d * 2, &mut allocs)?;
        let mtp_h_in = Qwen4RustEngine::alloc_zero(drv, hc_dim * 2, &mut allocs)?;
        let mtp_eh_cat = Qwen4RustEngine::alloc_zero(drv, 4 * 2 * d * 2, &mut allocs)?;
        let mtp_res_hc = Qwen4RustEngine::alloc_zero(drv, hc_dim * 2, &mut allocs)?;
        let mtp_sh_gate = Qwen4RustEngine::alloc_zero(drv, 512 * 2, &mut allocs)?;
        let mtp_sh_up = Qwen4RustEngine::alloc_zero(drv, 512 * 2, &mut allocs)?;
        let mtp_sh_act = Qwen4RustEngine::alloc_zero(drv, 512 * 2, &mut allocs)?;
        let mtp_out_tok = Qwen4RustEngine::alloc_zero(drv, 4, &mut allocs)?;

        let res_hc_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * hc_dim * 2, &mut allocs)?;
        let hc_xn_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * hc_dim * 2, &mut allocs)?;
        let x_q8_8192_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * (hc_dim / 32) * Q8_1_BLOCK_BYTES, &mut allocs)?;
        let cur_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * d * 2, &mut allocs)?;
        let x_q8_2048_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * (d / 32) * Q8_1_BLOCK_BYTES, &mut allocs)?;
        let hc_inj_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * 4 * 4, &mut allocs)?;
        let topk_ids_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * 8 * 4, &mut allocs)?;
        let topk_wts_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * 8 * 4, &mut allocs)?;
        let unique_eids = Qwen4RustEngine::alloc_zero(drv, 32 * 4, &mut allocs)?;
        let tok_mask = Qwen4RustEngine::alloc_zero(drv, 32 * 4, &mut allocs)?;
        let tok_slot_map = Qwen4RustEngine::alloc_zero(drv, 32 * 4 * 4, &mut allocs)?;
        let d_n_unique = Qwen4RustEngine::alloc_zero(drv, 4, &mut allocs)?;
        let moe_act_q8_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * 8 * 16 * Q8_1_BLOCK_BYTES, &mut allocs)?;
        let moe_down_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * 8 * d * 2, &mut allocs)?;
        let d_pos_work = Qwen4RustEngine::alloc_zero(drv, 4, &mut allocs)?;
        let verify_toks = Qwen4RustEngine::alloc_zero(drv, MTP_M * 4, &mut allocs)?;

        // Rollback checkpoints (30 GDN layers + 10 QSA layers, 2 slots m=0,1)
        let mut ckpt_gdn_conv = Vec::with_capacity(eng.gdn_states.len());
        let mut ckpt_gdn_s = Vec::with_capacity(eng.gdn_states.len());
        for _ in 0..eng.gdn_states.len() {
            let c0 = Qwen4RustEngine::alloc_zero(drv, 3 * 8192 * 4, &mut allocs)?;
            let c1 = Qwen4RustEngine::alloc_zero(drv, 3 * 8192 * 4, &mut allocs)?;
            let s0 = Qwen4RustEngine::alloc_zero(drv, 32 * 128 * 128 * 2, &mut allocs)?;
            let s1 = Qwen4RustEngine::alloc_zero(drv, 32 * 128 * 128 * 2, &mut allocs)?;
            ckpt_gdn_conv.push([c0, c1]);
            ckpt_gdn_s.push([s0, s1]);
        }
        let mut ckpt_qsa_ring = Vec::with_capacity(eng.qsa_states.len());
        for _ in 0..eng.qsa_states.len() {
            let r0 = Qwen4RustEngine::alloc_zero(drv, 4 * 128 * 4, &mut allocs)?;
            let r1 = Qwen4RustEngine::alloc_zero(drv, 4 * 128 * 4, &mut allocs)?;
            ckpt_qsa_ring.push([r0, r1]);
        }

        println!(
            "[rust_polyinfer::qwen4_mtp] Loaded Native blk.40 MTP (K={}, M={}) | blk.40 backbone=31.2 MiB VRAM | blk.40 experts=432 MiB Pinned RAM (0 MiB VRAM)",
            MTP_K, MTP_M
        );

        let ple_conv_bytes = ((eng.config.ple_kern as usize).saturating_sub(1).max(1))
            * (eng.config.ple_ngram as usize).max(1)
            * 8192
            * 4;
        let ckpt_ple_conv = [
            Qwen4RustEngine::alloc_zero(drv, ple_conv_bytes, &mut allocs)?,
            Qwen4RustEngine::alloc_zero(drv, ple_conv_bytes, &mut allocs)?,
        ];
        let ckpt_b40_ring = Qwen4RustEngine::alloc_zero(drv, 4 * 128 * 4, &mut allocs)?;
        let ple_emb_m = Qwen4RustEngine::alloc_zero(drv, MTP_M * d * 2, &mut allocs)?;
        let (stage_host, stage_dptr) = drv.mem_host_alloc_mapped(96 * 1024)?;
        pinned_hosts.push(stage_host);

        Ok(Self {
            mk,
            b40,
            b40_qsa,
            d_pos_mtp,
            mtp_emb_in,
            mtp_h_in,
            mtp_eh_cat,
            mtp_res_hc,
            mtp_sh_gate,
            mtp_sh_up,
            mtp_sh_act,
            mtp_out_tok,
            res_hc_m,
            hc_xn_m,
            x_q8_8192_m,
            cur_m,
            x_q8_2048_m,
            hc_inj_m,
            topk_ids_m,
            topk_wts_m,
            unique_eids,
            tok_mask,
            tok_slot_map,
            d_n_unique,
            moe_act_q8_m,
            moe_down_m,
            d_pos_work,
            verify_toks,
            ckpt_gdn_conv,
            ckpt_gdn_s,
            ckpt_qsa_ring,
            ckpt_ple_conv,
            ckpt_b40_ring,
            ple_emb_m,
            stage_host,
            stage_dptr,
            g_draft: None,
            g_verify: None,
            allocs,
            pinned_hosts,
            extra_mods,
        })
    }

    fn enqueue_lm_head_to(&self, eng: &Qwen4RustEngine, x_cur: CUdeviceptr, x_q8: CUdeviceptr, out_tok_ptr: CUdeviceptr) -> Result<(), String> {
        let s = eng.stream;
        let mut d = eng.config.n_embd;
        if let Some(ref c2f) = eng.c2f {
            let mut p_v64 = c2f.v_64;
            let mut p_x = x_cur;
            let mut p_z = c2f.z_buf;
            let mut p_q8 = c2f.x_q8_buf;
            let mut rank = c2f.rank;
            let mut x_is_bf16: i32 = 1;
            let g_proj = (rank.max(d / 32)) as u32;
            let mut p1 = [
                arg_ptr(&mut p_v64), arg_ptr(&mut p_x), arg_ptr(&mut p_z), arg_ptr(&mut p_q8),
                arg_ptr(&mut rank), arg_ptr(&mut d), arg_ptr(&mut x_is_bf16),
            ];
            eng.drv.launch_kernel(c2f.f_proj, (g_proj, 1, 1), (128, 1, 1), 0, s, &mut p1)?;

            let mut p_uq = c2f.u_qweight;
            let mut p_us = c2f.u_scales;
            let mut p_uz = c2f.u_zeros;
            let mut p_perm = c2f.perm_ids;
            let mut p_cand = c2f.cand_ids;
            let mut v = eng.config.vocab_size;
            let mut p2 = [
                arg_ptr(&mut p_uq), arg_ptr(&mut p_us), arg_ptr(&mut p_uz), arg_ptr(&mut p_perm),
                arg_ptr(&mut p_z), arg_ptr(&mut p_cand), arg_ptr(&mut v), arg_ptr(&mut rank),
            ];
            eng.drv.launch_kernel(c2f.f_stage1, (256, 1, 1), (256, 1, 1), 0, s, &mut p2)?;

            let mut p_wlm = eng.lm_head.ptr;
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
            eng.drv.launch_kernel(c2f.f_stage2_pinned, (g_s2, 1, 1), (128, 1, 1), 0, s, &mut p3)?;

            let mut p_top1_id = out_tok_ptr;
            let mut p_top1_val = c2f.top1_val;
            let mut n_total = c2f.n_total;
            let mut p4 = [
                arg_ptr(&mut p_s2_ids), arg_ptr(&mut p_s2_log),
                arg_ptr(&mut p_top1_id), arg_ptr(&mut p_top1_val), arg_ptr(&mut n_total),
            ];
            eng.drv.launch_kernel(c2f.f_argmax, (1, 1, 1), (256, 1, 1), 0, s, &mut p4)
        } else {
            eng.launch_dp4a_gemv(eng.lm_head, x_q8, eng.sc.logits, eng.config.vocab_size, d, 0)?;
            let mut p_log = eng.sc.logits;
            let mut p_bv = eng.sc.argmax_vals;
            let mut p_bi = eng.sc.argmax_idxs;
            let mut v = eng.config.vocab_size;
            let mut p1 = [arg_ptr(&mut p_log), arg_ptr(&mut p_bv), arg_ptr(&mut p_bi), arg_ptr(&mut v)];
            eng.drv.launch_kernel(eng.k.argmax_f32_i32_stage1, (128, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
            let mut p_out = out_tok_ptr;
            let mut nb: i32 = 128;
            let mut p2 = [arg_ptr(&mut p_bv), arg_ptr(&mut p_bi), arg_ptr(&mut p_out), arg_ptr(&mut nb)];
            eng.drv.launch_kernel(eng.k.argmax_f32_i32_stage2, (1, 1, 1), (128, 1, 1), 0, s, &mut p2)
        }
    }

    fn enqueue_hc_pre_custom(
        &self,
        eng: &Qwen4RustEngine,
        down: HcW4,
        up: HcW4,
        x_q8_8192: CUdeviceptr,
        hc_xn: CUdeviceptr,
        out_cur: CUdeviceptr,
        out_cur_q8: CUdeviceptr,
        out_inj: CUdeviceptr,
    ) -> Result<(), String> {
        let s = eng.stream;
        let sc = &eng.sc;
        let mut hc = eng.config.hc;
        let mut hc_lr = eng.config.hc_lr;
        let mut k_dim: i32 = 8192;
        let mut p_dq4 = down.q4;
        let mut p_dsc = down.sc;
        let mut p_x = x_q8_8192;
        let mut p_lo = sc.x_q8_256;
        let mut p_inj = out_inj;
        let n_grps = ((hc_lr / 32) + if out_inj != 0 { 1 } else { 0 }) as u32;
        let mut p1 = [
            arg_ptr(&mut p_dq4), arg_ptr(&mut p_dsc), arg_ptr(&mut p_x),
            arg_ptr(&mut p_lo), arg_ptr(&mut p_inj), arg_ptr(&mut hc),
            arg_ptr(&mut hc_lr), arg_ptr(&mut k_dim),
        ];
        eng.drv.launch_kernel(eng.k.hc_w4_down_silu_q8_1, (n_grps, 1, 1), (1024, 1, 1), 0, s, &mut p1)?;

        let mut p_uq4 = up.q4;
        let mut p_usc = up.sc;
        let mut p_xn = hc_xn;
        let mut p_cur = out_cur;
        let mut p_cur_q8 = out_cur_q8;
        let mut n_embd = eng.config.n_embd;
        let mut n_grps_k: i32 = 8;
        let mut p2 = [
            arg_ptr(&mut p_uq4), arg_ptr(&mut p_usc), arg_ptr(&mut p_lo),
            arg_ptr(&mut p_xn), arg_ptr(&mut p_cur), arg_ptr(&mut p_cur_q8),
            arg_ptr(&mut hc), arg_ptr(&mut n_embd), arg_ptr(&mut n_grps_k),
        ];
        eng.drv.launch_kernel(eng.k.hc_w4_up_and_mix_pre, (((n_embd as u32) + 63) / 64, 1, 1), (64, 1, 1), 0, s, &mut p2)
    }

    fn enqueue_qsa_step(
        &self,
        eng: &Qwen4RustEngine,
        st: &QsaState,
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
        cur_bf16: CUdeviceptr,
        x_q8_2048: CUdeviceptr,
        d_pos_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let s = eng.stream;
        let cfg = &eng.config;
        let sc = &eng.sc;
        let d = cfg.n_embd;
        let mut eps = cfg.eps;
        let mut rope_dim = cfg.rope_dim;

        eng.launch_gemv_auto(idx_k_proj, cur_bf16, x_q8_2048, sc.idx_k_raw, 128, d, 0)?;
        eng.launch_gemv_auto(idx_q_proj, cur_bf16, x_q8_2048, sc.idx_q, 512, d, 0)?;
        eng.launch_dp4a_gemv(attn_q, x_q8_2048, sc.qsa_qfull, 8192, d, 1)?;
        eng.launch_dp4a_gemv(attn_k, x_q8_2048, sc.qsa_k, 512, d, 1)?;
        eng.launch_dp4a_gemv(attn_v, x_q8_2048, sc.qsa_v, 512, d, 1)?;
        {
            let mut p_qf = sc.qsa_qfull;
            let mut p_qi = sc.qsa_q_in;
            let mut p_ga = sc.qsa_gate;
            let mut params = [arg_ptr(&mut p_qf), arg_ptr(&mut p_qi), arg_ptr(&mut p_ga)];
            eng.drv.launch_kernel(eng.k.split_qsa_qfull, (16, 1, 1), (256, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_kr = sc.idx_k_raw;
            let mut p_ring = st.idx_k_ring;
            let mut p_kn = idx_k_norm;
            let mut p_rc = eng.rope_cos;
            let mut p_rs = eng.rope_sin;
            let mut p_kp = st.k_pool_int8;
            let mut p_kps = st.k_pool_scale;
            let mut p_ks = st.k_super_int8;
            let mut p_kss = st.k_super_scale;
            let mut p_pos = d_pos_ptr;
            let mut params = [
                arg_ptr(&mut p_kr), arg_ptr(&mut p_ring), arg_ptr(&mut p_kn),
                arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                arg_ptr(&mut p_kp), arg_ptr(&mut p_kps), arg_ptr(&mut p_ks), arg_ptr(&mut p_kss),
                arg_ptr(&mut p_pos), arg_ptr(&mut rope_dim), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(eng.k.qsa_indexer_update_pool_dpos, (1, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        {
            let mut p_qi = sc.idx_q;
            let mut p_qn = idx_q_norm;
            let mut p_rc = eng.rope_cos;
            let mut p_rs = eng.rope_sin;
            let mut p_pos = d_pos_ptr;
            let mut p_qi8 = sc.idx_q_i8;
            let mut p_qsc = sc.idx_q_sc;
            let mut do_nr: i32 = 1;
            let mut p1 = [
                arg_ptr(&mut p_qi), arg_ptr(&mut p_qn), arg_ptr(&mut p_rc), arg_ptr(&mut p_rs),
                arg_ptr(&mut p_pos), arg_ptr(&mut p_qi8), arg_ptr(&mut p_qsc),
                arg_ptr(&mut do_nr), arg_ptr(&mut rope_dim), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(eng.k.qsa_idx_prep_q_int8_dpos, (4, 1, 1), (128, 1, 1), 0, s, &mut p1)?;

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
            eng.drv.launch_kernel(eng.k.qsa_idx_hier_stage1, (256, 1, 1), (128, 1, 1), 0, s, &mut p2)?;

            let mut p3 = [
                arg_ptr(&mut p_qi8), arg_ptr(&mut p_qsc), arg_ptr(&mut p_kp), arg_ptr(&mut p_kps),
                arg_ptr(&mut p_pos), arg_ptr(&mut p_ts), arg_ptr(&mut p_st), arg_ptr(&mut p_ns),
            ];
            eng.drv.launch_kernel(eng.k.qsa_idx_hier_stage2, (256, 1, 1), (128, 1, 1), 0, s, &mut p3)?;
        }
        {
            let mut p_qi = sc.qsa_q_in;
            let mut p_ki = sc.qsa_k;
            let mut p_vi = sc.qsa_v;
            let mut p_qn = attn_q_norm;
            let mut p_kn = attn_k_norm;
            let mut p_rc = eng.rope_cos;
            let mut p_rs = eng.rope_sin;
            let mut p_pos = d_pos_ptr;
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
            eng.drv.launch_kernel(eng.k.qsa_prep_kv_int4_fast_dpos, ((nq + nkv) as u32, 1, 1), (256, 1, 1), 0, s, &mut p1)?;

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
            eng.drv.launch_kernel(eng.k.qsa_sparse_attn_split_int4_gqa8_dp4a, (nkv as u32, 16, 1), (256, 1, 1), 0, s, &mut p2)?;

            let mut p_ga = sc.qsa_gate;
            let mut p_out = sc.qsa_out;
            let mut p3 = [arg_ptr(&mut p_po), arg_ptr(&mut p_pm), arg_ptr(&mut p_pl), arg_ptr(&mut p_ga), arg_ptr(&mut p_out), arg_ptr(&mut n_sp)];
            eng.drv.launch_kernel(eng.k.qsa_sparse_attn_combine_gate_fast, (nq as u32, 1, 1), (256, 1, 1), 0, s, &mut p3)?;
        }
        {
            let mut p_x = sc.qsa_out;
            let mut p_o = sc.x_q8_4096;
            let mut nb: i32 = 4096 / 32;
            let mut is_bf16: i32 = 1;
            let mut params = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut params)?;
        }
        eng.launch_dp4a_gemv(attn_output, sc.x_q8_4096, sc.block_out, d, 4096, 1)
    }

    fn enqueue_coalesced_moe(
        &self,
        eng: &Qwen4RustEngine,
        gate_tbl: CUdeviceptr,
        up_tbl: CUdeviceptr,
        down_tbl: CUdeviceptr,
        gate_tid: i32,
        down_tid: i32,
        x_q8_m: CUdeviceptr,
        topk_ids: CUdeviceptr,
        m_batch: i32,
    ) -> Result<(), String> {
        let s = eng.stream;
        let mut d = eng.config.n_embd;
        let mut n_ff = eng.config.n_ff_exp;
        {
            let mut p_tk = topk_ids;
            let mut p_ue = self.unique_eids;
            let mut p_tm = self.tok_mask;
            let mut p_ts = self.tok_slot_map;
            let mut p_nu = self.d_n_unique;
            let mut mv = m_batch;
            let mut p = [arg_ptr(&mut p_tk), arg_ptr(&mut p_ue), arg_ptr(&mut p_tm), arg_ptr(&mut p_ts), arg_ptr(&mut p_nu), arg_ptr(&mut mv)];
            eng.drv.launch_kernel(self.mk.moe_coalesce_m4, (1, 1, 1), (32, 1, 1), 0, s, &mut p)?;
        }
        {
            let mut p_gt = gate_tbl;
            let mut p_ut = up_tbl;
            let mut p_x = x_q8_m;
            let mut p_ue = self.unique_eids;
            let mut p_tm = self.tok_mask;
            let mut p_ts = self.tok_slot_map;
            let mut p_nu = self.d_n_unique;
            let mut p_act = self.moe_act_q8_m;
            if gate_tid == GGML_TYPE_Q4_K {
                let mut p = [
                    arg_ptr(&mut p_gt), arg_ptr(&mut p_ut), arg_ptr(&mut p_x),
                    arg_ptr(&mut p_ue), arg_ptr(&mut p_tm), arg_ptr(&mut p_ts), arg_ptr(&mut p_nu),
                    arg_ptr(&mut p_act), arg_ptr(&mut n_ff), arg_ptr(&mut d),
                ];
                eng.drv.launch_kernel(self.mk.m4_fused_q4_k, ((n_ff / 32) as u32, 32, 1), (256, 1, 1), 0, s, &mut p)?;
            } else {
                let (func, mut lut) = match gate_tid {
                    GGML_TYPE_IQ2_S => (self.mk.m4_fused_iq2_s, eng.iq2s_lut),
                    GGML_TYPE_IQ3_XXS => (self.mk.m4_fused_iq3_xxs, eng.iq3xxs_lut),
                    _ => (self.mk.m4_fused_iq3_s, eng.iq3s_lut),
                };
                let mut p = [
                    arg_ptr(&mut p_gt), arg_ptr(&mut p_ut), arg_ptr(&mut p_x),
                    arg_ptr(&mut p_ue), arg_ptr(&mut p_tm), arg_ptr(&mut p_ts), arg_ptr(&mut p_nu),
                    arg_ptr(&mut p_act), arg_ptr(&mut lut), arg_ptr(&mut n_ff), arg_ptr(&mut d),
                ];
                eng.drv.launch_kernel(func, ((n_ff / 32) as u32, 32, 1), (256, 1, 1), 0, s, &mut p)?;
            }
        }
        {
            let mut p_dt = down_tbl;
            let mut p_x = self.moe_act_q8_m;
            let mut p_ue = self.unique_eids;
            let mut p_tm = self.tok_mask;
            let mut p_ts = self.tok_slot_map;
            let mut p_nu = self.d_n_unique;
            let mut p_o = self.moe_down_m;
            let mut xps: i32 = 1;
            let mut ob: i32 = 1;
            let gx = ((d as u32) + 3) / 4;
            if down_tid == GGML_TYPE_Q4_K {
                let mut p = [
                    arg_ptr(&mut p_dt), arg_ptr(&mut p_x), arg_ptr(&mut p_ue), arg_ptr(&mut p_tm),
                    arg_ptr(&mut p_ts), arg_ptr(&mut p_nu), arg_ptr(&mut p_o),
                    arg_ptr(&mut d), arg_ptr(&mut n_ff), arg_ptr(&mut xps), arg_ptr(&mut ob),
                ];
                eng.drv.launch_kernel(self.mk.m4_down_q4_k, (gx, 32, 1), (128, 1, 1), 0, s, &mut p)?;
            } else {
                let (func, mut lut) = match down_tid {
                    GGML_TYPE_IQ2_S => (self.mk.m4_down_iq2_s, eng.iq2s_lut),
                    GGML_TYPE_IQ3_XXS => (self.mk.m4_down_iq3_xxs, eng.iq3xxs_lut),
                    _ => (self.mk.m4_down_iq3_s, eng.iq3s_lut),
                };
                let mut p = [
                    arg_ptr(&mut p_dt), arg_ptr(&mut p_x), arg_ptr(&mut p_ue), arg_ptr(&mut p_tm),
                    arg_ptr(&mut p_ts), arg_ptr(&mut p_nu), arg_ptr(&mut p_o), arg_ptr(&mut lut),
                    arg_ptr(&mut d), arg_ptr(&mut n_ff), arg_ptr(&mut xps), arg_ptr(&mut ob),
                ];
                eng.drv.launch_kernel(func, (gx, 32, 1), (128, 1, 1), 0, s, &mut p)?;
            }
        }
        Ok(())
    }

    fn enqueue_blk40_step(&self, eng: &Qwen4RustEngine) -> Result<(), String> {
        let s = eng.stream;
        let sc = &eng.sc;
        let b = &self.b40;
        let mut d = eng.config.n_embd;
        let mut eps = eng.config.eps;

        // 1. Fused nextn.enorm + nextn.hnorm + concat -> mtp_eh_cat [4, 4096]
        {
            let mut p_e = self.mtp_emb_in;
            let mut p_h = self.mtp_h_in;
            let mut p_ew = b.enorm;
            let mut p_hw = b.hnorm;
            let mut p_cat = self.mtp_eh_cat;
            let mut p = [
                arg_ptr(&mut p_e), arg_ptr(&mut p_h), arg_ptr(&mut p_ew), arg_ptr(&mut p_hw),
                arg_ptr(&mut p_cat), arg_ptr(&mut d), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(self.mk.eh_norm_cat, (4, 1, 1), (256, 1, 1), 0, s, &mut p)?;
        }
        // 2. eh_proj [2048, 4096] Q4_K per HC stream (c=0..4) -> mtp_res_hc [4, 2048]
        for c in 0..4usize {
            let mut p_x = self.mtp_eh_cat + (c * 4096 * 2) as u64;
            let mut p_o = sc.x_q8_4096;
            let mut nb: i32 = 4096 / 32;
            let mut is_bf16: i32 = 1;
            let mut pq = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut pq)?;
            let out_c = self.mtp_res_hc + (c * 2048 * 2) as u64;
            eng.launch_dp4a_gemv(b.eh_proj, sc.x_q8_4096, out_c, d, 4096, 1)?;
        }
        // 3. Pre-Attn RMSNorm + Q8_1 + HC Pre + QSA (blk.40 4K KV)
        {
            let mut p_rh = self.mtp_res_hc;
            let mut p_nw = b.hc_attn_norm;
            let mut p_ox = sc.hc_xn;
            let mut p1 = [arg_ptr(&mut p_rh), arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut d), arg_ptr(&mut eps)];
            eng.drv.launch_kernel(eng.k.hc_rms_norm, (4, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
            let mut p_q8 = sc.x_q8_8192;
            let mut nb: i32 = 8192 / 32;
            let mut is_bf16: i32 = 1;
            let mut p2 = [arg_ptr(&mut p_ox), arg_ptr(&mut p_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p2)?;
        }
        self.enqueue_hc_pre_custom(eng, b.hc_attn_down, b.hc_attn_up, sc.x_q8_8192, sc.hc_xn, sc.cur, sc.x_q8_2048, sc.hc_inject)?;
        self.enqueue_qsa_step(
            eng, &self.b40_qsa, b.idx_k_proj, b.idx_q_proj, b.idx_k_norm, b.idx_q_norm,
            b.attn_q, b.attn_k, b.attn_v, b.attn_q_norm, b.attn_k_norm, b.attn_output,
            sc.cur, sc.x_q8_2048, self.d_pos_mtp,
        )?;
        // 4. Post-Attn HC combine + Pre-FFN RMSNorm + Pre-FFN HC
        {
            let mut p_rh = self.mtp_res_hc;
            let mut p_bo = sc.block_out;
            let mut p_inj = sc.hc_inject;
            let mut p_nw = b.hc_ffn_norm;
            let mut p_ox = sc.hc_xn;
            let mut p_oq = sc.x_q8_8192;
            let mut p = [
                arg_ptr(&mut p_rh), arg_ptr(&mut p_bo), arg_ptr(&mut p_inj),
                arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut p_oq),
                arg_ptr(&mut d), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(eng.k.hc_combine_and_rmsnorm_q8_1, (4, 1, 1), (256, 1, 1), 0, s, &mut p)?;
        }
        self.enqueue_hc_pre_custom(eng, b.hc_ffn_down, b.hc_ffn_up, sc.x_q8_8192, sc.hc_xn, sc.cur, sc.x_q8_2048, sc.hc_inject)?;
        // 5. blk.40 Router + Coalesced M=1 Q4_K Routed MoE
        {
            let mut p_w = b.router_w_bf16;
            let mut p_x = sc.cur;
            let mut p_o = sc.router_logits;
            let mut n_e: i32 = 256;
            let mut pr = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_e), arg_ptr(&mut d)];
            eng.drv.launch_kernel(eng.k.router_mv_bf16_f32, (32, 1, 1), (256, 1, 1), 0, s, &mut pr)?;

            let mut p_mask = b.is_vram_u8;
            let mut p_ids = self.topk_ids_m;
            let mut p_wts = self.topk_wts_m;
            let mut p_dk = sc.d_k_active;
            let mut p_acc: u64 = 0;
            let mut tk: i32 = 8;
            let mut min_k: i32 = 8;
            let mut tau_cum: f32 = 1.0;
            let mut vram_tail: i32 = 0;
            let mut keep1: i32 = 1;
            let mut vbonus: f32 = 0.0;
            let mut ctau: f32 = 0.0;
            let mut ke: i32 = 1;
            let mut ptk = [
                arg_ptr(&mut p_o), arg_ptr(&mut p_mask), arg_ptr(&mut p_ids), arg_ptr(&mut p_wts),
                arg_ptr(&mut p_dk), arg_ptr(&mut p_acc), arg_ptr(&mut tk), arg_ptr(&mut min_k),
                arg_ptr(&mut tau_cum), arg_ptr(&mut vram_tail), arg_ptr(&mut keep1),
                arg_ptr(&mut vbonus), arg_ptr(&mut ctau), arg_ptr(&mut ke),
            ];
            eng.drv.launch_kernel(eng.k.moe_router_topk_vram_aware, (1, 1, 1), (256, 1, 1), 0, s, &mut ptk)?;
        }
        self.enqueue_coalesced_moe(
            eng, b.gate_ptr_table, b.up_ptr_table, b.down_ptr_table,
            b.exp_gate_tid, b.exp_down_tid, sc.x_q8_2048, self.topk_ids_m, 1,
        )?;
        // 6. blk.40 Shared Expert (Q4_K) + Reduce & Head HC Norm
        eng.launch_dp4a_gemv(b.sh_gate_exp, sc.x_q8_2048, self.mtp_sh_gate, 512, d, 1)?;
        eng.launch_dp4a_gemv(b.sh_up_exp, sc.x_q8_2048, self.mtp_sh_up, 512, d, 1)?;
        {
            let mut p_g = self.mtp_sh_gate;
            let mut p_u = self.mtp_sh_up;
            let mut p_o = self.mtp_sh_act;
            let mut tot: i32 = 512;
            let mut p = [arg_ptr(&mut p_g), arg_ptr(&mut p_u), arg_ptr(&mut p_o), arg_ptr(&mut tot)];
            eng.drv.launch_kernel(self.mk.moe_swiglu_fuse, (2, 1, 1), (256, 1, 1), 0, s, &mut p)?;
            let mut p_q = sc.x_q8_512;
            let mut nb: i32 = 512 / 32;
            let mut is_bf16: i32 = 1;
            let mut pq = [arg_ptr(&mut p_o), arg_ptr(&mut p_q), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut pq)?;
        }
        eng.launch_dp4a_gemv(b.sh_down_exp, sc.x_q8_512, sc.sh_down, d, 512, 1)?;
        {
            let mut p_md = self.moe_down_m;
            let mut p_tw = self.topk_wts_m;
            let mut p_sd = sc.sh_down;
            let mut p_sg = b.sh_gate_w;
            let mut p_cur = sc.cur;
            let mut p_rh = self.mtp_res_hc;
            let mut p_inj = sc.hc_inject;
            let mut p_nw = b.hc_head_norm;
            let mut p_ox = sc.hc_xn;
            let mut p_oq = sc.x_q8_8192;
            let mut p_dk: u64 = 0;
            let mut tk: i32 = 8;
            let mut p = [
                arg_ptr(&mut p_md), arg_ptr(&mut p_tw), arg_ptr(&mut p_sd), arg_ptr(&mut p_sg),
                arg_ptr(&mut p_cur), arg_ptr(&mut p_rh), arg_ptr(&mut p_inj),
                arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut p_oq), arg_ptr(&mut p_dk),
                arg_ptr(&mut tk), arg_ptr(&mut d), arg_ptr(&mut eps),
            ];
            eng.drv.launch_kernel(eng.k.moe_reduce_and_hc_combine_rmsnorm_q8_1, (4, 1, 1), (256, 1, 1), 0, s, &mut p)?;
        }
        // 7. Advance d_pos_mtp + Head HC + LM Head -> mtp_out_tok
        {
            let mut p_pos = self.d_pos_mtp;
            let mut pa = [arg_ptr(&mut p_pos)];
            eng.drv.launch_kernel(eng.k.advance_d_pos, (1, 1, 1), (1, 1, 1), 0, s, &mut pa)?;
        }
        self.enqueue_hc_pre_custom(eng, b.hc_head_down, b.hc_head_up, sc.x_q8_8192, sc.hc_xn, sc.cur, sc.x_q8_2048, 0)?;
        self.enqueue_lm_head_to(eng, sc.cur, sc.x_q8_2048, self.mtp_out_tok)
    }

    fn enqueue_verify_m3(&self, eng: &Qwen4RustEngine) -> Result<(), String> {
        let s = eng.stream;
        let cfg = &eng.config;
        let sc = &eng.sc;
        let mut d = cfg.n_embd;
        let mut eps = cfg.eps;
        let hc_dim = (cfg.hc * cfg.n_embd) as usize;
        let hc_bytes = hc_dim * 2;
        let q8_8192_bytes = (hc_dim / 32) * Q8_1_BLOCK_BYTES;
        let cur_bytes = (cfg.n_embd as usize) * 2;
        let q8_2048_bytes = ((cfg.n_embd as usize) / 32) * Q8_1_BLOCK_BYTES;

        // Initial L0 Pre-Attn RMSNorm + Q8_1 for m=0..M
        for m in 0..MTP_M {
            let mut p_rh = self.res_hc_m + (m * hc_bytes) as u64;
            let mut p_nw = eng.layers[0].hc_attn_norm;
            let mut p_ox = self.hc_xn_m + (m * hc_bytes) as u64;
            let mut p1 = [arg_ptr(&mut p_rh), arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut d), arg_ptr(&mut eps)];
            eng.drv.launch_kernel(eng.k.hc_rms_norm, (4, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
            let mut p_q8 = self.x_q8_8192_m + (m * q8_8192_bytes) as u64;
            let mut nb: i32 = 8192 / 32;
            let mut is_bf16: i32 = 1;
            let mut p2 = [arg_ptr(&mut p_ox), arg_ptr(&mut p_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p2)?;
        }

        for il in 0..cfg.n_layers {
            let lw = &eng.layers[il];

            // CRITICAL-4 fix: Layer-1 PLE Engram per token m=0..M + conv_state rollback checkpoints!
            if il == 1 {
                if let Some(ref ple) = eng.ple1 {
                    let ple_conv_bytes = ((cfg.ple_kern as usize).saturating_sub(1).max(1))
                        * (cfg.ple_ngram as usize).max(1)
                        * 8192
                        * 4;
                    let f_ple_gemv = eng.k.gemv_f32_bf16_to_bf16.unwrap_or(eng.k.gemv_f32_bf16_small);
                    for m in 0..MTP_M {
                        let rh_m = self.res_hc_m + (m * hc_bytes) as u64;
                        let xn_m = self.hc_xn_m + (m * hc_bytes) as u64;
                        let q8_8k_m = self.x_q8_8192_m + (m * q8_8192_bytes) as u64;
                        let mut p_emb = self.ple_emb_m + (m * cur_bytes) as u64;
                        let mut p_pk = ple.ple_key.ptr;
                        let mut p_pv = ple.ple_value.ptr;
                        let mut p_ko = sc.ple_key;
                        let mut p_vo = sc.ple_val;
                        let mut m8: i32 = 8192;
                        let mut m2: i32 = 2048;
                        let mut p1 = [arg_ptr(&mut p_pk), arg_ptr(&mut p_emb), arg_ptr(&mut p_ko), arg_ptr(&mut m8), arg_ptr(&mut d)];
                        eng.drv.launch_kernel(f_ple_gemv, (1024, 1, 1), (256, 1, 1), 0, s, &mut p1)?;
                        let mut p2 = [arg_ptr(&mut p_pv), arg_ptr(&mut p_emb), arg_ptr(&mut p_vo), arg_ptr(&mut m2), arg_ptr(&mut d)];
                        eng.drv.launch_kernel(f_ple_gemv, (256, 1, 1), (256, 1, 1), 0, s, &mut p2)?;

                        let mut p_h = rh_m;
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
                        eng.drv.launch_kernel(eng.k.ple_gate_norm, (cfg.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut p3)?;

                        let mut p_cs = ple.conv_state;
                        let mut p_cw = ple.conv_w;
                        let mut hc_dim: i32 = 8192;
                        let mut kern = cfg.ple_kern;
                        let mut dil = cfg.ple_ngram;
                        let mut p4 = [
                            arg_ptr(&mut p_h), arg_ptr(&mut p_gb), arg_ptr(&mut p_nb),
                            arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                            arg_ptr(&mut hc_dim), arg_ptr(&mut kern), arg_ptr(&mut dil),
                        ];
                        eng.drv.launch_kernel(eng.k.ple_dilated_conv_silu_add, ((hc_dim as u32) / 256, 1, 1), (256, 1, 1), 0, s, &mut p4)?;

                        if m < MTP_M - 1 {
                            eng.drv.memcpy_dtod_async(self.ckpt_ple_conv[m], ple.conv_state, ple_conv_bytes, s)?;
                        }

                        // Refresh Layer-1 pre-attn RMSNorm + Q8_1 after PLE residual update
                        let mut p_nw = lw.hc_attn_norm;
                        let mut p_ox = xn_m;
                        let mut p5 = [arg_ptr(&mut p_h), arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut d), arg_ptr(&mut eps)];
                        eng.drv.launch_kernel(eng.k.hc_rms_norm, (cfg.hc as u32, 1, 1), (256, 1, 1), 0, s, &mut p5)?;
                        let mut p_q8 = q8_8k_m;
                        let mut nb: i32 = 8192 / 32;
                        let mut is_bf16: i32 = 1;
                        let mut p6 = [arg_ptr(&mut p_ox), arg_ptr(&mut p_q8), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                        eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p6)?;
                    }
                }
            }

            // For QSA layers, initialize working pos = sc.d_pos (advancing +1 per token m=0,1,2)
            let is_qsa = matches!(lw.block, Qwen4BlockW::Qsa { .. });
            if is_qsa {
                eng.drv.memcpy_dtod_async(self.d_pos_work, sc.d_pos, 4, s)?;
            }

            // 1. Attention / DeltaNet + Post-Attn HC + Pre-FFN HC + Router per token m=0..M
            for m in 0..MTP_M {
                let rh_m = self.res_hc_m + (m * hc_bytes) as u64;
                let xn_m = self.hc_xn_m + (m * hc_bytes) as u64;
                let q8_8k_m = self.x_q8_8192_m + (m * q8_8192_bytes) as u64;
                let cur_p = self.cur_m + (m * cur_bytes) as u64;
                let q8_2k_p = self.x_q8_2048_m + (m * q8_2048_bytes) as u64;
                let inj_p = self.hc_inj_m + (m * 16) as u64;

                self.enqueue_hc_pre_custom(eng, lw.hc_attn_down, lw.hc_attn_up, q8_8k_m, xn_m, cur_p, q8_2k_p, inj_p)?;

                match &lw.block {
                    Qwen4BlockW::DeltaNet {
                        gdn_idx, attn_qkv_gate, ssm_beta_alpha, ssm_dt_bias, ssm_a, ssm_conv_w, ssm_norm, ssm_out,
                    } => {
                        let st = &eng.gdn_states[*gdn_idx];
                        eng.launch_dp4a_gemv(*attn_qkv_gate, q8_2k_p, sc.gdn_qkvz, 12288, d, 1)?;
                        {
                            let mut p_w = ssm_beta_alpha.ptr;
                            let mut p_x = cur_p;
                            let mut p_o = sc.gdn_ba;
                            let mut mm: i32 = 64;
                            let mut p = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut mm), arg_ptr(&mut d)];
                            eng.drv.launch_kernel(eng.k.gemv_f32_bf16_small, (8, 1, 1), (256, 1, 1), 0, s, &mut p)?;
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
                            let mut p = [
                                arg_ptr(&mut p_qkv), arg_ptr(&mut p_cs), arg_ptr(&mut p_cw),
                                arg_ptr(&mut p_beta), arg_ptr(&mut p_alpha), arg_ptr(&mut p_dt),
                                arg_ptr(&mut p_a), arg_ptr(&mut p_z), arg_ptr(&mut p_sn),
                                arg_ptr(&mut p_ss), arg_ptr(&mut p_out),
                                arg_ptr(&mut nk), arg_ptr(&mut nv), arg_ptr(&mut eps),
                            ];
                            eng.drv.launch_kernel(eng.k.gdn_decode_step_bf16_fused, (nk as u32, 1, 1), (512, 1, 1), 0, s, &mut p)?;
                        }
                        if m < MTP_M - 1 {
                            eng.drv.memcpy_dtod_async(self.ckpt_gdn_conv[*gdn_idx][m], st.conv_state, 3 * 8192 * 4, s)?;
                            eng.drv.memcpy_dtod_async(self.ckpt_gdn_s[*gdn_idx][m], st.state_s, 32 * 128 * 128 * 2, s)?;
                        }
                        {
                            let mut p_x = sc.gdn_out;
                            let mut p_o = sc.x_q8_4096;
                            let mut nb: i32 = 4096 / 32;
                            let mut is_bf16: i32 = 1;
                            let mut p = [arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut nb), arg_ptr(&mut is_bf16)];
                            eng.drv.launch_kernel(eng.k.quantize_x_q8_1, (((nb as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, s, &mut p)?;
                        }
                        eng.launch_dp4a_gemv(*ssm_out, sc.x_q8_4096, sc.block_out, d, 4096, 1)?;
                    }
                    Qwen4BlockW::Qsa {
                        qsa_idx, idx_k_proj, idx_q_proj, idx_k_norm, idx_q_norm,
                        attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output,
                    } => {
                        let st = &eng.qsa_states[*qsa_idx];
                        self.enqueue_qsa_step(
                            eng, st, *idx_k_proj, *idx_q_proj, *idx_k_norm, *idx_q_norm,
                            *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output,
                            cur_p, q8_2k_p, self.d_pos_work,
                        )?;
                        if m < MTP_M - 1 {
                            eng.drv.memcpy_dtod_async(self.ckpt_qsa_ring[*qsa_idx][m], st.idx_k_ring, 4 * 128 * 4, s)?;
                        }
                        let mut p_pos = self.d_pos_work;
                        let mut pa = [arg_ptr(&mut p_pos)];
                        eng.drv.launch_kernel(eng.k.advance_d_pos, (1, 1, 1), (1, 1, 1), 0, s, &mut pa)?;
                    }
                }

                // Post-Attn HC combine + Pre-FFN RMSNorm + Pre-FFN HC
                {
                    let mut p_rh = rh_m;
                    let mut p_bo = sc.block_out;
                    let mut p_inj = inj_p;
                    let mut p_nw = lw.hc_ffn_norm;
                    let mut p_ox = xn_m;
                    let mut p_oq = q8_8k_m;
                    let mut p = [
                        arg_ptr(&mut p_rh), arg_ptr(&mut p_bo), arg_ptr(&mut p_inj),
                        arg_ptr(&mut p_nw), arg_ptr(&mut p_ox), arg_ptr(&mut p_oq),
                        arg_ptr(&mut d), arg_ptr(&mut eps),
                    ];
                    eng.drv.launch_kernel(eng.k.hc_combine_and_rmsnorm_q8_1, (4, 1, 1), (256, 1, 1), 0, s, &mut p)?;
                }
                self.enqueue_hc_pre_custom(eng, lw.hc_ffn_down, lw.hc_ffn_up, q8_8k_m, xn_m, cur_p, q8_2k_p, inj_p)?;

                // Router + Precision Cold-Tail Prune (tau=0.14) + Pad pruned slots for coalesced M=3!
                {
                    let mut p_w = lw.router_w_bf16;
                    let mut p_x = cur_p;
                    let mut p_o = sc.router_logits;
                    let mut n_e: i32 = 256;
                    let mut pr = [arg_ptr(&mut p_w), arg_ptr(&mut p_x), arg_ptr(&mut p_o), arg_ptr(&mut n_e), arg_ptr(&mut d)];
                    eng.drv.launch_kernel(eng.k.router_mv_bf16_f32, (32, 1, 1), (256, 1, 1), 0, s, &mut pr)?;

                    let mut p_mask = lw.is_vram_u8;
                    let mut p_ids = self.topk_ids_m + (m * 8 * 4) as u64;
                    let mut p_wts = self.topk_wts_m + (m * 8 * 4) as u64;
                    let mut p_dk = sc.d_k_active;
                    let mut p_acc = sc.d_k_accum;
                    let mut tk = cfg.top_k;
                    let mut min_k: i32 = 1;
                    let mut tau_cum: f32 = 1.0;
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
                    eng.drv.launch_kernel(eng.k.moe_router_topk_vram_aware, (1, 1, 1), (256, 1, 1), 0, s, &mut ptk)?;

                    let mut pp = [arg_ptr(&mut p_ids), arg_ptr(&mut p_wts), arg_ptr(&mut p_dk), arg_ptr(&mut tk)];
                    eng.drv.launch_kernel(self.mk.pad_pruned_topk, (1, 1, 1), (32, 1, 1), 0, s, &mut pp)?;
                }
            }

            // 2. GPU-COALESCED M=3 ROUTED MoE (reads each unique expert ONCE across all 3 tokens!)
            self.enqueue_coalesced_moe(
                eng, lw.gate_ptr_table, lw.up_ptr_table, lw.down_ptr_table,
                lw.exp_gate_tid, lw.exp_down_tid, self.x_q8_2048_m, self.topk_ids_m, MTP_M as i32,
            )?;

            // 3. Shared Expert + Fused MoE Reduce & HC Combine + Next Pre-Attn RMSNorm per token m=0..M
            for m in 0..MTP_M {
                let rh_m = self.res_hc_m + (m * hc_bytes) as u64;
                let xn_m = self.hc_xn_m + (m * hc_bytes) as u64;
                let q8_8k_m = self.x_q8_8192_m + (m * q8_8192_bytes) as u64;
                let cur_p = self.cur_m + (m * cur_bytes) as u64;
                let q8_2k_p = self.x_q8_2048_m + (m * q8_2048_bytes) as u64;
                let inj_p = self.hc_inj_m + (m * 16) as u64;

                {
                    let mut p_g = lw.sh_gate_exp.ptr;
                    let mut p_u = lw.sh_up_exp.ptr;
                    let mut p_x = q8_2k_p;
                    let mut p_o = sc.x_q8_512;
                    let mut p_bf: u64 = 0;
                    let mut n_out = cfg.n_ff_shexp;
                    let mut p = [
                        arg_ptr(&mut p_g), arg_ptr(&mut p_u), arg_ptr(&mut p_x), arg_ptr(&mut p_o),
                        arg_ptr(&mut p_bf), arg_ptr(&mut n_out), arg_ptr(&mut d),
                    ];
                    eng.drv.launch_kernel(eng.k.shexp_q5k_dual_gate_up_swiglu_q8_1, ((n_out / 32) as u32, 1, 1), (1024, 1, 1), 0, s, &mut p)?;
                }
                eng.launch_dp4a_gemv(lw.sh_down_exp, sc.x_q8_512, sc.sh_down, d, cfg.n_ff_shexp, 1)?;
                {
                    let mut nw = if il + 1 < cfg.n_layers {
                        eng.layers[il + 1].hc_attn_norm
                    } else {
                        eng.output_hc_norm
                    };
                    let mut p_md = self.moe_down_m + (m * 8 * (d as usize) * 2) as u64;
                    let mut p_tw = self.topk_wts_m + (m * 8 * 4) as u64;
                    let mut p_sd = sc.sh_down;
                    let mut p_sg = lw.sh_gate_w;
                    let mut p_cur = cur_p;
                    let mut p_rh = rh_m;
                    let mut p_inj = inj_p;
                    let mut p_ox = xn_m;
                    let mut p_oq = q8_8k_m;
                    let mut p_dk: u64 = 0; // pruned slots already have weight=0.0f
                    let mut tk = cfg.top_k;
                    let mut p = [
                        arg_ptr(&mut p_md), arg_ptr(&mut p_tw), arg_ptr(&mut p_sd), arg_ptr(&mut p_sg),
                        arg_ptr(&mut p_cur), arg_ptr(&mut p_rh), arg_ptr(&mut p_inj),
                        arg_ptr(&mut nw), arg_ptr(&mut p_ox), arg_ptr(&mut p_oq), arg_ptr(&mut p_dk),
                        arg_ptr(&mut tk), arg_ptr(&mut d), arg_ptr(&mut eps),
                    ];
                    eng.drv.launch_kernel(eng.k.moe_reduce_and_hc_combine_rmsnorm_q8_1, (4, 1, 1), (256, 1, 1), 0, s, &mut p)?;
                }
            }
        }

        // Final Output HC + LM Head for m=0..M -> verify_toks[0..M]
        for m in 0..MTP_M {
            let xn_m = self.hc_xn_m + (m * hc_bytes) as u64;
            let q8_8k_m = self.x_q8_8192_m + (m * q8_8192_bytes) as u64;
            let cur_p = self.cur_m + (m * cur_bytes) as u64;
            let q8_2k_p = self.x_q8_2048_m + (m * q8_2048_bytes) as u64;
            let out_tok = self.verify_toks + (m * 4) as u64;
            self.enqueue_hc_pre_custom(eng, eng.output_hc_down, eng.output_hc_up, q8_8k_m, xn_m, cur_p, q8_2k_p, 0)?;
            self.enqueue_lm_head_to(eng, cur_p, q8_2k_p, out_tok)?;
        }
        Ok(())
    }

    pub fn capture_graphs(&mut self, eng: &mut Qwen4RustEngine) -> Result<(), String> {
        if self.g_draft.is_some() && self.g_verify.is_some() {
            return Ok(());
        }
        let s = eng.stream;
        eng.reset_state()?;
        eng.drv.memset_d8(self.d_pos_mtp, 0, 4)?;
        eng.drv.memset_d8(self.b40_qsa.idx_k_ring, 0, 4 * 128 * 4)?;

        // Warmup both graphs
        for _ in 0..2 {
            eng.drv.memset_d8(eng.sc.d_pos, 0, 4)?;
            eng.drv.memset_d8(self.d_pos_mtp, 0, 4)?;
            self.enqueue_blk40_step(eng)?;
            self.enqueue_verify_m3(eng)?;
            eng.drv.stream_synchronize(s)?;
        }

        // Capture Graph 1: blk.40 Draft Step
        eng.reset_state()?;
        eng.drv.stream_begin_capture(s, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        self.enqueue_blk40_step(eng)?;
        let gd = eng.drv.stream_end_capture(s)?;
        let ed = eng.drv.graph_instantiate(gd)?;

        // Capture Graph 2: Full 40-Layer M=3 Coalesced Verify
        eng.drv.stream_begin_capture(s, CU_STREAM_CAPTURE_MODE_RELAXED)?;
        self.enqueue_verify_m3(eng)?;
        let gv = eng.drv.stream_end_capture(s)?;
        let ev = eng.drv.graph_instantiate(gv)?;

        eng.drv.stream_synchronize(s)?;
        eng.reset_state()?;
        self.g_draft = Some((gd, ed));
        self.g_verify = Some((gv, ev));
        Ok(())
    }

    fn upload_tok_to(
        &self,
        eng: &mut Qwen4RustEngine,
        tok: i32,
        stage_slot: usize,
        dst_emb_only: CUdeviceptr,
        dst_hc_4x: Option<CUdeviceptr>,
    ) -> Result<(), String> {
        // HIGH-1 fix: use pinned mapped staging buffer (slot 0..3 x 16 KiB) — zero dangling pageable Vecs!
        let row_bytes = (eng.config.n_embd as usize) * 2; // 4096 bytes
        let slot_stride = row_bytes * 4; // 16384 bytes
        let slot_off = (stage_slot % 4) * slot_stride;
        let stage = unsafe {
            std::slice::from_raw_parts_mut((self.stage_host as *mut u8).add(slot_off), slot_stride)
        };
        if let Some(ref mut f) = eng.emb_file {
            let off = (tok.max(0) as u64) * (row_bytes as u64);
            if f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut stage[..row_bytes])).is_err() {
                stage[..row_bytes].fill(0);
            }
        } else {
            stage[..row_bytes].fill(0);
        }
        let src_dptr = self.stage_dptr + slot_off as u64;
        if dst_emb_only != 0 {
            eng.drv.memcpy_dtod_async(dst_emb_only, src_dptr, row_bytes, eng.stream)?;
        }
        if let Some(hc_dst) = dst_hc_4x {
            for c in 1..4 {
                stage.copy_within(0..row_bytes, c * row_bytes);
            }
            eng.drv.memcpy_dtod_async(hc_dst, src_dptr, slot_stride, eng.stream)?;
        }
        Ok(())
    }

    fn upload_ple_batch(&self, eng: &mut Qwen4RustEngine, in_toks: &[i32; MTP_M]) -> Result<(), String> {
        let row_bytes = (eng.config.n_embd as usize) * 2;
        let ple_base_off = 64 * 1024; // slots 4..5 in the 96 KiB pinned staging buffer
        let total_bytes = MTP_M * row_bytes;
        if let Some(ref mut ple) = eng.ple_ssd {
            let mut hist = eng.prev_tokens.clone();
            for (m, &tok) in in_toks.iter().enumerate() {
                let dst_u16 = unsafe {
                    std::slice::from_raw_parts_mut(
                        (self.stage_host as *mut u8).add(ple_base_off + m * row_bytes) as *mut u16,
                        eng.config.n_embd as usize,
                    )
                };
                ple.fill_ple_bf16(tok, &hist, eng.config.ple_eos_id, dst_u16);
                hist.push(tok);
            }
            eng.drv.memcpy_dtod_async(
                self.ple_emb_m,
                self.stage_dptr + ple_base_off as u64,
                total_bytes,
                eng.stream,
            )?;
        } else {
            eng.drv.memset_d8(self.ple_emb_m, 0, total_bytes)?;
        }
        Ok(())
    }

    pub fn bench_mtp_steps(&mut self, eng: &mut Qwen4RustEngine, start_tok: i32, target_tokens: usize) -> Result<MtpBenchStats, String> {
        self.capture_graphs(eng)?;
        let ed = self.g_draft.unwrap().1;
        let ev = self.g_verify.unwrap().1;
        let s = eng.stream;
        let hc_bytes = ((eng.config.hc * eng.config.n_embd) as usize) * 2;
        let ple_conv_bytes = ((eng.config.ple_kern as usize).saturating_sub(1).max(1))
            * (eng.config.ple_ngram as usize).max(1)
            * 8192
            * 4;

        // Seed blk.40 pos to 0 (safe local 4K window)
        let mut cur_pos = eng.cur_pos;
        let mut mtp_pos: usize = 0;
        eng.drv.memcpy_htod(self.d_pos_mtp, &(mtp_pos as i32).to_le_bytes())?;
        eng.drv.memset_d8(self.b40_qsa.idx_k_ring, 0, 4 * 128 * 4)?;

        // Initial seed hidden state (zeros for first draft)
        eng.drv.memset_d8(self.mtp_h_in, 0, hc_bytes)?;
        let mut last_tok = start_tok;

        let ev0 = eng.drv.event_create()?;
        let ev1 = eng.drv.event_create()?;
        eng.drv.stream_synchronize(s)?;
        let t_wall0 = Instant::now();
        eng.drv.event_record(ev0, s)?;

        let mut emitted = 0usize;
        let mut cycles = 0usize;
        let mut total_drafted = 0usize;
        let mut total_acc_drafts = 0usize;

        while emitted < target_tokens {
            // HIGH-4 fix: guard against max_ctx OOB KV writes
            if cur_pos + MTP_M >= eng.config.max_ctx {
                break;
            }
            // 1. Draft K=2 tokens via blk.40 graph (snapshot idx_k_ring after k=0 for rollback!)
            let mut drafts = [0i32; MTP_K];
            let mut prev_d_tok = last_tok;
            for k in 0..MTP_K {
                self.upload_tok_to(eng, prev_d_tok, k, self.mtp_emb_in, None)?;
                eng.drv.graph_launch(ed, s)?;
                if k == 0 {
                    eng.drv.memcpy_dtod_async(self.ckpt_b40_ring, self.b40_qsa.idx_k_ring, 4 * 128 * 4, s)?;
                }
                let mut tb = [0u8; 4];
                eng.drv.memcpy_dtoh_async(&mut tb, self.mtp_out_tok, s)?;
                eng.drv.stream_synchronize(s)?;
                let d_tok = i32::from_le_bytes(tb);
                drafts[k] = d_tok;
                prev_d_tok = d_tok;
                if k + 1 < MTP_K {
                    eng.drv.memcpy_dtod_async(self.mtp_h_in, self.mtp_res_hc, hc_bytes, s)?;
                }
            }

            // 2. Upload M=3 embeddings [last_tok, d0, d1] + Layer-1 PLE batch and launch M=3 verify graph!
            let in_toks = [last_tok, drafts[0], drafts[1]];
            for m in 0..MTP_M {
                self.upload_tok_to(eng, in_toks[m], m, 0, Some(self.res_hc_m + (m * hc_bytes) as u64))?;
            }
            self.upload_ple_batch(eng, &in_toks)?;
            eng.drv.memcpy_htod(eng.sc.d_pos, &(cur_pos as i32).to_le_bytes())?;
            eng.drv.graph_launch(ev, s)?;

            let mut vb = [0u8; MTP_M * 4];
            eng.drv.memcpy_dtoh_async(&mut vb, self.verify_toks, s)?;
            eng.drv.stream_synchronize(s)?;
            let vtoks = [
                i32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]),
                i32::from_le_bytes([vb[4], vb[5], vb[6], vb[7]]),
                i32::from_le_bytes([vb[8], vb[9], vb[10], vb[11]]),
            ];

            // 3. Greedy verification
            let mut n_acc = 1usize;
            if vtoks[0] == drafts[0] {
                n_acc = 2;
                if vtoks[1] == drafts[1] {
                    n_acc = 3;
                }
            }

            // 4. Exact < 0.1 ms GPU state rollback (GDN + QSA ring + Layer-1 PLE conv_state!)
            if n_acc < MTP_M {
                let ck = n_acc - 1;
                for (gi, gs) in eng.gdn_states.iter().enumerate() {
                    eng.drv.memcpy_dtod_async(gs.conv_state, self.ckpt_gdn_conv[gi][ck], 3 * 8192 * 4, s)?;
                    eng.drv.memcpy_dtod_async(gs.state_s, self.ckpt_gdn_s[gi][ck], 32 * 128 * 128 * 2, s)?;
                }
                for (qi, qs) in eng.qsa_states.iter().enumerate() {
                    eng.drv.memcpy_dtod_async(qs.idx_k_ring, self.ckpt_qsa_ring[qi][ck], 4 * 128 * 4, s)?;
                }
                if let Some(ref ple) = eng.ple1 {
                    eng.drv.memcpy_dtod_async(ple.conv_state, self.ckpt_ple_conv[ck], ple_conv_bytes, s)?;
                }
            }

            // HIGH-4 fix: keep blk.40 KV & idx_k_ring synchronized with n_acc!
            if n_acc == 1 {
                eng.drv.memcpy_dtod_async(self.b40_qsa.idx_k_ring, self.ckpt_b40_ring, 4 * 128 * 4, s)?;
            } else if n_acc == 3 {
                // Draft loop wrote mtp_pos+0 and mtp_pos+1; sync bonus slot mtp_pos+2 before advancing by 3!
                self.upload_tok_to(eng, drafts[1], 3, self.mtp_emb_in, None)?;
                eng.drv.memcpy_dtod_async(self.mtp_h_in, self.res_hc_m + hc_bytes as u64, hc_bytes, s)?;
                eng.drv.graph_launch(ed, s)?;
            }

            // Update host token history for Layer-1 PLE n-gram hashing
            for &t in &in_toks[..n_acc] {
                eng.prev_tokens.push(t);
            }

            // 5. Commit accepted hidden state & positions for next cycle
            eng.drv.memcpy_dtod_async(self.mtp_h_in, self.res_hc_m + ((n_acc - 1) * hc_bytes) as u64, hc_bytes, s)?;
            cur_pos += n_acc;
            mtp_pos = (mtp_pos + n_acc) % (MTP_MAX_CTX - 16);
            eng.drv.stream_synchronize(s)?;
            eng.drv.memcpy_htod(self.d_pos_mtp, &(mtp_pos as i32).to_le_bytes())?;
            last_tok = vtoks[n_acc - 1];

            cycles += 1;
            total_drafted += MTP_K;
            total_acc_drafts += n_acc - 1;
            emitted += n_acc;
        }

        eng.cur_pos = cur_pos;
        eng.drv.event_record(ev1, s)?;
        eng.drv.event_synchronize(ev1)?;
        let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = eng.drv.event_elapsed_ms(ev0, ev1)? as f64;
        eng.drv.event_destroy(ev0)?;
        eng.drv.event_destroy(ev1)?;

        Ok(MtpBenchStats {
            tokens_emitted: emitted,
            cycles,
            drafted: total_drafted,
            accepted_drafts: total_acc_drafts,
            mean_accepted_per_cycle: (emitted as f64) / (cycles.max(1) as f64),
            acceptance_rate: (total_acc_drafts as f64) / (total_drafted.max(1) as f64),
            gpu_ms,
            wall_ms,
            tok_s_gpu: (emitted as f64) / (gpu_ms / 1000.0).max(1e-9),
            tok_s_wall: (emitted as f64) / (wall_ms / 1000.0).max(1e-9),
            vram_experts_per_layer: eng.vram_experts_per_layer,
        })
    }

    pub fn destroy(mut self, eng: &Qwen4RustEngine) {
        let _ = eng.drv.stream_synchronize(eng.stream);
        if let Some((g, e)) = self.g_draft.take() {
            let _ = eng.drv.graph_exec_destroy(e);
            let _ = eng.drv.graph_destroy(g);
        }
        if let Some((g, e)) = self.g_verify.take() {
            let _ = eng.drv.graph_exec_destroy(e);
            let _ = eng.drv.graph_destroy(g);
        }
        for &p in &self.allocs {
            let _ = eng.drv.mem_free(p);
        }
        for &hp in &self.pinned_hosts {
            let _ = eng.drv.mem_free_host(hp);
        }
        for &m in &self.extra_mods {
            let _ = eng.drv.module_unload(m);
        }
    }
}
