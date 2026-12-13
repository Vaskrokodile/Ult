"""100% CPU-Only (0 VRAM!) Round 13 Prep for Pure Rust `LFM3-1.7B` Suffix-Trie `M=5` (`EXACT=True`).

1. Compiles `E:\\models\\lfm3_rust_bin\\lfm3_m5_verify.ptx` via CPU NVRTC (`0 VRAM`):
   - `lfm3_embed_rope_gather_m5_kernel`: gathers all M=5 token embeddings + 4x RoPE tables in 1 launch.
   - `lfm3_shortconv_l7_interleaved_m5_kernel`: reads interleaved `[M, D, 3]` directly from
     `int4_gemv_m5_lop3_k2048_kernel`, executes all M=5 sequential causal ShortConv L=7 steps in
     1 launch, updates `conv_state` in-place, and saves all M=5 `conv_history[t]` snapshots for O(1) rollback!
2. Writes `E:\\models\\lfm3_rust_bin\\m5_manifest.txt` documenting every `.visible .entry` kernel name,
   exact parameter list, dynamic smem bytes, and grid/block dims for `rust_polyinfer/src/lfm3_suffix_m5.rs`.
3. Tokenizes the exact 4 `lfm3_suffix_spec_bench.py` prompts (`Direct_Fib`, `HashTable`, `QuickSort`,
   `Structured_JSON_Prose`) on CPU into `E:\\models\\lfm3_rust_bin\\suffix_prompts.txt`.

CLI (100% CPU, 0 VRAM):
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\inference\\export_rust_lfm3_m5.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from transformers import AutoTokenizer

import cuda_runtime
from lfm3_suffix_spec_bench import PROMPTS

DEFAULT_BIN_DIR = Path(r"E:\models\lfm3_rust_bin")
MODEL_ID = "LiquidAI/LFM3-1.7B"


_M5_HELPER_CUDA = r"""
// ============================================================================
// Pure Rust LFM3 M=5 Verify Helper Kernels (NVRTC 12.4, sm_86, header-free)
// ============================================================================

// 1. Gather M token embeddings [M, 2048] + 4x RoPE [M, 64] in ONE launch
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lfm3_embed_rope_gather_m5_kernel(
    const long long* __restrict__ tok_ids,      // [M] int64
    const int* __restrict__ positions,          // [M] int32
    const unsigned short* __restrict__ embed,   // [V, 2048] bf16
    const float* __restrict__ full_cos,         // [max_seq, 64] f32
    const float* __restrict__ full_sin,         // [max_seq, 64] f32
    const float* __restrict__ slid_cos,         // [max_seq, 64] f32
    const float* __restrict__ slid_sin,         // [max_seq, 64] f32
    unsigned short* __restrict__ out_h,         // [M, 2048] bf16
    float* __restrict__ out_fcos,               // [M, 64] f32
    float* __restrict__ out_fsin,               // [M, 64] f32
    float* __restrict__ out_scos,               // [M, 64] f32
    float* __restrict__ out_ssin,               // [M, 64] f32
    int D,                                      // 2048
    int rope_half                               // 64
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const long long tok = tok_ids[m];
    const int pos = positions[m];

    const unsigned short* src_e = embed + (size_t)tok * D;
    unsigned short* dst_h = out_h + (size_t)m * D;
    for (int i = tid; i < D; i += 256) {
        dst_h[i] = src_e[i];
    }
    if (tid < rope_half) {
        out_fcos[m * rope_half + tid] = full_cos[(size_t)pos * rope_half + tid];
        out_fsin[m * rope_half + tid] = full_sin[(size_t)pos * rope_half + tid];
        out_scos[m * rope_half + tid] = slid_cos[(size_t)pos * rope_half + tid];
        out_ssin[m * rope_half + tid] = slid_sin[(size_t)pos * rope_half + tid];
    }
}

// 2. Sequential M=5 Causal ShortConv L=7 reading INTERLEAVED [M, D, 3] directly!
// Updates conv_state [D, 7] in-place AND writes all M conv_history[t, D, 7] snapshots
// for O(1) zero-replay rollback in ONE kernel launch!
// Grid: ((D + 255) / 256, 1, 1) = (8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lfm3_shortconv_l7_interleaved_m5_kernel(
    const unsigned short* __restrict__ bcx_interleaved, // [M, D, 3] bf16 (from in_proj_qw)
    unsigned short* __restrict__ conv_state,            // [D, 7] bf16 (updated to step M-1)
    const unsigned short* __restrict__ conv_weight,     // [D, 7] bf16
    unsigned short* __restrict__ conv_history,          // [M, D, 7] bf16 (snapshot per step t)
    unsigned short* __restrict__ y_out,                 // [M, D] bf16
    int M,                                              // 5
    int D                                               // 2048
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= D) return;

    const unsigned short* cw = conv_weight + ch * 7;
    const float w0 = bf16_to_f32(cw[0]);
    const float w1 = bf16_to_f32(cw[1]);
    const float w2 = bf16_to_f32(cw[2]);
    const float w3 = bf16_to_f32(cw[3]);
    const float w4 = bf16_to_f32(cw[4]);
    const float w5 = bf16_to_f32(cw[5]);
    const float w6 = bf16_to_f32(cw[6]);

    unsigned short* st = conv_state + ch * 7;
    float s0 = bf16_to_f32(st[0]);
    float s1 = bf16_to_f32(st[1]);
    float s2 = bf16_to_f32(st[2]);
    float s3 = bf16_to_f32(st[3]);
    float s4 = bf16_to_f32(st[4]);
    float s5 = bf16_to_f32(st[5]);
    float s6 = bf16_to_f32(st[6]);

    for (int t = 0; t < M; ++t) {
        const size_t base = ((size_t)t * D + ch) * 3;
        const float b_g = bf16_to_f32(bcx_interleaved[base + 0]);
        const float c_g = bf16_to_f32(bcx_interleaved[base + 1]);
        const float x_i = bf16_to_f32(bcx_interleaved[base + 2]);

        // Causal shift left + insert B * x at slot 6
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6;
        s6 = b_g * x_i;

        // Snapshot into conv_history[t, ch, 0..6]
        unsigned short* hist = conv_history + ((size_t)t * D + ch) * 7;
        hist[0] = f32_to_bf16(s0);
        hist[1] = f32_to_bf16(s1);
        hist[2] = f32_to_bf16(s2);
        hist[3] = f32_to_bf16(s3);
        hist[4] = f32_to_bf16(s4);
        hist[5] = f32_to_bf16(s5);
        hist[6] = f32_to_bf16(s6);

        const float conv_y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + s4 * w4 + s5 * w5 + s6 * w6;
        y_out[(size_t)t * D + ch] = f32_to_bf16(c_g * conv_y);
    }

    // Write final state (after step M-1) back to conv_state
    st[0] = f32_to_bf16(s0);
    st[1] = f32_to_bf16(s1);
    st[2] = f32_to_bf16(s2);
    st[3] = f32_to_bf16(s3);
    st[4] = f32_to_bf16(s4);
    st[5] = f32_to_bf16(s5);
    st[6] = f32_to_bf16(s6);
}
"""


M5_MANIFEST_TEXT = """# LFM3-1.7B Pure Rust Suffix-Trie M=5 EXACT=True Verification Blueprint
# Target: rust_polyinfer/src/lfm3_suffix_m5.rs (0 MB extra weights, 100% compatible with weights.bin!)
#
# PTX Modules:
#   - Primary (already loaded): `lfm3_megakernels.ptx`
#   - M=5 Helpers (new):        `lfm3_m5_verify.ptx`
#
# Static M=5 Scratch Buffers (total < 4 MiB VRAM):
#   - v_tok_ids_i64:  [5] i64
#   - v_positions:    [5] i32  (start_pos .. start_pos+4)
#   - v_seq_lens:     [5] i32  (start_pos+1 .. start_pos+5)  <-- causal masking via seq_lens!
#   - v_full_slots:   [5] i32
#   - v_slid_slots:   [5] i32
#   - v_full_bt:      [5, max_blocks] i32 (5 copies of slot-0 full_block_table)
#   - v_slid_bt:      [5, max_blocks] i32 (5 copies of slot-0 sliding_block_table)
#   - h_m5:           [5, 2048] bf16
#   - h_norm_m5:      [5, 2048] bf16
#   - bcx_m5:         [5, 6144] bf16
#   - qkvg_m5:        [5, 3088] bf16
#   - q_rot_m5:       [5, 16, 128] bf16
#   - gate_m5:        [5, 16] bf16
#   - op_out_m5:      [5, 2048] bf16
#   - conv_hist:      13 x [5, 2048, 7] bf16  (O(1) zero-replay rollback snapshots!)
#   - c2f_q_m5:       [5, 128] bf16 (or run 5x c2f_proj_128_b1_kernel at row offsets t*2048 -> t*128!)
#   - c2f_cand_ids:   [5, 768] i32
#   - c2f_cand_sc:    [5, 768] f32
#   - v_next_toks:    [5] i64
#
# ============================================================================
# EXACT M=5 VERIFY FORWARD PASS (1-Read Conv/Attn + Exact v8 BitPlane MLP!)
# ============================================================================
#
# 0. Embed + 4x RoPE Gather (from `lfm3_m5_verify.ptx`):
#    Kernel: `lfm3_embed_rope_gather_m5_kernel`
#    Grid: (5, 1, 1), Block: (256, 1, 1), smem=0
#    Args (14): (v_tok_ids_i64, v_positions, embed_tokens, full_cos, full_sin, slid_cos, slid_sin,
#                h_m5, fcos_m5, fsin_m5, scos_m5, ssin_m5, D=2048, rope_half=64)
#
# For each layer i = 0..23:
#   1. Pre-Operator RMSNorm (from `lfm3_megakernels.ptx`):
#      Kernel: `rmsnorm_bf16_vec8_kernel`
#      Grid: (5, 1, 1), Block: (256, 1, 1), smem=0
#      Args (5): (h_m5, l{i}.operator_norm, h_norm_m5, D=2048, eps=1e-5f)
#
#   2a. IF Conv Layer (13 layers: 0,1,3,5,7,9,11,13,15,17,19,21,23):
#       - 1-Read M=5 Conv in_proj (6144 x 2048, interleaved [B,C,x] in weights.bin!):
#         Kernel: `int4_gemv_m5_lop3_k2048_kernel` (`lfm3_megakernels.ptx`)
#         Grid: (84, 1, 1), Block: (256, 1, 1), smem=21760  (5 * 4352 bytes!)
#         Args (6): (h_norm_m5, l{i}.in_proj.qw, l{i}.in_proj.sc, l{i}.in_proj.zr, bcx_m5, N=6144)
#       - 1-Launch M=5 Sequential ShortConv L=7 + conv_history[c][0..4] snapshot:
#         Kernel: `lfm3_shortconv_l7_interleaved_m5_kernel` (`lfm3_m5_verify.ptx`)
#         Grid: (8, 1, 1), Block: (256, 1, 1), smem=0
#         Args (7): (bcx_m5, conv_state[c], l{i}.conv_weight, conv_hist[c], h_norm_m5, M=5, D=2048)
#       - 1-Read M=5 Conv out_proj (2048 x 2048):
#         Kernel: `int4_gemv_m5_lop3_k2048_kernel` (`lfm3_megakernels.ptx`)
#         Grid: (84, 1, 1), Block: (256, 1, 1), smem=21760
#         Args (6): (h_norm_m5, l{i}.out_proj.qw, l{i}.out_proj.sc, l{i}.out_proj.zr, op_out_m5, N=2048)
#
#   2b. IF Attention Layer (11 layers: full={2,6,10,14,18,22}, sliding={4,8,12,16,20}):
#       - 1-Read M=5 QKVG (3088 x 2048):
#         Kernel: `int4_gemv_m5_lop3_k2048_kernel` (`lfm3_megakernels.ptx`)
#         Grid: (84, 1, 1), Block: (256, 1, 1), smem=21760
#         Args (6): (h_norm_m5, l{i}.qkvg.qw, l{i}.qkvg.sc, l{i}.qkvg.zr, qkvg_m5, N=3088)
#       - Batched M=5 QK-Norm + Partial-RoPE + INT8 KV Write (`lfm3_megakernels.ptx`):
#         Kernel: `fused_qk_norm_partial_rope_kv_write_int8_kernel`
#         Grid: (5, 20, 1)  [B=5, n_q+n_kv=16+4=20], Block: (64, 1, 1) [head_dim/2], smem=0
#         Args (16): (qkvg_m5, l{i}.q_norm, l{i}.k_norm, cos_m5, sin_m5, k_cache_i8, v_cache_i8,
#                     k_scales, v_scales, slots_m5, q_rot_m5, gate_m5, 16, 4, 128, eps=1e-5f)
#       - Batched M=5 Paged GQA Decode + Output Gate (`lfm3_megakernels.ptx`):
#         Kernel: `fused_paged_gqa_decode_gated_int8_d128_kernel`
#         Grid: (16, 5, 1)  [n_q=16, B=5], Block: (256, 1, 1), smem=0
#         Args (14): (q_rot_m5, gate_m5, k_cache_i8, v_cache_i8, k_scales, v_scales,
#                     bt_m5, v_seq_lens, gate_m5, h_norm_m5, 16, 4, max_blocks, block_size=16,
#                     sliding_window)  [NOTE: 0 for full_attention, 256 for sliding_attention!]
#         WAIT — exact 14-arg order from kernels.py line 6814:
#         (q_rot_m5, k_cache_i8, v_cache_i8, k_scales, v_scales, bt_m5, v_seq_lens,
#          gate_m5, h_norm_m5, 16, 4, max_blocks, 16, sliding_window)
#       - 1-Read M=5 Attn o_proj (2048 x 2048):
#         Kernel: `int4_gemv_m5_lop3_k2048_kernel` (`lfm3_megakernels.ptx`)
#         Grid: (84, 1, 1), Block: (256, 1, 1), smem=21760
#         Args (6): (h_norm_m5, l{i}.o_proj.qw, l{i}.o_proj.sc, l{i}.o_proj.zr, op_out_m5, N=2048)
#
#   3. Post-Operator Sandwich RMSNorm + Residual (`lfm3_megakernels.ptx`):
#      Kernel: `sandwich_norm_residual_bf16_vec8_kernel`
#      Grid: (5, 1, 1), Block: (256, 1, 1), smem=0
#      Args (6): (op_out_m5, l{i}.post_operator_norm, h_m5, h_m5, D=2048, eps=1e-5f)
#
#   4. Exact v8 BitPlane-LOP3 MLP for t = 0..4 (0 MB extra weights, 0-ULP EXACT=True vs v8 B=1!):
#      For t = 0..4 (row pointer `h_t = h_m5 + t * 2048 * 2`):
#        Run the exact same 3 v8 kernels already wired in `lfm3.rs` on `h_t`:
#        (cascaded_w1_hi_scout_2bit_lop3_kernel -> fused_w1_lo_refine_w3_w4a16_kernel ->
#         ktransposed_sparse_w2_stage1_kernel -> ktransposed_sparse_w2_sandwich_epilogue_kernel
#         with self_reset_count=1, next_norm_w=0, out_h=h_t)
#
# 5. Final RMSNorm (`lfm3_megakernels.ptx`):
#    Kernel: `rmsnorm_bf16_vec8_kernel`
#    Grid: (5, 1, 1), Block: (256, 1, 1), smem=0
#    Args (5): (h_m5, embedding_norm, h_norm_m5, D=2048, eps=1e-5f)
#
# 6. Batched M=5 C2F-128 LM Head (`lfm3_megakernels.ptx`):
#    - Stage 0 (5x `c2f_proj_128_b1_kernel` for t=0..4, grid=(16,), block=(128,)):
#      Args (5): (h_norm_m5 + t*2048*2, c2f.v_proj, c2f_q_m5 + t*128*2, q_partial, done_cnt)
#    - Stage 1 (`coarse_lm_head_r128_top2_kernel`, grid=(256, 5, 1), block=(256, 1, 1)):
#      Args (7): (c2f_q_m5, c2f.u_qweight, c2f.u_scales, c2f.u_zeros, c2f_cand_ids, c2f.perm_ids, V=128000)
#    - Stage 2 (`fine_lm_head_768_kernel`, grid=(192, 5, 1), block=(128, 1, 1)):
#      Args (6): (h_norm_m5, c2f_cand_ids, c2f.full_qweight, c2f.full_scales, c2f.full_zeros, c2f_cand_sc)
#    - Stage 3 (`argmax_768_cand_kernel`, grid=(5, 1, 1), block=(256, 1, 1)):
#      Args (3): (c2f_cand_sc, c2f_cand_ids, v_next_toks)
#
# ============================================================================
# O(1) ROLLBACK ON PARTIAL ACCEPTANCE (n_accept in 0..4, bonus_tok = preds[n_accept]):
#   - Target KV length rolls back to `base_len + n_accept + 1`
#   - For c = 0..12: cuMemcpyDtoDAsync(conv_state[c], conv_hist[c] + n_accept * 2048 * 7 * 2, 28672)
# ============================================================================
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only (0 VRAM) LFM3 M=5 PTX, manifest & prompts exporter")
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    ap.add_argument("--model-path", type=str, default=MODEL_ID)
    args = ap.parse_args()

    bin_dir: Path = args.bin_dir
    bin_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile M=5 helper PTX via CPU NVRTC (0 VRAM!)
    full_src = cuda_runtime.BF16_PREAMBLE + "\n" + _M5_HELPER_CUDA
    ptx_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(
        full_src, name="lfm3_m5_verify.cu", options=cuda_runtime.DEFAULT_NVRTC_OPTIONS
    )
    ptx_path = bin_dir / "lfm3_m5_verify.ptx"
    ptx_path.write_bytes(ptx_bytes)
    print(f"[export_rust_lfm3_m5] Compiled CPU-NVRTC PTX -> {ptx_path} ({len(ptx_bytes):,} bytes)")

    # 2. Write m5_manifest.txt
    manifest_path = bin_dir / "m5_manifest.txt"
    manifest_path.write_text(M5_MANIFEST_TEXT.strip() + "\n", encoding="utf-8")
    print(f"[export_rust_lfm3_m5] Wrote M=5 blueprint -> {manifest_path}")

    # 3. Tokenize the exact 4 prompts into suffix_prompts.txt
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    lines = ["# Format: <prompt_name> <num_tokens> <comma_separated_token_ids>"]
    for name, text in PROMPTS:
        ids = tokenizer.encode(text, add_special_tokens=True)
        lines.append(f"{name} {len(ids)} {','.join(str(i) for i in ids)}")
        print(f"[export_rust_lfm3_m5] Tokenized {name}: {len(ids)} tokens")

    prompts_path = bin_dir / "suffix_prompts.txt"
    prompts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[export_rust_lfm3_m5] Wrote prompts -> {prompts_path}")
    print("EXPORT_RUST_LFM3_M5_OK")


if __name__ == "__main__":
    main()
