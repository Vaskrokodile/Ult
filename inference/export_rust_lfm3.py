"""Export quantized LiquidAI/LFM3-1.7B (`alien_v8_bitplane_lop3`) weights, compiled PTX,
and post-prefill 128-token reference state for Pure Native Rust (`rust_polyinfer.exe`).

Writes all heavy binary artifacts to `E:\\models\\lfm3_rust_bin\\` (NEVER into git or C:):
  - lfm3_megakernels.ptx   : Exact compiled sm_86 PTX module
  - weights.bin            : Single 256-byte-aligned raw binary blob of all quantized weights
  - manifest.txt           : Simple line-based config + tensor byte-offset/size manifest
  - ref_state.bin          : Post-prefill B=1 KV cache + conv_states snapshot
  - ref_manifest.txt       : Post-prefill metadata + exact 128-token Python reference IDs
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"E:\hf_cache\hub"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch

import cuda_runtime
import kernels
from engine import PolyInferEngine, _ConvLayerWeights

MODEL_ID = "LiquidAI/LFM3-1.7B"
REF_LOGITS_PATH = Path(r"E:\hf_cache\lfm3_ref_outputs.pt")
DEFAULT_OUT_DIR = Path(r"E:\models\lfm3_rust_bin")
ALIGN = 256


class _BinaryPacker:
    """Streams tensors into a single 256-byte-aligned binary file and records (name, offset, nbytes)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int]] = []

    def add(self, name: str, t: torch.Tensor) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        t_cpu = t.detach().contiguous().cpu()
        raw = t_cpu.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        self.fp.write(raw)
        self.entries.append((name, self.offset, nbytes))
        self.offset += nbytes

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _locate_compiled_ptx() -> Path:
    """Ensure lfm3_megakernels is compiled and return its exact cached .ptx path."""
    _ = kernels._get_module()
    full_source = cuda_runtime.BF16_PREAMBLE + "\n" + kernels._CUDA_SOURCE
    key_material = (
        f"lfm3_megakernels|{'|'.join(cuda_runtime.DEFAULT_NVRTC_OPTIONS)}|{full_source}"
    ).encode("utf-8")
    digest = hashlib.sha256(key_material).hexdigest()
    ptx_path = Path(cuda_runtime.PTX_CACHE_DIR) / f"lfm3_megakernels_{digest[:16]}.ptx"
    if not ptx_path.is_file():
        raise FileNotFoundError(f"Expected compiled PTX at {ptx_path}")
    return ptx_path


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export LFM3-1.7B for rust_polyinfer.exe")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--gate-thresh", type=float, default=0.15)
    parser.add_argument("--outer-gate-thresh", type=float, default=0.06)
    parser.add_argument("--coarse-rank", type=int, default=128)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export_rust_lfm3] Loading PolyInferEngine(mode='alien_v8_bitplane_lop3')...")
    engine = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v8_bitplane_lop3",
        max_batch=1,
        max_seq_len=args.max_seq_len,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        cascaded_gate_thresh=args.gate_thresh,
        outer_gate_thresh=args.outer_gate_thresh,
        coarse_lm_rank=args.coarse_rank,
    )

    # 1. Copy exact compiled PTX (+ optional 1-pass zero-fence bitplane PTX)
    ptx_src = _locate_compiled_ptx()
    ptx_dst = out_dir / "lfm3_megakernels.ptx"
    shutil.copy2(ptx_src, ptx_dst)
    print(f"[export_rust_lfm3] Copied PTX: {ptx_src.name} -> {ptx_dst} ({ptx_dst.stat().st_size:,} bytes)")

    bp1_cands = sorted(
        Path(cuda_runtime.PTX_CACHE_DIR).glob("lfm3_bitplane_1pass_v1_*.ptx"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if bp1_cands:
        bp1_dst = out_dir / "lfm3_bitplane_1pass.ptx"
        shutil.copy2(bp1_cands[0], bp1_dst)
        print(f"[export_rust_lfm3] Copied 1-Pass BitPlane PTX: {bp1_cands[0].name} -> {bp1_dst} ({bp1_dst.stat().st_size:,} bytes)")

    amp_cands = sorted(
        Path(cuda_runtime.PTX_CACHE_DIR).glob("lfm3_ampere_conv_attn_v1_*.ptx"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if amp_cands:
        amp_dst = out_dir / "lfm3_ampere_conv_attn.ptx"
        shutil.copy2(amp_cands[0], amp_dst)
        print(f"[export_rust_lfm3] Copied Ampere cp.async PTX: {amp_cands[0].name} -> {amp_dst} ({amp_dst.stat().st_size:,} bytes)")

    # 2. Export all weights into 256-byte-aligned weights.bin
    cfg = engine.config
    packer = _BinaryPacker(out_dir / "weights.bin")
    packer.add("embed_tokens", engine.embed_tokens)
    packer.add("embedding_norm", engine.embedding_norm)
    packer.add("full_cos", engine.full_cos)
    packer.add("full_sin", engine.full_sin)
    packer.add("sliding_cos", engine.sliding_cos)
    packer.add("sliding_sin", engine.sliding_sin)

    assert engine.c2f_lm_head is not None, "Expected c2f_lm_head in alien_v8_bitplane_lop3"
    c2f = engine.c2f_lm_head
    packer.add("c2f.v_proj", c2f.v_proj)
    packer.add("c2f.u_qweight", c2f.u_qweight)
    packer.add("c2f.u_scales", c2f.u_scales)
    packer.add("c2f.u_zeros", c2f.u_zeros)
    packer.add("c2f.full_qweight", c2f.full_qweight)
    packer.add("c2f.full_scales", c2f.full_scales)
    packer.add("c2f.full_zeros", c2f.full_zeros)
    if c2f.perm_ids is not None:
        packer.add("c2f.perm_ids", c2f.perm_ids)

    for i, layer in enumerate(engine.layers):
        pfx = f"l{i}"
        packer.add(f"{pfx}.operator_norm", layer.operator_norm)
        packer.add(f"{pfx}.post_operator_norm", layer.post_operator_norm)
        packer.add(f"{pfx}.ffn_norm", layer.ffn_norm)
        packer.add(f"{pfx}.post_ffn_norm", layer.post_ffn_norm)

        if isinstance(layer, _ConvLayerWeights):
            packer.add(f"{pfx}.conv_weight", layer.conv_weight)
            packer.add(f"{pfx}.in_proj.qw", layer.in_proj.qweight)
            packer.add(f"{pfx}.in_proj.sc", layer.in_proj.scales)
            packer.add(f"{pfx}.in_proj.zr", layer.in_proj.zeros)
            packer.add(f"{pfx}.out_proj.qw", layer.out_proj.qweight)
            packer.add(f"{pfx}.out_proj.sc", layer.out_proj.scales)
            packer.add(f"{pfx}.out_proj.zr", layer.out_proj.zeros)
        else:
            packer.add(f"{pfx}.q_norm", layer.q_norm)
            packer.add(f"{pfx}.k_norm", layer.k_norm)
            packer.add(f"{pfx}.qkvg.qw", layer.qkvg.qweight)
            packer.add(f"{pfx}.qkvg.sc", layer.qkvg.scales)
            packer.add(f"{pfx}.qkvg.zr", layer.qkvg.zeros)
            packer.add(f"{pfx}.o_proj.qw", layer.o_proj.qweight)
            packer.add(f"{pfx}.o_proj.sc", layer.o_proj.scales)
            packer.add(f"{pfx}.o_proj.zr", layer.o_proj.zeros)

        bp = layer.bitplane_lop3_mlp
        assert bp is not None, f"Layer {i} missing bitplane_lop3_mlp"
        packer.add(f"{pfx}.bp.w1_hi", bp.w1_hi)
        packer.add(f"{pfx}.bp.w1_lo", bp.w1_lo)
        packer.add(f"{pfx}.bp.w1_sc", bp.w1_sc)
        packer.add(f"{pfx}.bp.w1_zr", bp.w1_zr)
        packer.add(f"{pfx}.bp.w3_qw", bp.w3_qw)
        packer.add(f"{pfx}.bp.w3_sc", bp.w3_sc)
        packer.add(f"{pfx}.bp.w3_zr", bp.w3_zr)
        packer.add(f"{pfx}.bp.w2_t_qw", bp.w2_t_qw)
        packer.add(f"{pfx}.bp.w2_t_sc", bp.w2_t_sc)
        packer.add(f"{pfx}.bp.w2_t_zr", bp.w2_t_zr)

    total_w_bytes = packer.close()
    manifest_lines = [
        f"vocab_size={cfg.vocab_size}",
        f"hidden_size={cfg.hidden_size}",
        f"intermediate_size={cfg.intermediate_size}",
        f"num_q_heads={cfg.num_attention_heads}",
        f"num_kv_heads={cfg.num_key_value_heads}",
        f"head_dim={cfg.head_dim}",
        f"conv_l_cache={cfg.conv_L_cache}",
        f"sliding_window={cfg.sliding_window}",
        f"block_size={engine.cache.block_size}",
        f"max_seq_len={args.max_seq_len}",
        f"norm_eps={cfg.norm_eps}",
        f"cascaded_gate_thresh={args.gate_thresh}",
        f"outer_gate_thresh={args.outer_gate_thresh}",
        f"use_poly_swiglu={int(bool(engine.use_poly_swiglu))}",
        f"layer_types={','.join(cfg.layer_types)}",
    ]
    for name, off, nbytes in packer.entries:
        manifest_lines.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(
        f"[export_rust_lfm3] Wrote weights.bin ({total_w_bytes / (1024**2):.1f} MB, {len(packer.entries)} tensors)"
    )

    # 3. Generate 128-token Python reference output + snapshot post-prefill KV/conv state
    dev = engine.device
    if REF_LOGITS_PATH.exists():
        ref = torch.load(str(REF_LOGITS_PATH), map_location="cpu", weights_only=False)
        input_ids = ref["input_ids"].unsqueeze(0).to(dev, dtype=torch.long)
    else:
        input_ids = torch.tensor(
            [[124894] + [1000 + i * 17 for i in range(13)]], device=dev, dtype=torch.long
        )
    prompt_len = int(input_ids.shape[1])

    # Run Python U=16 CUDAGraph decode to record exact reference tokens
    gen_out, stats = engine.generate_batch(
        input_ids,
        max_new_tokens=args.decode_tokens,
        use_cuda_graph=True,
        ignore_eos=True,
        unroll_b1=16,
    )
    ref_tokens = gen_out[0, prompt_len : prompt_len + args.decode_tokens].cpu().tolist()
    print(
        f"[export_rust_lfm3] Python reference decode: {stats['decode_tok_s']:.1f} tok/s "
        f"(TPOT={stats['tpot_ms']:.3f} ms, prompt_len={prompt_len}, ref_tokens={len(ref_tokens)})"
    )

    # Now re-run prefill + preallocate_decode_blocks to snapshot exact post-prefill state
    engine.cache.reset_all(clear_prefix_cache=True)
    logits = engine.prefill_batch(input_ids, slots=[0])
    first_tok = int(logits.argmax(dim=-1).item())
    assert first_tok == ref_tokens[0], f"first_tok mismatch: {first_tok} != {ref_tokens[0]}"
    engine.cache.preallocate_decode_blocks(0, args.decode_tokens - 1)
    torch.cuda.synchronize(dev)

    bs = engine.cache.block_size
    max_blocks = (args.max_seq_len + bs - 1) // bs
    num_full_export = min(engine.cache.num_full_blocks, max_blocks + 2)
    num_slid_export = min(engine.cache.num_sliding_blocks, (cfg.sliding_window // bs) + 3)

    full_bt = engine.cache.full_block_tables[0, :max_blocks].cpu().tolist()
    slid_bt = engine.cache.sliding_block_tables[0, :max_blocks].cpu().tolist()
    assert max(full_bt) < num_full_export, f"full_bt max {max(full_bt)} >= {num_full_export}"
    assert max(slid_bt) < num_slid_export, f"slid_bt max {max(slid_bt)} >= {num_slid_export}"

    ref_packer = _BinaryPacker(out_dir / "ref_state.bin")
    for c, cs in enumerate(engine.cache.conv_states):
        ref_packer.add(f"conv_state.{c}", cs[:1])
    for f in range(len(engine.cache.full_k_cache_i8)):
        ref_packer.add(f"full_k_i8.{f}", engine.cache.full_k_cache_i8[f][:num_full_export])
        ref_packer.add(f"full_v_i8.{f}", engine.cache.full_v_cache_i8[f][:num_full_export])
        ref_packer.add(f"full_k_sc.{f}", engine.cache.full_k_scales[f][:num_full_export])
        ref_packer.add(f"full_v_sc.{f}", engine.cache.full_v_scales[f][:num_full_export])
    for s_idx in range(len(engine.cache.sliding_k_cache_i8)):
        ref_packer.add(f"sliding_k_i8.{s_idx}", engine.cache.sliding_k_cache_i8[s_idx][:num_slid_export])
        ref_packer.add(f"sliding_v_i8.{s_idx}", engine.cache.sliding_v_cache_i8[s_idx][:num_slid_export])
        ref_packer.add(f"sliding_k_sc.{s_idx}", engine.cache.sliding_k_scales[s_idx][:num_slid_export])
        ref_packer.add(f"sliding_v_sc.{s_idx}", engine.cache.sliding_v_scales[s_idx][:num_slid_export])
    ref_bytes = ref_packer.close()

    ref_lines = [
        f"prompt_len={prompt_len}",
        f"first_tok={first_tok}",
        f"start_pos={int(engine.cache.positions[0].item())}",
        f"start_seq_len={int(engine.cache.seq_lens[0].item())}",
        f"full_slot_0={int(engine.cache.full_slot_mapping[0].item())}",
        f"sliding_slot_0={int(engine.cache.sliding_slot_mapping[0].item())}",
        f"full_block_table={','.join(str(x) for x in full_bt)}",
        f"sliding_block_table={','.join(str(x) for x in slid_bt)}",
        f"ref_tokens={','.join(str(x) for x in ref_tokens)}",
    ]
    for name, off, nbytes in ref_packer.entries:
        ref_lines.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "ref_manifest.txt").write_text("\n".join(ref_lines) + "\n", encoding="utf-8")
    print(
        f"[export_rust_lfm3] Wrote ref_state.bin ({ref_bytes / (1024**2):.2f} MB) + ref_manifest.txt"
    )
    print(f"[export_rust_lfm3] DONE! Ready for rust_polyinfer.exe --model-dir {out_dir}")


if __name__ == "__main__":
    main()
