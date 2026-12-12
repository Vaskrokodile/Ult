"""Track 4 (Nanbeige4.3-3B): Asymmetric Group-32 Q4_1 Quantizer & Offline Checkpoint Builder.

Packing layout (matches `nanbeige_kernels.py` Q4_1 __dp4a kernel bit-for-bit):
  - Group size = 32 along K (K % 32 == 0)
  - For each group:
      mn = w.min(dim=-1).values
      mx = w.max(dim=-1).values
      sc = where(mx > mn, ((mx - mn) / 15.0).clamp(min=1e-8), 0.0)
      q  = round((w - mn) / sc).clamp(0, 15).to(uint8)
  - 2 nibbles per byte (even/odd interleaved):
      w_q4 = q[..., 0::2] | (q[..., 1::2] << 4)   # uint8  [N, K // 2]
      w_sc = sc.to(float16)                        # fp16   [N, K // 32]
      w_mn = mn.to(float16)                        # fp16   [N, K // 32]
  - Exact dequantization:
      w_hat = q * w_sc + w_mn
  - Exact Q8_1 __dp4a dot product:
      dot(w_hat, x_hat) = (w_sc * d_x) * dp4a(q, q_x) + w_mn * s_x

CLI:
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\nanbeige_engine\\quant_nanbeige.py --test
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\nanbeige_engine\\quant_nanbeige.py --build
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

DEFAULT_MODEL_DIR = r"E:\models\Nanbeige4.3-3B"
DEFAULT_OUT_PATH = r"E:\models\Nanbeige4.3-3B\nanbeige_q4_1.pt"


@torch.no_grad()
def quantize_q4_1(
    w_f32_or_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D `[N, K]` tensor into Asymmetric Group-32 Q4_1 `(w_q4, w_sc, w_mn)`.

    Returns:
      - `w_q4`: uint8   `[N, K // 2]`  (`q[..., 0::2] | (q[..., 1::2] << 4)`)
      - `w_sc`: float16 `[N, K // 32]`
      - `w_mn`: float16 `[N, K // 32]`
    """
    if w_f32_or_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w_f32_or_bf16.shape)}")
    N, K = int(w_f32_or_bf16.shape[0]), int(w_f32_or_bf16.shape[1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")

    w = w_f32_or_bf16.detach().float().reshape(N, K // 32, 32)
    mn = w.amin(dim=-1)  # [N, K // 32]
    mx = w.amax(dim=-1)  # [N, K // 32]
    diff = mx - mn
    sc = torch.where(diff > 0.0, (diff / 15.0).clamp(min=1e-8), torch.zeros_like(diff))

    # Quantize using FP16-rounded sc and mn so dequant matches kernel storage exactly
    w_sc = sc.to(torch.float16)
    w_mn = mn.to(torch.float16)
    sc_f32 = w_sc.float().unsqueeze(-1)
    mn_f32 = w_mn.float().unsqueeze(-1)
    inv_sc = torch.where(sc_f32 > 0.0, 1.0 / sc_f32, torch.zeros_like(sc_f32))

    q = torch.round((w - mn_f32) * inv_sc).clamp(0.0, 15.0).to(torch.uint8)
    w_q4 = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(N, K // 2).contiguous()
    return w_q4, w_sc.contiguous(), w_mn.contiguous()


@torch.no_grad()
def dequantize_q4_1(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference dequantizer for Asymmetric Group-32 Q4_1: `w_hat = q * w_sc + w_mn`."""
    N, half_K = int(w_q4.shape[0]), int(w_q4.shape[1])
    K = half_K * 2
    n_groups = K // 32

    q_u8 = w_q4.reshape(N, n_groups, 16)
    q_even = (q_u8 & 0x0F).float()
    q_odd = (q_u8 >> 4).float()
    q = torch.empty((N, n_groups, 32), device=w_q4.device, dtype=torch.float32)
    q[..., 0::2] = q_even
    q[..., 1::2] = q_odd

    w_hat = q * w_sc.float().unsqueeze(-1) + w_mn.float().unsqueeze(-1)
    return w_hat.reshape(N, K).to(dtype=out_dtype)


@torch.no_grad()
def quantize_q4_1_chunked(
    w_cpu: torch.Tensor,
    device: torch.device,
    chunk_rows: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Stream-quantize a large CPU 2D tensor on GPU in chunks (peak VRAM < 300 MB).

    Returns CPU `(w_q4, w_sc, w_mn, cos_sim)`.
    """
    N, K = int(w_cpu.shape[0]), int(w_cpu.shape[1])
    w_q4_cpu = torch.empty((N, K // 2), dtype=torch.uint8)
    w_sc_cpu = torch.empty((N, K // 32), dtype=torch.float16)
    w_mn_cpu = torch.empty((N, K // 32), dtype=torch.float16)

    dot_acc = 0.0
    norm_ref_acc = 0.0
    norm_hat_acc = 0.0

    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        w_chunk = w_cpu[r0:r1].to(device=device, dtype=torch.float32, non_blocking=True)
        q4_c, sc_c, mn_c = quantize_q4_1(w_chunk)
        w_hat = dequantize_q4_1(q4_c, sc_c, mn_c, out_dtype=torch.float32)

        dot_acc += float((w_chunk * w_hat).sum().item())
        norm_ref_acc += float((w_chunk * w_chunk).sum().item())
        norm_hat_acc += float((w_hat * w_hat).sum().item())

        w_q4_cpu[r0:r1].copy_(q4_c.cpu())
        w_sc_cpu[r0:r1].copy_(sc_c.cpu())
        w_mn_cpu[r0:r1].copy_(mn_c.cpu())
        del w_chunk, q4_c, sc_c, mn_c, w_hat

    cos = dot_acc / max((norm_ref_acc * norm_hat_acc) ** 0.5, 1e-12)
    return w_q4_cpu, w_sc_cpu, w_mn_cpu, cos


class _SafetensorsReader:
    """Lightweight multi-shard safetensors reader with lazy shard opening."""

    def __init__(self, model_dir: str) -> None:
        from safetensors import safe_open

        self.model_dir = model_dir
        self._handles: Dict[str, object] = {}
        self.tensor_to_shard: Dict[str, str] = {}

        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            for k, fname in idx["weight_map"].items():
                self.tensor_to_shard[k] = os.path.join(model_dir, fname)
        else:
            shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
            for sp in shards:
                with safe_open(sp, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.tensor_to_shard[k] = sp

    def get_tensor(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        shard_path = self.tensor_to_shard[name]
        if shard_path not in self._handles:
            self._handles[shard_path] = safe_open(shard_path, framework="pt", device="cpu")
        return self._handles[shard_path].get_tensor(name)

    def close(self) -> None:
        self._handles.clear()


@torch.no_grad()
def build_q4_1_checkpoint(
    model_dir: str = DEFAULT_MODEL_DIR,
    out_path: str = DEFAULT_OUT_PATH,
    num_layers: int = 22,
    keep_embed_bf16: bool = False,
) -> Dict[str, object]:
    """Stream Nanbeige4.3-3B safetensors and build a compact Asymmetric Group-32 Q4_1 checkpoint."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = _SafetensorsReader(model_dir)

    cfg_path = os.path.join(model_dir, "config.json")
    cfg = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        num_layers = int(cfg.get("num_hidden_layers", num_layers))

    print(f"[Q4_1 Build] Streaming {model_dir} ({num_layers} layers) on {dev}...", flush=True)

    layers_out: List[Dict[str, torch.Tensor]] = []
    min_cos = 1.0
    total_q4_bytes = 0

    for i in range(num_layers):
        prefix = f"model.layers.{i}"
        in_norm = reader.get_tensor(f"{prefix}.input_layernorm.weight").to(torch.bfloat16).contiguous()
        post_norm = reader.get_tensor(f"{prefix}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous()

        # Concatenate Q, K, V -> single [8192, 3072] QKV matrix for 1-launch QKV GEMV!
        wq = reader.get_tensor(f"{prefix}.self_attn.q_proj.weight")
        wk = reader.get_tensor(f"{prefix}.self_attn.k_proj.weight")
        wv = reader.get_tensor(f"{prefix}.self_attn.v_proj.weight")
        wqkv = torch.cat([wq, wk, wv], dim=0)
        del wq, wk, wv

        layer_dict: Dict[str, torch.Tensor] = {
            "input_layernorm": in_norm,
            "post_attention_layernorm": post_norm,
        }

        specs = [
            ("qkv_proj", wqkv),
            ("o_proj", reader.get_tensor(f"{prefix}.self_attn.o_proj.weight")),
            ("gate_proj", reader.get_tensor(f"{prefix}.mlp.gate_proj.weight")),
            ("up_proj", reader.get_tensor(f"{prefix}.mlp.up_proj.weight")),
            ("down_proj", reader.get_tensor(f"{prefix}.mlp.down_proj.weight")),
        ]
        layer_cos = []
        for name, w_cpu in specs:
            q4, sc, mn, cos = quantize_q4_1_chunked(w_cpu, dev, chunk_rows=8192)
            layer_dict[f"{name}.q4"] = q4
            layer_dict[f"{name}.sc"] = sc
            layer_dict[f"{name}.mn"] = mn
            total_q4_bytes += q4.nbytes + sc.nbytes + mn.nbytes
            min_cos = min(min_cos, cos)
            layer_cos.append(f"{name}={cos:.5f}")
            del w_cpu

        total_q4_bytes += in_norm.nbytes + post_norm.nbytes
        layers_out.append(layer_dict)
        print(f"  Layer {i:2d}/{num_layers - 1}: " + " | ".join(layer_cos), flush=True)

    # Final norm
    final_norm = reader.get_tensor("model.norm.weight").to(torch.bfloat16).contiguous()
    total_q4_bytes += final_norm.nbytes

    # LM Head [166144, 3072]
    w_lm = reader.get_tensor("lm_head.weight")
    lm_q4, lm_sc, lm_mn, lm_cos = quantize_q4_1_chunked(w_lm, dev, chunk_rows=16384)
    lm_bytes = lm_q4.nbytes + lm_sc.nbytes + lm_mn.nbytes
    min_cos = min(min_cos, lm_cos)
    print(f"  lm_head.weight {tuple(w_lm.shape)}: cos={lm_cos:.5f} | {lm_bytes / (1024**2):.1f} MiB", flush=True)
    del w_lm

    # Embed tokens [166144, 3072] -> Q4_1 (~319 MB VRAM for autonomous U=16 CUDAGraph!)
    w_emb = reader.get_tensor("model.embed_tokens.weight")
    emb_q4, emb_sc, emb_mn, emb_cos = quantize_q4_1_chunked(w_emb, dev, chunk_rows=16384)
    emb_bytes = emb_q4.nbytes + emb_sc.nbytes + emb_mn.nbytes
    min_cos = min(min_cos, emb_cos)
    print(f"  embed_tokens   {tuple(w_emb.shape)}: cos={emb_cos:.5f} | {emb_bytes / (1024**2):.1f} MiB", flush=True)

    payload: Dict[str, object] = {
        "format": "nanbeige_q4_1_g32_v1",
        "config": cfg,
        "num_layers": num_layers,
        "layers": layers_out,
        "norm": final_norm,
        "lm_head": {"q4": lm_q4, "sc": lm_sc, "mn": lm_mn},
        "embed_tokens_q4": {"q4": emb_q4, "sc": emb_sc, "mn": emb_mn},
    }
    if keep_embed_bf16:
        payload["embed_tokens_bf16"] = w_emb.to(torch.bfloat16).contiguous()
    del w_emb
    reader.close()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(payload, out_path)
    dt = time.perf_counter() - t0

    layers_gb = total_q4_bytes / (1024 ** 3)
    all_gb = (total_q4_bytes + lm_bytes + emb_bytes) / (1024 ** 3)
    no_emb_gb = (total_q4_bytes + lm_bytes) / (1024 ** 3)
    print(
        f"[Q4_1 Build] Saved {out_path} in {dt:.1f}s | min_cos={min_cos:.5f} | "
        f"22L={layers_gb:.3f} GiB | 22L+lm_head={no_emb_gb:.3f} GiB | All(+Q4_1 emb)={all_gb:.3f} GiB",
        flush=True,
    )
    assert min_cos >= 0.994, f"Unexpectedly low quantization cosine: {min_cos:.5f}"
    return payload


@torch.no_grad()
def run_self_test() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Nanbeige4.3-3B Q4_1 Quantizer Self-Test (device={dev}) ===")
    torch.manual_seed(2026)

    # 1. Exact integer round-trip check (groups spanning 0..15 -> sc=1.0, mn=0.0 -> max_abs == 0.0)
    q_int = torch.randint(0, 16, (64, 256), device=dev, dtype=torch.float32)
    q_int[:, 0::32] = 0.0
    q_int[:, 1::32] = 15.0
    q4, sc, mn = quantize_q4_1(q_int)
    rec = dequantize_q4_1(q4, sc, mn, out_dtype=torch.float32)
    max_abs_int = float((rec - q_int).abs().max().item())
    print(f"  [1] Integer [0..15] round-trip max_abs = {max_abs_int:.2e}")
    assert max_abs_int == 0.0, f"Integer round-trip failed: {max_abs_int}"

    # 2. Verify exact even/odd nibble packing layout
    q_test = torch.arange(32, device=dev, dtype=torch.float32).remainder(16).unsqueeze(0)  # [1, 32]
    q4_t, sc_t, mn_t = quantize_q4_1(q_test)
    lo_nib = q4_t[0] & 0x0F
    hi_nib = q4_t[0] >> 4
    assert torch.equal(lo_nib.float(), q_test[0, 0::2]), "Even nibble packing mismatch!"
    assert torch.equal(hi_nib.float(), q_test[0, 1::2]), "Odd nibble packing mismatch!"
    print("  [2] Even/odd nibble packing (q[0::2] lo | q[1::2] hi): EXACT PASS")

    # 3. Exact Nanbeige4.3-3B matrix shapes + matmul equivalence
    shapes = [
        ("qkv_proj", (8192, 3072)),
        ("o_proj", (3072, 6144)),
        ("gate_proj", (10752, 3072)),
        ("down_proj", (3072, 10752)),
    ]
    total_layer_bytes = 0
    for name, (N, K) in shapes:
        w = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.04
        x = torch.randn((K,), device=dev, dtype=torch.bfloat16)
        q4, sc, mn = quantize_q4_1(w)
        w_hat = dequantize_q4_1(q4, sc, mn, out_dtype=torch.float32)
        y_ref = w.float() @ x.float()
        y_hat = w_hat @ x.float()
        w_cos = float(F.cosine_similarity(w.float().flatten(), w_hat.flatten(), dim=0).item())
        y_cos = float(F.cosine_similarity(y_ref, y_hat, dim=0).item())
        nbytes = q4.nbytes + sc.nbytes + mn.nbytes
        if name == "gate_proj":
            total_layer_bytes += 2 * nbytes  # gate + up
        else:
            total_layer_bytes += nbytes
        print(f"  [3] {name:10s} {str((N, K)):14s} | w_cos={w_cos:.6f} | y_cos={y_cos:.6f} | {nbytes / (1024**2):6.2f} MiB")
        assert w_cos >= 0.995 and y_cos >= 0.995

    # 4. Chunked quantization check (simulating lm_head / embed_tokens)
    w_big_cpu = torch.randn((32768, 3072), dtype=torch.bfloat16) * 0.03
    q4_c, sc_c, mn_c, cos_c = quantize_q4_1_chunked(w_big_cpu, dev, chunk_rows=8192)
    print(f"  [4] Chunked quantize (32768, 3072): cos={cos_c:.6f} | {(q4_c.nbytes + sc_c.nbytes + mn_c.nbytes) / (1024**2):.2f} MiB")
    assert cos_c >= 0.995

    # Projected full Nanbeige4.3-3B Q4_1 VRAM footprint
    lm_bytes = 166144 * (3072 // 2 + 2 * (3072 // 32) * 2)
    layers_22_gb = (22 * total_layer_bytes) / (1024 ** 3)
    with_lm_gb = (22 * total_layer_bytes + lm_bytes) / (1024 ** 3)
    with_emb_gb = (22 * total_layer_bytes + 2 * lm_bytes) / (1024 ** 3)
    print(
        f"  [5] Projected Nanbeige4.3-3B Q4_1 footprint: "
        f"22L={layers_22_gb:.3f} GiB | +lm_head={with_lm_gb:.3f} GiB | +Q4_1 emb={with_emb_gb:.3f} GiB"
    )
    print("[PASS] quant_nanbeige.py self-test passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B Asymmetric Group-32 Q4_1 Quantizer")
    parser.add_argument("--test", action="store_true", help="Run synthetic self-test")
    parser.add_argument("--build", action="store_true", help="Build Q4_1 checkpoint from safetensors")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-path", default=DEFAULT_OUT_PATH)
    parser.add_argument("--keep-embed-bf16", action="store_true")
    args = parser.parse_args()

    if not args.test and not args.build:
        args.test = True
    if args.test:
        run_self_test()
    if args.build:
        build_q4_1_checkpoint(
            model_dir=args.model_dir,
            out_path=args.out_path,
            keep_embed_bf16=args.keep_embed_bf16,
        )


if __name__ == "__main__":
    main()
