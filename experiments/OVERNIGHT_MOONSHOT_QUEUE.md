# OVERNIGHT MOONSHOT QUEUE — RTX 3060 12 GB (`sm_86`, 28 SMs, `303.9 GB/s` peak `__dp4a`, `102 TOPS` INT8 TC, 3 MB L2)

**Scope**: 15 Concrete, Hardware-Grounded Alien Moonshots across `LFM3-1.7B`, `Qwen4-35B-A3B @ 128K`, `Nanbeige4.3-3B + DFlash2 @ 128K`, and `rust_polyinfer` (`rustc 1.95.0` + `nvcuda.dll`).  
**Ranking**: Strictly ordered `#1 → #5` per track by `(ROI × Feasibility)`.

---

## TOP 6 HIGHEST-ROI ROUND 2 TARGETS

1. **`Nanbeige4.3-3B + DFlash2` (`#1`)** — `C2F-128` `T=7` on DFlash2 Drafter + Fused Online Warp-Argmax on `M=8` Verifier → **`-1.35 to -1.60 ms/cycle` (`+18–25%` `EXACT=True` @ `128K`!)**
2. **`Nanbeige4.3-3B + DFlash2` (`#4`)** — Single-Graph Fused `Verify → GPU Accept/Commit → CtxAppend → Draft` (`U=4` cycles per CPU sync!) → **`-0.8 to -1.2 ms/cycle` (`EXACT=True` @ `128K`!)**
3. **`Qwen4-35B-A3B @ 128K` (`#2`)** — Predictive 1-Layer Router Lookahead + Async `stream_dma` Cold-Expert Prefetch → **`-1.8 to -2.6 ms/tok` (`54 → ~62–66 tok/s` pure non-spec @ `128K`, `cos = 1.0000`)**
4. **`Qwen4-35B-A3B @ 128K` (`#3`)** — Asymmetric `Q5_0` `hc_down_inject` (`362 → 234 MB`) + `+120` Promoted Hot Experts → **`-1.2 to -1.6 ms/tok` (`cos >= 0.9994`)**
5. **`LFM3-1.7B` (`#3`)** — Scaled `LFM3-EAGLE-Conv-1` (`100K`-token distillation + ShortConv + W4A16 `95 µs/draft`) → **`EXACT=True` `550–800+ tok/s` Prose & Code!**
6. **`rust_polyinfer` (`#1` Cross-Model)** — Extend pure Rust `nvcuda.dll` direct `cuGraphLaunch` (`< 8 µs` host overhead, `-380 MB` VRAM freed from PyTorch!) to `Nanbeige4.3-3B` & `Qwen4-35B-A3B`!

---

## TRACK 1: `LiquidAI/LFM3-1.7B` (`inference/` — Baseline: `370.1 tok/s` / `2.70 ms` @ `94.11%` pure `B=1`)

### LFM3 #1 [ROI: ★★★★★ | `-280 µs/tok` | `370 → ~415 tok/s` pure `B=1`]: `1-Bit Sign Scout (W1_sign)` → `3-Bit Exact Refine (W1_rem)` + Static-Dead-Neuron Prune
- Exact bitplane identity `q = 8 * b3 + q_rem` (`b3 in {0,1}`, `q_rem in {0..7}`). `W1_sign` (`1.125 bpw`) decodes in `10.2 µs` vs `20.5 µs` for 2-bit `W1_hi`. Top `~38%` pass to `W1_rem` (`+8.5 µs`) for 100% bit-exact 4-bit `g_exact`. Pair with offline pruning of `~12–15%` permanently dead neurons.
- Targets: `inference/quant_factor.py`, `inference/kernels.py`, `inference/engine.py`.

### LFM3 #2 [ROI: ★★★★★ | `-210 µs/tok` | `415 → ~455 tok/s` pure `B=1`]: `LFM3` Conv-Block Surgery (`C⊙y` K-Sparse `conv.out_proj` + Per-Layer `W3` `conv.in_proj`)
- Compact active `|z_i| > τ_conv[ℓ]` directly inside `fused_conv_inproj_shortconv_l7_w4a16` (0 extra launches) and run K-transposed sparse `conv.out_proj` (`-110 µs`) + `3.25 bpw` `W3A16` on insensitive `conv.in_proj` layers (`-100 µs`).

### LFM3 #3 [ROI: ★★★★★ | `EXACT=True` `550–850+ tok/s` Prose & Code!]: Scaled `LFM3-EAGLE-Conv-1` (100K-Token Distillation + ShortConv Layer + W4A16 `~95 µs/draft`)
- Upgrade `LFM3EagleHead` with 1 ShortConv (`L=7`) + 1 Sliding-Attn block, harvest `100K` tokens of `LFM3-1.7B` hidden states, train 3 epochs (`MSE + 0.1*KL`), quantize to W4A16 (`~95 µs/draft`), feed into `3.2 ms` BitPlane-Exact `M=5` verify!

### LFM3 #4 [ROI: ★★★★☆ | `-260 µs/tok` | `455 → ~515 tok/s` pure `B=1`]: Hardcoded 24-Layer Persistent Cooperative `LFM3-UberKernel`
- Execute all 24 layers + `C2F-128` inside ONE `cuLaunchCooperativeKernel` with L2 atomic sense-reversing barrier; activations stay 100% in 3 MB L2.

### LFM3 #5 [ROI: ★★★★☆ | `-150 µs/tok` + `-380 MB` VRAM]: `rust_polyinfer` Native `nvcuda.dll` `cuGraphLaunch` Driver for `LFM3`
- Pure Rust (`rustc 1.95.0`) direct `nvcuda.dll` FFI (`< 8 µs` host overhead, zero PyTorch context bloat).

---

## TRACK 2: `Qwen4-35B-A3B` (`qwen4_moe/` @ `128K` — Baseline: Wave 11D Gold `50.74–54.09 tok/s` @ `128K`, `<= 9.52 GiB` VRAM)

### Qwen4 #1 [ROI: ★★★★★ | `54 → ~85–95+ tok/s` @ `128K` | `EXACT=True`]: Wave 11D Gold + `K=2/3 (M=3/4)` Single-CUDAGraph Native `blk.40` MTP
- Stack verified `τ = 2.10–2.91` coalesced MTP onto Wave 11D Gold (`output.weight` offload frees `350 MB` VRAM for `blk.40` backbone + top-180 Zipfian experts under `9.45 GiB`).

### Qwen4 #2 [ROI: ★★★★★ | `-1.8 to -2.6 ms/tok` | `54 → ~62–66 tok/s` pure @ `128K`]: Predictive 1-Layer Router Lookahead + Async `stream_dma` Cold-Expert Prefetch
- Run Layer `ℓ+1`'s `2 µs` router during Layer `ℓ`'s GDN/QSA (`150–350 µs`) and issue `cuMemcpyHtoDAsync` on `stream_dma` into a `20 MB` GPU ring staging buffer (`~85 µs` PCIe, 100% hidden behind compute!).

### Qwen4 #3 [ROI: ★★★★☆ | `-1.2 to -1.6 ms/tok` | `cos >= 0.9994`]: Asymmetric `Q5_0` `hc_down_inject` (`362 → 234 MB`) + `+120` Promoted Hot Experts
- Replace `80×` `Q8_0` `hc_down_inject` with Asymmetric `Q5_0`, reinvesting `128 MB` freed VRAM into `+120` Zipfian hot experts.

### Qwen4 #4 [ROI: ★★★★☆ | `-0.9 to -1.3 ms/tok` | `cos = 1.0000`]: `U = 4` Unrolled GPU-Feedback CUDAGraph + `kpool=16 → kpool=4` 2-Level QSA Indexer
- Unroll `U=4` decode steps in one CUDAGraph (`-0.7 ms/tok` WDDM overhead) + 2-level `kpool=16 → kpool=4` QSA indexer.

### Qwen4 #5 [ROI: ★★★★☆ | `-0.8 to -1.1 ms/tok` | `cos = 0.9999`]: Exact-Zero Sparse MoE `down_proj` (`|act| < 1e-3`) + `cp.async` `IQ2_S` Superblock Pipeline
- Skip dead `|SiLU(g)*u| < 1e-3` channels (`~15–20%`) inside expert `down_proj` + overlap next expert's `uint4` superblock prefetch via `cp.async`.

---

## TRACK 3: `Nanbeige4.3-3B` + `DFlash2` (`nanbeige_engine/` @ `128K` — Baseline: `136.24 tok/s` Direct Code / `98.89 tok/s` Chat-Code / `67.60 tok/s` Non-Spec @ `128K`)

### Nanbeige #1 [ROI: ★★★★★ | `-1.35 to -1.60 ms/cycle` | **`+18–25%` `EXACT=True` @ `128K`!**]: `C2F-128` `T=7` on DFlash2 Drafter + Fused Online Warp-Argmax on `M=8` Verifier
- Replace DFlash2's `1.18 ms` `T=7` full-vocab LM head with `C2F-128` `T=7` (`~120 µs`, 100% lossless because verifier guarantees `EXACT=True`!) + fuse Online Warp-Argmax directly into `M=8` verifier LM head (`-0.35 ms`).

### Nanbeige #2 [ROI: ★★★★★ | `-1.10 to -1.40 ms/cycle` & `-198 MiB` VRAM]: `Q3_1` DFlash2 Drafter + Fused `GroupedConv+QKNorm+RoPE` + GPU `d_pos` Draft Graph
- Quantize DFlash2 5 layers to `Q3_1` Group-64 + fuse `embed_t8`, `rmsnorm_gconv_q8`, and `qknorm_rope_dpos_t8` (kills all 4 host `.copy_()` syncs!).

### Nanbeige #3 [ROI: ★★★★★ | `-1.5 to -2.4 ms/cycle` | `EXACT=True`]: `v6_tc` INT8 Tensor Core (`mma.m16n8k32`) + `cp.async` 2-Stage Pipeline for `M=8` Verify
- 2-stage double-buffered `cp.async.cg.shared.global` overlapping global weight prefetch with `mma.sync.m16n8k32` compute.

### Nanbeige #4 [ROI: ★★★★☆ | `-0.8 to -1.2 ms/cycle` | `EXACT=True`]: Single-Graph Fused `Verify → GPU Accept/Commit → CtxAppend → Draft` (`U=4` Cycles!)
- 1-warp GPU `dflash2_accept_commit_gpu` kernel eliminates CPU `.tolist()` round-trip between cycles, unrolling `U=4` speculative cycles per CPU sync!

### Nanbeige #5 [ROI: ★★★★☆ | `-380 MB` VRAM + `Q4_1` `128K`]: `rust_polyinfer` Native `nvcuda.dll` Runner for `NanbeigeDFlash2` + Loop-0 BitPlane Union-Sparse MLPs
- Running `NanbeigeDFlash2` in pure Rust frees `~380 MB` PyTorch CUDA overhead, letting **100% Pure `Q4_1` (`cos=0.95`, `τ=3.84–5.04`!) + `DFlash2` + `48pg` Quest** fit effortlessly at `128K` in `< 9.0 GiB` VRAM!
