# `ult` — Complete Experiments Index (`docs/EXPERIMENTS_INDEX.md`)

> Machine-readable index of all **51 experiment artifacts** in [`experiments/`](../experiments/) across every track, including verified breakthroughs, honest rejected ablations, and the **2026-12-18 Honesty & Red-Team Audit** ([honest_audit_2026_12_18.md](../experiments/honest_audit_2026_12_18.md)).

---

## 1. Track 2: `LiquidAI/LFM3-1.7B` (`inference/` + `rust_polyinfer/`)

| # | Experiment Report | Key Technique | Verified Result (RTX 3060 12 GB) | Status |
|---|---|---|---|---|
| 01 | [exp01_autonomous_multistep_cudagraph.md](../experiments/exp01_autonomous_multistep_cudagraph.md) | Zero-Python `U=16` Autonomous GPU-Feedback `CUDAGraph` | `307.5 tok/s` (`94.8%` acc) | Verified |
| 02 | [exp02_w3a16_splitplane_cascaded.md](../experiments/exp02_w3a16_splitplane_cascaded.md) | 3-Bit (`W3A16` G64 Split-Plane) Cascaded `W1→W3→W2_T` | `325.4 tok/s` (`cos=0.8875`) | Verified |
| 03 | [exp03_hot_neuron_l2_cache_w3_full.md](../experiments/exp03_hot_neuron_l2_cache_w3_full.md) | Hot-Neuron L2 Cache Row Permutation + `W3A16` Conv/Attn | L2 hit-rate & `W3` projection study | Verified |
| 04 | [exp04_bitplane_lop3_exact_w1.md](../experiments/exp04_bitplane_lop3_exact_w1.md) | Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1` (`2b` MSB → `2b` LSB) | `20.46 µs` scout, `cos=0.999995` | Verified |
| 05 | [exp05_zero_loss_non_mlp_megakernels.md](../experiments/exp05_zero_loss_non_mlp_megakernels.md) | Zero-Loss Non-MLP Megakernel Fusions + Exp 4 `BitPlane-Exact W1` | **`370.1 tok/s`** (`cos=0.9411`, `56.1×` BF16) | Verified |
| 06 | [exp06_lfm3_conv_sparse_w3_surgery.md](../experiments/exp06_lfm3_conv_sparse_w3_surgery.md) | ShortConv `C ⊙ y` Sparse `out_proj_T` + `W3A16` Fused `conv.in_proj` | `+7.5%` to `+21.9%` over `370.1 tok/s` | Verified |
| 07 | [exp07_1bit_sign_scout_exact_w1.md](../experiments/exp07_1bit_sign_scout_exact_w1.md) | Four-Russians 1-Bit Sign Scout (`W1_b1`) + 3-Bit Exact Refine (`W1_r3`) | `2.83×` `W1` speedup, `cos=0.999995` | Verified |
| 08 | [exp08_lfm3_eagle1_lossless_spec.md](../experiments/exp08_lfm3_eagle1_lossless_spec.md) | `LFM3-1.7B`-Only Distilled 1-Block `LFM3-EAGLE-1` Draft Head | Lossless speculative draft head | Verified |
| 09 | [exp09_rust_nvcuda_lfm3_nanbeige_128k.md](../experiments/exp09_rust_nvcuda_lfm3_nanbeige_128k.md) | Pure Rust `rust_polyinfer.exe` (`700 KB`, direct `nvcuda.dll`, 0 Python) | **`410.2 tok/s`** LFM3 non-spec (`+11.7%` vs Py); **`79.10 / 72.17 @ 128K`** Nanbeige | Champion |
| 10 | [lfm3_exp10_rust_suffix_m5_591tps.md](../experiments/lfm3_exp10_rust_suffix_m5_591tps.md) | Pure Rust Zero-VRAM `Suffix-Trie M=5` + 1-Read `M=5` BitPlane-LOP3 FFN | `591.9 tok/s` HashTable, `560.9` Fib, `520.5` QSort (`89.7×` BF16) | Superseded by R23 (`710.0`) |
| 11 | [lfm3_exp11_128k_context_benchmark.md](../experiments/lfm3_exp11_128k_context_benchmark.md) | Exact `128K` INT8 KV + `8.62×` GQA-4 Shared-KV Split-K FlashDecoding (`112` CTAs) | `97.54 tok/s` @ `128K` (`2.60 GiB`, `cos=1.0000000`) | Superseded by Exp 12 |
| 12 | [lfm3_exp12_128k_dp4a_quest_rust.md](../experiments/lfm3_exp12_128k_dp4a_quest_rust.md) | `uint4`+`__dp4a` Exact Full-Scan + 64-Tok Super-Page Quest (`dp4a` upper bound) in Python & Pure Rust | **`355.69 tok/s`** Rust Quest-32 (`330.12` Q64, `100%` needle) / **`192.37 tok/s`** Exact Full-Scan @ `128K` (`2.60 GiB`) | Champion (`128K`, `31.4×`) |

---

## 2. Track 3: `unsloth/Qwen4-35B-A3B-GGUF` (`qwen4_moe/` + `rust_polyinfer/`)

| # | Experiment Report | Key Technique | Verified Result (RTX 3060 12 GB) | Status |
|---|---|---|---|---|
| 01 | [qwen4_exp01_hybrid_vram_ram_ssd_engine.md](../experiments/qwen4_exp01_hybrid_vram_ram_ssd_engine.md) | Wave 1: 3-Tier VRAM + Pinned-RAM + 10.73 GB SSD Engram Engine | `0.17–1.14 tok/s` (`EXACT=True`, naive PCIe baseline) | Baseline |
| 02 | [qwen4_exp02_zipf_dma_cudagraph_moe.md](../experiments/qwen4_exp02_zipf_dma_cudagraph_moe.md) | Wave 2D: Zipfian Global-Knapsack + Bulk `stream_dma` + 23-Graph `CUDAGraph` | `24.25 tok/s` (`EXACT=True`), `21.34` @ `32K` | Verified |
| 03 | [qwen4_exp03_native_mtp_speculative_moe.md](../experiments/qwen4_exp03_native_mtp_speculative_moe.md) | Wave 3: Eager Native `blk.40` MTP (`K=3`, Coalesced `M=4`) | `4.65 tok/s`, `EXACT=True`, `tau=2.82` | Verified |
| 04 | [qwen4_exp04_dp4a_2graph_w4hc_128k_int4kv.md](../experiments/qwen4_exp04_dp4a_2graph_w4hc_128k_int4kv.md) | Wave 4+5: `__dp4a` `Q8_1` (`5×` MoE) + `W4_G32` HC + 2-Graph `d_pos` + `128K` `INT4` KV | `36.67` Code, `28.55 tok/s` @ `128K` | Verified |
| 05 | [qwen4_exp05_low_tops_sparse_moe_c2f128.md](../experiments/qwen4_exp05_low_tops_sparse_moe_c2f128.md) | `C2F-128 + Hot-1024` (`200/200` `100%`) + Entropy-Adaptive Top-K MoE | `30.12 tok/s`, `14.3%` TOPs saved | Verified |
| 06 | [qwen4_exp06_cudagraph_mtp_m4_coalesced.md](../experiments/qwen4_exp06_cudagraph_mtp_m4_coalesced.md) | Wave 7: 4-Graph `CUDAGraph` Native `blk.40` VRAM MTP + Coalesced `M=4` | `30.30 tok/s`, `tau=2.91` (`6.5×` vs Eager MTP) | Verified |
| 07 | [qwen4_exp07_62tps_128k_ultra_megakernels.md](../experiments/qwen4_exp07_62tps_128k_ultra_megakernels.md) | Wave 8 Ultra (`9.97×` QSA + Fused BF16 GDN/HC/MoE + `W4` Backbone + `VRAMOnly`) | `62.81–66.92 tok/s` @ `128K` *(speed ceiling; `cos=0.59–0.898`)* | Ablation |
| 08 | [qwen4_exp08_ultra_fidelity_128k.md](../experiments/qwen4_exp08_ultra_fidelity_128k.md) | Wave 9 Ultra-Fidelity (`100%` Exact `K=8` + Exact Native Backbone) | `42.59–44.48 tok/s` @ `128K`, **`cos=1.0000000`** | Verified |
| 09 | [qwen4_exp09_wave10_11_ultra_fidelity_128k.md](../experiments/qwen4_exp09_wave10_11_ultra_fidelity_128k.md) | Wave 10–11D Gold (`-680` Native Fusions + 8-Domain Zipf + Cold-Tail Prune) | `50.74` Full `Q5_K` / `54.09` `C2F` @ `128K` (100% Flawless) | Verified |
| 10 | [qwen4_exp10_wave12_mtp_128k.md](../experiments/qwen4_exp10_wave12_mtp_128k.md) | Wave 12: Native `blk.40` MTP (`K=3/M=4`) on Wave 11D Gold @ `128K` | `44.38 tok/s` Full `Q5_K` Code (`tau=3.37`, `9.609 GiB`) | Verified |
| 11 | [qwen4_exp11_wave14_70tps_and_pure_rust_128k.md](../experiments/qwen4_exp11_wave14_70tps_and_pure_rust_128k.md) | Wave 14 (`172/256` VRAM Experts) + First Pure Rust 35B MoE @ `128K` | `70.12` `C2F` / `67.29` `Q5_K` @ `128K`; `50.98` Rust | Verified |
| 13 | [qwen4_exp13_wave17_w2cold_72tps_128k.md](../experiments/qwen4_exp13_wave17_w2cold_72tps_128k.md) | Wave 17: 3-Tier `W2_G128` Cold Experts (`194/256` VRAM = `99.55%` hit) | `72.06 tok/s` @ `128K`, `2.585 GiB` Pinned RAM | Verified |
| 14 | [qwen4_exp14_wave18_top6_75tps_128k.md](../experiments/qwen4_exp14_wave18_top6_75tps_128k.md) | Wave 18: Confidence-Gated `K_active = 8 → 6` on Wave 17 `194/256` VRAM | `75.08` `C2F` / `68.94` `Q5_K` @ `128K` | Verified |
| 15 | [qwen4_exp15_wave18_v2_83tps_and_rust_81tps_128k.md](../experiments/qwen4_exp15_wave18_v2_83tps_and_rust_81tps_128k.md) | Wave 18 v2 (`W2_G128 v2` `3.28×` Fused `-120` launches/tok) + Pure Rust | `83.07` `C2F` / `75.32` `Q5_K` @ `128K`; `81.74 / 76.39` Rust | Verified |
| 16 | [qwen4_exp16_wave20_206vram_85tps_70tps_code.md](../experiments/qwen4_exp16_wave20_206vram_85tps_70tps_code.md) | Wave 20: `206–207/256` VRAM Experts (`99.84%` hit, `2.08 GiB` RAM) | `85.83` @ `512`, `70.47` Real Code (`Q5_K`), `80.92` @ `128K` | Superseded by R23–25 |
| 17 | [qwen4_exp17_wave25_fastload_w2v3_rust_bpe.md](../experiments/qwen4_exp17_wave25_fastload_w2v3_rust_bpe.md) | Wave 25: Win32 Direct I/O (`24.58 s` load), `W2_G128 v3` (`213.8 GB/s`), `208/256` VRAM (`2.00 GiB` RAM), Zero-Crate Rust BPE | **`78.08`** Prose, **`76.84`** Code, **`24.58 s`** cold load, **`38.45M tok/s`** Rust BPE | Champion (Loader/BPE) |
| 18 | [qwen4_exp18_wave24_all256_w2_mtp.md](../experiments/qwen4_exp18_wave24_all256_w2_mtp.md) | Wave 24 R1+R2: All-256-W2 `blk.40` MTP (`204 MiB`) + Coalesced `M=3/4` `BlockQ8_1_Pre v3` + 8T `OVERLAPPED` PLE + Suffix Trie | **`96.74 tok/s`** Code (`20.9×` Strata MTP), **`87.99`** 100% `Q5_K`, **`78.45`** Prose, **`79.57`** @ `128K` | Champion (Spec Decode) |
| 19 | [qwen4_exp19_chunked_prefill_prefix_cache.md](../experiments/qwen4_exp19_chunked_prefill_prefix_cache.md) | Chunked Tensor-Core GEMM Prefill (Dual-Fused Dequant + Register GDN + Tiled FA2) & Contiguous Pinned Prefix Cache | **`1,248.8 tok/s`** @ `4K` (`1.60×` Strata), **`767.2`** @ `512` (`45.3×`), **`1,121.5`** @ `16K`, **`0.34–0.37 s`** Multi-Turn (`cos=1.0`) | Champion (Prefill/Cache) |
| 20 | [qwen4_exp20_ult_vs_strata_total_victory.md](../experiments/qwen4_exp20_ult_vs_strata_total_victory.md) | Honest Apples-to-Apples (`Tier 1 Exact Native UD-IQ2_S` `51.60 tok/s` Prose = `4.39×` Strata) & Lossy `W2_G128` Comparison | **`51.60`** Prose / **`27.13`** Code Exact Native (`PPL 11.02`) · **`66.93 / 72.39`** Lossy | Audited (2026-12-18) |
| 21 | [honest_audit_2026_12_18.md](../experiments/honest_audit_2026_12_18.md) | **Full Engineering & Honesty Audit (All 4 Tracks + Security + SOTA Comparison)** | All 6 CRITICAL + 7 HIGH bugs fixed; PPL/KL-verified honest baselines across all 4 tracks | **Canonical Audit** |

---

## 3. Track 4: `Nanbeige/Nanbeige4.3-3B` (`nanbeige_engine/` + `rust_polyinfer/`)

| # | Experiment Report | Key Technique | Verified Result (RTX 3060 12 GB) | Status |
|---|---|---|---|---|
| 01 | [nanbeige_exp01_base_eval.md](../experiments/nanbeige_exp01_base_eval.md) | Wave 0: Official HF Eager BF16 Baseline + Loop-0/1 Anatomy | `10.05–12.56 tok/s`, `3.90` @ `8K`, OOM @ `16K` | Baseline |
| 02 | [nanbeige_exp02_w4a8_128k_cudagraph.md](../experiments/nanbeige_exp02_w4a8_128k_cudagraph.md) | Wave 1: `Q4_1` `__dp4a` + `128K` `INT4` KV + Shared Quest + `U=16` | `63.06` short / `52.45 tok/s` @ `128K` (`8.893 GiB`) | Verified |
| 03 | [nanbeige_exp03_cascaded_mlp_ablation.md](../experiments/nanbeige_exp03_cascaded_mlp_ablation.md) | Wave 2 Ablation: BitPlane-Split Cascaded `Q4_1` MLP | `77–83 tok/s` *(SwiGLU negative-lobe collapse, `cos<0.49`)* | Rejected |
| 04 | [nanbeige_exp04_cross_loop_lockstep_tree_128k.md](../experiments/nanbeige_exp04_cross_loop_lockstep_tree_128k.md) | Wave 3: Ridge-Aligned `Loop0→Loop1` Bridge (`5.91 MB`) + `T=4` Lockstep | `73.11` Code (`69.90` 100%-hit @ `128K`, `8.902 GiB`) | Verified |
| 05 | [nanbeige_exp05_wave4_q3_megakernels_128k.md](../experiments/nanbeige_exp05_wave4_q3_megakernels_128k.md) | Wave 4 Turbo: Hybrid 18L `Q3_1` G64 MLP + Zero-Glue + `40pg` Quest | `69.55` short / `60.82 tok/s` @ `128K` (`8.574 GiB`) | Verified |
| 06 | [nanbeige_exp06_wave5_max_q3_lockstep_128k.md](../experiments/nanbeige_exp06_wave5_max_q3_lockstep_128k.md) | Wave 5 Ultra-Max: Full Hybrid `Q3_1` + `303.9 GB/s` `Q3_1` LM Head | `75.36` short / `67.60` non-spec @ `128K` (`8.397 GiB`) | Verified |
| 07 | [nanbeige_exp07_wave6_dflash2_128k.md](../experiments/nanbeige_exp07_wave6_dflash2_128k.md) | Wave 6B: `DFlash2` Block-8 Diffusion + `sm_86` INT8 TC `M=8` Verifier | `136.24` Direct Code / `98.89` Chat-Code (`9.010 GiB` @ `128K`) | Verified |
| 08 | [nanbeige_exp08_wave6c_cpasync_171tps_128k.md](../experiments/nanbeige_exp08_wave6c_cpasync_171tps_128k.md) | Wave 6C: Pure `Q4_1` (`cos=0.95`) + `DFlash2 Q3_1` + `cp.async` `v6_tc` | `171.19` Direct Code / `109.77` Chat (`9.384 GiB` @ `128K`) | Verified |
| 09 | [nanbeige_exp09_wave7_u4_tc_attn_128k.md](../experiments/nanbeige_exp09_wave7_u4_tc_attn_128k.md) | Wave 7B: `4.69×` INT8 TC `M=8` Shared-KV Attn + `U=4` Single-Graph | `160.2` Code / `116.95` Chat-Code FLAT @ `128K` (`29.40 ms/c`) | Verified |
| 10 | [nanbeige_exp10_wave8_hybrid_237tps_128k.md](../experiments/nanbeige_exp10_wave8_hybrid_237tps_128k.md) | Wave 8: Sensitivity-Guided Middle-MLP `Q3_1` + Pure `Q4_1` Attn/LM | `237.68` Direct Code / `220.18` @ `128K` (`27.25 ms/c`) | Verified |
| 11 | [nanbeige_exp11_wave10_bpe_shortlist_257tps_128k.md](../experiments/nanbeige_exp11_wave10_bpe_shortlist_257tps_128k.md) | Wave 10: 2-Slice Zero-VRAM BPE Shortlist (`100% EXACT=True`) | `257.02` Direct Code / `236.22` @ `128K` (`25.40 ms/c`) | Superseded by R15/R23 |

---

## 4. Overnight 23-Round Multi-Model Sprints & Grand Finale

| Report | Scope & Headline Records (RTX 3060 12 GB) |
|---|---|
| [round11_nanbeige_w13_269tps_and_rust_qwen4_gstep_68tps.md](../experiments/round11_nanbeige_w13_269tps_and_rust_qwen4_gstep_68tps.md) | Nanbeige Wave 13 (`269.79` Direct Code, 32-Row/CTA QKV + Zero-Fence O_proj) + Pure Rust Qwen4 `g_step` (`68.62 / 65.35 @ 128K`). |
| [round15_triple_records_nanbeige_278tps_lfm3_rust_428tps.md](../experiments/round15_triple_records_nanbeige_278tps_lfm3_rust_428tps.md) | **Nanbeige `278.65` (`250.47 @ 128K`)** + Pure Rust LFM3 `--suffix-m5` `428.3` + Qwen4 `W2_G128 v2` `3.28×` (`153.5 GB/s`). |
| [round20_grand_finale_lfm3_677tps_qwen4_wave21.md](../experiments/round20_grand_finale_lfm3_677tps_qwen4_wave21.md) | Pure Rust LFM3 `677.1 tok/s` (`102.6×` BF16) + Qwen4 Wave 21 (`85.94` peak / `76.58` Full `Q5_K` @ `128K`) + Nanbeige `2.39×` Fused Top-16 Shortlist. |
| [round21_qwen4_wave22_87tps_and_nanbeige_24ms_128k.md](../experiments/round21_qwen4_wave22_87tps_and_nanbeige_24ms_128k.md) | Qwen4 Wave 22 (`87.59 @ 512 / 85.70 @ 128K` `C2F`, `71.77` Real Code) + Nanbeige Wave 21 (`24.25 ms/c @ 128K` Py / `22.71 ms/c` Rust) + LFM3 `--suffix-m8` ablation. |
| [round23_grand_finale_700tps_lfm3_90tps_qwen4_285tps_nanbeige.md](../experiments/round23_grand_finale_700tps_lfm3_90tps_qwen4_285tps_nanbeige.md) | **GRAND FINALE:** **`710.0 tok/s`** Pure Rust LFM3 (`107.6×` BF16) + **`90.50`** (`C2F @ 512`) & **`80.97`** (`Full Q5_K @ 128K`) & **`75.77`** Real Code Qwen4 (`82.41 / 76.91 @ 128K` Rust) + **`22.68 ms/c` / `126.25` Chat-Code / `178.77` HashTable** Nanbeige. |
| [OVERNIGHT_LOG.md](../experiments/OVERNIGHT_LOG.md) | Full chronological log of all 23 autonomous overnight rounds (`2026-12-13`). |
| [OVERNIGHT_MOONSHOT_QUEUE.md](../experiments/OVERNIGHT_MOONSHOT_QUEUE.md) | Original hardware ceiling analysis & moonshot backlog for RTX 3060 `sm_86`. |
