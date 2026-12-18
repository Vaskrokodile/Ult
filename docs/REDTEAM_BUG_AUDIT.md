# Hostile Full-Repo Red-Team Engineering Audit (`E:\polynomial-for-AI` / `ult`)

**Auditor Role:** Principal CUDA / ML Systems & Security Auditor  
**Scope:** All 6 tracks (`training/`, `inference/`, `qwen4_moe/`, `nanbeige_engine/`, `rust_polyinfer/`, `app/`)  
**Audit Date:** 2026-12-18  
**Branch Audited:** `ult-desktop` (HEAD `8a89ee4`) vs `main`

---

## Executive Summary

| Severity | Count | Key Themes |
|---|---:|---|
| **CRITICAL** | **6** | Browser-triggered RCE via `CORS *` + unauthenticated `/api/harness/terminal` & `/ws/chat`; OS command injection in `vllm_manager.py`; Use-after-free / data race in Rust `PleParallelPool`; Layer-1 PLE completely omitted in Rust `qwen4_mtp.rs`; Sliding-window KV ring-buffer corruption on rollback in LFM3 `--suffix-m5` / `--suffix-m8`; Quest super-page permanent corruption on rejected drafts in Nanbeige `DFlash2` |
| **HIGH** | **7** | Dangling pageable host buffers in `cuMemcpyHtoDAsync_v2` (`qwen4_mtp.rs`); GPU ring-buffer overflow in `dflash2_accept_decide_kernel` under `U=8`; Broken Qwen4 loading in `app/server/model_manager.py` (`capture_cudagraphs` `AttributeError`); `blk.40` MTP KV skip & unrolled `idx_k_ring` corruption (`qwen4_mtp.rs`); Thread-divergent `__syncthreads()` deadlock hazards in `inference/kernels.py`; Silent corrupted PLE reads on unchecked `ReadFile` (Rust & Python); `trust_remote_code=True` RCE in `model_manager.py` |
| **MEDIUM** | **6** | Non-multiple-of-4 `__shfl_down_sync(0xffffffffu)` UB in `qwen4_cold_w2_kernels.py`; Qwen4 Rust BPE divergence on uppercase contractions, Unicode `\p{L}`, and non-`<` / unsorted special tokens; Unscaled token-gated backward gradients in `training/flashfactor/linear.py`; Post-EOS token pollution in `DFlash2` `U=4`/`U=8` unrolled graphs; LFM3 context silently clamped to 8K in dashboard (`model_manager.py`); 153 files / 648 hardcoded `E:\` & `/mnt/e/` paths blocking external users |
| **LOW** | **4** | `Win32DirectFile` non-4096B `stage_cap` alignment hazard; `f32_to_bf16` NaN-to-`-0.0` wrap in Rust `qwen4.rs`; `cuMemHostAlloc` leak on error path in `cuda_driver.rs`; Misleading headline fidelity/parity claims in `README.md` and stale hardcoded `base_b1_tps_3060` stats in `model_manager.py` |

---

## CRITICAL Findings

### [CRITICAL-1] Browser-Triggered Remote Code Execution via `CORS allow_origins=["*"]` + Unauthenticated `/api/harness/terminal` & Unchecked WebSockets
- **Locations:**
  - `app/server/ult_server.py:158-164` (`CORSMiddleware` with `allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`)
  - `app/server/ult_server.py:167-185` (`loopback_only_middleware`)
  - `app/server/ult_server.py:842-845` (`POST /api/harness/terminal`)
  - `app/server/ult_server.py:873-900` (`/ws/events`, `/ws/orchestrator`, `/ws/chat`)
  - `app/server/orchestrator.py:508-522` (`subprocess.run(cmd, shell=True, ...)`)
- **Root Cause:**
  1. `loopback_only_middleware` only checks `request.client.host in ("127.0.0.1", "::1", ...)`. When a developer's local browser visits **any** untrusted webpage, cross-origin `fetch("http://127.0.0.1:8765/api/harness/terminal", ...)` originates from `127.0.0.1`. Because `allow_origins=["*"]`, the browser's CORS preflight **succeeds**, granting any website unauthenticated `shell=True` execution.
  2. `_BLOCKED_CMD_PATTERNS` (`orchestrator.py:511`) is a naive substring denylist trivially bypassed by `powershell -EncodedCommand ...`, `python -c ...`, `cmd /c ...`, etc.
  3. FastAPI `@app.middleware("http")` does **not** intercept WebSocket upgrades. `/ws/chat` (`ult_server.py:894-900`) neither checks client IP nor `Origin`, allowing cross-site WebSocket hijacking (CSWSH) to invoke agentic `write_file` / `edit_file` / `run_command` tools.
  4. Management routes (`/api/keys`, `/api/keys/auth-mode`, `/api/vllm/start`) have zero authentication or CSRF/Origin verification.
- **Concrete Fix Spec:**
  1. Restrict `allow_origins` strictly to `["http://127.0.0.1:8765", "http://localhost:8765", "http://127.0.0.1:5173", "tauri://localhost", "https://tauri.localhost"]`.
  2. Require a per-boot random CSRF/session token (generated via `secrets.token_urlsafe(32)`, passed to the Tauri/web UI) on **all** mutating `/api/*` endpoints and WebSocket upgrades, and reject mismatched `Origin` headers in both HTTP middleware and all `@app.websocket` handlers.
  3. Remove `shell=True` in `orchestrator.py:513-515`; use `shlex.split` + an explicit command allowlist (`git`, `pytest`, `python`, `cargo`) with `shell=False`.

---

### [CRITICAL-2] OS Command Injection in `vllm_manager.py` (`bash -lc` String Interpolation)
- **Location:** `app/server/vllm_manager.py:331-369`
- **Root Cause:**
  `model_arg`, `quantization`, `kv_cache_dtype`, and `extra_args` are interpolated directly into a `bash -lc` command string without `shlex.quote()` or argument-list execution:
  ```python
  cmd = ["bash", "-lc", f"exec {vllm_bin} serve '{model_arg}' {flags_str}"]
  ```
  A single quote in `model` (`'; id; #`) or any shell metacharacter in `extra_args` / `quantization` executes arbitrary commands on Linux or inside WSL2. Combined with `[CRITICAL-1]`, any webpage can trigger arbitrary bash execution via `POST /api/vllm/start`.
- **Concrete Fix Spec:**
  Eliminate `bash -lc` string interpolation entirely. Pass argv directly to `asyncio.create_subprocess_exec("wsl", "-d", distro, "--", f"{WSL_VENV_PATH}/bin/vllm", "serve", model_arg, *argv_list)` (setting `HF_HOME` via `env` or `env HF_HOME=...` with `shlex.quote` only if strictly required), and parse `extra_args` with `shlex.split()` against a strict allowlist of vLLM flags.

---

### [CRITICAL-3] Multi-Threaded Data Race & Use-After-Free in Rust `PleParallelPool::read_batch`
- **Location:** `rust_polyinfer/src/qwen4.rs:367-431`
- **Root Cause:**
  In `PleParallelPool`, worker threads copy `(n_jobs, offsets, dst_addrs)` for Batch `G` and loop over `idx = ni.fetch_add(1, Ordering::Relaxed)`. When the last job finishes, `done_cnt` reaches `n_jobs` and wakes `read_batch()`, which immediately returns. On the next `read_batch()` call (Batch `G+1`), the main thread executes:
  ```rust
  self.next_idx.store(0, Ordering::Relaxed);
  self.done_cnt.store(0, Ordering::Relaxed);
  ```
  **before** straggling worker threads from Batch `G` have exited their inner `loop` (`if idx >= n_jobs { break; }`). A preempted worker from Batch `G` resuming at line 368 will fetch `idx = 0 < n_jobs`, **re-read Batch `G`'s `offsets[0]` into Batch `G`'s stale `dst_addrs[0]`** (memory corruption / UAF if the destination slice was reused or dropped), steal job `0` from Batch `G+1` (leaving Batch `G+1`'s job `0` unread), and prematurely increment Batch `G+1`'s `done_cnt`.
- **Concrete Fix Spec:**
  Either:
  1. Store `next_idx` and `done_cnt` **inside a per-generation `Arc<BatchState>`** created per `read_batch()` (so straggling workers from Batch `G` only ever touch Batch `G`'s `next_idx` and immediately see `idx >= n_jobs`), OR
  2. Wait for all `PLE_N_WORKERS` threads to leave the inner loop (barrier/active-worker counter) before `read_batch()` returns.

---

### [CRITICAL-4] Layer-1 PLE Engram Completely Omitted (and Unrolled Back) in Rust `qwen4_mtp.rs`
- **Locations:**
  - `rust_polyinfer/src/qwen4_mtp.rs:883-1080` (`enqueue_verify_m3`)
  - Compare with B=1 reference: `rust_polyinfer/src/qwen4.rs:2973-3025` & Python Wave 24: `qwen4_moe/qwen4_wave24_mtp_w2_turbo.py:951-980`, `qwen4_moe/mtp_cudagraph_qwen4.py:1110-1118, 1318-1319`
- **Root Cause:**
  Qwen4-35B-A3B has a mandatory Layer-1 Per-Layer Embedding (PLE) Engram path (`ple_ssd` IQ4_NL lookup -> `ple_key`/`ple_value` GEMVs -> `ple_gate_norm` -> `ple_dilated_conv_silu_add` updating `ple.conv_state`). `qwen4_mtp.rs::enqueue_verify_m3` completely omits this entire block for `il == 1` and neither snapshots nor rolls back `ple.conv_state` or `eng.prev_tokens`. Consequently, Rust MTP verification diverges from B=1 `qwen4.rs` on every single token and is **not** lossless.
- **Concrete Fix Spec:**
  1. In `bench_mtp_steps`, batch-fetch PLE BF16 embeddings for all `M=3` candidate tokens `[last_tok, drafts[0], drafts[1]]` using `eng.prev_tokens` history and upload to a `[M, 2048]` GPU buffer.
  2. In `enqueue_verify_m3` at `il == 1`, execute `ple_key`, `ple_value`, `ple_gate_norm`, and `ple_dilated_conv_silu_add` for each `m in 0..MTP_M`, snapshotting `ple.conv_state` after `m = 0, 1` into `ckpt_ple_conv[m]`.
  3. On `n_acc < MTP_M`, restore `ple.conv_state` from `ckpt_ple_conv[n_acc - 1]` and update `eng.prev_tokens` with the `n_acc` accepted tokens.

---

### [CRITICAL-5] LFM3 `--suffix-m5` & `--suffix-m8` Corrupt Live Sliding-Window KV Cache on Partial Rejection (`cur_len >= 256`)
- **Locations:**
  - `rust_polyinfer/src/lfm3_suffix_m5.rs:1420-1425, 1547, 1595-1643`
  - `rust_polyinfer/src/lfm3_suffix_m8.rs:684-690`
- **Root Cause:**
  `lfm3_suffix_m5.rs:1547` sets `max_slid = (sliding_window / block_size).max(1)` (`= 16` blocks = `256` slots, zero headroom). During `M=5` verification (`m = 0..4`), `slot_mappings_for_pos(base_len + m, bs, max_slid)` wraps `lb % max_slid`, writing draft tokens `m = 1..4` into slots `((base_len + m) % 256)`. Whenever `base_len >= 256` and `n_accept < 4`, rejected draft tokens **overwrite live KV entries** belonging to valid in-window positions `base_len + m - 256`. On rollback (`lfm3_suffix_m5.rs:1632-1643`), only `conv_states` and `cur_len` are rolled back; the clobbered sliding-window KV slots are **never restored**. The same bug occurs in `lfm3_suffix_m8.rs:689` (`h_slid_slots[m] = pos % slid_cap`).
- **Concrete Fix Spec:**
  Allocate at least `sliding_window + M_VERIFY` slots (e.g., `max_slid = (sliding_window / block_size) + 1`, i.e., `272` slots for `bs=16`) in the sliding-window ring buffer and index modulo `max_slid_alloc`. Then `M_VERIFY <= 16` speculative writes ahead of `base_len` can never alias any live slot in `[base_len - sliding_window .. base_len - 1]`.

---

### [CRITICAL-6] Nanbeige `DFlash2` Quest Super-Page `k_pmin_i8`/`k_pmax_i8` Permanently Polluted by Rejected Drafts (No Rollback)
- **Locations:**
  - `nanbeige_engine/nanbeige_m8_kernels.py:1930-2016` (`quest_update_t8_chronological_kernel`)
  - `rust_polyinfer/src/nanbeige_dflash2.rs:1775-1820, 2095-2100`
- **Root Cause:**
  During `M=8` verification, `quest_update_t8_chronological_kernel` monotonically expands `k_pmin_i8` and `k_pmax_i8` (`if (qi < mn) k_pmin = qi; if (qi > mx) k_pmax = qi`) for **all 8 candidate positions** `base_pos .. base_pos + 7` before acceptance is known. When only `n_acc < 8` tokens are accepted, `d_pos` advances by `n_acc`, but `k_pmin_i8`, `k_pmax_i8`, and `k_psc_f16` are **never rolled back**. Rejected draft keys permanently widen page bounding boxes (and if `base_pos + m` crosses `off == 31` or `off == 0`, finalize `page` / initialize `page + 1` with rejected keys), causing divergent Quest page selection vs B=1 decode and breaking the claimed `100% EXACT=True` lossless guarantee whenever Quest sparse attention is active.
- **Concrete Fix Spec:**
  Move `quest_update_t8_chronological_kernel` **after** `dflash2_accept_decide_kernel` and pass `d_commit_meta[0]` (`n_acc`) instead of fixed `T=8` (iterating `for (int m = 0; m < n_acc; ++m)` using the pre-commit `base_pos`), so Quest super-pages are updated **only** with accepted tokens.

---

## HIGH Findings

### [HIGH-1] Dangling Pageable Host Memory Passed to `cuMemcpyHtoDAsync_v2` in `rust_polyinfer/src/qwen4_mtp.rs`
- **Location:** `rust_polyinfer/src/qwen4_mtp.rs:1133-1151, 1204, 1241`
- **Root Cause:**
  `upload_tok_to` allocates local heap `Vec<u8>` buffers (`row` = 4 KB, `hc_buf` = 16 KB), passes them to `eng.drv.memcpy_htod_async(..., eng.stream)`, and immediately returns, **dropping and freeing both buffers** while the async HtoD copy is still in flight. Lines 1204 and 1241 similarly pass temporary stack byte arrays `&(cur_pos as i32).to_le_bytes()` to `memcpy_htod_async`. Per CUDA Driver API specification, freeing or mutating host memory before an async memcpy completes is Undefined Behavior.
- **Concrete Fix Spec:**
  Pre-allocate a small pinned host staging buffer via `drv.mem_host_alloc_mapped(64 * 1024)` (matching `lfm3_suffix_m5.rs:1565`) for token embeddings and `d_pos` scalars, or use synchronous `memcpy_htod` for 4-byte scalars.

---

### [HIGH-2] GPU Buffer Overflow in `dflash2_accept_decide_kernel` Under `U=8` Unrolled Cycles
- **Locations:**
  - `nanbeige_engine/nanbeige_fused_cycle_kernel.py:193-251` (`d_out_ring[out_cnt + n_acc] = t_m;` — no `ring_cap` parameter or bounds check)
  - `rust_polyinfer/src/nanbeige_dflash2.rs:2273-2300` (`target_spec = max_new_tokens.saturating_sub(1).min(self.ring_cap - 32)`)
- **Root Cause:**
  `target_spec` only reserves 32 slots of headroom (`ring_cap - 32`). With `U=8` unrolled cycles (`8 * 8 = 64` max tokens per CUDAGraph launch), if `out_cnt == ring_cap - 33`, the next `U=8` launch can write up to **31 `int32`s past the end of `d_out_ring`** -> CUDA illegal memory access / heap corruption. Similarly, `d_pos` is not clamped against `max_ctx` inside `dflash2_accept_decide_kernel`, so launching `U=8` when `start_pos + u * 8 >= max_ctx` on the first iteration writes past the KV cache.
- **Concrete Fix Spec:**
  1. Pass `int ring_cap` to `dflash2_accept_decide_kernel` and guard writes with `if (out_cnt + n_acc < ring_cap) d_out_ring[out_cnt + n_acc] = t_m;`.
  2. Change `nanbeige_dflash2.rs:2273` headroom from `32` to `u * BLOCK_SIZE` and check `start_pos + u * BLOCK_SIZE < max_ctx` **before** entering the launch loop.

---

### [HIGH-3] Broken Qwen4 Native Loading in Dashboard (`AttributeError: capture_cudagraphs`)
- **Locations:**
  - `app/server/model_manager.py:295-305`
  - `qwen4_moe/qwen4_wave17_w2cold_2graph.py:891`
- **Root Cause:**
  1. `model_manager.py:304` calls `eng.capture_cudagraphs()`, but `Qwen4Wave17W2ColdEngine` defines `capture_graphs(self, capture_c2f: bool = True)` at line 891 (`capture_cudagraphs` does not exist -> guaranteed `AttributeError` on load).
  2. `model_manager.py:298-303` never passes `state.local_path` (or `w2_bin_path`) into `Qwen4Wave17W2ColdEngine`, forcing hardcoded `E:\models\...` defaults.
- **Concrete Fix Spec:**
  Call `eng.capture_graphs()` at `model_manager.py:304`, and thread `state.local_path` / env-configurable `w2_bin_path` and `c2f_lm_head_path` into `Qwen4Wave17W2ColdEngine`.

---

### [HIGH-4] `blk.40` MTP Drafter KV Slot Skip & Unrolled `idx_k_ring` Corruption in `rust_polyinfer/src/qwen4_mtp.rs`
- **Location:** `rust_polyinfer/src/qwen4_mtp.rs:1183-1241`
- **Root Cause:**
  1. Each draft loop (`k in 0..2`) runs `enqueue_blk40_step`, advancing `d_pos_mtp` by `+2` and writing 2 keys to `b40_qsa.idx_k_ring`.
  2. On `n_acc == 3` (both drafts accepted), line 1240 sets `mtp_pos = (mtp_pos + 3) % (MTP_MAX_CTX - 16)`, **skipping position `old_mtp_pos + 2` in `blk.40`'s KV cache** (never written -> `blk.40` subsequently attends to uninitialized/stale KV memory).
  3. On `n_acc == 1` (0 drafts accepted), `b40_qsa.idx_k_ring` is never rolled back, leaving rejected draft `d0`'s key in the 4-slot pooling ring.
  4. `cur_pos` is never checked against `max_ctx` inside `while emitted < target_tokens`, risking OOB KV writes.
- **Concrete Fix Spec:**
  Mirror `qwen4_moe/mtp_cudagraph_qwen4.py:626-642`: snapshot `b40_qsa.idx_k_ring` after `k=0`, restore on rollback, sync `blk.40` for the bonus token when `n_acc == 3`, and break when `cur_pos + MTP_M >= cfg.max_ctx`.

---

### [HIGH-5] Thread-Divergent Early `return;` Before `__syncthreads()` in `inference/kernels.py`
- **Locations:**
  - `inference/kernels.py:457-483` (`fused_qk_norm_partial_rope_kv_write_bf16_kernel`: `if (tid >= half_d) return;` -> `__syncthreads()` at L483, L490, L525, L532)
  - `inference/kernels.py:4075-4101` (`fused_qk_norm_partial_rope_kv_write_int8_kernel`: `if (tid >= half_d) return;` -> `__syncthreads()` at L4101, L4108, L4136, L4143)
- **Root Cause:**
  Both kernels exit threads with `tid >= half_d` **before** reaching `__syncthreads()`. Whenever `blockDim.x > head_dim / 2` (e.g., `head_dim = 64` with `blockDim.x = 64`, or `head_dim = 96` with `blockDim.x = 64`, or `blockDim.x = 128` with `head_dim = 128`), active threads hit `__syncthreads()` while exited threads never arrive -> **hardware deadlock / CUDA UB**.
- **Concrete Fix Spec:**
  Remove `if (tid >= half_d) return;`; guard global loads/stores with `if (tid < half_d)` while letting all threads execute `ss = (tid < half_d) ? fmaf(...) : 0.0f;` and participate unconditionally in `warp_reduce_sum` and `__syncthreads()`.

---

### [HIGH-6] Unchecked Win32 `ReadFile` Return Value & Byte Count in SSD PLE Readers (Silent Embedding Corruption)
- **Locations:**
  - `rust_polyinfer/src/qwen4.rs:381-390` (`PleParallelPool`)
  - `qwen4_moe/qwen4_wave24_mtp_w2_turbo.py:187` (`ParallelPLEBatchReader._read_chunk_win32`)
- **Root Cause:**
  Both readers ignore the `BOOL` return value of `ReadFile` and never verify `nread == PLE_ROW_BYTES` (72 bytes). On transient I/O errors, truncated shard files, or handle failures, stale bytes from prior evicted cache entries are silently dequantized into Layer-1 PLE embeddings.
  Additionally, `ParallelPLEBatchReader.close()` (`qwen4_wave24_mtp_w2_turbo.py:224-230`) calls `self._win_pool.shutdown(wait=False)` without closing `self._win_handles` (Win32 HANDLE leak).
- **Concrete Fix Spec:**
  Check `ok != 0 && nread as usize == PLE_ROW_BYTES`; on failure, zero the destination slot and record/propagate an error counter. In `ParallelPLEBatchReader.close()`, call `shutdown(wait=True)` before closing every handle in `self._win_handles`.

---

### [HIGH-7] Unconditional `trust_remote_code=True` on User-Supplied Models in `app/server/model_manager.py`
- **Location:** `app/server/model_manager.py:263, 311, 316`
- **Root Cause:**
  `POST /api/models/custom` lets any caller register an arbitrary `hf_id` or `local_path`, and `_load_native_engine_sync` passes `trust_remote_code=True` unconditionally to `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`, executing arbitrary Python code from the repository.
- **Concrete Fix Spec:**
  Default `trust_remote_code=False` for custom models; require explicit opt-in confirmation and restrict `local_path` to configured model directories.

---

## MEDIUM Findings

### [MEDIUM-1] Warp-Divergent `__shfl_down_sync(0xffffffffu, ...)` UB for `N_out % 4 != 0`
- **Location:** `qwen4_moe/qwen4_cold_w2_kernels.py:267-279` (`moe_batched_gemv_w2_dp4a_kernel`)
- **Root Cause:**
  In the 8-lane sub-warp fast path (`K == 512`), `if (row >= N_out) return;` exits individual 8-lane sub-warps inside a 32-lane warp, after which surviving sub-warps call `__shfl_down_sync(0xffffffffu, acc, 4/2/1)` with a full-warp mask `0xffffffffu`. Safe only when `N_out` is a multiple of 4; UB on Volta+ independent thread scheduling otherwise.
- **Concrete Fix Spec:**
  Use `unsigned mask = __activemask();` or guard only the global load/store with `if (row < N_out)` so all 32 lanes stay active across the shuffle.

---

### [MEDIUM-2] Qwen4 Pure-Rust BPE Tokenizer Diverges on Uppercase Contractions, Unicode `\p{L}`, and Special Tokens
- **Location:** `rust_polyinfer/src/qwen4_bpe.rs:226-239, 266-277, 375, 449-480`
- **Root Cause:**
  1. `next_pretoken_end` (`L449-464`) matches contractions case-sensitively (`'s|'t|'m|'d|'re|'ve|'ll`), diverging from Qwen's case-insensitive `(?i:...)` on `"IT'S"`, `"DON'T"`, `"WE'RE"`, `"I'LL"`.
  2. `L467-480` uses `is_ascii_alphabetic()` instead of Unicode `\p{L}`, splitting words like `"café"` or CJK/Greek/Cyrillic text into branch 4 (punctuation) instead of letter runs.
  3. `match_special` (`L267`) and `encode_impl` (`L375`) hardcode `bytes[pos] == b'<'`, silently skipping any special token not beginning with `<`.
  4. `from_bytes` (`L226-239`) does not sort `specials` longest-first despite the doc comment at `L172`, so a prefix special token can shadow a longer special token if `vocab.bin` is unsorted.
- **Concrete Fix Spec:**
  Use `b.to_ascii_lowercase()` for contractions; use `char::is_alphabetic()` for Unicode `\p{L}`; sort `specials` by `sb.len()` descending in `from_bytes()`; replace the `b'<'` fast-path with a 256-bit first-byte bitmap built from `specials`.

---

### [MEDIUM-3] Unscaled Token-Gated Backward Gradients in `training/flashfactor/linear.py`
- **Location:** `training/flashfactor/linear.py:127-144`
- **Root Cause:**
  When `grad_sample_ratio < 1.0`, `FlashFactorLinearFn.backward` selects the top `k_tok` tokens by `dy_2d.pow(2).sum(dim=1)` and computes `R_fp32` on those tokens **without rescaling** (or importance correction), silently altering the effective gradient magnitude of `FlashFactorLinear` layers relative to `other_params` (embeddings, LayerNorms, biases) and biasing updates toward outlier tokens.
- **Concrete Fix Spec:**
  Document this explicitly as biased top-energy filtering or scale by `total_energy / selected_energy` (or `N / k_tok`) when preserving gradient scale across parameter groups.

---

### [MEDIUM-4] `DFlash2` `U=4`/`U=8` Unrolled Graphs Pollute KV Cache & `d_pos` Past EOS
- **Location:** `nanbeige_engine/nanbeige_fused_cycle_kernel.py:216-232, 247-250`
- **Root Cause:**
  `dflash2_accept_decide_kernel` sets `eos_seen = 1` when `t_m == eos_id` but does not `break` out of the block loop, and subsequent unrolled cycles in `U=4`/`U=8` continue executing and advancing `d_pos` / `d_df_ctx_len` / `d_out_count`. While single-turn generation truncates `gen_ids` on the host, multi-turn sessions sharing the KV cache are permanently polluted with post-EOS tokens.
- **Concrete Fix Spec:**
  Break immediately on `eos_id` inside `dflash2_accept_decide_kernel`, and when `eos_seen != 0` at kernel entry, make subsequent cycles in the same unrolled graph no-ops (`n_acc = 0`, do not advance `d_pos` or `d_out_count`).

---

### [MEDIUM-5] Dashboard Silently Caps LFM3 Context to 8,192 Despite Advertising 128K
- **Location:** `app/server/model_manager.py:274, 359-360`
- **Root Cause:**
  Catalog advertises `max_context=131072, default_context=32768`, but `_load_native_engine_sync` hard-clamps `max_seq_len=min(state.context_window, 8192)`.
- **Concrete Fix Spec:**
  Enable `use_int8_kv=True` and pass `max_seq_len=state.context_window` (or accurately reflect the 8,192 cap in the catalog/UI when INT8 KV is off).

---

### [MEDIUM-6] 153 Source Files / 648 Hardcoded `E:\` and `/mnt/e/` Paths Blocking External Reproducibility
- **Locations (verified scan across all 6 tracks):**
  - `qwen4_moe/`: **69 files, 271 hits** (e.g., `qwen4_wave17_w2cold_2graph.py`, `gguf_loader.py`, `qwen4_fast_loader.py`)
  - `nanbeige_engine/`: **53 files, 203 hits** (e.g., `engine_nanbeige.py`, `dflash2_drafter.py`, `bench_nanbeige_*.py`)
  - `inference/`: **24 files, 159 hits** (e.g., `bench_b1.py`, `bench_lfm3_128k.py`, `export_rust_lfm3*.py`)
  - `rust_polyinfer/`: **4 files, 9 hits** (`qwen4.rs:237`, `main.rs:315`, `lfm3_suffix_m5.rs:1753`)
  - `app/`: **3 files, 6 hits** (`model_manager.py:18-19`, `vllm_manager.py:368` hardcoded `export HF_HOME=/mnt/e/hf_cache;`, `ParametersView.tsx:275`)
  - `training/`: **0 files, 0 hits** (clean)
- **Concrete Fix Spec:**
  Centralize model/cache path resolution via `ULT_MODELS_DIR` / `HF_HUB_CACHE` / `ULT_PLE_SHARD2` environment variables with standard platform-default fallbacks (`~/.cache/huggingface/hub`), and remove `/mnt/e/hf_cache` hardcoding in `vllm_manager.py:368`.

---

## LOW Findings

### [LOW-1] `Win32DirectFile` Sector-Alignment Edge Case if `stage_cap` Is Not 4096B-Aligned
- **Location:** `rust_polyinfer/src/qwen4.rs:139, 190`
- **Root Cause:** `let req_aligned = ((req + 4095) & !4095).min(stage_cap);` — if `stage_cap` is not a multiple of 4096 (or volume sector size), `.min(stage_cap)` produces an unaligned `nNumberOfBytesToRead`, causing `ReadFile` under `FILE_FLAG_NO_BUFFERING` to fail with `ERROR_INVALID_PARAMETER (87)`.
- **Concrete Fix Spec:** `assert!(stage_cap >= 4096 && stage_cap % 4096 == 0)` and `assert!((stage_ptr as usize) % 4096 == 0)` at entry to `stream_to_gpu` and `read_to_host`.

### [LOW-2] `f32_to_bf16` Turns Signaling NaN (`0x7FFF_FFFF`) Into `-0.0` (`0x8000`)
- **Location:** `rust_polyinfer/src/qwen4.rs:282-287`
- **Root Cause:** `bits.wrapping_add(0x7FFF + lsb) >> 16` overflows `0x7FFF_FFFF` to `0x8000_7FFF >> 16 = 0x8000` (`-0.0`).
- **Concrete Fix Spec:** Guard with `if x.is_nan() { return 0x7FC0; }`.

### [LOW-3] Host Pinned Memory Leak on Error Path in `CudaDriver::mem_host_alloc_mapped`
- **Location:** `rust_polyinfer/src/cuda_driver.rs:351-356`
- **Root Cause:** If `cuMemHostGetDevicePointer_v2` fails, `hptr` from `cuMemHostAlloc` is not freed via `cuMemFreeHost`.
- **Concrete Fix Spec:** On `st2 != CUDA_SUCCESS`, call `let _ = self.mem_free_host(hptr);` before returning `Err`.

### [LOW-4] Misleading Benchmark / Fidelity Claims & Branch / Catalog Drift
- **Locations:**
  - `README.md:30-32, 107`
  - `app/server/model_manager.py:362-404`
  - `main` vs `ult-desktop` branch divergence (`46 files / +21,002 LOC` for `app/` only on `ult-desktop`)
- **Details:**
  1. `README.md:31` lists Qwen4-35B-A3B fidelity as `100% Flawless (cos=1.0000)` on the same row as W2_G128 2-bit cold-expert / cold-tail-pruned (`tau=0.14`) / QSA Top-2048 decode (`cos=1.0000` only measures chunked prefill prefix-cache parity vs uncached prefill, not 2-bit cold expert decode vs BF16).
  2. `README.md:32` claims `100% EXACT=True` for Nanbeige `DFlash2` despite `[CRITICAL-6]` (Quest page pollution on rejected drafts) and `[CRITICAL-5]` for LFM3 `--suffix-m5` past 256 tokens.
  3. `app/server/model_manager.py:362-404` embeds stale hardcoded `base_b1_tps_3060` numbers (`370.1`, `85.7`, `75.4`) and sets `n_kv_heads=4` for `nanbeige4.3-3b` (contradicting the 2-KV-head / 8-KV-head layouts used in `nanbeige_engine`).
- **Concrete Fix Spec:** Scoped fidelity footnotes in `README.md` separating prefix-cache parity from W2_G128 decode quality; sync `model_manager.py` catalog specs with verified engine configs; merge or document `ult-desktop` vs `main` clearly.

---

## Verification Pass (Post-Fix — 2026-12-18)

**Independent Hostile Re-Audit Result:** **13 / 13 FIXED & VERIFIED — FINAL SIGN-OFF: PASS** (initial pass caught 2 Rust Nanbeige gaps; both fixed and re-verified on disk)

### 1. Verification Table (All 6 CRITICAL + 7 HIGH Findings)

| ID | Severity | Track / File | Status | Verification Evidence |
|---|---|---|---|---|
| **CRITICAL-1** | CRITICAL | `app/server/ult_server.py`, `orchestrator.py` | **FIXED & VERIFIED** | `ALLOWED_ORIGINS` strictly allowlisted (`ult_server.py:157-176`); `_is_allowed_origin` enforced on all `/api/*` (`L189-192`) and all 3 WebSockets via `_enforce_ws_security` (`L904-950`); `/api/harness/terminal` & `run_command` disabled by default (`ULT_ALLOW_TERMINAL=0`) and use `shell=False` (`orchestrator.py:537-555`). |
| **CRITICAL-2** | CRITICAL | `app/server/vllm_manager.py` | **FIXED & VERIFIED** | `_build_serve_command` (`L324-408`) validates all args via regex/allowlists, uses direct argv on Linux, and passes `"$@"` positional args on WSL2 (zero `bash -lc` interpolation; hardcoded `/mnt/e/hf_cache` removed). |
| **CRITICAL-3** | CRITICAL | `rust_polyinfer/src/qwen4.rs` | **FIXED & VERIFIED** | `PleParallelPool::read_batch` (`L294-456`) allocates a fresh per-batch `Arc<PleBatchState>` with its own `next_idx`/`done_cnt`/`read_errors`, eliminating the straggler worker data race / UAF. |
| **CRITICAL-4** | CRITICAL | `rust_polyinfer/src/qwen4_mtp.rs` | **FIXED & VERIFIED** | Layer-1 PLE Engram added in `enqueue_verify_m3` (`L910-965`), batched `upload_ple_batch` (`L1260-1285`), `ckpt_ple_conv` snapshotted (`L960`) and restored on `n_acc < MTP_M` (`L1382-1384`), and `eng.prev_tokens` updated (`L1398-1400`). |
| **CRITICAL-5** | CRITICAL | `rust_polyinfer/src/lfm3.rs`, `lfm3_suffix_m5.rs`, `lfm3_suffix_m8.rs` | **FIXED & VERIFIED** | `lfm3.rs:902, 1036` allocates `num_sliding_blocks = 19` (`max_slid = 18` = `288` slots = `+32` headroom > `M=5`/`M=8`); `lfm3_suffix_m5.rs:1455, 1496, 1555` and `lfm3_suffix_m8.rs:637` (`slid_cap = 304`) all use the expanded ring. |
| **CRITICAL-6** | CRITICAL | `nanbeige_engine/` + `rust_polyinfer/src/nanbeige_dflash2.rs` | **FIXED & VERIFIED** | **Python** (`nanbeige_dflash2_engine.py:642, 1171, 1287`) and **Rust** (`nanbeige_dflash2.rs:2063-2091`) both execute post-commit 1-launch `quest_update_accepted_all_layers_kernel` across all 22 Quest layers over ONLY accepted tokens `[d_pos - n_acc .. d_pos - 1]` (zero pre-acceptance Quest pollution). |
| **HIGH-1** | HIGH | `rust_polyinfer/src/qwen4_mtp.rs` | **FIXED & VERIFIED** | `upload_tok_to` & `upload_ple_batch` (`L1224-1285`) now use a 96 KiB pinned mapped staging buffer (`stage_host`/`stage_dptr`); `d_pos` and `d_pos_mtp` use synchronous `memcpy_htod` (`L1351, L1407`). |
| **HIGH-2** | HIGH | `nanbeige_engine/nanbeige_fused_cycle_kernel.py` + `rust_polyinfer/src/nanbeige_dflash2.rs` | **FIXED & VERIFIED** | **Python** (`nanbeige_fused_cycle_kernel.py:193-265`) and **Rust** (`nanbeige_dflash2.rs:2039-2047`) match 11-arg ABI `(..., d_commit_meta, ring_cap, max_draft_ctx, eos_id)` with in-kernel `write_idx < ring_cap` bounds check, post-EOS guard, and `headroom = (u * BLOCK_SIZE).max(64)` (`L2295-2307`). |
| **HIGH-3** | HIGH | `app/server/model_manager.py` | **FIXED & VERIFIED** | `L344` now calls `eng.capture_graphs()` and threads `w2_bin_path` & `c2f_lm_head_path` from `state.local_path` / env vars (`L309-343`). |
| **HIGH-4** | HIGH | `rust_polyinfer/src/qwen4_mtp.rs` | **FIXED & VERIFIED** | Added `cur_pos + MTP_M >= eng.config.max_ctx` guard (`L1322`), `ckpt_b40_ring` snapshot/restore on `n_acc == 1` (`L1331-1333, L1388-1389`), and `blk.40` bonus-slot sync on `n_acc == 3` (`L1390-1395`). |
| **HIGH-5** | HIGH | `inference/kernels.py` | **FIXED & VERIFIED** | Both BF16 (`L458-508`) and INT8 (`L4080-4115`) `fused_qk_norm_partial_rope_kv_write_*` kernels replaced `if (tid >= half_d) return;` with `bool active = (tid < half_d);`, keeping all threads active across `warp_reduce_sum` and `__syncthreads()`. |
| **HIGH-6** | HIGH | `rust_polyinfer/src/qwen4.rs`, `qwen4_moe/qwen4_wave24_mtp_w2_turbo.py` | **FIXED & VERIFIED** | Both Rust (`qwen4.rs:381-409`) and Python (`qwen4_wave24_mtp_w2_turbo.py:185-208`) now loop `ReadFile` until `PLE_ROW_BYTES`, check `ok` & `nread`, zero affected rows on failure, and `close()` (`L245-266`) calls `shutdown(wait=True)` before closing `_win_handles`. |
| **HIGH-7** | HIGH | `app/server/model_manager.py` | **FIXED & VERIFIED** | `_allow_trust_remote_code` (`L251-256`) defaults `trust_remote_code=False` for all tokenizers/models unless explicitly opted in via request flag or `ULT_TRUST_REMOTE_CODE=1`. |

### 2. Audit of the 4 New Honest Audit JSON Files

| File | Verdict | Findings |
|---|---|---|
| `training/bench_results.json` & `bench_micro_results.json` | **PASS (Honest)** | Reports `base_params_M`, `actual_params_M`, and `trainable_params_M` separately and includes a fair iso-param `Dense AMP+AdamW (22.5M)` baseline (`53,837 tok/s`) alongside `Dense AMP+AdamW` (`15,095 tok/s`) and `FF-v3-Monarch-Adam` (`24,555 tok/s`). |
| `inference/lfm3_honest_audit_results.json`, `r2`, `lfm3_suffix_spec_results.json` | **PASS (Honest)** | Separates real 512/4K/16K needle-in-a-haystack (`exact_needle_pass: True`) from synthetic 128K KV bandwidth microbenchmark; explicitly verifies `HIGH-5` and `CRITICAL-5` (288-slot sliding ring). Minor: 1 code sample (`results[8].code.full_text`) had 6× `= None # This` comment repetition, honestly preserved in full text. |
| `qwen4_moe/qwen4_honest_audit_results.json` | **PASS (Honest)** | Reports real PPL, KL divergence, cosine similarity, and top-1 agreement across all 3 tiers (`tier1_exact_native` PPL `11.02`, `tier2_w2_exact_k8` cos `0.9569` / top1 `83.7%` / KL `0.128`, `tier3_lossy_speed` cos `0.9382` / top1 `75.9%` / KL `0.206` / `+11.18%` PPL). Zero hardcoded `"exact": True`. |
| `nanbeige_engine/nanbeige_honest_audit_results.json` | **PASS (Honest — flags real Q3_1 failure)** | `pure_q4_1` passes all 5 prompts (`stripped_len = 251..699`). On `hybrid_16l_q3_1`, `Direct_FibDP` collapses to whitespace (`stripped_len = 16`, `'   \n    # Your code here\n\n...'`), and the JSON **honestly marks it** `degeneration_passed: false, degeneration_reason: "whitespace_or_short_collapse(stripped_len=16<40)"` instead of hiding it. |

---

## AOT C++20/CUDA Rewrite Verification Pass (2026-12-18)

**Independent Hostile Re-Audit Verdict:** **PASS — 0 CRITICAL, 0 HIGH** (2 minor defensive nits: 1 MEDIUM, 1 LOW)

| Audit Area | Files Verified | Verdict | Findings |
|---|---|---|---|
| **1. Build & Core Headers** | `CMakeLists.txt`, `include/ult/core/{ult_types.h, ult_math.cuh, ult_ptx.cuh}`, `include/ult/ult_c_api.h` | **PASS** | Zero `--use_fast_math`, `/W4`, C++20/CUDA 20, `sm_86` SASS + `compute_86` PTX. All 11 quant block structs have exact `static_assert` sizes (`40, 36, 144, 176, 210, 82, 98, 110, 36, 20, 28`). `f32_to_bf16` explicitly guards NaN (`0x7FC0u`) and `+/-Inf`; `silu_exact` uses exact `expf`; full-mask `0xffffffffu` warp ops. |
| **2. Quantized Kernels (`ult_quant`)** | `csrc/quant/{q8_1_quant.cu, w4a16_lop3.cu, ggml_gemv.cu}` | **PASS** | `finite_or_zero()` NaN/Inf clamping on inputs, exact SiLU, zero `atomicAdd`, `clamped_row = min(global_row, out_features - 1)` for `N % 64 != 0` in `q4_1_tc_m8_bf16_kernel`, zero divergent `__syncthreads()`. |
| **3. Attention & MoE (`ult_attn`, `ult_moe`)** | `csrc/attn/{gqa_paged_splitk.cu, qsa_sparse_attn.cu}`, `csrc/moe/{moe_dispatch_reduce.cu, moe_prefill_tc.cu}` | **PASS** | All `128K` KV/pool/super-page offsets use `int64_t`; all early `return;` paths before `__syncthreads()` are 100% CTA-uniform; `qsa_idx_hier_stage1_kernel` guarantees the 16–19 most recent tail tokens are appended verbatim with zero duplicates; `mma.sync.aligned.m16n8k32` loads clamp `g_m < M` / `g_n < N` with zero-fill. *(LOW nit: `moe_prefill_tc.cu:49` can add `ult::finite_or_zero()` to match `q8_1_quant.cu`.)* |
| **4. Cooperative Megakernel (`ult_megakernel`)** | `csrc/megakernel/persistent_decode.cu`, `include/ult/megakernel/persistent_decode.cuh` | **PASS** | Deadlock-free `cudaLaunchCooperativeKernel` sized via `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`kPagedSmemBytes = 32 KiB <= 48 KiB`); all CTAs reach outer `grid.sync()`. *(MEDIUM defensive nit: `persistent_decode.cu:189, 299` forces `tile_rows=1`/`tile_pairs=1` if `row_bytes > 16384` or `pair_bytes > 16384`; safe for all 1B–35B models with `dim_k <= 8192`, but host validation should reject `dim_k > 16384` for SwiGLU / `> 32768` for GEMV.)* |
| **5. Python/Rust Bindings & MEDIUM-2/3 Fixes** | `python/ult/{config.py, ops.py}`, `rust_polyinfer/src/{ult_aot.rs, qwen4_bpe.rs}`, `training/flashfactor/linear.py` | **PASS** | Zero hardcoded `E:\` paths in `python/ult/` (pure env + platform defaults). `ops.py` and `ult_aot.rs` match `ult_c_api.h` / `ult_types.h` byte-for-byte. **MEDIUM-2 FIXED** (`qwen4_bpe.rs`: `to_ascii_lowercase()`, Unicode `is_alphabetic()`, longest-first `specials.sort_by`, 256-bit `special_first_byte` bitmap). **MEDIUM-3 FIXED** (`training/flashfactor/linear.py:126-146`: unbiased defensive Horvitz-Thompson importance sampling `p_i = 0.5 * score_i/E + 0.5/N`, `w_i = 1/(k_tok * p_i)`). |

---

## AOT SOTA Optimization Round 2 Verification Pass (2026-12-18)

**Independent Hostile Re-Audit Verdict:** **PASS — 0 CRITICAL, 0 HIGH, 0 MEDIUM, 0 LOW** *(Both Round 1 defensive nits CLOSED & VERIFIED)*

| Area | Files Verified | Verdict | Key Verification Evidence |
|---|---|---|---|
| **1. PTX `L2::256B` Helper** | `include/ult/core/ult_ptx.cuh:36-42` | **PASS** | `cp_async_cg_16_l2_256` properly guarded under `__CUDA_ARCH__ >= 800` with `"memory"` clobber and generic-to-shared address conversion. |
| **2. GGML / W2 GEMV & SwiGLU** | `csrc/quant/ggml_gemv.cu:168-478` | **PASS** | `gemv_iq2_s_kernel` caches `s_grid[1024]` cooperatively before `__syncthreads()`; `gemv_w2_g128_v3_smallk_kernel` (`L393-426`) keeps all 32 lanes active across `__shfl_xor_sync(0xffffffffu, acc, 4/2/1, 8)` (zero divergence UB for `N % 16 != 0`); `gemv_w2_g128_v3_swiglu_kernel` uses exact `silu_exact` and `int64_t` offsets. |
| **3. W4A16 LOP3 & Q4_1 TC `cp.async`** | `csrc/quant/w4a16_lop3.cu:144-420` | **PASS** | `s_x[2][8][8]` (`288 B/row`, `288 % 16 == 0`) & `s_w[2][4][16][8]` (`160 B/row`, `160 % 16 == 0`) are `alignas(16)`; GMEM guard verifies `(weights & 15) == 0 && (activations & 15) == 0 && (n_g32 & 3) == 0` (row strides `80 B` and `144 B`, exact 16B multiples); clean sync fallback when unaligned or partial tile; `w4a16_lop3_gate_up_swiglu_bf16_kernel` uses exact `silu_exact`. |
| **4. MoE TC Prefill (`BM=64, BN=128, BK=128`)** | `csrc/moe/moe_prefill_tc.cu:35-560` | **PASS** | **Round 1 LOW nit CLOSED:** `L49` now wraps `bf16_to_f32` in `ult::finite_or_zero()`. 2-stage `cp.async.cg.L2::256B` uses 16B-aligned `sm_a[2][64][4]` (`144 B`) & `sm_b[2][128][4]` (`80 B`, total `38.0 KiB <= 48 KiB`). Packed BF16x2 epilogue (`L334-351, L539-556`) guards both `out_n1 < N` and `((out_m * N + out_n0) & 1) == 0` with scalar fallback for odd `N` / odd row offsets. |
| **5. MoE Dispatch & Router** | `csrc/moe/moe_dispatch_reduce.cu:56-218` | **PASS** | `warp_quantize_q8_1` applies `ult::finite_or_zero()` and 32-bit packed `qs` stores at 4B-aligned offsets (`lane & 3 == 0`); `moe_topk_route_f32_kernel` register-resident `E <= 256` fast path (`L112-204`) eliminates global re-reads with zero divergent `__syncthreads()`. |
| **6. Persistent Decode Megakernel** | `csrc/megakernel/persistent_decode.cu:179-349` | **PASS** | **Round 1 MEDIUM nit CLOSED:** `row_bytes > kPageBytes` (`L180-205`) and `pair_bytes > kPageBytes` (`L315-349`) cleanly fall back to direct global `ldg_u4` streaming with zero SMEM overflow; `kActCacheElems = 4096` (`8 KiB` static + `32 KiB` dynamic = `40 KiB <= 48 KiB`); Marlin LOP3 inner loop & `grid.sync()` remain deadlock-free. |
| **7. Bindings & ABI Parity** | `python/ult/ops.py`, `rust_polyinfer/src/ult_aot.rs` | **PASS** | New symbols (`ult_quant_gemv_w2_g128_swiglu`, `ult_moe_prefill_tc_q4_1`, `ult_moe_prefill_tc_w2_g128`) match C headers byte-for-byte across Python `ctypes` and Rust FFI. |
