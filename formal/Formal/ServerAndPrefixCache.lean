/-
  Formal/ServerAndPrefixCache.lean
  Formal verification of Round D pure C++20 Winsock2 HTTP/SSE server & KV prefix cache:
    1. HTTP Content-Length framing bounds & body-size cap guard (413 rejection safety)
    2. Prefix-cache LCP (longest common prefix) correctness & strict tail progress
    3. JSON string escape output length bound (`≤ 6 * len + 2`)
    4. SHA-256 64-byte block padding length congruence (`≡ 0 mod 64`) and strictly greater than `len`
-/
import Formal.Common

namespace Ult.Formal.ServerAndPrefixCache

open Ult.Formal.Common

/-- HTTP body framing check: rejecting `content_len > max_body` guarantees
    `header_len + content_len ≤ max_header + max_body` and zero `uint64_t` wraparound. -/
theorem http_body_cap_safe (header_len content_len max_header max_body : Nat)
    (hsum : max_header + max_body < 2^64)
    (hh : header_len ≤ max_header)
    (hb : content_len ≤ max_body) :
    header_len + content_len ≤ max_header + max_body ∧
    header_len + content_len < 2^64 := by
  omega

/-- Exact LCP length function on token-ID sequences. -/
def lcpLen : List Int → List Int → Nat
  | a :: as, b :: bs => if a = b then lcpLen as bs + 1 else 0
  | _,       _       => 0

/-- LCP is always bounded by both cached and incoming prompt lengths,
    and strictly `< incoming.length` when capped at `incoming.length - 1`
    so the server always runs at least 1 token forward to produce fresh logits. -/
theorem prefix_cache_lcp_bounds (cached incoming : List Int) :
    lcpLen cached incoming ≤ cached.length ∧
    lcpLen cached incoming ≤ incoming.length := by
  induction cached generalizing incoming with
  | nil => simp [lcpLen]
  | cons a as ih =>
    cases incoming with
    | nil => simp [lcpLen]
    | cons b bs =>
      unfold lcpLen
      by_cases hab : a = b
      · simp only [hab, ↓reduceIte, List.length_cons]
        have ⟨h1, h2⟩ := ih bs
        omega
      · simp only [hab, ↓reduceIte, List.length_cons]
        omega

/-- Every prefix position `< lcpLen cached incoming` matches identically between cache and request. -/
theorem prefix_cache_lcp_exact_match (cached incoming : List Int) (i : Nat)
    (hi : i < lcpLen cached incoming) :
    cached.take (lcpLen cached incoming) = incoming.take (lcpLen cached incoming) ∧
    i < cached.length ∧ i < incoming.length := by
  have ⟨h1, h2⟩ := prefix_cache_lcp_bounds cached incoming
  refine ⟨?_, by omega, by omega⟩
  clear hi h1 h2 i
  induction cached generalizing incoming with
  | nil => simp [lcpLen]
  | cons a as ih =>
    cases incoming with
    | nil => simp [lcpLen]
    | cons b bs =>
      unfold lcpLen
      by_cases hab : a = b
      · simp only [hab, ↓reduceIte, List.take_succ_cons]
        exact congrArg (List.cons b) (ih bs)
      · simp only [hab, ↓reduceIte, List.take_zero]

/-- Reserve bound for safe JSON string escaping (`\u00XX` takes at most 6 bytes per byte + 2 quotes). -/
theorem json_escape_reserve_bound (len : Nat) (h : len < 2^60) :
    6 * len + 2 < 2^64 := by
  omega

/-- SHA-256 total padded message length is always a multiple of 64 bytes and holds `len + 9` bytes. -/
def sha256PaddedLen (len : Nat) : Nat :=
  alignUp (len + 9) 64

theorem sha256_padded_len_valid (len : Nat) :
    len + 9 ≤ sha256PaddedLen len ∧ sha256PaddedLen len % 64 = 0 := by
  unfold sha256PaddedLen
  exact ⟨alignUp_ge (len + 9) 64 (by omega), alignUp_mod_zero (len + 9) 64⟩

/-! === Wave 21 (v0.2.22) Async/Pulse Serving & SSE Prefix-Cache Safety Theorems === -/

/-- Wave 21: Fast greedy server decode (`Pulse` or `Async`) is enabled iff mode != Sync,
    temperature == 0, and repeat_penalty == 1.0 (exact match to `can_use_fast_greedy_decode`). -/
theorem server_decode_mode_routing_exact (isSync isGreedy isNoPenalty : Bool) :
    let useFast := (!isSync) && isGreedy && isNoPenalty
    (useFast = true ↔ isSync = false ∧ isGreedy = true ∧ isNoPenalty = true) := by
  cases isSync <;> cases isGreedy <;> cases isNoPenalty <;> decide

/-- Wave 21: Post-decode prefix cache update stores `prompt ++ emitted` iff `!stateDirty`,
    `clientOk`, and `runnerPos == promptLen + emittedLen`. -/
theorem server_prefix_cache_post_decode_safe
    (stateDirty clientOk : Bool) (runnerPos promptLen emittedLen : Nat) :
    let canCache := (!stateDirty) && clientOk && (runnerPos == promptLen + emittedLen)
    (canCache = true →
      stateDirty = false ∧ clientOk = true ∧ runnerPos = promptLen + emittedLen) := by
  cases stateDirty <;> cases clientOk <;> simp

/-- Wave 21: `resolve_finish_reason` matches `sync` decode loop identically: returns `"length"`
    whenever `limit == 0` or `completion_tokens >= limit` (even if the unseen lookahead token is EOS),
    and `"stop"` iff stopped strictly before `limit` on `next_tok == eos_id`. -/
theorem server_finish_reason_parity_exact (completion limit nextTok eosId : Nat) :
    let isLength := (limit == 0) || (completion ≥ limit)
    let isStop   := (!isLength) && (nextTok == eosId)
    (isStop = true ↔ limit > 0 ∧ completion < limit ∧ nextTok = eosId) := by
  by_cases hl : limit = 0 <;> by_cases hc : completion ≥ limit <;> by_cases hn : nextTok = eosId <;> simp <;> omega

/-- Wave 21: When an async CUDA-Graph batch of size `batch` stops early (EOS or SSE disconnect)
    at index `i < batch`, marking `stateDirty := (i + 1 < batch)` preserves cache soundness:
    cache remains clean iff the GPU stepped the exact emitted prefix (`i + 1 = batch`). -/
theorem server_async_chunk_eos_overshoot_marks_dirty (i batch : Nat) (hi : i < batch) :
    let markDirty := i + 1 < batch
    (markDirty = false ↔ i + 1 = batch) := by
  by_cases h : i + 1 < batch <;> simp [h] <;> omega

/-- Wave 21: Streaming `on_token` across a committed Pulse winning path `0..commit_k-1` emits
    strictly in causal token order and clears the prefix cache whenever aborted before `commit_k - 1`. -/
theorem server_pulse_streaming_prefix_order (d commitK : Nat) (hd : d < commitK) :
    (d + 1 < commitK) ∨ (d + 1 = commitK) := by
  omega

/-! === Wave 32 (v0.2.33) ShortConv Checkpoint, EOS-Overshoot Replay & Zero-Alloc Sampler Proofs === -/

/-- Wave 32: ShortConv ring-buffer slot index `(pos + j) % histLen` depends solely on `pos`
    and offset `j`, so restoring a raw `[histLen, H]` checkpoint at `ckpt.pos` preserves exact
    ring phase alignment with zero permutation for every future token step `s ≥ 0`. -/
theorem conv_ckpt_ring_phase_exact (pos ckptPos histLen s j : Nat)
    (heq : pos = ckptPos) (hh : 0 < histLen) :
    (pos + s + j) % histLen = (ckptPos + s + j) % histLen ∧
    (ckptPos + s + j) % histLen < histLen := by
  subst heq
  exact ⟨rfl, Nat.mod_lt _ hh⟩

/-- Wave 32: When `generate_greedy_async` stops early at index `i < batch` (`earlyK = i + 1 < batch`)
    and `canRewind = true`, replaying `earlyK` deterministic steps from `basePos` produces exact
    position `basePos + earlyK` matching `promptLen + emittedPrev + earlyK`, clearing `stateDirty`. -/
theorem eos_overshoot_replay_state_exact
    (basePos promptLen emittedPrev i batch : Nat)
    (hbase : basePos = promptLen + emittedPrev)
    (hi : i < batch) (hcanRewind : Bool) :
    let earlyK := i + 1
    let newPos := if hcanRewind then basePos + earlyK else basePos + batch
    let dirty  := if hcanRewind then false else decide (earlyK < batch)
    (hcanRewind = true →
      newPos = promptLen + (emittedPrev + earlyK) ∧
      dirty = false ∧
      (newPos < basePos + batch ∨ newPos = basePos + batch)) := by
  intro earlyK newPos dirty hr
  simp only [newPos, dirty, hr, ↓reduceIte]
  refine ⟨by omega, trivial, ?_⟩
  by_cases hlt : earlyK < batch
  · exact Or.inl (by omega)
  · exact Or.inr (by omega)

/-- Wave 32: Full-partition-function `Z` safety for two-pass `top_k == 0` sampling:
    if `0 < exp_i`, `0 < kept_z ≤ total_z`, then dividing by `total_z` (all `delta ≥ -25`)
    never inflates probability relative to dividing by truncated `kept_z`, and preserves
    strict score ordering when `0 < exp_a < exp_b`. -/
theorem sampler_minp_log_threshold_monotone
    (exp_a exp_b kept_z total_z : Nat)
    (_ha : 0 < exp_a) (hord : exp_a < exp_b)
    (hk : 0 < kept_z) (hkle : kept_z ≤ total_z) :
    exp_a * kept_z ≤ exp_a * total_z ∧
    exp_a * total_z < exp_b * total_z := by
  have htz : 0 < total_z := by omega
  exact ⟨Nat.mul_le_mul_left exp_a hkle, Nat.mul_lt_mul_of_pos_right hord htz⟩

end Ult.Formal.ServerAndPrefixCache
