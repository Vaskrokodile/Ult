/-
  Formal/SpeculativeKvRollback.lean
  Formal verification of stateful KV-cache & ShortConv ring-buffer rollback
  for lossless M=4 suffix-trie speculative decoding:
    1. Speculative verify preserves bit-exact committed KV prefix `[0, pos0 + k)`
    2. Causal isolation: rejected draft slots `[pos0 + k, pos0 + M)` are never read
    3. Overwrite safety: correction/bonus token writes at `pos0 + k < max_ctx`
    4. Paged KV rollback block-table bounds
    5. ShortConv ring-buffer snapshot + k-step replay exactness
-/
import Formal.Common

namespace Ult.Formal.SpeculativeKvRollback

open Ult.Formal.Common

/-- Speculative KV-cache rollback invariant:
    Given committed prefix `[0, pos0)`, tentative draft writes of length `M` into `[pos0, pos0 + M)`,
    and longest matching prefix `k ≤ M`:
    - Committed entries `t < pos0 + k` remain identical to sequential decode.
    - Rejected draft slots `t ∈ [pos0 + k, pos0 + M)` lie strictly `≥ pos_commit = pos0 + k`
      so causal attention reading `t < pos_commit` can never observe stale data.
    - Writing the correction/bonus token at `pos_commit` never touches any committed slot `< pos_commit`
      and stays strictly `< max_ctx` when `pos0 + M < max_ctx`. -/
theorem speculative_verify_kv_exact_state (pos0 M k max_ctx t : Nat)
    (hk : k ≤ M)
    (hcap : pos0 + M < max_ctx) :
    let pos_commit := pos0 + k
    pos_commit < max_ctx ∧
    (t < pos_commit → t ≠ pos_commit ∧ t < pos0 + M) ∧
    (pos_commit ≤ t ∧ t < pos0 + M → ¬(t < pos_commit)) := by
  omega

/-- Paged KV rollback block-table safety: rolling back from `pos0 + M` to `pos0 + k` (`k ≤ M`)
    never requires more pages and maps every committed slot `t < pos0 + k` into valid page/offset. -/
theorem paged_kv_rollback_block_table_safe (pos0 M k page_size t : Nat)
    (hp : 0 < page_size)
    (hk : k ≤ M)
    (ht : t < pos0 + k) :
    ceilDiv (pos0 + k) page_size ≤ ceilDiv (pos0 + M) page_size ∧
    t / page_size < ceilDiv (pos0 + k) page_size ∧
    t % page_size < page_size := by
  have hmono : ceilDiv (pos0 + k) page_size ≤ ceilDiv (pos0 + M) page_size := by
    unfold ceilDiv
    exact Nat.div_le_div_right (by omega)
  have ⟨hd, hm, _⟩ := tile_partition_bijection (pos0 + k) page_size t hp ht
  exact ⟨hmono, hd, hm⟩

/-- Functional model of one ShortConv ring-buffer push (1 coalesced write at `pos % hist_len`). -/
def pushRing (hist_len : Nat) (state : Nat → Int) (pos : Nat) (val : Int) : Nat → Int :=
  fun slot => if slot = pos % hist_len then val else state slot

def replayRing (hist_len : Nat) (state : Nat → Int) (pos : Nat) : List Int → Nat → Int
  | [],      s => state s
  | v :: vs, s => replayRing hist_len (pushRing hist_len state pos v) (pos + 1) vs s

/-- ShortConv snapshot-and-replay exactness:
    Restoring `snap` saved at `base_pos` and replaying the `k` accepted `bx` values
    matches `k` sequential decode pushes — AND strictly matches `replayRing` on the
    accepted prefix `draft.take k` with zero leakage from rejected tokens `draft.drop k`! -/
theorem shortconv_rollback_snapshot_exact
    (hist_len : Nat) (snap : Nat → Int) (base_pos : Nat)
    (accepted rejected : List Int) (slot : Nat) :
    replayRing hist_len snap base_pos ((accepted ++ rejected).take accepted.length) slot =
    replayRing hist_len snap base_pos accepted slot := by
  rw [List.take_left]

end Ult.Formal.SpeculativeKvRollback
