import Formal.Common

/-!
  SpeculativeTreeCascade.lean — Formal invariants for v0.2.1 Ult-Pulse:
  Tree-Masked ShortConv + Depth-RoPE GQA + Alias-Free Ascending KV Compaction
  + Lossless Tree Greedy Verification Equivalence.
-/

namespace Ult.Formal.SpeculativeTreeCascade

open Ult.Formal.Common

/-- A topological speculative tree has root 0 (parent = -1) and 0 <= parent(m) < m for m > 0. -/
def ValidTree (M : Nat) (parent : Nat → Int) : Prop :=
  M ≥ 1 ∧ parent 0 = -1 ∧ ∀ m, 0 < m → m < M → (0 : Int) ≤ parent m ∧ parent m < Int.ofNat m

/-- A winning root-to-leaf path of length k <= M starts at node 0 and strictly increases indices. -/
def IsWinningPath (M k : Nat) (winPath : Nat → Nat) : Prop :=
  1 ≤ k ∧ k ≤ M ∧ winPath 0 = 0 ∧ (∀ d, d + 1 < k → winPath d < winPath (d + 1))

/-- Crucial Alias-Free Compaction Lemma: any strictly increasing path satisfies winPath[d] >= d. -/
theorem win_path_ge_index (M k : Nat) (winPath : Nat → Nat)
    (hp : IsWinningPath M k winPath) :
    ∀ d, d < k → winPath d ≥ d := by
  intro d hd
  induction d with
  | zero =>
    have h0 := hp.2.2.1
    omega
  | succ n ih =>
    have hlt := hp.2.2.2 n hd
    have hprev := ih (by omega)
    omega

/-- In-place ascending KV cache copy (dst = base + d, src = base + winPath[d]) never reads a slot
    that was already overwritten by an earlier step d' < d. -/
theorem kv_compact_ascending_alias_free (base M k : Nat) (winPath : Nat → Nat)
    (hp : IsWinningPath M k winPath) (d' d : Nat)
    (hdd : d' < d) (hd : d < k) :
    base + d' < base + winPath d := by
  have hge := win_path_ge_index M k winPath hp d hd
  omega

/-- Tree ancestor mask bit j is safe for slot index j < 8 (fits in uint8_t). -/
theorem tree_anc_mask_fits_u8 (m : Nat) (hm : m < 8) :
    (1 <<< m) < 256 := by
  revert m hm
  decide

/-- Depth of any child in a ValidTree strictly exceeds parent depth and stays bounded by node index. -/
theorem tree_depth_le_index (M : Nat) (parent : Nat → Int) (depth : Nat → Nat)
    (ht : ValidTree M parent)
    (hd0 : depth 0 = 0)
    (hstep : ∀ m, 0 < m → m < M → depth m = depth (parent m).toNat + 1) :
    ∀ m, m < M → depth m ≤ m := by
  intro m hm
  induction m using Nat.strongRecOn with
  | _ m ih =>
    cases m with
    | zero =>
      omega
    | succ n =>
      have hpos : 0 < n + 1 := by omega
      have hp := ht.2.2 (n + 1) hpos hm
      have hp_lt : parent (n + 1) < ((n + 1 : Nat) : Int) := hp.2
      have hpt : (parent (n + 1)).toNat < n + 1 := by omega
      have hrec := ih (parent (n + 1)).toNat hpt (by omega)
      have hs := hstep (n + 1) hpos hm
      omega

/-- Ring-buffer commit slot for winning step d at basePos is always in [0, histLen). -/
theorem tree_conv_commit_slot_in_bounds (basePos d histLen : Nat) (hh : histLen > 0) :
    (basePos + d) % histLen < histLen :=
  Nat.mod_lt (basePos + d) hh

/-- Lossless Tree Greedy Verification Equivalence:
    If every node along the winning path matches the target model's exact greedy argmax of its parent,
    then the committed sequence [root, tok(p1), ..., tok(p_{k-1}), argmax(p_{k-1})] is bit-for-bit
    identical to sequential autoregressive greedy decoding. -/
theorem verifyTree_exact_step_equivalence
    (SeqOracle : Nat → Nat)
    (tok argmaxAt : Nat → Nat)
    (winPath : Nat → Nat)
    (k : Nat)
    (hk : k ≥ 1)
    (hroot : tok (winPath 0) = SeqOracle 0)
    (hchild : ∀ d, d + 1 < k → tok (winPath (d + 1)) = argmaxAt (winPath d))
    (horacle : ∀ d, d < k → tok (winPath d) = SeqOracle d → argmaxAt (winPath d) = SeqOracle (d + 1)) :
    (∀ d, d < k → tok (winPath d) = SeqOracle d) ∧ argmaxAt (winPath (k - 1)) = SeqOracle k := by
  have hall : ∀ d, d < k → tok (winPath d) = SeqOracle d := by
    intro d hd
    induction d with
    | zero => exact hroot
    | succ n ih =>
      have hprev := ih (by omega)
      have hc := hchild n hd
      have ho := horacle n (by omega) hprev
      omega
  constructor
  · exact hall
  · have hlast := hall (k - 1) (by omega)
    have ho := horacle (k - 1) (by omega) hlast
    have hk_eq : k - 1 + 1 = k := by omega
    rw [hk_eq] at ho
    exact ho

/-- Any valid child chain starting at root 0 in a ValidTree is automatically a strictly increasing
    IsWinningPath (hence alias-free under ascending in-place KV compaction). -/
theorem valid_tree_child_chain_is_winning_path
    (M k : Nat) (parent : Nat → Int) (winPath : Nat → Nat)
    (ht : ValidTree M parent)
    (hk1 : 1 ≤ k) (hk2 : k ≤ M)
    (h0 : winPath 0 = 0)
    (hchain : ∀ d, d + 1 < k → winPath (d + 1) < M ∧ parent (winPath (d + 1)) = Int.ofNat (winPath d)) :
    IsWinningPath M k winPath := by
  refine ⟨hk1, hk2, h0, ?_⟩
  intro d hd
  have ⟨hchild_lt, hpar_eq⟩ := hchain d hd
  have hpos : 0 < winPath (d + 1) := by
    cases hw : winPath (d + 1) with
    | zero =>
      rw [hw, ht.2.1] at hpar_eq
      change (-1 : Int) = ((winPath d : Nat) : Int) at hpar_eq
      omega
    | succ _ => omega
  have hp := (ht.2.2 (winPath (d + 1)) hpos hchild_lt).2
  rw [hpar_eq] at hp
  change ((winPath d : Nat) : Int) < ((winPath (d + 1) : Nat) : Int) at hp
  omega

end Ult.Formal.SpeculativeTreeCascade
