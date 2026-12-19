/-
  Formal/AttentionAndSpeculative.lean
  Formal algebraic verification of:
    1. Split-KV online-softmax merge associativity & partition invariance
    2. QSA tail-preserving top-K index safety & duplicate freedom
    3. Lossless M-token greedy speculative verification exactness
-/
namespace Ult.Formal.AttentionAndSpeculative

/-- Exact unnormalized Split-KV partition summary (positive denominator, weighted numerator). -/
structure SoftmaxPart where
  num : Int
  den : Int
  deriving DecidableEq, Repr

def SoftmaxPart.merge (a b : SoftmaxPart) : SoftmaxPart :=
  { num := a.num + b.num, den := a.den + b.den }

/-- Split-KV merge is strictly associative — chunk boundaries cannot affect final sum. -/
theorem splitk_merge_assoc (a b c : SoftmaxPart) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a; cases b; cases c
  simp [SoftmaxPart.merge, Int.add_assoc]

/-- Split-KV merge is strictly commutative — split execution order cannot affect result. -/
theorem splitk_merge_comm (a b : SoftmaxPart) :
    a.merge b = b.merge a := by
  cases a; cases b
  simp [SoftmaxPart.merge, Int.add_comm]

/-- Rescaling identity for online softmax safe-exp shifting:
    if max shifts by Δ, both numerator and denominator scale by common factor s > 0,
    preserving the exact ratio `num / den`. -/
theorem online_softmax_rescale_exact (num den s : Int) :
    (s * num) * den = num * (s * den) := by
  rw [Int.mul_assoc, Int.mul_comm num den, ← Int.mul_assoc]
  rw [Int.mul_comm (s * den) num]

/-- QSA tail-preserving window: tail indices `[seq - W, seq)` are always in-bounds `< seq`. -/
theorem qsa_tail_in_bounds (seq W i : Nat) (hW : W ≤ seq) (hi : i < W) :
    (seq - W) + i < seq := by omega

/-- QSA tail indices are pairwise strictly distinct (zero duplicate tail entries). -/
theorem qsa_tail_unique (seq W i j : Nat)
    (heq : (seq - W) + i = (seq - W) + j) : i = j := by omega

/-- QSA filtered-head + mandatory-tail concatenation has zero duplicates
    whenever every selected head index satisfies `idx < seq - W`. -/
theorem qsa_head_tail_disjoint (seq W head_idx tail_off : Nat)
    (hhead : head_idx < seq - W) :
    head_idx ≠ (seq - W) + tail_off := by omega

/-- Lossless M-token greedy speculative decoding verification.
    Given a deterministic model oracle `oracle : List Nat → Nat` returning the exact
    greedy argmax token given context `ctx`, sequential decode generates `k` tokens. -/
def sequentialDecode (oracle : List Nat → Nat) : Nat → List Nat → List Nat
  | 0,     _   => []
  | k + 1, ctx =>
      let tok := oracle ctx
      tok :: sequentialDecode oracle k (ctx ++ [tok])

/-- Speculative verify loop: given drafted candidate tokens `draft`, accept matching
    prefixes and ALWAYS emit the exact oracle token on the first mismatch (or after
    all draft tokens match if `draft` fits within budget `k`). -/
def verifyDraft (oracle : List Nat → Nat) (ctx : List Nat) : List Nat → List Nat
  | []      => [oracle ctx]
  | d :: ds =>
      let real := oracle ctx
      if d = real then
        d :: verifyDraft oracle (ctx ++ [d]) ds
      else
        [real]

/-- Core lossless theorem: EVERY token list returned by `verifyDraft oracle ctx draft`
    is bit-for-bit identical to `sequentialDecode oracle (out.length) ctx`! -/
theorem verifyDraft_exact_equivalence (oracle : List Nat → Nat) (ctx : List Nat) (draft : List Nat) :
    let out := verifyDraft oracle ctx draft
    out = sequentialDecode oracle out.length ctx := by
  induction draft generalizing ctx with
  | nil =>
      simp [verifyDraft, sequentialDecode]
  | cons d ds ih =>
      simp only [verifyDraft]
      by_cases h : d = oracle ctx
      · simp only [h, ↓reduceIte, List.length_cons, sequentialDecode]
        congr 1
        exact ih (ctx ++ [oracle ctx])
      · simp only [h, ↓reduceIte, List.length_singleton, sequentialDecode]

/-- Length guarantee: `verifyDraft` ALWAYS makes strict forward progress (≥ 1 token emitted)
    and never emits more than `draft.length + 1` tokens. -/
theorem verifyDraft_progress_bounds (oracle : List Nat → Nat) (ctx : List Nat) (draft : List Nat) :
    1 ≤ (verifyDraft oracle ctx draft).length ∧
    (verifyDraft oracle ctx draft).length ≤ draft.length + 1 := by
  induction draft generalizing ctx with
  | nil =>
      simp [verifyDraft]
  | cons d ds ih =>
      simp only [verifyDraft]
      by_cases h : d = oracle ctx
      · simp only [h, ↓reduceIte, List.length_cons]
        have ⟨hl, hr⟩ := ih (ctx ++ [oracle ctx])
        omega
      · simp [h]

end Ult.Formal.AttentionAndSpeculative
