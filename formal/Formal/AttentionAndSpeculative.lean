/-
  Formal/AttentionAndSpeculative.lean
  Formal algebraic verification of:
    1. Exact `Rat`-backed Split-KV online-softmax (`FlashSoftmaxPart`):
       strict associativity, commutativity, empty-split monoid, Stage-1==Stage-2
       equivalence, and unscaled ratio invariance
    2. QSA tail-preserving top-K index safety & duplicate freedom
    3. Lossless M-token greedy speculative verification exactness
-/
import Formal.Common

namespace Ult.Formal.AttentionAndSpeculative

open Ult.Formal.Common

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
  simp only [SoftmaxPart.merge, Int.add_assoc]

/-- Split-KV merge is strictly commutative — split execution order cannot affect result. -/
theorem splitk_merge_comm (a b : SoftmaxPart) :
    a.merge b = b.merge a := by
  cases a; cases b
  simp only [SoftmaxPart.merge, Int.add_comm]

/-- Exact dyadic Split-KV online-softmax accumulator matching `gqa_paged_splitk`:
    - `num = ∑_t 2^(s_t - maxExp) * v_t`
    - `den = ∑_t 2^(s_t - maxExp)`
    Rescaling onto `m = max a.maxExp b.maxExp` multiplies `a` by `2^(a.maxExp - m)`
    and `b` by `2^(b.maxExp - m)`, preserving exact unscaled values `num * 2^maxExp`. -/
structure FlashSoftmaxPart where
  maxExp : Int
  num    : Rat
  den    : Rat
  deriving DecidableEq, Repr

def FlashSoftmaxPart.merge (a b : FlashSoftmaxPart) : FlashSoftmaxPart :=
  let m  := max a.maxExp b.maxExp
  let wa := exp2Rat (a.maxExp - m)
  let wb := exp2Rat (b.maxExp - m)
  { maxExp := m
  , num    := a.num * wa + b.num * wb
  , den    := a.den * wa + b.den * wb }

private theorem rat_merge_assoc_scalar (na nb nc : Rat) (ea eb ec : Int) :
    (na * exp2Rat (ea - max ea eb) + nb * exp2Rat (eb - max ea eb)) *
      exp2Rat (max ea eb - max (max ea eb) ec) +
    nc * exp2Rat (ec - max (max ea eb) ec) =
    na * exp2Rat (ea - max ea (max eb ec)) +
    (nb * exp2Rat (eb - max eb ec) + nc * exp2Rat (ec - max eb ec)) *
      exp2Rat (max eb ec - max ea (max eb ec)) := by
  have hm : max (max ea eb) ec = max ea (max eb ec) := by omega
  rw [hm, Rat.add_mul, Rat.add_mul,
      Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc,
      exp2Rat_sub_cancel, exp2Rat_sub_cancel, exp2Rat_sub_cancel, exp2Rat_sub_cancel,
      Rat.add_assoc]

/-- Exact structural associativity of online-softmax merge across arbitrary max exponents. -/
theorem flash_merge_assoc (a b c : FlashSoftmaxPart) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a with | mk ea na da =>
  cases b with | mk eb nb db =>
  cases c with | mk ec nc dc =>
  simp only [FlashSoftmaxPart.merge]
  have hm : max (max ea eb) ec = max ea (max eb ec) := by omega
  have h1 := rat_merge_assoc_scalar na nb nc ea eb ec
  have h2 := rat_merge_assoc_scalar da db dc ea eb ec
  rw [hm] at h1 h2 ⊢
  congr 1

private theorem rat_add_pos {x y : Rat} (hx : 0 < x) (hy : 0 < y) : 0 < x + y := by
  have h1 : x + 0 < x + y := (Rat.add_lt_add_left).mpr hy
  rw [Rat.add_zero] at h1
  exact Std.lt_trans hx h1

private theorem rat_ne_of_pos {x : Rat} (hx : 0 < x) : x ≠ 0 := by
  intro h
  rw [h] at hx
  exact (Rat.lt_irrefl (a := (0 : Rat))) hx

private theorem rat_mul_div_mul_cancel (N D k : Rat) (hD : D ≠ 0) (hk : k ≠ 0) :
    (N * k) / (D * k) = N / D := by
  have hDk : D * k ≠ 0 := by
    intro h
    have : D = 0 := by
      calc D = D * 1 := by rw [Rat.mul_one]
        _ = D * (k * k⁻¹) := by rw [Rat.mul_inv_cancel k hk]
        _ = (D * k) * k⁻¹ := by rw [← Rat.mul_assoc]
        _ = 0 * k⁻¹ := by rw [h]
        _ = 0 := by rw [Rat.zero_mul]
    exact hD this
  have hcross : (N * k) * D = N * (D * k) := by
    rw [Rat.mul_assoc, Rat.mul_comm k D, ← Rat.mul_assoc]
  calc (N * k) / (D * k)
      = ((N * k) / (D * k)) * (D * D⁻¹) := by rw [Rat.mul_inv_cancel D hD, Rat.mul_one]
    _ = (((N * k) * (D * k)⁻¹) * D) * D⁻¹ := by rw [Rat.div_def, ← Rat.mul_assoc]
    _ = (((N * k) * D) * (D * k)⁻¹) * D⁻¹ := by rw [Rat.mul_assoc (N * k), Rat.mul_comm (D * k)⁻¹ D, ← Rat.mul_assoc]
    _ = ((N * (D * k)) * (D * k)⁻¹) * D⁻¹ := by rw [hcross]
    _ = (N * ((D * k) * (D * k)⁻¹)) * D⁻¹ := by rw [Rat.mul_assoc N]
    _ = (N * 1) * D⁻¹ := by rw [Rat.mul_inv_cancel (D * k) hDk]
    _ = N / D := by rw [Rat.mul_one, ← Rat.div_def]

theorem flash_merge_comm (a b : FlashSoftmaxPart) :
    a.merge b = b.merge a := by
  cases a with | mk ea na da =>
  cases b with | mk eb nb db =>
  simp only [FlashSoftmaxPart.merge]
  have hm : max ea eb = max eb ea := by omega
  rw [hm]
  congr 1 <;> rw [Rat.add_comm]

theorem flash_merge_den_pos (a b : FlashSoftmaxPart) (ha : 0 < a.den) (hb : 0 < b.den) :
    0 < (a.merge b).den := by
  simp only [FlashSoftmaxPart.merge]
  have hwa : 0 < exp2Rat (a.maxExp - max a.maxExp b.maxExp) := exp2Rat_pos _
  have hwb : 0 < exp2Rat (b.maxExp - max a.maxExp b.maxExp) := exp2Rat_pos _
  exact rat_add_pos (Rat.mul_pos ha hwa) (Rat.mul_pos hb hwb)

/-- Optional lift handling empty Split-KV partitions (`l == 0.0f` -> `none`). -/
def FlashSoftmaxPart.optMerge : Option FlashSoftmaxPart → Option FlashSoftmaxPart → Option FlashSoftmaxPart
  | none,   y      => y
  | x,      none   => x
  | some a, some b => some (a.merge b)

theorem flash_opt_merge_monoid (a b c : Option FlashSoftmaxPart) :
    FlashSoftmaxPart.optMerge none a = a ∧
    FlashSoftmaxPart.optMerge a none = a ∧
    FlashSoftmaxPart.optMerge (FlashSoftmaxPart.optMerge a b) c =
      FlashSoftmaxPart.optMerge a (FlashSoftmaxPart.optMerge b c) := by
  refine ⟨rfl, ?_, ?_⟩
  · cases a <;> rfl
  · cases a <;> cases b <;> cases c <;> simp [FlashSoftmaxPart.optMerge, flash_merge_assoc]

/-- Exact unscaled numerator/denominator preservation of `FlashSoftmaxPart.merge`. -/
theorem flash_unscaled_ratio_invariant (a b : FlashSoftmaxPart)
    (ha : 0 < a.den) (hb : 0 < b.den) :
    (a.merge b).num / (a.merge b).den =
      (a.num * exp2Rat a.maxExp + b.num * exp2Rat b.maxExp) /
      (a.den * exp2Rat a.maxExp + b.den * exp2Rat b.maxExp) := by
  simp only [FlashSoftmaxPart.merge]
  let m := max a.maxExp b.maxExp
  have hm_ne : exp2Rat m ≠ 0 := rat_ne_of_pos (exp2Rat_pos m)
  have hden_ne : a.den * exp2Rat (a.maxExp - m) + b.den * exp2Rat (b.maxExp - m) ≠ 0 :=
    rat_ne_of_pos (rat_add_pos (Rat.mul_pos ha (exp2Rat_pos (a.maxExp - m)))
                               (Rat.mul_pos hb (exp2Rat_pos (b.maxExp - m))))
  have hea : exp2Rat (a.maxExp - m) * exp2Rat m = exp2Rat a.maxExp := by
    rw [← exp2Rat_add]; congr 1; omega
  have heb : exp2Rat (b.maxExp - m) * exp2Rat m = exp2Rat b.maxExp := by
    rw [← exp2Rat_add]; congr 1; omega
  have hnum_eq : a.num * exp2Rat a.maxExp + b.num * exp2Rat b.maxExp =
      (a.num * exp2Rat (a.maxExp - m) + b.num * exp2Rat (b.maxExp - m)) * exp2Rat m := by
    rw [Rat.add_mul, Rat.mul_assoc, Rat.mul_assoc, hea, heb]
  have hden_eq : a.den * exp2Rat a.maxExp + b.den * exp2Rat b.maxExp =
      (a.den * exp2Rat (a.maxExp - m) + b.den * exp2Rat (b.maxExp - m)) * exp2Rat m := by
    rw [Rat.add_mul, Rat.mul_assoc, Rat.mul_assoc, hea, heb]
  rw [hnum_eq, hden_eq]
  exact (rat_mul_div_mul_cancel _ _ _ hden_ne hm_ne).symm

/-- Two-pass Split-KV Stage-2 summary: compute global max `M`, then rescale every split by `2^(p.maxExp - M)`. -/
def listMaxExp (p0 : FlashSoftmaxPart) (ps : List FlashSoftmaxPart) : Int :=
  ps.foldl (fun acc p => max acc p.maxExp) p0.maxExp

def stage2Summary (p0 : FlashSoftmaxPart) (ps : List FlashSoftmaxPart) : FlashSoftmaxPart :=
  let M := listMaxExp p0 ps
  let all := p0 :: ps
  { maxExp := M
  , num    := all.foldl (fun acc p => acc + p.num * exp2Rat (p.maxExp - M)) 0
  , den    := all.foldl (fun acc p => acc + p.den * exp2Rat (p.maxExp - M)) 0 }

private theorem foldl_add_shift (base : Rat) (M : Int) (ps : List FlashSoftmaxPart)
    (f : FlashSoftmaxPart → Rat) :
    ps.foldl (fun acc p => acc + f p * exp2Rat (p.maxExp - M)) base =
    base + ps.foldl (fun acc p => acc + f p * exp2Rat (p.maxExp - M)) 0 := by
  induction ps generalizing base with
  | nil => simp [Rat.add_zero]
  | cons p rest ih =>
    simp only [List.foldl_cons]
    rw [ih (base + f p * exp2Rat (p.maxExp - M)), ih (0 + f p * exp2Rat (p.maxExp - M)),
        Rat.zero_add, Rat.add_assoc]

private theorem foldl_merge_eq_stage2_aux (acc : FlashSoftmaxPart) (ps : List FlashSoftmaxPart) :
    let M := listMaxExp acc ps
    ps.foldl FlashSoftmaxPart.merge acc =
      { maxExp := M
      , num    := acc.num * exp2Rat (acc.maxExp - M) +
                  ps.foldl (fun s p => s + p.num * exp2Rat (p.maxExp - M)) 0
      , den    := acc.den * exp2Rat (acc.maxExp - M) +
                  ps.foldl (fun s p => s + p.den * exp2Rat (p.maxExp - M)) 0 } := by
  induction ps generalizing acc with
  | nil =>
    simp [listMaxExp, exp2Rat_zero, Rat.add_zero]
  | cons p rest ih =>
    simp only [List.foldl_cons, listMaxExp] at ih ⊢
    have hspec := ih (acc.merge p)
    simp only [FlashSoftmaxPart.merge] at hspec ⊢
    let M := rest.foldl (fun x q => max x q.maxExp) (max acc.maxExp p.maxExp)
    have ha : exp2Rat (acc.maxExp - max acc.maxExp p.maxExp) *
              exp2Rat (max acc.maxExp p.maxExp - M) = exp2Rat (acc.maxExp - M) :=
      exp2Rat_sub_cancel _ _ _
    have hp : exp2Rat (p.maxExp - max acc.maxExp p.maxExp) *
              exp2Rat (max acc.maxExp p.maxExp - M) = exp2Rat (p.maxExp - M) :=
      exp2Rat_sub_cancel _ _ _
    rw [hspec]
    congr 1
    · rw [foldl_add_shift (0 + p.num * exp2Rat (p.maxExp - M)) M rest (·.num),
          Rat.zero_add, Rat.add_mul, Rat.mul_assoc, Rat.mul_assoc, ha, hp, Rat.add_assoc]
    · rw [foldl_add_shift (0 + p.den * exp2Rat (p.maxExp - M)) M rest (·.den),
          Rat.zero_add, Rat.add_mul, Rat.mul_assoc, Rat.mul_assoc, ha, hp, Rat.add_assoc]

/-- Exact equivalence between streaming online-softmax (`foldl merge`) and
    2-pass Split-KV Stage-2 global-max rescaling (`gqa_paged_splitk_stage2_kernel`). -/
theorem flash_stage1_fold_eq_stage2_global_max (p0 : FlashSoftmaxPart) (ps : List FlashSoftmaxPart) :
    ps.foldl FlashSoftmaxPart.merge p0 = stage2Summary p0 ps := by
  have h := foldl_merge_eq_stage2_aux p0 ps
  simp only [stage2Summary, List.foldl_cons]
  rw [h]
  let M := listMaxExp p0 ps
  congr 1
  · rw [foldl_add_shift (0 + p0.num * exp2Rat (p0.maxExp - M)) M ps (·.num), Rat.zero_add]
  · rw [foldl_add_shift (0 + p0.den * exp2Rat (p0.maxExp - M)) M ps (·.den), Rat.zero_add]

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

/-- Lossless M-token greedy speculative decoding verification. -/
def sequentialDecode (oracle : List Nat → Nat) : Nat → List Nat → List Nat
  | 0,     _   => []
  | k + 1, ctx =>
      let tok := oracle ctx
      tok :: sequentialDecode oracle k (ctx ++ [tok])

def verifyDraft (oracle : List Nat → Nat) (ctx : List Nat) : List Nat → List Nat
  | []      => [oracle ctx]
  | d :: ds =>
      let real := oracle ctx
      if d = real then
        d :: verifyDraft oracle (ctx ++ [d]) ds
      else
        [real]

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
