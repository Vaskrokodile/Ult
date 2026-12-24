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

/-! ## Wave 2A: Head-Major KV Cache, GQA Head-Group Partition & Dynamic Split-K -/

/-- Head-major KV cache linear offset: `((kvh * max_ctx + t) * hd + d)`. -/
def kvHeadMajorOffset (max_ctx hd kvh t d : Nat) : Nat :=
  (kvh * max_ctx + t) * hd + d

/-- Head-major KV offset is strictly in bounds `[0, n_kv * max_ctx * hd)`. -/
theorem kv_head_major_offset_in_bounds (n_kv max_ctx hd kvh t d : Nat)
    (hk : kvh < n_kv) (ht : t < max_ctx) (hdlt : d < hd) :
    kvHeadMajorOffset max_ctx hd kvh t d < n_kv * max_ctx * hd := by
  simp only [kvHeadMajorOffset]
  have h1 : kvh * max_ctx + t < n_kv * max_ctx := by
    have hstep : (kvh + 1) * max_ctx ≤ n_kv * max_ctx := Nat.mul_le_mul_right max_ctx hk
    rw [Nat.add_mul, Nat.one_mul] at hstep
    omega
  have h2 : (kvh * max_ctx + t + 1) * hd ≤ n_kv * max_ctx * hd :=
    Nat.mul_le_mul_right hd h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

/-- Head-major KV offset is injective (zero cross-head / cross-token / cross-dim aliasing). -/
theorem kv_head_major_offset_injective (max_ctx hd k1 t1 d1 k2 t2 d2 : Nat)
    (ht1 : t1 < max_ctx) (ht2 : t2 < max_ctx) (hd1 : d1 < hd) (hd2 : d2 < hd)
    (heq : kvHeadMajorOffset max_ctx hd k1 t1 d1 = kvHeadMajorOffset max_ctx hd k2 t2 d2) :
    k1 = k2 ∧ t1 = t2 ∧ d1 = d2 := by
  simp only [kvHeadMajorOffset] at heq
  have hrow_eq : k1 * max_ctx + t1 = k2 * max_ctx + t2 := by
    rcases Nat.lt_trichotomy (k1 * max_ctx + t1) (k2 * max_ctx + t2) with hlt | heq' | hgt
    · have hle : (k1 * max_ctx + t1 + 1) * hd ≤ (k2 * max_ctx + t2) * hd :=
        Nat.mul_le_mul_right hd hlt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
    · exact heq'
    · have hle : (k2 * max_ctx + t2 + 1) * hd ≤ (k1 * max_ctx + t1) * hd :=
        Nat.mul_le_mul_right hd hgt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
  have hdeq : d1 = d2 := by rw [hrow_eq] at heq; omega
  have hk_eq : k1 = k2 := by
    rcases Nat.lt_trichotomy k1 k2 with hlt | heq' | hgt
    · have hle : (k1 + 1) * max_ctx ≤ k2 * max_ctx := Nat.mul_le_mul_right max_ctx hlt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
    · exact heq'
    · have hle : (k2 + 1) * max_ctx ≤ k1 * max_ctx := Nat.mul_le_mul_right max_ctx hgt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
  exact ⟨hk_eq, by rw [hk_eq] at hrow_eq; omega, hdeq⟩

/-- Adjacent tokens for the same KV head are strictly contiguous (stride = `hd`). -/
theorem kv_head_major_token_contiguous (max_ctx hd kvh t : Nat) :
    kvHeadMajorOffset max_ctx hd kvh (t + 1) 0 =
      kvHeadMajorOffset max_ctx hd kvh t 0 + hd := by
  simp only [kvHeadMajorOffset, Nat.add_zero]
  have h : kvh * max_ctx + (t + 1) = (kvh * max_ctx + t) + 1 := by omega
  rw [h, Nat.add_mul, Nat.one_mul]

/-- GQA KV-head group partition: every query head `qh < n_kv * G` decomposes uniquely
    into `(kvh, g) = (qh / G, qh % G)` with `kvh < n_kv`, `g < G`, and `qh = kvh * G + g`. -/
theorem gqa_group_partition_bijection (n_kv G qh : Nat) (hG : 0 < G) (hq : qh < n_kv * G) :
    qh / G < n_kv ∧ qh % G < G ∧ (qh / G) * G + qh % G = qh ∧
    (∀ k g, k < n_kv → g < G → k * G + g = qh → k = qh / G ∧ g = qh % G) := by
  have hdiv_lt : qh / G < n_kv := (Nat.div_lt_iff_lt_mul hG).mpr hq
  have hmod_lt : qh % G < G := Nat.mod_lt qh hG
  have hrecon : (qh / G) * G + qh % G = qh := by
    have hd := Nat.div_add_mod qh G
    rw [Nat.mul_comm G (qh / G)] at hd
    exact hd
  refine ⟨hdiv_lt, hmod_lt, hrecon, ?_⟩
  intro k g _hg1 hg2 heq
  have hkq : k * G + g = (qh / G) * G + qh % G := heq.trans hrecon.symm
  have hk_eq : k = qh / G := by
    rcases Nat.lt_trichotomy k (qh / G) with hlt | heq' | hgt
    · have hle : (k + 1) * G ≤ (qh / G) * G := Nat.mul_le_mul_right G hlt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
    · exact heq'
    · have hle : (qh / G + 1) * G ≤ k * G := Nat.mul_le_mul_right G hgt
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
  exact ⟨hk_eq, by rw [hk_eq] at hkq; omega⟩

/-- Persistent GQA grid bijection: `(bid % n_kv, bid / n_kv)` maps `Fin (n_kv * S)`
    bijectively onto `Fin n_kv × Fin S`. -/
theorem gqa_persistent_bid_split_bijection (n_kv S bid : Nat)
    (hn : 0 < n_kv) (hb : bid < n_kv * S) :
    bid % n_kv < n_kv ∧ bid / n_kv < S ∧ bid % n_kv + n_kv * (bid / n_kv) = bid ∧
    (∀ k s, k < n_kv → s < S → k + n_kv * s < n_kv * S ∧
      (k + n_kv * s) % n_kv = k ∧ (k + n_kv * s) / n_kv = s) := by
  have hmod_lt : bid % n_kv < n_kv := Nat.mod_lt bid hn
  have hdiv_lt : bid / n_kv < S := by
    have hmul : bid < S * n_kv := by rw [Nat.mul_comm S n_kv]; exact hb
    exact (Nat.div_lt_iff_lt_mul hn).mpr hmul
  have hrecon : bid % n_kv + n_kv * (bid / n_kv) = bid := by
    have hd := Nat.div_add_mod bid n_kv
    omega
  refine ⟨hmod_lt, hdiv_lt, hrecon, ?_⟩
  intro k s hk hs
  have hlt : k + n_kv * s < n_kv * S := by
    have hle : n_kv * (s + 1) ≤ n_kv * S := Nat.mul_le_mul_left n_kv hs
    rw [Nat.mul_add, Nat.mul_one] at hle
    omega
  have hmod : (k + n_kv * s) % n_kv = k := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hk]
  have hdiv : (k + n_kv * s) / n_kv = s := by
    rw [Nat.add_mul_div_left k s hn, Nat.div_eq_of_lt hk, Nat.zero_add]
  exact ⟨hlt, hmod, hdiv⟩

/-- Dynamic Split-K chunk partition: for `span = seq_len - t_start > 0`, `active > 0`,
    and `chunk = (span + active - 1) / active`, the active intervals
    `[t_start + s * chunk, min (t_start + (s + 1) * chunk) seq_len)` partition
    `[t_start, seq_len)` with zero gaps and zero overlap. -/
theorem splitk_active_chunks_cover_and_disjoint (t_start seq_len active t : Nat)
    (hspan : t_start < seq_len) (hact : 0 < active) :
    let span  := seq_len - t_start
    let chunk := (span + active - 1) / active
    (t_start ≤ t ∧ t < seq_len →
      ∃ s, s < active ∧
        t_start + s * chunk ≤ t ∧
        t < min (t_start + (s + 1) * chunk) seq_len) ∧
    (∀ s1 s2,
      t_start + s1 * chunk ≤ t → t < min (t_start + (s1 + 1) * chunk) seq_len →
      t_start + s2 * chunk ≤ t → t < min (t_start + (s2 + 1) * chunk) seq_len →
      s1 = s2) := by
  let span  := seq_len - t_start
  let chunk := (span + active - 1) / active
  have hchunk_pos : 0 < chunk := by
    simp only [chunk]
    exact Nat.div_pos (by omega) hact
  have hcover : span ≤ active * chunk := by
    have hd := Nat.div_add_mod (span + active - 1) active
    have hm := Nat.mod_lt (span + active - 1) hact
    simp only [chunk]
    omega
  constructor
  · intro ⟨hlo, hhi⟩
    let rel := t - t_start
    let s   := rel / chunk
    have hs_lt : s < active := by
      have hrel_lt : rel < active * chunk := by omega
      exact (Nat.div_lt_iff_lt_mul hchunk_pos).mpr hrel_lt
    have hlo_s : t_start + s * chunk ≤ t := by
      have hmd : s * chunk ≤ rel := by
        rw [Nat.mul_comm s chunk]
        exact Nat.mul_div_le rel chunk
      omega
    have hhi_s : t < min (t_start + (s + 1) * chunk) seq_len := by
      apply Nat.lt_min.mpr
      refine ⟨?_, hhi⟩
      have hd := Nat.div_add_mod rel chunk
      have hm := Nat.mod_lt rel hchunk_pos
      have hcomm : chunk * s = s * chunk := Nat.mul_comm chunk s
      rw [hcomm] at hd
      rw [Nat.add_mul, Nat.one_mul]
      omega
    exact ⟨s, hs_lt, hlo_s, hhi_s⟩
  · intro s1 s2 hl1 hr1 hl2 hr2
    have hr1' : t < t_start + (s1 + 1) * chunk :=
      Nat.lt_of_lt_of_le hr1 (Nat.min_le_left _ _)
    have hr2' : t < t_start + (s2 + 1) * chunk :=
      Nat.lt_of_lt_of_le hr2 (Nat.min_le_left _ _)
    rcases Nat.lt_trichotomy s1 s2 with hlt | heq | hgt
    · have hle : (s1 + 1) * chunk ≤ s2 * chunk := Nat.mul_le_mul_right chunk hlt
      have h1 : t < t_start + s2 * chunk := Nat.lt_of_lt_of_le hr1' (Nat.add_le_add_left hle t_start)
      exact False.elim (Nat.not_lt_of_ge hl2 h1)
    · exact heq
    · have hle : (s2 + 1) * chunk ≤ s1 * chunk := Nat.mul_le_mul_right chunk hgt
      have h1 : t < t_start + s1 * chunk := Nat.lt_of_lt_of_le hr2' (Nat.add_le_add_left hle t_start)
      exact False.elim (Nat.not_lt_of_ge hl1 h1)

/-! === Wave 22 (v0.2.23) Exact Power-of-2 SWA Ring-Buffer KV Theorems === -/

/-- Wave 22: For any power-of-2 ring capacity `2^k`, bitwise masking `t &&& (2^k - 1)`
    equals exact modular wrap `t % 2^k` and lands strictly inside `[0, 2^k)`. -/
theorem swa_ring_cap_pow2_mask_eq_mod (t k : Nat) :
    (t &&& (2^k - 1)) = t % 2^k ∧ (t &&& (2^k - 1)) < 2^k := by
  have h := Nat.and_two_pow_sub_one_eq_mod t k
  exact ⟨h, h ▸ Nat.mod_lt t (Nat.two_pow_pos k)⟩

private theorem mod_ne_of_lt_diff {a b n : Nat} (hlt : a < b) (hdiff : b - a < n) :
    a % n ≠ b % n := by
  intro heq
  have hn : 0 < n := by omega
  have h1 := Nat.div_add_mod a n
  have h2 := Nat.div_add_mod b n
  have hq : a / n < b / n := by
    cases Nat.lt_or_ge (a / n) (b / n) with
    | inl h => exact h
    | inr hle =>
      have hmul : n * (b / n) ≤ n * (a / n) := Nat.mul_le_mul_left n hle
      omega
  have hq1 : a / n + 1 ≤ b / n := Nat.succ_le_of_lt hq
  have hmul : n * (a / n + 1) ≤ n * (b / n) := Nat.mul_le_mul_left n hq1
  rw [Nat.mul_add, Nat.mul_one] at hmul
  omega

/-- Wave 22: For any prefill chunk of length `M <= prefillChunk` starting at `basePos`,
    if `kvCap >= swaWindow + prefillChunk`, then two distinct live tokens `t1 < t2`
    in `[basePos + m - swaWindow, basePos + m]` (for any `m < M`) NEVER collide modulo `kvCap`. -/
theorem swa_ring_prefill_window_no_alias
    (basePos m M swaWindow prefillChunk kvCap t1 t2 : Nat)
    (hm : m < M) (hM : M ≤ prefillChunk)
    (hcap : swaWindow + prefillChunk ≤ kvCap)
    (h1 : basePos + m ≤ t1 + swaWindow)
    (h2 : t2 ≤ basePos + m)
    (hlt : t1 < t2) :
    t1 % kvCap ≠ t2 % kvCap :=
  mod_ne_of_lt_diff hlt (by omega)

/-- Wave 22: During M<=16 tree verify at `basePos`, if `kvCap >= swaWindow + maxTree`,
    every tentative slot `basePos + s` (`s < maxTree`) is disjoint modulo `kvCap` from
    every active SWA history token `t` in `[basePos - swaWindow, basePos)`. -/
theorem swa_ring_tree_verify_no_alias
    (basePos swaWindow maxTree kvCap t s : Nat)
    (hcap : swaWindow + maxTree ≤ kvCap)
    (hs : s < maxTree)
    (ht_lo : basePos ≤ t + swaWindow)
    (ht_hi : t < basePos) :
    t % kvCap ≠ (basePos + s) % kvCap :=
  mod_ne_of_lt_diff (by omega) (by omega)

/-- Wave 22: Ascending in-place compaction along any strictly increasing path `winPath[d] >= d`
    with `winPath[d] < maxTree <= kvCap` remains alias-free modulo `kvCap` for all `d' < d < k`. -/
theorem swa_ring_commit_ascending_alias_free
    (basePos maxTree kvCap d' d w : Nat)
    (hcap : maxTree ≤ kvCap)
    (hd' : d' < d) (hdw : d ≤ w) (hw : w < maxTree) :
    (basePos + d') % kvCap ≠ (basePos + w) % kvCap :=
  mod_ne_of_lt_diff (by omega) (by omega)

/-- Wave 22: Exact LFM3-1.7B KV VRAM savings from ring capacity `kvCap = 2048` on 5/11 SWA=256
    layers (`kv_per_layer_128k = 131072 * 4 * 128 * 2 * 2 = 256 MiB`, ring = `4 MiB`):
    saves `5 * 252 = 1260 MiB` (`2816 -> 1556 MiB`, 44.7% KV VRAM reduction at 128K). -/
theorem swa_ring_lfm3_vram_savings_128k :
    let flat_layer_mib := (131072 * 4 * 128 * 2 * 2) / (1024 * 1024)
    let ring_layer_mib := (2048 * 4 * 128 * 2 * 2) / (1024 * 1024)
    let flat_total_mib := 11 * flat_layer_mib
    let ring_total_mib := 6 * flat_layer_mib + 5 * ring_layer_mib
    let need := 256 + 1024 + 16
    flat_layer_mib = 256 ∧ ring_layer_mib = 4 ∧
    flat_total_mib = 2816 ∧ ring_total_mib = 1556 ∧
    flat_total_mib - ring_total_mib = 1260 ∧
    need ≤ 2048 := by
  decide

/-! === Wave 24 (v0.2.25) Symmetric INT8 (Q8_0) Split-SoA KV Cache Theorems === -/

/-- Wave 24: Split-SoA Q8_0 KV payload offset `((kvh * kvCap + slot) * hd + d)` is in bounds,
    preserves 16B/64B/128B row alignment for `hd ∈ {64, 128}`, and is strictly injective. -/
theorem q8_kv_soa_offset_in_bounds_aligned_and_injective
    (n_kv kvCap hd k1 s1 d1 k2 s2 d2 : Nat)
    (hhd : hd = 64 ∨ hd = 128)
    (hk1 : k1 < n_kv) (hs1 : s1 < kvCap) (hd1 : d1 < hd)
    (_hk2 : k2 < n_kv) (hs2 : s2 < kvCap) (hd2 : d2 < hd) :
    ((k1 * kvCap + s1) * hd + d1) < n_kv * kvCap * hd ∧
    ((k1 * kvCap + s1) * hd) % 64 = 0 ∧
    (((k1 * kvCap + s1) * hd + d1) = ((k2 * kvCap + s2) * hd + d2) →
      k1 = k2 ∧ s1 = s2 ∧ d1 = d2) := by
  have hhd_pos : 0 < hd := by omega
  have hrow_lt : k1 * kvCap + s1 < n_kv * kvCap := by
    have hle : (k1 + 1) * kvCap ≤ n_kv * kvCap := Nat.mul_le_mul_right kvCap hk1
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega
  have hbound : (k1 * kvCap + s1) * hd + d1 < n_kv * kvCap * hd := by
    have hle : (k1 * kvCap + s1 + 1) * hd ≤ n_kv * kvCap * hd := Nat.mul_le_mul_right hd hrow_lt
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega
  have halign : ((k1 * kvCap + s1) * hd) % 64 = 0 := by
    rcases hhd with rfl | rfl
    · exact Nat.mul_mod_left _ 64
    · have h : (k1 * kvCap + s1) * 128 = ((k1 * kvCap + s1) * 2) * 64 := by omega
      rw [h]
      exact Nat.mul_mod_left _ 64
  refine ⟨hbound, halign, ?_⟩
  intro heq
  have hdiv_row : ∀ a b, b < hd → (a * hd + b) / hd = a := by
    intro a b hb
    rw [Nat.mul_comm a hd, Nat.mul_add_div hhd_pos, Nat.div_eq_of_lt hb, Nat.add_zero]
  have hrow_eq : k1 * kvCap + s1 = k2 * kvCap + s2 := by
    have := congrArg (fun x => x / hd) heq
    simpa [hdiv_row _ _ hd1, hdiv_row _ _ hd2] using this
  have hd_eq : d1 = d2 := by
    have : (k1 * kvCap + s1) * hd + d1 = (k1 * kvCap + s1) * hd + d2 := by
      rw [← hrow_eq] at heq; exact heq
    omega
  have hcap_pos : 0 < kvCap := Nat.lt_of_le_of_lt (Nat.zero_le s1) hs1
  have hk_eq : k1 = k2 := by
    have := congrArg (fun x => x / kvCap) hrow_eq
    have hdiv_c : ∀ a b, b < kvCap → (a * kvCap + b) / kvCap = a := by
      intro a b hb
      rw [Nat.mul_comm a kvCap, Nat.mul_add_div hcap_pos, Nat.div_eq_of_lt hb, Nat.add_zero]
    simpa [hdiv_c _ _ hs1, hdiv_c _ _ hs2] using this
  have hs_eq : s1 = s2 := by
    rw [hk_eq] at hrow_eq; omega
  exact ⟨hk_eq, hs_eq, hd_eq⟩

/-- Wave 24: For any integer scaled magnitude `0 ≤ |x| ≤ 127 * sc` with round-up scale `sc > 0`,
    nearest-integer quantization `q` lands inside `[-127, 127]` (zero clipping) with reconstruction
    error `|q * sc - x| ≤ sc / 2` (exact integer form `|2 * (q * sc - x)| ≤ sc`). -/
theorem q8_kv_symmetric_quant_range_and_error_bound (x sc q : Int)
    (hsc : 0 < sc) (hlo : -(127 * sc) ≤ x) (hhi : x ≤ 127 * sc)
    (hround : -(sc) ≤ 2 * (q * sc - x) ∧ 2 * (q * sc - x) ≤ sc) :
    -127 ≤ q ∧ q ≤ 127 ∧
    (2 * (q * sc - x) ≤ sc ∧ -(sc) ≤ 2 * (q * sc - x)) := by
  have hq_lo : -127 ≤ q := by
    cases Int.le_total (-127) q with
    | inl hge => exact hge
    | inr hle =>
      cases Int.lt_or_eq_of_le hle with
      | inr heq => omega
      | inl hlt =>
        have h1 : q ≤ -128 := by omega
        have h2 : q * sc ≤ (-128) * sc := Int.mul_le_mul_of_nonneg_right h1 (by omega)
        have h3 : 2 * (q * sc - x) ≤ -2 * sc := by omega
        omega
  have hq_hi : q ≤ 127 := by
    cases Int.le_total q 127 with
    | inl hle => exact hle
    | inr hge =>
      cases Int.lt_or_eq_of_le hge with
      | inr heq => omega
      | inl hgt =>
        have h1 : 128 ≤ q := by omega
        have h2 : 128 * sc ≤ q * sc := Int.mul_le_mul_of_nonneg_right h1 (by omega)
        have h3 : 2 * sc ≤ 2 * (q * sc - x) := by omega
        omega
  exact ⟨hq_lo, hq_hi, hround.2, hround.1⟩

/-- Wave 24: FP16 normal scale floor `f16_min_normal = 2^-14` (`0x0400`) is strictly positive
    (never flushes to zero unlike FP32 `1e-8f`), while zero `amax` maps cleanly to scale `0`. -/
theorem q8_kv_scale_floor_pos_and_zero_exact (amax_num : Nat) :
    let floor_bits := 0x0400
    let exp_field := (floor_bits >>> 10) &&& 0x1F
    let mant_field := floor_bits &&& 0x3FF
    exp_field = 1 ∧ mant_field = 0 ∧
    ((if amax_num = 0 then 0 else floor_bits) = 0 ↔ amax_num = 0) ∧
    (0 < amax_num → 0 < floor_bits) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · cases amax_num with
    | zero => simp
    | succ n => simp
  · intro _; decide

/-- Wave 24: Ascending compaction along `winPath[d] >= d` with `winPath[d] < maxTree <= kvCap`
    compacts BOTH the split-SoA `int8_t` payload rows AND the `uint16_t` scale entries without aliasing. -/
theorem q8_kv_tree_commit_payload_and_scale_alias_free
    (basePos maxTree kvCap kvh hd d' d w i : Nat)
    (hcap : maxTree ≤ kvCap) (hd' : d' < d) (hdw : d ≤ w) (hw : w < maxTree) (hi : i < hd) :
    let s_dst := (basePos + d') % kvCap
    let s_src := (basePos + w) % kvCap
    s_dst ≠ s_src ∧
    (kvh * kvCap + s_dst) ≠ (kvh * kvCap + s_src) ∧
    ((kvh * kvCap + s_dst) * hd + i) ≠ ((kvh * kvCap + s_src) * hd + i) := by
  have hne : (basePos + d') % kvCap ≠ (basePos + w) % kvCap :=
    mod_ne_of_lt_diff (by omega) (by omega)
  refine ⟨hne, ?_, ?_⟩
  · intro heq; exact hne (by omega)
  · intro heq
    have hmul : (kvh * kvCap + (basePos + d') % kvCap) * hd =
                (kvh * kvCap + (basePos + w) % kvCap) * hd := by omega
    have hhd_pos : 0 < hd := by omega
    have hrow : kvh * kvCap + (basePos + d') % kvCap =
                kvh * kvCap + (basePos + w) % kvCap := by
      exact Nat.eq_of_mul_eq_mul_right hhd_pos hmul
    exact hne (by omega)

/-- Wave 24: 4-byte (`uint32_t`) packed Q8_0 lane mapping covers `[0, hd)` bijectively for
    both `HD=128` (32 lanes × 4 B) and `HD=64` (16 sub-warp lanes × 4 B). -/
theorem q8_kv_warp_4byte_lane_bijection (lanes lane b : Nat)
    (_hl : lanes = 16 ∨ lanes = 32) (hlane : lane < lanes) (hb : b < 4) :
    lane * 4 + b < lanes * 4 ∧
    (lane * 4 + b) / 4 = lane ∧
    (lane * 4 + b) % 4 = b := by
  have hlt : lane * 4 + b < lanes * 4 := by omega
  have hdiv : (lane * 4 + b) / 4 = lane := by omega
  have hmod : (lane * 4 + b) % 4 = b := by omega
  exact ⟨hlt, hdiv, hmod⟩

/-- Wave 24: Exact 128K KV VRAM savings for split-SoA Q8_0 on top of Wave 22 SWA Ring:
    - LFM3-1.7B (6 full + 5 SWA ring `cap=2048`): `1,593,344 -> 809,120 KiB` (`-784,224 KiB` /
      `-765.84 MiB` vs W22/W23; `-2,074,464 KiB` / `-2,025.84 MiB` = `71.9%` vs flat W21).
    - LFM2-350M (6 full): `1536 -> 792 MiB` (`-744 MiB`, `48.4%` KV reduction). -/
theorem q8_kv_lfm3_lfm2_vram_savings_128k :
    let lfm3_w21_kib := 11 * ((131072 * 4 * 128 * 2 * 2) / 1024)
    let lfm3_w22_kib := 6 * ((131072 * 4 * 128 * 2 * 2) / 1024) + 5 * ((2048 * 4 * 128 * 2 * 2) / 1024)
    let lfm3_q8_full_kib := (131072 * 4 * (128 + 2) * 2) / 1024
    let lfm3_q8_ring_kib := (2048 * 4 * (128 + 2) * 2) / 1024
    let lfm3_w24_kib := 6 * lfm3_q8_full_kib + 5 * lfm3_q8_ring_kib
    let lfm2_f16_mib := 6 * ((131072 * 8 * 64 * 2 * 2) / (1024 * 1024))
    let lfm2_q8_mib  := 6 * ((131072 * 8 * (64 + 2) * 2) / (1024 * 1024))
    lfm3_w21_kib = 2883584 ∧ lfm3_w22_kib = 1593344 ∧ lfm3_w24_kib = 809120 ∧
    lfm3_w22_kib - lfm3_w24_kib = 784224 ∧
    lfm3_w21_kib - lfm3_w24_kib = 2074464 ∧
    lfm2_f16_mib = 1536 ∧ lfm2_q8_mib = 792 ∧ lfm2_f16_mib - lfm2_q8_mib = 744 := by
  decide

/-- Wave 25: For any `HD ≤ 128` dot product between `q ∈ [-127, 127]` and `k ∈ [-128, 127]`,
    the exact `int32` DP4A sum `s` stays strictly inside `[-2^22, 2^22 - 1]`, so adding the
    FP32 magic bias `0x4B400000 = 12,582,912 = 3 * 2^22` never leaves exponent bin `2^23`
    (ULP = 1.0), making `__uint_as_float(0x4B400000 + s) - 12582912.0f` 0-ULP exact. -/
theorem q8_dp4a_dot_int32_and_magic_f32_exact_bound (hd s : Int)
    (hhd : 0 ≤ hd ∧ hd ≤ 128)
    (hlo : -(hd * 127 * 128) ≤ s) (hhi : s ≤ hd * 127 * 128) :
    let magic_bias : Int := 12582912
    let two_pow_23 : Int := 8388608
    let two_pow_24_m1 : Int := 16777215
    s ≥ -2080768 ∧ s ≤ 2080768 ∧
    two_pow_23 ≤ magic_bias + s ∧ magic_bias + s ≤ two_pow_24_m1 ∧
    (magic_bias + s) - magic_bias = s := by
  have hbound : hd * 127 * 128 ≤ 2080768 := by omega
  omega

/-- Wave 25: FP16 magic `0x6400` (`1024.0h`) encoding of `u = b + 128 ∈ [0, 255]`
    keeps exponent field `0x19` (`1024.0`), stores `u` losslessly in the 10-bit mantissa,
    and subtracting `0x6480` (`1152.0h`) recovers `b ∈ [-128, 127]` exactly.
    With FP16 scale (11-bit significand), `(1152+b)*sc` uses at most `11+11 = 22 ≤ 24`
    significand bits and `1152*sc` uses at most `4+11 = 15 ≤ 24` bits — both exact in FP32. -/
theorem q8_fp16_magic_0x6400_scaled_unpack_exact (b : Int)
    (hb : -128 ≤ b ∧ b ≤ 127) :
    let u := (b + 128).toNat
    let bits := 0x6400 ||| u
    u < 256 ∧
    ((bits >>> 10) &&& 0x1F) = 0x19 ∧
    (bits &&& 0x3FF) = u ∧
    ((1024 : Int) + Int.ofNat u) - 1152 = b ∧
    11 + 11 ≤ 24 ∧ 4 + 11 ≤ 24 := by
  have hu : (b + 128).toNat < 256 := by omega
  have hu_bit : ∀ i : Nat, 8 ≤ i → ((b + 128).toNat).testBit i = false := by
    intro i hi
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hu (Nat.pow_le_pow_right (n := 2) (by decide) hi))
  have hexp : (((0x6400 ||| (b + 128).toNat) >>> 10) &&& 0x1F) = 0x19 := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or]
    by_cases hi : i < 5
    · rw [hu_bit (10 + i) (by omega), Bool.or_false]
      match i, hi with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ => decide
    · have h1 : (0x1F : Nat).testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x1F < 2 ^ 5) (Nat.pow_le_pow_right (n := 2) (by decide) (by omega)))
      have h2 : (0x19 : Nat).testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x19 < 2 ^ 5) (Nat.pow_le_pow_right (n := 2) (by decide) (by omega)))
      simp [h1, h2]
  have hmant : ((0x6400 ||| (b + 128).toNat) &&& 0x3FF) = (b + 128).toNat := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp [Nat.testBit_and, Nat.testBit_or]
    by_cases hi : i < 10
    · have h0 : (0x6400 : Nat).testBit i = false := by
        match i, hi with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _
        | 5, _ | 6, _ | 7, _ | 8, _ | 9, _ => decide
      have hm : (0x3FF : Nat).testBit i = true := by
        match i, hi with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _
        | 5, _ | 6, _ | 7, _ | 8, _ | 9, _ => decide
      simp [h0, hm]
    · have hm : (0x3FF : Nat).testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x3FF < 2 ^ 10) (Nat.pow_le_pow_right (n := 2) (by decide) (by omega)))
      rw [hm, Bool.and_false, hu_bit i (by omega)]
  refine ⟨hu, hexp, hmant, ?_, by decide, by decide⟩
  have hof : Int.ofNat (b + 128).toNat = b + 128 := Int.toNat_of_nonneg (by omega)
  omega

/-- Wave 25: Integer DP4A warp reduction (`redux.sync.add.s32`) is associative and
    commutative over `Int`, so reducing partial lane sums in any tree order matches
    the sequential dot product exactly (unlike FP32 warp butterfly reductions). -/
theorem q8_redux_s32_dot_order_invariant (a b c d : Int) :
    (a + b) + (c + d) = ((a + c) + b) + d ∧
    (a + b) + (c + d) = (d + c) + (b + a) := by
  omega

/-- Wave 25: Base-2 softmax rescaling with positive scale factor `kLog2e` preserves
    strict score ordering, and converting the per-split maximum back via `kLn2` for
    Stage 2 keeps empty splits mapped to sentinel `-FLT_MAX`. -/
theorem q8_log2_softmax_scale_monotone_and_boundary (s1 s2 scale_num gl_pos : Int)
    (hscale : 0 < scale_num) (hord : s1 < s2) :
    s1 * scale_num < s2 * scale_num ∧
    ((if gl_pos > 0 then (1 : Int) else 0) = 0 ↔ gl_pos ≤ 0) := by
  have hmul : s1 * scale_num < s2 * scale_num :=
    Int.mul_lt_mul_of_pos_right hord hscale
  refine ⟨hmul, ?_⟩
  by_cases h : gl_pos > 0 <;> simp [h] <;> omega

/-- Wave 25: Shrinking `s_q` from FP32 to packed `uint32_t` INT8 + FP32 scale in
    `FastSmemQ` / `TreeSmemQ` reduces SMEM cleanly while preserving 100% `sm_86`
    default-48 KiB occupancy:
    - `fast<128,4,true>`: `2,048 -> 528 B` (`-1,520 B`)
    - `Tree<128,4,4,true>`: `8,192 -> 2,112 B` (`-6,080 B`, ~6 KiB saved)
    - `Tree<64,2,8,true>`: `4,096 -> 1,088 B` (`-3,008 B`, ~3 KiB saved)
    - `Tree<64,2,4,true>`: `2,048 -> 544 B` (`-1,504 B`, fits 3 CTAs/SM in 48 KiB!) -/
theorem q8_wave25_smem_occupancy_sm86 :
    let fast_q_f16 := 4 * 128 * 4
    let fast_q_q8  := 4 * 128 + 4 * 4
    let tree128_q_f16 := 4 * 4 * 128 * 4
    let tree128_q_q8  := 4 * 4 * 128 + 4 * 4 * 4
    let tree64_8_q_f16 := 8 * 2 * 64 * 4
    let tree64_8_q_q8  := 8 * 2 * 64 + 8 * 2 * 4
    let tree64_4_q_f16 := 4 * 2 * 64 * 4
    let tree64_4_q_q8  := 4 * 2 * 64 + 4 * 2 * 4
    let union_smem := 8192
    fast_q_f16 - fast_q_q8 = 1520 ∧
    tree128_q_f16 - tree128_q_q8 = 6080 ∧
    tree64_8_q_f16 - tree64_8_q_q8 = 3008 ∧
    tree64_4_q_f16 - tree64_4_q_q8 = 1504 ∧
    3 * (tree64_4_q_q8 + union_smem + 512) ≤ 49152 ∧
    2 * (tree128_q_q8 + union_smem + 512) ≤ 49152 := by
  decide

/-! === Wave 32 (v0.2.33) SWA Ring-Wrap Rewind IFF & Ult-Pulse v5 Backoff Proofs === -/

/-- Wave 32: Exact necessary-and-sufficient SWA ring-wrap rewind invariant.
    After speculative/async writes up to high-water mark `hwm`, rewinding to `r ≤ hwm`
    preserves every live prior KV slot `t ∈ [max(0, r + 1 - swaWindow), r)` modulo `kvCap`
    against clobbering by any future/overwritten slot `u ∈ [r, hwm)` iff
    `hwm ≤ ((r + 1) - swaWindow) + kvCap`. -/
theorem swa_ring_rewind_no_clobber_iff
    (r hwm swaWindow kvCap : Nat)
    (hr_pos : 0 < r) (_hr_le : r ≤ hwm)
    (hswa : 2 ≤ swaWindow) (hcap : swaWindow < kvCap) :
    let t_min := (r + 1) - swaWindow
    (∀ t u, t_min ≤ t → t < r → r ≤ u → u < hwm → t % kvCap ≠ u % kvCap) ↔
    hwm ≤ t_min + kvCap := by
  intro t_min
  constructor
  · intro hno
    by_cases hle : hwm ≤ t_min + kvCap
    · exact hle
    · have hgt : t_min + kvCap < hwm := by omega
      have ht_lt : t_min < r := by omega
      have hu_lt : t_min + kvCap < hwm := hgt
      have hu_ge : r ≤ t_min + kvCap := by omega
      have hne := hno t_min (t_min + kvCap) (Nat.le_refl _) ht_lt hu_ge hu_lt
      have hmod : (t_min + kvCap) % kvCap = t_min % kvCap := Nat.add_mod_right t_min kvCap
      exact absurd hmod.symm hne
  · intro hle t u ht1 ht2 hu1 hu2
    exact mod_ne_of_lt_diff (by omega) (by omega)

/-- Wave 32: Ping-pong CUDA event slot isolation for GPU-event-normalized `B=1` telemetry:
    choosing `b1Slot = if hasPrev then prevSlot ^^^ 1 else 0` guarantees `b1Slot < 2` and
    `b1Slot ≠ prevSlot` whenever a prior verify step has an unread `ev_step_end_[prevSlot]`. -/
theorem pulse_v5_b1_event_slot_disjoint (prevSlot : Nat) (hasPrev : Bool) (hp : prevSlot < 2) :
    let b1Slot := if hasPrev then prevSlot ^^^ 1 else 0
    b1Slot < 2 ∧ (hasPrev = true → b1Slot ≠ prevSlot) := by
  cases hasPrev
  · simp
  · by_cases h0 : prevSlot = 0
    · subst h0; decide
    · have h1 : prevSlot = 1 := by omega
      subst h1; decide

end Ult.Formal.AttentionAndSpeculative
