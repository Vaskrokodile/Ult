/-
  Formal/RopeLutAndRotation.lean
  Formal verification of Round B attention, RoPE LUT, SWA window, and ring-buffer ShortConv invariants:
    1. Precomputed RoPE `[max_ctx, rope_dim/2]` LUT bounds & injectivity
    2. NEOX half-split RoPE pairing involution (zero fixed points, disjoint pass-through dims)
    3. Exact `Rat` RoPE norm preservation, inverse rotation, and relative-position dot invariance
    4. Sliding-Window Attention (SWA) causal bounds `[max(0, seq - W), seq)`
    5. Coalesced `[L-1, H]` ShortConv ring-buffer layout bijection
-/
import Formal.Common

namespace Ult.Formal.RopeLutAndRotation

open Ult.Formal.Common

/-- Precomputed RoPE LUT index bounds & injectivity for `[max_ctx, half_r]`. -/
theorem rope_lut_index_bounds_and_injective (max_ctx half_r pos1 pos2 i1 i2 : Nat)
    (hp1 : pos1 < max_ctx) (_hp2 : pos2 < max_ctx)
    (hi1 : i1 < half_r) (hi2 : i2 < half_r) :
    pos1 * half_r + i1 < max_ctx * half_r ∧
    (pos1 * half_r + i1 = pos2 * half_r + i2 → pos1 = pos2 ∧ i1 = i2) := by
  exact ⟨idx2d_lt pos1 i1 max_ctx half_r hp1 hi1,
         fun heq => idx2d_inj pos1 i1 pos2 i2 half_r hi1 hi2 heq⟩

/-- NEOX RoPE pairing map on `Fin (2 * half_r)`: swaps `i` and `i + half_r`.
    Proves involution, zero fixed points, and strict `< head_dim` when `2 * half_r ≤ head_dim`. -/
def neoxPartner (half_r d : Nat) : Nat :=
  if d < half_r then d + half_r else d - half_r

theorem rope_neox_pairing_involution (half_r head_dim d : Nat)
    (hrop : 2 * half_r ≤ head_dim) (hd : d < 2 * half_r) :
    let p := neoxPartner half_r d
    p < 2 * half_r ∧ p < head_dim ∧ p ≠ d ∧ neoxPartner half_r p = d := by
  unfold neoxPartner
  by_cases h : d < half_r
  · simp only [h, ↓reduceIte]
    have hnot : ¬(d + half_r < half_r) := by omega
    simp only [hnot, ↓reduceIte]
    omega
  · simp only [h, ↓reduceIte]
    have hlt : d - half_r < half_r := by omega
    simp only [hlt, ↓reduceIte]
    omega

/-- Exact 2D rotation matching `x0' = x0*c - x1*s`, `x1' = x0*s + x1*c`. -/
def rot2 (c s x0 x1 : Rat) : Rat × Rat :=
  (x0 * c - x1 * s, x0 * s + x1 * c)

def dot2 (a b : Rat × Rat) : Rat :=
  a.1 * b.1 + a.2 * b.2

private theorem rat_mul_left_comm (a b c : Rat) : a * (b * c) = b * (a * c) := by
  rw [← Rat.mul_assoc, Rat.mul_comm a b, Rat.mul_assoc]

private theorem rat_mul_quad (a b c d : Rat) :
    (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [Rat.mul_assoc a b, rat_mul_left_comm b c d, ← Rat.mul_assoc a c]

private theorem rat_neg_mul_neg (a b : Rat) : (-a) * (-b) = a * b := by
  rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]

private theorem rat_neg_add (a b : Rat) : -(a + b) = -a + -b := by
  have h : (a + b) + (-a + -b) = 0 := by
    calc (a + b) + (-a + -b)
        = (a + -a) + (b + -b) := by simp only [Rat.add_assoc, Rat.add_left_comm]
      _ = 0 + 0 := by rw [Rat.add_neg_cancel, Rat.add_neg_cancel]
      _ = 0 := by rw [Rat.add_zero]
  calc -(a + b)
      = -(a + b) + 0 := by rw [Rat.add_zero]
    _ = -(a + b) + ((a + b) + (-a + -b)) := by rw [h]
    _ = (-(a + b) + (a + b)) + (-a + -b) := by rw [← Rat.add_assoc]
    _ = -a + -b := by rw [Rat.neg_add_cancel, Rat.zero_add]

/-- Core RoPE Euclidean norm preservation over exact `Rat`:
    for any unit pair `c^2 + s^2 = 1`, `‖rot2 c s (x0, x1)‖^2 = x0^2 + x1^2`. -/
theorem rope_rotation_norm_preserving (c s x0 x1 : Rat) (hunit : c * c + s * s = 1) :
    dot2 (rot2 c s x0 x1) (rot2 c s x0 x1) = x0 * x0 + x1 * x1 := by
  simp only [dot2, rot2, Rat.sub_eq_add_neg]
  rw [Rat.add_mul, Rat.mul_add, Rat.mul_add, Rat.add_mul, Rat.mul_add, Rat.mul_add]
  rw [Rat.neg_mul, Rat.mul_neg, rat_neg_mul_neg]
  have h1 : x0 * c * (x0 * c) + x0 * s * (x0 * s) = x0 * x0 * (c * c + s * s) := by
    rw [rat_mul_quad x0 c x0 c, rat_mul_quad x0 s x0 s, ← Rat.mul_add]
  have h2 : x1 * s * (x1 * s) + x1 * c * (x1 * c) = x1 * x1 * (c * c + s * s) := by
    rw [rat_mul_quad x1 s x1 s, rat_mul_quad x1 c x1 c, Rat.add_comm (x1 * x1 * (s * s)), ← Rat.mul_add]
  have hc1 : x0 * c * (x1 * s) = x0 * s * (x1 * c) := by
    rw [rat_mul_quad x0 c x1 s, rat_mul_quad x0 s x1 c, Rat.mul_comm c s]
  have hc2 : x1 * s * (x0 * c) = x0 * s * (x1 * c) := by
    rw [Rat.mul_comm (x1 * s) (x0 * c), hc1]
  have hc3 : x1 * c * (x0 * s) = x0 * s * (x1 * c) := by
    rw [Rat.mul_comm (x1 * c) (x0 * s)]
  rw [hc1, hc2, hc3]
  have cancel8 (A B C D P : Rat) :
      (A + -P + (-P + B)) + (C + P + (P + D)) = (A + C) + (B + D) := by
    calc (A + -P + (-P + B)) + (C + P + (P + D))
        = (A + C) + (B + D) + ((-P + P) + (-P + P)) := by
            simp only [Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]
      _ = (A + C) + (B + D) + (0 + 0) := by
            rw [Rat.neg_add_cancel]
      _ = (A + C) + (B + D) := by
            rw [Rat.add_zero, Rat.add_zero]
  rw [cancel8, h1, h2, hunit, Rat.mul_one, Rat.mul_one]

/-- Exact RoPE relative-position dot-product invariance:
    `⟨R(θ1)q, R(θ2)k⟩ = ⟨R(θ1 - θ2)q, k⟩` whenever `cd = c1*c2 + s1*s2`, `sd = s1*c2 - c1*s2`. -/
theorem rope_relative_position_dot_invariance (c1 s1 c2 s2 q0 q1 k0 k1 : Rat) :
    let cd := c1 * c2 + s1 * s2
    let sd := s1 * c2 - c1 * s2
    dot2 (rot2 c1 s1 q0 q1) (rot2 c2 s2 k0 k1) = dot2 (rot2 cd sd q0 q1) (k0, k1) := by
  simp only [dot2, rot2, Rat.sub_eq_add_neg,
             Rat.mul_add, Rat.mul_neg, rat_neg_add, Rat.neg_neg,
             Rat.mul_comm, rat_mul_left_comm,
             Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]

/-- Inverse property of RoPE rotation: rotating by `(c, -s)` cancels `(c, s)`. -/
theorem rope_rotation_inverse (c s x0 x1 : Rat) (hunit : c * c + s * s = 1) :
    rot2 c (-s) (rot2 c s x0 x1).1 (rot2 c s x0 x1).2 = (x0, x1) := by
  simp only [rot2, Rat.sub_eq_add_neg, Rat.add_mul, Rat.mul_neg, Rat.neg_mul, rat_neg_add, Rat.neg_neg]
  congr 1
  · have h1 : x0 * c * c + x0 * s * s = x0 * (c * c + s * s) := by
      rw [Rat.mul_add, Rat.mul_assoc, Rat.mul_assoc]
    have h2 : x1 * s * c = x1 * c * s := by rw [Rat.mul_assoc, Rat.mul_comm s c, ← Rat.mul_assoc]
    rw [h2]
    calc x0 * c * c + -(x1 * c * s) + (x0 * s * s + x1 * c * s)
        = (x0 * c * c + x0 * s * s) + (x1 * c * s + -(x1 * c * s)) := by
            simp only [Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]
      _ = x0 * 1 + 0 := by rw [h1, hunit, Rat.add_neg_cancel]
      _ = x0 := by rw [Rat.mul_one, Rat.add_zero]
  · have h1 : x1 * c * c + x1 * s * s = x1 * (c * c + s * s) := by
      rw [Rat.mul_add, Rat.mul_assoc, Rat.mul_assoc]
    have h2 : x0 * c * s = x0 * s * c := by rw [Rat.mul_assoc, Rat.mul_comm c s, ← Rat.mul_assoc]
    rw [h2]
    calc -(x0 * s * c) + x1 * s * s + (x0 * s * c + x1 * c * c)
        = (x1 * c * c + x1 * s * s) + (x0 * s * c + -(x0 * s * c)) := by
            simp only [Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]
      _ = x1 * 1 + 0 := by rw [h1, hunit, Rat.add_neg_cancel]
      _ = x1 := by rw [Rat.mul_one, Rat.add_zero]

/-- Sliding-Window Attention (SWA) bounds matching LFM3 (`window = 256`):
    `t_start = if W > 0 && seq_len > W then seq_len - W else 0`.
    Proves `t_start < seq_len`, count `≤ W` when `W > 0`, and full attention `[0, seq_len)` when `W = 0`. -/
def swaStart (seq_len W : Nat) : Nat :=
  if W > 0 && seq_len > W then seq_len - W else 0

theorem swa_window_range_bounds (seq_len W : Nat) (hseq : 0 < seq_len) :
    swaStart seq_len W < seq_len ∧
    (W > 0 → seq_len - swaStart seq_len W ≤ W) ∧
    (W = 0 → swaStart seq_len W = 0) := by
  unfold swaStart
  by_cases h : (W > 0 && seq_len > W) = true
  · simp only [h, ↓reduceIte]
    have ⟨hW, hs⟩ : W > 0 ∧ seq_len > W := by
      simpa [Bool.and_eq_true, decide_eq_true_eq] using h
    exact ⟨by omega, fun _ => by omega, fun hz => by omega⟩
  · simp only [h]
    have hnot : ¬(W > 0 ∧ seq_len > W) := by
      intro ⟨hW, hs⟩
      apply h
      simp [hW, hs]
    exact ⟨hseq, fun hW => by omega, fun _ => rfl⟩

/-- Coalesced `[L-1, H]` ShortConv ring-buffer indexing:
    adjacent threads `ch` read contiguous memory `state[slot * H + ch]`,
    every `(slot, ch)` pair stays strictly `< (L-1) * H`, and is injective. -/
theorem shortconv_ring_buffer_layout_bijection (H hist_len pos tap ch1 ch2 : Nat)
    (hh : 0 < hist_len) (_htap : tap < hist_len)
    (hc1 : ch1 < H) (hc2 : ch2 < H) :
    let slot := (pos + hist_len - tap) % hist_len
    slot < hist_len ∧
    slot * H + ch1 < hist_len * H ∧
    (slot * H + ch1 = slot * H + ch2 → ch1 = ch2) := by
  have hslot : (pos + hist_len - tap) % hist_len < hist_len := Nat.mod_lt _ hh
  exact ⟨hslot,
         idx2d_lt _ ch1 hist_len H hslot hc1,
         fun heq => (idx2d_inj _ ch1 _ ch2 H hc1 hc2 heq).2⟩

end Ult.Formal.RopeLutAndRotation
