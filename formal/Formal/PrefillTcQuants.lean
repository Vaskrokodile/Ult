import Formal.Common

/-!
  PrefillTcQuants.lean — Formal invariants for v0.2.1 Direct-Quantized Ampere
  INT8 Tensor-Core Prefill GEMMs (Q4_K m16n8k32.s8 & Q6_K_SoA m16n8k16.s8),
  chunked M=64 Flash-style prefill coverage, and register-resident ShortConv equivalence.
-/

namespace Ult.Formal.PrefillTcQuants

open Ult.Formal.Common

/-- Q4_K sub-block index for chunk c in 0..3 and nibble half in 0..1 (0=lo, 1=hi). -/
def q4kSubBlock (c half : Nat) : Nat := 2 * c + half

/-- Q4_K chunk/nibble/elem-in-32 maps bijectively onto the 256 weights of a super-block. -/
theorem q4k_tc_subblock_in_bounds (c half j : Nat)
    (hc : c < 4) (hh : half < 2) (hj : j < 32) :
    q4kSubBlock c half < 8 ∧ q4kSubBlock c half * 32 + j < 256 := by
  unfold q4kSubBlock
  omega

/-- Q4_K chunk/nibble indexing is injective (distinct (c, half, j) map to distinct weights). -/
theorem q4k_tc_subblock_injective (c1 h1 j1 c2 h2 j2 : Nat)
    (hh1 : h1 < 2) (hj1 : j1 < 32)
    (hh2 : h2 < 2) (hj2 : j2 < 32)
    (heq : q4kSubBlock c1 h1 * 32 + j1 = q4kSubBlock c2 h2 * 32 + j2) :
    c1 = c2 ∧ h1 = h2 ∧ j1 = j2 := by
  unfold q4kSubBlock at heq
  omega

/-- Q4_K unsigned 4-bit nibble values fit strictly in non-negative signed INT8 [0..15] <= 127. -/
theorem q4k_nibble_s8_nonneg_exact (b : Nat) (half : Bool) :
    let q := if half then (b / 16) % 16 else b % 16
    q < 16 ∧ q ≤ 127 := by
  cases half <;> simp <;> omega

/-- Q6_K_SoA 16-element sub-block scale index for (half, qgrp, sub16). -/
def q6kScaleIdx (half qgrp sub16 : Nat) : Nat := half * 8 + qgrp * 2 + sub16

/-- Q6_K_SoA (half, qgrp, sub16, j) covers all 256 weights and 16 scales with zero overlap. -/
theorem q6k_tc_scale_and_elem_in_bounds (half qgrp sub16 j : Nat)
    (hh : half < 2) (hq : qgrp < 4) (hs : sub16 < 2) (hj : j < 16) :
    q6kScaleIdx half qgrp sub16 < 16 ∧ q6kScaleIdx half qgrp sub16 * 16 + j < 256 := by
  unfold q6kScaleIdx
  omega

/-- Q6_K_SoA m16n8k16.s8 tile mapping is injective across all 16 sub-blocks x 16 elements. -/
theorem q6k_tc_scale_and_elem_injective
    (h1 q1 s1 j1 h2 q2 s2 j2 : Nat)
    (hq1 : q1 < 4) (hs1 : s1 < 2) (hj1 : j1 < 16)
    (hq2 : q2 < 4) (hs2 : s2 < 2) (hj2 : j2 < 16)
    (heq : q6kScaleIdx h1 q1 s1 * 16 + j1 = q6kScaleIdx h2 q2 s2 * 16 + j2) :
    h1 = h2 ∧ q1 = q2 ∧ s1 = s2 ∧ j1 = j2 := by
  unfold q6kScaleIdx at heq
  omega

/-- Q6_K reconstructed 6-bit integer centered by -32 fits strictly in signed INT8 [-32, 31]. -/
theorem q6k_centered_fits_s8 (ql qh : Nat) (hql : ql < 16) (hqh : qh < 4) :
    let q : Int := (Int.ofNat (ql + qh * 16)) - 32
    (-128 : Int) ≤ q ∧ q ≤ 127 ∧ (-32 : Int) ≤ q ∧ q ≤ 31 := by
  dsimp only
  change (-128 : Int) ≤ ((ql + qh * 16 : Nat) : Int) - 32 ∧
         ((ql + qh * 16 : Nat) : Int) - 32 ≤ 127 ∧
         (-32 : Int) ≤ ((ql + qh * 16 : Nat) : Int) - 32 ∧
         ((ql + qh * 16 : Nat) : Int) - 32 ≤ 31
  omega

/-- Chunked M=256 prefill tile grid always covers all N prompt tokens. -/
theorem prefill_chunk256_covers (N : Nat) :
    ceilDiv N 256 * 256 ≥ N :=
  ceilDiv_mul_ge N 256 (by omega)

/-- Q4_K / Q8_1 BK=256 tile row bytes are exact multiples of 16 bytes for cp.async.cg.16. -/
theorem prefill_tc_cp_async_16b_aligned :
    (8 * 36) % 16 = 0 ∧ 144 % 16 = 0 ∧ 128 % 16 = 0 ∧ 64 % 16 = 0 ∧ 16 % 16 = 0 := by
  decide

/-- Register-resident ShortConv chunk shift preserves exact ring-buffer slot congruence. -/
theorem shortconv_chunk_ring_slot_congruence (basePos M histLen k : Nat) :
    ((basePos + M) + k) % histLen = ((basePos + M) % histLen + k) % histLen := by
  rw [Nat.add_mod (basePos + M) k histLen, Nat.add_mod ((basePos + M) % histLen) k histLen, Nat.mod_mod]

/-- Chunked Flash GQA tile Bq=8 grid covers all M query tokens. -/
theorem flash_prefill_bq8_covers (M : Nat) :
    ceilDiv M 8 * 8 ≥ M :=
  ceilDiv_mul_ge M 8 (by omega)

/-- Final ring-buffer slot written by step (M - 1 - j) in a chunk of length M matches
    the sequential modulo position and stays strictly within [0, histLen). -/
theorem shortconv_chunk_ring_last_slot_eq (basePos M histLen j : Nat)
    (hh : histLen > 0) (hj : j < M) :
    (basePos + (M - 1 - j)) % histLen = ((basePos + M) - 1 - j) % histLen ∧
    (basePos + (M - 1 - j)) % histLen < histLen := by
  constructor
  · have heq : basePos + (M - 1 - j) = (basePos + M) - 1 - j := by omega
    rw [heq]
  · exact Nat.mod_lt _ hh

/-- SMEM footprint of BM=64, BN=64 double-buffered Q4_K (38400 B = 37.5 KiB) and
    Q6_K_SoA (32000 B = 31.25 KiB) TC kernels fits strictly within 48 KiB. -/
theorem prefill_tc_smem_fits_48k :
    (64 * 8 * 36 + 2 * 64 * 144 + 64 * (4 + 4 + 8 + 8) ≤ 49152) ∧
    (64 * 8 * 36 + 64 * 128 + 64 * 64 + 64 * 16 + 64 * 4 ≤ 49152) := by
  decide

end Ult.Formal.PrefillTcQuants
