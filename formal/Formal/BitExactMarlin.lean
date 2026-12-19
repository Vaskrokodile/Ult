/-
  Formal/BitExactMarlin.lean
  Bit-exact Lean 4 verification of Marlin lop3.b32<0xEA> FP16x2 nibble unpacking
  used in include/ult/quant/w4a16_lop3.cuh.

  In PTX:
    lop3.b32 d, a, b, c, 0xEA   computes   (a & b) | c
    With b = 0x000F000F, c = 0x64006400 (FP16x2(1024.0, 1024.0)):
      h = (shifted & 0x000F000F) | 0x64006400
    Since FP16 exponent = 25 (bits 14..10 = 0b11001 = 0x6400 >> 10):
      value(0x6400 | q) = 2^(25 - 15) * (1 + q / 1024) = 1024 + q   for q ∈ 0..15.
    Subtracting kBiasM8 = 0x64086408 (FP16x2(1032.0, 1032.0)) yields:
      (1024 + q) - 1032 = q - 8 ∈ [-8, +7].
-/
namespace Ult.Formal.BitExactMarlin

/-- Truth table of PTX `lop3.b32` immediate `0xEA` = 0b1110_1010. -/
def lop3_0xEA (a b c : BitVec 32) : BitVec 32 :=
  -- For each bit triple (a,b,c), 0xEA is 1 iff (a & b) | c
  (a &&& b) ||| c

/-- Verify bit-table equivalence of immediate 0xEA for all 8 single-bit combinations. -/
theorem lop3_0xEA_truth_table (a b c : Bool) :
    ((0xEA >>> (a.toNat * 4 + b.toNat * 2 + c.toNat)) &&& 1 == 1) =
    ((a && b) || c) := by
  cases a <;> cases b <;> cases c <;> decide

def kMask   : BitVec 32 := 0x000F000F#32
def kBias   : BitVec 32 := 0x64006400#32
def kBiasLo : BitVec 16 := 0x6400#16

/-- The low and high FP16 masks are completely disjoint from the FP16 bias bits. -/
theorem mask_bias_disjoint : (kMask &&& kBias) = 0#32 := by decide

private theorem kMask_lo_bit : ∀ (j : Fin 16), ((0x000F000F#32).getLsbD j.val = decide (j.val < 4)) := by decide
private theorem kMask_hi_bit : ∀ (j : Fin 16), ((0x000F000F#32).getLsbD (16 + j.val) = decide (j.val < 4)) := by decide
private theorem kBias_lo_bit : ∀ (j : Fin 16), ((0x64006400#32).getLsbD j.val = (0x6400#16)[j.val]) := by decide
private theorem kBias_hi_bit : ∀ (j : Fin 16), ((0x64006400#32).getLsbD (16 + j.val) = (0x6400#16)[j.val]) := by decide

/-- Bit-exact packed FP16x2 extraction: low lane holds `0x6400 | (packed[3:0])`. -/
theorem lop3_extract_lo_lane (packed : BitVec 32) :
    (lop3_0xEA packed kMask kBias).extractLsb' 0 16 =
    (kBiasLo ||| (packed.extractLsb' 0 4).zeroExtend 16) := by
  ext i hi
  simp only [lop3_0xEA, kMask, kBias, kBiasLo, BitVec.getElem_extractLsb', BitVec.getElem_or]
  have hm := kMask_lo_bit ⟨i, hi⟩
  have hb := kBias_lo_bit ⟨i, hi⟩
  simp only [Nat.zero_add] at hm hb ⊢
  by_cases h4 : i < 4
  · simp [h4, hm, hb, Bool.or_comm]
  · simp [h4, hm, hb]

/-- Bit-exact packed FP16x2 extraction: high lane holds `0x6400 | (packed[19:16])`. -/
theorem lop3_extract_hi_lane (packed : BitVec 32) :
    (lop3_0xEA packed kMask kBias).extractLsb' 16 16 =
    (kBiasLo ||| (packed.extractLsb' 16 4).zeroExtend 16) := by
  ext i hi
  simp only [lop3_0xEA, kMask, kBias, kBiasLo, BitVec.getElem_extractLsb', BitVec.getElem_or]
  have hm := kMask_hi_bit ⟨i, hi⟩
  have hb := kBias_hi_bit ⟨i, hi⟩
  by_cases h4 : i < 4
  · simp [h4, hm, hb, Bool.or_comm]
  · simp [h4, hm, hb]

/-- Exact IEEE-754 half-precision exponent field for bias `0x6400 | q` (q < 16). -/
def fp16_exp (h : BitVec 16) : Nat := ((h.toNat) >>> 10) &&& 0x1F
def fp16_mant (h : BitVec 16) : Nat := h.toNat &&& 0x03FF
def fp16_sign (h : BitVec 16) : Nat := (h.toNat) >>> 15

/-- For every 4-bit nibble q ∈ [0..15], `0x6400 | q` encodes exact sign=0, exp=25 (2^10), mantissa=q. -/
theorem marlin_bias_fp16_fields (q : Fin 16) :
    let h : BitVec 16 := kBiasLo ||| (BitVec.ofNat 16 q.val)
    fp16_sign h = 0 ∧ fp16_exp h = 25 ∧ fp16_mant h = q.val := by
  revert q
  decide

/-- Exact integer decoding directly from IEEE-754 half-precision bit fields (`fp16_exp`, `fp16_mant`). -/
def marlin_decode_from_bits (h : BitVec 16) : Nat :=
  ((1 <<< (fp16_exp h - 15)) * (1024 + fp16_mant h)) / 1024

/-- Exact integer decoding of `(0x6400 | q)`: value is literally `1024 + q` (no rounding!). -/
def marlin_decode_value (q : Nat) : Nat :=
  marlin_decode_from_bits (kBiasLo ||| (BitVec.ofNat 16 q))

theorem marlin_decode_exact (q : Fin 16) :
    marlin_decode_value q.val = 1024 + q.val := by
  revert q
  decide

/-- Exact bias subtraction: `(1024 + q) - 1032 = q - 8 ∈ [-8, 7]` for every nibble q ∈ [0..15]. -/
theorem marlin_center_sub_exact (q : Fin 16) :
    let centered : Int := (marlin_decode_value q.val : Int) - 1032
    centered = (q.val : Int) - 8 ∧ -8 ≤ centered ∧ centered ≤ 7 := by
  have h := marlin_decode_exact q
  dsimp only
  rw [h]
  omega

/-- Zero-point fold linearity used in `w4a16_lop3_gemv_bf16_kernel`:
    `sc * ((q - 8) * x + (8 - z) * x) = sc * (q - z) * x`. -/
theorem marlin_zero_point_fold (q z x sc : Int) :
    sc * ((q - 8) * x + (8 - z) * x) = sc * ((q - z) * x) := by
  have h : (q - 8) * x + (8 - z) * x = (q - z) * x := by
    rw [← Int.add_mul]
    congr 1
    omega
  rw [h]

/-- Exact shift coverage for all 8 nibbles packed inside a 32-bit word:
    shifts 0, 4, 8, 12 extract lane pairs (0,4), (1,5), (2,6), (3,7) with zero bleed. -/
theorem marlin_nibble_pair_extract (packed : BitVec 32) (s : Fin 4) :
    let lo_nib := ((packed >>> (s.val * 4)).extractLsb' 0 4)
    let hi_nib := ((packed >>> (s.val * 4)).extractLsb' 16 4)
    lo_nib = packed.extractLsb' (s.val * 4) 4 ∧
    hi_nib = packed.extractLsb' (16 + s.val * 4) 4 := by
  constructor
  · ext i hi
    simp
  · ext i hi
    simp only [BitVec.getElem_extractLsb', BitVec.getLsbD_ushiftRight]
    have hidx : s.val * 4 + (16 + i) = 16 + s.val * 4 + i := by omega
    have hlt : 16 + s.val * 4 + i < 32 := by omega
    rw [hidx, BitVec.getLsbD_eq_getElem hlt]

end Ult.Formal.BitExactMarlin
