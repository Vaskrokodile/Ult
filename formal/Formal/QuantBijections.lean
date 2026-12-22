/-
  Formal/QuantBijections.lean
  Exact algebraic & bit-level proofs for ULT's quantization formats:
    1. BlockW2_G128 v3 pre-scaled affine identity
    2. GGML Q4_K 6-bit scale/min branchless unpack exactness
    3. GGML Q5_K 5-bit unsigned reconstruction bounds & bijection
    4. GGML Q6_K 6-bit signed reconstruction bounds & bijection
-/
namespace Ult.Formal.QuantBijections

/-- BlockW2_G128 v3 pre-scaling identity:
    `d2 = 2 * d`, `neg_s3 = -3 * d`.
    For every 2-bit weight `q ∈ {0,1,2,3}`, `d2 * q + neg_s3 = d * (2 * q - 3)`. -/
theorem w2_g128_prescale_identity (d : Int) (q : Fin 4) :
    (2 * d) * (q.val : Int) + (-3 * d) = d * (2 * (q.val : Int) - 3) := by
  have h1 : (2 * d) * (q.val : Int) = d * (2 * (q.val : Int)) := by
    rw [Int.mul_comm 2 d, Int.mul_assoc]
  have h2 : (-3 * d) = d * (-3) := by
    rw [Int.mul_comm]
  rw [h1, h2, ← Int.mul_add]
  congr 1

/-- For 2-bit codes {0,1,2,3}, `2*q - 3` realizes the exact symmetric grid {-3,-1,+1,+3}. -/
theorem w2_g128_levels (q : Fin 4) :
    (2 * (q.val : Int) - 3 = -3) ∨
    (2 * (q.val : Int) - 3 = -1) ∨
    (2 * (q.val : Int) - 3 =  1) ∨
    (2 * (q.val : Int) - 3 =  3) := by
  omega

/-- Q4_K 6-bit scale/min unpacking matches ggml's `get_scale_min_k4` for all j ∈ [0..7]. -/
def q4k_scale_spec (sc : Fin 12 → Nat) (j : Nat) : Nat :=
  if j < 4 then sc ⟨j % 12, Nat.mod_lt _ (by decide)⟩ &&& 63
  else
    let a := sc ⟨(j + 4) % 12, Nat.mod_lt _ (by decide)⟩ &&& 0x0F
    let b := sc ⟨(j - 4) % 12, Nat.mod_lt _ (by decide)⟩ >>> 6
    a ||| (b <<< 4)

def q4k_min_spec (sc : Fin 12 → Nat) (j : Nat) : Nat :=
  if j < 4 then sc ⟨(j + 4) % 12, Nat.mod_lt _ (by decide)⟩ &&& 63
  else
    let a := sc ⟨(j + 4) % 12, Nat.mod_lt _ (by decide)⟩ >>> 4
    let b := sc ⟨j % 12, Nat.mod_lt _ (by decide)⟩ >>> 6
    a ||| (b <<< 4)

/-- Branchless Q4_K unpack for j ≥ 4 fits strictly in 6 bits (< 64) when inputs are bytes (< 256). -/
theorem q4k_scale_hi_fits_6bits (b_lo b_hi : Nat) (_h1 : b_lo < 256) (h2 : b_hi < 256) :
    ((b_lo &&& 0x0F) ||| ((b_hi >>> 6) <<< 4)) < 64 := by
  have h16 : (b_lo &&& 0x0F) < 16 := by
    have := Nat.and_le_right (n := b_lo) (m := 0x0F); omega
  have h4 : (b_hi >>> 6) < 4 := by
    rw [Nat.shiftRight_eq_div_pow]; omega
  have hgen : ∀ (a : Fin 16) (b : Fin 4), (a.val ||| (b.val <<< 4)) < 64 := by decide
  exact hgen ⟨b_lo &&& 0x0F, h16⟩ ⟨b_hi >>> 6, h4⟩

/-- Branchless byte-level Q4_K scale/min unpack matching `get_scales_mins_k4_branchless`
    in `include/ult/quant/ggml_vecdotq.cuh` for all j ∈ [0..7]. -/
def q4k_branchless_scale (sc : Fin 12 → Nat) (j : Fin 8) : Nat :=
  if j.val < 4 then sc ⟨j.val, by omega⟩ &&& 0x3F
  else
    let lo4 := sc ⟨j.val + 4, by omega⟩ &&& 0x0F
    let hi2 := ((sc ⟨j.val - 4, by omega⟩ >>> 2) &&& 0x30)
    lo4 ||| hi2

def q4k_branchless_min (sc : Fin 12 → Nat) (j : Fin 8) : Nat :=
  if j.val < 4 then sc ⟨j.val + 4, by omega⟩ &&& 0x3F
  else
    let lo4 := (sc ⟨j.val + 4, by omega⟩ >>> 4) &&& 0x0F
    let hi2 := ((sc ⟨j.val, by omega⟩ >>> 2) &&& 0x30)
    lo4 ||| hi2

/-- For arbitrary bytes `b_lo, b_hi < 256`, the branchless `((b_hi >>> 2) &&& 0x30)` shift-mask
    is bit-for-bit identical to `((b_hi >>> 6) <<< 4)`. -/
theorem q4k_branchless_hi2_equiv (b_hi : Nat) (hb : b_hi < 256) :
    ((b_hi >>> 2) &&& 0x30) = ((b_hi >>> 6) <<< 4) := by
  have hbits : ((BitVec.ofNat 8 b_hi >>> 2) &&& (0x30 : BitVec 8)) =
               ((BitVec.ofNat 8 b_hi >>> 6) <<< 4) := by
    ext i hi
    match i, hi with
    | 0, _ | 1, _ | 2, _ | 3, _ | 6, _ | 7, _ => simp
    | 4, _ => simp
    | 5, _ => simp
  have hx := congrArg BitVec.toNat hbits
  simp [BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_shiftLeft,
        Nat.mod_eq_of_lt hb] at hx
  have hlt : b_hi >>> 6 <<< 4 < 256 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]; omega
  rwa [Nat.mod_eq_of_lt hlt] at hx

/-- Q5_K 5-bit unsigned weight reconstruction: q4 ∈ [0..15], qh ∈ [0..1] ⇒ q ∈ [0..31]. -/
theorem q5k_reconstruct_exact (q4 : Fin 16) (qh : Fin 2) :
    let q := q4.val ||| (qh.val <<< 4)
    q = q4.val + qh.val * 16 ∧ q < 32 ∧ (q &&& 0x0F) = q4.val ∧ (q >>> 4) = qh.val := by
  revert q4 qh
  decide

/-- Q6_K 6-bit signed weight reconstruction: ql ∈ [0..15], qh ∈ [0..3] ⇒ q-32 ∈ [-32..31], bijective. -/
theorem q6k_reconstruct_exact (ql : Fin 16) (qh : Fin 4) :
    let q := ql.val ||| (qh.val <<< 4)
    let signed : Int := (q : Int) - 32
    q = ql.val + qh.val * 16 ∧
    -32 ≤ signed ∧ signed ≤ 31 ∧
    (q &&& 0x0F) = ql.val ∧
    (q >>> 4) = qh.val := by
  revert ql qh
  decide

/-- 4-lanes-per-block Q4_K warp mapping: `(lane / 4, lane % 4)` is a bijection on `Fin 32`
    to `(b_lane ∈ 0..7, c ∈ 0..3)` with exact inverse `4 * b_lane + c = lane`. -/
theorem q4k_4lane_mapping_bijection (lane : Fin 32) :
    let b_lane := lane.val / 4
    let c      := lane.val % 4
    b_lane < 8 ∧ c < 4 ∧ 4 * b_lane + c = lane.val := by
  omega

/-- Multi-token (`M=4`) W4A16 weight-reuse linearity:
    sharing decoded `(q - 8)` and `(8 - z)` across tokens `m` yields the exact affine dot
    `s * ((q - 8) * x_m + (8 - z) * x_m) = s * (q - z) * x_m` with zero cross-token mixing. -/
theorem m4_weight_reuse_linearity (s q z x0 x1 x2 x3 : Int) :
    let step (x : Int) := s * ((q - 8) * x + (8 - z) * x)
    step x0 = s * (q - z) * x0 ∧
    step x1 = s * (q - z) * x1 ∧
    step x2 = s * (q - z) * x2 ∧
    step x3 = s * (q - z) * x3 := by
  have h (x : Int) : s * ((q - 8) * x + (8 - z) * x) = s * (q - z) * x := by
    rw [← Int.add_mul]
    have hqz : (q - 8) + (8 - z) = q - z := by omega
    rw [hqz, Int.mul_assoc]
  exact ⟨h x0, h x1, h x2, h x3⟩

/-- Wave 4: Zero-carry 2-instruction `q6_sub32_i8x4` equivalence for bytes in [0..63].
    Adding `0x60` never overflows byte boundary (`< 256`), and XOR `0x80` maps
    `[0..31] -> [224..255]` (`-32..-1` as `int8`) and `[32..63] -> [0..31]` (`0..31` as `int8`). -/
theorem q6_sub32_add_xor_equiv (b : Nat) (hb : b < 64) :
    b + 96 < 256 ∧
    (let r := (b + 96) ^^^ 128
     (if r ≥ 128 then (r : Int) - 256 else (r : Int)) = (b : Int) - 32) := by
  have hall : ∀ x : Nat, x < 64 →
      x + 96 < 256 ∧
      (let r := (x + 96) ^^^ 128
       (if r ≥ 128 then (r : Int) - 256 else (r : Int)) = (x : Int) - 32) := by
    decide
  exact hall b hb

/-- Wave 4: SM-aligned LM-head wave cover & exact zero-tail partition.
    For `sms ∈ [8, 64]`, `ctas = sms * 4` fits inside `kMaxLmHeadCtas = 256`,
    gives zero wave tail at 4 CTAs/SM, and grid-stride `bid * 4 + wid + k * (ctas * 4)`
    covers every row in `[0, vocab)` exactly once. -/
theorem lm_head_sm_aligned_wave_cover
    (sms vocab bid1 wid1 k1 bid2 wid2 k2 row : Nat)
    (hsms_lo : 8 ≤ sms) (hsms_hi : sms ≤ 64)
    (_hr : row < vocab)
    (hb1 : bid1 < sms * 4) (hw1 : wid1 < 4)
    (hb2 : bid2 < sms * 4) (hw2 : wid2 < 4) :
    let ctas := sms * 4
    (32 ≤ ctas ∧ ctas ≤ 256 ∧ ctas % (sms * 4) = 0) ∧
    (∃ bid wid k, bid < ctas ∧ wid < 4 ∧ row = bid * 4 + wid + k * (ctas * 4)) ∧
    (bid1 * 4 + wid1 + k1 * (ctas * 4) = bid2 * 4 + wid2 + k2 * (ctas * 4) →
      bid1 = bid2 ∧ wid1 = wid2 ∧ k1 = k2) := by
  intro ctas
  have hctas_pos : 0 < ctas := by omega
  have hstride_pos : 0 < ctas * 4 := by omega
  refine ⟨⟨by omega, by omega, Nat.mod_self ctas⟩, ?_, ?_⟩
  · refine ⟨(row / 4) % ctas, row % 4, row / (ctas * 4), ?_, ?_, ?_⟩
    · exact Nat.mod_lt _ hctas_pos
    · exact Nat.mod_lt _ (by omega)
    · have hd1 : row / (ctas * 4) = (row / 4) / ctas := by
        rw [Nat.div_div_eq_div_mul, Nat.mul_comm]
      have hdm : row = 4 * (row / 4) + row % 4 := by omega
      have hdm2 : row / 4 = ctas * ((row / 4) / ctas) + (row / 4) % ctas :=
        (Nat.div_add_mod (row / 4) ctas).symm
      rw [hd1]
      calc row = 4 * (row / 4) + row % 4 := hdm
        _ = 4 * (ctas * ((row / 4) / ctas) + (row / 4) % ctas) + row % 4 := by rw [← hdm2]
        _ = (row / 4) % ctas * 4 + row % 4 + (row / 4) / ctas * (ctas * 4) := by
            simp [Nat.mul_add, Nat.mul_comm, Nat.mul_left_comm, Nat.add_comm, Nat.add_assoc]
  · intro heq
    have hlt1 : bid1 * 4 + wid1 < ctas * 4 := by omega
    have hlt2 : bid2 * 4 + wid2 < ctas * 4 := by omega
    have hdiv1 : (bid1 * 4 + wid1 + k1 * (ctas * 4)) / (ctas * 4) = k1 := by
      rw [Nat.add_mul_div_right _ _ hstride_pos, Nat.div_eq_of_lt hlt1, Nat.zero_add]
    have hdiv2 : (bid2 * 4 + wid2 + k2 * (ctas * 4)) / (ctas * 4) = k2 := by
      rw [Nat.add_mul_div_right _ _ hstride_pos, Nat.div_eq_of_lt hlt2, Nat.zero_add]
    have hk : k1 = k2 := by rw [← hdiv1, heq, hdiv2]
    subst hk
    have hrem : bid1 * 4 + wid1 = bid2 * 4 + wid2 := by omega
    exact ⟨by omega, by omega, rfl⟩

end Ult.Formal.QuantBijections
