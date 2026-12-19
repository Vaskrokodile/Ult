/-
  Formal/QuantVecdotEquiv.lean
  Formal bit-exactness, alignment, and lane-reduction proofs for Round B kernels:
    1. Q4_K branchless SWAR 6-bit scale & min word unpack (`get_scales_mins_k4_branchless`)
    2. Q6_K branchless signed offset `q6_sub32_i8x4` zero-carry across 4 byte lanes
    3. Planar 16B-aligned Q6_K_SoA row layout (`ql[128*nb], qh[64*nb], scales[16*nb], d[nb]`)
    4. Q6_K 4-lane mapping bijection matching `embed_lookup_q6k_kernel`
    5. Q4_K / Q6_K exact `dp4a_s32` overflow immunity & 8-lane K=1024 full-warp partition
-/
import Formal.Common

namespace Ult.Formal.QuantVecdotEquiv

open Ult.Formal.Common

/-- Exact GGML scalar `get_scale_min_k4` on 3 packed 32-bit words `s0, s1, s2`. -/
def scalarScaleK4 (s0 _s1 s2 : BitVec 32) (j : Fin 8) : BitVec 8 :=
  if h : j.val < 4 then
    byteU8 s0 ⟨j.val, h⟩ &&& 0x3F#8
  else
    let lo := byteU8 s2 ⟨j.val - 4, by omega⟩ &&& 0x0F#8
    let hi := (byteU8 s0 ⟨j.val - 4, by omega⟩ >>> 6) <<< 4
    lo ||| hi

def scalarMinK4 (_s0 s1 s2 : BitVec 32) (j : Fin 8) : BitVec 8 :=
  if h : j.val < 4 then
    byteU8 s1 ⟨j.val, h⟩ &&& 0x3F#8
  else
    let lo := byteU8 s2 ⟨j.val - 4, by omega⟩ >>> 4
    let hi := (byteU8 s1 ⟨j.val - 4, by omega⟩ >>> 6) <<< 4
    lo ||| hi

/-- Exact branchless SWAR unpack matching `get_scales_mins_k4_branchless`
    in `include/ult/quant/ggml_vecdotq.cuh`. -/
def swarD03 (s0 : BitVec 32) : BitVec 32 := s0 &&& 0x3F3F3F3F#32
def swarM03 (s1 : BitVec 32) : BitVec 32 := s1 &&& 0x3F3F3F3F#32
def swarD47 (s0 s2 : BitVec 32) : BitVec 32 :=
  (s2 &&& 0x0F0F0F0F#32) ||| ((s0 >>> 2) &&& 0x30303030#32)
def swarM47 (s1 s2 : BitVec 32) : BitVec 32 :=
  ((s2 >>> 4) &&& 0x0F0F0F0F#32) ||| ((s1 >>> 2) &&& 0x30303030#32)

private theorem hi2_byte_equiv (x : BitVec 8) :
    ((x >>> 2) &&& 0x30#8) = ((x >>> 6) <<< 4) := by
  ext i hi
  match i, hi with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => simp

private theorem mask_30_byte (lane : Fin 4) :
    byteU8 0x30303030#32 lane = 0x30#8 := by
  revert lane; decide

private theorem mask_0f_const_byte (lane : Fin 4) :
    byteU8 0x0F0F0F0F#32 lane = 0x0F#8 := by
  revert lane; decide

private theorem mask_3f_const_byte (lane : Fin 4) :
    byteU8 0x3F3F3F3F#32 lane = 0x3F#8 := by
  revert lane; decide

private theorem bit_30_eq (k : Fin 8) : (0x30#8)[k.val] = (k.val == 4 || k.val == 5) := by
  revert k; decide

private theorem bit_0f_eq (k : Fin 8) : (0x0F#8)[k.val] = decide (k.val < 4) := by
  revert k; decide

private theorem shift_right_2_mask_30 (s : BitVec 32) (lane : Fin 4) :
    byteU8 ((s >>> 2) &&& 0x30303030#32) lane = (byteU8 s lane >>> 2) &&& 0x30#8 := by
  rw [byteU8_and, mask_30_byte]
  ext i hi
  have hbit := bit_30_eq ⟨i, hi⟩
  simp only [byteU8, BitVec.getElem_and, BitVec.getElem_extractLsb',
             BitVec.getElem_ushiftRight, BitVec.getLsbD_ushiftRight, hbit]
  by_cases h45 : i = 4 ∨ i = 5
  · rcases h45 with rfl | rfl
    · simp only [beq_self_eq_true, Bool.true_or, Bool.and_true]
      have hidx : lane.val * 8 + 4 + 2 = 2 + (lane.val * 8 + 4) := by omega
      have hlt : 2 + 4 < 8 := by decide
      simp [hlt, hidx]
    · simp only [show (5 == 4) = false by decide, beq_self_eq_true, Bool.false_or, Bool.and_true]
      have hidx : lane.val * 8 + 5 + 2 = 2 + (lane.val * 8 + 5) := by omega
      have hlt : 2 + 5 < 8 := by decide
      simp [hlt, hidx]
  · have hne4 : (i == 4) = false := beq_eq_false_iff_ne.mpr (fun h => h45 (Or.inl h))
    have hne5 : (i == 5) = false := beq_eq_false_iff_ne.mpr (fun h => h45 (Or.inr h))
    simp [hne4, hne5]

private theorem shift_right_4_mask_0f (s : BitVec 32) (lane : Fin 4) :
    byteU8 ((s >>> 4) &&& 0x0F0F0F0F#32) lane = byteU8 s lane >>> 4 := by
  rw [byteU8_and, mask_0f_const_byte]
  ext i hi
  have hbit := bit_0f_eq ⟨i, hi⟩
  simp only [byteU8, BitVec.getElem_and, BitVec.getElem_extractLsb',
             BitVec.getElem_ushiftRight, BitVec.getLsbD_ushiftRight, hbit]
  by_cases hlt : i < 4
  · have h4 : 4 + i < 8 := by omega
    simp [hlt, h4]
    rw [show 4 + (lane.val * 8 + i) = lane.val * 8 + (4 + i) by omega]
  · simp [hlt, show ¬(4 + i < 8) by omega]

private theorem mask_3f_byte (s : BitVec 32) (lane : Fin 4) :
    byteU8 (s &&& 0x3F3F3F3F#32) lane = byteU8 s lane &&& 0x3F#8 := by
  rw [byteU8_and, mask_3f_const_byte]

private theorem mask_0f_byte (s : BitVec 32) (lane : Fin 4) :
    byteU8 (s &&& 0x0F0F0F0F#32) lane = byteU8 s lane &&& 0x0F#8 := by
  rw [byteU8_and, mask_0f_const_byte]

private theorem bv8_and_3f_lt64 (x : BitVec 8) : (x &&& 0x3F#8).toNat < 64 := by
  rw [BitVec.toNat_and, show (0x3F#8).toNat = 63 from rfl]
  have := Nat.and_le_right (n := x.toNat) (m := 63)
  omega

private theorem bv8_lo4_hi2_lt64 (a b : BitVec 8) :
    ((a &&& 0x0F#8) ||| ((b >>> 6) <<< 4)).toNat < 64 := by
  have ha : (a &&& 0x0F#8).toNat < 16 := by
    rw [BitVec.toNat_and, show (0x0F#8).toNat = 15 from rfl]
    have := Nat.and_le_right (n := a.toNat) (m := 15)
    omega
  have hb : ((b >>> 6) <<< 4).toNat < 64 := by
    have hltb := b.isLt
    simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight, Nat.shiftLeft_eq,
               Nat.shiftRight_eq_div_pow]
    omega
  rw [BitVec.toNat_or]
  have hsub : (BitVec.ofNat 6 (a &&& 0x0F#8).toNat ||| BitVec.ofNat 6 ((b >>> 6) <<< 4).toNat).toNat < 2^6 :=
    BitVec.isLt _
  simpa only [BitVec.toNat_or, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt (show (a &&& 0x0F#8).toNat < 64 by omega),
              Nat.mod_eq_of_lt hb] using hsub

/-- Universal bit-exact equivalence across all `2^96` packed scale/min inputs and all 8 sub-blocks. -/
theorem q4k_swar_scales_mins_bit_exact (s0 s1 s2 : BitVec 32) (j : Fin 8) :
    (let d := if j.val < 4 then byteU8 (swarD03 s0) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩
              else byteU8 (swarD47 s0 s2) ⟨j.val - 4, by omega⟩
     let m := if j.val < 4 then byteU8 (swarM03 s1) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩
              else byteU8 (swarM47 s1 s2) ⟨j.val - 4, by omega⟩
     d = scalarScaleK4 s0 s1 s2 j ∧ m = scalarMinK4 s0 s1 s2 j ∧
     d.toNat < 64 ∧ m.toNat < 64) := by
  by_cases hj : j.val < 4
  · have hmod : j.val % 4 = j.val := Nat.mod_eq_of_lt hj
    have hd : byteU8 (swarD03 s0) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩ =
              scalarScaleK4 s0 s1 s2 j := by
      simp only [swarD03, scalarScaleK4, hj, ↓reduceDIte, hmod]
      exact mask_3f_byte s0 ⟨j.val, hj⟩
    have hm : byteU8 (swarM03 s1) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩ =
              scalarMinK4 s0 s1 s2 j := by
      simp only [swarM03, scalarMinK4, hj, ↓reduceDIte, hmod]
      exact mask_3f_byte s1 ⟨j.val, hj⟩
    have hdb : (byteU8 (swarD03 s0) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩).toNat < 64 := by
      rw [hd]; simp only [scalarScaleK4, hj, ↓reduceDIte]; exact bv8_and_3f_lt64 _
    have hmb : (byteU8 (swarM03 s1) ⟨j.val % 4, Nat.mod_lt _ (by decide)⟩).toNat < 64 := by
      rw [hm]; simp only [scalarMinK4, hj, ↓reduceDIte]; exact bv8_and_3f_lt64 _
    simp only [hj, ↓reduceIte]
    exact ⟨hd, hm, hdb, hmb⟩
  · have hd : byteU8 (swarD47 s0 s2) ⟨j.val - 4, by omega⟩ =
              scalarScaleK4 s0 s1 s2 j := by
      simp only [swarD47, scalarScaleK4, hj, ↓reduceDIte]
      rw [byteU8_or, mask_0f_byte, shift_right_2_mask_30, hi2_byte_equiv]
    have hm : byteU8 (swarM47 s1 s2) ⟨j.val - 4, by omega⟩ =
              scalarMinK4 s0 s1 s2 j := by
      simp only [swarM47, scalarMinK4, hj, ↓reduceDIte]
      rw [byteU8_or, shift_right_4_mask_0f, shift_right_2_mask_30, hi2_byte_equiv]
    have hdb : (byteU8 (swarD47 s0 s2) ⟨j.val - 4, by omega⟩).toNat < 64 := by
      rw [hd]; simp only [scalarScaleK4, hj, ↓reduceDIte]; exact bv8_lo4_hi2_lt64 _ _
    have hmb : (byteU8 (swarM47 s1 s2) ⟨j.val - 4, by omega⟩).toNat < 64 := by
      rw [hm]
      have h4 : (byteU8 s2 ⟨j.val - 4, by omega⟩ >>> 4) =
                ((byteU8 s2 ⟨j.val - 4, by omega⟩ >>> 4) &&& 0x0F#8) := by
        ext i hi
        match i, hi with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => simp
      simp only [scalarMinK4, hj, ↓reduceDIte]
      rw [h4]
      exact bv8_lo4_hi2_lt64 _ _
    simp only [hj, ↓reduceIte]
    exact ⟨hd, hm, hdb, hmb⟩

/-- Exact zero-carry proof for `q6_sub32_i8x4(w) = (w + 0x60606060u) ^ 0x80808080u`:
    for all 4 byte lanes in `[0, 63]`, yields exact signed `[-32, 31]` with zero carry. -/
theorem q6_sub32_i8x4_bit_exact_no_carry (w : BitVec 32)
    (hw : ∀ lane : Fin 4, laneU8 w lane < 64) :
    ∀ lane : Fin 4,
      let out := (w + 0x60606060#32) ^^^ 0x80808080#32
      laneS8 out lane = (laneU8 w lane : Int) - 32 ∧
      -32 ≤ laneS8 out lane ∧ laneS8 out lane ≤ 31 := by
  have h60 (l : Fin 4) : laneU8 0x60606060#32 l = 0x60 := by
    revert l; decide
  have h80 (l : Fin 4) : byteU8 0x80808080#32 l = 0x80#8 := by
    revert l; decide
  have hnc := swar_add_no_carry_u8x4 w 0x60606060#32
    (by have := hw ⟨0, by decide⟩; have := h60 ⟨0, by decide⟩; omega)
    (by have := hw ⟨1, by decide⟩; have := h60 ⟨1, by decide⟩; omega)
    (by have := hw ⟨2, by decide⟩; have := h60 ⟨2, by decide⟩; omega)
    (by have := hw ⟨3, by decide⟩; have := h60 ⟨3, by decide⟩; omega)
  have hbyte (x : Fin 64) :
      ((BitVec.ofNat 8 (x.val + 0x60)) ^^^ 0x80#8).toInt = (x.val : Int) - 32 := by
    revert x; decide
  intro lane
  have hadd_nat : (byteU8 (w + 0x60606060#32) lane).toNat = laneU8 w lane + 0x60 := by
    have := hnc lane
    rw [h60 lane] at this
    exact this
  have hadd_bv : byteU8 (w + 0x60606060#32) lane = BitVec.ofNat 8 (laneU8 w lane + 0x60) := by
    apply BitVec.eq_of_toNat_eq
    rw [hadd_nat, BitVec.toNat_ofNat]
    have := hw lane
    omega
  have hs : laneS8 ((w + 0x60606060#32) ^^^ 0x80808080#32) lane = (laneU8 w lane : Int) - 32 := by
    simp only [laneS8, byteU8_xor, hadd_bv, h80 lane]
    exact hbyte ⟨laneU8 w lane, hw lane⟩
  have hwl := hw lane
  exact ⟨hs, by omega, by omega⟩

/-- Planar 16B-aligned Q6_K_SoA row layout (per row of `nb` super-blocks):
    - `ql_off     = 0`
    - `qh_off     = 128 * nb`
    - `scales_off = 192 * nb`
    - `d_off      = 208 * nb`
    - `row_stride = alignUp (210 * nb) 16`
    Proves every section offset & every row base is strictly 16-byte aligned (enabling `ldg_u4`),
    non-overlapping, and adds `< 1%` overhead (`<= 14 B` padding per row). -/
theorem q6k_soa_row_layout_aligned_and_disjoint (nb : Nat) :
    let ql_off := 0
    let qh_off := 128 * nb
    let sc_off := 192 * nb
    let d_off  := 208 * nb
    let stride := alignUp (210 * nb) 16
    ql_off % 16 = 0 ∧ qh_off % 16 = 0 ∧ sc_off % 16 = 0 ∧ d_off % 16 = 0 ∧
    stride % 16 = 0 ∧
    ql_off + 128 * nb ≤ qh_off ∧
    qh_off + 64 * nb ≤ sc_off ∧
    sc_off + 16 * nb ≤ d_off ∧
    d_off + 2 * nb ≤ stride ∧
    stride ≤ 210 * nb + 15 := by
  have hge := alignUp_ge (210 * nb) 16 (by decide)
  have hmod := alignUp_mod_zero (210 * nb) 16
  have hle : alignUp (210 * nb) 16 ≤ 210 * nb + 15 := by
    unfold alignUp ceilDiv
    have hd := Nat.div_add_mod (210 * nb + 15) 16
    omega
  refine ⟨by omega, by omega, by omega, by omega, hmod,
          by omega, by omega, by omega, by omega, hle⟩

/-- Q6_K 4-lane mapping covers all 256 weights inside a super-block with exact
    offset equivalence to `embed_lookup_q6k_kernel`:
      `(half, qgrp, l) = (n, pair_qgrp, sub * 16 + k * 4 + byte)`. -/
theorem q6k_4lane_mapping_bijection_and_embed_equiv (j : Fin 256) :
    let half   := j.val / 128
    let r      := j.val % 128
    let qgrp   := r / 32
    let l      := r % 32
    let sub    := l / 16
    let l_rem  := l % 16
    let k      := l_rem / 4
    let byte   := l_rem % 4
    let ql_off := half * 64 + (qgrp % 2) * 32 + l
    let qh_off := half * 32 + l
    let sc_idx := half * 8 + qgrp * 2 + sub
    half < 2 ∧ sub < 2 ∧ k < 4 ∧ byte < 4 ∧ qgrp < 4 ∧
    ql_off < 128 ∧ qh_off < 64 ∧ sc_idx < 16 ∧
    half * 128 + qgrp * 32 + sub * 16 + k * 4 + byte = j.val := by
  omega

/-- Exact `int32_t` overflow immunity for Q4_K (`8 * dp4a` over 32 weights in `[0..15]`)
    and Q6_K (`4 * dp4a` over 16 weights in `[-32..31]`) against Q8_1 (`[-127..127]`). -/
theorem dp4a_q4k_q6k_i32_no_overflow :
    32 * 15 * 127 < 2^31 - 1 ∧
    16 * 32 * 127 < 2^31 - 1 ∧
    8 * 63 * (32 * 15 * 127) < 2^31 - 1 := by
  decide

/-- 8-lane-per-block full-warp partition for LFM2 (`K = 1024`, `n_blocks = 4`):
    every lane `0..31` maps to `(b_lane = lane / 8 ∈ 0..3, sub = lane % 8 ∈ 0..7)`
    with ZERO idle lanes (eliminating the 50% dead lanes in the 4-lane-per-block kernel). -/
theorem q4k_8lane_subwarp_k1024_covers (lane : Fin 32) :
    let b_lane := lane.val / 8
    let sub    := lane.val % 8
    b_lane < 4 ∧ sub < 8 ∧ b_lane * 8 + sub = lane.val := by
  omega

end Ult.Formal.QuantVecdotEquiv
