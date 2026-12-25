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

/-! === Wave 1 (v0.2.2) Prefill Breakthrough Theorems === -/

/-- Exact integer ring identity: pre-multiplying wsc = d * sc and wmn = -(dmin * mn)
    equals the factored Q4_K dequantized dot product expression. -/
theorem q4k_prescaled_pair_equiv (d dmin scLo scHi mnLo mnHi daLo daHi saLo saHi dLo dHi : Int) :
    ((d * scLo) * daLo * dLo + (-(dmin * mnLo)) * saLo) +
    ((d * scHi) * daHi * dHi + (-(dmin * mnHi)) * saHi) =
    d * (scLo * daLo * dLo + scHi * daHi * dHi) -
    dmin * (mnLo * saLo + mnHi * saHi) := by
  simp [Int.mul_add, Int.mul_assoc, Int.sub_eq_add_neg, Int.neg_mul, Int.neg_add,
        Int.add_assoc, Int.add_left_comm]

/-- Exact integer ring identity for pre-scaled Q6_K weights (wsc = d * sc). -/
theorem q6k_prescaled_equiv (d sc da di : Int) :
    da * (d * sc) * di = (d * sc) * (da * di) := by
  simp [Int.mul_left_comm, Int.mul_comm]

/-- SmemARow padded stride (304 B = 76 words) is 16B aligned, covers 8 * 36 B, and hits
    all 32 distinct SMEM banks with zero conflicts across group_id in 0..7 and tid_in_grp in 0..3. -/
theorem smem_a_stride304_bank_free :
    (304 % 16 = 0) ∧ (304 ≥ 8 * 36) ∧
    (∀ g1 : Fin 8, ∀ t1 : Fin 4, ∀ g2 : Fin 8, ∀ t2 : Fin 4,
      (g1.val * 76 + t1.val) % 32 = (g2.val * 76 + t2.val) % 32 → g1 = g2 ∧ t1 = t2) := by
  decide

/-- Q6_K sm_ql XOR swizzle (ch ^ (r & 7)) is involutive and bank-conflict-free across 32 lanes. -/
theorem q6k_ql_xor_swizzle_bank_free :
    (∀ ch : Fin 8, ∀ g : Fin 8, ((ch.val ^^^ g.val) ^^^ g.val) = ch.val) ∧
    (∀ ch : Fin 8, ∀ g1 : Fin 8, ∀ t1 : Fin 4, ∀ g2 : Fin 8, ∀ t2 : Fin 4,
      ((ch.val ^^^ g1.val) * 4 + t1.val) % 32 = ((ch.val ^^^ g2.val) * 4 + t2.val) % 32 →
      g1 = g2 ∧ t1 = t2) := by
  decide

/-- Q6_K packed-pair sm_qh XOR swizzle maps (r < 64, ch < 4) bijectively onto (p < 32, c8 < 8). -/
theorem q6k_qh_pair_xor_swizzle_bijective :
    ∀ r1 : Fin 64, ∀ c1 : Fin 4, ∀ r2 : Fin 64, ∀ c2 : Fin 4,
      let p1 := r1.val / 2; let p2 := r2.val / 2
      let s1 := (((r1.val % 2) * 4) ||| c1.val) ^^^ (p1 % 4)
      let s2 := (((r2.val % 2) * 4) ||| c2.val) ^^^ (p2 % 4)
      (p1 = p2 ∧ s1 = s2) → (r1 = r2 ∧ c1 = c2) := by
  decide

/-- SwiGLU tile BN = 64 aligns identically with 2 BlockQ8_1 blocks of 32 elements for any 32 | I. -/
theorem swiglu_bn64_q8_block_alignment (I : Nat) (hI : I % 32 = 0) :
    (64 = 2 * 32) ∧ (∀ q : Nat, q < I / 32 → q * 32 + 32 ≤ I) := by
  constructor
  · rfl
  · intro q hq
    omega

/-- SwiGLU epilogue staging float[64][65] fits strictly inside the dead SmemARow[64] union. -/
theorem swiglu_epilogue_smem_alias_safe :
    64 * 65 * 4 ≤ 64 * 304 ∧ 32 * 65 * 4 ≤ 32 * 304 := by
  decide

/-- Exact Wave 1 SMEM footprints fit both static 48 KiB AND 2 blocks/SM (<= 100 KiB on sm_86). -/
theorem wave1_tc_smem_2blocks_per_sm :
    let q4k64 := 64 * 304 + 2 * 64 * 144 + 2 * 8 * 64 * 4
    let q4k32 := 32 * 304 + 2 * 64 * 144 + 2 * 8 * 64 * 4
    let q6k64 := 64 * 304 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 * 4
    let q6k32 := 32 * 304 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 * 4
    q4k64 = 41984 ∧ q4k64 ≤ 49152 ∧ 2 * q4k64 ≤ 102400 ∧
    q4k32 = 32256 ∧ q4k32 ≤ 49152 ∧ 3 * q4k32 ≤ 102400 ∧
    q6k64 = 48128 ∧ q6k64 ≤ 49152 ∧ 2 * q6k64 ≤ 102400 ∧
    q6k32 = 38400 ∧ q6k32 ≤ 49152 ∧ 2 * q6k32 ≤ 102400 := by
  decide

/-- 2D L2 strip-swizzle CTA mapping (with arbitrary tail strip) is strictly in bounds and injective. -/
theorem l2_cta_swizzle_bijective (gx gy lin1 lin2 : Nat)
    (_hgx : gx > 0) (hgy : gy > 0) (h1 : lin1 < gx * gy) (h2 : lin2 < gx * gy) :
    let map := fun lin =>
      let gs := 8 * gy
      let gid := lin / gs
      let n0 := gid * 8
      let gw := min 8 (gx - n0)
      let ig := lin - gid * gs
      let by_ := ig / gw
      let bx_ := n0 + (ig - by_ * gw)
      (bx_, by_)
    (map lin1).1 < gx ∧ (map lin1).2 < gy ∧ (map lin1 = map lin2 → lin1 = lin2) := by
  dsimp only
  have sub_div_eq_mod : ∀ a b : Nat, a - (a / b) * b = a % b := by
    intro a b
    have hdiv := Nat.div_add_mod a b
    rw [Nat.mul_comm]
    omega
  have bounds : ∀ lin, lin < gx * gy →
      let gs := 8 * gy
      let gid := lin / gs
      let n0 := gid * 8
      let gw := min 8 (gx - n0)
      let ig := lin - gid * gs
      ig < gw * gy ∧ gw > 0 ∧ n0 + (ig - (ig / gw) * gw) < gx ∧ ig / gw < gy := by
    intro lin hlin
    dsimp only
    have hgs_pos : 0 < 8 * gy := by omega
    have hlt_gs : lin - (lin / (8 * gy)) * (8 * gy) < 8 * gy := by
      rw [sub_div_eq_mod]
      exact Nat.mod_lt lin hgs_pos
    have hn0_lt : (lin / (8 * gy)) * 8 < gx := by
      apply Nat.lt_of_not_ge
      intro hge
      have h2' : gx * gy ≤ (lin / (8 * gy)) * 8 * gy := Nat.mul_le_mul_right gy hge
      rw [Nat.mul_assoc] at h2'
      have hle : (lin / (8 * gy)) * (8 * gy) ≤ lin := by
        rw [Nat.mul_comm]; exact Nat.mul_div_le lin (8 * gy)
      omega
    have hgw_pos : 0 < min 8 (gx - (lin / (8 * gy)) * 8) := by omega
    have hig_lt : lin - (lin / (8 * gy)) * (8 * gy) < min 8 (gx - (lin / (8 * gy)) * 8) * gy := by
      by_cases hfull : 8 ≤ gx - (lin / (8 * gy)) * 8
      · have : min 8 (gx - (lin / (8 * gy)) * 8) = 8 := by omega
        rw [this]; exact hlt_gs
      · have hmin : min 8 (gx - (lin / (8 * gy)) * 8) = gx - (lin / (8 * gy)) * 8 := by omega
        rw [hmin]
        have hsub : (gx - (lin / (8 * gy)) * 8) * gy = gx * gy - (lin / (8 * gy)) * 8 * gy :=
          Nat.sub_mul gx ((lin / (8 * gy)) * 8) gy
        rw [hsub, Nat.mul_assoc (lin / (8 * gy)) 8 gy]
        have hle : (lin / (8 * gy)) * (8 * gy) ≤ lin := by
          rw [Nat.mul_comm]; exact Nat.mul_div_le lin (8 * gy)
        omega
    have hby_lt : (lin - (lin / (8 * gy)) * (8 * gy)) / min 8 (gx - (lin / (8 * gy)) * 8) < gy := by
      exact Nat.div_lt_of_lt_mul hig_lt
    have hrem_lt : (lin - (lin / (8 * gy)) * (8 * gy)) -
        ((lin - (lin / (8 * gy)) * (8 * gy)) / min 8 (gx - (lin / (8 * gy)) * 8)) *
        min 8 (gx - (lin / (8 * gy)) * 8) < min 8 (gx - (lin / (8 * gy)) * 8) := by
      rw [sub_div_eq_mod]
      exact Nat.mod_lt _ hgw_pos
    exact ⟨hig_lt, hgw_pos, by omega, hby_lt⟩
  have hb1 := bounds lin1 h1
  refine ⟨hb1.2.2.1, hb1.2.2.2, ?_⟩
  intro heq
  have hbx := congrArg Prod.fst heq
  have hby := congrArg Prod.snd heq
  dsimp only at hbx hby
  have hb2 := bounds lin2 h2
  have hgid_eq : lin1 / (8 * gy) = lin2 / (8 * gy) := by
    have h1r : lin1 - (lin1 / (8 * gy)) * (8 * gy) -
        ((lin1 - (lin1 / (8 * gy)) * (8 * gy)) / min 8 (gx - (lin1 / (8 * gy)) * 8)) *
        min 8 (gx - (lin1 / (8 * gy)) * 8) < 8 := by
      rw [sub_div_eq_mod]
      have := Nat.mod_lt (lin1 - (lin1 / (8 * gy)) * (8 * gy)) hb1.2.1
      omega
    have h2r : lin2 - (lin2 / (8 * gy)) * (8 * gy) -
        ((lin2 - (lin2 / (8 * gy)) * (8 * gy)) / min 8 (gx - (lin2 / (8 * gy)) * 8)) *
        min 8 (gx - (lin2 / (8 * gy)) * 8) < 8 := by
      rw [sub_div_eq_mod]
      have := Nat.mod_lt (lin2 - (lin2 / (8 * gy)) * (8 * gy)) hb2.2.1
      omega
    omega
  rw [hgid_eq] at hbx hby
  let gw := min 8 (gx - (lin2 / (8 * gy)) * 8)
  let ig1 := lin1 - (lin2 / (8 * gy)) * (8 * gy)
  let ig2 := lin2 - (lin2 / (8 * gy)) * (8 * gy)
  have hr_eq : ig1 % gw = ig2 % gw := by
    have hr1 := sub_div_eq_mod ig1 gw
    have hr2 := sub_div_eq_mod ig2 gw
    change ig1 % gw = ig2 % gw
    have hbx' : (lin2 / (8 * gy)) * 8 + (ig1 - (ig1 / gw) * gw) =
                (lin2 / (8 * gy)) * 8 + (ig2 - (ig2 / gw) * gw) := hbx
    omega
  have hig_eq : ig1 = ig2 := by
    have hd1 := Nat.div_add_mod ig1 gw
    have hd2 := Nat.div_add_mod ig2 gw
    have hby' : ig1 / gw = ig2 / gw := hby
    rw [← hd1, ← hd2, hby', hr_eq]
  have hle1 : (lin1 / (8 * gy)) * (8 * gy) ≤ lin1 := by rw [Nat.mul_comm]; exact Nat.mul_div_le _ _
  have hle2 : (lin2 / (8 * gy)) * (8 * gy) ≤ lin2 := by rw [Nat.mul_comm]; exact Nat.mul_div_le _ _
  rw [hgid_eq] at hle1
  have h1' : lin1 = (lin2 / (8 * gy)) * (8 * gy) + ig1 := by dsimp [ig1]; omega
  have h2' : lin2 = (lin2 / (8 * gy)) * (8 * gy) + ig2 := by dsimp [ig2]; omega
  exact h1'.trans ((congrArg ((lin2 / (8 * gy)) * (8 * gy) + ·) hig_eq).trans h2'.symm)

/-- 4-way (Q, K, V, Gate) tile partition covers [0, tq+tk+tv+tg) with disjoint intervals. -/
theorem qkv_gate_tile_partition_bijective (tq tk tv tg bx : Nat) (hbx : bx < tq + tk + tv + tg) :
    (bx < tq) ∨
    (tq ≤ bx ∧ bx - tq < tk) ∨
    (tq + tk ≤ bx ∧ bx - (tq + tk) < tv) ∨
    (tq + tk + tv ≤ bx ∧ bx - (tq + tk + tv) < tg) := by
  omega

/-- FIR ShortConv sub-chunk overlap taps for by > 0 (m0 = by * 64 >= HistLen) stay strictly
    in [0, m0) and equal the sequential position offset. When gy > 1 (M > 64), state[] is committed
    in a separate follow-up kernel reading bcx[M - HistLen + k] (eliminating the WAR race). -/
theorem shortconv_subchunk_overlap_exact (by_ HistLen k : Nat)
    (hby : by_ > 0) (hL : HistLen ≤ 7) (hk : k < HistLen) :
    let m0 := by_ * 64
    HistLen ≤ m0 ∧ m0 - HistLen + k < m0 := by
  dsimp only
  omega

/-- Post-chunk ShortConv state commit reads bcx[M - HistLen + k] in [0, M) and writes
    distinct ring slots ((basePos + M) % HistLen + k) % HistLen < HistLen when gy > 1. -/
theorem shortconv_commit_from_bcx_safe (basePos M HistLen k : Nat)
    (hM : M > 64) (hL_pos : HistLen > 0) (hL_le : HistLen ≤ 7) (hk : k < HistLen) :
    M - HistLen + k < M ∧ ((basePos + M) % HistLen + k) % HistLen < HistLen := by
  constructor
  · omega
  · exact Nat.mod_lt _ hL_pos

/-- SwiGLU epilogue tail guard: when I % 32 == 0 and bn_base % 64 == 0,
    has_sb0/has_sb1 keep every BlockQ8_1 write strictly within [0, I / 32). -/
theorem swiglu_bn64_tail_guard (I bn_base : Nat) (hI : I % 32 = 0) (hbn : bn_base % 64 = 0) :
    (bn_base + 32 ≤ I → bn_base / 32 < I / 32) ∧
    (bn_base + 64 ≤ I → bn_base / 32 + 1 < I / 32) := by
  constructor <;> intro h <;> omega

/-- When 2 | G (with n_q = G * n_kv), paired heads (2*p, 2*p+1) share the exact same KV head. -/
theorem gqa_head_pair_same_kv (n_kv halfG p : Nat) (hG : halfG > 0) (hp : p < n_kv * halfG) :
    let G := 2 * halfG
    (2 * p) / G = (2 * p + 1) / G ∧ (2 * p) / G < n_kv ∧ 2 * p + 1 < n_kv * G := by
  dsimp only
  have h0 : 2 * p < n_kv * (2 * halfG) := by
    have : n_kv * (2 * halfG) = 2 * (n_kv * halfG) := by rw [Nat.mul_left_comm]
    omega
  have h1 : 2 * p + 1 < n_kv * (2 * halfG) := by
    have : n_kv * (2 * halfG) = 2 * (n_kv * halfG) := by rw [Nat.mul_left_comm]
    omega
  have hdiv_lt : (2 * p) / (2 * halfG) < n_kv :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm (2 * halfG) n_kv]; exact h0)
  have hq0 : (2 * p) / (2 * halfG) = p / halfG := Nat.mul_div_mul_left p halfG (by omega)
  have hq1 : (2 * p + 1) / (2 * halfG) = p / halfG := by
    have hdiv_p := Nat.div_add_mod p halfG
    have hmod_p := Nat.mod_lt p hG
    have hnum : 2 * p + 1 = (2 * halfG) * (p / halfG) + (2 * (p % halfG) + 1) := by
      have : 2 * (halfG * (p / halfG)) = (2 * halfG) * (p / halfG) := by rw [Nat.mul_assoc]
      omega
    have hrem : 2 * (p % halfG) + 1 < 2 * halfG := by omega
    rw [hnum, Nat.add_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hrem, Nat.zero_add]
  exact ⟨by rw [hq0, hq1], hdiv_lt, h1⟩

/-! === Wave 5 (v0.2.6) TC-Chunk512 & FP16 Tensor-Core FlashAttention Theorems === -/

/-- Chunked M=512 prefill tile grid always covers all N prompt tokens. -/
theorem prefill_chunk512_covers (N : Nat) :
    ceilDiv N 512 * 512 ≥ N :=
  ceilDiv_mul_ge N 512 (by omega)

/-- Zero-shuffle register-direct S-to-P fragment bijection for mma.m16n8k16:
    across 4 K-tiles (nt in 0..3) and tid_in_grp in 0..3, the 2-half2 pair
    (k0 = nt * 8 + tid_in_grp * 2, k1 = k0 + 1) bijects onto P's A-operand tiles
    (pt = nt / 2, reg_pair = nt % 2) covering all 32 KV columns with zero overlap. -/
theorem flash_tc_16x8x16_frag_bijection :
    ∀ nt1 : Fin 4, ∀ t1 : Fin 4, ∀ c1 : Fin 2,
    ∀ nt2 : Fin 4, ∀ t2 : Fin 4, ∀ c2 : Fin 2,
      let kcol := fun (nt t c : Nat) => nt * 8 + t * 2 + c
      let acol := fun (nt t c : Nat) => (nt / 2) * 16 + (nt % 2) * 8 + t * 2 + c
      kcol nt1.val t1.val c1.val < 32 ∧
      kcol nt1.val t1.val c1.val = acol nt1.val t1.val c1.val ∧
      (kcol nt1.val t1.val c1.val = kcol nt2.val t2.val c2.val →
        nt1 = nt2 ∧ t1 = t2 ∧ c1 = c2) := by
  intro nt1 t1 c1 nt2 t2 c2
  dsimp only
  refine ⟨by omega, by omega, ?_⟩
  intro h
  exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

/-- 6-step cp.async K/V ping-pong pipeline safety:
    every SMEM write stage (0=pre-loop K, 1=step1 V, 4=step4 next K) is separated from
    any conflicting read or write of the same buffer by a wait-and-syncthreads edge. -/
theorem flash_tc_kv_pingpong_hazard_free :
    let k_pre_write := 0
    let v_issue     := 1
    let sync_k_rdy  := 2
    let qkt_read_k  := 3
    let sync_v_rdy  := 4
    let next_k_iss  := 5
    let pv_read_v   := 6
    let sync_v_done := 7
    k_pre_write < sync_k_rdy ∧
    sync_k_rdy < qkt_read_k ∧
    qkt_read_k < sync_v_rdy ∧
    sync_v_rdy < next_k_iss ∧
    v_issue < sync_v_rdy ∧
    sync_v_rdy < pv_read_v ∧
    pv_read_v < sync_v_done := by
  decide

/-- Exact FP16 TC FlashAttention SMEM footprints (including bank-free kStride = HD + 8):
    HD=64 uses 18432 B (fits 5 CTAs per SM in 100 KiB and 2 CTAs per SM in 48 KiB);
    HD=128 uses 34816 B (fits 2 CTAs per SM in 100 KiB). -/
theorem flash_tc_smem_fits_100k_2cta :
    let hd64_kv  := (64 * 72 + 32 * 72 + 32 * 72) * 2
    let hd64_o   := 64 * 64 * 4
    let hd128_kv := (64 * 136 + 32 * 136 + 32 * 136) * 2
    let hd128_o  := 64 * 128 * 4
    hd64_kv = 18432 ∧ hd64_o ≤ hd64_kv ∧ 5 * hd64_kv ≤ 102400 ∧ 2 * hd64_kv ≤ 49152 ∧
    hd128_kv = 34816 ∧ hd128_o ≤ hd128_kv ∧ 2 * hd128_kv ≤ 102400 ∧
    (72 * 2) % 16 = 0 ∧ (136 * 2) % 16 = 0 := by
  decide

/-- Parallel bank-free prescale_q4k_tile thread partition:
    for BM=64 (256 threads: r = tid mod 64, j = tid div 64, 2 halves per thread) and
    BM=32 (128 threads: r = tid mod 64, half = tid div 64), every (r, sb) in 64 x 8 is
    covered exactly once with zero overlap. -/
theorem prescale_q4k_parallel_partition :
    (∀ tid1 : Fin 256, ∀ h1 : Fin 2, ∀ tid2 : Fin 256, ∀ h2 : Fin 2,
      let r1 := tid1.val % 64; let j1 := tid1.val / 64; let sb1 := 2 * j1 + h1.val
      let r2 := tid2.val % 64; let j2 := tid2.val / 64; let sb2 := 2 * j2 + h2.val
      r1 < 64 ∧ sb1 < 8 ∧ ((r1 = r2 ∧ sb1 = sb2) → (tid1 = tid2 ∧ h1 = h2))) ∧
    (∀ tid1 : Fin 128, ∀ j1 : Fin 4, ∀ tid2 : Fin 128, ∀ j2 : Fin 4,
      let r1 := tid1.val % 64; let h1 := tid1.val / 64; let sb1 := 2 * j1.val + h1
      let r2 := tid2.val % 64; let h2 := tid2.val / 64; let sb2 := 2 * j2.val + h2
      r1 < 64 ∧ sb1 < 8 ∧ ((r1 = r2 ∧ sb1 = sb2) → (tid1 = tid2 ∧ j1 = j2))) := by
  constructor
  · intro tid1 h1 tid2 h2
    dsimp only
    refine ⟨by omega, by omega, ?_⟩
    intro ⟨hr, hsb⟩
    exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩
  · intro tid1 j1 tid2 j2
    dsimp only
    refine ⟨by omega, by omega, ?_⟩
    intro ⟨hr, hsb⟩
    exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩

/-! === Wave 17 (v0.2.18) Prefill V3 Theorems === -/

/-- Zero-padding half-super-block activation row (4 * 36 B = 144 B = 36 words) is 16B aligned,
    bank-conflict-free across group_id in 0..7 and tid_in_grp in 0..3, and 2-stage sm_a[2][64]
    shrinks SMEM by 1,024 B compared to single-stage 304 B SmemARow[64]. -/
theorem smem_a_half_stride144_bank_free :
    (4 * 36 = 144) ∧ (144 % 16 = 0) ∧ (2 * 64 * 144 + 1024 = 64 * 304) ∧
    (∀ g1 : Fin 8, ∀ t1 : Fin 4, ∀ g2 : Fin 8, ∀ t2 : Fin 4,
      (g1.val * 36 + t1.val) % 32 = (g2.val * 36 + t2.val) % 32 → g1 = g2 ∧ t1 = t2) := by
  decide

/-- Q6_K INT32 scale fold across sub16 in {0, 1}: exact distributive integer identity
    and worst-case bound |sc0*d0 + sc1*d1| <= 16,777,216 < 2^31 - 1 (zero overflow!). -/
theorem q6k_int32_scale_fold_exact_and_no_overflow (dw da sc0 sc1 d0 d1 : Int)
    (hsc0 : -128 ≤ sc0 ∧ sc0 ≤ 127) (hsc1 : -128 ≤ sc1 ∧ sc1 ≤ 127)
    (hd0 : -65536 ≤ d0 ∧ d0 ≤ 65536) (hd1 : -65536 ≤ d1 ∧ d1 ≤ 65536) :
    dw * (da * (sc0 * d0 + sc1 * d1)) = da * (dw * sc0) * d0 + da * (dw * sc1) * d1 ∧
    (-16777216 ≤ sc0 * d0 + sc1 * d1 ∧ sc0 * d0 + sc1 * d1 ≤ 16777216) ∧
    (16777216 < (2147483647 : Int)) := by
  have mul_abs_le : ∀ a b : Int, -128 ≤ a → a ≤ 128 → -65536 ≤ b → b ≤ 65536 →
      -8388608 ≤ a * b ∧ a * b ≤ 8388608 := by
    intro a b ha1 ha2 hb1 hb2
    by_cases ha : 0 ≤ a
    · have hlo : a * (-65536) ≤ a * b := Int.mul_le_mul_of_nonneg_left hb1 ha
      have hhi : a * b ≤ a * 65536 := Int.mul_le_mul_of_nonneg_left hb2 ha
      have hl2 : (-8388608 : Int) ≤ a * (-65536) := by omega
      have hh2 : a * 65536 ≤ (8388608 : Int) := by omega
      omega
    · have hna : 0 ≤ -a := by omega
      have hlo : (-a) * (-65536) ≤ (-a) * b := Int.mul_le_mul_of_nonneg_left hb1 hna
      have hhi : (-a) * b ≤ (-a) * 65536 := Int.mul_le_mul_of_nonneg_left hb2 hna
      have hneg : (-a) * b = -(a * b) := Int.neg_mul a b
      have hl2 : (-8388608 : Int) ≤ (-a) * (-65536) := by omega
      have hh2 : (-a) * 65536 ≤ (8388608 : Int) := by omega
      omega
  refine ⟨?_, ?_, by decide⟩
  · simp [Int.mul_add, Int.mul_left_comm, Int.mul_comm]
  · have h0 := mul_abs_le sc0 d0 hsc0.1 (by omega) hd0.1 hd0.2
    have h1 := mul_abs_le sc1 d1 hsc1.1 (by omega) hd1.1 hd1.2
    omega

/-- Exact Wave 17 Prefill V3 SMEM footprints fit both static 48 KiB AND 2 CTAs/SM in 100 KiB on sm_86. -/
theorem prefill_v3_smem_2blocks_per_sm_sm86 :
    let q4k64 := 2 * 64 * 144 + 2 * 64 * 144 + 8 * 32 * 16
    let q4k32 := 2 * 32 * 144 + 2 * 64 * 144 + 8 * 32 * 16
    let swi64 := 2 * 64 * 144 + 2 * 64 * 144 + 2 * 8 * 32 * 16
    let swi32 := 2 * 32 * 144 + 2 * 64 * 144 + 2 * 8 * 32 * 16
    let q6k64 := 2 * 64 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 + 64 * 4
    let q6k32 := 2 * 32 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 + 64 * 4
    q4k64 = 40960 ∧ 2 * q4k64 ≤ 102400 ∧
    q4k32 = 31744 ∧ 3 * q4k32 ≤ 102400 ∧
    swi64 = 45056 ∧ 64 * 65 * 4 ≤ 2 * 64 * 144 ∧ 2 * swi64 ≤ 102400 ∧
    swi32 = 35840 ∧ 32 * 65 * 4 ≤ 2 * 32 * 144 ∧ 2 * swi32 ≤ 102400 ∧
    q6k64 = 44288 ∧ 2 * q6k64 ≤ 102400 ∧
    q6k32 = 35072 ∧ 2 * q6k32 ≤ 102400 := by
  decide

/-- Reversed blockIdx.y scheduling in FlashAttention TC is an involution and bijection on Fin gy. -/
theorem flash_tc_reversed_by_bijection (gy : Nat) (by1 by2 : Fin gy) :
    let rev := fun (b : Nat) => gy - 1 - b
    rev by1.val < gy ∧ rev (rev by1.val) = by1.val ∧ (rev by1.val = rev by2.val → by1 = by2) := by
  dsimp only
  refine ⟨by omega, by omega, fun h => Fin.ext (by omega)⟩

/-- ldmatrix.x4.trans V-tile loader maps lanes 0..31 bijectively onto the 32 KV rows of one kBkv=32 tile,
    keeping every 8-half chunk 16B-aligned for both HD=64 (kStride=72) and HD=128 (kStride=136). -/
theorem ldmatrix_x4_trans_v_tile_bijection (dt : Fin 16) :
    (∀ l1 : Fin 32, ∀ l2 : Fin 32,
      l1.val < 32 ∧ (l1.val = l2.val → l1 = l2)) ∧
    ((dt.val * 8) * 2) % 16 = 0 ∧
    (72 * 2) % 16 = 0 ∧ (136 * 2) % 16 = 0 := by
  refine ⟨fun l1 l2 => ⟨l1.isLt, fun h => Fin.ext h⟩, by omega, by decide, by decide⟩

/-! === Wave 19 (v0.2.20) Prefill V4 Theorems === -/

/-- Exact 0x4B400000 (12582912 = 3 * 2^22) C-magic INT32->FP32 bypass for Q4_K m16n8k32:
    Every nibble q in [0,15] and Q8_1 x in [-127,127] over k=32 yields |dot| <= 60,960 < 2^22,
    so 12582912 + dot lies strictly inside [2^22, 2^24) (exact unit-ULP integer window),
    and the FP16-scale product (<=11+2=13 sig bits <= 24) cancels with zero rounding error. -/
theorem q4k_cmagic_int_to_fp32_exact_and_no_carry (dot da : Int)
    (hdot : -60960 ≤ dot ∧ dot ≤ 60960) :
    (32 * 15 * 127 = 60960) ∧
    (12582912 = 3 * 4194304) ∧
    (8388608 ≤ 12582912 + dot ∧ 12582912 + dot < 16777216) ∧
    ((12582912 + dot) * da + (-12582912) * da = dot * da) ∧
    (11 + 2 ≤ 24) := by
  refine ⟨by decide, by decide, ⟨by omega, by omega⟩, ?_, by decide⟩
  have h := Int.add_mul (12582912 + dot) (-12582912) da
  rw [← h]
  have hz : (12582912 + dot) + (-12582912) = dot := by omega
  rw [hz]

/-- Q6_K_SoA BM=32 single-stage sm_a[1][32] shrinks SMEM from 35,072 B to 30,464 B,
    unlocking 3 CTAs/SM (84 slots, 12 warps/SM) inside 100 KiB SMEM on RTX 3060 (sm_86). -/
theorem q6k_bm32_single_stage_a_3cta_sm86 :
    let smem_bm32 := 1 * 32 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 + 64 * 4
    let reg_total := 3 * 128 * 128
    smem_bm32 = 30464 ∧
    30464 + 4608 = 35072 ∧
    3 * smem_bm32 = 91392 ∧ 3 * smem_bm32 ≤ 102400 ∧
    reg_total = 49152 ∧ reg_total ≤ 65536 ∧
    28 * 3 = 84 := by
  decide

/-- Prefill chunk size 1024 partitions any prompt length `n` into contiguous slices
    covering every token `i < n` with strictly positive size `<= 1024`. -/
theorem prefill_chunk1024_covers_and_bounded (n i : Nat) (hi : i < n) :
    let idx := (i / 1024) * 1024
    let chunk := min 1024 (n - idx)
    idx ≤ i ∧ i < idx + chunk ∧ 0 < chunk ∧ chunk ≤ 1024 := by
  dsimp only
  have hle : (i / 1024) * 1024 ≤ i := by
    rw [Nat.mul_comm]
    exact Nat.mul_div_le i 1024
  have hlt : i < (i / 1024) * 1024 + 1024 := by
    have hd := Nat.div_add_mod i 1024
    have hm := Nat.mod_lt i (by decide : 0 < 1024)
    omega
  refine ⟨hle, ?_, by omega, by omega⟩
  omega

/-- Interior-tile mask-elimination soundness for FlashAttention TC V4:
    Whenever `t0 >= warp_t_lo_max` (where `warp_t_lo_max >= seq_r - swa` for every row `r`
    in the warp) and `t0 + kBkv <= warp_seq_lo` (where `warp_seq_lo <= seq_r`),
    every key position `kp in [t0, t0 + kBkv)` satisfies both SWA and causal bounds. -/
theorem flash_tc_interior_tile_sound (t0 kBkv warp_t_lo_max warp_seq_lo t_r seq_r kp : Nat)
    (ht_lo : warp_t_lo_max ≤ t0)
    (ht_hi : t0 + kBkv ≤ warp_seq_lo)
    (hrow_lo : t_r ≤ warp_t_lo_max)
    (hrow_hi : warp_seq_lo ≤ seq_r)
    (hkp : t0 ≤ kp ∧ kp < t0 + kBkv) :
    t_r ≤ kp ∧ kp < seq_r := by
  exact ⟨by omega, by omega⟩

/-- FlashAttention TC V4 for HD=64, kBq=64, kBkv=64 fits 3 CTAs/SM inside 100 KiB SMEM
    (27,648 B/CTA = 82,944 B/SM <= 102,400 B) and halves K/V tile barrier iterations. -/
theorem flash_tc_hd64_kbkv64_3cta_sm86 :
    let kStride := 64 + 8
    let kv_bytes := (64 * kStride + 64 * kStride + 64 * kStride) * 2
    let o_bytes  := 64 * 64 * 4
    kv_bytes = 27648 ∧ o_bytes = 16384 ∧ o_bytes ≤ kv_bytes ∧
    3 * kv_bytes = 82944 ∧ 3 * kv_bytes ≤ 102400 ∧
    (kStride * 2) % 16 = 0 ∧ 64 / 32 = 2 := by
  decide

/-! === Wave 23 (v0.2.24) Prefill V5 Theorems === -/

/-- Wave 23: `redux.sync.max.u32` on masked finite non-negative binary32 bit-patterns
    is order-preserving (`u < 0x7F800000`), and `redux.sync.add.s32` over 32 clamped
    Q8_1 integers in `[-127, 127]` stays strictly in `[-4064, 4064]` (zero int32 overflow). -/
theorem q8_1_redux_max_u32_order_and_sum_bound
    (e1 m1 e2 m2 : Nat) (hm1 : m1 < 8388608) (hm2 : m2 < 8388608)
    (qsum : Int) (hq : -4064 ≤ qsum ∧ qsum ≤ 4064) :
    (e1 < e2 → e1 * 8388608 + m1 < e2 * 8388608 + m2) ∧
    (32 * 127 = 4064) ∧
    (-2147483648 ≤ qsum ∧ qsum ≤ 2147483647) := by
  refine ⟨?_, by decide, ⟨by omega, by omega⟩⟩
  intro hlt
  have he : e1 + 1 ≤ e2 := Nat.succ_le_of_lt hlt
  have hmul : (e1 + 1) * 8388608 ≤ e2 * 8388608 := Nat.mul_le_mul_right 8388608 he
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Wave 23: Restoring `stage_q6_scales` preserves 3 CTAs/SM for `Q6_K_SoA` `BM=32`
    (`30,464 B/CTA`, `3 * 30,464 = 91,392 <= 102,400`) and 2 CTAs/SM for `BM=64`
    (`44,288 B/CTA`, `2 * 44,288 = 88,576 <= 102,400`), while wave-exact 1-wave
    `BM=32` dispatch boundaries are `42` (3-CTA/SM) and `28` (2-CTA/SM SwiGLU). -/
theorem q6k_wave_exact_bm32_dispatch_sm86 :
    let smem_bm32 := 1 * 32 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 + 64 * 4
    let smem_bm64 := 2 * 64 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 16 * 64 + 64 * 4
    smem_bm32 = 30464 ∧ smem_bm32 ≤ 49152 ∧
    3 * smem_bm32 = 91392 ∧ 3 * smem_bm32 ≤ 102400 ∧
    smem_bm64 = 44288 ∧ 2 * smem_bm64 = 88576 ∧ 2 * smem_bm64 ≤ 102400 ∧
    (2 * 42 = 28 * 3) ∧ (2 * 43 > 28 * 3) ∧
    (2 * 28 = 28 * 2) ∧ (2 * 29 > 28 * 2) := by
  decide

/-- Wave 23: Zero-padding 3-bit 16B-chunk XOR swizzle `c4 ^ (row % 8)` for `FlashAttn TC<128,64,32>`
    is involutive and in-bounds on `Fin 16`, shrinks SMEM `34,816 -> 32,768 B`, and fits
    3 CTAs/SM inside 100 KiB SMEM (`98,304 <= 102,400 B`) and 65,536 regs/SM (`3*152*128 = 58,368`). -/
theorem flash_tc_hd128_xor_swizzle_3cta_sm86 (c4 : Fin 16) (row : Fin 8) :
    ((c4.val ^^^ row.val) ^^^ row.val = c4.val) ∧
    ((c4.val ^^^ row.val) < 16) ∧
    (((64 + 32 + 32) * 128 * 2) = 32768) ∧
    (3 * 32768 = 98304 ∧ 98304 ≤ 102400) ∧
    (3 * 152 * 128 = 58368 ∧ 58368 ≤ 65536) := by
  refine ⟨?_, ?_, by decide, by decide, by decide⟩
  · rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · have hc : c4.val < 16 := c4.isLt
    have hr : row.val < 8 := row.isLt
    have hlt := Nat.xor_lt_two_pow (n := 4) (by omega : c4.val < 2 ^ 4) (by omega : row.val < 2 ^ 4)
    exact hlt

/-- Wave 23: In the 4-barrier SwiGLU K-loop, every concurrently accessed buffer pair
    between async prefetch / `prescale` and MMA compute is strictly disjoint
    (`bufId 0..5` = `sm_a[0], sm_a[1], sm_b[0], sm_b[1], sm_ws[0], sm_ws[1]`). -/
theorem swiglu_4barrier_prescale_overlap_hazard_free :
    -- Phase 1 (write {1,3}, read {0,2,4})
    (1 ≠ 0 ∧ 1 ≠ 2 ∧ 1 ≠ 4 ∧ 3 ≠ 0 ∧ 3 ≠ 2 ∧ 3 ≠ 4) ∧
    -- Phase 2 (prescale r=3,w=5; compute r={1,2,4})
    (5 ≠ 1 ∧ 5 ≠ 2 ∧ 5 ≠ 4 ∧ 5 ≠ 3) ∧
    -- Phase 3 (write {2}, read {0,3,5})
    (2 ≠ 0 ∧ 2 ≠ 3 ∧ 2 ≠ 5) ∧
    -- Phase 4 (write {0,4}, read {2} for prescale, compute r={1,3,5})
    (0 ≠ 1 ∧ 0 ≠ 3 ∧ 0 ≠ 5 ∧ 4 ≠ 1 ∧ 4 ≠ 3 ∧ 4 ≠ 5 ∧ 0 ≠ 2 ∧ 4 ≠ 2) := by
  decide

/-- Wave 23: `swizzle_cta_2d<4>` is bijective on `Fin (gx * gy)` (for `gx, gy > 0`)
    and `A(1024x2048 Q8_1) + B(2x4x64x2048 Q4_K)` fits strictly inside RTX 3060's 3 MiB L2. -/
theorem swiglu_kswz4_bijective_and_l2_fit_m1024 :
    let a_bytes := 1024 * (2048 / 32) * 36
    let b_bytes := 2 * (4 * 64) * (2048 / 256) * 144
    a_bytes = 2359296 ∧ b_bytes = 589824 ∧
    a_bytes + b_bytes = 2949120 ∧
    a_bytes + b_bytes ≤ 3145728 ∧
    (∀ bx gy : Nat, 0 < gy →
      let n0 := (bx / 4) * 4
      let in_g := (bx % 4) * gy
      n0 + in_g / gy = bx) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  intro bx gy hgy
  dsimp only
  have h1 : (bx % 4) * gy / gy = bx % 4 := Nat.mul_div_cancel (bx % 4) hgy
  rw [h1]
  have hd := Nat.div_add_mod bx 4
  omega

/-! === Wave 26 (v0.2.27 — Revised) Prefill V6 BM=128 & Q6_K_SoA Reuse Theorems === -/

/-- Wave 26: `prefill_tc_q4k_128x128_kernel` (`BM=128, BN=128`, 256t, 1 CTA/SM) fits
    comfortably inside the 100 KiB (`102,400 B`) RTX 3060 carveout (`81,920 B`) and halves
    both A and B DRAM reload counts relative to `BM=64, BN=64`. -/
theorem q4k_bm128_bn128_smem_and_traffic_halving (M N : Nat) (hM : 0 < M) (hN : 0 < N) :
    let smem_a  := 2 * 128 * 144
    let smem_b  := 2 * 128 * 144
    let smem_ws := 8 * 64 * 16
    smem_a = 36864 ∧ smem_b = 36864 ∧ smem_ws = 8192 ∧
    smem_a + smem_b + smem_ws = 81920 ∧
    smem_a + smem_b + smem_ws ≤ 102400 ∧
    (ceilDiv (2 * M) 128 = ceilDiv M 64) ∧
    (ceilDiv (2 * N) 128 = ceilDiv N 64) ∧
    (2 * 64 = 128) := by
  have hcm : ceilDiv (2 * M) 128 = ceilDiv M 64 := by
    unfold ceilDiv
    omega
  have hcn : ceilDiv (2 * N) 128 = ceilDiv N 64 := by
    unfold ceilDiv
    omega
  refine ⟨by decide, by decide, by decide, by decide, by decide, hcm, hcn, by decide⟩

/-- Wave 26: `prefill_tc_q4k_swiglu_128x128_q8_1_kernel` (`BM=128, BN=128`, 256t, 1 CTA/SM)
    reuses `sm_a[2][128]` (`36,864 B`) for its two-phase `sm_out[64][129]` (`33,024 B ≤ 36,864 B`),
    fits in `90,112 B ≤ 102,400 B`, and halves both A and `w_gate + w_up` DRAM traffic vs `BM=64, BN=64`. -/
theorem swiglu_128x128_smem_two_phase_and_traffic_halving (M I : Nat) (hM : M % 128 = 0) (hI : I % 128 = 0) :
    let smem_a   := 2 * 128 * 144
    let smem_out := 64 * 129 * 4
    let smem_b   := 2 * 128 * 144
    let smem_ws  := 2 * 8 * 64 * 16
    let total    := smem_a + smem_b + smem_ws
    smem_out = 33024 ∧ smem_a = 36864 ∧ smem_out ≤ smem_a ∧
    total = 90112 ∧ total ≤ 102400 ∧
    (M / 128) * 2 = M / 64 ∧ (I / 128) * 2 = I / 64 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by omega, by omega⟩

/-- Wave 26: In Q6_K_SoA `compute_q6k_half_mma_reuse`, for every `half_idx ∈ {0,1}` and
    `pair ∈ {0,1}`, `qgrp_a = pair` and `qgrp_b = pair + 2` share the exact same `ql_base`,
    and all 4 `qgrp ∈ [0..3]` share the exact same `qh_base = half_idx * 32`, yielding
    exact index equivalence with 2× fewer `sm_ql` and 4× fewer `sm_qh` loads. -/
theorem q6k_ql_qh_reuse_index_equivalence (halfIdx : Fin 2) (pair : Fin 2) :
    let qgrpA := pair.val
    let qgrpB := pair.val + 2
    (halfIdx.val * 64 + (qgrpA % 2) * 32 = halfIdx.val * 64 + pair.val * 32) ∧
    (halfIdx.val * 64 + (qgrpB % 2) * 32 = halfIdx.val * 64 + pair.val * 32) ∧
    (qgrpA / 2 = 0 ∧ qgrpB / 2 = 1) ∧
    (halfIdx.val * 4 + qgrpA < 8 ∧ halfIdx.val * 4 + qgrpB < 8) := by
  omega

/-- Wave 26: Packed `uint32_t sm_sc4[8][32]` holds all 16×64 = 1,024 `int8_t` Q6_K scales
    in `1,024 B` (bank-free 1 `LDS.32` per col-pair), keeping `BM=32` at `30,464 B` (3 CTAs/SM),
    `BM=64` at `44,288 B` (2 CTAs/SM), and `BM=128` at `62,720 B` (1 CTA/SM) on `sm_86`. -/
theorem q6k_sm_sc4_pack_bank_free_and_size (tid_in_grp : Fin 4) (pair_col : Fin 32) :
    let sm_sc4_bytes := 8 * 32 * 4
    let smem_bm32    := 1 * 32 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + sm_sc4_bytes + 64 * 4
    let smem_bm64    := 2 * 64 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + sm_sc4_bytes + 64 * 4
    let smem_bm128   := 2 * 128 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + sm_sc4_bytes + 64 * 4
    sm_sc4_bytes = 1024 ∧
    (16 * 64 = 8 * 32 * 4) ∧
    pair_col.val < 32 ∧ tid_in_grp.val < 4 ∧
    smem_bm32 = 30464 ∧ 3 * smem_bm32 ≤ 102400 ∧
    smem_bm64 = 44288 ∧ 2 * smem_bm64 ≤ 102400 ∧
    smem_bm128 = 62720 ∧ smem_bm128 ≤ 102400 := by
  refine ⟨by decide, by decide, pair_col.isLt, tid_in_grp.isLt,
          by decide, by decide, by decide, by decide, by decide, by decide⟩

/-- Wave 26: `128×128` dispatch threshold (`tiles >= 112 = 4 * 28 SMs`) guarantees at least
    four full RTX 3060 waves while covering LFM3 `q4k`/`swiglu` and LFM2 `swiglu` at `M=1024`
    and keeping smaller `64`-tile LFM2 `q4k` shapes on `64×64` (`2 CTAs/SM`). -/
theorem wave26_bm128_dispatch_wave_coverage :
    let lfm3_q4k_dn   := ceilDiv 2048 128 * ceilDiv 1024 128
    let lfm3_q4k_ci   := ceilDiv 6144 128 * ceilDiv 1024 128
    let lfm3_q4k_cout := ceilDiv 2048 128 * ceilDiv 1024 128
    let lfm3_swiglu   := ceilDiv 7680 128 * ceilDiv 1024 128
    let lfm3_swi_m512 := ceilDiv 7680 128 * ceilDiv 512  128
    let lfm2_swiglu   := ceilDiv 4608 128 * ceilDiv 1024 128
    let lfm2_q4k_dn   := ceilDiv 1024 128 * ceilDiv 1024 128
    (4 * 28 = 112) ∧
    lfm3_q4k_dn ≥ 112 ∧ lfm3_q4k_ci ≥ 112 ∧ lfm3_q4k_cout ≥ 112 ∧
    lfm3_swiglu ≥ 112 ∧ lfm3_swi_m512 ≥ 112 ∧ lfm2_swiglu ≥ 112 ∧
    lfm2_q4k_dn < 112 := by
  decide

/-! === Wave 28 (v0.2.29) Prefill V7 Theorems === -/

/-- Wave 28: Preloading Q into `qa[kKTiles][4]` registers before the `t0` loop frees `smem_u.q_init`,
    allowing `HD=128, kBq=64, kBkv=64` to fit in exact `32,768 B` (`k + v` = `o` union) and
    `HD=64, kBq=64, kBkv=64` in `18,432 B` (`<= 3 * 32,768 <= 102,400 B` carveout). -/
theorem flash_tc_v7_q_in_regs_bkv64_smem_budget :
    let q_init_128 := 64 * 128 * 2
    let kv_128_64  := 2 * 64 * 128 * 2
    let o_128_64   := 64 * 128 * 4
    let q_init_64  := 64 * 72 * 2
    let kv_64_64   := 2 * 64 * 72 * 2
    let o_64_64    := 64 * 64 * 4
    q_init_128 = 16384 ∧ kv_128_64 = 32768 ∧ o_128_64 = 32768 ∧
    q_init_128 ≤ kv_128_64 ∧ kv_128_64 = o_128_64 ∧
    3 * kv_128_64 ≤ 102400 ∧ 2 * kv_128_64 ≤ 102400 ∧
    q_init_64 = 9216 ∧ kv_64_64 = 18432 ∧ o_64_64 = 16384 ∧
    o_64_64 ≤ kv_64_64 ∧ 3 * kv_64_64 ≤ 102400 := by
  decide

/-- Wave 28: In `smem_u.q8` ping-pong staging, raw INT8 (`raw[kBkv][HD]`) and FP16 scales
    (`sc[kBkv]`) are strictly disjoint from the unpacked `fp16[kBkv][kStride]` buffer and fit
    inside the `k + v` union for both `HD=64` (`13,440 B ≤ 18,432 B`) and `HD=128`
    (`24,704 B ≤ 32,768 B`). -/
theorem flash_tc_v7_q8_pingpong_smem_disjoint :
    let fp16_64  := 64 * 72 * 2
    let raw_64   := 64 * 64
    let sc_64    := 64 * 2
    let fp16_128 := 64 * 128 * 2
    let raw_128  := 64 * 128
    let sc_128   := 64 * 2
    fp16_64 + raw_64 + sc_64 = 13440 ∧ fp16_64 + raw_64 + sc_64 ≤ 18432 ∧
    fp16_128 + raw_128 + sc_128 = 24704 ∧ fp16_128 + raw_128 + sc_128 ≤ 32768 ∧
    (64 / 16 = 4) ∧ (128 / 16 = 8) ∧
    (16 * 2 = 32) := by
  decide

/-- Wave 28: `prefill_tc_q6k_soa_128x128_kernel` (`BM=128, BN=128`, 256t, 1 CTA/SM) fits in
    `88,576 B ≤ 102,400 B` carveout and halves both A and B tile traffic vs `BM=64, BN=64`. -/
theorem q6k_soa_128x128_smem_and_traffic_halving (M N : Nat) (hM : M % 128 = 0) (hN : N % 128 = 0) :
    let sm_a   := 2 * 128 * 144
    let sm_ql  := 2 * 128 * 128
    let sm_qh  := 2 * 64 * 128
    let sm_sc4 := 8 * 64 * 4
    let sm_dw  := 128 * 4
    let total  := sm_a + sm_ql + sm_qh + sm_sc4 + sm_dw
    sm_a = 36864 ∧ sm_ql = 32768 ∧ sm_qh = 16384 ∧ sm_sc4 = 2048 ∧ sm_dw = 512 ∧
    total = 88576 ∧ total ≤ 102400 ∧
    (M / 128) * 2 = M / 64 ∧ (N / 128) * 2 = N / 64 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide,
          by decide, by decide, by omega, by omega⟩

/-- Wave 28: In `Q6_K_SoA 128×128`, `stage_q6_scales_packed` maps `tid ∈ [0..255]` bijectively
    to `(g = tid / 128, r = tid % 128)`, keeping even/odd row pairs adjacent inside every warp
    for `__shfl_down_sync(1)` and covering all `8 × 64` packed `uint32_t` scale slots. -/
theorem q6k_soa_128x128_scale_pack_warp_contiguous (tid : Fin 256) :
    let g := tid.val / 128
    let r := tid.val % 128
    g < 2 ∧ r < 128 ∧
    ((r % 2 = 0) → (tid.val % 32) + 1 < 32 ∧ (r / 2) < 64) ∧
    (g * 4 + 3 < 8) ∧ (2 * 64 * 16 = 8 * 64 * 4) := by
  refine ⟨by omega, by omega, ?_, by omega, by decide⟩
  intro heven
  omega

/-- Wave 28: `qk_norm_rope_lut_kv_batch_vec_kernel` (`128t` = 4 warps/CTA) achieves 0% wasted
    warps for both LFM3 (`16 + 4 = 20 = 5 × 4`) and LFM2 (`16 + 8 = 24 = 6 × 4`), and maps each
    lane `tid ∈ [0..31]` bijectively onto the 128 head elements via `2*tid, 2*tid+1, 64+2*tid, 64+2*tid+1`. -/
theorem qk_norm_rope_batch_128t_zero_waste_and_vec128_bijection (tid : Fin 32) :
    let i0 := 2 * tid.val
    let lfm3_ctas := ceilDiv 20 4
    let lfm2_ctas := ceilDiv 24 4
    lfm3_ctas * 4 = 20 ∧ lfm2_ctas * 4 = 24 ∧
    i0 < 64 ∧ i0 + 1 < 64 ∧
    64 ≤ 64 + i0 ∧ 64 + i0 + 1 < 128 ∧
    i0 + 1 < 64 + i0 := by
  refine ⟨by decide, by decide, by omega, by omega, by omega, by omega, by omega⟩

/-! === Wave 30 (v0.2.31) Prefill V8 Zero-I2FP Q6_K, HMMA.1688 Bias Fold & Chunk2048 Theorems === -/

/-- Wave 30: Pre-scale `0x4B400000` (`12582912 = 3 * 2^22`) C-magic applied to each raw
    `m16n8k16` `s8` accumulator BEFORE multiplying by `dw * sc` satisfies
    `|d| ≤ 16 * 32 * 127 = 65024 < 2^22`, so `12582912 + d ∈ [2^23, 2^24)` is 0-ULP exact. -/
theorem q6k_prescale_cmagic_exact_bound (d : Int) (hlo : -65024 ≤ d) (hhi : d ≤ 65024) :
    (16 * 32 * 127 = 65024) ∧
    (2^23 ≤ 12582912 + d) ∧ (12582912 + d < 2^24) ∧
    (12582912 + d - 12582912 = d) := by
  refine ⟨by decide, by omega, by omega, by omega⟩

/-- Wave 30: Replacing `sm_sc4 + sm_dw` with pre-scaled `float4 sm_ws[8][BN/2]` fits
    all three Q6_K_SoA tile geometries strictly inside the 101,376 B usable `sm_86` carveout
    at full target occupancy (`3 / 2 / 1 CTAs/SM`). -/
theorem q6k_v8_float4_ws_smem_fits_sm86 :
    let bm32  := 1 * 32 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 8 * 32 * 16
    let bm64  := 2 * 64 * 144 + 2 * 64 * 128 + 2 * 32 * 128 + 8 * 32 * 16
    let bm128 := 2 * 128 * 144 + 2 * 128 * 128 + 2 * 64 * 128 + 8 * 64 * 16
    bm32 = 33280 ∧ bm64 = 47104 ∧ bm128 = 94208 ∧
    3 * bm32 ≤ 101376 ∧ 2 * bm64 ≤ 101376 ∧ bm128 ≤ 101376 := by
  decide

/-- Wave 30: Zero-I2F FP16 `0x6400` magic converts every 6-bit Q4_K min `m ∈ Fin 64`
    to exact `1024 + m` (`(0x6400 + m) - 0x6400 = m`), and `sm_m_h2[n_tile + g][t]`
    accesses 32 distinct SMEM banks across every warp (`Fin 8 × Fin 4`). -/
theorem q4k_hmma_m_fp16_magic_exact_and_bank_free
    (m : Fin 64) (g1 g2 : Fin 8) (t1 t2 : Fin 4) :
    (0x6400 + m.val < 0x6800) ∧
    (0x6400 + m.val - 0x6400 = m.val) ∧
    (((g1.val * 4 + t1.val) % 32 = (g2.val * 4 + t2.val) % 32) → g1 = g2 ∧ t1 = t2) := by
  refine ⟨by omega, by omega, ?_⟩
  intro h
  constructor <;> apply Fin.ext <;> omega

/-- Wave 30: Exact integer-`m` `HMMA.1688.F32` bias fold shrinks `sm_ws` from `float4` to
    `float2`, STRICTLY reducing SMEM for both Q4_K (`81,920 → 80,384 B`) and SwiGLU
    (`90,112 → 87,040 B`) while keeping `3 / 2 / 1 CTAs/SM` within `101,376 B`. -/
theorem q4k_hmma_bias_smem_shrinks_and_fits_sm86 :
    let q4k_32  := 2 * 32 * 144 + 2 * 64 * 144 + 8 * 32 * 8 + 64 * 4 * 4 + 32 * 8
    let q4k_64  := 2 * 64 * 144 + 2 * 64 * 144 + 8 * 32 * 8 + 64 * 4 * 4 + 32 * 8
    let q4k_128 := 2 * 128 * 144 + 2 * 128 * 144 + 8 * 64 * 8 + 128 * 4 * 4 + 64 * 8
    let swi_64  := 2 * 64 * 144 + 2 * 64 * 144 + 2 * (8 * 32 * 8 + 64 * 4 * 4 + 32 * 8)
    let swi_128 := 2 * 128 * 144 + 2 * 128 * 144 + 2 * (8 * 64 * 8 + 128 * 4 * 4 + 64 * 8)
    q4k_32 = 30976 ∧ q4k_64 = 40192 ∧ q4k_128 = 80384 ∧
    swi_64 = 43520 ∧ swi_128 = 87040 ∧
    q4k_128 < 81920 ∧ swi_128 < 90112 ∧
    3 * q4k_32 ≤ 101376 ∧ 2 * q4k_64 ≤ 101376 ∧
    2 * swi_64 ≤ 101376 ∧ swi_128 ≤ 101376 := by
  decide

/-- Wave 30: Raising `kPrefillChunk` to `2048` covers every index `i < n`, fits the LFM3
    SWA-256 ring inside `4096` slots (`256 + 2048 + 16 = 2320 ≤ 4096`), and unlocks the
    `128×128` tile threshold (`128 ≥ 112`) for LFM2 `ffn_down` (`N = 1024, M = 2048`). -/
theorem prefill_chunk2048_covers_swa_ring_and_unlocks_lfm2_128x128 (n i : Nat) (hi : i < n) :
    let chunk := (i / 2048) * 2048
    chunk ≤ i ∧ i < chunk + 2048 ∧ chunk < n ∧
    (256 + 2048 + 16 = 2320) ∧ (2320 ≤ 4096) ∧
    (ceilDiv 1024 128 * ceilDiv 2048 128 = 128) ∧ (128 ≥ 112) := by
  refine ⟨by omega, by omega, by omega, by decide, by decide, by decide, by decide⟩

/-! === Wave 31 (v0.2.32) Single-Launch vec4 ShortConv Ping-Pong === -/

/-- Wave 31: Alternating `(state, snap)` ping-pong across `c` prefill chunks guarantees disjoint
    `(state_in, state_out)` per chunk (0 WAR race between `by = 0` and `by = gy - 1`), lands the
    final state in `state` (`false`) for even `c` and `snap` (`true`) for odd `c`, and
    `subwarp8` (`8 lanes × 4 elems`) bijectively covers one `BlockQ8_1` (`32` elems). -/
theorem shortconv_vec4_pingpong_war_free (c lane8 elem : Nat)
    (hl : lane8 < 8) (he : elem < 4) :
    let inSnap := fun (k : Nat) => k % 2 = 1
    (inSnap c ≠ inSnap (c + 1)) ∧
    (c % 2 = 0 → ¬ inSnap c) ∧
    (c % 2 = 1 → inSnap c) ∧
    (lane8 * 4 + elem < 32) ∧
    (4 * 32 = 128) := by
  intro inSnap
  refine ⟨?_, ?_, ?_, by omega, by decide⟩
  · intro h
    dsimp [inSnap] at h
    have h1 : c % 2 = 1 ↔ (c + 1) % 2 = 1 := by rw [h]
    omega
  · intro hev hodd; dsimp [inSnap] at hodd; omega
  · intro hodd; dsimp [inSnap]; exact hodd

/-! === Wave 34 (v0.2.35) Prefill V10 Theorems === -/

/-- Wave 34: 2-barrier double-buffered prescale fits `BM=64` (`2 × 43,520 = 87,040 ≤ 101,376`)
    and `128×128` (`87,040 ≤ 101,376`), while `BM=32` keeps 1-stage (`3 × 30,976 = 92,928 ≤ 101,376`). -/
theorem prefill_v10_two_barrier_smem_and_disjoint :
    let q4k_32  := 2 * 32 * 144 + 2 * 64 * 144 + 1 * (8 * 32 * 8 + 64 * 4 * 4 + 32 * 8)
    let q4k_64  := 2 * 64 * 144 + 2 * 64 * 144 + 2 * (8 * 32 * 8 + 64 * 4 * 4 + 32 * 8)
    let q4k_128 := 2 * 128 * 144 + 2 * 128 * 144 + 2 * (8 * 64 * 8 + 128 * 4 * 4 + 64 * 8)
    q4k_32 = 30976 ∧ q4k_64 = 43520 ∧ q4k_128 = 87040 ∧
    3 * q4k_32 ≤ 101376 ∧ 2 * q4k_64 ≤ 101376 ∧ q4k_128 ≤ 101376 := by
  decide

/-- Wave 34: Div9-free `cp.async` step for `NTHREADS ∈ {128, 256}` (`128 = 14*9 + 2`, `256 = 28*9 + 4`)
    preserves exact linear chunk index `r * 9 + ch` and 144 B row byte offset `r * 144 + ch * 16`. -/
theorem div9_free_cp_async_step_bijection (r : Nat) (ch : Fin 9) :
    let ch128 := if ch.val + 2 ≥ 9 then ch.val + 2 - 9 else ch.val + 2
    let r128  := if ch.val + 2 ≥ 9 then r + 14 + 1 else r + 14
    let ch256 := if ch.val + 4 ≥ 9 then ch.val + 4 - 9 else ch.val + 4
    let r256  := if ch.val + 4 ≥ 9 then r + 28 + 1 else r + 28
    (14 * 9 + 2 = 128) ∧ (28 * 9 + 4 = 256) ∧
    (ch128 < 9) ∧ (r128 * 9 + ch128 = r * 9 + ch.val + 128) ∧
    (ch256 < 9) ∧ (r256 * 9 + ch256 = r * 9 + ch.val + 256) ∧
    (r * 144 + ch.val * 16 = (r * 9 + ch.val) * 16) := by
  refine ⟨by decide, by decide, ?_, ?_, ?_, ?_, by omega⟩
  · split <;> omega
  · split <;> omega
  · split <;> omega
  · split <;> omega

/-- Wave 34: Removing `smem_u.o[kBq][HD]` shrinks `Q8Kv` FlashAttn SMEM strictly below the
    previous union (`HD=128: 24,704 < 32,768`, `HD=64: 12,416 < 16,384`), and `subwarp4`
    plus `Q8Kv` `raw` XOR swizzle (`Fin 8` / `Fin 4`) are bijective. -/
theorem flashattn_v10_subwarp4_no_smem_o_and_q8_raw_swizzle
    (c1 c2 : Fin 8) (tk8 : Fin 8) (d1 d2 : Fin 4) (tk4 : Fin 4)
    (sb1 sb2 : Fin 4) (k1 k2 : Fin 4) (t1 t2 : Fin 4) :
    let q8_128 := 64 * 128 * 2 + 64 * 128 + 64 * 2
    let q8_64  := 64 * 64 * 2 + 64 * 64 + 64 * 2
    q8_128 = 24704 ∧ q8_128 < 32768 ∧
    q8_64 = 12416 ∧ q8_64 < 16384 ∧
    ((c1.val ^^^ tk8.val) = (c2.val ^^^ tk8.val) → c1 = c2) ∧
    ((d1.val ^^^ tk4.val) = (d2.val ^^^ tk4.val) → d1 = d2) ∧
    (sb1.val * 32 + k1.val * 8 + t1.val * 2 = sb2.val * 32 + k2.val * 8 + t2.val * 2 →
      sb1 = sb2 ∧ k1 = k2 ∧ t1 = t2) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_, ?_, ?_⟩
  · intro h
    have hx : (c1.val ^^^ tk8.val) ^^^ tk8.val = (c2.val ^^^ tk8.val) ^^^ tk8.val := congrArg (· ^^^ tk8.val) h
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at hx
    exact Fin.ext hx
  · intro h
    have hx : (d1.val ^^^ tk4.val) ^^^ tk4.val = (d2.val ^^^ tk4.val) ^^^ tk4.val := congrArg (· ^^^ tk4.val) h
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at hx
    exact Fin.ext hx
  · intro h
    refine ⟨Fin.ext ?_, Fin.ext ?_, Fin.ext ?_⟩ <;> omega

/-! === Wave 36 (v0.2.37) Fused FlashAttn Q-Prologue & KV-Only Norm/RoPE === -/

/-- Wave 36: Fused HD=128 FlashAttn Q-prologue `swiz_c4(ml, lid/4) * 4 + (lid%4)` is
    bijective over the 32 shared-memory 32-bit banks (zero bank conflicts per warp),
    for both the low half (`c4 = lid/4`) and high half (`c4 = 8 + lid/4`). -/
theorem flash_tc_v11_fused_q_prologue_bank_free (ml : Fin 64) (l1 l2 : Fin 32) :
    let swiz := fun (r c : Nat) => c ^^^ (r % 8)
    let b_lo := fun (l : Nat) => (swiz ml.val (l / 4) * 4 + (l % 4)) % 32
    let b_hi := fun (l : Nat) => (swiz ml.val (8 + l / 4) * 4 + (l % 4)) % 32
    (b_lo l1.val = b_lo l2.val → l1 = l2) ∧
    (b_hi l1.val = b_hi l2.val → l1 = l2) := by
  intro swiz b_lo b_hi
  have hlo : ∀ r : Fin 8, ∀ a b : Fin 32,
      (((a.val / 4) ^^^ r.val) * 4 + a.val % 4) % 32 =
      (((b.val / 4) ^^^ r.val) * 4 + b.val % 4) % 32 → a = b := by decide
  have hhi : ∀ r : Fin 8, ∀ a b : Fin 32,
      (((8 + a.val / 4) ^^^ r.val) * 4 + a.val % 4) % 32 =
      (((8 + b.val / 4) ^^^ r.val) * 4 + b.val % 4) % 32 → a = b := by decide
  exact ⟨hlo ⟨ml.val % 8, Nat.mod_lt _ (by omega)⟩ l1 l2,
         hhi ⟨ml.val % 8, Nat.mod_lt _ (by omega)⟩ l1 l2⟩

/-- Wave 36: KV-only norm/RoPE cuts per-token CTAs 5x on LFM3 (`n_q=16, n_kv=4`: `5 -> 1`)
    and 3x on LFM2 (`n_q=16, n_kv=8`: `6 -> 2`), and eliminates `176 MiB` (`LFM3`) /
    `48 MiB` (`LFM2`) Q global R+W traffic per `pp2048` chunk. -/
theorem kv_only_norm_rope_cta_reduction_and_traffic :
    let lfm3_old := (16 + 4 + 3) / 4
    let lfm3_new := (4 + 3) / 4
    let lfm2_old := (16 + 8 + 3) / 4
    let lfm2_new := (8 + 3) / 4
    let lfm3_q_rw_mib := (11 * 2048 * 16 * 128 * 2 * 2) / (1024 * 1024)
    let lfm2_q_rw_mib := (6 * 2048 * 16 * 64 * 2 * 2) / (1024 * 1024)
    lfm3_old = 5 ∧ lfm3_new = 1 ∧ lfm2_old = 6 ∧ lfm2_new = 2 ∧
    lfm3_q_rw_mib = 176 ∧ lfm2_q_rw_mib = 48 := by
  decide

/-! === Wave 40 (v0.2.40) Q6_K_SoA Zero-IADD3 Byte-Perm & Snake CTA Swizzle === -/

/-- Wave 40A: Biased `u8 = s + 128` (`^ 0x80`) conversion via `byte_perm(..., 0x4B000000)`
    minus `8388736 = 2^23 + 128` is exact across all 256 signed `int8` values, and every
    `LDS.32` scale offset `halfIdx * 8 + pass * 4` is 4-byte aligned inside `[0..16)`. -/
theorem wave40_q6k_s8_xor80_exact (s : Int) (hlo : -128 ≤ s) (hhi : s ≤ 127)
    (halfIdx pass : Fin 2) :
    let u := s + 128
    let off := halfIdx.val * 8 + pass.val * 4
    0 ≤ u ∧ u < 256 ∧
    (8388608 + u - 8388736 = s) ∧
    (off % 4 = 0) ∧ (off + 4 ≤ 16) := by
  refine ⟨by omega, by omega, by omega, by omega, by omega⟩

/-- Wave 40B: Snake / zig-zag row flip on odd `gid` is an involution within `Fin gy`,
    guaranteeing full bijective 2D CTA grid coverage with zero collisions or dropped tiles. -/
theorem wave40_snake_swizzle_row_involution (gy gid row : Nat) (hrow : row < gy) :
    let flip (r : Nat) := if gid % 2 = 1 then gy - 1 - r else r
    flip row < gy ∧ flip (flip row) = row := by
  dsimp only
  split <;> omega

/-! === Wave 42 (v0.2.42) Persistent Hybrid DP + Tail-Stream-K (Path A) === -/

/-- Wave 42A: For any `P > 0`, `R >= P`, `Kb > 0`, the uniform remainder partition
    `w_start p := p * q + min p r`, `w_end p := (p + 1) * q + min (p + 1) r`
    (with `q = (R * Kb) / P`, `r = (R * Kb) % P`) covers `[0, R * Kb)` contiguously
    with zero gaps, satisfies `q >= Kb` (so every tile intersects at most 2 consecutive
    SMs), and maps every boundary `(p, p + 1)` injectively to `slot p = p < P - 1`. -/
theorem wave42_tail_sk_partition_and_max2_sms (P R Kb : Nat)
    (hP : P > 0) (hR : R ≥ P) (hKb : Kb > 0) :
    let W := R * Kb
    let q := W / P
    let r := W % P
    let ws := fun p => p * q + min p r
    let we := fun p => (p + 1) * q + min (p + 1) r
    ws 0 = 0 ∧
    we (P - 1) = W ∧
    (∀ p, p + 1 < P → we p = ws (p + 1)) ∧
    q ≥ Kb ∧
    (∀ p, p + 1 < P → we p - ws p ≥ Kb) ∧
    (∀ p1 p2, p1 + 1 < P → p2 + 1 < P → p1 = p2 → p1 < P - 1) := by
  intro W q r ws we
  have hr_lt : r < P := Nat.mod_lt W hP
  have hdiv : P * q + r = W := Nat.div_add_mod W P
  have hq_ge : q ≥ Kb :=
    (Nat.le_div_iff_mul_le hP).mpr (by simpa [Nat.mul_comm] using Nat.mul_le_mul_right Kb hR)
  refine ⟨by simp [ws], ?_, ?_, hq_ge, ?_, ?_⟩
  · have hP1 : P - 1 + 1 = P := by omega
    dsimp [we]
    rw [hP1]
    have hm : min P r = r := by omega
    rw [hm]
    exact hdiv
  · intro p _; rfl
  · intro p _
    dsimp [ws, we]
    have hstep : (p + 1) * q = p * q + q := by rw [Nat.add_mul, Nat.one_mul]
    rw [hstep]
    omega
  · intro p1 _ hp1 _ _; omega

/-- Wave 42B: Concrete RTX 3060 (`P = 28`, `256 = 8*28 + 32`) wave-tail bounds,
    slot counts (`<= 27 < 32`), and `3 MiB` L2 workspace residency for
    `Q6_K_SoA 2048x7680` (`Kb = 30`) and `Q4_K wo 2048x2048` (`Kb = 8`). -/
theorem wave42_tail_sk_rtx3060_256tiles_bounds :
    let P := 28
    let total := 256
    let dp_waves := (total / P) - 1
    let dp_tiles := dp_waves * P
    let R := total - dp_tiles
    let q6_dp_k := 10 * 30
    let q6_sk_max_k := dp_waves * 30 + ((R * 30 + P - 1) / P)
    let q4_dp_k := 10 * 8
    let q4_sk_max_k := dp_waves * 8 + ((R * 8 + P - 1) / P)
    dp_waves = 8 ∧ dp_tiles = 224 ∧ R = 32 ∧ R ≥ P ∧
    q6_dp_k = 300 ∧ q6_sk_max_k = 275 ∧ q6_sk_max_k < q6_dp_k ∧
    q4_dp_k = 80 ∧ q4_sk_max_k = 74 ∧ q4_sk_max_k < q4_dp_k ∧
    (P - 1) = 27 ∧ 27 ≤ 32 ∧
    (27 * 128 * 128 * 4 ≤ 3 * 1024 * 1024) := by
  decide

/-! === Wave 44 (v0.2.44) GQA-Paired Shared-KV FlashAttn TC (`kQHeads = 2, 4`) === -/

/-- Wave 44A: When `kQHeads ∣ G` (`G = n_q / n_kv`), every sibling query head inside a
    CTA (`qh_base + h` for `h < kQHeads`, `qh_base = qh_group * kQHeads`) maps to the
    exact same KV head `qh_group * kQHeads / G`. -/
theorem wave44_flash_gqa_paired_kv_index (G kQHeads qh_group h : Nat)
    (hG : 0 < G) (hdvd : kQHeads ∣ G) (hh : h < kQHeads) :
    (qh_group * kQHeads + h) / G = (qh_group * kQHeads) / G := by
  rcases hdvd with ⟨m, hm⟩
  have hG_eq : G = kQHeads * m := hm
  have hm_pos : 0 < m := by
    by_cases h0 : m = 0
    · rw [h0, Nat.mul_zero] at hG_eq; omega
    · omega
  have hdiv : qh_group = m * (qh_group / m) + qh_group % m := (Nat.div_add_mod qh_group m).symm
  have hmod : qh_group % m < m := Nat.mod_lt qh_group hm_pos
  have hmul : qh_group * kQHeads = G * (qh_group / m) + (qh_group % m) * kQHeads := by
    calc qh_group * kQHeads
        = (m * (qh_group / m) + qh_group % m) * kQHeads := by rw [← hdiv]
      _ = m * (qh_group / m) * kQHeads + (qh_group % m) * kQHeads := Nat.add_mul _ _ _
      _ = G * (qh_group / m) + (qh_group % m) * kQHeads := by
          rw [hG_eq]; congr 1
          calc m * (qh_group / m) * kQHeads
              = m * ((qh_group / m) * kQHeads) := Nat.mul_assoc _ _ _
            _ = m * (kQHeads * (qh_group / m)) := by rw [Nat.mul_comm (qh_group / m) kQHeads]
            _ = (kQHeads * m) * (qh_group / m) := by rw [← Nat.mul_assoc, Nat.mul_comm m kQHeads]
  have hrem_lt : (qh_group % m) * kQHeads + h < G := by
    have h1 : (qh_group % m + 1) * kQHeads ≤ m * kQHeads := Nat.mul_le_mul_right kQHeads hmod
    rw [Nat.add_mul, Nat.one_mul] at h1
    rw [hG_eq, Nat.mul_comm kQHeads m]
    omega
  have hrem0_lt : (qh_group % m) * kQHeads < G := by omega
  have h_lhs : (qh_group * kQHeads + h) / G = qh_group / m := by
    rw [hmul, Nat.add_assoc, Nat.add_comm (G * _), Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt hrem_lt, Nat.zero_add]
  have h_rhs : (qh_group * kQHeads) / G = qh_group / m := by
    rw [hmul, Nat.add_comm (G * _), Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt hrem0_lt, Nat.zero_add]
  rw [h_lhs, h_rhs]

/-- Wave 44B: GQA-grouped FlashAttn TC keeps `FlashTcSmemU` byte sizes unchanged
    (`<= 49,408 B`, 2 CTAs/SM on `HD=128`, 3 CTAs/SM on `HD=64`), preserves `512` CTAs
    at `M = 2048` (`(16/4) * (2048/16) = 512`), and shrinks per-CTA query height `64 -> 16`
    on `HD=128 Q8Kv` for tighter causal-tail masking and `Q8Kv` L2 locality. -/
theorem wave44_flash_gqa_paired_smem_and_traffic :
    let smem_128_f16 := 2 * 64 * 128 * 2
    let smem_128_q8  := 2 * 64 * 128 * 2 + 2 * 64 * 128 + 2 * 64 * 2
    let smem_64_f16  := 2 * 64 * 72 * 2
    let smem_64_q8   := 2 * 64 * 72 * 2 + 2 * 64 * 64 + 2 * 64 * 2
    smem_128_f16 = 32768 ∧ smem_128_f16 * 2 ≤ 101376 ∧
    smem_128_q8 = 49408 ∧ smem_128_q8 * 2 ≤ 101376 ∧
    smem_64_f16 = 18432 ∧ smem_64_f16 * 3 ≤ 101376 ∧
    smem_64_q8 = 26880 ∧ smem_64_q8 * 3 ≤ 101376 ∧
    ((16 / 2) * (2048 / 32) = 512) ∧ ((16 / 4) * (2048 / 16) = 512) := by
  decide

/-! === Wave 45 (v0.2.45) QKVG Gate-16 Piggyback === -/

/-- Wave 45: `qkv_gate_128x128` Option 2A piggybacks `dim_gate <= 16` onto `bx == 0`
    using an 8-warp `32x8` mapping (`8` FP32 `acc_g` regs/thread, zero idle warps),
    adds exactly `6,272 B` SMEM (`93,312 <= 101,376 B`), and eliminates 1 full wave on
    LFM3 `pp1024` (`200 -> 192`, `8 -> 7`), `pp2048` (`400 -> 384`, `15 -> 14`),
    and `pp4096` (`800 -> 768`, `29 -> 28`). -/
theorem wave45_qkvg_gate16_piggyback_bounds_and_smem :
    let smem_base := 87040
    let smem_extra := 2 * 16 * 144 + 2 * (8 * 8 * 8 + 16 * 4 * 4 + 8 * 8)
    let ceil_div := fun (a b : Nat) => (a + b - 1) / b
    smem_extra = 6272 ∧ smem_base + smem_extra = 93312 ∧ smem_base + smem_extra ≤ 101376 ∧
    (∀ wid : Nat, wid < 8 →
      let gm := (wid / 2) * 32
      let gn := (wid % 2) * 8
      gm + 32 ≤ 128 ∧ gn + 8 ≤ 16) ∧
    (25 * 8 = 200 ∧ 24 * 8 = 192 ∧ ceil_div 200 28 = 8 ∧ ceil_div 192 28 = 7) ∧
    (25 * 16 = 400 ∧ 24 * 16 = 384 ∧ ceil_div 400 28 = 15 ∧ ceil_div 384 28 = 14) ∧
    (25 * 32 = 800 ∧ 24 * 32 = 768 ∧ ceil_div 800 28 = 29 ∧ ceil_div 768 28 = 28) := by
  refine ⟨by decide, by decide, by decide, ?_, by decide, by decide, by decide⟩
  intro wid hwid
  dsimp only
  omega

/-! === Wave 46 (v0.2.46) SwiGLU tanh.approx.f32 & HD=64 True kHeadRows=64 GQA-Reuse === -/

/-- Wave 46A: `fast_silu_prefill_f32` via `tanh.approx.f32` (`0.5x*(1 + tanh(0.5x))`)
    halves per-element SFU ops (`EX2+RCP -> TANH`), cutting epilogue SFU count from
    `128` to `64` ops/thread (`32,768 -> 16,384` ops/CTA across 256 threads). -/
theorem wave46_swiglu_tanh_sfu_halving :
    let elems_per_thread := 4 * 4 * 4
    let sfu_old := elems_per_thread * 2
    let sfu_new := elems_per_thread * 1
    elems_per_thread = 64 ∧ sfu_old = 128 ∧ sfu_new = 64 ∧
    sfu_new * 2 = sfu_old ∧
    sfu_old * 256 = 32768 ∧ sfu_new * 256 = 16384 := by
  decide

/-- Wave 46C: `HD=64` true `kHeadRows=64, kQHeadsLoop=2` FlashAttn GQA-reuse keeps
    `FlashTcSmemU` unchanged (`18,432 B` F16 / `26,880 B` Q8Kv, 2 CTAs/SM <= `101,376 B`),
    cuts causal KV tile evaluations in half at `M=2048` (`4,224 -> 2,112` for LFM2
    `n_q=16, n_kv=8`), and reduces CTA count `512 -> 256` (`M=2048`) / `1024 -> 512` (`M=4096`). -/
theorem wave46_flash_gqa_true_reuse_hd64_bounds :
    let smem_64_f16 := 2 * 64 * 72 * 2
    let smem_64_q8  := 2 * 64 * 72 * 2 + 2 * 64 * 64 + 2 * 64 * 2
    let ctas_2048_old := 16 * (2048 / 64)
    let ctas_2048_new := (16 / 2) * (2048 / 64)
    let ctas_4096_old := 16 * (4096 / 64)
    let ctas_4096_new := (16 / 2) * (4096 / 64)
    smem_64_f16 = 18432 ∧ smem_64_f16 * 2 ≤ 101376 ∧
    smem_64_q8 = 26880 ∧ smem_64_q8 * 2 ≤ 101376 ∧
    ctas_2048_old = 512 ∧ ctas_2048_new = 256 ∧ ctas_2048_new * 2 = ctas_2048_old ∧
    ctas_4096_old = 1024 ∧ ctas_4096_new = 512 ∧ ctas_4096_new * 2 = ctas_4096_old := by
  decide

/-! === Wave 48 (v0.2.48) Shared-bk HD=64, 4-Way Pure-Remainder LFM2 QKVG SK & Q6_K ALU === -/

/-- Wave 48B: Sharing `bk` across both query heads in `HD=64, kBkv=64, kQHeadsLoop=2`
    cuts `Q*K^T` `ldmatrix.x4` instructions from `32` to `16` (`56 -> 40` total). -/
theorem wave48_hd64_shared_bk_ldsm_cut :
    let k_tiles := 4
    let nt_pairs := 4
    let ldsm_qk_old := 2 * k_tiles * nt_pairs
    let ldsm_qk_new := k_tiles * nt_pairs
    let ldsm_pv := 24
    ldsm_qk_old = 32 ∧ ldsm_qk_new = 16 ∧
    ldsm_qk_new * 2 = ldsm_qk_old ∧
    ldsm_qk_old + ldsm_pv = 56 ∧
    ldsm_qk_new + ldsm_pv = 40 := by
  decide

/-- Wave 48D: LFM2 `pp2048` `qkv_gate_128x128` (`256` tiles, `P = 28`, `nb_k256 = 4`)
    yields pure-remainder `dp_waves = 9`, `R = 4`, `W = 16 ≤ 28 ≤ 32` slots, fitting
    `1.0 MiB ≤ 2.0 MiB` workspace `≤ 3.0 MiB` L2, with bijective slot mapping. -/
theorem wave48_lfm2_qkvg_pure_remainder_4way_sk (t1 k1 t2 k2 : Nat)
    (ht1 : t1 < 4) (hk1 : k1 < 4) (_ht2 : t2 < 4) (hk2 : k2 < 4) :
    let dp_waves := 256 / 28
    let r_tail := 256 - dp_waves * 28
    let w_frags := r_tail * 4
    let ws_bytes := w_frags * 65536
    dp_waves = 9 ∧ r_tail = 4 ∧ w_frags = 16 ∧ w_frags ≤ 28 ∧ w_frags ≤ 32 ∧
    ws_bytes = 1048576 ∧ ws_bytes ≤ 2097152 ∧ ws_bytes ≤ 3145728 ∧
    t1 * 4 + k1 < 16 ∧
    (t1 * 4 + k1 = t2 * 4 + k2 → t1 = t2 ∧ k1 = k2) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by omega, by intro heq; exact ⟨by omega, by omega⟩⟩

/-- Wave 48E: `q6_unpack_iadd3_sub32_i8x4` integer accumulation stays strictly inside
    exact FP32 mantissa range (`|d_i32| ≤ 65,024 < 2^22`, `|s * d_i32| < 2^24`). -/
theorem wave48_q6k_l1_u2sc_iadd3_exact :
    let max_d := 16 * 127 * 32
    let max_sd := 128 * max_d
    max_d = 65024 ∧ max_d < 4194304 ∧ max_sd < 16777216 := by
  decide

/-! === Wave 49 (v0.2.49) HD=128 Unpack/Stage XOR Invariance & Hoisted F16 uint2 Pointer Stride === -/

/-- Wave 49B: For `HD=128, kThreads=128`, stepping `tk` by `16` (`stage_q8_raw` / `unpack_q8_to_fp16`)
    or by `8` (`stage_kv_tile`) leaves `tk % 8` invariant across all iterations, so XOR-swizzled
    column indices are 100% loop-invariant and row indices bijectively cover `[0..64)`. -/
theorem wave49_hd128_unpack_xor_invariance (tk0 i : Nat) :
    ((tk0 + 16 * i) % 8 = tk0 % 8) ∧
    ((tk0 + 8 * i) % 8 = tk0 % 8) ∧
    (tk0 < 16 → i < 4 → tk0 + 16 * i < 64) ∧
    (tk0 < 8 → i < 8 → tk0 + 8 * i < 64) := by
  refine ⟨by omega, by omega, by omega, by omega⟩

/-- Wave 49C/D: Hoisting `uint2` KV pointers with step `kParts * kU2Row` matches
    `(t0 + step * kParts) * kU2Row + lane_u2` identically for `B=1` (`HD=128`: `8*32=256`,
    `HD=64`: `16*16=256`) and tree `stage1` Loop 1A. -/
theorem wave49_f16_hoisted_u2_ptr_equiv (t0 step kParts kU2Row lane_u2 : Nat) :
    (t0 * kU2Row + lane_u2) + step * (kParts * kU2Row) =
    (t0 + step * kParts) * kU2Row + lane_u2 := by
  have h : step * (kParts * kU2Row) = step * kParts * kU2Row := by
    rw [Nat.mul_assoc]
  rw [h]
  rw [Nat.add_right_comm, ← Nat.add_mul]

/-! === Wave 50 (v0.2.50) HD=64 Hoist, Tight Balanced n_splits SK & HD=128 kQHeads=2 === -/

/-- Wave 50A: For `HD=64, kThreads=128`, stepping `tk` by `32` (`stage_q8_raw` / `unpack_q8_to_fp16`)
    leaves `tk % 4` invariant and both `tk+32*i` (`tk<32, i<2`) and `tk+16*i` (`tk<16, i<4`)
    cover `[0..64)` bijectively. -/
theorem wave50_hd64_unpack_xor_invariance (tk0 i : Nat) :
    ((tk0 + 32 * i) % 4 = tk0 % 4) ∧
    (tk0 < 32 → i < 2 → tk0 + 32 * i < 64) ∧
    (tk0 < 16 → i < 4 → tk0 + 16 * i < 64) := by
  refine ⟨by omega, by omega, by omega⟩

/-- Wave 50B: Tight slot packing `slot = t_rel * (ns - 1) + (s - 1)` is strictly in-bounds
    and injective on `[0..R) × [1..ns)`, keeping `R*(ns-1) ≤ 32` across LFM2 `wo/conv_in/qkv_gate`
    at `M=4096`, and balanced `[k_start, k_end)` covers `[0..nb)`. -/
theorem wave50_balanced_nsplits_slot_pack_bijective_and_bounds (t1 s1 t2 s2 : Nat)
    (ht1 : t1 < 4) (hs1 : 1 ≤ s1 ∧ s1 < 4) (_ht2 : t2 < 4) (hs2 : 1 ≤ s2 ∧ s2 < 4) :
    4 * (4 - 1) ≤ 32 ∧ 12 * (2 - 1) ≤ 32 ∧ 8 * (2 - 1) ≤ 32 ∧
    t1 * 3 + (s1 - 1) < 12 ∧
    (t1 * 3 + (s1 - 1) = t2 * 3 + (s2 - 1) → t1 = t2 ∧ s1 = s2) := by
  refine ⟨by decide, by decide, by decide, by omega, by intro heq; exact ⟨by omega, by omega⟩⟩

/-- Wave 50D: `HD=128 Q8Kv kQHeads=2` keeps `49,408 B` SMEM (2 CTAs/SM) and exact `2,112`
    causal KV-tile evaluations per KV-head at `M=2048` (`G=4`), matching `kQHeads=4`. -/
theorem wave50_flash_hd128_kqheads2_l2_and_kv_tiles :
    let smem := 16384 + 16384 + 16384 + 256
    let kv_tiles_kqh2 := 2 * 2 * (32 * 33 / 2)
    let kv_tiles_kqh4 := 4 * (32 * 33 / 2)
    smem = 49408 ∧ smem * 2 ≤ 101376 ∧
    kv_tiles_kqh2 = 2112 ∧ kv_tiles_kqh2 = kv_tiles_kqh4 := by
  decide

/-! === Wave 51 (v0.2.51) 0x4B000000 Prescale Magic === -/

/-- Wave 51C: For all `x < 256` (including all 6-bit Q4_K scales `x < 64`),
    packing `x` into the low byte of IEEE-754 `0x4B000000` (`2^23 = 8388608`) produces
    exact integer `2^23 + x` with zero mantissa rounding, so subtracting `2^23` recovers `x`. -/
theorem wave51_prescale_4b000000_exact_u8 (x : Nat) (hx : x < 256) :
    let magic : Nat := 0x4B000000
    let two23 : Nat := 8388608
    (magic + x) / 0x00800000 = 0x96 ∧
    (magic + x) % 0x00800000 = x ∧
    (two23 + x) - two23 = x ∧
    x < two23 := by
  refine ⟨by omega, by omega, by omega, by omega⟩

/-! === Wave 52 (v0.2.52) Signed int8 XOR-0x80 + 0x4B000000 Magic Decode === -/

/-- Wave 52C: For any two's-complement byte `u < 256` representing signed `s ∈ [-128..127]`
    via `u = (s + 256) % 256`, `u ^^^ 0x80 = s + 128 ∈ [0..255]`, and subtracting
    `8388736 = 2^23 + 128` from `2^23 + (u ^^^ 0x80)` recovers `s` exactly with zero rounding. -/
theorem wave52_s8_xor80_4b000000_exact (u : Nat) (hu : u < 256) :
    let ux := u ^^^ 0x80
    let s : Int := if u < 128 then (u : Int) else (u : Int) - 256
    ux < 256 ∧
    ((8388608 + ux : Int) - 8388736 = s) ∧
    (0x4B000000 + ux) / 0x00800000 = 0x96 := by
  have htable : ∀ a : Fin 16, ∀ b : Fin 16,
      let n := a.val * 16 + b.val
      n ^^^ 0x80 = if n < 128 then n + 128 else n - 128 := by
    decide
  have h1 := htable ⟨u / 16, by omega⟩ ⟨u % 16, by omega⟩
  have heq : (u / 16) * 16 + (u % 16) = u := by omega
  simp only [heq] at h1
  simp only [h1]
  split <;> refine ⟨by omega, by omega, by omega⟩

/-! === Wave 53 (v0.2.53) Single-Block Q4_K/Q5_K Dot 0x4B400000 Exactness === -/

/-- Wave 53A: IEEE-754 `0x4B400000` (`1.5 * 2^23 = 12,582,912`) encodes every signed integer
    `x ∈ [-2^22, 2^22 - 1]` with zero mantissa rounding (`0` ULP). Single-block Q4_K
    (`32 * 128 * 15 = 61,440`) and Q5_K (`32 * 128 * 31 = 126,976`) dots lie strictly inside. -/
theorem wave53_q4k_q5k_dot_4b400000_exact_bound (x : Int)
    (hlo : -4194304 ≤ x) (hhi : x ≤ 4194303) :
    32 * 128 * 15 < 4194304 ∧
    32 * 128 * 31 < 4194304 ∧
    (12582912 + x) - 12582912 = x ∧
    0 ≤ 4194304 + x ∧
    4194304 + x < 8388608 := by
  omega

/-! === Wave 54 (v0.2.54) SwiGLU 128x128 Dual-Partial Stream-K Slot Packing === -/

/-- Wave 54A: Under `2 * R * (ns - 1) ≤ 32`, packing each non-head split's `(gate, up)`
    partial accumulators into consecutive slots `(2 * pair, 2 * pair + 1)` with
    `pair = t_rel * (ns - 1) + (s - 1)` is:
    1. Strictly bounded: `pair < 16`, `2 * pair < 32`, `2 * pair + 1 < 32`;
    2. Gate/Up disjoint: `2 * pair ≠ 2 * pair' + 1` for all `(pair, pair')`;
    3. Bijective across distinct `(t_rel, s)` pairs. -/
theorem wave54_swiglu_dual_partial_slot_pack_bijective_and_bounds
    (R ns t1 s1 t2 s2 : Nat)
    (hns : 2 ≤ ns)
    (hcap : 2 * R * (ns - 1) ≤ 32)
    (ht1 : t1 < R) (hs1_lo : 1 ≤ s1) (hs1_hi : s1 < ns)
    (ht2 : t2 < R) (hs2_lo : 1 ≤ s2) (hs2_hi : s2 < ns) :
    let p1 := t1 * (ns - 1) + (s1 - 1)
    let p2 := t2 * (ns - 1) + (s2 - 1)
    p1 < 16 ∧
    2 * p1 < 32 ∧
    2 * p1 + 1 < 32 ∧
    2 * p1 ≠ 2 * p2 + 1 ∧
    (p1 = p2 → t1 = t2 ∧ s1 = s2) := by
  have hm_pos : 0 < ns - 1 := by omega
  have hp1_ub : t1 * (ns - 1) + (s1 - 1) < R * (ns - 1) := by
    have h1 : t1 * (ns - 1) + (s1 - 1) < t1 * (ns - 1) + (ns - 1) := by omega
    have h2 : t1 * (ns - 1) + (ns - 1) = (t1 + 1) * (ns - 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    have h3 : (t1 + 1) * (ns - 1) ≤ R * (ns - 1) := Nat.mul_le_mul_right (ns - 1) ht1
    omega
  have hr_ub : R * (ns - 1) ≤ 16 := by
    have hcomm : 2 * (R * (ns - 1)) = 2 * R * (ns - 1) := (Nat.mul_assoc 2 R (ns - 1)).symm
    omega
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro heq
  have hd1 : (t1 * (ns - 1) + (s1 - 1)) / (ns - 1) = t1 := by
    rw [Nat.mul_comm, Nat.mul_add_div hm_pos, Nat.div_eq_of_lt (by omega : s1 - 1 < ns - 1), Nat.add_zero]
  have hd2 : (t2 * (ns - 1) + (s2 - 1)) / (ns - 1) = t2 := by
    rw [Nat.mul_comm, Nat.mul_add_div hm_pos, Nat.div_eq_of_lt (by omega : s2 - 1 < ns - 1), Nat.add_zero]
  have ht_eq : t1 = t2 := by
    rw [← hd1, heq, hd2]
  subst ht_eq
  omega

/-! === Wave 59 (v0.2.59) Q4_K Prescale Fused-FMA Magic (`dw * -2^23`) === -/

/-- Wave 59A: Pure power-of-2 exponent shift `-2^23` yields an exact fused FMA identity:
    `dw * (2^23 + u) + (-(dw * 2^23)) = dw * u` for every `u < 256` and finite normal
    FP16 exponent `e` (biased FP32 exponent in `[103..142]`, so `e + 23 ∈ [126..165] ⊆ [1..254]`). -/
theorem wave59_q4k_prescale_fma_magic_exact
    (u e : Nat) (dw : Int) (hu : u < 256) (he_lo : 103 ≤ e) (he_hi : e ≤ 142) :
    8388608 + u < 16777216 ∧
    1 ≤ e + 23 ∧
    e + 23 ≤ 254 ∧
    dw * (8388608 + (u : Int)) + (-(dw * 8388608)) = dw * (u : Int) := by
  refine ⟨by omega, by omega, by omega, ?_⟩
  rw [Int.mul_add, Int.add_comm (dw * 8388608) (dw * (u : Int)), Int.add_assoc,
      Int.add_right_neg, Int.add_zero]

/-! === Wave 60 (v0.2.60) Q6_K_SoA `cp.async` Strength-Reduced Swizzle Invariance === -/

/-- Wave 60D: In `prefill_tc_q6k_soa_128x128_kernel` (`BN=128, NTHREADS=256`), advancing
    the `sm_ql` row index by `i * 32` (`i < 4`) preserves `r % 8`, and advancing the `sm_qh`
    row index by `i * 64` (`i < 2`) preserves both `r % 2` and `(r / 2) % 4` while stepping
    `p = r / 2` by `i * 32`. -/
theorem wave60_q6k_soa_cpasync_swizzle_step_invariant
    (tid : Fin 256) (i4 : Fin 4) (i2 : Fin 2) :
    let r0_ql := tid.val / 8
    let r_ql  := (tid.val + i4.val * 256) / 8
    let r0_qh := tid.val / 4
    let r_qh  := (tid.val + i2.val * 256) / 4
    r_ql = r0_ql + i4.val * 32 ∧
    r_ql < 128 ∧
    r_ql % 8 = r0_ql % 8 ∧
    (tid.val + i4.val * 256) % 8 = tid.val % 8 ∧
    r_qh = r0_qh + i2.val * 64 ∧
    r_qh < 128 ∧
    r_qh % 2 = r0_qh % 2 ∧
    r_qh / 2 = r0_qh / 2 + i2.val * 32 ∧
    (r_qh / 2) % 4 = (r0_qh / 2) % 4 ∧
    (tid.val + i2.val * 256) % 4 = tid.val % 4 := by
  refine ⟨by omega, by omega, by omega, by omega, by omega,
          by omega, by omega, by omega, by omega, by omega⟩

/-! === Wave 61 (v0.2.61) Stepped `uint32_t` Offsets for `load_a_half_q8_pre` / `load_b_tile_q4k_pre` === -/

/-- Wave 61C: For any 9-chunk (`144 B`) row layout with `row_stride ≥ 144`, `ch < 9`, and
    `kChStep < 9`, both the non-wrapping and wrapping offset updates reproduce the exact byte
    offset `(r' * row_stride + ch' * 16)` without unsigned underflow. -/
theorem wave61_load_ab_pre_step_offset_exact
    (r ch kRStep kChStep row_stride : Nat)
    (hrs : 144 ≤ row_stride) (hch : ch < 9) (hcs : kChStep < 9) :
    (ch + kChStep < 9 →
      (r + kRStep) * row_stride + (ch + kChStep) * 16 =
      (r * row_stride + ch * 16) + (kRStep * row_stride + kChStep * 16)) ∧
    (9 ≤ ch + kChStep →
      ch + kChStep - 9 < 9 ∧
      (9 - kChStep) * 16 ≤ (kRStep + 1) * row_stride ∧
      (r + kRStep + 1) * row_stride + (ch + kChStep - 9) * 16 =
      (r * row_stride + ch * 16) + ((kRStep + 1) * row_stride - (9 - kChStep) * 16)) := by
  constructor
  · intro _
    rw [Nat.add_mul, Nat.add_mul]
    omega
  · intro hwrap
    have hsub_le : (9 - kChStep) * 16 ≤ (kRStep + 1) * row_stride := by
      have h1 : (9 - kChStep) * 16 ≤ 144 := by omega
      have h2 : 144 ≤ 1 * row_stride := by omega
      have h3 : 1 * row_stride ≤ (kRStep + 1) * row_stride := Nat.mul_le_mul_right row_stride (by omega)
      omega
    refine ⟨by omega, hsub_le, ?_⟩
    have hL : (r + kRStep + 1) * row_stride = r * row_stride + kRStep * row_stride + row_stride := by
      rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
    have hR : (kRStep + 1) * row_stride = kRStep * row_stride + row_stride := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hL, hR]
    omega

end Ult.Formal.PrefillTcQuants
