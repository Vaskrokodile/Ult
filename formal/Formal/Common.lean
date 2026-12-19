/-
  Formal/Common.lean
  Shared zero-dependency machine model & algebraic helpers for ULT Lean 4.34.1 proofs:
    - Unsigned integer overflow bounds (u32, u64)
    - Grid / tile / stride / 2D & 3D row-major addressing bijections
    - SWAR packed BitVec 32 byte-lane extraction & dp4a_s32 model
    - Warp / sub-warp XOR butterfly reduction algebra (Fin 32)
    - Exact dyadic Rat power-of-2 helpers (exp2Rat) for flash-decoding
-/
namespace Ult.Formal.Common

/-! ## 1. Unsigned Machine Integer Bounds -/

def U32_MAX : Nat := 2^32 - 1
def U64_MAX : Nat := 2^64 - 1

theorem mul_le_max_of_le_div (a b M : Nat) (_hb : 0 < b) (h : a ≤ M / b) :
    a * b ≤ M := by
  have h1 : a * b ≤ (M / b) * b := Nat.mul_le_mul_right b h
  have h2 : (M / b) * b ≤ M := by
    have hd := Nat.div_add_mod M b
    rw [Nat.mul_comm] at hd
    omega
  exact Nat.le_trans h1 h2

theorem sub_guard_add_le (base off len lim : Nat)
    (h1 : base ≤ lim) (h2 : off ≤ lim - base) (h3 : len ≤ lim - base - off) :
    base + off + len ≤ lim := by omega

/-! ## 2. Grid / Tile / Stride & Multi-Dimensional Addressing -/

def ceilDiv (n d : Nat) : Nat := (n + d - 1) / d
def alignUp (off a : Nat) : Nat := ceilDiv off a * a

theorem ceilDiv_mul_ge (n d : Nat) (hd : 0 < d) : n ≤ ceilDiv n d * d := by
  unfold ceilDiv
  have hdiv := Nat.div_add_mod (n + d - 1) d
  have hmod := Nat.mod_lt (n + d - 1) hd
  have hcomm : d * ((n + d - 1) / d) = ((n + d - 1) / d) * d := Nat.mul_comm _ _
  omega

theorem alignUp_ge (off a : Nat) (ha : 0 < a) : off ≤ alignUp off a :=
  ceilDiv_mul_ge off a ha

theorem alignUp_mod_zero (off a : Nat) : alignUp off a % a = 0 := by
  simp [alignUp, Nat.mul_mod_left]

theorem idx2d_lt (r c R C : Nat) (hr : r < R) (hc : c < C) :
    r * C + c < R * C := by
  have h : (r + 1) * C ≤ R * C := Nat.mul_le_mul_right C hr
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

theorem idx2d_inj (r1 c1 r2 c2 C : Nat)
    (hc1 : c1 < C) (hc2 : c2 < C) (heq : r1 * C + c1 = r2 * C + c2) :
    r1 = r2 ∧ c1 = c2 := by
  rcases Nat.lt_trichotomy r1 r2 with hlt | hr | hgt
  · have h : (r1 + 1) * C ≤ r2 * C := Nat.mul_le_mul_right C hlt
    rw [Nat.add_mul, Nat.one_mul] at h
    omega
  · subst hr; exact ⟨rfl, by omega⟩
  · have h : (r2 + 1) * C ≤ r1 * C := Nat.mul_le_mul_right C hgt
    rw [Nat.add_mul, Nat.one_mul] at h
    omega

theorem idx3d_lt (i j k I J K : Nat) (hi : i < I) (hj : j < J) (hk : k < K) :
    (i * J + j) * K + k < I * J * K := by
  exact idx2d_lt (i * J + j) k (I * J) K (idx2d_lt i j I J hi hj) hk

theorem idx3d_inj (i1 j1 k1 i2 j2 k2 J K : Nat)
    (hj1 : j1 < J) (hj2 : j2 < J) (hk1 : k1 < K) (hk2 : k2 < K)
    (heq : (i1 * J + j1) * K + k1 = (i2 * J + j2) * K + k2) :
    i1 = i2 ∧ j1 = j2 ∧ k1 = k2 := by
  have ⟨hij, hk⟩ := idx2d_inj (i1 * J + j1) k1 (i2 * J + j2) k2 K hk1 hk2 heq
  have ⟨hi, hj⟩ := idx2d_inj i1 j1 i2 j2 J hj1 hj2 hij
  exact ⟨hi, hj, hk⟩

theorem tile_partition_bijection (N T i : Nat) (hT : 0 < T) (hi : i < N) :
    i / T < ceilDiv N T ∧ i % T < T ∧ (i / T) * T + i % T = i := by
  have hceil : N ≤ ceilDiv N T * T := ceilDiv_mul_ge N T hT
  have h1 : i / T < ceilDiv N T := by
    rw [Nat.div_lt_iff_lt_mul hT]
    exact Nat.lt_of_lt_of_le hi hceil
  have h2 : i % T < T := Nat.mod_lt i hT
  have h3 : (i / T) * T + i % T = i := by
    have hd := Nat.div_add_mod i T
    rw [Nat.mul_comm] at hd
    exact hd
  exact ⟨h1, h2, h3⟩

/-! ## 3. SWAR Packed `BitVec 32` Byte-Lane & `dp4a_s32` Model -/

def byteU8 (w : BitVec 32) (lane : Fin 4) : BitVec 8 :=
  w.extractLsb' (lane.val * 8) 8

def laneU8 (w : BitVec 32) (lane : Fin 4) : Nat :=
  (byteU8 w lane).toNat

def laneS8 (w : BitVec 32) (lane : Fin 4) : Int :=
  (byteU8 w lane).toInt

def dp4a_s32 (a b : BitVec 32) (acc : Int) : Int :=
  acc + laneS8 a ⟨0, by decide⟩ * laneS8 b ⟨0, by decide⟩
      + laneS8 a ⟨1, by decide⟩ * laneS8 b ⟨1, by decide⟩
      + laneS8 a ⟨2, by decide⟩ * laneS8 b ⟨2, by decide⟩
      + laneS8 a ⟨3, by decide⟩ * laneS8 b ⟨3, by decide⟩

theorem byteU8_and (a b : BitVec 32) (lane : Fin 4) :
    byteU8 (a &&& b) lane = byteU8 a lane &&& byteU8 b lane := by
  unfold byteU8
  ext i hi
  simp only [BitVec.getElem_extractLsb', BitVec.getElem_and, BitVec.getLsbD_and]

theorem byteU8_or (a b : BitVec 32) (lane : Fin 4) :
    byteU8 (a ||| b) lane = byteU8 a lane ||| byteU8 b lane := by
  unfold byteU8
  ext i hi
  simp only [BitVec.getElem_extractLsb', BitVec.getElem_or, BitVec.getLsbD_or]

theorem byteU8_xor (a b : BitVec 32) (lane : Fin 4) :
    byteU8 (a ^^^ b) lane = byteU8 a lane ^^^ byteU8 b lane := by
  unfold byteU8
  ext i hi
  simp only [BitVec.getElem_extractLsb', BitVec.getElem_xor, BitVec.getLsbD_xor]

/-- Byte-wise no-carry proof for packed 32-bit addition of 4 unsigned bytes:
    if `laneU8 a i + laneU8 b i < 256` for every lane `i < 4`, then adding the
    full 32-bit words yields exact per-lane addition with zero inter-lane carry. -/
theorem swar_add_no_carry_u8x4 (a b : BitVec 32)
    (h0 : laneU8 a ⟨0, by decide⟩ + laneU8 b ⟨0, by decide⟩ < 256)
    (h1 : laneU8 a ⟨1, by decide⟩ + laneU8 b ⟨1, by decide⟩ < 256)
    (h2 : laneU8 a ⟨2, by decide⟩ + laneU8 b ⟨2, by decide⟩ < 256)
    (h3 : laneU8 a ⟨3, by decide⟩ + laneU8 b ⟨3, by decide⟩ < 256) :
    ∀ lane : Fin 4, laneU8 (a + b) lane = laneU8 a lane + laneU8 b lane := by
  have laneU8_eq (w : BitVec 32) (l : Fin 4) :
      laneU8 w l = (w.toNat / 2^(l.val * 8)) % 256 := by
    simp only [laneU8, byteU8, BitVec.extractLsb'_toNat, Nat.shiftRight_eq_div_pow]
  have ha_eq : a.toNat =
      laneU8 a ⟨0, by decide⟩ + 256 * laneU8 a ⟨1, by decide⟩ +
      65536 * laneU8 a ⟨2, by decide⟩ + 16777216 * laneU8 a ⟨3, by decide⟩ := by
    rw [laneU8_eq a ⟨0, by decide⟩, laneU8_eq a ⟨1, by decide⟩,
        laneU8_eq a ⟨2, by decide⟩, laneU8_eq a ⟨3, by decide⟩]
    have ha_lt := a.isLt
    change a.toNat < 4294967296 at ha_lt
    dsimp only
    omega
  have hb_eq : b.toNat =
      laneU8 b ⟨0, by decide⟩ + 256 * laneU8 b ⟨1, by decide⟩ +
      65536 * laneU8 b ⟨2, by decide⟩ + 16777216 * laneU8 b ⟨3, by decide⟩ := by
    rw [laneU8_eq b ⟨0, by decide⟩, laneU8_eq b ⟨1, by decide⟩,
        laneU8_eq b ⟨2, by decide⟩, laneU8_eq b ⟨3, by decide⟩]
    have hb_lt := b.isLt
    change b.toNat < 4294967296 at hb_lt
    dsimp only
    omega
  have hab_lt : a.toNat + b.toNat < 2^32 := by omega
  have hab_nat : (a + b).toNat = a.toNat + b.toNat := by
    rw [BitVec.toNat_add, Nat.mod_eq_of_lt hab_lt]
  intro lane
  rw [laneU8_eq (a + b) lane, hab_nat]
  rcases lane with ⟨lv, hlv⟩
  match lv, hlv with
  | 0, _ => dsimp only; omega
  | 1, _ => dsimp only; omega
  | 2, _ => dsimp only; omega
  | 3, _ => dsimp only; omega

theorem dp4a_s32_add_acc (a b : BitVec 32) (acc1 acc2 : Int) :
    dp4a_s32 a b (acc1 + acc2) = acc1 + dp4a_s32 a b acc2 := by
  unfold dp4a_s32; omega

theorem dp4a_s32_bound (a b : BitVec 32) (maxA maxB : Int)
    (hA : ∀ i : Fin 4, -maxA ≤ laneS8 a i ∧ laneS8 a i ≤ maxA)
    (hB : ∀ i : Fin 4, -maxB ≤ laneS8 b i ∧ laneS8 b i ≤ maxB)
    (_hmA : 0 ≤ maxA) (_hmB : 0 ≤ maxB) :
    -4 * (maxA * maxB) ≤ dp4a_s32 a b 0 ∧ dp4a_s32 a b 0 ≤ 4 * (maxA * maxB) := by
  have lane_bd (i : Fin 4) :
      -(maxA * maxB) ≤ laneS8 a i * laneS8 b i ∧ laneS8 a i * laneS8 b i ≤ maxA * maxB := by
    have ⟨al, ah⟩ := hA i
    have ⟨bl, bh⟩ := hB i
    have h1 : 0 ≤ (maxA - laneS8 a i) * (maxB - laneS8 b i) := Int.mul_nonneg (by omega) (by omega)
    have h2 : 0 ≤ (maxA + laneS8 a i) * (maxB + laneS8 b i) := Int.mul_nonneg (by omega) (by omega)
    have h3 : 0 ≤ (maxA - laneS8 a i) * (maxB + laneS8 b i) := Int.mul_nonneg (by omega) (by omega)
    have h4 : 0 ≤ (maxA + laneS8 a i) * (maxB - laneS8 b i) := Int.mul_nonneg (by omega) (by omega)
    have e1 : (maxA - laneS8 a i) * (maxB - laneS8 b i) = maxA * maxB - maxA * laneS8 b i - laneS8 a i * maxB + laneS8 a i * laneS8 b i := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    have e2 : (maxA + laneS8 a i) * (maxB + laneS8 b i) = maxA * maxB + maxA * laneS8 b i + laneS8 a i * maxB + laneS8 a i * laneS8 b i := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have e3 : (maxA - laneS8 a i) * (maxB + laneS8 b i) = maxA * maxB + maxA * laneS8 b i - laneS8 a i * maxB - laneS8 a i * laneS8 b i := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
    have e4 : (maxA + laneS8 a i) * (maxB - laneS8 b i) = maxA * maxB - maxA * laneS8 b i + laneS8 a i * maxB - laneS8 a i * laneS8 b i := by
      rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
    omega
  have p0 := lane_bd ⟨0, by decide⟩
  have p1 := lane_bd ⟨1, by decide⟩
  have p2 := lane_bd ⟨2, by decide⟩
  have p3 := lane_bd ⟨3, by decide⟩
  unfold dp4a_s32
  omega

/-! ## 4. Warp XOR Butterfly Reduction Algebra (`Fin 32`) -/

/-- Exact 5-stage `__shfl_xor_sync` reduction for any associative+commutative op. -/
def warpSumStage (f : Nat → Int) (off : Nat) (lane : Nat) : Int :=
  f lane + f (lane ^^^ off)

def warpXorReduce5 (f : Nat → Int) : Int :=
  let s1 := warpSumStage f 16
  let s2 := warpSumStage s1 8
  let s3 := warpSumStage s2 4
  let s4 := warpSumStage s3 2
  warpSumStage s4 1 0

def sumRange : Nat → Nat → (Nat → Int) → Int
  | _, 0,     _ => 0
  | s, n + 1, f => f s + sumRange (s + 1) n f

theorem warp_xor_butterfly_eq_sum (f : Nat → Int) :
    warpXorReduce5 f = sumRange 0 32 f := by
  simp only [warpXorReduce5, warpSumStage, sumRange]
  simp only [Nat.reduceAdd, Nat.reduceXor]
  omega

/-- Exact 4-lane sub-warp pairing sum matching Q4_K/Q5_K/Q6_K (`lane = 4*b + c`). -/
theorem warp_4lane_group_sum (g : Nat → Nat → Int) :
    sumRange 0 32 (fun lane => g (lane / 4) (lane % 4)) =
    sumRange 0 8 (fun b => sumRange 0 4 (fun c => g b c)) := by
  have step (b : Nat) :
      sumRange (4 * b) 4 (fun lane => g (lane / 4) (lane % 4)) =
      sumRange 0 4 (fun c => g b c) := by
    simp only [sumRange]
    have h0 : (4 * b) / 4 = b := by omega
    have h0m : (4 * b) % 4 = 0 := by omega
    have h1 : (4 * b + 1) / 4 = b := by omega
    have h1m : (4 * b + 1) % 4 = 1 := by omega
    have h2 : (4 * b + 1 + 1) / 4 = b := by omega
    have h2m : (4 * b + 1 + 1) % 4 = 2 := by omega
    have h3 : (4 * b + 1 + 1 + 1) / 4 = b := by omega
    have h3m : (4 * b + 1 + 1 + 1) % 4 = 3 := by omega
    rw [h0, h0m, h1, h1m, h2, h2m, h3, h3m]
  have add_split (s a b : Nat) (f : Nat → Int) :
      sumRange s (a + b) f = sumRange s a f + sumRange (s + a) b f := by
    induction a generalizing s with
    | zero => simp [sumRange]
    | succ k ih =>
      have : s + 1 + k = s + (k + 1) := by omega
      rw [show k + 1 + b = (k + b) + 1 by omega, sumRange, ih (s + 1), sumRange, this]
      omega
  have loop (k : Nat) :
      ∀ s : Nat, sumRange (4 * s) (4 * k) (fun lane => g (lane / 4) (lane % 4)) =
                 sumRange s k (fun b => sumRange 0 4 (fun c => g b c)) := by
    induction k with
    | zero => intro s; simp [sumRange]
    | succ m ih =>
      intro s
      have hsp := add_split (4 * s) 4 (4 * m) (fun lane => g (lane / 4) (lane % 4))
      rw [show 4 * (m + 1) = 4 + 4 * m by omega, hsp, step s,
          show 4 * s + 4 = 4 * (s + 1) by omega, ih (s + 1)]
      rfl
  exact loop 8 0

/-! ## 5. Exact Dyadic `Rat` Power-of-2 Helpers -/

/-- Exact power of 2 in `Rat`: `exp2Rat e = 2^e` for any signed integer exponent `e`. -/
def exp2Rat (e : Int) : Rat := (2 : Rat) ^ e

theorem exp2Rat_zero : exp2Rat 0 = 1 := by
  simp [exp2Rat]

theorem exp2Rat_pos (e : Int) : 0 < exp2Rat e := by
  unfold exp2Rat
  exact Rat.zpow_pos (by decide : (0 : Rat) < 2)

theorem exp2Rat_add (a b : Int) : exp2Rat (a + b) = exp2Rat a * exp2Rat b := by
  unfold exp2Rat
  exact Rat.zpow_add (by decide : (2 : Rat) ≠ 0) a b

theorem exp2Rat_sub_cancel (a b c : Int) :
    exp2Rat (a - b) * exp2Rat (b - c) = exp2Rat (a - c) := by
  rw [← exp2Rat_add]
  congr 1
  omega

end Ult.Formal.Common
