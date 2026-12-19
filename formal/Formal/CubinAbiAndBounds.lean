/-
  Formal/CubinAbiAndBounds.lean
  Formal ABI, alignment, overflow-free offset, and grid-launch bounds proofs for:
    - UltMegaOp 64-byte cache-line descriptor layout
    - GGUF v2/v3 zero-copy mmap bounds checking
    - CUDA grid launch ceiling coverage
    - AVX2 32-byte SIMD lane chunk coverage
-/
namespace Ult.Formal.CubinAbiAndBounds

/-- Exact 64-byte ABI field offset layout of `UltMegaOp`:
    uint32 op_type  @ 0  (4)
    uint32 flags    @ 4  (4)
    uint32 dim_m    @ 8  (4)
    uint32 dim_k    @ 12 (4)
    uint32 aux_u32  @ 16 (4)
    float  scalar   @ 20 (4)
    void*  src_a    @ 24 (8)
    void*  src_b    @ 32 (8)
    void*  src_c    @ 40 (8)
    void*  dst      @ 48 (8)
    void*  aux_ptr  @ 56 (8)
    Total           = 64 bytes (8-byte natural alignment, exact 1 L1/L2 cache line size). -/
theorem ult_mega_op_size_and_alignment :
    (4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 8 + 8 + 8 = 64) ∧
    (24 % 8 = 0) ∧ (32 % 8 = 0) ∧ (40 % 8 = 0) ∧
    (48 % 8 = 0) ∧ (56 % 8 = 0) ∧ (64 % 8 = 0) := by
  decide

/-- Ceiling division launch-bound coverage theorem: `((N + B - 1) / B) * B ≥ N`. -/
theorem grid_ceil_covers (N B : Nat) (hB : 0 < B) :
    N ≤ ((N + B - 1) / B) * B := by
  have hd := Nat.div_add_mod (N + B - 1) B
  have hmod := Nat.mod_lt (N + B - 1) hB
  have hcomm : B * ((N + B - 1) / B) = ((N + B - 1) / B) * B := Nat.mul_comm _ _
  omega

/-- Overflow-safe GGUF tensor byte multiplication precondition matching `compute_tensor_bytes`:
    if `count ≤ UINT64_MAX / elem_bytes` and `0 < elem_bytes`, exact product fits in `uint64_t`. -/
theorem gguf_u64_mul_no_overflow (count elem_bytes : Nat) (_he : 0 < elem_bytes)
    (h : count ≤ (2^64 - 1) / elem_bytes) :
    count * elem_bytes ≤ 2^64 - 1 := by
  have h1 : count * elem_bytes ≤ ((2^64 - 1) / elem_bytes) * elem_bytes :=
    Nat.mul_le_mul_right elem_bytes h
  have h2 : ((2^64 - 1) / elem_bytes) * elem_bytes ≤ 2^64 - 1 := by
    have hd := Nat.div_add_mod (2^64 - 1) elem_bytes
    rw [Nat.mul_comm] at hd
    omega
  exact Nat.le_trans h1 h2

/-- Subtraction-based `uint64_t` GGUF span check matching `gguf_loader.cpp`:
    no wraparound occurs when checking `rel_off ≤ file_size - data_base` and
    `byte_len ≤ (file_size - data_base) - rel_off` under `data_base ≤ file_size`. -/
theorem gguf_u64_span_safe (data_base rel_off byte_len file_size : Nat)
    (hfs : file_size < 2^64)
    (hdb : data_base ≤ file_size)
    (hrel : rel_off ≤ file_size - data_base)
    (hbl : byte_len ≤ (file_size - data_base) - rel_off) :
    data_base + rel_off + byte_len ≤ file_size ∧ data_base + rel_off + byte_len < 2^64 := by
  omega

/-- Overflow-safe GGUF tensor span check:
    If `data_base + rel_off + byte_len ≤ file_size` in exact Nat,
    then both `data_base + rel_off ≤ file_size` AND `rel_off + byte_len ≤ file_size`. -/
theorem gguf_span_safe (data_base rel_off byte_len file_size : Nat)
    (h : data_base + rel_off + byte_len ≤ file_size) :
    data_base + rel_off ≤ file_size ∧ rel_off + byte_len ≤ file_size := by
  omega

/-- GGUF tensor alignment helper: `align_up(off, align)` is always ≥ off and divisible by align. -/
def alignUp (off align : Nat) : Nat := ((off + align - 1) / align) * align

theorem alignUp_ge (off align : Nat) (ha : 0 < align) : off ≤ alignUp off align :=
  grid_ceil_covers off align ha

theorem alignUp_mod_zero (off align : Nat) (_ha : 0 < align) : alignUp off align % align = 0 := by
  simp [alignUp, Nat.mul_mod_left]

/-- Exact 16-byte `cp.async.cg.16` alignment guarantee for `BlockQ4_1` (20B) x 8 = 160B
    and `BlockQ8_1` (36B) x 8 = 288B. -/
theorem cp_async_tile_16b_aligned :
    (8 * 20) % 16 = 0 ∧ (8 * 36) % 16 = 0 ∧ (16384 % 16 = 0) := by
  decide

/-- M=4 speculative GEMV token-lane index safety:
    For any row `r < N` and token `m < 4`, flat index `m * N + r < 4 * N`. -/
theorem gemv_m4_out_in_bounds (N r m : Nat) (hr : r < N) (hm : m < 4) :
    m * N + r < 4 * N := by
  have : (m + 1) * N ≤ 4 * N := Nat.mul_le_mul_right N hm
  rw [Nat.add_mul, Nat.one_mul] at this
  omega

/-- AVX2 32-byte SIMD chunk coverage:
    for any `K` divisible by 32 and any element index `i < K`,
    chunk `c = i / 32 < K / 32`, lane `l = i % 32 < 32`, and `c * 32 + l = i`. -/
theorem avx2_chunk32_covers (K i : Nat) (hi : i < K) :
    i / 32 < (K + 31) / 32 ∧ i % 32 < 32 ∧ (i / 32) * 32 + (i % 32) = i := by
  have h1 : i / 32 < (K + 31) / 32 := by omega
  have h2 : i % 32 < 32 := Nat.mod_lt i (by decide)
  have h3 : (i / 32) * 32 + (i % 32) = i := by
    have hd := Nat.div_add_mod i 32
    omega
  exact ⟨h1, h2, h3⟩

/-- Ampere L2 persisting cache window clamping:
    `clamped = min req (min max_persist max_window)` never exceeds hardware limits or `req`. -/
theorem l2_persist_window_clamped (req max_persist max_window : Nat) :
    let cap     := Nat.min max_persist max_window
    let clamped := Nat.min req cap
    clamped ≤ req ∧ clamped ≤ max_persist ∧ clamped ≤ max_window := by
  dsimp only
  refine ⟨Nat.min_le_left req _, ?_, ?_⟩
  · exact Nat.le_trans (Nat.min_le_right req _) (Nat.min_le_left max_persist max_window)
  · exact Nat.le_trans (Nat.min_le_right req _) (Nat.min_le_right max_persist max_window)

/-- 2-stage deterministic argmax tie-breaking relation (higher value wins; ties go to lower index).
    Strictly associative on finite/NaN-sanitized scores (CUDA sanitizes `NaN` -> `-FLT_MAX`). -/
def argmaxBetter (a b : Int × Nat) : Bool :=
  (a.1 > b.1) || (a.1 == b.1 && a.2 < b.2)

def argmaxMerge (a b : Int × Nat) : Int × Nat :=
  if argmaxBetter b a then b else a

theorem two_stage_argmax_exact (a b c : Int × Nat) :
    argmaxMerge (argmaxMerge a b) c = argmaxMerge a (argmaxMerge b c) := by
  have hb_iff (x y : Int × Nat) :
      argmaxBetter x y = true ↔ (x.1 > y.1 ∨ (x.1 = y.1 ∧ x.2 < y.2)) := by
    simp [argmaxBetter]
  by_cases h1 : argmaxBetter b a = true
  · by_cases h2 : argmaxBetter c b = true
    · have h3 : argmaxBetter c a = true := by
        rw [hb_iff] at h1 h2 ⊢; omega
      simp [argmaxMerge, h1, h2, h3]
    · simp [argmaxMerge, h1, h2]
  · by_cases h2 : argmaxBetter c b = true
    · simp [argmaxMerge, h1, h2]
    · have h3 : argmaxBetter c a ≠ true := by
        intro hc
        rw [hb_iff] at hc
        have h1' : ¬(b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 < a.2)) := by rwa [← hb_iff]
        have h2' : ¬(c.1 > b.1 ∨ (c.1 = b.1 ∧ c.2 < b.2)) := by rwa [← hb_iff]
        omega
      simp [argmaxMerge, h1, h2, h3]

end Ult.Formal.CubinAbiAndBounds
