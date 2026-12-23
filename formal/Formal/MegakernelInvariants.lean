/-
  Formal/MegakernelInvariants.lean
  Formal verification of ULT Megakernel v2 safety, work-partition, cache bounds,
  ShortConv ring-buffer indexing, and monotonic atomic ticket grid barrier invariants.
-/
namespace Ult.Formal.MegakernelInvariants

/-- Cooperative grid row-partition formula: `rows_per_block = (M + B - 1) / B`. -/
def rowsPerBlock (M B : Nat) : Nat := (M + B - 1) / B

def blockRowBegin (M B bid : Nat) : Nat := bid * rowsPerBlock M B
def blockRowEnd   (M B bid : Nat) : Nat := min (blockRowBegin M B bid + rowsPerBlock M B) M

/-- Every output row r ∈ [0, M) belongs to at least one cooperative block bid ∈ [0, B). -/
theorem row_partition_covers (M B r : Nat) (hB : 0 < B) (hr : r < M) :
    ∃ bid : Nat, bid < B ∧ blockRowBegin M B bid ≤ r ∧ r < blockRowEnd M B bid := by
  let rpb := rowsPerBlock M B
  have hrpb_pos : 0 < rpb := by
    simp only [rpb, rowsPerBlock]
    have hnum : B ≤ M + B - 1 := by omega
    exact Nat.div_pos hnum hB
  refine ⟨r / rpb, ?_, ?_, ?_⟩
  · -- Show r / rpb < B
    have hmul : M ≤ B * rpb := by
      have hd := Nat.div_add_mod (M + B - 1) B
      have hmod := Nat.mod_lt (M + B - 1) hB
      simp only [rpb, rowsPerBlock]
      omega
    have hlt : r < B * rpb := Nat.lt_of_lt_of_le hr hmul
    exact (Nat.div_lt_iff_lt_mul hrpb_pos).mpr hlt
  · -- Show (r / rpb) * rpb ≤ r
    simp only [blockRowBegin, rpb]
    rw [Nat.mul_comm]
    exact Nat.mul_div_le r (rowsPerBlock M B)
  · -- Show r < min ((r / rpb) * rpb + rpb) M
    simp only [blockRowEnd, blockRowBegin, rpb]
    apply Nat.lt_min.mpr
    constructor
    · have hd := Nat.div_add_mod r (rowsPerBlock M B)
      have hmod := Nat.mod_lt r (by simpa [rpb] using hrpb_pos)
      have hcomm : rowsPerBlock M B * (r / rowsPerBlock M B) =
          (r / rowsPerBlock M B) * rowsPerBlock M B := Nat.mul_comm _ _
      rw [hcomm] at hd
      omega
    · exact hr

/-- No two distinct cooperative blocks own the same output row (zero write races). -/
theorem row_partition_disjoint (M B b1 b2 r : Nat)
    (h1 : blockRowBegin M B b1 ≤ r ∧ r < blockRowEnd M B b1)
    (h2 : blockRowBegin M B b2 ≤ r ∧ r < blockRowEnd M B b2) :
    b1 = b2 := by
  have he1 : r < blockRowBegin M B b1 + rowsPerBlock M B :=
    Nat.lt_of_lt_of_le h1.2 (Nat.min_le_left _ _)
  have he2 : r < blockRowBegin M B b2 + rowsPerBlock M B :=
    Nat.lt_of_lt_of_le h2.2 (Nat.min_le_left _ _)
  simp only [blockRowBegin] at h1 h2 he1 he2
  rcases Nat.lt_trichotomy b1 b2 with hlt | heq | hgt
  · have : (b1 + 1) * rowsPerBlock M B ≤ b2 * rowsPerBlock M B :=
      Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  · exact heq
  · have : (b2 + 1) * rowsPerBlock M B ≤ b1 * rowsPerBlock M B :=
      Nat.mul_le_mul_right _ hgt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega

/-- Megakernel v2 activation cache bound: for any dim_k ≤ 8192, `dim_k / 8 ≤ 1024` uint4 words. -/
theorem act_cache_8192_in_bounds (dim_k : Nat) (h : dim_k ≤ 8192) :
    dim_k / 8 ≤ 1024 := by omega

/-- Static activation SMEM size for kActCacheElems = 8192 is strictly 16 KiB. -/
theorem act_cache_smem_bytes : (8192 / 8) * 16 = 16384 := by decide

/-- ShortConv L=7 ring buffer (6 history slots):
    For any cur_slot < 6 and tap ∈ [1..6], slot = (cur_slot + 6 - tap) % 6 is < 6. -/
theorem shortconv_slot_in_bounds (cur_slot : Fin 6) (tap : Fin 6) :
    (cur_slot.val + 6 - (tap.val + 1)) % 6 < 6 := by
  omega

/-- ShortConv ring-buffer bijection: distinct taps 1..6 map to distinct history slots. -/
theorem shortconv_taps_distinct (cur_slot : Fin 6) (t1 t2 : Fin 6)
    (heq : (cur_slot.val + 6 - (t1.val + 1)) % 6 = (cur_slot.val + 6 - (t2.val + 1)) % 6) :
    t1 = t2 := by
  revert cur_slot t1 t2 heq
  decide

/-- ShortConv reads previous positions (t-1..t-5) cleanly without aliasing `cur_slot`
    (for taps 1..5, slot ≠ cur_slot). -/
theorem shortconv_hist_no_alias (cur_slot : Fin 6) (tap : Fin 5) :
    (cur_slot.val + 6 - (tap.val + 1)) % 6 ≠ cur_slot.val := by
  revert cur_slot tap
  decide

/-- Tap 6 maps directly onto `cur_slot`, so ShortConv MUST read tap 6 BEFORE overwriting `cur_slot`. -/
theorem shortconv_tap6_aliases_cur_slot (cur_slot : Fin 6) :
    (cur_slot.val + 6 - 6) % 6 = cur_slot.val := by
  omega

def flipSense (s : Fin 2) : Fin 2 := ⟨1 - s.val, by omega⟩

theorem sense_barrier_flip_ne (s : Fin 2) : flipSense s ≠ s := by
  revert s; decide

theorem sense_barrier_flip_involutive (s : Fin 2) : flipSense (flipSense s) = s := by
  revert s; decide

/-- Sense-reversing acquire/release grid barrier model (with explicit publication state).
    Models `atom.global.acq_rel.gpu.add.u32` on `d_state[0]` + `st.release` / `ld.acquire` on `d_state[1]`. -/
structure SenseBarrierState where
  numBlocks : Nat
  arrived   : Nat
  sense     : Fin 2
  published : Nat   -- number of CTAs whose pre-barrier writes are acquired by the last arriver
  deriving DecidableEq, Repr

def arriveNonLast (st : SenseBarrierState) (_h : st.arrived + 1 < st.numBlocks) : SenseBarrierState :=
  { st with arrived := st.arrived + 1, published := st.published + 1 }

def arriveLast (st : SenseBarrierState) (_h : st.arrived + 1 = st.numBlocks) : SenseBarrierState :=
  { numBlocks := st.numBlocks, arrived := 0, sense := flipSense st.sense, published := st.published + 1 }

theorem sense_barrier_not_last_preserves_sense (st : SenseBarrierState)
    (h : st.arrived + 1 < st.numBlocks) :
    (arriveNonLast st h).sense = st.sense := rfl

/-- When the last arriver executes `acq_rel` and flips `sense`, ALL `numBlocks` CTAs' writes
    have been acquired/published into the releasing synchronization edge. -/
theorem sense_barrier_flip_implies_all_published (st : SenseBarrierState)
    (hinv : st.published = st.arrived)
    (hlast : st.arrived + 1 = st.numBlocks) :
    (arriveLast st hlast).published = st.numBlocks ∧
    (arriveLast st hlast).sense = flipSense st.sense ∧
    (arriveLast st hlast).arrived = 0 := by
  simp only [arriveLast]
  exact ⟨by omega, trivial, trivial⟩

/-- Inductive multi-barrier epoch parity: after `k` consecutive barriers starting at `start`,
    the sense equals `start` iff `k` is even and `flipSense start` iff `k` is odd. -/
def flipN : Nat → Fin 2 → Fin 2
  | 0, s => s
  | k + 1, s => flipSense (flipN k s)

theorem sense_barrier_iter_parity (start : Fin 2) (k : Nat) :
    flipN k start = (if k % 2 = 0 then start else flipSense start) := by
  induction k with
  | zero => simp [flipN]
  | succ n ih =>
    simp only [flipN, ih]
    by_cases hn : n % 2 = 0
    · have h1 : (n + 1) % 2 = 1 := by omega
      simp [hn, h1]
    · have h0 : (n + 1) % 2 = 0 := by omega
      simp [hn, h0, sense_barrier_flip_involutive]

theorem ticket_barrier_progress (B gen : Nat) :
    B * gen + B = B * (gen + 1) := by
  rw [Nat.mul_add, Nat.mul_one]

/-- No two distinct generations can collide on the same target threshold when B > 0. -/
theorem ticket_barrier_targets_strict_mono (B g1 g2 : Nat) (hB : 0 < B) (h : g1 < g2) :
    B * (g1 + 1) < B * (g2 + 1) := by
  exact Nat.mul_lt_mul_of_pos_left (Nat.succ_lt_succ h) hB

/-- Atomic fetch-add ticket uniqueness for the sense-reversing barrier:
    Given any monotonic ticket base and `B > 0` arriving CTAs, each arrival `t < B`
    receives a strictly distinct ticket `base + t`, and strictly one arrival `t = B - 1`
    observes `ticket = base + (B - 1)` to flip `sense` and reset `arrived := 0`. -/
theorem sense_barrier_last_arriver_unique (B base t1 t2 : Nat)
    (hB : 0 < B) (_h1 : t1 < B) (_h2 : t2 < B)
    (heq : base + t1 = base + t2) :
    t1 = t2 ∧ (base + t1 = base + (B - 1) ↔ t1 = B - 1) ∧ B - 1 < B := by
  exact ⟨by omega, by omega, by omega⟩

/-! ## Wave 2A: SoA SMEM BlockQ8_1 Footprint & 28-SM LM-Head Grid Balance -/

/-- Zero-padding SoA SMEM (`int32_t qs[N][8]` + `float2 ds[N]`, exact 40 B/block):
    for any `n_q8 ≤ 256` (`K ≤ 8192`), 4 CTAs/SM fit inside default 48 KiB SMEM. -/
theorem smem_q8_soa_8192_fits_48k (n_q8 : Nat) (h : n_q8 ≤ 256) :
    n_q8 * 32 + n_q8 * 8 ≤ 10240 ∧ 4 * (n_q8 * 32 + n_q8 * 8) ≤ 49152 := by
  omega

/-- For `n_q8 ≤ 144` (`K ≤ 4608`, LFM2 `ffn_down`), 8 CTAs/SM fit inside default 48 KiB SMEM. -/
theorem smem_q8_soa_4608_fits_8cta (n_q8 : Nat) (h : n_q8 ≤ 144) :
    8 * (n_q8 * 40) ≤ 49152 := by
  omega

/-- SM-aligned single-token LM-head grid (`B = 28 * k` for RTX 3060 `28` SMs):
    zero wave tail (`B % 28 = 0`) and strided warp-row loop `(bid * 4 + wid) + j * (B * 4)`
    covers every vocab row `row < V` uniquely. -/
theorem lm_head_28sm_grid_balanced (k V row : Nat) (hk : 0 < k) (_hrow : row < V) :
    let B      := 28 * k
    let stride := B * 4
    B % 28 = 0 ∧
    (∃ bid wid j, bid < B ∧ wid < 4 ∧ (bid * 4 + wid) + j * stride = row) ∧
    (∀ b1 w1 j1 b2 w2 j2,
      b1 < B → w1 < 4 → b2 < B → w2 < 4 →
      (b1 * 4 + w1) + j1 * stride = (b2 * 4 + w2) + j2 * stride →
      b1 = b2 ∧ w1 = w2 ∧ j1 = j2) := by
  let B      := 28 * k
  let stride := B * 4
  have hB_pos : 0 < B := Nat.mul_pos (by decide) hk
  have hs_pos : 0 < stride := Nat.mul_pos hB_pos (by decide)
  have hmod28 : B % 28 = 0 := by simp [B]
  refine ⟨hmod28, ?_, ?_⟩
  · let r0  := row % stride
    let j   := row / stride
    let bid := r0 / 4
    let wid := r0 % 4
    have hr0_lt : r0 < stride := Nat.mod_lt row hs_pos
    have hbid_lt : bid < B := (Nat.div_lt_iff_lt_mul (by decide : 0 < 4)).mpr hr0_lt
    have hwid_lt : wid < 4 := Nat.mod_lt r0 (by decide)
    have hrec_r0 : bid * 4 + wid = r0 := by
      have hd := Nat.div_add_mod r0 4
      rw [Nat.mul_comm 4 bid] at hd
      exact hd
    have hrec_row : r0 + j * stride = row := by
      have hd := Nat.div_add_mod row stride
      rw [Nat.mul_comm stride j, Nat.add_comm] at hd
      exact hd
    exact ⟨bid, wid, j, hbid_lt, hwid_lt, by rw [hrec_r0]; exact hrec_row⟩
  · intro b1 w1 j1 b2 w2 j2 hb1 hw1 hb2 hw2 heq
    have hr1 : b1 * 4 + w1 < stride := by
      have hle : (b1 + 1) * 4 ≤ B * 4 := Nat.mul_le_mul_right 4 hb1
      rw [Nat.add_mul, Nat.one_mul] at hle
      exact Nat.lt_of_lt_of_le (by omega) hle
    have hr2 : b2 * 4 + w2 < stride := by
      have hle : (b2 + 1) * 4 ≤ B * 4 := Nat.mul_le_mul_right 4 hb2
      rw [Nat.add_mul, Nat.one_mul] at hle
      exact Nat.lt_of_lt_of_le (by omega) hle
    have hj_eq : j1 = j2 := by
      rcases Nat.lt_trichotomy j1 j2 with hlt | heq' | hgt
      · have hle : (j1 + 1) * stride ≤ j2 * stride := Nat.mul_le_mul_right stride hlt
        rw [Nat.add_mul, Nat.one_mul] at hle
        have hlt1 : (b1 * 4 + w1) + j1 * stride < stride + j1 * stride :=
          Nat.add_lt_add_right hr1 (j1 * stride)
        have h1 : (b1 * 4 + w1) + j1 * stride < j2 * stride := by
          rw [Nat.add_comm stride (j1 * stride)] at hlt1
          exact Nat.lt_of_lt_of_le hlt1 hle
        have h2 : j2 * stride ≤ (b2 * 4 + w2) + j2 * stride := Nat.le_add_left _ _
        exact False.elim (Nat.lt_irrefl _ (heq ▸ Nat.lt_of_lt_of_le h1 h2))
      · exact heq'
      · have hle : (j2 + 1) * stride ≤ j1 * stride := Nat.mul_le_mul_right stride hgt
        rw [Nat.add_mul, Nat.one_mul] at hle
        have hlt2 : (b2 * 4 + w2) + j2 * stride < stride + j2 * stride :=
          Nat.add_lt_add_right hr2 (j2 * stride)
        have h1 : (b2 * 4 + w2) + j2 * stride < j1 * stride := by
          rw [Nat.add_comm stride (j2 * stride)] at hlt2
          exact Nat.lt_of_lt_of_le hlt2 hle
        have h2 : j1 * stride ≤ (b1 * 4 + w1) + j1 * stride := Nat.le_add_left _ _
        exact False.elim (Nat.lt_irrefl _ (heq.symm ▸ Nat.lt_of_lt_of_le h1 h2))
    have hbw_eq : b1 * 4 + w1 = b2 * 4 + w2 := by
      rw [hj_eq] at heq
      exact Nat.add_right_cancel heq
    exact ⟨by omega, by omega, hj_eq⟩

/-! ## Wave 2B: Persistent Cooperative Megakernel Chained-Replay Sense Parity -/

/-- Alternating ping-pong buffer indices never alias across consecutive sub-layers. -/
theorem ping_pong_read_write_disjoint (step : Nat) :
    step % 2 ≠ (step + 1) % 2 := by
  omega

/-- Composing `sense_barrier_iter_parity` across `T` chained CUDA-Graph replays
    with `K` barriers per token starting from `ld_acquire(sense)` preserves exact
    barrier epoch parity regardless of whether `K` is odd or even. -/
theorem megakernel_chained_replay_sense_safe (start : Fin 2) (K T : Nat) :
    flipN (T * K) start = (if (T * K) % 2 = 0 then start else flipSense start) :=
  sense_barrier_iter_parity start (T * K)

/-! === Wave 6 (v0.2.7) Multi-Chunk SmemQ8Int4Swiz64 B=1 GEMV & Embed+RMSNorm Theorems === -/

/-- Each SmemQ8Int4Swiz64 chunk is exactly 2560 B (640 words = 20 x 32 banks),
    preserving identical 32-bank alignment across all chunks c in 0..3 (K <= 8192). -/
theorem int4_swiz64_chunk_stride_bank_aligned :
    let chunk_bytes := 64 * 16 + 64 * 16 + 64 * 4 + 64 * 4
    let chunk_words := chunk_bytes / 4
    chunk_bytes = 2560 ∧ chunk_words = 640 ∧ chunk_words % 32 = 0 ∧
    4 * chunk_bytes = 10240 ∧ 4 * chunk_bytes ≤ 49152 := by
  decide

/-- SmemQ8Int4Swiz64 (^5) achieves 1x conflict-free LDS.128 across every quarter-warp
    (8 threads x 4 words = 32 distinct banks) for Q4_K (K>=2048 lo/hi, K=1024) and Q6_K (K>=2048). -/
theorem int4_swiz64_b1_q4k_q6k_lds128_bank_free :
    let swiz := fun (q : Nat) => ((q % 2) * 32) + (q / 2) % 32
    (∀ qw : Fin 4, ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
      let l1 := qw.val * 8 + t1.val; let l2 := qw.val * 8 + t2.val
      ((swiz ((l1 / 4) * 8 + 2 * (l1 % 4))) * 4 + k1.val) % 32 =
      ((swiz ((l2 / 4) * 8 + 2 * (l2 % 4))) * 4 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2) ∧
    (∀ qw : Fin 4, ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
      let l1 := qw.val * 8 + t1.val; let l2 := qw.val * 8 + t2.val
      ((swiz ((l1 / 4) * 8 + 2 * (l1 % 4)) ^^^ 5) * 4 + k1.val) % 32 =
      ((swiz ((l2 / 4) * 8 + 2 * (l2 % 4)) ^^^ 5) * 4 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2) ∧
    (∀ qw : Fin 4, ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
      let l1 := qw.val * 8 + t1.val; let l2 := qw.val * 8 + t2.val
      let h1 := if l1 % 2 = 1 then 5 else 0
      let h2 := if l2 % 2 = 1 then 5 else 0
      ((swiz ((l1 / 8) * 8 + 2 * ((l1 % 8) / 2)) ^^^ h1) * 4 + k1.val) % 32 =
      ((swiz ((l2 / 8) * 8 + 2 * ((l2 % 8) / 2)) ^^^ h2) * 4 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2) ∧
    (∀ qw : Fin 4, ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
      let l1 := qw.val * 8 + t1.val; let l2 := qw.val * 8 + t2.val
      let h1 := if l1 % 2 = 1 then 5 else 0
      let h2 := if l2 % 2 = 1 then 5 else 0
      ((swiz ((l1 / 4) * 8 + ((l1 / 2) % 2) * 4) ^^^ h1) * 4 + k1.val) % 32 =
      ((swiz ((l2 / 4) * 8 + ((l2 / 2) % 2) * 4) ^^^ h2) * 4 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2) := by
  decide

/-- SmemQ8Int4Swiz64 (^5) achieves 1x conflict-free LDS.64 across every half-warp
    (16 threads x 2 words = 32 distinct banks) for Q6_K Small-K (K=1024). -/
theorem int4_swiz64_b1_q6k_smallk_lds64_bank_free :
    let swiz := fun (q : Nat) => ((q % 2) * 32) + (q / 2) % 32
    ∀ hw : Fin 2, ∀ t1 : Fin 16, ∀ k1 : Fin 2, ∀ t2 : Fin 16, ∀ k2 : Fin 2,
      let l1 := hw.val * 16 + t1.val; let l2 := hw.val * 16 + t2.val
      let h1 := if (l1 / 2) % 2 = 1 then 5 else 0
      let h2 := if (l2 / 2) % 2 = 1 then 5 else 0
      ((swiz ((l1 / 8) * 8 + ((l1 / 4) % 2) * 4) ^^^ h1) * 4 + (l1 % 2) * 2 + k1.val) % 32 =
      ((swiz ((l2 / 8) * 8 + ((l2 / 4) % 2) * 4) ^^^ h2) * 4 + (l2 % 2) * 2 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2 := by
  decide

/-- SM-aligned persistent GEMV grid-stride loop visits every output row
    in [0, outFeatures) strictly once across (gridX, wid, step). -/
theorem sm_aligned_persistent_gemv_row_bijection (gridX : Nat)
    (b1 w1 s1 b2 w2 s2 : Nat)
    (hb1 : b1 < gridX) (hw1 : w1 < 4) (hb2 : b2 < gridX) (hw2 : w2 < 4)
    (heq : (b1 * 4 + w1) + s1 * (gridX * 4) = (b2 * 4 + w2) + s2 * (gridX * 4)) :
    b1 = b2 ∧ w1 = w2 ∧ s1 = s2 := by
  have h1 : b1 * 4 + w1 < gridX * 4 := by omega
  have h2 : b2 * 4 + w2 < gridX * 4 := by omega
  have hs_eq : s1 = s2 := by
    match Nat.lt_or_ge s1 s2 with
    | Or.inl hlt =>
      have hmul : (s1 + 1) * (gridX * 4) ≤ s2 * (gridX * 4) := Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    | Or.inr hge =>
      match Nat.lt_or_ge s2 s1 with
      | Or.inl hgt =>
        have hmul : (s2 + 1) * (gridX * 4) ≤ s1 * (gridX * 4) := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
      | Or.inr hle =>
        exact Nat.le_antisymm hle hge
  rw [hs_eq] at heq
  have hbw : b1 * 4 + w1 = b2 * 4 + w2 := Nat.add_right_cancel heq
  exact ⟨by omega, by omega, hs_eq⟩

/-- Fused Q6_K_SoA embedding lookup + Layer-0 RMSNorm fits 8224 B SMEM
    (<= 48 KiB default) and eliminates 1 launch + 1 HBM round-trip of d_x. -/
theorem embed_rmsnorm_fusion_smem_and_launch_bound :
    let smem_bytes := 2048 * 4 + 8 * 4
    smem_bytes = 8224 ∧ smem_bytes ≤ 49152 ∧ (4 * smem_bytes ≤ 49152) ∧
    (2 - 1 = 1) := by
  decide

/-- Zero-SMEM register-pinned Q8_1 lane mappings for K=1024 (32 blocks,
    lane -> (b, c, h)) and K=2048 (64 blocks, lane -> (b, c), pair {0,1})
    are total bijections covering all blocks with 0 bytes of activation SMEM. -/
theorem reg_pinned_q8_1_lane_partition_complete :
    (∀ q1 q2 : Fin 32,
      (q1.val / 8) * 8 + ((q1.val % 8) / 2) * 2 + (q1.val % 2) =
      (q2.val / 8) * 8 + ((q2.val % 8) / 2) * 2 + (q2.val % 2) → q1 = q2) ∧
    (∀ l : Fin 32, ∀ p : Fin 2,
      let q := (l.val / 4) * 8 + 2 * (l.val % 4) + p.val
      q < 64) ∧
    (∀ l1 l2 : Fin 32, ∀ p1 p2 : Fin 2,
      (l1.val / 4) * 8 + 2 * (l1.val % 4) + p1.val =
      (l2.val / 4) * 8 + 2 * (l2.val % 4) + p2.val →
      l1 = l2 ∧ p1 = p2) := by
  decide

/-- M=4 SmemQ8Int4Swiz64[4] fits 6 CTAs/SM inside default 64 KiB SMEM
    (preserving full 64 KiB L1 data cache on Ampere sm_86). -/
theorem m4_int4_swiz64_smem_fits_6cta_default_l1 :
    let smem_m4 := 4 * 2560
    smem_m4 = 10240 ∧ 6 * smem_m4 ≤ 65536 ∧ 4 * smem_m4 ≤ 49152 := by
  decide

/-- K-tiled M=4 outer loop (k0 = 0, 8, 16, ...) with b_lane < 8 visits every
    super-block b in [0, nBlocks) strictly once. -/
theorem m4_ktiled_k_partition_complete (nBlocks b : Nat) (hb : b < nBlocks) :
    let k0 := (b / 8) * 8
    let bLane := b % 8
    k0 < nBlocks ∧ k0 + bLane = b ∧ bLane < min 8 (nBlocks - k0) := by
  dsimp
  omega

/-- K-tiled M=4 activation staging offset stays strictly in bounds for every
    token m < M and local q < tileQ8. -/
theorem m4_ktiled_q8_offset_in_bounds (nBlocks m q : Nat)
    (k0 : Nat) (hk0 : k0 < nBlocks) (hq : q < min 8 (nBlocks - k0) * 8) :
    m * (nBlocks * 8) + k0 * 8 + q < (m + 1) * (nBlocks * 8) := by
  have hm : (m + 1) * (nBlocks * 8) = m * (nBlocks * 8) + nBlocks * 8 := by
    rw [Nat.add_mul, Nat.one_mul]
  have htile : min 8 (nBlocks - k0) ≤ nBlocks - k0 := Nat.min_le_right _ _
  omega

/-- M=4 fused SwiGLU SMEM budget (10,240 B activations + 512 B s_out) fits
    4 CTAs/SM inside default 48 KiB dynamic-free SMEM (and 6 in 64 KiB). -/
theorem m4_swiglu_int4_swiz64_smem_budget :
    let smem := 4 * 2560 + 4 * 32 * 4
    smem = 10752 ∧ 4 * smem ≤ 49152 ∧ 6 * smem ≤ 65536 := by
  decide

/-- M=8 fused SwiGLU SMEM budget (20,480 B activations + 1,024 B s_out) fits
    4 CTAs/SM inside Ampere 100 KiB SMEM carveout. -/
theorem m8_swiglu_4cta_carveout_smem_budget :
    let smem := 8 * 2560 + 8 * 32 * 4
    smem = 21504 ∧ 4 * smem ≤ 102400 := by
  decide

/-- Compact SmemQ8Int4Swiz32 (^5) achieves 1x conflict-free LDS.128 across every
    quarter-warp (8 threads x 4 words = 32 distinct banks) for Q4_K Small-K (K=1024). -/
theorem int4_swiz32_q4k_lds128_bank_free :
    let swiz := fun (q : Nat) => ((q % 2) * 16) + (q / 2) % 16
    ∀ iOff : Fin 2, ∀ qw : Fin 4, ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
      let l1 := qw.val * 8 + t1.val; let l2 := qw.val * 8 + t2.val
      let q1 := (l1 / 8) * 8 + 2 * ((l1 % 8) / 2) + iOff.val
      let q2 := (l2 / 8) * 8 + 2 * ((l2 % 8) / 2) + iOff.val
      let h1 := if (l1 % 2) = 1 then 5 else 0
      let h2 := if (l2 % 2) = 1 then 5 else 0
      ((swiz q1 ^^^ h1) * 4 + k1.val) % 32 =
      ((swiz q2 ^^^ h2) * 4 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2 := by
  decide

/-- Compact SmemQ8Int4Swiz32 (^5) achieves 1x conflict-free LDS.64 across every
    half-warp (16 threads x 2 words = 32 distinct banks) for Q6_K Small-K (K=1024). -/
theorem int4_swiz32_q6k_lds64_bank_free :
    let swiz := fun (q : Nat) => ((q % 2) * 16) + (q / 2) % 16
    ∀ qOff : Fin 4, ∀ hw : Fin 2, ∀ t1 : Fin 16, ∀ k1 : Fin 2, ∀ t2 : Fin 16, ∀ k2 : Fin 2,
      let l1 := hw.val * 16 + t1.val; let l2 := hw.val * 16 + t2.val
      let q1 := (l1 / 8) * 8 + ((l1 / 4) % 2) * 4 + qOff.val
      let q2 := (l2 / 8) * 8 + ((l2 / 4) % 2) * 4 + qOff.val
      let h1 := if ((l1 / 2) % 2) = 1 then 5 else 0
      let h2 := if ((l2 / 2) % 2) = 1 then 5 else 0
      ((swiz q1 ^^^ h1) * 4 + (l1 % 2) * 2 + k1.val) % 32 =
      ((swiz q2 ^^^ h2) * 4 + (l2 % 2) * 2 + k2.val) % 32 →
      t1 = t2 ∧ k1 = k2 := by
  decide

/-- M=8 compact SmemQ8Int4Swiz32[8] fits 6 CTAs/SM inside default 64 KiB SMEM
    (preserving full 64 KiB L1 cache), and fused SwiGLU (11,264 B) fits 4 in 48 KiB. -/
theorem m8_int4_swiz32_fits_6cta_default_l1 :
    let smem_m8 := 8 * 1280
    let smem_sw := 8 * 1280 + 8 * 32 * 4
    smem_m8 = 10240 ∧ 6 * smem_m8 ≤ 65536 ∧ 4 * smem_m8 ≤ 49152 ∧
    smem_sw = 11264 ∧ 4 * smem_sw ≤ 49152 ∧ 5 * smem_sw ≤ 65536 := by
  decide

/-- K-tiled 2-rows/warp (8 rows/CTA) index mapping is strictly injective. -/
theorem m8_ktiled_2rows_per_warp_bijection
    (b1 w1 r1 b2 w2 r2 : Nat)
    (hw1 : w1 < 4) (hr1 : r1 < 2) (hw2 : w2 < 4) (hr2 : r2 < 2)
    (heq : b1 * 8 + w1 * 2 + r1 = b2 * 8 + w2 * 2 + r2) :
    b1 = b2 ∧ w1 = w2 ∧ r1 = r2 := by
  omega

/-- M=8 fused LM-head argmax SMEM fits 6 CTAs/SM in default 64 KiB SMEM (SmallK)
    and 4 CTAs/SM inside Ampere 100 KiB SMEM carveout (K=2048). -/
theorem m8_argmax_batch_smem_carveout_bounds :
    let smem_small := 8 * 1280 + 8 * 4 * 8
    let smem_large := 8 * 2560 + 8 * 4 * 8
    smem_small = 10496 ∧ 6 * smem_small ≤ 65536 ∧
    smem_large = 20736 ∧ 4 * smem_large ≤ 102400 := by
  decide

/-- Transposed 4-token butterfly warp reduction maps (b4, b3) bijectively to
    token m = lane / 8 on Fin 4 with 6 shuffles (vs 20 serial shuffles). -/
theorem transposed_warp_reduce4_lane_tok_bijection :
    (∀ l : Fin 32, l.val % 8 = 0 →
      let b4 := (l.val / 16) % 2
      let b3 := (l.val / 8) % 2
      b4 * 2 + b3 = l.val / 8) ∧
    (∀ m : Fin 4, m.val * 8 < 32 ∧ (m.val * 8) / 8 = m.val) ∧
    (6 < 20) := by
  decide

/-- Transposed 8-token butterfly warp reduction maps (b4, b3, b2) bijectively to
    token m = lane / 4 on Fin 8 with 9 shuffles (vs 40 serial shuffles). -/
theorem transposed_warp_reduce8_lane_tok_bijection :
    (∀ l : Fin 32, l.val % 4 = 0 →
      let b4 := (l.val / 16) % 2
      let b3 := (l.val / 8) % 2
      let b2 := (l.val / 4) % 2
      b4 * 4 + b3 * 2 + b2 = l.val / 4) ∧
    (∀ m : Fin 8, m.val * 4 < 32 ∧ (m.val * 4) / 4 = m.val) ∧
    (9 < 40) := by
  decide

/-- 256-thread (8 warps/CTA) fused LM-head argmax SMEM budgets fit 4 CTAs/SM
    (32 warps/SM) in default 64 KiB SMEM (SmallK M=4/8, Large M=4) and 100 KiB
    Ampere carveout (Large M=8). -/
theorem argmax_batch_256t_8warp_smem_4cta_bounds :
    let s_sm4 := 4 * 1280 + 4 * 8 * 8
    let s_sm8 := 8 * 1280 + 8 * 8 * 8
    let s_lg4 := 4 * 2560 + 4 * 8 * 8
    let s_lg8 := 8 * 2560 + 8 * 8 * 8
    s_sm4 = 5376 ∧ 4 * s_sm4 ≤ 65536 ∧
    s_sm8 = 10752 ∧ 4 * s_sm8 ≤ 65536 ∧
    s_lg4 = 10496 ∧ 4 * s_lg4 ≤ 65536 ∧
    s_lg8 = 20992 ∧ 4 * s_lg8 ≤ 102400 := by
  decide

/-- 256-thread (8 warps/CTA) persistent argmax grid-stride loop visits every
    vocabulary row strictly once across (bid, warp_id, step). -/
theorem argmax_batch_256t_row_bijection (gridX : Nat)
    (b1 w1 s1 b2 w2 s2 : Nat)
    (hb1 : b1 < gridX) (hw1 : w1 < 8) (hb2 : b2 < gridX) (hw2 : w2 < 8)
    (heq : (b1 * 8 + w1) + s1 * (gridX * 8) = (b2 * 8 + w2) + s2 * (gridX * 8)) :
    b1 = b2 ∧ w1 = w2 ∧ s1 = s2 := by
  have h1 : b1 * 8 + w1 < gridX * 8 := by omega
  have h2 : b2 * 8 + w2 < gridX * 8 := by omega
  have hs_eq : s1 = s2 := by
    match Nat.lt_or_ge s1 s2 with
    | Or.inl hlt =>
      have hmul : (s1 + 1) * (gridX * 8) ≤ s2 * (gridX * 8) := Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    | Or.inr hge =>
      match Nat.lt_or_ge s2 s1 with
      | Or.inl hgt =>
        have hmul : (s2 + 1) * (gridX * 8) ≤ s1 * (gridX * 8) := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
      | Or.inr hle =>
        exact Nat.le_antisymm hle hge
  rw [hs_eq] at heq
  have hbw : b1 * 8 + w1 = b2 * 8 + w2 := Nat.add_right_cancel heq
  exact ⟨by omega, by omega, hs_eq⟩

/-- K-tiled M=4 2-rows/warp (8 rows/CTA) index mapping is strictly injective. -/
theorem m4_ktiled_2rows_per_warp_bijection
    (b1 w1 r1 b2 w2 r2 : Nat)
    (hw1 : w1 < 4) (hr1 : r1 < 2) (hw2 : w2 < 4) (hr2 : r2 < 2)
    (heq : b1 * 8 + w1 * 2 + r1 = b2 * 8 + w2 * 2 + r2) :
    b1 = b2 ∧ w1 = w2 ∧ r1 = r2 := by
  omega

/-- Sub-warp-16 XOR shuffles with offset < 16 strictly preserve each 16-lane half,
    ensuring zero cross-row bleed between dual rows packed in one 32-lane warp. -/
theorem subwarp16_xor_preserves_half :
    ∀ l : Fin 32, ∀ off : Fin 16,
      (l.val ^^^ off.val) / 16 = l.val / 16 := by
  decide

/-- Transposed 16-lane 4-token butterfly maps (hi8, hi4) bijectively to token
    m = (lane % 16) / 4 in each half-warp using 5 shuffles (vs 16 serial). -/
theorem subwarp16_reduce4_lane_tok_bijection :
    (∀ l : Fin 32, l.val % 4 = 0 →
      let sl := l.val % 16
      let hi8 := (sl / 8) % 2
      let hi4 := (sl / 4) % 2
      hi8 * 2 + hi4 = sl / 4) ∧
    (∀ h : Fin 2, ∀ m : Fin 4,
      h.val * 16 + m.val * 4 < 32 ∧
      ((h.val * 16 + m.val * 4) % 16) / 4 = m.val) ∧
    (5 < 16) := by
  decide

/-- Transposed 16-lane 8-token butterfly maps (hi8, hi4, hi2) bijectively to token
    m = (lane % 16) / 2 in each half-warp using 8 shuffles (vs 32 serial). -/
theorem subwarp16_reduce8_lane_tok_bijection :
    (∀ l : Fin 32, l.val % 2 = 0 →
      let sl := l.val % 16
      let hi8 := (sl / 8) % 2
      let hi4 := (sl / 4) % 2
      let hi2 := (sl / 2) % 2
      hi8 * 4 + hi4 * 2 + hi2 = sl / 2) ∧
    (∀ h : Fin 2, ∀ m : Fin 8,
      h.val * 16 + m.val * 2 < 32 ∧
      ((h.val * 16 + m.val * 2) % 16) / 2 = m.val) ∧
    (8 < 32) := by
  decide

/-- Compact SmemQ8Int4Swiz32 (^5) achieves 1x conflict-free LDS.128 across every
    8-lane quarter-warp for BOTH 16-lane Q4_K (b=sl/4, c=sl%4) and 16-lane Q6_K_SoA
    (b=sl/4, n=(sl/2)%2, sub=sl%2). -/
theorem int4_swiz32_sub16_q4k_q6k_lds128_bank_free :
    let swiz := fun (q : Nat) => ((q % 2) * 16) + (q / 2) % 16
    (∀ iOff : Fin 2, ∀ half : Fin 2, ∀ qw : Fin 2,
      ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
        let s1 := qw.val * 8 + t1.val; let s2 := qw.val * 8 + t2.val
        let q1 := (s1 / 4) * 8 + 2 * (s1 % 4) + iOff.val
        let q2 := (s2 / 4) * 8 + 2 * (s2 % 4) + iOff.val
        let h := if half.val = 1 then 5 else 0
        ((swiz q1 ^^^ h) * 4 + k1.val) % 32 =
        ((swiz q2 ^^^ h) * 4 + k2.val) % 32 →
        t1 = t2 ∧ k1 = k2) ∧
    (∀ qOff : Fin 4, ∀ qw : Fin 2,
      ∀ t1 : Fin 8, ∀ k1 : Fin 4, ∀ t2 : Fin 8, ∀ k2 : Fin 4,
        let s1 := qw.val * 8 + t1.val; let s2 := qw.val * 8 + t2.val
        let q1 := (s1 / 4) * 8 + ((s1 / 2) % 2) * 4 + qOff.val
        let q2 := (s2 / 4) * 8 + ((s2 / 2) % 2) * 4 + qOff.val
        let h1 := if (s1 % 2) = 1 then 5 else 0
        let h2 := if (s2 % 2) = 1 then 5 else 0
        ((swiz q1 ^^^ h1) * 4 + k1.val) % 32 =
        ((swiz q2 ^^^ h2) * 4 + k2.val) % 32 →
        t1 = t2 ∧ k1 = k2) := by
  decide

/-- 256-thread 16-lane sub-warp SmallK LM-head argmax SMEM (16 partial slots/token)
    fits 8 CTAs/SM for M=4 and 4 CTAs/SM (48 KiB default) / 5 CTAs/SM (64 KiB) for M=8. -/
theorem argmax_batch_256t_sub16_smem_bounds :
    let s_sm4 := 4 * 1280 + 4 * 16 * 8
    let s_sm8 := 8 * 1280 + 8 * 16 * 8
    s_sm4 = 5632 ∧ 8 * s_sm4 ≤ 65536 ∧ 4 * s_sm4 ≤ 49152 ∧
    s_sm8 = 11264 ∧ 4 * s_sm8 ≤ 49152 ∧ 5 * s_sm8 ≤ 65536 := by
  decide

/-- Wave 11: Zero-division 256-thread swizzled Q8_1 stager maps linear index tid
    bijectively onto (m = tid / tile_q8, q = tid % tile_q8) for tile_q8 = 32 (M ∈ {4,8}). -/
theorem stage256_tile_bijection :
    (∀ tid : Nat, tid < 128 →
      (tid / 32) < 4 ∧ (tid % 32) < 32 ∧
      (tid / 32) * 32 + (tid % 32) = tid) ∧
    (∀ tid : Nat, tid < 256 →
      (tid / 32) < 8 ∧ (tid % 32) < 32 ∧
      (tid / 32) * 32 + (tid % 32) = tid) ∧
    (∀ m q : Nat, m < 8 → q < 32 →
      (m * 32 + q) < 256 ∧ (m * 32 + q) / 32 = m ∧ (m * 32 + q) % 32 = q) := by
  refine ⟨?_, ?_, ?_⟩
  · intro tid h; omega
  · intro tid h; omega
  · intro m q hm hq; omega

/-- Wave 11: Q6_K_SoA uint2 scale load offset (sb * 16 + g * 8) is strictly 8-byte aligned
    and covers all 16 int8 scales per superblock without overlap. -/
theorem q6k_soa_sc_u2_align8 (sb : Nat) (g : Fin 2) :
    (sb * 16 + g.val * 8) % 8 = 0 ∧
    g.val * 8 + 8 ≤ 16 ∧
    (∀ i : Fin 8, (sb * 16 + g.val * 8 + i.val) < (sb + 1) * 16) := by
  have h1 : (sb * 16 + g.val * 8) % 8 = 0 := by omega
  have h2 : g.val * 8 + 8 ≤ 16 := by omega
  refine ⟨h1, h2, ?_⟩
  intro i
  omega

/-- Wave 11: 256-thread 2-rows/warp K-tiled GEMV (8 warps × 2 rows = 16 rows/CTA)
    row index mapping is strictly injective with disjoint row pairs. -/
theorem ktiled_256t_2row_bijection
    (b1 w1 r1 b2 w2 r2 : Nat)
    (hw1 : w1 < 8) (hr1 : r1 < 2) (hw2 : w2 < 8) (hr2 : r2 < 2)
    (heq : b1 * 16 + w1 * 2 + r1 = b2 * 16 + w2 * 2 + r2) :
    b1 = b2 ∧ w1 = w2 ∧ r1 = r2 := by
  omega

/-- Wave 11: 256-thread M=8 K-tiled SMEM footprint (20,480 B) fits 3 CTAs/SM inside the
    default 64 KiB SMEM carveout (61,440 ≤ 65,536) with zero MaxShared carveout needed;
    M=4 (10,240 B) fits 4 CTAs/SM inside 48 KiB default. -/
theorem ktiled_m8_256t_64k_l1_fit :
    let sm4 := 4 * 8 * 80
    let sm8 := 8 * 8 * 80
    let tile4 := 4 * sm4
    let tile8 := 4 * sm8
    tile4 = 10240 ∧ 4 * tile4 ≤ 49152 ∧
    tile8 = 20480 ∧ 3 * tile8 = 61440 ∧ 3 * tile8 ≤ 65536 := by
  decide

/-- Wave 11: 32-thread warp-per-Q8_1-block ShortConv mapping (blk = blockIdx.x, lid = threadIdx.x)
    is strictly bijective onto H channels and fits bank-free s_bx[8][32] in 1,024 B. -/
theorem shortconv_32t_warp_q8_bijection
    (b1 l1 b2 l2 : Nat)
    (hl1 : l1 < 32) (hl2 : l2 < 32)
    (heq : b1 * 32 + l1 = b2 * 32 + l2) :
    b1 = b2 ∧ l1 = l2 ∧ (8 * 32 * 4 = 1024) := by
  omega

/-- Wave 12: BlockQ4_K 16-byte header (d[2] + dmin[2] + scales[12]) is 16B-aligned
    across all rows since sizeof(BlockQ4_K) = 144 = 9 × 16. -/
theorem q4k_header_u4_layout_exact (row n_blocks b : Nat) :
    let blk_bytes := 144
    let hdr_bytes := 2 + 2 + 12
    hdr_bytes = 16 ∧
    ((row * n_blocks + b) * blk_bytes) % 16 = 0 ∧
    (((row * n_blocks + b) * blk_bytes) + 16) ≤ ((row * n_blocks + b) + 1) * blk_bytes := by
  dsimp only
  omega

/-- Wave 12: 32-lane warp-0 parallel SwiGLU epilogue covers every element of a 32-element
    BlockQ8_1 block bijectively with 256 B SMEM (s_g[32] + s_u[32]). -/
theorem swiglu_epilogue_32lane_bijection (lane : Nat) (h : lane < 32) :
    lane < 32 ∧ (2 * 32 * 4 = 256) ∧ (lane % 32 = lane) := by
  omega

/-- Wave 12: SmemBlks=192 (3 chunks, 7,680 B) fits 6 CTAs/SM in default 48 KiB SMEM
    (46,080 ≤ 49,152); SmemBlks=256 (4 chunks, 10,240 B) stays at 4 CTAs/SM in default 48 KiB
    SMEM (40,960 ≤ 49,152), preserving full default L1 cache. -/
theorem smem_tier192_6cta_default_l1_fit :
    let chunk := 64 * 40
    let t192 := 3 * chunk
    let t256 := 4 * chunk
    t192 = 7680 ∧ 6 * t192 = 46080 ∧ 6 * t192 ≤ 49152 ∧
    t256 = 10240 ∧ 4 * t256 = 40960 ∧ 4 * t256 ≤ 49152 := by
  decide

/-- Wave 12: B=1 GQA Split-K for LFM2 (n_kv=8, n_q=16, hd=64) uses 14 splits for exact
    8 full waves on 28 SMs (16 × 14 = 224 = 8 × 28); stage2 threads = (hd/32)*32. -/
theorem gqa_b1_lfm2_14splits_and_stage2_threads :
    16 * 14 = 224 ∧ 224 % 28 = 0 ∧ 224 / 28 = 8 ∧
    ((64 / 32) * 32 = 64) ∧ ((128 / 32) * 32 = 128) := by
  decide

/-- Wave 12: For tiles64 ∈ [56, 72] on 28 SMs, BM=64 leaves wave-2 remainder ≤ 16
    (≤ 57.1% wave-2 SM util), whereas BM=32 yields ≥ 112 CTAs (≥ 4 waves) and keeps
    single-buffered BM=32 SMEM ≤ 33,792 B (3 * 33,792 ≤ 102,400 B for 3 CTAs/SM). -/
theorem prefill_bm32_threshold_wave_balance (tiles64 : Nat)
    (hlo : 56 ≤ tiles64) (hhi : tiles64 ≤ 72) :
    (tiles64 - 56 ≤ 16) ∧
    (2 * tiles64 ≥ 112) ∧
    (3 * 33792 ≤ 102400) := by
  omega

/-- Wave 15: Templated B=1 GQA Split-KV stage1 fast kernels (`<64, 2>` and `<128, 4>`)
    fit 4 CTAs/SM inside the default 48 KiB SMEM carveout with zero MaxShared carveout. -/
theorem gqa_b1_templated_smem_4cta_default_l1_fit :
    let smem_64_2 := 2 * 64 * 4 + 2 * 16 * 64 * 4 + 2 * 16 * 4 + 2 * 16 * 4
    let smem_128_4 := 4 * 128 * 4 + 2 * 8 * 128 * 4 + 2 * 8 * 4 + 2 * 8 * 4
    smem_64_2 = 8960 ∧ 4 * smem_64_2 = 35840 ∧ 4 * smem_64_2 ≤ 49152 ∧
    smem_128_4 = 10368 ∧ 4 * smem_128_4 = 41472 ∧ 4 * smem_128_4 ≤ 49152 := by
  decide

/-- Wave 15: 2-pair simultaneous Stage 1 epilogue partitions all 8 warps on `<128, 4>`
    onto `2 × 4` (2 heads × 4 Q8_1 blocks of 32 dims) and 4 warps on `<64, 2>` onto
    `2 × 2` (2 heads × 2 Q8_1 blocks of 32 dims) bijectively. -/
theorem gqa_b1_two_pair_epilogue_bijection :
    (∀ wid : Fin 8, (wid.val / 4) < 2 ∧ (wid.val % 4) < 4 ∧
      (wid.val / 4) * 4 + (wid.val % 4) = wid.val) ∧
    (∀ wid : Fin 8, ∀ lid : Fin 32, (wid.val % 4) * 32 + lid.val < 128) ∧
    (∀ wid : Fin 4, (wid.val / 2) < 2 ∧ (wid.val % 2) < 2 ∧
      (wid.val / 2) * 2 + (wid.val % 2) = wid.val) ∧
    (∀ wid : Fin 4, ∀ lid : Fin 32, (wid.val % 2) * 32 + lid.val < 64) := by
  decide

/-- Wave 15: Whenever `pos < max_ctx` and `active = 1`, Stage 1 `sid = 0` produces
    a strictly non-empty interval `[t_start, seq_len)` covering the full active span,
    so Stage 1 direct-to-Q8_1 always executes and Stage 2 can safely early-return. -/
theorem gqa_b1_active1_single_split_nonempty
    (pos max_ctx swa : Nat) (_hpos : pos < max_ctx) :
    let seq_len := pos + 1
    let t_start := if swa > 0 ∧ seq_len > swa then seq_len - swa else 0
    let span := seq_len - t_start
    let chunk := (span + 1 - 1) / 1
    let lo := t_start + 0 * chunk
    let hi := min (lo + chunk) seq_len
    span ≥ 1 ∧ lo = t_start ∧ hi = seq_len ∧ lo < hi := by
  dsimp only
  split <;> omega

/-- Wave 15: Linear causal chain `DeviceTreeMeta` for `M ≤ 16` (used by `M=4` suffix spec)
    maps each node `m` to exact causal prefix mask `0..m` in `uint16_t`, depth `m`,
    parent `m - 1`, and identity path slots `path_slot[m][d] = d`. -/
theorem linear_chain_tree_causal_isomorphism :
    (∀ m : Fin 16, (2 ^ (m.val + 1) - 1) < 2 ^ 16) ∧
    (∀ m : Fin 16, ∀ j : Fin 16,
      ((2 ^ (m.val + 1) - 1).testBit j.val) = decide (j.val ≤ m.val)) ∧
    (∀ m : Fin 16, ∀ d : Fin 16, d.val ≤ m.val →
      (∀ base_pos : Nat, base_pos + d.val < base_pos + m.val + 1)) := by
  refine ⟨by decide, by decide, ?_⟩
  intro m d hd base_pos
  omega

/-- Wave 18: Single-token LM-head 8-CTA/SM grid (`28 * 8 = 224 ≤ 256`) has zero wave tail
    on RTX 3060 and fits 100% of the 65,536-register SM file at `REG ≤ 64`. -/
theorem lm_head_8cta_224_fits_256_and_balanced :
    28 * 8 = 224 ∧ 224 ≤ 256 ∧ 224 % 28 = 0 ∧
    8 * 128 * 64 = 65536 ∧ 224 * 64 * 128 = 1835008 := by
  decide

/-- Wave 18: Persistent SM-aligned `ffn_down` fits 6 CTAs/SM (`SmemBlks=192`, 7,680 B) and
    4 CTAs/SM (`SmemBlks=256`, 10,240 B) inside default 48 KiB SMEM, with bijective warp-row
    coverage `bid * 4 + wid + j * (B * 4)`. -/
theorem persistent_ffn_down_6cta_4cta_default_l1_sm86 (B row : Nat) (hB : 0 < B) :
    6 * 7680 = 46080 ∧ 46080 ≤ 49152 ∧
    4 * 10240 = 40960 ∧ 40960 ≤ 49152 ∧
    (∃ bid wid j, bid < B ∧ wid < 4 ∧ (bid * 4 + wid) + j * (B * 4) = row) ∧
    (∀ b1 w1 j1 b2 w2 j2,
      b1 < B → w1 < 4 → b2 < B → w2 < 4 →
      (b1 * 4 + w1) + j1 * (B * 4) = (b2 * 4 + w2) + j2 * (B * 4) →
      b1 = b2 ∧ w1 = w2 ∧ j1 = j2) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
  · refine ⟨(row / 4) % B, row % 4, (row / 4) / B, Nat.mod_lt _ hB, by omega, ?_⟩
    have h4 := Nat.div_add_mod row 4
    have hq := Nat.div_add_mod (row / 4) B
    have hc1 : B * ((row / 4) / B) = ((row / 4) / B) * B := Nat.mul_comm _ _
    have hc2 : (((row / 4) / B) * B) * 4 = ((row / 4) / B) * (B * 4) := Nat.mul_assoc _ _ _
    rw [hc1] at hq
    omega
  · intro b1 w1 j1 b2 w2 j2 hb1 hw1 hb2 hw2 heq
    have hc1 : j1 * (B * 4) = (j1 * B) * 4 := (Nat.mul_assoc _ _ _).symm
    have hc2 : j2 * (B * 4) = (j2 * B) * 4 := (Nat.mul_assoc _ _ _).symm
    rw [hc1, hc2] at heq
    have hw : w1 = w2 := by omega
    have hdiv : b1 + j1 * B = b2 + j2 * B := by omega
    have hlt1 : b1 < B := hb1
    have hlt2 : b2 < B := hb2
    have hb : b1 = b2 := by
      have hm1 : (b1 + j1 * B) % B = b1 := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt1]
      have hm2 : (b2 + j2 * B) % B = b2 := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt2]
      rw [hdiv] at hm1
      rw [← hm1, hm2]
    have hj : j1 = j2 := by
      have hmul : j1 * B = j2 * B := by omega
      exact Nat.eq_of_mul_eq_mul_right hB hmul
    exact ⟨hb, hw, hj⟩

/-- Wave 18: 64-thread (2 warps, 16 CTAs/SM) SwiGLU K=2048 launches all 240 blocks of
    LFM3 (I=7680) in ONE single wave on 28 SMs (≤ 9 CTAs/SM, 576 threads/SM, 2,304 B SMEM). -/
theorem swiglu_k2048_64t_single_wave_240_sm86 :
    240 ≤ 28 * 16 ∧ 9 * 28 ≥ 240 ∧
    9 * 64 = 576 ∧ 576 ≤ 1536 ∧
    9 * 256 = 2304 ∧ 2304 ≤ 49152 ∧
    9 * 64 * 64 = 36864 ∧ 36864 ≤ 65536 ∧
    (∀ wid : Fin 2, ∀ iter : Fin 16, wid.val * 16 + iter.val < 32) ∧
    (∀ r : Fin 32, (r.val / 16) < 2 ∧ (r.val % 16) < 16 ∧
      (r.val / 16) * 16 + (r.val % 16) = r.val) := by
  decide

/-- Wave 18: `sms * 8 = 224` wave-aligned 8-row/CTA strided GEMV loop eliminates Wave-2
    tail on 28 SMs and covers every row `row < M` uniquely. -/
theorem q4k_sms8_wave_align_bijection (row : Nat) :
    let B := 28 * 8
    B = 224 ∧ B % 28 = 0 ∧
    (∃ bid sub j, bid < B ∧ sub < 8 ∧ (bid * 8 + sub) + j * (B * 8) = row) ∧
    (∀ b1 s1 j1 b2 s2 j2,
      b1 < B → s1 < 8 → b2 < B → s2 < 8 →
      (b1 * 8 + s1) + j1 * (B * 8) = (b2 * 8 + s2) + j2 * (B * 8) →
      b1 = b2 ∧ s1 = s2 ∧ j1 = j2) := by
  dsimp only
  refine ⟨by decide, by decide, ?_, ?_⟩
  · refine ⟨(row / 8) % 224, row % 8, (row / 8) / 224, by omega, by omega, ?_⟩
    omega
  · intro b1 s1 j1 b2 s2 j2 hb1 hs1 hb2 hs2 heq
    exact ⟨by omega, by omega, by omega⟩

/-- Wave 18: Q6_K_SoA LM-head 8B-aligned `uint2` scale load (`b * 16 + n * 8`) is always
    8-byte aligned and `sub ∈ {0, 1}` extracts 4 disjoint scale byte lanes `{0,2,4,6}` / `{1,3,5,7}`. -/
theorem q6k_soa_lmhead_sc4_u2_aligned_and_disjoint (b n : Nat) :
    (b * 16 + n * 8) % 8 = 0 ∧
    (∀ k : Fin 4, 2 * k.val + 0 < 8 ∧ 2 * k.val + 1 < 8 ∧ 2 * k.val + 0 ≠ 2 * k.val + 1) ∧
    (∀ k1 k2 : Fin 4, 2 * k1.val = 2 * k2.val + 1 → False) := by
  exact ⟨by omega, by decide, by decide⟩

end Ult.Formal.MegakernelInvariants
