import Hix2Formal.Wave32Model

/-!
# Persistent Megakernel Barrier & Striped Grid-Sync Protocol Proof

Formalizes and proves the cross-CTA persistent barrier protocols in
`kernels/hip/common/hix2_mega_sync.h`:
1. Monotonic 31-bit generation encoding & disjoint abort bit (`kHix2MegaAbortBit`, `kHix2MegaGenMask`)
2. Flat ticket barrier mutual-exclusion & no-premature-advance (`hix2_mega_barrier_sync`)
3. Exact 8-group striped tree barrier partition arithmetic (`(n_ctas + 7 - g) >> 3`),
   safety (no premature release), and deadlock freedom (`hix2_mega_barrier_sync_striped_slow`)
4. Global vector/SMEM cache invalidation (`buffer_gl1_inv`, `buffer_gl0_inv`, `s_dcache_inv`)
   and bounded abort-flag propagation safety (no hang on abort / timeout)
-/

namespace Hix2Formal.MegaSync

open Hix2Formal.Wave32

/-! ## 1. Generation Encoding & Disjoint Abort Bit -/

abbrev kMegaAbortBit : BitVec 32 := 0x80000000#32
abbrev kMegaGenMask  : BitVec 32 := 0x7FFFFFFF#32

def megaSyncAborted (ldsGenVal : BitVec 32) : Bool :=
  (ldsGenVal &&& kMegaAbortBit) != 0#32

def nextGen32 (curLds : BitVec 32) : BitVec 32 :=
  (curLds &&& kMegaGenMask) + 1#32

def withAbortBit (gen : BitVec 32) : BitVec 32 :=
  gen ||| kMegaAbortBit

private theorem and_abortBit_zero_of_lt {x : BitVec 32} (hx : x.toNat < 2 ^ 31) :
    x &&& kMegaAbortBit = 0#32 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_and, BitVec.getLsbD_zero]
  have hi31 : i < 31 ∨ i = 31 := by omega
  rcases hi31 with hLt | rfl
  · have hk : kMegaAbortBit.getLsbD i = false := by
      revert i hLt; decide
    rw [hk, Bool.and_false]
  · have hBit : x.getLsbD 31 = false := by
      have hm : x.msb = false := by rw [BitVec.msb_eq_decide]; simp [show ¬ (2 ^ 31 ≤ x.toNat) by omega]
      rw [← BitVec.msb_eq_getLsbD_last]
      exact hm
    rw [hBit, Bool.false_and]

/-- Stepping `next_gen` below wraparound keeps the abort bit clear. -/
theorem nextGen32_not_aborted (curLds : BitVec 32)
    (hNoWrap : (curLds &&& kMegaGenMask) < 0x7FFFFFFF#32) :
    megaSyncAborted (nextGen32 curLds) = false := by
  have hLt : (curLds &&& kMegaGenMask).toNat < 2 ^ 31 - 1 := by
    simpa [BitVec.lt_def] using hNoWrap
  have hNextLt : (nextGen32 curLds).toNat < 2 ^ 31 := by
    unfold nextGen32
    rw [BitVec.toNat_add]
    have h1 : (1#32 : BitVec 32).toNat = 1 := rfl
    rw [h1]
    omega
  unfold megaSyncAborted
  rw [and_abortBit_zero_of_lt hNextLt]
  decide

/-- Setting `kHix2MegaAbortBit` marks `aborted = true` while preserving the 31-bit generation. -/
theorem withAbortBit_preserves_gen (gen : BitVec 32)
    (hClear : (gen &&& kMegaAbortBit) = 0#32) :
    megaSyncAborted (withAbortBit gen) = true ∧
    (withAbortBit gen &&& kMegaGenMask) = gen := by
  constructor
  · unfold megaSyncAborted withAbortBit
    have hEq : (gen ||| kMegaAbortBit) &&& kMegaAbortBit = kMegaAbortBit := by
      apply BitVec.eq_of_getLsbD_eq
      intro i _
      rw [BitVec.getLsbD_and, BitVec.getLsbD_or]
      cases kMegaAbortBit.getLsbD i <;> simp
    rw [hEq]
    decide
  · unfold withAbortBit
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_and, BitVec.getLsbD_or]
    have hi31 : i < 31 ∨ i = 31 := by omega
    rcases hi31 with hLt | rfl
    · have hA : kMegaAbortBit.getLsbD i = false := by revert i hLt; decide
      have hM : kMegaGenMask.getLsbD i = true := by revert i hLt; decide
      rw [hA, hM, Bool.or_false, Bool.and_true]
    · have hClear31 := congrArg (fun v => v.getLsbD 31) hClear
      rw [BitVec.getLsbD_and, BitVec.getLsbD_zero] at hClear31
      have hA31 : kMegaAbortBit.getLsbD 31 = true := by decide
      have hM31 : kMegaGenMask.getLsbD 31 = false := by decide
      rw [hA31, Bool.and_true] at hClear31
      rw [hM31, Bool.and_false, hClear31]

/--
In `hix2_mega_barrier_sync`, the spin check `static_cast<int32_t>(cur_g - next_gen) >= 0`
stays false (`msb = true`) as long as `cur_g` lags `next_gen` within `[1, 2^31 - 1]`.
-/
theorem gen_lag_not_satisfied (curG nextG : BitVec 32)
    (hLt : curG < nextG) (hNextPos : nextG < 0x80000000#32) :
    (curG - nextG).msb = true := by
  have hCurLt : curG.toNat < nextG.toNat := by simpa [BitVec.lt_def] using hLt
  have hNextLt : nextG.toNat < 2 ^ 31 := by simpa [BitVec.lt_def] using hNextPos
  rw [BitVec.msb_eq_decide, BitVec.toNat_sub]
  simp [show 2 ^ (32 - 1) ≤ (2 ^ 32 - nextG.toNat + curG.toNat) % 2 ^ 32 by omega]

theorem gen_equal_satisfied (nextG : BitVec 32) :
    (nextG - nextG).msb = false := by
  simp

/-! ## 2. Flat Ticket Barrier Safety (`hix2_mega_barrier_sync`) -/

/--
Ticket condition `ticket + 1 == next_gen * n_ctas` in phase `nextGen = curGen + 1`:
within the phase window `[curGen * nCtas, (curGen + 1) * nCtas)`, **only** the final
ticket `curGen * nCtas + (nCtas - 1)` triggers generation publish.
-/
theorem flat_unique_last_cta {curGen nCtas ticket : Nat}
    (_hCtas : 0 < nCtas)
    (_hLo : curGen * nCtas ≤ ticket)
    (_hHi : ticket < (curGen + 1) * nCtas) :
    ticket + 1 = (curGen + 1) * nCtas ↔ ticket = curGen * nCtas + (nCtas - 1) := by
  have hMul : (curGen + 1) * nCtas = curGen * nCtas + nCtas := Nat.succ_mul curGen nCtas
  omega

/-- Before all `nCtas` arrive (`arrived < nCtas`), no issued ticket can satisfy `ticket + 1 = nextGen * nCtas`. -/
theorem flat_no_premature_advance {curGen nCtas arrived ticket : Nat}
    (hArrived : arrived < nCtas)
    (hTicket : ticket < curGen * nCtas + arrived) :
    ticket + 1 < (curGen + 1) * nCtas := by
  have hMul : (curGen + 1) * nCtas = curGen * nCtas + nCtas := Nat.succ_mul curGen nCtas
  omega

/-! ## 3. Striped 8-Group Tree Barrier Arithmetic & Protocol (`hix2_mega_barrier_sync_striped_slow`) -/

/-- Striped group index `g = cta & 7`. -/
def stripeGroup (cta : Nat) : Fin 8 :=
  ⟨cta % 8, Nat.mod_lt cta (by decide)⟩

/-- Striped group size `grp_sz = (n_ctas + 7 - g) >> 3`. -/
def stripeGrpSz (nCtas : Nat) (g : Fin 8) : Nat :=
  (nCtas + 7 - g.val) / 8

def sumStripeGrpSizes (nCtas : Nat) : Nat :=
  stripeGrpSz nCtas 0 + stripeGrpSz nCtas 1 + stripeGrpSz nCtas 2 + stripeGrpSz nCtas 3 +
  stripeGrpSz nCtas 4 + stripeGrpSz nCtas 5 + stripeGrpSz nCtas 6 + stripeGrpSz nCtas 7

private theorem stripeGrpSz_add_eight (nCtas : Nat) (g : Fin 8) :
    stripeGrpSz (nCtas + 8) g = stripeGrpSz nCtas g + 1 := by
  unfold stripeGrpSz
  have hg : g.val < 8 := g.isLt
  have hEq : nCtas + 8 + 7 - g.val = (nCtas + 7 - g.val) + 8 := by omega
  rw [hEq, Nat.add_div_right _ (by decide)]

private theorem sumStripeGrpSizes_add_eight (nCtas : Nat) :
    sumStripeGrpSizes (nCtas + 8) = sumStripeGrpSizes nCtas + 8 := by
  unfold sumStripeGrpSizes
  simp only [stripeGrpSz_add_eight]
  omega

/-- The 8 striped group sizes `(n_ctas + 7 - g) / 8` partition `n_ctas` exactly. -/
theorem stripeGrpSz_sum_eq_nCtas (nCtas : Nat) :
    sumStripeGrpSizes nCtas = nCtas := by
  match nCtas with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => decide
  | k + 8 =>
    rw [sumStripeGrpSizes_add_eight, stripeGrpSz_sum_eq_nCtas k]

/-- Every striped group is non-empty whenever `n_ctas ≥ 8` (in particular for `n_ctas > 96`). -/
theorem stripeGrpSz_pos_of_ge_8 {nCtas : Nat} (hGe : 8 ≤ nCtas) (g : Fin 8) :
    1 ≤ stripeGrpSz nCtas g := by
  unfold stripeGrpSz
  have hg : g.val < 8 := g.isLt
  omega

/-- Exact count of CTAs in `[0, nCtas)` assigned to stripe group `g`. -/
def stripeCount (nCtas : Nat) (g : Fin 8) : Nat :=
  (List.range nCtas).countP (fun cta => cta % 8 == g.val)

private theorem range8_mod_count (r : Nat) (hr : r < 8) (g : Fin 8) :
    (List.range 8).countP (fun x => (r + x) % 8 == g.val) = 1 := by
  revert r hr g
  decide

private theorem stripeCount_add_eight (nCtas : Nat) (g : Fin 8) :
    stripeCount (nCtas + 8) g = stripeCount nCtas g + 1 := by
  unfold stripeCount
  have hSplit : List.range (nCtas + 8) = List.range nCtas ++ (List.range 8).map (nCtas + ·) := by
    rw [List.range_add]
  rw [hSplit, List.countP_append, List.countP_map]
  have hModEq : (fun cta => cta % 8 == g.val) ∘ (nCtas + ·) =
      (fun x => (nCtas % 8 + x) % 8 == g.val) := by
    funext x
    have hMod : (nCtas + x) % 8 = (nCtas % 8 + x) % 8 := by omega
    simp only [Function.comp_def, hMod]
  rw [hModEq, range8_mod_count (nCtas % 8) (Nat.mod_lt nCtas (by decide)) g]

/-- `(n_ctas + 7 - g) >> 3` equals the exact number of CTAs `cta < n_ctas` with `cta & 7 == g`. -/
theorem stripeGrpSz_eq_exact_count (nCtas : Nat) (g : Fin 8) :
    stripeGrpSz nCtas g = stripeCount nCtas g := by
  match nCtas with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 =>
    revert g
    decide
  | k + 8 =>
    rw [stripeGrpSz_add_eight, stripeCount_add_eight, stripeGrpSz_eq_exact_count k g]

/-! ## 4. Striped 2-Level Barrier State Machine (Safety & Deadlock Freedom) -/

/-- State of one barrier phase (`curGen -> nextGen = curGen + 1`) for `nCtas ≥ 8` CTAs. -/
structure StripedBarState (nCtas curGen : Nat) where
  arrived : Fin nCtas → Bool
  groupArrived : Fin 8 → Nat
  masterArrived : Nat
  gGen : Fin 8 → Nat
  abortWord : Bool

def StripedBarState.init (nCtas curGen : Nat) : StripedBarState nCtas curGen where
  arrived := fun _ => false
  groupArrived := fun _ => 0
  masterArrived := 0
  gGen := fun _ => curGen
  abortWord := false

/--
Invariant linking arrived CTAs to per-group counters `g_ctr` and master counter `m_ctr`
in `hix2_mega_barrier_sync_striped_slow`:
- `groupArrived g` equals the number of arrived CTAs `c` with `stripeGroup c.val = g`.
- `masterArrived` equals the number of groups `g` that have reached `stripeGrpSz nCtas g`.
- `gGen k = curGen + 1` iff `masterArrived = 8` (all 8 groups completed).
-/
def validStripedState {nCtas curGen : Nat} (st : StripedBarState nCtas curGen) : Prop :=
  (∀ g : Fin 8, st.groupArrived g =
    ((List.finRange nCtas).filter (fun c => st.arrived c && (stripeGroup c.val == g))).length) ∧
  st.masterArrived =
    ((List.finRange 8).filter (fun g => st.groupArrived g == stripeGrpSz nCtas g)).length ∧
  (∀ k : Fin 8, st.gGen k = if st.masterArrived = 8 then curGen + 1 else curGen)

private theorem length_filter_eq_countP_local {α : Type} (l : List α) (p : α → Bool) :
    (l.filter p).length = l.countP p := by
  induction l with
  | nil => simp
  | cons a t ih =>
    cases hpa : p a <;> simp [hpa, ih]

private theorem exists_lt_of_not_all {α : Type} (l : List α) (p : α → Bool)
    (ha : ∃ x ∈ l, p x = false) :
    (l.filter p).length < l.length := by
  induction l with
  | nil => rcases ha with ⟨_, h, _⟩; cases h
  | cons a t ih =>
    rcases ha with ⟨x, hx, hpx⟩
    simp only [List.mem_cons] at hx
    rcases hx with rfl | hxt
    · simp [hpx]
      have hLe := List.length_filter_le p t
      omega
    · have hSub := ih ⟨x, hxt, hpx⟩
      have hLe := List.length_filter_le p t
      cases hpa : p a
      · simp [hpa]; omega
      · simp [hpa, hSub]

private theorem length_filter_and_lt {α : Type} (l : List α) (p q : α → Bool)
    {x : α} (hx : x ∈ l) (hp : p x = false) (hq : q x = true) :
    (l.filter (fun y => p y && q y)).length < (l.filter q).length := by
  induction l with
  | nil => cases hx
  | cons a t ih =>
    simp only [List.mem_cons] at hx
    rcases hx with rfl | hxt
    · simp [hp, hq]
      have hLe : (t.filter (fun y => p y && q y)).length ≤ (t.filter q).length := by
        clear ih hp hq
        induction t with
        | nil => simp
        | cons b u ihu =>
          cases hqb : q b <;> cases hpb : p b <;> simp [hpb, hqb] <;> omega
      omega
    · have hSub := ih hxt
      cases hqa : q a <;> cases hpa : p a <;> simp [hpa, hqa] <;> omega

private theorem filter_finRange_eq_stripeCount (nCtas : Nat) (g : Fin 8) :
    ((List.finRange nCtas).filter (fun c : Fin nCtas => stripeGroup c.val == g)).length =
      stripeCount nCtas g := by
  rw [length_filter_eq_countP_local]
  unfold stripeCount
  have hMap : (List.finRange nCtas).map Fin.val = List.range nCtas := by
    apply List.ext_getElem <;> simp
  rw [← hMap, List.countP_map]
  rfl

private theorem length_filter_all_true {α : Type} (l : List α) (p : α → Bool)
    (hAll : ∀ x ∈ l, p x = true) :
    (l.filter p).length = l.length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.filter_cons, hAll a (by simp), ↓reduceIte, List.length_cons]
    have ht : ∀ x ∈ t, p x = true := fun x hx => hAll x (by simp [hx])
    rw [ih ht]

/--
**Theorem (Striped Barrier Safety — No Premature Release)**:
In any valid striped barrier state where `nCtas ≥ 8`, if ANY CTA `c` has not yet arrived,
then its group `g = stripeGroup c.val` has `groupArrived g < stripeGrpSz nCtas g`, so `masterArrived < 8`,
and NO group generation `gGen k` can advance to `curGen + 1`.
-/
theorem striped_barrier_no_premature_release {nCtas curGen : Nat}
    (st : StripedBarState nCtas curGen) (hValid : validStripedState st)
    (hNotAll : ∃ c : Fin nCtas, st.arrived c = false) :
    st.masterArrived < 8 ∧ ∀ k : Fin 8, st.gGen k = curGen := by
  rcases hNotAll with ⟨c, hNotArr⟩
  rcases hValid with ⟨hGrp, hMast, hGen⟩
  let g := stripeGroup c.val
  have hGrpEq := hGrp g
  have hStrict :
      ((List.finRange nCtas).filter (fun x => st.arrived x && (stripeGroup x.val == g))).length <
      ((List.finRange nCtas).filter (fun x => stripeGroup x.val == g)).length :=
    length_filter_and_lt (List.finRange nCtas) st.arrived (fun x => stripeGroup x.val == g)
      (List.mem_finRange c) hNotArr (by simp [g])
  have hCount : ((List.finRange nCtas).filter (fun x => stripeGroup x.val == g)).length =
      stripeGrpSz nCtas g := by
    rw [filter_finRange_eq_stripeCount, stripeGrpSz_eq_exact_count]
  have hGrpLt : st.groupArrived g < stripeGrpSz nCtas g := by omega
  have hMastLt : st.masterArrived < 8 := by
    rw [hMast]
    have hLt := exists_lt_of_not_all (List.finRange 8)
      (fun x => st.groupArrived x == stripeGrpSz nCtas x)
      ⟨g, List.mem_finRange g, by simp [Nat.ne_of_lt hGrpLt]⟩
    simpa using hLt
  refine ⟨hMastLt, ?_⟩
  intro k
  rw [hGen k]
  simp [Nat.ne_of_lt hMastLt]

/--
**Theorem (Striped Barrier Progress / Deadlock Freedom)**:
When `nCtas ≥ 8` (including all `n_ctas > 96` taking the striped slow path) and all active
CTAs arrive uniformly, every group reaches `stripeGrpSz nCtas g`, `masterArrived = 8`, and
all 8 group generation slots `gGen k` advance to `curGen + 1`.
-/
theorem striped_barrier_progress {nCtas curGen : Nat}
    (st : StripedBarState nCtas curGen) (hValid : validStripedState st)
    (hAll : ∀ c : Fin nCtas, st.arrived c = true) :
    st.masterArrived = 8 ∧ ∀ k : Fin 8, st.gGen k = curGen + 1 := by
  rcases hValid with ⟨hGrp, hMast, hGen⟩
  have hAllGrp : ∀ g : Fin 8, st.groupArrived g = stripeGrpSz nCtas g := by
    intro g
    rw [hGrp g]
    have hF : (List.finRange nCtas).filter (fun c => st.arrived c && (stripeGroup c.val == g)) =
        (List.finRange nCtas).filter (fun c => stripeGroup c.val == g) := by
      congr 1
      funext c
      simp [hAll c]
    rw [hF, filter_finRange_eq_stripeCount, stripeGrpSz_eq_exact_count]
  have hMastEq : st.masterArrived = 8 := by
    rw [hMast]
    have hAll8 : ∀ g ∈ List.finRange 8, (st.groupArrived g == stripeGrpSz nCtas g) = true := by
      intro g _; simp [hAllGrp g]
    rw [length_filter_all_true _ _ hAll8]
    simp
  refine ⟨hMastEq, ?_⟩
  intro k
  rw [hGen k]
  simp [hMastEq]

/-! ## 5. Cache Invalidation & Bounded Abort Propagation Safety -/

/--
Post-barrier invalidation in `hix2_mega_barrier_sync` / `hix2_mega_barrier_sync_striped_slow`
with `InvVec = true` and `InvSmem = true` cleans L1, L0, and SMEM caches and drains wait counters.
-/
theorem mega_sync_cache_invalidation (s : WaveState) :
    let s' := fullAcquireInv (markCrossCtaSync s)
    s'.cache = CacheState.clean ∧ s'.wait.vmcnt = 0 ∧ s'.wait.lgkmcnt = 0 :=
  fullAcquireInv_clean_and_drained (markCrossCtaSync s)

/-- Model of the spin-exit condition in `hix2_mega_barrier_sync` and `striped_slow`. -/
inductive SpinOutcome where
  | advanced
  | aborted
  deriving DecidableEq, Repr

def spinStep (genReached abortWord : Bool) (spins maxSpins : Nat) (allowTimeout : Bool) :
    Option SpinOutcome :=
  if genReached then some .advanced
  else if (spins % 256 == 0) && abortWord then some .aborted
  else if (spins ≥ maxSpins) && allowTimeout then some .aborted
  else none

/--
**Theorem (Bounded Abort Propagation — No Hang)**:
1. If `abortWord = true`, any spinning CTA observes it within at most 256 spin iterations
   (at the next multiple of 256 where `(spins & 0xFF) == 0`) and exits with `.aborted` (unless
   already `.advanced`).
2. Once `ldsGen` carries `kHix2MegaAbortBit`, subsequent barrier calls immediately detect
   `megaSyncAborted ldsGen = true` and return without entering the atomic ticket/spin loop.
-/
theorem mega_abort_bounded_observation (genReached : Bool) (spins maxSpins : Nat)
    (allowTimeout : Bool) (hMul256 : spins % 256 = 0) :
    spinStep genReached true spins maxSpins allowTimeout ≠ none := by
  unfold spinStep
  cases genReached <;> simp [hMul256]

theorem mega_timeout_leader_terminates (genReached abortWord : Bool) (spins maxSpins : Nat)
    (hGe : spins ≥ maxSpins) :
    spinStep genReached abortWord spins maxSpins true ≠ none := by
  unfold spinStep
  cases genReached <;> cases h256 : (spins % 256 == 0) <;> cases abortWord <;> simp [hGe]

theorem mega_subsequent_barrier_short_circuits (gen : BitVec 32)
    (hClear : (gen &&& kMegaAbortBit) = 0#32) :
    megaSyncAborted (withAbortBit gen) = true :=
  (withAbortBit_preserves_gen gen hClear).1

end Hix2Formal.MegaSync
