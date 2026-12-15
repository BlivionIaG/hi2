import Hix2Formal.Wave32Model

/-!
# P2P Push-Only Double-Buffered Ring Protocol Proof

Formalizes and proves the cross-GPU / cross-CTA protocols in
`kernels/hip/common/hix2_p2p_common.h` and `kernels/hip/common/p2p_allreduce.hip`:
1. 32-bit wraparound sequence ordering `hix2_p2p_before` (`int32_t(flag - seq) < 0`)
2. Double-buffered push-only ring slot non-aliasing (`slot = seq & 1`) and
   staging-buffer address injectivity across `(slot, rank, elem)`
3. Peer-first / self-last announcement ordering (`hix2_p2p_announce`) + `vscnt(0)` drain
4. Full multi-rank protocol state-machine invariant: no overwrite of an unread slot,
   reader `gl0`/`gl1` cache-invalidation visibility, and abort safety without stale reads
-/

namespace Hix2Formal.P2pRing

open Hix2Formal.Wave32

/-! ## 1. 32-bit Wraparound Sequence Ordering (`hix2_p2p_before`) -/

/-- Models `hix2_p2p_before(flag, seq) := static_cast<int32_t>(flag - seq) < 0`. -/
def p2pBefore (flag seq : BitVec 32) : Bool :=
  (flag - seq).msb

theorem p2pBefore_self (seq : BitVec 32) : p2pBefore seq seq = false := by
  simp [p2pBefore]

/--
For any forward step `0 < d < 2^31`, `seq` is strictly before `seq + d` in signed 32-bit
modular comparison, and `seq + d` is not before `seq`.
-/
theorem p2pBefore_forward_step (seq d : BitVec 32)
    (hPos : 0#32 < d) (hHalf : d < 0x80000000#32) :
    p2pBefore seq (seq + d) = true ∧ p2pBefore (seq + d) seq = false := by
  have hdPos : 0 < d.toNat := by simpa [BitVec.lt_def] using hPos
  have hdHalf : d.toNat < 2 ^ 31 := by simpa [BitVec.lt_def] using hHalf
  have hsLt : seq.toNat < 2 ^ 32 := seq.isLt
  unfold p2pBefore
  rw [BitVec.msb_eq_decide, BitVec.msb_eq_decide,
      BitVec.toNat_sub, BitVec.toNat_sub, BitVec.toNat_add]
  have h1 : 2 ^ (32 - 1) ≤ (2 ^ 32 - (seq.toNat + d.toNat) % 2 ^ 32 + seq.toNat) % 2 ^ 32 := by
    omega
  have h2 : ¬ (2 ^ (32 - 1) ≤ (2 ^ 32 - seq.toNat + (seq.toNat + d.toNat) % 2 ^ 32) % 2 ^ 32) := by
    omega
  simp [h1]
  omega

theorem p2pBefore_succ (seq : BitVec 32) : p2pBefore seq (seq + 1#32) = true :=
  (p2pBefore_forward_step seq 1#32 (by decide) (by decide)).1

theorem not_p2pBefore_succ_rev (seq : BitVec 32) : p2pBefore (seq + 1#32) seq = false :=
  (p2pBefore_forward_step seq 1#32 (by decide) (by decide)).2

/-- Wraparound check at `0xFFFFFFFF -> 0x00000000`. -/
theorem p2pBefore_wraparound :
    p2pBefore 0xFFFFFFFF#32 0x00000000#32 = true ∧
    p2pBefore 0x00000000#32 0xFFFFFFFF#32 = false := by
  decide

/-! ## 2. Double-Buffered Staging Slot Non-Aliasing (`slot = seq & 1`) -/

/-- Ring buffer parity slot `slot = seq & 1`. -/
def slotIndex (seq : Nat) : Nat := seq % 2

theorem slotIndex_lt_two (seq : Nat) : slotIndex seq < 2 := by
  unfold slotIndex
  omega

theorem slotIndex_succ_ne (seq : Nat) : slotIndex (seq + 1) ≠ slotIndex seq := by
  unfold slotIndex
  omega

theorem slotIndex_add_two (seq : Nat) : slotIndex (seq + 2) = slotIndex seq := by
  unfold slotIndex
  omega

/--
Linear staging offset in elements from `hix2_p2p_common.h`:
`dst_off = (slot * world + rank) * maxElems + elem`.
-/
def stageAddr (slot rank world maxElems elem : Nat) : Nat :=
  (slot * world + rank) * maxElems + elem

/-- Staging addresses are injective across distinct `(slot, rank, elem)` triples. -/
theorem stageAddr_disjoint
    {slot1 slot2 rank1 rank2 world maxElems elem1 elem2 : Nat}
    (hr1 : rank1 < world) (hr2 : rank2 < world)
    (he1 : elem1 < maxElems) (he2 : elem2 < maxElems)
    (hEq : stageAddr slot1 rank1 world maxElems elem1 =
           stageAddr slot2 rank2 world maxElems elem2) :
    slot1 = slot2 ∧ rank1 = rank2 ∧ elem1 = elem2 := by
  unfold stageAddr at hEq
  have hElem : elem1 = elem2 := by
    have hq1 := congrArg (· % maxElems) hEq
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt he1, Nat.mod_eq_of_lt he2] using hq1
  subst hElem
  have hMaxPos : 0 < maxElems := Nat.lt_of_le_of_lt (Nat.zero_le _) he1
  have hMul : slot1 * world + rank1 = slot2 * world + rank2 :=
    Nat.eq_of_mul_eq_mul_right hMaxPos (Nat.add_right_cancel hEq)
  have hRank : rank1 = rank2 := by
    have hr := congrArg (· % world) hMul
    simpa [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt hr1, Nat.mod_eq_of_lt hr2] using hr
  subst hRank
  have hWorldPos : 0 < world := Nat.lt_of_le_of_lt (Nat.zero_le _) hr1
  have hSlot : slot1 = slot2 :=
    Nat.eq_of_mul_eq_mul_right hWorldPos (Nat.add_right_cancel hMul)
  exact ⟨hSlot, rfl, rfl⟩

/-- Alternating `seq` parity prevents any producer push at `seq + 1` from aliasing slot `seq`. -/
theorem stageAddr_alternating_seq_disjoint
    {seq rank1 rank2 world maxElems elem1 elem2 : Nat}
    (hr1 : rank1 < world) (hr2 : rank2 < world)
    (he1 : elem1 < maxElems) (he2 : elem2 < maxElems) :
    stageAddr (slotIndex (seq + 1)) rank1 world maxElems elem1 ≠
    stageAddr (slotIndex seq) rank2 world maxElems elem2 := by
  intro hEq
  have hDisj := stageAddr_disjoint hr1 hr2 he1 he2 hEq
  exact slotIndex_succ_ne seq hDisj.1

/-! ## 3. Peer-First / Self-Last Announce Ordering (`hix2_p2p_announce`) -/

/--
Order of target ranks written by `hix2_p2p_announce`:
`for (k = 1; k <= world; ++k) j = (rank + k) % world`.
-/
def announceTarget (rank world k : Nat) : Nat :=
  (rank + k) % world

def announceOrder (rank world : Nat) : List Nat :=
  (List.range world).map (fun i => announceTarget rank world (i + 1))

theorem announceTarget_last_is_self {rank world : Nat} (hRank : rank < world) :
    announceTarget rank world world = rank := by
  unfold announceTarget
  rw [Nat.add_mod, Nat.mod_self, Nat.add_zero, Nat.mod_mod, Nat.mod_eq_of_lt hRank]

theorem announceTarget_peer_ne_self {rank world k : Nat}
    (hRank : rank < world) (hkPos : 1 ≤ k) (hkLt : k < world) :
    announceTarget rank world k ≠ rank := by
  unfold announceTarget
  by_cases hSum : rank + k < world
  · rw [Nat.mod_eq_of_lt hSum]; omega
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]; omega

/--
Every peer `j ≠ rank` appears in `announceOrder` strictly before the final write to `rank` itself.
-/
theorem announceOrder_peers_before_self {rank world j : Nat}
    (_hWorld : 0 < world) (hRank : rank < world) (hj : j < world) (hNe : j ≠ rank) :
    ∃ k < world, 1 ≤ k ∧
      announceTarget rank world k = j ∧
      announceTarget rank world world = rank := by
  by_cases hGt : rank < j
  · refine ⟨j - rank, by omega, by omega, ?_, announceTarget_last_is_self hRank⟩
    unfold announceTarget
    have : rank + (j - rank) = j := by omega
    rw [this, Nat.mod_eq_of_lt hj]
  · refine ⟨world + j - rank, by omega, by omega, ?_, announceTarget_last_is_self hRank⟩
    unfold announceTarget
    have : rank + (world + j - rank) = j + world := by omega
    rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt hj]

/-! ## 4. Full Multi-Rank P2P Protocol State Machine -/

/-- Per-rank phase within a round `seq`:
`idle` -> `pushed` -> `drained` (`vscnt=0`) -> `announced` -> `waited` -> `reading` -> `idle`. -/
inductive RankPhase where
  | idle
  | pushed
  | drained
  | announced
  | waited
  | reading
  | aborted
  deriving DecidableEq, Repr

/-- Multi-GPU P2P ring protocol state parameterized by `world` ranks. -/
structure RingState (world : Nat) where
  phase : Fin world → RankPhase
  seq : Fin world → Nat
  vscntZero : Fin world → Bool
  /-- `peerFlags dst src`: sequence value visible on GPU `dst` from producer `src`. -/
  peerFlags : Fin world → Fin world → Nat
  /-- `stageSeq dst slot src`: sequence tag of payload in GPU `dst`'s slot `slot` from `src`. -/
  stageSeq : Fin world → Fin 2 → Fin world → Nat
  /-- `stageFlushed dst slot src`: `true` once `s_waitcnt_vscnt null, 0` completed after writing. -/
  stageFlushed : Fin world → Fin 2 → Fin world → Bool
  cachesClean : Fin world → Bool
  globalAbort : Bool

def RingState.init (world : Nat) : RingState world where
  phase := fun _ => .idle
  seq := fun _ => 0
  vscntZero := fun _ => true
  peerFlags := fun _ _ => 0
  stageSeq := fun _ _ _ => 0
  stageFlushed := fun _ _ _ => true
  cachesClean := fun _ => true
  globalAbort := false

def slotFin (s : Nat) : Fin 2 := ⟨s % 2, Nat.mod_lt s (by decide)⟩

theorem slotFin_succ_ne (s : Nat) : slotFin (s + 1) ≠ slotFin s := by
  intro h
  have hv : (slotFin (s + 1)).val = (slotFin s).val := congrArg Fin.val h
  simp [slotFin] at hv
  omega

/-- Valid atomic transitions of a single rank `r` in the P2P protocol. -/
inductive RingStep {world : Nat} (r : Fin world) : RingState world → RingState world → Prop where
  /-- Begin round `s + 1`: push payload into every peer's slot `(s + 1) % 2`. -/
  | push (st : RingState world) :
      st.phase r = .idle →
      st.globalAbort = false →
      RingStep r st
        { st with
          phase := fun x => if x = r then .pushed else st.phase x
          seq := fun x => if x = r then st.seq r + 1 else st.seq x
          vscntZero := fun x => if x = r then false else st.vscntZero x
          stageSeq := fun dst s src =>
            if dst ≠ r ∧ s = slotFin (st.seq r + 1) ∧ src = r then st.seq r + 1 else st.stageSeq dst s src
          stageFlushed := fun dst s src =>
            if dst ≠ r ∧ s = slotFin (st.seq r + 1) ∧ src = r then false else st.stageFlushed dst s src
          cachesClean := fun x => if x = r then false else st.cachesClean x }
  /-- Execute `s_waitcnt_vscnt null, 0` to flush all prior P2P vector stores. -/
  | drainVscnt (st : RingState world) :
      st.phase r = .pushed →
      RingStep r st
        { st with
          phase := fun x => if x = r then .drained else st.phase x
          vscntZero := fun x => if x = r then true else st.vscntZero x
          stageFlushed := fun dst s src =>
            if dst ≠ r ∧ s = slotFin (st.seq r) ∧ src = r then true else st.stageFlushed dst s src }
  /-- Execute `hix2_p2p_announce`: only allowed after `vscnt = 0`; writes peers first, self last. -/
  | announce (st : RingState world) :
      st.phase r = .drained →
      st.vscntZero r = true →
      RingStep r st
        { st with
          phase := fun x => if x = r then .announced else st.phase x
          peerFlags := fun dst src =>
            if src = r then st.seq r else st.peerFlags dst src }
  /-- Exit `hix2_p2p_wait_peers` once all peers `j ≠ r` have announced `seq >= st.seq r`. -/
  | waitPeers (st : RingState world) :
      st.phase r = .announced →
      (∀ j : Fin world, j ≠ r → st.peerFlags r j ≥ st.seq r) →
      RingStep r st
        { st with
          phase := fun x => if x = r then .waited else st.phase x }
  /-- Execute `buffer_gl1_inv; buffer_gl0_inv; s_waitcnt vmcnt(0)` before reading peers. -/
  | acquireInv (st : RingState world) :
      st.phase r = .waited →
      RingStep r st
        { st with
          phase := fun x => if x = r then .reading else st.phase x
          cachesClean := fun x => if x = r then true else st.cachesClean x }
  /-- Finish reading peers' staging slots and return to `.idle`. -/
  | finishRead (st : RingState world) :
      st.phase r = .reading →
      RingStep r st
        { st with
          phase := fun x => if x = r then .idle else st.phase x }
  /-- Trigger timeout / abort (`hix2_p2p_abort_ms`). -/
  | triggerAbort (st : RingState world) :
      RingStep r st
        { st with
          phase := fun x => if x = r then .aborted else st.phase x
          globalAbort := true }
  /-- Observe abort flag (`aborted_elsewhere`) and exit cleanly without stale reading. -/
  | observeAbort (st : RingState world) :
      st.globalAbort = true →
      RingStep r st
        { st with
          phase := fun x => if x = r then .aborted else st.phase x }

/-- Multi-step reachability in the P2P ring protocol. -/
inductive RingReach {world : Nat} : RingState world → Prop where
  | init : RingReach (RingState.init world)
  | step {st st' : RingState world} {r : Fin world} :
      RingReach st → RingStep r st st' → RingReach st'

/-- Inductive safety invariant for `hix2_p2p_common.h`. -/
structure RingInv {world : Nat} (st : RingState world) : Prop where
  flag_le_seq : ∀ dst src : Fin world, st.peerFlags dst src ≤ st.seq src
  flag_before_announce : ∀ dst src : Fin world,
    (st.phase src = .pushed ∨ st.phase src = .drained) →
    1 ≤ st.seq src ∧ st.peerFlags dst src = st.seq src - 1
  flag_after_announce : ∀ dst src : Fin world,
    (st.phase src = .announced ∨ st.phase src = .waited ∨ st.phase src = .reading ∨ st.phase src = .idle) →
    st.peerFlags dst src = st.seq src
  vscnt_drained : ∀ r : Fin world,
    (st.phase r = .drained ∨ st.phase r = .announced ∨ st.phase r = .waited ∨ st.phase r = .reading ∨ st.phase r = .idle) →
    st.vscntZero r = true
  prev_round_waited : ∀ r j : Fin world,
    j ≠ r →
    st.phase r ≠ .aborted →
    st.peerFlags r j ≥ st.seq r - 1
  post_wait_flags : ∀ r j : Fin world,
    j ≠ r →
    (st.phase r = .waited ∨ st.phase r = .reading ∨ st.phase r = .idle) →
    st.peerFlags r j ≥ st.seq r
  stage_pushed_tag : ∀ dst src : Fin world,
    dst ≠ src →
    st.phase src = .pushed →
    1 ≤ st.seq src ∧ st.stageSeq dst (slotFin (st.seq src)) src = st.seq src
  stage_ready : ∀ dst src : Fin world,
    dst ≠ src →
    (st.phase src = .drained ∨ st.phase src = .announced ∨ st.phase src = .waited ∨ st.phase src = .reading ∨ st.phase src = .idle) →
    1 ≤ st.seq src →
    st.stageSeq dst (slotFin (st.seq src)) src = st.seq src ∧
    st.stageFlushed dst (slotFin (st.seq src)) src = true
  prev_stage_ready : ∀ dst src : Fin world,
    dst ≠ src →
    2 ≤ st.seq src →
    st.phase src ≠ .aborted →
    st.stageSeq dst (slotFin (st.seq src - 1)) src = st.seq src - 1 ∧
    st.stageFlushed dst (slotFin (st.seq src - 1)) src = true
  seq_pos_non_idle : ∀ r : Fin world,
    st.phase r ≠ .idle → st.phase r ≠ .aborted → 1 ≤ st.seq r
  reading_caches_clean : ∀ r : Fin world,
    st.phase r = .reading → st.cachesClean r = true

theorem ringInv_init (world : Nat) : RingInv (RingState.init world) where
  flag_le_seq := fun _ _ => Nat.le_refl 0
  flag_before_announce := fun _ _ h => by cases h <;> contradiction
  flag_after_announce := fun _ _ _ => rfl
  vscnt_drained := fun _ _ => rfl
  prev_round_waited := fun _ _ _ _ => Nat.le_refl 0
  post_wait_flags := fun _ _ _ _ => Nat.le_refl 0
  stage_pushed_tag := fun _ _ _ h => by simp [RingState.init] at h
  stage_ready := fun _ _ _ _ h => by simp [RingState.init] at h
  prev_stage_ready := fun _ _ _ h => by simp [RingState.init] at h
  seq_pos_non_idle := fun _ h _ => by simp [RingState.init] at h
  reading_caches_clean := fun _ h => by simp [RingState.init] at h

theorem ringInv_step {world : Nat} {st st' : RingState world} {r : Fin world}
    (hInv : RingInv st) (hStep : RingStep r st st') : RingInv st' := by
  cases hStep with
  | push hIdle _ =>
    have hAfterR : ∀ dst : Fin world, st.peerFlags dst r = st.seq r :=
      fun dst => hInv.flag_after_announce dst r (Or.inr (Or.inr (Or.inr hIdle)))
    refine
      { flag_le_seq := fun dst src => by
          by_cases hs : src = r
          · subst hs; simp [hInv.flag_le_seq dst src, Nat.le_succ_of_le]
          · simp [hs, hInv.flag_le_seq dst src]
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            simp [hAfterR dst]
          · simp only [hs, ↓reduceIte] at h ⊢
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h ⊢
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            simp only [↓reduceIte, Nat.add_sub_cancel]
            exact hInv.post_wait_flags x j hj (Or.inr (Or.inr hIdle))
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs
            simp [hNe]
          · simp only [hs, ↓reduceIte] at hP
            have hTag := hInv.stage_pushed_tag dst src hNe hP
            simp [hs, hTag]
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs
            rcases hPhase with h | h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at hPhase hPos
            have hReady := hInv.stage_ready dst src hNe hPhase hPos
            simp [hs, hReady]
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs
            simp only [↓reduceIte, Nat.add_sub_cancel] at hSeq2 ⊢
            have hPos : 1 ≤ st.seq src := by omega
            have hReady := hInv.stage_ready dst src hNe (Or.inr (Or.inr (Or.inr (Or.inr hIdle)))) hPos
            have hSlotNe : slotFin (st.seq src) ≠ slotFin (st.seq src + 1) :=
              (slotFin_succ_ne (st.seq src)).symm
            simp [hSlotNe, hReady]
          · simp only [hs, ↓reduceIte] at hSeq2 hNotAb ⊢
            have hPrev := hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
            simp [hPrev]
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; simp
          · simp only [hxR, ↓reduceIte] at h1 h2 ⊢
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.reading_caches_clean x hx }
  | drainVscnt hPush =>
    have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hPush]) (by simp [hPush])
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs; exact hInv.flag_before_announce dst src (Or.inl hPush)
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.prev_round_waited x j hj (by simp [hPush])
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs
            have hTag := hInv.stage_pushed_tag dst src hNe hPush
            simp [hNe, hTag.2]
          · simp only [hs, ↓reduceIte] at hPhase
            have hReady := hInv.stage_ready dst src hNe hPhase hPos
            have hNotMatch : ¬ (dst ≠ r ∧ slotFin (st.seq src) = slotFin (st.seq r) ∧ src = r) := by
              intro h; exact hs h.2.2
            simp [hNotMatch, hReady]
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs
            have hPrev := hInv.prev_stage_ready dst src hNe hSeq2 (by simp [hPush])
            have hSlotNe : slotFin (st.seq src - 1) ≠ slotFin (st.seq src) := by
              have hEq : st.seq src = (st.seq src - 1) + 1 := by omega
              rw [hEq]
              exact (slotFin_succ_ne (st.seq src - 1)).symm
            simp [hSlotNe, hPrev]
          · simp only [hs, ↓reduceIte] at hNotAb
            have hPrev := hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
            have hNotMatch : ¬ (dst ≠ r ∧ slotFin (st.seq src - 1) = slotFin (st.seq r) ∧ src = r) := by
              intro h; exact hs h.2.2
            simp [hNotMatch, hPrev]
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; exact hPosR
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }
  | announce hDrain hVscnt =>
    have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hDrain]) (by simp [hDrain])
    refine
      { flag_le_seq := fun dst src => by
          by_cases hs : src = r
          · subst hs; simp
          · simp [hs, hInv.flag_le_seq dst src]
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h ⊢
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs; simp
          · simp only [hs, ↓reduceIte] at h ⊢
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; exact hVscnt
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            have hPrev := hInv.prev_round_waited x j hj (by simp [hDrain])
            by_cases hjR : j = x
            · exact False.elim (hj hjR)
            · simp [hjR, hPrev]
          · simp only [hxR, ↓reduceIte] at hx
            have hPrev := hInv.prev_round_waited x j hj hx
            by_cases hjR : j = r
            · subst hjR
              have hLe := hInv.flag_le_seq x j
              simp only [↓reduceIte]; omega
            · simp [hjR, hPrev]
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            have hPrev := hInv.post_wait_flags x j hj hx
            by_cases hjR : j = r
            · subst hjR
              have hLe : st.peerFlags x j ≤ st.seq j := hInv.flag_le_seq x j
              simp only [↓reduceIte]
              omega
            · simp [hjR, hPrev]
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs; exact hInv.stage_ready dst src hNe (Or.inl hDrain) hPos
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; exact hInv.prev_stage_ready dst src hNe hSeq2 (by simp [hDrain])
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; exact hPosR
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }
  | waitPeers hAnn hWait =>
    have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hAnn]) (by simp [hAnn])
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs; exact hInv.flag_after_announce dst src (Or.inl hAnn)
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.vscnt_drained x (Or.inr (Or.inl hAnn))
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; have := hWait j hj; dsimp; omega
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hWait j hj
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs; exact hInv.stage_ready dst src hNe (Or.inr (Or.inl hAnn)) hPos
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; exact hInv.prev_stage_ready dst src hNe hSeq2 (by simp [hAnn])
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; exact hPosR
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }
  | acquireInv hWait =>
    have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hWait]) (by simp [hWait])
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs; exact hInv.flag_after_announce dst src (Or.inr (Or.inl hWait))
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.vscnt_drained x (Or.inr (Or.inr (Or.inl hWait)))
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.prev_round_waited x j hj (by simp [hWait])
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.post_wait_flags x j hj (Or.inl hWait)
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs; exact hInv.stage_ready dst src hNe (Or.inr (Or.inr (Or.inl hWait))) hPos
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; exact hInv.prev_stage_ready dst src hNe hSeq2 (by simp [hWait])
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; exact hPosR
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp
          · simp only [hxR, ↓reduceIte] at hx ⊢
            exact hInv.reading_caches_clean x hx }
  | finishRead hRead =>
    have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hRead]) (by simp [hRead])
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs; exact hInv.flag_after_announce dst src (Or.inr (Or.inr (Or.inl hRead)))
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.vscnt_drained x (Or.inr (Or.inr (Or.inr (Or.inl hRead))))
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.prev_round_waited x j hj (by simp [hRead])
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; exact hInv.post_wait_flags x j hj (Or.inr (Or.inl hRead))
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs; exact hInv.stage_ready dst src hNe (Or.inr (Or.inr (Or.inr (Or.inl hRead)))) hPos
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; exact hInv.prev_stage_ready dst src hNe hSeq2 (by simp [hRead])
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; simp at h1
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }
  | triggerAbort =>
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs
            rcases hPhase with h | h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; simp at hNotAb
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; simp at h2
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }
  | observeAbort _ =>
    refine
      { flag_le_seq := hInv.flag_le_seq
        flag_before_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_before_announce dst src h
        flag_after_announce := fun dst src h => by
          by_cases hs : src = r
          · subst hs
            rcases h with h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at h
            exact hInv.flag_after_announce dst src h
        vscnt_drained := fun x hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.vscnt_drained x hx
        prev_round_waited := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.prev_round_waited x j hj hx
        post_wait_flags := fun x j hj hx => by
          by_cases hxR : x = r
          · subst hxR
            rcases hx with h | h | h <;> simp at h
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.post_wait_flags x j hj hx
        stage_pushed_tag := fun dst src hNe hP => by
          by_cases hs : src = r
          · subst hs; simp at hP
          · simp only [hs, ↓reduceIte] at hP
            exact hInv.stage_pushed_tag dst src hNe hP
        stage_ready := fun dst src hNe hPhase hPos => by
          by_cases hs : src = r
          · subst hs
            rcases hPhase with h | h | h | h | h <;> simp at h
          · simp only [hs, ↓reduceIte] at hPhase
            exact hInv.stage_ready dst src hNe hPhase hPos
        prev_stage_ready := fun dst src hNe hSeq2 hNotAb => by
          by_cases hs : src = r
          · subst hs; simp at hNotAb
          · simp only [hs, ↓reduceIte] at hNotAb
            exact hInv.prev_stage_ready dst src hNe hSeq2 hNotAb
        seq_pos_non_idle := fun x h1 h2 => by
          by_cases hxR : x = r
          · subst hxR; simp at h2
          · simp only [hxR, ↓reduceIte] at h1 h2
            exact hInv.seq_pos_non_idle x h1 h2
        reading_caches_clean := fun x hx => by
          by_cases hxR : x = r
          · subst hxR; simp at hx
          · simp only [hxR, ↓reduceIte] at hx
            exact hInv.reading_caches_clean x hx }

theorem ringReach_inv {world : Nat} {st : RingState world} (hReach : RingReach st) : RingInv st := by
  induction hReach with
  | init => exact ringInv_init world
  | step _ hStep ih => exact ringInv_step ih hStep

/--
**Theorem (Double-Buffered Slot Non-Aliasing Across All Reachable States)**:
In any reachable state of the multi-GPU P2P ring protocol, if rank `r` is currently
reading peer staging slots (`.reading`) and peer `j ≠ r` is currently pushing
(`.pushed`), then `j` is strictly writing `seq j = seq r + 1` into the opposite parity
slot `slotFin (seq j) ≠ slotFin (seq r)`, preventing producer overwrite of unread data.
-/
theorem ring_no_overwrite_unread_slot {world : Nat} {st : RingState world}
    (hReach : RingReach st) {r j : Fin world}
    (hNe : j ≠ r) (hRead : st.phase r = .reading) (hPush : st.phase j = .pushed) :
    st.seq j = st.seq r + 1 ∧ slotFin (st.seq j) ≠ slotFin (st.seq r) := by
  have hInv := ringReach_inv hReach
  have hWaitR : st.peerFlags r j ≥ st.seq r :=
    hInv.post_wait_flags r j hNe (Or.inr (Or.inl hRead))
  have hPreJ : 1 ≤ st.seq j ∧ st.peerFlags r j = st.seq j - 1 :=
    hInv.flag_before_announce r j (Or.inl hPush)
  have hAfterR : st.peerFlags j r = st.seq r :=
    hInv.flag_after_announce j r (Or.inr (Or.inr (Or.inl hRead)))
  have hPrevJ : st.peerFlags j r ≥ st.seq j - 1 :=
    hInv.prev_round_waited j r hNe.symm (by simp [hPush])
  have hSeqEq : st.seq j = st.seq r + 1 := by omega
  refine ⟨hSeqEq, ?_⟩
  rw [hSeqEq]
  exact slotFin_succ_ne (st.seq r)

/--
**Theorem (`vscnt(0)` Before Release)**:
Any rank that has reached `.announced`, `.waited`, or `.reading` must have `vscntZero r = true`.
-/
theorem ring_announce_requires_vscnt_zero {world : Nat} {st : RingState world}
    (hReach : RingReach st) {r : Fin world}
    (hAnn : st.phase r = .announced ∨ st.phase r = .waited ∨ st.phase r = .reading) :
    st.vscntZero r = true := by
  have hInv := ringReach_inv hReach
  rcases hAnn with h | h | h
  · exact hInv.vscnt_drained r (Or.inr (Or.inl h))
  · exact hInv.vscnt_drained r (Or.inr (Or.inr (Or.inl h)))
  · exact hInv.vscnt_drained r (Or.inr (Or.inr (Or.inr (Or.inl h))))

/--
**Theorem (Unconditional Reader Acquire Visibility & Cache Coherence)**:
Whenever rank `r` enters `.reading` at sequence `s = st.seq r` (after `wait_peers` and
`buffer_gl1_inv; buffer_gl0_inv; s_waitcnt vmcnt(0)`), for EVERY non-aborted peer `j ≠ r`
(even if `j` has already advanced to round `s + 1`!):
1. `r`'s local vector caches are clean (`cachesClean r = true`), AND
2. `r`'s staging slot `slotFin s` for peer `j` holds flushed payload tagged with `s`.
-/
theorem ring_reader_acquire_visibility {world : Nat} {st : RingState world}
    (hReach : RingReach st) {r j : Fin world}
    (hNe : j ≠ r) (hRead : st.phase r = .reading) (hNotAbort : st.phase j ≠ .aborted) :
    st.cachesClean r = true ∧
    st.stageSeq r (slotFin (st.seq r)) j = st.seq r ∧
    st.stageFlushed r (slotFin (st.seq r)) j = true := by
  have hInv := ringReach_inv hReach
  refine ⟨hInv.reading_caches_clean r hRead, ?_⟩
  have hPosR : 1 ≤ st.seq r := hInv.seq_pos_non_idle r (by simp [hRead]) (by simp [hRead])
  have hWaitR : st.peerFlags r j ≥ st.seq r :=
    hInv.post_wait_flags r j hNe (Or.inr (Or.inl hRead))
  have hLeJ : st.peerFlags r j ≤ st.seq j := hInv.flag_le_seq r j
  have hPrevJ : st.peerFlags j r ≥ st.seq j - 1 := hInv.prev_round_waited j r hNe.symm hNotAbort
  have hAfterR : st.peerFlags j r = st.seq r :=
    hInv.flag_after_announce j r (Or.inr (Or.inr (Or.inl hRead)))
  have hBound : st.seq j = st.seq r ∨ st.seq j = st.seq r + 1 := by omega
  rcases hBound with hEq | hSucc
  · have hNotPushed : st.phase j ≠ .pushed := by
      intro hP
      have hPreJ := hInv.flag_before_announce r j (Or.inl hP)
      omega
    have hNotDrained : st.phase j ≠ .drained := by
      intro hD
      have hPreJ := hInv.flag_before_announce r j (Or.inr hD)
      omega
    have hReadyPhase :
        st.phase j = .drained ∨ st.phase j = .announced ∨ st.phase j = .waited ∨
        st.phase j = .reading ∨ st.phase j = .idle := by
      cases hp : st.phase j with
      | idle => exact Or.inr (Or.inr (Or.inr (Or.inr rfl)))
      | pushed => exact False.elim (hNotPushed hp)
      | drained => exact False.elim (hNotDrained hp)
      | announced => exact Or.inr (Or.inl rfl)
      | waited => exact Or.inr (Or.inr (Or.inl rfl))
      | reading => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
      | aborted => exact False.elim (hNotAbort hp)
    have hSt := hInv.stage_ready r j hNe.symm hReadyPhase (by omega)
    simpa [hEq] using hSt
  · have hSeq2 : 2 ≤ st.seq j := by omega
    have hPrev := hInv.prev_stage_ready r j hNe.symm hSeq2 hNotAbort
    have hSub : st.seq j - 1 = st.seq r := by omega
    simpa [hSub] using hPrev

/--
**Theorem (Abort Consistency)**:
Once `globalAbort = true`, no rank can start a new `.push`, and any rank can transition
immediately to `.aborted`.
-/
theorem ring_abort_blocks_new_round {world : Nat} {st : RingState world} {r : Fin world}
    (hAbort : st.globalAbort = true) :
    (∀ stNext, RingStep r st stNext → stNext.globalAbort = true) ∧
    (∃ stAborted, RingStep r st stAborted ∧ stAborted.phase r = .aborted) := by
  refine ⟨?_, ?_⟩
  · intro stNext hStep
    cases hStep <;> simp [hAbort]
  · exact ⟨_, RingStep.observeAbort st hAbort, by simp⟩

end Hix2Formal.P2pRing
