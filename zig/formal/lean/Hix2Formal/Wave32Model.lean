/-!
# AMDGCN Wave32 State & Happens-Before Memory Ordering Model

Formalizes the RDNA2/3/4 Wave32 execution and weak-memory model from
`docs/kir_formal_verification.md`:
- 32-lane `EXEC` mask & balanced save/restore stack (`s_and_saveexec_b32`, `s_or_b32`)
- `s_barrier` uniform-`EXEC` precondition and workgroup LDS epoch advancement
- Hardware wait counters (`vmcnt`, `vscnt`, `lgkmcnt`)
- Cache coherence scopes (`.cta`, `.gpu`, `.sys`) and explicit cache invalidations
  (`buffer_gl1_inv`, `buffer_gl0_inv`, `s_dcache_inv`)
- Happens-before relation `HB` (transitive closure of program order, wait drain,
  workgroup barrier, and release-acquire edges)
-/

namespace Hix2Formal.Wave32

/-- Wave32 hardware execution mask (one bit per lane, 32 lanes per wavefront). -/
abbrev ExecMask := BitVec 32

/-- Full active Wave32 mask (`0xFFFFFFFF`). -/
def fullExec : ExecMask := BitVec.allOnes 32

/-- Abstract `EXEC` uniformity state tracked per program point. -/
inductive ExecState where
  | fullUniform
  | savedMasked (depth : Nat)
  | unknownDivergent
  deriving DecidableEq, Repr

/-- Explicit save-mask stack modeling `s_and_saveexec_b32` / `s_mov_b32 exec`. -/
structure ExecContext where
  mask : ExecMask
  saved : List ExecMask
  state : ExecState
  deriving DecidableEq, Repr

def ExecContext.init : ExecContext :=
  { mask := fullExec, saved := [], state := .fullUniform }

def ExecContext.pushDivergent (ctx : ExecContext) (cond : ExecMask) : ExecContext :=
  let nextState := match ctx.state with
    | .fullUniform => .savedMasked 1
    | .savedMasked d => .savedMasked (d + 1)
    | .unknownDivergent => .unknownDivergent
  { mask := ctx.mask &&& cond, saved := ctx.mask :: ctx.saved, state := nextState }

def ExecContext.pop (ctx : ExecContext) : ExecContext :=
  match ctx.saved with
  | [] => { ctx with state := .unknownDivergent }
  | prev :: rest =>
    let nextState := match rest with
      | [] => .fullUniform
      | _ => match ctx.state with
        | .savedMasked (d + 1) => .savedMasked d
        | other => other
    { mask := prev, saved := rest, state := nextState }

/-- Pushing and immediately popping an `EXEC` mask restores the exact hardware `EXEC` bitmask. -/
theorem push_pop_exec_restores (ctx : ExecContext) (cond : ExecMask) :
    (ctx.pushDivergent cond).pop.mask = ctx.mask := by
  rfl

/-- Starting from `fullUniform`, one balanced push/pop returns to `fullUniform` with `fullExec`. -/
theorem init_push_pop_uniform (cond : ExecMask) :
    (ExecContext.init.pushDivergent cond).pop = ExecContext.init := by
  rfl

/-- `s_barrier` is sound only when all active waves enter with uniform full `EXEC`. -/
def barrierExecSafe (es : ExecState) : Bool :=
  match es with
  | .fullUniform => true
  | .savedMasked _ => false
  | .unknownDivergent => false

theorem barrier_requires_full_uniform (es : ExecState) :
    barrierExecSafe es = true ↔ es = .fullUniform := by
  cases es <;> simp [barrierExecSafe]

theorem divergent_exec_forbids_barrier (d : Nat) :
    barrierExecSafe (.savedMasked d) = false ∧ barrierExecSafe .unknownDivergent = false := by
  simp [barrierExecSafe]

/--
`hix2_uniform_u32` (`__builtin_amdgcn_readfirstlane` + `+s` SGPR pin) selects
one scalar value from lane 0 (`lanes 0`) and broadcasts it uniformly to every lane.
-/
def broadcastFirstLane (lanes : Fin 32 → UInt32) : Fin 32 → UInt32 :=
  fun _ => lanes ⟨0, by decide⟩

theorem broadcastFirstLane_uniform (lanes : Fin 32 → UInt32) (i j : Fin 32) :
    broadcastFirstLane lanes i = broadcastFirstLane lanes j := by
  rfl

/-- AMDGCN scalar wait counters tracking outstanding memory operations. -/
structure WaitCounters where
  vmcnt : Nat
  vscnt : Nat
  lgkmcnt : Nat
  deriving DecidableEq, Repr

def WaitCounters.drained : WaitCounters := ⟨0, 0, 0⟩

/-- Memory coherence scope corresponding to `.cta`, `.gpu`, and `.sys`. -/
inductive Scope where
  | cta
  | gpu
  | sys
  deriving DecidableEq, Repr

/-- Per-CU / per-wave cache staleness state for L0 (`gl0`), L1 (`gl1`), and SMEM (`K$`). -/
structure CacheState where
  gl0Dirty : Bool
  gl1Dirty : Bool
  smemDirty : Bool
  deriving DecidableEq, Repr

def CacheState.clean : CacheState := ⟨false, false, false⟩

/-- Combined abstract Wave32 execution, wait-counter, cache, and barrier-epoch state. -/
structure WaveState where
  exec : ExecContext
  wait : WaitCounters
  cache : CacheState
  ldsEpoch : Nat
  deriving DecidableEq, Repr

def WaveState.init : WaveState :=
  { exec := ExecContext.init
    wait := WaitCounters.drained
    cache := CacheState.clean
    ldsEpoch := 0 }

/-- Issue an asynchronous vector load (`raw_buffer_load_*` / `global_load_*`). -/
def issueVLoad (s : WaveState) : WaveState :=
  { s with wait := { s.wait with vmcnt := s.wait.vmcnt + 1 } }

/-- Issue an asynchronous vector store (`global_store_*`). -/
def issueVStore (s : WaveState) : WaveState :=
  { s with wait := { s.wait with vscnt := s.wait.vscnt + 1 } }

/-- Issue an LDS or SMEM operation (`ds_read_*` / `ds_write_*` / `s_load_*`). -/
def issueLgkm (s : WaveState) : WaveState :=
  { s with wait := { s.wait with lgkmcnt := s.wait.lgkmcnt + 1 } }

/-- `s_waitcnt vmcnt(k)`. -/
def waitVmcnt (s : WaveState) (k : Nat) : WaveState :=
  { s with wait := { s.wait with vmcnt := min s.wait.vmcnt k } }

/-- `s_waitcnt_vscnt null, k`. -/
def waitVscnt (s : WaveState) (k : Nat) : WaveState :=
  { s with wait := { s.wait with vscnt := min s.wait.vscnt k } }

/-- `s_waitcnt lgkmcnt(k)`. -/
def waitLgkmcnt (s : WaveState) (k : Nat) : WaveState :=
  { s with wait := { s.wait with lgkmcnt := min s.wait.lgkmcnt k } }

theorem waitVmcnt_le (s : WaveState) (k : Nat) : (waitVmcnt s k).wait.vmcnt ≤ k := by
  simp [waitVmcnt, Nat.min_le_right]

theorem waitVscnt_le (s : WaveState) (k : Nat) : (waitVscnt s k).wait.vscnt ≤ k := by
  simp [waitVscnt, Nat.min_le_right]

theorem waitLgkmcnt_le (s : WaveState) (k : Nat) : (waitLgkmcnt s k).wait.lgkmcnt ≤ k := by
  simp [waitLgkmcnt, Nat.min_le_right]

theorem waitVmcnt_zero_drains (s : WaveState) : (waitVmcnt s 0).wait.vmcnt = 0 := by
  simp [waitVmcnt]

theorem waitVscnt_zero_drains (s : WaveState) : (waitVscnt s 0).wait.vscnt = 0 := by
  simp [waitVscnt]

theorem waitLgkmcnt_zero_drains (s : WaveState) : (waitLgkmcnt s 0).wait.lgkmcnt = 0 := by
  simp [waitLgkmcnt]

/-- Entering a cross-CTA or P2P synchronization point may leave local caches stale. -/
def markCrossCtaSync (s : WaveState) : WaveState :=
  { s with cache := ⟨true, true, true⟩ }

/-- `buffer_gl1_inv` (invalidate CU L1 vector cache). -/
def bufferGl1Inv (s : WaveState) : WaveState :=
  { s with cache := { s.cache with gl1Dirty := false } }

/-- `buffer_gl0_inv` (invalidate per-SIMD L0 vector cache). -/
def bufferGl0Inv (s : WaveState) : WaveState :=
  { s with cache := { s.cache with gl0Dirty := false } }

/-- `s_dcache_inv` (invalidate scalar K$ cache). -/
def sDcacheInv (s : WaveState) : WaveState :=
  { s with cache := { s.cache with smemDirty := false } }

/--
Full AMDGCN post-barrier acquire invalidation sequence from `hix2_mega_sync.h`:
`buffer_gl1_inv; buffer_gl0_inv; s_dcache_inv; s_waitcnt vmcnt(0) lgkmcnt(0)`.
-/
def fullAcquireInv (s : WaveState) : WaveState :=
  waitLgkmcnt (waitVmcnt (sDcacheInv (bufferGl0Inv (bufferGl1Inv s))) 0) 0

/-- Full acquire invalidation clears all vector/scalar cache dirty flags and drains loads/SMEM. -/
theorem fullAcquireInv_clean_and_drained (s : WaveState) :
    let s' := fullAcquireInv s
    s'.cache = CacheState.clean ∧ s'.wait.vmcnt = 0 ∧ s'.wait.lgkmcnt = 0 := by
  simp [fullAcquireInv, waitLgkmcnt, waitVmcnt, sDcacheInv, bufferGl0Inv, bufferGl1Inv,
    CacheState.clean]

/--
Wait-counter drainage alone (`s_waitcnt vmcnt(0)` without `buffer_gl0_inv` / `buffer_gl1_inv`)
does NOT clean stale L0/L1 caches after a cross-CTA/P2P sync.
-/
theorem wait_alone_leaves_caches_dirty (s : WaveState) :
    let s' := waitVmcnt (markCrossCtaSync s) 0
    s'.cache.gl0Dirty = true ∧ s'.cache.gl1Dirty = true := by
  simp [waitVmcnt, markCrossCtaSync]

/-- Omitting either L0 or L1 invalidation after `markCrossCtaSync` leaves a dirty vector cache. -/
theorem partial_inv_insufficient (s : WaveState) :
    let sNoL0 := bufferGl1Inv (markCrossCtaSync s)
    let sNoL1 := bufferGl0Inv (markCrossCtaSync s)
    sNoL0.cache.gl0Dirty = true ∧ sNoL1.cache.gl1Dirty = true := by
  simp [bufferGl1Inv, bufferGl0Inv, markCrossCtaSync]

/-- Workgroup `s_barrier`: requires uniform `EXEC` and drained LDS ops, then advances `ldsEpoch`. -/
def stepBarrier (s : WaveState) : Option WaveState :=
  if barrierExecSafe s.exec.state && (s.wait.lgkmcnt == 0) then
    some { s with ldsEpoch := s.ldsEpoch + 1 }
  else
    none

theorem stepBarrier_succeeds_iff (s : WaveState) :
    (∃ s', stepBarrier s = some s') ↔
      s.exec.state = .fullUniform ∧ s.wait.lgkmcnt = 0 := by
  unfold stepBarrier
  cases s.exec.state <;> simp [barrierExecSafe]

theorem stepBarrier_advances_epoch (s s' : WaveState) (h : stepBarrier s = some s') :
    s'.ldsEpoch = s.ldsEpoch + 1 := by
  unfold stepBarrier at h
  split at h
  · cases h; rfl
  · cases h

/-- Memory/synchronization event kinds for the formal happens-before graph. -/
inductive MemOpKind where
  | vLoad (coherent : Bool)
  | vStore
  | dsRead
  | dsWrite
  | waitDrain
  | barrier
  | releaseWrite (scope : Scope)
  | acquireRead (scope : Scope)
  | cacheInv
  deriving DecidableEq, Repr

structure Event where
  wave : Nat
  pc : Nat
  epoch : Nat
  kind : MemOpKind
  deriving DecidableEq, Repr

/-- Primitive synchronization and ordering edges between Wave32 events. -/
inductive SyncEdge (progOrder : Event → Event → Prop) (swRelAcq : Event → Event → Prop) :
    Event → Event → Prop where
  | po {a b : Event} : progOrder a b → SyncEdge progOrder swRelAcq a b
  | barrier {a b : Event} :
      a.kind = .barrier → b.kind = .barrier → a.epoch < b.epoch →
      SyncEdge progOrder swRelAcq a b
  | sw {a b : Event} : swRelAcq a b → SyncEdge progOrder swRelAcq a b

/--
Happens-before relation $\xrightarrow{\text{hb}} = (\xrightarrow{\text{po}} \cup \xrightarrow{\text{sw}})^+$
as the transitive closure of `SyncEdge`.
-/
inductive HB (progOrder : Event → Event → Prop) (swRelAcq : Event → Event → Prop) :
    Event → Event → Prop where
  | step {a b : Event} : SyncEdge progOrder swRelAcq a b → HB progOrder swRelAcq a b
  | trans {a b c : Event} :
      HB progOrder swRelAcq a b → HB progOrder swRelAcq b c → HB progOrder swRelAcq a c

/-- Happens-before is transitive. -/
theorem hb_trans {po sw : Event → Event → Prop} {a b c : Event}
    (hab : HB po sw a b) (hbc : HB po sw b c) : HB po sw a c :=
  HB.trans hab hbc

/--
AMDGCN release-acquire soundness:
if a producer writes payload `w`, drains `vscnt(0)` (`wait`), and performs a coherent
release store `rel`, which synchronizes-with (`sw`) an acquire load `acq` followed by
cache invalidation `inv` and consumer payload read `r`, then `w ->hb r`.
-/
theorem release_acquire_forms_hb
    {po sw : Event → Event → Prop}
    {w wait rel acq inv r : Event}
    (h1 : po w wait)
    (h2 : po wait rel)
    (hsw : sw rel acq)
    (h3 : po acq inv)
    (h4 : po inv r) :
    HB po sw w r := by
  exact HB.trans (HB.step (.po h1))
    (HB.trans (HB.step (.po h2))
      (HB.trans (HB.step (.sw hsw))
        (HB.trans (HB.step (.po h3)) (HB.step (.po h4)))))

end Hix2Formal.Wave32
