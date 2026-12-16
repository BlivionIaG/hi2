import Hix2Formal.Wave32Model

/-!
# HIX2-KIR LDS Bank-Swizzle Bijection & NBUF=2 Double-Buffer Race Freedom

Formalizes and proves the kernel-IR scheduling and LDS invariants in
`kernels/hip/common/hix2_kir_sched.h` and `kernels/hip/common/hix2_kir_gemm.h`:
1. Exact XOR `store_off` and `frag_off` swizzle semantics (`SWZ = true`, `PAD = 0`, `CPR ∈ {2,4,8}`):
   - Bijectivity & bounds safety of `store_off`
   - Exact address consistency between `store_off` and `frag_off`
   - Zero 32-bank LDS conflicts for both linear row-stores and column-wise fragment reads
     across all row-groups `8 * q + dr` (`∀ q : Nat`)
2. Disjoint double-buffered LDS byte ranges (`buf = 0` vs `buf = 1`)
3. `NBUF = 2` (both `BM >= 128` and `BM < 128` branches) `kir_run_k_loop`
   operational safety & exact tile coverage for **all** `kt0 ≤ kt1`
-/

namespace Hix2Formal.KirLds

open Hix2Formal.Wave32

/-! ## 1. XOR Swizzle Address Bijection & Fragment Consistency (`hix2_kir_sched.h`) -/

/--
Models `KirTileSchedule::store_off(r, kcc)` when `SWZ = true` (`PAD = 0`, `LD = BK = CPR * 8`):
`r * (CPR * 8) * 2 + ((kcc ^ ((r / SRP) & (CPR - 1))) << 4)`.
-/
def storeOffSwz (cpr srp r kcc : Nat) : Nat :=
  let sw := (r / srp) &&& (cpr - 1)
  r * (cpr * 8) * 2 + ((kcc ^^^ sw) <<< 4)

/--
Models `KirTileSchedule::frag_off(kk, sw)` when `SWZ = true`:
`(((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1)`.
-/
def fragOffSwz (kk sw : Nat) : Nat :=
  (((kk >>> 3) ^^^ sw) <<< 4) + ((kk &&& 7) <<< 1)

/-- AMD RDNA LDS has 32 banks of 4 bytes (1 dword) each. -/
def ldsBank (byteOff : Nat) : Nat :=
  (byteOff / 4) % 32

private theorem shiftLeft4_eq_mul16 (x : Nat) : x <<< 4 = x * 16 := by
  rw [Nat.shiftLeft_eq]

private theorem shiftLeft1_eq_mul2 (x : Nat) : x <<< 1 = x * 2 := by
  rw [Nat.shiftLeft_eq]

private theorem shiftRight3_eq_div8 (x : Nat) : x >>> 3 = x / 8 := by
  rw [Nat.shiftRight_eq_div_pow]

private theorem and_pow2_lt {x cpr : Nat} (hc : cpr = 2 ∨ cpr = 4 ∨ cpr = 8) :
    (x &&& (cpr - 1)) < cpr := by
  have hMod : (x &&& (cpr - 1)) = x % cpr := by
    rcases hc with rfl | rfl | rfl
    · exact Nat.and_two_pow_sub_one_eq_mod x 1
    · exact Nat.and_two_pow_sub_one_eq_mod x 2
    · exact Nat.and_two_pow_sub_one_eq_mod x 3
  rw [hMod]
  rcases hc with rfl | rfl | rfl <;> exact Nat.mod_lt x (by decide)

private theorem xor_fin8_lt (a s : Fin 8) (bound : Nat)
    (ha : a.val < bound) (hs : s.val < bound) (hb : bound = 2 ∨ bound = 4 ∨ bound = 8) :
    (a.val ^^^ s.val) < bound := by
  rcases hb with rfl | rfl | rfl <;> revert a s ha hs <;> decide

private theorem xor_lt_pow2 {a s cpr : Nat} (hc : cpr = 2 ∨ cpr = 4 ∨ cpr = 8)
    (ha : a < cpr) (hs : s < cpr) :
    (a ^^^ s) < cpr := by
  have hcLe : cpr ≤ 8 := by rcases hc with rfl | rfl | rfl <;> decide
  exact xor_fin8_lt ⟨a, by omega⟩ ⟨s, by omega⟩ cpr ha hs hc

private theorem xor_cancel_fin8 (a b s : Fin 8) (hEq : (a.val ^^^ s.val) = (b.val ^^^ s.val)) :
    a = b := by
  revert a b s hEq
  decide

private theorem xor_cancel_lt8 {a b s : Nat} (ha : a < 8) (hb : b < 8) (hs : s < 8)
    (hEq : (a ^^^ s) = (b ^^^ s)) : a = b := by
  have hFin := xor_cancel_fin8 ⟨a, ha⟩ ⟨b, hb⟩ ⟨s, hs⟩ hEq
  exact congrArg Fin.val hFin

/--
**Theorem (`store_off` Injectivity / Bijectivity)**:
Under the `SWZ` constraint `CPR ∈ {2, 4, 8}`, `storeOffSwz` is injective
over all valid `(r, kcc)` pairs with `kcc < CPR`.
-/
theorem storeOffSwz_bijective {cpr srp r1 r2 kcc1 kcc2 : Nat}
    (hc : cpr = 2 ∨ cpr = 4 ∨ cpr = 8)
    (hk1 : kcc1 < cpr) (hk2 : kcc2 < cpr)
    (hEq : storeOffSwz cpr srp r1 kcc1 = storeOffSwz cpr srp r2 kcc2) :
    r1 = r2 ∧ kcc1 = kcc2 := by
  unfold storeOffSwz at hEq
  dsimp only at hEq
  have hSw1 : ((r1 / srp) &&& (cpr - 1)) < cpr := and_pow2_lt hc
  have hSw2 : ((r2 / srp) &&& (cpr - 1)) < cpr := and_pow2_lt hc
  have hX1 : (kcc1 ^^^ ((r1 / srp) &&& (cpr - 1))) < cpr := xor_lt_pow2 hc hk1 hSw1
  have hX2 : (kcc2 ^^^ ((r2 / srp) &&& (cpr - 1))) < cpr := xor_lt_pow2 hc hk2 hSw2
  rw [shiftLeft4_eq_mul16, shiftLeft4_eq_mul16] at hEq
  have hMulEq : ∀ r x : Nat, r * (cpr * 8) * 2 + x * 16 = r * (cpr * 16) + x * 16 := by
    intro r x
    have hAssoc : r * (cpr * 8) * 2 = r * (cpr * 16) := by
      rw [Nat.mul_assoc r (cpr * 8) 2, Nat.mul_assoc cpr 8 2]
    rw [hAssoc]
  rw [hMulEq, hMulEq] at hEq
  have hcPos : 0 < cpr := by rcases hc with rfl | rfl | rfl <;> decide
  have hStridePos : 0 < cpr * 16 := by omega
  have hMod : r1 = r2 := by
    have hDiv := congrArg (· / (cpr * 16)) hEq
    have hb1 : (kcc1 ^^^ ((r1 / srp) &&& (cpr - 1))) * 16 < cpr * 16 :=
      Nat.mul_lt_mul_of_pos_right hX1 (by decide)
    have hb2 : (kcc2 ^^^ ((r2 / srp) &&& (cpr - 1))) * 16 < cpr * 16 :=
      Nat.mul_lt_mul_of_pos_right hX2 (by decide)
    rw [Nat.add_comm (r1 * _), Nat.add_mul_div_right _ _ hStridePos,
        Nat.div_eq_of_lt hb1, Nat.zero_add] at hDiv
    rw [Nat.add_comm (r2 * _), Nat.add_mul_div_right _ _ hStridePos,
        Nat.div_eq_of_lt hb2, Nat.zero_add] at hDiv
    exact hDiv
  subst hMod
  have hMul : (kcc1 ^^^ ((r1 / srp) &&& (cpr - 1))) * 16 =
      (kcc2 ^^^ ((r1 / srp) &&& (cpr - 1))) * 16 := Nat.add_left_cancel hEq
  have hXorEq : (kcc1 ^^^ ((r1 / srp) &&& (cpr - 1))) =
      (kcc2 ^^^ ((r1 / srp) &&& (cpr - 1))) := Nat.eq_of_mul_eq_mul_right (by decide) hMul
  have hcLe8 : cpr ≤ 8 := by rcases hc with rfl | rfl | rfl <;> decide
  exact ⟨rfl, xor_cancel_lt8 (by omega) (by omega) (by omega) hXorEq⟩

/-- Every 16-byte `store_off` access stays strictly within `[0, rows * BK * 2)` and is 16-byte aligned. -/
theorem storeOffSwz_bounds_and_aligned {cpr srp r rows kcc : Nat}
    (hc : cpr = 2 ∨ cpr = 4 ∨ cpr = 8) (hr : r < rows) (hk : kcc < cpr) :
    storeOffSwz cpr srp r kcc + 16 ≤ rows * (cpr * 8) * 2 ∧
    storeOffSwz cpr srp r kcc % 16 = 0 := by
  unfold storeOffSwz
  dsimp only
  have hSw : ((r / srp) &&& (cpr - 1)) < cpr := and_pow2_lt hc
  have hX : (kcc ^^^ ((r / srp) &&& (cpr - 1))) < cpr := xor_lt_pow2 hc hk hSw
  rw [shiftLeft4_eq_mul16]
  have hAssoc1 : r * (cpr * 8) * 2 = r * (cpr * 16) := by
    rw [Nat.mul_assoc r (cpr * 8) 2, Nat.mul_assoc cpr 8 2]
  have hAssoc2 : rows * (cpr * 8) * 2 = rows * (cpr * 16) := by
    rw [Nat.mul_assoc rows (cpr * 8) 2, Nat.mul_assoc cpr 8 2]
  rw [hAssoc1, hAssoc2]
  have hChunkLe : ((kcc ^^^ ((r / srp) &&& (cpr - 1))) + 1) * 16 ≤ cpr * 16 :=
    Nat.mul_le_mul_right 16 hX
  have hRowLe : (r + 1) * (cpr * 16) ≤ rows * (cpr * 16) :=
    Nat.mul_le_mul_right (cpr * 16) hr
  have hRowStep : (r + 1) * (cpr * 16) = r * (cpr * 16) + cpr * 16 := Nat.succ_mul r (cpr * 16)
  have hChunkStep : ((kcc ^^^ ((r / srp) &&& (cpr - 1))) + 1) * 16 =
      (kcc ^^^ ((r / srp) &&& (cpr - 1))) * 16 + 16 := Nat.succ_mul _ 16
  refine ⟨by omega, ?_⟩
  have hFactor : r * (cpr * 16) + (kcc ^^^ ((r / srp) &&& (cpr - 1))) * 16 =
      (r * cpr + (kcc ^^^ ((r / srp) &&& (cpr - 1)))) * 16 := by
    rw [Nat.add_mul, Nat.mul_assoc r cpr 16]
  rw [hFactor, Nat.mul_mod_left]

/--
**Theorem (`frag_off` / `store_off` Consistency)**:
Reading `frag_off(kk, sw)` at row `r` with `sw = (r / SRP) & (CPR - 1)` lands on the exact
halfword inside the 16-byte chunk stored by `store_off(r, kk / 8)`.
-/
theorem fragOff_matches_storeOff {cpr srp r kk : Nat} :
    let sw := (r / srp) &&& (cpr - 1)
    r * (cpr * 8) * 2 + fragOffSwz kk sw =
    storeOffSwz cpr srp r (kk / 8) + (kk % 8) * 2 := by
  unfold fragOffSwz storeOffSwz
  dsimp only
  rw [shiftRight3_eq_div8, Nat.and_two_pow_sub_one_eq_mod kk 3, shiftLeft1_eq_mul2]
  omega

/-! ## 2. 32-Bank LDS Conflict Freedom Across All Row-Groups -/

/-- Canonical `(CPR, SRP)` schedule pairs from `SRP = 8 / CPR` when `CPR ∈ {2, 4, 8}`. -/
def isCanonicalSwzPair (cpr srp : Nat) : Bool :=
  (cpr == 2 && srp == 4) || (cpr == 4 && srp == 2) || (cpr == 8 && srp == 1)

private theorem canonicalSwzPair_cases {cpr srp : Nat} (hPair : isCanonicalSwzPair cpr srp = true) :
    (cpr = 2 ∧ srp = 4) ∨ (cpr = 4 ∧ srp = 2) ∨ (cpr = 8 ∧ srp = 1) := by
  unfold isCanonicalSwzPair at hPair
  simpa [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, or_assoc] using hPair

private theorem storeOffSwz_bank_shift_invariant {cpr srp q dr kcc : Nat}
    (hPair : isCanonicalSwzPair cpr srp = true) :
    ldsBank (storeOffSwz cpr srp (8 * q + dr) kcc) =
    ldsBank (storeOffSwz cpr srp dr kcc) := by
  rcases canonicalSwzPair_cases hPair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · unfold ldsBank storeOffSwz
    simp only [Nat.reduceSub]
    have hDiv4 : (8 * q + dr) / 4 = 2 * q + dr / 4 := by omega
    have hAnd1 : ((2 * q + dr / 4) &&& 1) = (dr / 4) &&& 1 := by
      rw [Nat.and_two_pow_sub_one_eq_mod _ 1, Nat.and_two_pow_sub_one_eq_mod _ 1]
      omega
    rw [hDiv4, hAnd1, shiftLeft4_eq_mul16]
    omega
  · unfold ldsBank storeOffSwz
    simp only [Nat.reduceSub]
    have hDiv2 : (8 * q + dr) / 2 = 4 * q + dr / 2 := by omega
    have hAnd3 : ((4 * q + dr / 2) &&& 3) = (dr / 2) &&& 3 := by
      rw [Nat.and_two_pow_sub_one_eq_mod _ 2, Nat.and_two_pow_sub_one_eq_mod _ 2]
      omega
    rw [hDiv2, hAnd3, shiftLeft4_eq_mul16]
    omega
  · unfold ldsBank storeOffSwz
    simp only [Nat.div_one, Nat.reduceSub]
    have hAnd7 : ((8 * q + dr) &&& 7) = dr &&& 7 := by
      rw [Nat.and_two_pow_sub_one_eq_mod _ 3, Nat.and_two_pow_sub_one_eq_mod _ 3]
      omega
    rw [hAnd7, shiftLeft4_eq_mul16]
    omega

private theorem row_bank_group_distinct_base (cpr srp : Nat)
    (hPair : isCanonicalSwzPair cpr srp = true) (c1 c2 : Fin 8) (hNe : c1 ≠ c2) :
    ldsBank (storeOffSwz cpr srp (c1.val / cpr) (c1.val % cpr)) / 4 ≠
    ldsBank (storeOffSwz cpr srp (c2.val / cpr) (c2.val % cpr)) / 4 := by
  rcases canonicalSwzPair_cases hPair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    revert c1 c2 hNe <;> decide

private theorem col_bank_group_distinct_base (cpr srp : Nat)
    (hPair : isCanonicalSwzPair cpr srp = true) (kcc : Fin 8) (hk : kcc.val < cpr)
    (dr1 dr2 : Fin 8) (hNe : dr1 ≠ dr2) :
    ldsBank (storeOffSwz cpr srp dr1.val kcc.val) / 4 ≠
    ldsBank (storeOffSwz cpr srp dr2.val kcc.val) / 4 := by
  rcases canonicalSwzPair_cases hPair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    revert kcc hk dr1 dr2 hNe <;> decide

/--
**Theorem (Row-Major 128-bit Store Bank-Conflict Freedom)**:
For any canonical `(CPR, SRP) ∈ {(2, 4), (4, 2), (8, 1)}` schedule and **any** row-group
offset `8 * q`, 8 consecutive `ds_write_b128` chunks (`c ∈ Fin 8`) hit 8 pairwise-distinct
4-bank groups across all 32 LDS banks (zero bank conflicts).
-/
theorem storeOff_row_bank_conflict_free {cpr srp q : Nat}
    (hPair : isCanonicalSwzPair cpr srp = true) (c1 c2 : Fin 8) (hNe : c1 ≠ c2) :
    ldsBank (storeOffSwz cpr srp (8 * q + c1.val / cpr) (c1.val % cpr)) / 4 ≠
    ldsBank (storeOffSwz cpr srp (8 * q + c2.val / cpr) (c2.val % cpr)) / 4 := by
  rw [storeOffSwz_bank_shift_invariant hPair, storeOffSwz_bank_shift_invariant hPair]
  exact row_bank_group_distinct_base cpr srp hPair c1 c2 hNe

/--
**Theorem (Column-Wise Fragment Read Bank-Conflict Freedom)**:
For any canonical `(CPR, SRP) ∈ {(2, 4), (4, 2), (8, 1)}` schedule, **any** row-group
offset `8 * q`, and **any** column chunk `kcc < CPR`, reading across 8 consecutive rows
`8 * q + dr` (`dr ∈ Fin 8`) hits all 8 disjoint 4-bank groups across 32 LDS banks
(zero bank conflicts).
-/
theorem storeOff_col_bank_conflict_free {cpr srp q kcc : Nat}
    (hPair : isCanonicalSwzPair cpr srp = true) (hk : kcc < cpr)
    (dr1 dr2 : Fin 8) (hNe : dr1 ≠ dr2) :
    ldsBank (storeOffSwz cpr srp (8 * q + dr1.val) kcc) / 4 ≠
    ldsBank (storeOffSwz cpr srp (8 * q + dr2.val) kcc) / 4 := by
  have hcLe8 : cpr ≤ 8 := by
    rcases canonicalSwzPair_cases hPair with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> decide
  rw [storeOffSwz_bank_shift_invariant hPair, storeOffSwz_bank_shift_invariant hPair]
  exact col_bank_group_distinct_base cpr srp hPair ⟨kcc, by omega⟩ hk dr1 dr2 hNe

/-! ## 3. Double-Buffer LDS Offset Disjointness & `kir_run_k_loop` Race Freedom -/

/-- Byte offset of ping-pong buffer `buf ∈ {0, 1}` in `kir_store_tile_ab_lds`. -/
def pingPongBase (stage : Nat) (buf : Fin 2) : Nat :=
  buf.val * stage * 2

/-- Buffer 0 (`[0, stage * 2)`) and Buffer 1 (`[stage * 2, 2 * stage * 2)`) never overlap. -/
theorem pingPongBase_disjoint {stage off0 off1 : Nat}
    (h0 : off0 < stage * 2) (_h1 : off1 < stage * 2) :
    pingPongBase stage 0 + off0 < pingPongBase stage 1 + off1 := by
  unfold pingPongBase
  simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.one_mul, Nat.zero_add]
  omega

/-- Operational instructions generated by `kir_run_k_loop` (`hix2_kir_sched.h:191-246`). -/
inductive KirOp where
  | gload (kt : Nat)
  | lstore (buf : Fin 2)
  | compute (buf : Fin 2)
  | barrier
  deriving DecidableEq, Repr

/-- LDS buffer-safety state tracking per-epoch read/write hazard flags and committed tiles. -/
structure LdsSafetyState where
  vgprTile : Option Nat
  writtenInEpoch : Fin 2 → Bool
  readInEpoch : Fin 2 → Bool
  ldsTile : Fin 2 → Option Nat
  pendingTile : Fin 2 → Option Nat
  computed : List Nat

def LdsSafetyState.init : LdsSafetyState where
  vgprTile := none
  writtenInEpoch := fun _ => false
  readInEpoch := fun _ => false
  ldsTile := fun _ => none
  pendingTile := fun _ => none
  computed := []

/--
Step semantics enforcing LDS race freedom:
- `lstore b` fails (race!) if `b` was already written (WAW) or read (WAR) in the current epoch,
  or if `vgprTile = none`.
- `compute b` fails (race!) if `b` was written (RAW) in the current epoch, or has no committed tile.
- `barrier` (`s_waitcnt lgkmcnt(0)` + `__syncthreads()`) clears epoch hazard flags and commits
  any `pendingTile`.
-/
def stepKirOp (st : LdsSafetyState) (op : KirOp) : Option LdsSafetyState :=
  match op with
  | .gload kt => some { st with vgprTile := some kt }
  | .lstore b =>
    if st.writtenInEpoch b || st.readInEpoch b then none
    else match st.vgprTile with
      | none => none
      | some kt =>
        some { st with
          writtenInEpoch := fun x => if x = b then true else st.writtenInEpoch x
          pendingTile := fun x => if x = b then some kt else st.pendingTile x }
  | .compute b =>
    if st.writtenInEpoch b then none
    else match st.ldsTile b with
      | none => none
      | some kt =>
        some { st with
          readInEpoch := fun x => if x = b then true else st.readInEpoch x
          computed := st.computed ++ [kt] }
  | .barrier =>
    some { st with
      writtenInEpoch := fun _ => false
      readInEpoch := fun _ => false
      ldsTile := fun x => match st.pendingTile x with
        | some kt => some kt
        | none => st.ldsTile x
      pendingTile := fun _ => none }

def runKirOps (st : LdsSafetyState) : List KirOp → Option LdsSafetyState
  | [] => some st
  | op :: rest =>
    match stepKirOp st op with
    | none => none
    | some st' => runKirOps st' rest

private theorem runKirOps_append (st : LdsSafetyState) (xs ys : List KirOp) :
    runKirOps st (xs ++ ys) =
      match runKirOps st xs with
      | none => none
      | some st' => runKirOps st' ys := by
  induction xs generalizing st with
  | nil => rfl
  | cons a t ih =>
    simp only [List.cons_append, runKirOps]
    cases stepKirOp st a with
    | none => rfl
    | some st' => exact ih st'

/-- Exact trace generator for `NBUF = 2, BM >= 128` loop (`hix2_kir_sched.h:205-215`). -/
def traceBmGe128Loop (kt kt1 : Nat) : List KirOp :=
  if kt + 1 < kt1 then
    [.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
    (if kt + 2 < kt1 then [.gload (kt + 2)] else []) ++
    [.compute 1] ++
    (if kt + 2 < kt1 then [.lstore 0] else []) ++
    [.barrier] ++
    traceBmGe128Loop (kt + 2) kt1
  else
    if kt < kt1 then [.compute 0] else []
termination_by kt1 - kt

/-- Exact trace generator for `NBUF = 2, BM < 128` loop (`hix2_kir_sched.h:217-235`). -/
def traceBmLt128Loop (kt kt1 : Nat) : List KirOp :=
  if kt + 2 < kt1 then
    [.gload (kt + 1), .compute 0, .lstore 1, .barrier,
     .gload (kt + 2), .compute 1, .lstore 0, .barrier] ++
    traceBmLt128Loop (kt + 2) kt1
  else
    if kt + 1 < kt1 then
      [.gload (kt + 1), .compute 0, .lstore 1, .barrier, .compute 1]
    else
      [.compute 0]
termination_by kt1 - kt

/-- Exact trace generator for `kir_run_k_loop` (`NBUF = 2` or `NBUF = 1`). -/
def kirRunKLoopTrace (bmGe128 : Bool) (nbuf kt0 kt1 : Nat) : List KirOp :=
  if nbuf == 2 then
    if kt0 ≥ kt1 then []
    else
      [.gload kt0, .lstore 0, .barrier] ++
      (if bmGe128 then traceBmGe128Loop kt0 kt1 else traceBmLt128Loop kt0 kt1)
  else
    ((List.range (kt1 - kt0)).flatMap fun off =>
      let kt := kt0 + off
      [.gload kt, .lstore 0, .barrier, .compute 0] ++
      (if kt + 1 < kt1 then [.barrier] else []))

/-- Ready-at-loop-entry state where buffer 0 holds tile `kt` and all epoch hazard flags are clear. -/
def readyBuf0 (kt : Nat) (opt1 : Option Nat) (acc : List Nat) : LdsSafetyState where
  vgprTile := some kt
  writtenInEpoch := fun _ => false
  readInEpoch := fun _ => false
  ldsTile := fun b => if b = 0 then some kt else opt1
  pendingTile := fun _ => none
  computed := acc

private theorem list_range_shift_step (kt kt1 : Nat) (hLt : kt < kt1) :
    List.range' kt (kt1 - kt) = kt :: List.range' (kt + 1) (kt1 - (kt + 1)) := by
  have hDiff : kt1 - kt = (kt1 - (kt + 1)) + 1 := by omega
  rw [hDiff, List.range'_succ]

private theorem list_range_shift_two (kt kt1 : Nat) (hLt : kt + 1 < kt1) :
    List.range' kt (kt1 - kt) = kt :: (kt + 1) :: List.range' (kt + 2) (kt1 - (kt + 2)) := by
  rw [list_range_shift_step kt kt1 (by omega), list_range_shift_step (kt + 1) kt1 hLt]

private theorem fin2_ext_cases {α : Type} {f g : Fin 2 → α}
    (h0 : f 0 = g 0) (h1 : f 1 = g 1) : f = g := by
  funext b
  rcases b with ⟨_ | _ | n, hn⟩
  · exact h0
  · exact h1
  · omega

private theorem nat_strong_ind (P : Nat → Prop)
    (hStep : ∀ n, (∀ m < n, P m) → P n) (n : Nat) : P n := by
  suffices h : ∀ k m, m ≤ k → P m from h n n (Nat.le_refl n)
  intro k
  induction k with
  | zero => intro m hm; exact hStep m (fun j hj => by omega)
  | succ k ih => intro m hm; exact hStep m (fun j hj => ih j (by omega))

private theorem traceBmGe128Loop_safe (kt kt1 : Nat) (opt1 : Option Nat) (acc : List Nat) :
    ∃ st', runKirOps (readyBuf0 kt opt1 acc) (traceBmGe128Loop kt kt1) = some st' ∧
      st'.computed = acc ++ (if kt < kt1 then List.range' kt (kt1 - kt) else []) := by
  refine nat_strong_ind
    (fun d => ∀ kt opt1 acc, kt1 - kt = d →
      ∃ st', runKirOps (readyBuf0 kt opt1 acc) (traceBmGe128Loop kt kt1) = some st' ∧
        st'.computed = acc ++ (if kt < kt1 then List.range' kt (kt1 - kt) else []))
    ?_ (kt1 - kt) kt opt1 acc rfl
  intro d ih kt opt1 acc hD
  unfold traceBmGe128Loop
  by_cases hLoop : kt + 1 < kt1
  · simp only [hLoop, ↓reduceIte]
    by_cases hTwo : kt + 2 < kt1
    · simp only [hTwo, ↓reduceIte]
      have hStep :
          runKirOps (readyBuf0 kt opt1 acc)
            ([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
             [.gload (kt + 2)] ++ [.compute 1] ++ [.lstore 0] ++ [.barrier]) =
          some (readyBuf0 (kt + 2) (some (kt + 1)) (acc ++ [kt, kt + 1])) := by
        simp [runKirOps, stepKirOp, readyBuf0]
        exact fin2_ext_cases rfl rfl
      have hAssoc :
          ([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
           [.gload (kt + 2)] ++ [.compute 1] ++ [.lstore 0] ++ [.barrier] ++
           traceBmGe128Loop (kt + 2) kt1) =
          (([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
            [.gload (kt + 2)] ++ [.compute 1] ++ [.lstore 0] ++ [.barrier]) ++
           traceBmGe128Loop (kt + 2) kt1) := by
        simp only [List.append_assoc]
      rw [hAssoc, runKirOps_append, hStep]
      have hSub := ih (kt1 - (kt + 2)) (by omega) (kt + 2) (some (kt + 1)) (acc ++ [kt, kt + 1]) rfl
      rcases hSub with ⟨st', hRun', hComp'⟩
      refine ⟨st', hRun', ?_⟩
      have hKtLt : kt < kt1 := by omega
      simp only [hTwo, hKtLt, ↓reduceIte] at hComp' ⊢
      rw [hComp', list_range_shift_two kt kt1 hLoop]
      simp [List.append_assoc]
    · simp only [hTwo, ↓reduceIte]
      have hStep :
          runKirOps (readyBuf0 kt opt1 acc)
            ([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
             [] ++ [.compute 1] ++ [] ++ [.barrier]) =
          some { vgprTile := some (kt + 1)
                 writtenInEpoch := fun _ => false
                 readInEpoch := fun _ => false
                 ldsTile := fun b => if b = 0 then some kt else some (kt + 1)
                 pendingTile := fun _ => none
                 computed := acc ++ [kt, kt + 1] } := by
        simp [runKirOps, stepKirOp, readyBuf0]
        exact fin2_ext_cases rfl rfl
      have hTail : traceBmGe128Loop (kt + 2) kt1 = [] := by
        unfold traceBmGe128Loop
        have hNotLoop : ¬ (kt + 2 + 1 < kt1) := by omega
        have hNotLt : ¬ (kt + 2 < kt1) := hTwo
        simp [hNotLoop, hNotLt]
      have hAssoc :
          ([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
           [] ++ [.compute 1] ++ [] ++ [.barrier] ++ traceBmGe128Loop (kt + 2) kt1) =
          ([.gload (kt + 1), .compute 0, .lstore 1, .barrier] ++
           [] ++ [.compute 1] ++ [] ++ [.barrier]) := by
        rw [hTail, List.append_nil]
      rw [hAssoc, hStep]
      refine ⟨_, rfl, ?_⟩
      have hKtLt : kt < kt1 := by omega
      simp only [hKtLt, ↓reduceIte]
      rw [list_range_shift_two kt kt1 hLoop]
      have hEmpty : kt1 - (kt + 2) = 0 := by omega
      rw [hEmpty, List.range'_zero]
  · simp only [hLoop, ↓reduceIte]
    by_cases hLt : kt < kt1
    · simp only [hLt, ↓reduceIte]
      have hOne :
          runKirOps (readyBuf0 kt opt1 acc) [.compute 0] =
          some { vgprTile := some kt
                 writtenInEpoch := fun _ => false
                 readInEpoch := fun b => if b = 0 then true else false
                 ldsTile := fun b => if b = 0 then some kt else opt1
                 pendingTile := fun _ => none
                 computed := acc ++ [kt] } := by
        simp [runKirOps, stepKirOp, readyBuf0]
      refine ⟨_, hOne, ?_⟩
      rw [list_range_shift_step kt kt1 hLt]
      have hZero : kt1 - (kt + 1) = 0 := by omega
      rw [hZero, List.range'_zero]
    · simp only [hLt, ↓reduceIte]
      exact ⟨readyBuf0 kt opt1 acc, rfl, by simp [readyBuf0]⟩

private theorem traceBmLt128Loop_safe (kt kt1 : Nat) (hLt : kt < kt1) (opt1 : Option Nat) (acc : List Nat) :
    ∃ st', runKirOps (readyBuf0 kt opt1 acc) (traceBmLt128Loop kt kt1) = some st' ∧
      st'.computed = acc ++ List.range' kt (kt1 - kt) := by
  refine nat_strong_ind
    (fun d => ∀ kt opt1 acc, kt < kt1 → kt1 - kt = d →
      ∃ st', runKirOps (readyBuf0 kt opt1 acc) (traceBmLt128Loop kt kt1) = some st' ∧
        st'.computed = acc ++ List.range' kt (kt1 - kt))
    ?_ (kt1 - kt) kt opt1 acc hLt rfl
  intro d ih kt opt1 acc hKtLt hD
  unfold traceBmLt128Loop
  by_cases hLoop : kt + 2 < kt1
  · simp only [hLoop, ↓reduceIte]
    have hStep :
        runKirOps (readyBuf0 kt opt1 acc)
          [.gload (kt + 1), .compute 0, .lstore 1, .barrier,
           .gload (kt + 2), .compute 1, .lstore 0, .barrier] =
        some (readyBuf0 (kt + 2) (some (kt + 1)) (acc ++ [kt, kt + 1])) := by
      simp [runKirOps, stepKirOp, readyBuf0]
      exact fin2_ext_cases rfl rfl
    rw [runKirOps_append, hStep]
    have hSub := ih (kt1 - (kt + 2)) (by omega) (kt + 2) (some (kt + 1)) (acc ++ [kt, kt + 1]) hLoop rfl
    rcases hSub with ⟨st', hRun', hComp'⟩
    refine ⟨st', hRun', ?_⟩
    rw [hComp', list_range_shift_two kt kt1 (by omega)]
    simp [List.append_assoc]
  · simp only [hLoop, ↓reduceIte]
    by_cases hOne : kt + 1 < kt1
    · simp only [hOne, ↓reduceIte]
      have hTail :
          runKirOps (readyBuf0 kt opt1 acc)
            [.gload (kt + 1), .compute 0, .lstore 1, .barrier, .compute 1] =
          some { vgprTile := some (kt + 1)
                 writtenInEpoch := fun _ => false
                 readInEpoch := fun b => if b = 1 then true else false
                 ldsTile := fun b => if b = 0 then some kt else some (kt + 1)
                 pendingTile := fun _ => none
                 computed := acc ++ [kt, kt + 1] } := by
        simp [runKirOps, stepKirOp, readyBuf0]
        exact fin2_ext_cases rfl rfl
      refine ⟨_, hTail, ?_⟩
      rw [list_range_shift_two kt kt1 hOne]
      have hZero : kt1 - (kt + 2) = 0 := by omega
      rw [hZero, List.range'_zero]
    · simp only [hOne, ↓reduceIte]
      have hTail :
          runKirOps (readyBuf0 kt opt1 acc) [.compute 0] =
          some { vgprTile := some kt
                 writtenInEpoch := fun _ => false
                 readInEpoch := fun b => if b = 0 then true else false
                 ldsTile := fun b => if b = 0 then some kt else opt1
                 pendingTile := fun _ => none
                 computed := acc ++ [kt] } := by
        simp [runKirOps, stepKirOp, readyBuf0]
      refine ⟨_, hTail, ?_⟩
      rw [list_range_shift_step kt kt1 hKtLt]
      have hZero : kt1 - (kt + 1) = 0 := by omega
      rw [hZero, List.range'_zero]

/--
**Theorem (`NBUF = 2` Double-Buffer `kir_run_k_loop` LDS Race Freedom & Exact Coverage)**:
For **both** `BM >= 128` (`bmGe128 = true`) and `BM < 128` (`bmGe128 = false`) schedules,
and for **every** arbitrary K-tile interval `[kt0, kt1)`:
1. `runKirOps LdsSafetyState.init (kirRunKLoopTrace bmGe128 2 kt0 kt1) = some st'` succeeds
   with zero RAW, WAW, or WAR LDS races, AND
2. The computed tile sequence `st'.computed` equals `List.range' kt0 (kt1 - kt0)` (every tile
   computed in exact order, none skipped, none duplicated).
-/
theorem kirRunKLoop_nbuf2_race_free (bmGe128 : Bool) (kt0 kt1 : Nat) :
    ∃ st', runKirOps LdsSafetyState.init (kirRunKLoopTrace bmGe128 2 kt0 kt1) = some st' ∧
      st'.computed = List.range' kt0 (kt1 - kt0) := by
  unfold kirRunKLoopTrace
  simp only [beq_self_eq_true, ↓reduceIte]
  by_cases hEmpty : kt0 ≥ kt1
  · simp only [hEmpty, ↓reduceIte]
    refine ⟨LdsSafetyState.init, rfl, ?_⟩
    have hZero : kt1 - kt0 = 0 := by omega
    rw [hZero, List.range'_zero]; rfl
  · simp only [hEmpty, ↓reduceIte]
    have hLt : kt0 < kt1 := by omega
    have hPrologue :
        runKirOps LdsSafetyState.init [.gload kt0, .lstore 0, .barrier] =
        some (readyBuf0 kt0 none []) := by
      simp [runKirOps, stepKirOp, LdsSafetyState.init, readyBuf0]
      exact fin2_ext_cases rfl rfl
    rw [runKirOps_append, hPrologue]
    cases bmGe128
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact traceBmLt128Loop_safe kt0 kt1 hLt none []
    · simp only [↓reduceIte]
      have hSub := traceBmGe128Loop_safe kt0 kt1 none []
      simpa [hLt] using hSub

/-- Exhaustive bounded check across `kt1 - kt0 ∈ {0, 1, 2, 3, 4}` for `BM >= 128` and `BM < 128`. -/
theorem kirRunKLoop_bounded_check :
    (∀ b : Bool, ∀ n : Nat, n < 5 → (runKirOps LdsSafetyState.init (kirRunKLoopTrace b 2 0 n)).isSome) := by
  intro b n _
  have ⟨_, hRun, _⟩ := kirRunKLoop_nbuf2_race_free b 0 n
  simp [hRun]

end Hix2Formal.KirLds
