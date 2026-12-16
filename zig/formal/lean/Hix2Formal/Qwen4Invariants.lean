import Hix2Formal.Wave32Model

/-!
# HIX2 Qwen4 & HI2 v6.1 Runtime Invariants

Formalizes and proves key safety and layout invariants added/used in Qwen3.8-Flash-Next:
1. Hyper-Connection (HC) TP-sharding partition (`src/model/qwen4/types.zig`,
   `kernels/hip/qwen4/qwen4_megakernel.hip`): bounds, pairwise disjointness, and full
   index coverage for sharded `R_hc` (`320 / 4 = 80`) and `H` (`2560 / 4 = 640`).
2. HI2 v6.1 bitstream wrap-around safety (`kernels/hip/quant/hix2_hi2_v6.h`,
   `Hix2V6BitStream<KS_C, WC>` for `cid=18` (`KS_C=7, WC=14`) and `cid=20` (`KS_C=9, WC=18`)):
   word index `wi = s / 32 < WC` and wrapped read index `nextWi < WC` for all bit offsets
   and valid slice indices (`ROWS ∈ {4, 8, 16}`).
3. Pooled-KV 262,144-token VRAM budget invariant (`src/cli/serve.zig`, `resolveQwen4AutoMaxSeq`):
   when `weights + scratch + slots * non_kv + kv_blocks * blk_bytes ≤ avail_vram` and
   `kv_blocks ≥ blocksForSeq max_seq 16`, total VRAM never exceeds `avail_vram` and a full
   `max_seq = 262144` sequence always fits in the KV pool.
-/

namespace Hix2Formal.Qwen4Invariants

/-! ## 1. HC TP-Sharding Partition (`tp_world`, `hc_r_local`, `hc_h_local`) -/

def hcGlobalIdx (rank loc col : Nat) : Nat :=
  rank * loc + col

theorem hcShard_in_bounds (tp rank loc col : Nat)
    (hr : rank < tp) (hc : col < loc) :
    hcGlobalIdx rank loc col < tp * loc := by
  unfold hcGlobalIdx
  have h1 : rank + 1 ≤ tp := hr
  have h2 : (rank + 1) * loc ≤ tp * loc := Nat.mul_le_mul_right loc h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

theorem hcShard_disjoint (loc r1 r2 c1 c2 : Nat)
    (hne : r1 ≠ r2) (hc1 : c1 < loc) (hc2 : c2 < loc) :
    hcGlobalIdx r1 loc c1 ≠ hcGlobalIdx r2 loc c2 := by
  unfold hcGlobalIdx
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hle : r1 + 1 ≤ r2 := hlt
    have hm : (r1 + 1) * loc ≤ r2 * loc := Nat.mul_le_mul_right loc hle
    rw [Nat.add_mul, Nat.one_mul] at hm
    omega
  · have hle : r2 + 1 ≤ r1 := hgt
    have hm : (r2 + 1) * loc ≤ r1 * loc := Nat.mul_le_mul_right loc hle
    rw [Nat.add_mul, Nat.one_mul] at hm
    omega

theorem hcShard_covers (tp loc idx : Nat)
    (hl : 0 < loc) (hi : idx < tp * loc) :
    idx / loc < tp ∧ idx % loc < loc ∧ hcGlobalIdx (idx / loc) loc (idx % loc) = idx := by
  refine ⟨?_, Nat.mod_lt idx hl, ?_⟩
  · exact Nat.div_lt_of_lt_mul (Nat.mul_comm tp loc ▸ hi)
  · unfold hcGlobalIdx
    have hd := Nat.div_add_mod idx loc
    rw [Nat.mul_comm loc (idx / loc)] at hd
    exact hd

theorem flashNext_hc_tp4_dims :
    320 % 4 = 0 ∧ 2560 % 4 = 0 ∧ (320 / 4) % 8 = 0 ∧ (2560 / 4) % 8 = 0 := by
  decide

/-! ## 2. HI2 v6.1 `cid=18`/`cid=20` Bitstream Wrap-Around Safety (`Hix2V6BitStream`) -/

def bitStreamBc (ksC : Nat) : Nat :=
  64 * ksC

def bitStreamWc (ksC : Nat) : Nat :=
  (64 * ksC + 31) / 32

def bitStreamStep (bc ksC s : Nat) : Nat :=
  if s + ksC ≥ bc then s + ksC - bc else s + ksC

theorem bitStreamStep_lt_bc (bc ksC s : Nat)
    (hs : s < bc) (hk : ksC ≤ bc) :
    bitStreamStep bc ksC s < bc := by
  unfold bitStreamStep
  split <;> omega

theorem bitStreamWi_lt_wc (ksC s : Nat) (hs : s < bitStreamBc ksC) :
    s / 32 < bitStreamWc ksC := by
  unfold bitStreamBc bitStreamWc at *
  have h1 : s + 1 ≤ 64 * ksC := hs
  omega

def bitStreamWrapNext (wc wi : Nat) : Nat :=
  if wi + 1 < wc then wi + 1 else 0

theorem bitStreamWrapNext_lt_wc (wc wi : Nat) (hw : 0 < wc) :
    bitStreamWrapNext wc wi < wc := by
  unfold bitStreamWrapNext
  split <;> omega

theorem hi2v6_cid18_cid20_wc_check :
    bitStreamWc 7 = 14 ∧ bitStreamWc 9 = 18 ∧
    bitStreamBc 7 = 448 ∧ bitStreamBc 9 = 576 := by
  decide

def initSliceValid (ksC rows sliceIdx : Nat) : Bool :=
  let bc := bitStreamBc ksC
  let wc := bitStreamWc ksC
  let raw := (sliceIdx * rows * 4 + 1) * ksC
  let s0 := if raw ≥ 24 then raw - 24 else raw + bc - 24
  (s0 < bc) && (s0 / 32 < wc) && ((raw + 24) ≥ 24)

theorem cid18_cid20_all_slices_valid :
    (initSliceValid 7 4 0 && initSliceValid 7 4 1 && initSliceValid 7 4 2 && initSliceValid 7 4 3 &&
     initSliceValid 7 8 0 && initSliceValid 7 8 1 && initSliceValid 7 16 0 &&
     initSliceValid 9 4 0 && initSliceValid 9 4 1 && initSliceValid 9 4 2 && initSliceValid 9 4 3 &&
     initSliceValid 9 8 0 && initSliceValid 9 8 1 && initSliceValid 9 16 0) = true := by
  decide

/-! ## 3. Pooled-KV 262,144-Token Budget Invariant (`resolveQwen4AutoMaxSeq`) -/

def blocksForSeq (maxSeq blkSz : Nat) : Nat :=
  (maxSeq + (blkSz - 1)) / blkSz

def pooledVramUsed (weights scratch slots nonKvPerSlot kvBlocks blkBytes : Nat) : Nat :=
  weights + scratch + slots * nonKvPerSlot + kvBlocks * blkBytes

theorem pooled_kv_262k_fits
    (weights scratch slots nonKvPerSlot kvBlocks blkBytes availVram : Nat)
    (h_vram : pooledVramUsed weights scratch slots nonKvPerSlot kvBlocks blkBytes ≤ availVram)
    (h_blks : blocksForSeq 262144 16 ≤ kvBlocks) :
    pooledVramUsed weights scratch slots nonKvPerSlot (blocksForSeq 262144 16) blkBytes ≤ availVram ∧
    blocksForSeq 262144 16 = 16384 := by
  have hb : blocksForSeq 262144 16 = 16384 := by decide
  refine ⟨?_, hb⟩
  unfold pooledVramUsed at *
  have hmul : blocksForSeq 262144 16 * blkBytes ≤ kvBlocks * blkBytes :=
    Nat.mul_le_mul_right blkBytes h_blks
  omega

end Hix2Formal.Qwen4Invariants
