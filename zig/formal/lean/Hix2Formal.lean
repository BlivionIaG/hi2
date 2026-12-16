import Hix2Formal.Wave32Model
import Hix2Formal.P2pRingProof
import Hix2Formal.MegaSyncProof
import Hix2Formal.KirLdsProof
import Hix2Formal.Qwen4Invariants

/-!
# HIX2 Formal Verification Suite (`Hix2Formal`)

Zero-runtime, zero-Mathlib Lean 4 (`v4.36.0`) formal verification suite for `hix2`:
- `Hix2Formal.Wave32Model`: AMDGCN Wave32 `EXEC` mask/uniformity, wait counters, cache scopes,
  and happens-before (`HB`) semantics
- `Hix2Formal.P2pRingProof`: Push-only double-buffered P2P ring slot non-aliasing, 32-bit
  wraparound sequence ordering, peer-first/self-last announce, `vscnt(0)` drain, and
  reader acquire cache visibility (`hix2_p2p_common.h`)
- `Hix2Formal.MegaSyncProof`: Persistent megakernel generation/abort encoding, flat and
  8-group striped tree barrier safety & deadlock freedom, and bounded abort/invalidation
  (`hix2_mega_sync.h`)
- `Hix2Formal.KirLdsProof`: XOR LDS swizzle injectivity, `frag_off`/`store_off` consistency,
  32-bank conflict freedom across all row-groups, and `NBUF=2` double-buffer `kir_run_k_loop`
  race freedom (`hix2_kir_sched.h`, `hix2_kir_gemm.h`)
-/
