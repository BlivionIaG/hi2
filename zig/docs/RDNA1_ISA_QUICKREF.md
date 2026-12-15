# RDNA 1 (`gfx1010` / `gfx1011` BC-160 / `gfx1012`) Machine-Readable ISA Quick Reference for `hix2`

Generated from AMD's official `specs/amdgpu_isa_rdna1.xml` (`ArchitectureId=5`, Schema `1.1.1`, Release `2026-02-20`) via `tools/query_isa.py --arch rdna1` (sections 1-2, matching `docs/RDNA2_ISA_QUICKREF.md`), plus hand-curated architecture/hardware notes (sections 3-6). Prose reference: `specs/rdna1-shader-instruction-set-architecture-25sep2020.pdf` ("RDNA 1.0" ISA, 268 pages).

> **Critical caveat: AMD's RDNA 1 XML/PDF describe the gfx1010 (Navi 10) baseline only.** They contain **no `V_DOT*` instructions** (the RDNA 2 XML has **9** more instructions than RDNA 1 for dot products — out of 17 total RDNA 2 additions: `V_DOT2C_F32_F16`, `V_DOT4C_I32_I8`, `V_DOT2_F32_F16`, `V_DOT2_I32_I16`, `V_DOT2_U32_U16`, `V_DOT4_I32_I8`, `V_DOT4_U32_U8`, `V_DOT8_I32_I4`, `V_DOT8_U32_U4`, plus the gfx1030 extras below). The Navi 12 (`gfx1011`) and Navi 14 (`gfx1012`) dot-product availability comes from LLVM's AMDGPU backend feature sets (`FeatureISAVersion10_1_1/2` in `llvm/lib/Target/AMDGPU/GCNFeatures.td`), not from an AMD ISA document. Treat the dot rows for gfx1011/1012 as **LLVM-asserted, not AMD-document-verified and not hardware-tested by us**.

## 1. Core `hix2` Instructions (RDNA 1 XML)

`*Not found in XML*` below means absent from AMD's RDNA 1 document, **not** absent on gfx1011.

### `V_DOT2_F32_F16`
- *Not found in XML*

### `V_DOT4_I32_I8`
- *Not found in XML*

### `V_PERM_B32`
- **Group:** VALU
- **Description:** Permute a 64-bit value constructed from two vector inputs (most significant bits come from the first input) using a per-lane selector from the third input. The lane selector allows each byte of the result to choose from any of the 8 input bytes, perform sign extension or pad with 0/1 bits. Store the result into a vector register.
- **Encoding `ENC_VOP3` (opcode `836`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC_NOLDS, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `836`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC_NOLDS, 32b)

### `V_PERMLANE16_B32`
- **Group:** VALU
- **Description:** Perform arbitrary gather-style operation within a row (16 contiguous lanes).
- **Encoding `ENC_VOP3` (opcode `887`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `887`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b)

### `V_PERMLANEX16_B32`
- **Group:** VALU
- **Description:** Perform arbitrary gather-style operation across two rows (each row is 16 contiguous lanes).
- **Encoding `ENC_VOP3` (opcode `888`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `888`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC_NOLDS, 32b)

### `V_FMA_MIXLO_F16`
- **Group:** VALU
- **Description:** Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of half-precision float and single-precision float values. Convert the result to a half-precision float. Store the result into the low bits of a vector register.
- **Encoding `ENC_VOP3P` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `SRC0` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `LITERAL` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC_NOLDS, 32b)

### `V_CVT_PKRTZ_F16_F32`
- **Group:** VALU
- **Description:** Convert two single-precision float inputs to a packed half-precision float value using round toward zero semantics (ignore the current rounding mode), and store the result into a vector register.
- **Encoding `ENC_VOP2` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_INST_LITERAL` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_SDWA` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_SRC_SIMPLE, 32b), `VSRC1` (FMT_NUM_F32, OPR_SRC_SIMPLE, 32b)
- **Encoding `VOP2_VOP_DPP8` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP16` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `ENC_VOP3` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC_NOLDS, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC_NOLDS, 32b)

### `DS_BPERMUTE_B32`
- **Group:** VMEM
- **Description:** Backward permute. This does not access LDS memory and may be called even if no LDS memory is allocated to the wave. It uses LDS hardware to implement an arbitrary swizzle across threads in a 32-lane wavefront (in Wave64 mode it operates independently on each 32-lane half and cannot gather across halves, e.g., lane 32 from lane 0).
- **Encoding `ENC_DS` (opcode `179`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `DATA0` (FMT_NUM_B32, OPR_VGPR, 32b)

### `DS_SWIZZLE_B32`
- **Group:** VMEM
- **Description:** Dword swizzle, no data is written to LDS memory.
- **Encoding `ENC_DS` (opcode `53`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b)

### `DS_READ_B128`
- **Group:** VMEM
- **Description:** Load 128 bits of data from a data share into a vector register.
- **Encoding `ENC_DS` (opcode `255`):** `VDST` (FMT_NUM_B128, OPR_VGPR, 128b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `-` (FMT_NUM_B128, OPR_DSMEM, 128b)

### `DS_WRITE_B128`
- **Group:** VMEM
- **Description:** Store 128 bits of data from a vector input register into a data share.
- **Encoding `ENC_DS` (opcode `223`):** `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `DATA0` (FMT_NUM_B128, OPR_VGPR, 128b), `-` (FMT_NUM_B128, OPR_DSMEM, 128b)

### `GLOBAL_LOAD_DWORDX4`
- **Group:** VMEM
- **Description:** Load 128 bits of data from the global aperture into a vector register.
- **Encoding `ENC_FLAT_GLBL` (opcode `14`):** `VDST` (FMT_ANY, OPR_VGPR, 128b), `ADDR` (FMT_ANY, OPR_VGPR, 64b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b), `-` (FMT_NUM_B32, OPR_SDST_M0, 32b)

### `GLOBAL_STORE_DWORDX2`
- **Group:** VMEM
- **Description:** Store 64 bits of data from vector input registers into the global aperture.
- **Encoding `ENC_FLAT_GLBL` (opcode `29`):** `ADDR` (FMT_ANY, OPR_VGPR, 64b), `DATA` (FMT_ANY, OPR_VGPR, 64b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B64, OPR_GPUMEM, 64b), `-` (FMT_NUM_B32, OPR_SDST_M0, 32b)

### `BUFFER_LOAD_DWORDX4`
- **Group:** VMEM
- **Description:** Load 128 bits of data from a buffer surface into a vector register.
- **Encoding `ENC_MUBUF` (opcode `14`):** `VDATA` (FMT_ANY, OPR_VGPR, 128b), `VADDR` (FMT_ANY, OPR_VGPR, 64b), `SRSRC` (FMT_RSRC_SCRATCH, OPR_SREG_NONULL, 128b), `SOFFSET` (FMT_ANY, OPR_SREG_M0_INL, 32b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b)

### `S_LOAD_DWORDX4`
- **Group:** SMEM
- **Description:** Load 128 bits of data from the scalar memory into a scalar register.
- **Encoding `ENC_SMEM` (opcode `2`):** `SDATA` (FMT_ANY, OPR_SREG, 128b), `SBASE` (FMT_BUF, OPR_SREG_NONULL, 64b), `SOFFSET` (FMT_NUM_B32, OPR_SMEM_OFFSET, 32b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b)

### `S_ATOMIC_ADD`
- *Not found in XML*

### `S_WAITCNT`
- **Group:** WAVE_CONTROL
- **Description:** Wait for the counts of outstanding local data share, vector memory and export instructions to be at or below the specified levels.
- **Encoding `ENC_SOPP` (opcode `12`):** `SIMM16` (FMT_NUM_B16, OPR_WAITCNT, 16b)

### `S_WAITCNT_VSCNT`
- **Group:** WAVE_CONTROL
- **Description:** Wait for the VSCNT counter to be at or below the specified level. The VSCNT counter tracks the number of outstanding vector memory stores and atomics that do not return data. This counter is not used in 'all-in-order' mode.
- **Encoding `ENC_SOPK` (opcode `23`):** `SDST` (FMT_NUM_B32, OPR_SDST, 32b), `SIMM16` (FMT_NUM_B16, OPR_SIMM16, 16b)

### `S_BARRIER`
- **Group:** SALU
- **Description:** Synchronize waves within a threadgroup.
- **Encoding `ENC_SOPP` (opcode `10`):** 

### `S_MEMREALTIME`
- **Group:** SMEM
- **Description:** Return current 64-bit RTC.
- **Encoding `ENC_SMEM` (opcode `37`):** `SDATA` (FMT_NUM_B64, OPR_SREG, 64b)


## 2. Key Encoding Bitfields (`GLC` / `SLC` / `DLC`, `VOP3P`, `DPP`, `MUBUF`)

### `ENC_FLAT_GLBL` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `ADDR` | 32 | 8 | source flat address VGPR |
| `DATA` | 40 | 8 | source data |
| `DLC` | 12 | 1 | Something about GL2 cache control; also known as the Fowler bit. |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 16 | 1 | If set, operation is globally coherent. |
| `LDS` | 13 | 1 | Write Data to LDS. Must be zero for all stores and atomics. |
| `OFFSET` | 0 | 12 | 12-bit signed offset |
| `OP` | 18 | 7 | Opcode. |
| `SADDR` | 48 | 7 | addr/offset SGPR |
| `SEG` | 14 | 2 | GLOBAL=10 |
| `SLC` | 17 | 1 | System Level Coherent. |
| `VDST` | 56 | 8 | destination VGPR |

### `ENC_MUBUF` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `DLC` | 15 | 1 | If set, operation is L1-coherent (synced between WGPs in a shader engine). |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 14 | 1 | If set, operation is globally coherent. |
| `IDXEN` | 13 | 1 | If set, send VADDR as an index. If unset, treat the index as zero. |
| `LDS` | 16 | 1 | If set, data is read from/written to LDS memory. If unset, data is read from/written to a VGPR. |
| `OFFEN` | 12 | 1 | If set, send VADDR as an offset. If unset, send the instruction offset stored in OFFSET. Only one of these offsets may be sent. |
| `OFFSET` | 0 | 12 | Unsigned byte offset |
| `OP` | 18, 25 | 7, 1 | Opcode. |
| `SLC` | 54 | 1 | System Level Coherent. |
| `SOFFSET` | 56 | 8 | Scalar or constant GPR containing the base offset. |
| `SRSRC` | 48 | 5 | Scalar GPR that specifies the resource constant, in units of 4 SGPRs. |
| `TFE` | 55 | 1 | Texture Fail Enable (for partially resident textures). |
| `VADDR` | 32 | 8 | Address source - may carry an offset or an index. |
| `VDATA` | 40 | 8 | Vector GPR to read/write result to. |

### `ENC_VOP3P` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `CLAMP` | 15 | 1 | If set, clamp output to [0.0, 1.0]. Applied after output modifier. |
| `ENCODING` | 26 | 6 | Encoding. |
| `NEG` | 61 | 3 | If NEG[N] set, take the floating-point negation of the N'th input low opcode. This is applied after absolute value. |
| `NEG_HI` | 8 | 3 | If NEG_HI[N] set, take the floating-point negation of the N'th input high opcode. This is applied after absolute value. |
| `OP` | 16 | 7 | Opcode. |
| `OP_SEL` | 11 | 3 | Input modifier for low opcode src0, src1 and src2. If 0 select src[0:15]. If 1 select src[16:31]. |
| `OP_SEL_HI` | 59 | 2 | Input modifier for high opcode src0 and src1. If 0 select src[0:15]. If 1 select src[16:31]. |
| `OP_SEL_HI_2` | 14 | 1 | Input modifier for high opcode src2. If 0 select src2[0:15]. If 1 select src2[16:31]. |
| `SRC0` | 32 | 9 | First operand for instruction. |
| `SRC1` | 41 | 9 | Second operand for instruction. |
| `SRC2` | 50 | 9 | Third operand for instruction. |
| `VDST` | 0 | 8 | Destination for instruction. |

### `ENC_SMEM` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `DLC` | 14 | 1 | If set, operation is L1-coherent (synced between WGPs in a shader engine). |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 16 | 1 | If set, operation is globally coherent. |
| `OFFSET` | 32 | 21 | Specifies a 21-bit SIGNED BYTE offset aligned to one DWORD. |
| `OP` | 18 | 8 | Opcode. |
| `SBASE` | 0 | 6 | Bits [6:1] of an aligned pair of SGPRs specifying {size[16], base[48]}, where base and size are in dword units. The low-order bits are in the first SGPR. |
| `SDATA` | 6 | 7 | Destination for instruction. |
| `SOFFSET` | 57 | 7 | If not set to SQ_NULL: Specifies an SGPR address that supplies an UNSIGNED BYTE offset aligned to one DWORD for the memory operation (see enumeration). If set to SQ_NULL: not used in the address calculation. |

## 3. Dot-Product / Matrix Availability Matrix

Source for gfx1011/1012/1030 columns: LLVM `GCNFeatures.td` (`FeatureISAVersion10_1_0`, `10_1_1`, `10_1_2`, `10_3_0`). XML column: whether the instruction exists in AMD's RDNA 1 / RDNA 2 machine-readable XML. Opcode/encoding is the RDNA 2 XML value (gfx1011 is expected to share it; unverified).

| Instruction | Encoding (opcode) | LLVM feature | RDNA 1 XML | RDNA 2 XML | gfx1010 | gfx1011 (BC-160) | gfx1012 | gfx1030 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V_DOT2_F32_F16` | VOP3P (19) | `dot10-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT2C_F32_F16` | VOP2 (2) | `dot5-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT2_I32_I16` / `V_DOT2_U32_U16` | VOP3P (20/21) | `dot2-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT4_I32_I8` | VOP3P (22) | `dot1-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT4C_I32_I8` | VOP2 (13) | `dot6-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT4_U32_U8` | VOP3P (23) | `dot7-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT8_I32_I4` | VOP3P (24) | `dot1-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT8_U32_U4` | VOP3P (25) | `dot7-insts` | no | yes | **no** | yes | yes | yes |
| `V_DOT4_I32_IU8` / `V_DOT8_I32_IU4` (signed/unsigned mixed) | VOP3P | `dot8-insts` | no | no | no | no | no | no (gfx11+ only) |
| `V_DOT2_F32_BF16` | VOP3P (26 on gfx11+) | `dot9-insts` | no | no | no | no | no | no (gfx11+ only) |
| `V_DOT2_F16_F16`, `V_DOT2_BF16_BF16` | VOP3 (614/615 on gfx11+) | `dot12/9-insts` | no | no | no | no | no | no (gfx11+ only) |
| `V_FMAC_F32`, `V_XNOR_B32` (`dl-insts`) | VOP2 (43 / 30) | `dl-insts` | yes | yes | yes | yes | yes | yes |
| `V_PK_FMAC_F16` | VOP2 | - | yes | yes | yes | yes | yes | yes |
| `V_FMA_MIX{,LO,HI}_F16` | VOP3P | - | yes | yes | yes | yes | yes | yes |
| `V_FMAC_LEGACY_F32`, `V_FMA_LEGACY_F32` | VOP2/VOP3 | `GFX10_3Insts` | no | yes | no | no | no | yes |
| `V_PERM_B32` (op 836, identical in RDNA 1 & 2 XML) | VOP3 | - | yes | yes | yes | yes | yes | yes |
| `V_PERMLANE16/X16_B32` | VOP3 | - | yes | yes | yes | yes | yes | yes |
| `V_MAD_F32`, `V_MAC_F32`, `V_MADMK/MADAK_F32` | VOP2/VOP3 | removed in gfx10.3 | **yes** | no | yes | yes | yes | no (use FMA/FMAC) |
| WMMA / MFMA / matrix cores | - | - | no | no | no | no | no | no |
| BVH ray-tracing (`IMAGE_BVH_INTERSECT_RAY`) | MIMG | `bvh-insts` | no | yes | no | no | no | yes (gfx1013/gfx103x only) |
| `GLOBAL_ATOMIC_CSUB`, `GLOBAL_LOAD/STORE_DWORD_ADDTID` | FLAT_GLBL | gfx10.3 / GFX10_BEncoding | no | yes | no | no | no | yes |

Key points for `hix2` kernels:
- **`v_dot2_f32_f16` and `v_dot4_i32_i8` (`sdot4`) exist on gfx1011/gfx1012 per LLVM, but NOT on gfx1010.** A kernel compiled `-mcpu=gfx1030` therefore may run on BC-160 *only if* the extra gfx1030 instructions (`v_fmac_legacy`, BVH, CSUB, ADDTID, V_MAD_* removal) are not emitted and the code object's `EF_AMDGPU_MACH` matches; ROCm will refuse a gfx1030 code object on a gfx1011 device (distinct ISA target), so build a separate `gfx1011` object (`-mcpu=gfx1011`).
- LLVM's `gfx10-1-generic` target intentionally **excludes** every `v_dot*` opcode (the AMDGPUUsage note lists `v_dot4_i32_i8, v_dot8_i32_i4, v_dot2_i32_i16, v_dot2_u32_u16, v_dot2c_f32_f16, v_dot4c_i32_i8, v_dot4_u32_u8, v_dot8_u32_u4, v_dot2_f32_f16` as unavailable there), so use a specific `gfx1011`/`gfx1012` target, not the generic one.
- **`v_dot8`** here = `V_DOT8_I32_I4` / `V_DOT8_U32_U4` (8 x 4-bit). There is no `v_dot8` on gfx1010 and no 4-bit mixed-sign (`IU4`) form on any gfx10.
- **gfx1030 vs gfx1011 delta:** gfx1030 adds nothing dot-related; its additions are `V_FMAC_LEGACY_F32`/`V_FMA_LEGACY_F32`, BVH, CSUB, ADDTID and the removal of `V_MAD_F32`/`V_MAC_F32`/`V_MADMK/MADAK`, 1024-byte LDS allocation granularity (vs 512), different max waves/EU (16 vs 20), and removal of the gfx101x erratum workarounds.

### DPP / SDWA / swizzle (all gfx10.1)
- Encodings present in the RDNA 1 XML: `VOP{1,2}_VOP_DPP16`, `VOP{1,2}_VOP_DPP8`, `VOP{1,2,C}_VOP_SDWA`, `VOP2_VOP_SDWA_SDST_ENC`, `VOPC_VOP_SDWA_SDST_ENC` (same set as RDNA 2). `DS_SWIZZLE_B32` and `DS_BPERMUTE_B32`/`DS_PERMUTE_B32` exist. `V_PERMLANE16_B32`/`V_PERMLANEX16_B32` exist (same opcodes as RDNA 2 in XML: see section 1).
- DPP16 / DPP8 are VOP1/VOP2/VOPC-only prefixes; **VOP3P (so `v_dot2_f32_f16`/`v_dot4_i32_i8`) has no DPP form** on gfx10 (the RDNA 3 XML adds `VOP3P_VOP_DPP*`). Cross-lane operands for dots therefore need a separate `v_mov_b32_dpp`, `DS_SWIZZLE`, or `v_permlane16`.
- Check the PDF chapters "6.8 Sub-Dword Addressing (SDWA)" and the DPP8/DPP16 encoding sections (12.19.2 / 13.3.7-13.3.10) for field layouts.

### Wave32 vs Wave64
- Hardware executes wave32 natively; wave64 VALU ops issue as two passes (RDNA 1 PDF section 2.1; either half is skipped if its EXEC half is zero, except scalar-returning VALU ops). Both sizes work for all operations; the upper half of EXEC/VCC is ignored in wave32.
- AMDGPUUsage lists for gfx1010-1013: default `wavefrontsize64` **off** in compiled code objects is the LLVM default for gfx10 (wave32); features `cumode`, `wavefrontsize64`, `xnack` are the toggles. Same switches as gfx1030. `hix2` requires `wave=32` for `kernels/check_isa.py`; no change needed for gfx1011.
- WGP (128 kB LDS) vs CU mode: same as RDNA 2.

## 4. RDNA 1 (`gfx1010/1011/1012`) vs RDNA 2 (`gfx1030`) Architecture & Hazard Delta for `hix2`

| Area | RDNA 1 (`gfx101x`) | RDNA 2 (`gfx1030`) | Impact in `hix2` |
| --- | --- | --- | --- |
| Dot product (FP16/INT8/INT4) | gfx1010: none. gfx1011/1012: dot1,2,5,6,7,10 (LLVM) | dot1,2,5,6,7,10 | BC-160 can use `v_dot2_f32_f16` + `sdot4` like gfx1030 with a `gfx1011` build; no `dot8-insts` anywhere |
| Float MAD | `V_MAD_F32`, `V_MAC_F32`, `V_MADMK/MADAK_F32` present | removed; `V_FMAC_LEGACY_F32`, `V_FMA_LEGACY_F32` added | Compiler picks; avoid inline asm `v_mad_f32` |
| Memory ops | `GLOBAL_{LOAD,STORE}_DWORD*`, `BUFFER_*`, `S_LOAD_DWORD*` (`S_ATOMIC_ADD` absent in XML, as in RDNA 2) | same, plus `GLOBAL_ATOMIC_CSUB`, `*_DWORD_ADDTID` | Existing `global_*` inline asm (P2P, doorbell) assembles for gfx1011 |
| Scalar memory | `S_SCRATCH_LOAD_DWORD{,X2,X4}`, `S_ATC_PROBE*`, `S_GET_WAVEID_IN_WORKGROUP`, `S_WAIT_IDLE` exist (LLVM: scalar flat scratch, scalar stores/atomics enabled via `FeatureScalarStores`/`ScalarAtomics`) | those opcodes removed from XML | Do not rely on them; `S_MEMREALTIME` exists in both |
| Wait counters | `S_WAITCNT` + `S_WAITCNT_VSCNT` (also `S_WAITCNT_DEPCTR`, `_VMCNT` etc. pseudo forms in XML) | same | Unchanged `s_waitcnt`/`vscnt` sequences |
| LDS allocation granularity | 512 B (`LDSAllocGranularity512`) | 1024 B | LDS occupancy math in `build.zig`/`check_isa.py` must use 512 for gfx101x |
| Max waves per EU | 20 (`MaxWavesPerEU20`) | 16 | Occupancy ceilings differ; VGPR budget table (`<=128` VGPR for >=2 waves/SIMD from the repo rules) should be re-derived |
| Known errata (LLVM hazard features, gfx101x only) | `VcmpxPermlaneHazard`, `VMEMtoScalarWriteHazard`, `SMEMtoVectorWriteHazard`, `InstFwdPrefetchBug`, `VcmpxExecWARHazard`, `LdsBranchVmemWARHazard`, `NSAtoVMEMBug`, `NSAClauseBug`, `Offset3fBug`, `FlatSegmentOffsetBug`, `NegativeUnalignedScratchOffsetBug`, `LDSMisalignedBug` | not present on gfx1030 (except VcmpxPermlaneHazard-class items fixed) | Hand-written asm in `kernels/hip` (mega_grid_sync, doorbell_ping) needs `s_waitcnt_depctr`/NOP guards after `v_cmpx` before `v_permlane*` and around LDS+branch+VMEM sequences; the compiler inserts them for `-mcpu=gfx1011` but raw inline asm does not |
| Instruction clauses | `S_CLAUSE`, mixed load/store clauses enabled (`MixedLoadStoreClauses`) | same ISA | n/a |
| Ray tracing | none | BVH intrinsics (gfx1013 APU has them too) | n/a |
| Matrix cores | none | none | VALU dot only on both |
| Scratch / flat | absolute flat scratch, `FlatSegmentOffsetBug` | no bug | Avoid negative unaligned scratch offsets on gfx101x |

The exact wait-state counts for each hazard are in LLVM `GCNHazardRecognizer.cpp` (not fetched here); AMD's RDNA 1 PDF only states "Inserting S_NOP is never required to achieve correct operation" (section 4.5) and defers to compiler-inserted hazards.

## 5. BC-160 (Navi 12, `gfx1011`) Hardware / HBM2 / KFD / ROCm Profile

Sources are web listings (not AMD documents); **unverified numbers are marked.**

| Item | Value | Confidence |
| --- | --- | --- |
| Product | XFX/AMD BC-160 crypto-mining card (Navi 12, "Radeon Pro V520 / 5600M" silicon, 7 nm) | multiple press sources |
| LLVM target | `gfx1011` (`amdgpu10.11`); AMDGPUUsage product list names Radeon Pro V520 and Radeon Pro 5600M for gfx1011 | AMDGPUUsage (local `specs/AMDGPUUsage.html`) |
| Compute | 36 CU (18 WGP) / 2304 SP reported for BC-160; full Navi 12 is 40 CU / 2560 SP (Pro 5600M); V520 listed 2304 SP | **press conflict, treat 36 CU as likely** |
| Memory | 8 GB HBM2, 2048-bit (2 stacks), V520 peak 512 GB/s (AMD page) | AMD V520 page; BC-160 clocks unverified |
| Clocks / power | V520 base 1000 / boost 1600 MHz (wiki); BC-160 power ~120-150 W reported; V520 TDP 225 W listed | **unverified, sources disagree** |
| Display / graphics | none on BC-160 (compute/mining board, no outputs) | press reports |
| ROCm | Not an officially supported ROCm GPU in the ROCm spec tables I could reach; LLVM/ROCm compiler targets `gfx1011`; running needs `HSA_OVERRIDE_GFX_VERSION` only if the stack lacks a gfx1011 runtime (kernel-mode KFD does enumerate gfx10.1 devices on recent `amdgpu`) | **not verified; test on hardware** |
| Kernel driver | `amdgpu` + KFD; gfx10.1 uses mmhub v2.0 / GFX10 UTCL2 like gfx1030 | by architecture, untested |
| hix2 constraints | `gfx1011` has HBM2 (higher bandwidth, lower capacity); PCIe P2P/BAR and VRAM sizing differ from V620 (32 GB GDDR6). Never use `gfx1030` code objects; add a `-mcpu=gfx1011` build target and a gfx101x hazard review before enabling | design note |

### Suggested next steps (not done here)
1. Verify on real gfx1011 hardware: assemble `v_dot2_f32_f16`/`v_dot4_i32_i8` with `clang -mcpu=gfx1011` and `llvm-mc`, then run a probe kernel.
2. Pull `GCNHazardRecognizer.cpp` gfx10.1 hazard rules and add exact NOP counts to section 4.

## 6. VCN (Video Core Next) and Cache Hierarchy (BC-160 / Navi 12 vs V620)

### VCN
| Item | gfx1011 (Navi 12) | gfx1030 (Navi 21, V620) | Source |
| --- | --- | --- | --- |
| VCN generation | **VCN 2.0** (introduced with RDNA 1 / Renoir) | VCN 3.0 | [Wikipedia: Video Core Next](https://en.wikipedia.org/wiki/Video_Core_Next); AMD AMF table lists V520 / Navi12 as VCN 2.0, 1 instance |
| Codecs | Same feature set as VCN 1.0: H.264 + HEVC enc/dec, VP9 decode, up to 8K; no AV1; no H.264 B-frame encode (added in VCN 3.0) | H.264 (with B-frames), HEVC enc/dec, VP9 + **AV1 decode** (8/10-bit up to 8K; only Navi 24 / VCN 3.0.33 omitted AV1) | Wikipedia |
| BC-160 availability | **Unverified.** BC-160 is a headless mining board. The Linux `amdgpu` driver has a "disable VCN for Navi12 SKU" patch for headless SKUs, so VCN is likely absent/disabled on this board | [amd-gfx patch thread](https://lists.freedesktop.org/archives/amd-gfx/2021-February/059664.html) (not read in full) |

VCN is a fixed-function block outside the shader ISA (no relation to `hix2` compute kernels). Irrelevant to inference unless we want hardware video decode for the vision path; check `/sys/class/drm/card*/device` and `dmesg | grep -i vcn` on real hardware before relying on it.

### Caches
| Level | gfx1012 (RDNA 1 row in ROCm table; Navi 12 not listed) | gfx1030 (V620) |
| --- | --- | --- |
| L0 vector / scalar / instruction (per CU) | 16 / 16 / 32 KiB | 16 / 16 / 32 KiB |
| Graphics L1 (per shader array) | 128 KiB | 128 KiB |
| L2 | **4 MiB** | 4 MiB |
| **Infinity Cache / L3** | **None** (no column/entry for RDNA 1; Infinity Cache debuts in RDNA 2) | **128 MiB** |
| LDS | 128 KiB per WGP | 128 KiB per WGP |

Source: [ROCm GPU architecture specs](https://rocm.docs.amd.com/en/docs-7.0.0/reference/gpu-arch-specs.html) (rows gfx1012 and V620). **BC-160 / Navi 12 itself is not in that table**; I assume it matches Navi 10/14-class RDNA 1 (L2 4 MiB), but its exact L2 is unconfirmed. Confirm on hardware via `rocminfo` (cache sizes) or KFD `/sys/class/kfd/kfd/topology/nodes/*/caches`.

**Implication for hix2:** peak DRAM bandwidth is the same on both: ~512 GB/s (V520 HBM2, 2048-bit; V620 32 GB GDDR6, 256-bit, from memory, not re-checked against a source here). The gap is capacity (8 GB vs 32 GB) and the last-level cache: V620's 128 MiB Infinity Cache gives it higher *effective* bandwidth on working sets that fit in it (KV tiles, small expert weights), which gfx1011 does not get. HBM2 may still win on access-pattern efficiency and latency under scattered reads; measure rather than assume. Re-measure bandwidth-bound kernels on gfx1011.
