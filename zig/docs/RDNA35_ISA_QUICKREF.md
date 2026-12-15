# RDNA 3.5 (`gfx115x` / `gfx1151` Strix Halo) Machine-Readable ISA Quick Reference for `hix2`

Generated directly from AMD's official `specs/amdgpu_isa_rdna3_5.xml` (`ArchitectureId=9`, `AMD RDNA 3.5`, Schema `1.1.1`, Release `2026-02-20`) via `tools/query_isa.py --arch rdna35` (sections 1-3), plus hand-written deltas (sections 4-5) sourced from `specs/rdna35-instruction-set-architecture.pdf` (23-July-2024), `specs/AMDGPUUsage.html`, and (where flagged) non-ISA vendor/hardware facts.

## 1. Core `hix2` Instructions

### `V_DOT2_F32_F16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D half-precision float inputs in the single-precision float domain, add a single-precision float value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP8` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)

### `V_DOT2ACC_F32_F16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D half-precision float inputs in the single-precision float domain and accumulate the resulting single-precision float value into the destination vector register.
- **Encoding `ENC_VOP2` (opcode `2`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `VSRC1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)
- **Encoding `VOP2_INST_LITERAL` (opcode `2`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `VSRC1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP8` (opcode `2`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP16` (opcode `2`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)

### `V_DUAL_DOT2ACC_F32_F16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D half-precision float inputs in the single-precision float domain and accumulate the resulting single-precision float value into the destination vector register. The initial value in D is used as S2.
- **Encoding `VOPDXY` (opcode `12`):** `VDSTX` (FMT_NUM_F32, OPR_VGPR, 32b), `SRCX0` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `VSRCX1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)
- **Encoding `VOPDXY_INST_LITERAL` (opcode `12`):** `VDSTX` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `VSRCX1` (FMT_NUM_PK2_F16, OPR_VGPR, 32b)

### `V_DOT4_I32_IU8`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 4-D signed or unsigned 8-bit integer inputs in the signed 32-bit integer domain, add a signed 32-bit integer value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `22`):** `VDST` (FMT_NUM_I32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK4_IU8, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK4_IU8, OPR_SRC, 32b), `SRC2` (FMT_NUM_I32, OPR_SRC, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `22`):** `VDST` (FMT_NUM_I32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK4_IU8, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK4_IU8, OPR_SRC, 32b), `SRC2` (FMT_NUM_I32, OPR_SRC, 32b)

### `V_PERM_B32`
- **Group:** VALU
- **Description:** Permute a 64-bit value constructed from two vector inputs (most significant bits come from the first input) using a per-lane selector from the third input. The lane selector allows each byte of the result to choose from any of the 8 input bytes, perform sign extension or pad with 0/1 bits. Store the result into a vector register.
- **Encoding `ENC_VOP3` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP8` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP16` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)

### `V_PERMLANE16_B32`
- **Group:** VALU
- **Description:** Perform arbitrary gather-style operation within a row (16 contiguous lanes).
- **Encoding `ENC_VOP3` (opcode `603`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SSRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `603`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SSRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC, 32b)

### `V_PERMLANEX16_B32`
- **Group:** VALU
- **Description:** Perform arbitrary gather-style operation across two rows (each row is 16 contiguous lanes).
- **Encoding `ENC_VOP3` (opcode `604`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SSRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `604`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `LITERAL` (FMT_NUM_B32, OPR_SSRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SSRC, 32b)

### `V_PERMLANE64_B32`
- **Group:** VALU
- **Description:** Perform a specific permutation across lanes where the high half and low half of a wave64 are swapped. Performs no operation in wave32 mode.
- **Encoding `ENC_VOP1` (opcode `103`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_B32, OPR_SRC_VGPR, 32b)

### `V_FMA_MIXLO_F16`
- **Group:** VALU
- **Description:** Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of half-precision float and single-precision float values. Convert the result to a half-precision float. Store the result into the low bits of a vector register.
- **Encoding `ENC_VOP3P` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `SRC0` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `LITERAL` (FMT_NUM_B32, OPR_SRC, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP8` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)

### `V_CVT_PK_RTZ_F16_F32`
- **Group:** VALU
- **Description:** Convert two single-precision float inputs to a packed half-precision float value using round toward zero semantics (ignore the current rounding mode), and store the result into a vector register.
- **Encoding `ENC_VOP2` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_INST_LITERAL` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP8` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP16` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `ENC_VOP3` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP8` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP16` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)

### `V_EXP_F32`
- **Group:** VALU
- **Description:** Calculate 2 raised to the power of the single-precision float input and store the result into a vector register.
- **Encoding `ENC_VOP1` (opcode `37`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP1_INST_LITERAL` (opcode `37`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP1_VOP_DPP8` (opcode `37`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP1_VOP_DPP16` (opcode `37`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `ENC_VOP3` (opcode `421`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `421`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP8` (opcode `421`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP3_VOP_DPP16` (opcode `421`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b)

### `DS_BPERMUTE_B32`
- **Group:** VMEM
- **Description:** Backward permute. This does not access LDS memory and may be called even if no LDS memory is allocated to the wave. It uses LDS hardware to implement an arbitrary swizzle across threads in a 32-lane wavefront (in Wave64 mode it operates independently on each 32-lane half and cannot gather across halves, e.g., lane 32 from lane 0).
- **Encoding `ENC_DS` (opcode `179`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `DATA0` (FMT_NUM_B32, OPR_VGPR, 32b)

### `DS_SWIZZLE_B32`
- **Group:** VMEM
- **Description:** Dword swizzle, no data is written to LDS memory.
- **Encoding `ENC_DS` (opcode `53`):** `VDST` (FMT_NUM_B32, OPR_VGPR, 32b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b)

### `DS_LOAD_B128`
- **Group:** VMEM
- **Description:** Load 128 bits of data from a data share into a vector register.
- **Encoding `ENC_DS` (opcode `255`):** `VDST` (FMT_NUM_B128, OPR_VGPR, 128b), `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `-` (FMT_NUM_B128, OPR_DSMEM, 128b)

### `DS_STORE_B128`
- **Group:** VMEM
- **Description:** Store 128 bits of data from a vector input register into a data share.
- **Encoding `ENC_DS` (opcode `223`):** `ADDR` (FMT_NUM_B32, OPR_VGPR, 32b), `DATA0` (FMT_NUM_B128, OPR_VGPR, 128b), `-` (FMT_NUM_B128, OPR_DSMEM, 128b)

### `GLOBAL_LOAD_B128`
- **Group:** VMEM
- **Description:** Load 128 bits of data from the global aperture into a vector register.
- **Encoding `ENC_FLAT_GLOBAL` (opcode `23`):** `VDST` (FMT_ANY, OPR_VGPR, 128b), `ADDR` (FMT_ANY, OPR_VGPR, 64b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b)

### `GLOBAL_LOAD_B32`
- **Group:** VMEM
- **Description:** Load 32 bits of data from the global aperture into a vector register.
- **Encoding `ENC_FLAT_GLOBAL` (opcode `20`):** `VDST` (FMT_ANY, OPR_VGPR, 32b), `ADDR` (FMT_ANY, OPR_VGPR, 64b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B32, OPR_GPUMEM, 32b)

### `GLOBAL_STORE_B64`
- **Group:** VMEM
- **Description:** Store 64 bits of data from vector input registers into the global aperture.
- **Encoding `ENC_FLAT_GLOBAL` (opcode `27`):** `ADDR` (FMT_ANY, OPR_VGPR, 64b), `DATA` (FMT_ANY, OPR_VGPR, 64b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B64, OPR_GPUMEM, 64b)

### `GLOBAL_STORE_B32`
- **Group:** VMEM
- **Description:** Store 32 bits of data from vector input registers into the global aperture.
- **Encoding `ENC_FLAT_GLOBAL` (opcode `26`):** `ADDR` (FMT_ANY, OPR_VGPR, 64b), `DATA` (FMT_ANY, OPR_VGPR, 32b), `SADDR` (FMT_ANY, OPR_SREG, 64b), `-` (FMT_NUM_B32, OPR_GPUMEM, 32b)

### `BUFFER_LOAD_B128`
- **Group:** VMEM
- **Description:** Load 128 bits of data from a buffer surface into a vector register.
- **Encoding `ENC_MUBUF` (opcode `23`):** `VDATA` (FMT_ANY, OPR_VGPR, 128b), `VADDR` (FMT_ANY, OPR_VGPR, 64b), `SRSRC` (FMT_RSRC_SCRATCH, OPR_SREG, 128b), `SOFFSET` (FMT_ANY, OPR_SREG_M0_INL, 32b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b)

### `S_LOAD_B128`
- **Group:** SMEM
- **Description:** Load 128 bits of data from the scalar memory into a scalar register.
- **Encoding `ENC_SMEM` (opcode `2`):** `SDATA` (FMT_ANY, OPR_SREG, 128b), `SBASE` (FMT_BUF, OPR_SREG, 64b), `SOFFSET` (FMT_NUM_B32, OPR_SMEM_OFFSET, 32b), `-` (FMT_NUM_B128, OPR_GPUMEM, 128b)

### `S_WAITCNT`
- **Group:** WAVE_CONTROL
- **Description:** Wait for the counts of outstanding local data share, vector memory and export instructions to be at or below the specified levels.
- **Encoding `ENC_SOPP` (opcode `9`):** `SIMM16` (FMT_NUM_B16, OPR_WAITCNT, 16b)

### `S_WAITCNT_VSCNT`
- **Group:** WAVE_CONTROL
- **Description:** Wait for the VSCNT counter to be at or below the specified level. The VSCNT counter tracks the number of outstanding vector memory stores and atomics that do not return data. This counter is not used in 'all-in-order' mode.
- **Encoding `ENC_SOPK` (opcode `24`):** `SDST` (FMT_NUM_B32, OPR_SDST_NULL, 32b), `SIMM16` (FMT_NUM_B16, OPR_SIMM16, 16b)

### `S_WAITCNT_DEPCTR`
- **Group:** WAVE_CONTROL
- **Description:** Wait for one or more ALU-centric counters to fall below specified values. Used in expert scheduling mode.
- **Encoding `ENC_SOPP` (opcode `8`):** `SIMM16` (FMT_NUM_B16, OPR_WAITCNT_DEPCTR, 16b)

### `S_DELAY_ALU`
- **Group:** WAVE_CONTROL
- **Description:** Insert delay between dependent SALU/VALU instructions.
- **Encoding `ENC_SOPP` (opcode `7`):** `SIMM16` (FMT_NUM_B16, OPR_DELAY, 16b)

### `S_BARRIER`
- **Group:** BRANCH
- **Description:** Synchronize waves within a threadgroup.
- **Encoding `ENC_SOPP` (opcode `61`):** 

### `S_SENDMSG_RTN_B64`
- **Group:** MESSAGE
- **Description:** Send a message to upstream control hardware.
- **Encoding `ENC_SOP1` (opcode `77`):** `SDST` (FMT_NUM_B64, OPR_SDST, 64b), `SSRC0` (FMT_NUM_B32, OPR_SENDMSG_RTN, 32b)

## 2. RDNA 3.5 WMMA & BF16 Instructions (Future `hix2` Compute Roadmap)

### `V_WMMA_F32_16X16X16_F16`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `64`):** `VDST` (FMT_WMMA_DC_16X16_F32, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_F16, OPR_SRC_VGPR, 256b), `SRC1` (FMT_WMMA_AB_16X16_F16, OPR_SRC_VGPR, 256b), `SRC2` (FMT_WMMA_DC_16X16_F32, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_WMMA_F32_16X16X16_BF16`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `65`):** `VDST` (FMT_WMMA_DC_16X16_F32, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_BF16, OPR_SRC_VGPR, 256b), `SRC1` (FMT_WMMA_AB_16X16_BF16, OPR_SRC_VGPR, 256b), `SRC2` (FMT_WMMA_DC_16X16_F32, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_WMMA_F16_16X16X16_F16`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `66`):** `VDST` (FMT_WMMA_DC_16X16_F16, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_F16, OPR_SRC_VGPR, 256b), `SRC1` (FMT_WMMA_AB_16X16_F16, OPR_SRC_VGPR, 256b), `SRC2` (FMT_WMMA_DC_16X16_F16, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_WMMA_BF16_16X16X16_BF16`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `67`):** `VDST` (FMT_WMMA_DC_16X16_BF16, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_BF16, OPR_SRC_VGPR, 256b), `SRC1` (FMT_WMMA_AB_16X16_BF16, OPR_SRC_VGPR, 256b), `SRC2` (FMT_WMMA_DC_16X16_BF16, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_WMMA_I32_16X16X16_IU8`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `68`):** `VDST` (FMT_WMMA_DC_16X16_I32, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_IU8, OPR_SRC_VGPR, 128b), `SRC1` (FMT_WMMA_AB_16X16_IU8, OPR_SRC_VGPR, 128b), `SRC2` (FMT_WMMA_DC_16X16_I32, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_WMMA_I32_16X16X16_IU4`
- **Group:** VALU
- **Description:** Multiply the 16x16 matrix in the first input by the 16x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.
- **Encoding `ENC_VOP3P` (opcode `69`):** `VDST` (FMT_WMMA_DC_16X16_I32, OPR_VGPR, 256b), `SRC0` (FMT_WMMA_AB_16X16_IU4, OPR_SRC_VGPR, 64b), `SRC1` (FMT_WMMA_AB_16X16_IU4, OPR_SRC_VGPR, 64b), `SRC2` (FMT_WMMA_DC_16X16_I32, OPR_SRC_VGPR_OR_INLINE, 256b)

### `V_DOT2_F32_BF16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D BF16 float inputs in the single-precision float domain, add a single-precision float value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP8` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)

### `V_DOT2_BF16_BF16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D BF16 float inputs, add the third input and store the result into a vector register.
- **Encoding `ENC_VOP3` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `SRC0` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_INST_LITERAL` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `LITERAL` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_VOP_DPP8` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_VOP_DPP16` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)

### `V_DUAL_DOT2ACC_F32_BF16`
- **Group:** VALU
- **Description:** Dot product of packed brain-float values, accumulate with destination. The initial value in D is used as S2.
- **Encoding `VOPDXY` (opcode `13`):** `VDSTX` (FMT_NUM_F32, OPR_VGPR, 32b), `SRCX0` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `VSRCX1` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b)
- **Encoding `VOPDXY_INST_LITERAL` (opcode `13`):** `VDSTX` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `VSRCX1` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b)

## 3. Key Encoding Bitfields (`GLC` / `SLC` / `DLC`, `VOP3P`, `VOPD`, `DPP`, `MUBUF`, `SMEM`)

### `ENC_FLAT_GLOBAL` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `ADDR` | 32 | 8 | Source flat address VGPR. |
| `DATA` | 40 | 8 | Source data. |
| `DLC` | 13 | 1 | If set, operation is L1-coherent (synced between WGPs in a shader engine). |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 14 | 1 | If set, operation is globally coherent. Ignored for STORE operations. |
| `OFFSET` | 0 | 13 | 13-bit signed offset. |
| `OP` | 18 | 7 | Opcode. |
| `SADDR` | 48 | 7 | Addr/offset SGPR. |
| `SEG` | 16 | 2 | Subencoding to specify flat, scratch or global operation. |
| `SLC` | 15 | 1 | System Level Coherent. |
| `SVE` | 55 | 1 | Used to indicate which addressing mode is in use for SCRATCH opcodes. In conjunction with SADDR determines which of 4 addressing modes are in use for SCRATCH. |
| `VDST` | 56 | 8 | Destination VGPR. |

### `ENC_MUBUF` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `DLC` | 13 | 1 | If set, operation is L1-coherent (synced between WGPs in a shader engine). |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 14 | 1 | If set, operation is globally coherent. Ignored for STORE operations. |
| `IDXEN` | 55 | 1 | If set, send VADDR as an index. If unset, treat the index as zero. |
| `OFFEN` | 54 | 1 | If set, send VADDR (or VADDR+1 if IDXEN=1) as an offset. |
| `OFFSET` | 0 | 12 | Unsigned byte offset. |
| `OP` | 18 | 8 | Opcode. |
| `SLC` | 12 | 1 | System Level Coherent. |
| `SOFFSET` | 56 | 8 | Scalar GPR containing an unsigned byte offset, or NULL to disable. |
| `SRSRC` | 48 | 5 | Scalar GPR that specifies the resource constant, in units of 4 SGPRs. |
| `TFE` | 53 | 1 | Texture Fail Enable (for partially resident textures). |
| `VADDR` | 32 | 8 | Address source - may carry an offset or an index. |
| `VDATA` | 40 | 8 | Vector GPR to read/write result to. |

### `ENC_VOP3P` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `CLAMP` | 15 | 1 | If set, clamp or signal on output. VCMP instructions enable signaling-compare. For floating point outputs, clamp to [0.0, 1.0]. For signed integer outputs, clamp to [MIN_INT, MAX_INT]. For unsigned integer outputs, clamp to [0, MAX_UINT]. Applied after output modifier. See OPF_NOCLAMP for a list of instructions that do not support clamping or signaling. |
| `ENCODING` | 24 | 8 | Encoding. |
| `NEG` | 61 | 3 | If NEG[N] set, take the floating-point negation of the N'th input LOW OPERATION. See OPF_NONEG for a list of instructions that do not support negation. |
| `NEG_HI` | 8 | 3 | If NEG_HI[N] set, take the floating-point negation of the N'th input HIGH OPERATION. See OPF_NONEG for a list of instructions that do not support negation. |
| `OP` | 16 | 7 | Opcode. |
| `OP_SEL` | 11 | 3 | OP_SEL[N] determines if lower [15:0] or upper [31:16] bits are selected for the N'th source for the LOW OPERATION. 0 selects the lower order bits and 1 selects the higher order bits. |
| `OP_SEL_HI` | 59, 14 | 2, 1 | OP_SEL_HI[N] determines if lower [15:0] or upper [31:16] bits are selected for the N'th source for the HIGH OPERATION. 0 selects the lower order bits and 1 selects the higher order bits. |
| `SRC0` | 32 | 9 | First source operand for instruction. |
| `SRC1` | 41 | 9 | Second source operand for instruction. |
| `SRC2` | 50 | 9 | Third source operand for instruction. |
| `VDST` | 0 | 8 | Destination operand for instruction. |

### `VOPDXY` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `ENCODING` | 26 | 6 | Encoding. |
| `OPX` | 22 | 4 | Opcode X. |
| `OPY` | 17 | 5 | Opcode Y. |
| `SRCX0` | 0 | 9 | First source for opcode X. |
| `SRCY0` | 32 | 9 | First source for opcode Y. |
| `VDSTX` | 56 | 8 | Destination for opcode X. |
| `VDSTY` | 49 | 7 | Destination for opcode Y. Bits [7:1] are stored in this field and bit 0 is ~VDSTX[0]. |
| `VSRCX1` | 9 | 8 | Second source for opcode X. |
| `VSRCY1` | 41 | 8 | Second source for opcode Y. |

### `VOP1_VOP_DPP16` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `BANK_MASK` | 56 | 4 | Bank enable mask. If bit N is set, then lanes[4*N:4*N+3, 4*N+16:4*N+19, 4*N+32:4*N+35, 4*N+48:4*N+51] are enabled. |
| `BOUND_CTRL` | 51 | 1 | Specifies behaviour when shared data is invalid. 0: set write-enable on the affected lane to zero. 1: set source data for the affected lane to zero. |
| `DPP_CTRL` | 40 | 9 | Data-parallel primitive control. |
| `ENCODING` | 25 | 7 | Encoding. |
| `FI` | 50 | 1 | If true, reads GPRs when fetching data from an inactive lane (Fetch Inactive mode). If false, reads ZERO when fetching data from an inactive lane. |
| `OP` | 9 | 8 | Opcode. |
| `ROW_MASK` | 60 | 4 | Row enable mask. If bit N is set, then lanes[16*N:16*N+15] are enabled. |
| `SRC0` | 0 | 9 | First source operand for instruction. |
| `SRC0_ABS` | 53 | 1 | If true, take the floating-point absolute value of src0. Note: this field is ignored when DPP is used in VOP3/VOP3P encodings; use the fields provided by those encodings instead. |
| `SRC0_NEG` | 52 | 1 | If true, take the floating-point negation of src0. Note: this field is ignored when DPP is used in VOP3/VOP3P encodings; use the fields provided by those encodings instead. |
| `SRC1_ABS` | 55 | 1 | If true, take the floating-point absolute value of src1. Note: this field is ignored when DPP is used in VOP3/VOP3P encodings; use the fields provided by those encodings instead. |
| `SRC1_NEG` | 54 | 1 | If true, take the floating-point negation of src1. Note: this field is ignored when DPP is used in VOP3/VOP3P encodings; use the fields provided by those encodings instead. |
| `VDST` | 17 | 8 | Destination operand for instruction. |
| `VSRC0` | 32 | 8 | VGPR address for first source operand. |

### `VOP1_VOP_DPP8` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `ENCODING` | 25 | 7 | Encoding. |
| `LANE_SEL_0` | 40 | 3 | Specify which lane to read from for first lane in the 8-lane group. |
| `LANE_SEL_1` | 43 | 3 | Specify which lane to read from for second lane in the 8-lane group. |
| `LANE_SEL_2` | 46 | 3 | Specify which lane to read from for third lane in the 8-lane group. |
| `LANE_SEL_3` | 49 | 3 | Specify which lane to read from for fourth lane in the 8-lane group. |
| `LANE_SEL_4` | 52 | 3 | Specify which lane to read from for fifth lane in the 8-lane group. |
| `LANE_SEL_5` | 55 | 3 | Specify which lane to read from for sixth lane in the 8-lane group. |
| `LANE_SEL_6` | 58 | 3 | Specify which lane to read from for seventh lane in the 8-lane group. |
| `LANE_SEL_7` | 61 | 3 | Specify which lane to read from for eighth lane in the 8-lane group. |
| `OP` | 9 | 8 | Opcode. |
| `SRC0` | 0 | 9 | First source operand for instruction. |
| `VDST` | 17 | 8 | Destination operand for instruction. |
| `VSRC0` | 32 | 8 | VGPR address for first source operand. |

### `ENC_SMEM` (64-bit)

| Field | Offset | Width | Description |
| --- | ---: | ---: | --- |
| `DLC` | 13 | 1 | If set, operation is L1-coherent (synced between WGPs in a shader engine). |
| `ENCODING` | 26 | 6 | Encoding. |
| `GLC` | 14 | 1 | If set, operation is globally coherent. |
| `OFFSET` | 32 | 21 | Specifies a 21-bit SIGNED BYTE offset aligned to one DWORD. Negative offsets only work with instructions that use a raw 64-bit pointer in SBASE; when using a buffer descriptor, any negative offset results in MEMVIOL. |
| `OP` | 18 | 8 | Opcode. |
| `SBASE` | 0 | 6 | Bits [6:1] of an SGPR pair carrying a base address or buffer descriptor (SBASE has an implied LSB of zero). When providing a buffer descriptor, only the BASE, STRIDE and NUM_RECORDS fields are used for scalar instructions. The low-order bits are in the first SGPR. |
| `SDATA` | 6 | 7 | Destination operand for instruction. |
| `SOFFSET` | 57 | 7 | If not set to SQ_NULL: Specifies an SGPR address that supplies an UNSIGNED BYTE offset aligned to one DWORD for the memory operation (see enumeration). If set to SQ_NULL: not used in the address calculation. |

## 4. New in RDNA 3.5 vs. RDNA 3 (machine-readable XML diff)

Diffing `amdgpu_isa_rdna3.xml` (1148 instructions) against `amdgpu_isa_rdna3_5.xml` (1208 instructions): **no instruction removed, no opcode or encoding changed for any shared instruction, no new encoding formats**. All 60 additions are scalar-side:

| Addition | Instructions | Encodings |
| --- | --- | --- |
| SALU F32/F16 arithmetic | `S_ADD_{F32,F16}`, `S_SUB_*`, `S_MUL_*`, `S_MIN_*`, `S_MAX_*`, `S_FMAC_{F32,F16}`, `S_FMAAK_F32`, `S_FMAMK_F32`, `S_CEIL_*`, `S_FLOOR_*`, `S_TRUNC_*`, `S_RNDNE_*` | `ENC_SOP2` (e.g. `S_ADD_F32` op 64, `S_FMAC_F32` op 71), `ENC_SOP1` |
| SALU float compares (set SCC) | `S_CMP_{EQ,LG,GT,GE,LT,LE,NEQ,NLG,NGT,NGE,NLT,NLE,O,U}_{F32,F16}` | `ENC_SOPC` (e.g. `S_CMP_LT_F32` op 65) |
| SALU conversions | `S_CVT_F32_{I32,U32}`, `S_CVT_{I32,U32}_F32`, `S_CVT_F32_F16`, `S_CVT_HI_F32_F16`, `S_CVT_F16_F32`, `S_CVT_PK_RTZ_F16_F32` | `ENC_SOP1` (e.g. `S_CVT_F32_I32` op 100) |
| Scalar cache probe | `S_ATC_PROBE`, `S_ATC_PROBE_BUFFER` ("probe or prefetch an address into the scalar data cache") | `ENC_SMEM` (op 34) |

Per the RDNA3.5 ISA guide (Scalar Float section): SALU float ops give results identical to the VALU counterparts but **do not support operand modifiers** (abs/neg/omod/clamp); F16 scalar ops use only bits `[15:0]` and zero `[31:16]` of the destination; float SALU ops take 4 cycles vs 2 for other SALU ops; they can raise IEEE exceptions like VALU. Per `AMDGPUUsage.html` these are **not** available on `gfx1100`-`gfx1103`; they are on `gfx1150`/`gfx1151`/`gfx1152`/`gfx1153`/`gfx1154`.

WMMA/BF16/DOT/INT8 are **bit-for-bit the same ISA as RDNA 3** (same opcodes: `V_WMMA_F32_16X16X16_F16` 64, `..._BF16` 65, `V_WMMA_F16_16X16X16_F16` 66, `V_WMMA_BF16_16X16X16_BF16` 67, `V_WMMA_I32_16X16X16_IU8` 68, `..._IU4` 69, `V_DOT2_F32_BF16` 26, `V_DOT2_BF16_BF16` 615, `V_DOT4_I32_IU8` 22; no `SWMMAC`/sparse WMMA, no FP8 - those arrive with RDNA 4). Section 1-3 encodings above are therefore identical to `docs/RDNA3_ISA_QUICKREF.md` except where noted.

## 5. RDNA 3 (`gfx1100`) vs. RDNA 3.5 (`gfx1151` Strix Halo) Delta for `hix2`

Source legend: **[ISA]** = RDNA3.5 ISA PDF / XML; **[LLVM]** = `AMDGPUUsage.html`; **[HW]** = vendor/hardware fact outside the ISA documents (not machine-verified here, confirm on the target before relying on it).

| Area | RDNA 3 `gfx1100` | RDNA 3.5 `gfx1151` | Impact in `hix2` |
| --- | --- | --- | --- |
| Wave size / WGP | Wave32 default (Wave64 optional), WGP = 2 CU = 4 SIMD32, `cumode` selectable [ISA] | Same; ISA guide describes CU = 2 SIMD32, WGP = 2 CU [ISA]. Wave32 `s_waitcnt`/`vscnt`/`depctr` model unchanged | Keep Wave32 kernels; no change to `wave=32` ISA audit rule |
| VGPR file | 1536 VGPRs/SIMD on `gfx1100`/`1101`; alloc gran 24 (Wave32) [ISA 3.3.2.1] | LLVM lists `gfx1151` with `gfx1100`/`1101` under "not all VGPRs can be used" (i.e. the 1536-entry pool) while `gfx1150` is not listed [LLVM]. `kernels/check_isa.py` already includes `gfx1151` in `_RDNA3_LARGE_VGPR_ARCHES` | Reuse the RDNA3 large-pool caps (216/240 VGPR steps); `gfx1150` would be 1024/16 like `gfx1102` |
| LDS | 128 kB per WGP, two 64 kB halves, one per CU; allocations do not wrap or cross halves in CU mode [ISA] | Same [ISA] | Same `ds_load_b128`/`ds_store_b128` tiling budget |
| Scalar float (SALU F32/F16) | Not available [LLVM] | **Available** (60 new `S_*_F32/F16` ops, section 4) [ISA][LLVM] | Optional: uniform scale/softcap math can move off VALU; compiler emits them automatically under `-mcpu=gfx1151`; do not hand-write (4-cycle latency, no modifiers) |
| DPP `src1` as SGPR | Not supported on `gfx1100`-`1103` [LLVM] | Supported [LLVM] | None for current kernels; relevant only for hand-written DPP |
| Matrix / dot ISA | WMMA 16x16x16 (F16/BF16/IU8/IU4), `V_DOT2_F32_BF16`, `V_DOT4_I32_IU8`, `V_DUAL_DOT2ACC_*` | Identical encodings and opcodes (section 4). WMMA scheduling rule unchanged: 1 `V_NOP`/unrelated VALU between WMMAs when the first `D` overlaps the next `A`/`B` [ISA 7.9.1] | Prefill GEMM fast path (`M >= 16`) written for `gfx1100` ports to `gfx1151` unchanged |
| INT8 dot | `V_DOT4_I32_IU8` (`__builtin_amdgcn_sudot4`) | Same | `sdot4_i8()` in `kernels/hip/hix2_rdna.h` takes the RDNA3 path |
| Wall-clock timer | `S_SENDMSG_RTN_B64` | Same (no `S_MEMREALTIME`) | `gpu_wall_clock64()` RDNA3 path |
| Memory mnemonics | `global_{load,store}_b*`, `ds_{load,store}_b128` | Same | `HIX2_RDNA3` inline-asm guards apply |
| Cache coherence bits | `GLC`/`SLC`/`DLC`; `DLC` also steers the MALL when present [ISA] | Same encoding. A MALL (memory-attached last-level cache) is present on Strix Halo [HW], so `DLC` is meaningful rather than ignored | Stream-once weight loads could try `DLC`/`SLC` hints; unmeasured |
| Memory system | Discrete GDDR6 (7900 XTX: 24 GB, ~960 GB/s) [HW] | **Unified memory APU**: GPU shares system LPDDR5X (256-bit, ~256 GB/s peak, up to 128 GB pool on Ryzen AI Max 395; GTT/UMA split set in firmware/kernel) and a 32 MB GPU-side last-level cache (AMD brands it Infinity Cache; one third-party spec list calls it "32 MB MALL"; only one source found, not in AMD's ISA docs) [HW]. CPU L3 is a separate pool (~64 MB across two CCDs per a third-party listing; sources disagree on totals: 64 vs 80 MB including L2) [HW] | Decode is bandwidth-bound at roughly a quarter of 7900 XTX bandwidth; no PCIe P2P/multi-GPU model (the `par1-cs25` TP/rdna_ar machinery does not apply); weights live in system RAM, so mlock/pinning and `hipMalloc` vs. GTT behaviour differ |
| Compute size | 7900 XTX: 96 CU / 48 WGP | Radeon 8060S: 40 CU / 20 WGP [HW] (Radeon 890M on `gfx1150`: 16 CU) | Fewer waves in flight: re-tune occupancy-limited kernels, megakernel grid size, and `hix2_decode_megakernel` `vgpr <= 128` rule is still the target |
| Media (VCN) | VCN 4.0 on Navi31 | **VCN 4.0.6** (Linux kernel `amd-hardware-list-info`: Strix Halo = DCN 3.5.1, GC 11.5.1, VCN 4.0.6, SDMA 6.1.1, MP0 14.0.1); AMF wiki notes AV1 encode works on both VCN instances on Strix Halo (normally one) [HW] | Not ISA-visible; irrelevant to the compute kernels, relevant only to the `--vision` NV12 path if it ever uses hardware decode |
| NPU | None | **Yes: XDNA 2 NPU, 50+ peak TOPS** (AMD spec for Ryzen AI Max+ 395; separate IP block, not part of the GPU/ISA) [HW]. Linux: mainline `accel/amdxdna` driver (`/dev/accel/accel0`, needs matching NPU firmware); one report of the node missing for lack of firmware on kernel 6.18.9 | Not reachable from HIP/`hix2` GPU kernels and not in the RDNA3.5 ISA; relevant only as a possible separate offload target (FastFlowLM/ONNX-style stacks) |
| Compiler / ELF | `-mcpu=gfx1100`, `amdgpu11.00`, ELF `EF_AMDGPU_MACH_AMDGCN_GFX1100` | `-mcpu=gfx1151`, target-id `amdgpu11.51` (processor "Radeon 8060S"; `gfx1150` = Radeon 890M), `EF_AMDGPU_MACH_AMDGCN_GFX1151` = `0x4a`; family `gfx11` (`gfx1100`-`1103`, `1150`-`1154`) shares one feature row [LLVM] | `build.zig` `-Dgpu-arch` accepts only `gfx1030..1036` and `gfx1100..1103` (error text says the same); add `gfx1151` there before targeting it (out of scope for this doc) |
| Hazards | `VALUTransUseHazard` around `v_exp_f32`-class TRANS ops in inline asm; LLVM "codegen pessimizations to work around some hazards specific to some targets within this family" [LLVM] | Same family-level pessimizations apply [LLVM]. The RDNA3.5 ISA guide does not list a changed TRANS/`VA_VDST` rule, so **treat the `gfx1100` rule as still required**: keep `s_waitcnt_depctr depctr_va_vdst(0)` in `hw_exp2_f32()` until measured otherwise [INFERENCE] | No change to `hix2_rdna.h` |
| Dual issue | `VOPD` (`V_DUAL_*`) available | Same | Compiler-driven |

### Bottom line for porting `hix2` to `gfx1151`

1. Every kernel that targets `gfx1100` is ISA-compatible with `gfx1151`; the XML contains no RDNA 3 instruction removed or re-encoded.
2. The only new ISA surface is scalar float + `S_ATC_PROBE`; nothing in the `hix2` hot paths needs it.
3. The real differences are the **memory system** (unified LPDDR5X + MALL, ~256 GB/s, no discrete VRAM) and **CU count** (40 vs 96), which change tuning and the multi-GPU/pinning story, not instruction selection.
4. Verify on hardware before trusting any **[HW]** or **[INFERENCE]** row; they are not in the ISA documents.
