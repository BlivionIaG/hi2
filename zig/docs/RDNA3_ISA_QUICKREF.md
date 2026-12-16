# RDNA 3 (`gfx110x` / `gfx1100`) Machine-Readable ISA Quick Reference for `hix2`

Generated directly from AMD's official `specs/amdgpu_isa_rdna3.xml` (`ArchitectureId=8`, Schema `1.1.1`) via `tools/query_isa.py --arch rdna3`.

## 1. Core `hix2` Instructions

### `V_DOT2_F32_F16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D half-precision float inputs in the single-precision float domain, add a single-precision float value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP8` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)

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
- **Encoding `VOP3_VOP_DPP8` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP16` (opcode `580`):** `VDST` (FMT_NUM_PK4_B8, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_PK4_U8, OPR_SRC, 32b)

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
- **Encoding `VOP3P_VOP_DPP8` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `33`):** `VDST` (FMT_NUM_F16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_B32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_B32, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_B32, OPR_SRC, 32b)

### `V_CVT_PK_RTZ_F16_F32`
- **Group:** VALU
- **Description:** Convert two single-precision float inputs to a packed half-precision float value using round toward zero semantics (ignore the current rounding mode), and store the result into a vector register.
- **Encoding `ENC_VOP2` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_INST_LITERAL` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP8` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP2_VOP_DPP16` (opcode `47`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `ENC_VOP3` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `SRC0` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_INST_LITERAL` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_F32, OPR_SRC, 32b), `SRC1` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3_VOP_DPP8` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_F32, OPR_VGPR, 32b)
- **Encoding `VOP3_VOP_DPP16` (opcode `303`):** `VDST` (FMT_NUM_PK2_F16, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC1` (FMT_NUM_F32, OPR_VGPR, 32b)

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
- **Description:** Backward permute. This does not access LDS memory and may be called even if no LDS memory is allocated to the wave. It uses LDS hardware to implement an arbitrary swizzle across threads in a wavefront.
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
- **Encoding `ENC_SOP1` (opcode `77`):** `SDST` (FMT_NUM_B64, OPR_SDST, 64b), `SSRC0` (FMT_NUM_B32, OPR_SENDMSG, 32b)

## 2. RDNA 3 WMMA & BF16 Instructions (Future `hix2` Compute Roadmap)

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
- **Encoding `VOP3P_VOP_DPP8` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)
- **Encoding `VOP3P_VOP_DPP16` (opcode `26`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC, 32b)

### `V_DOT2_BF16_BF16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D BF16 float inputs, add the third input and store the result into a vector register.
- **Encoding `ENC_VOP3` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `SRC0` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_INST_LITERAL` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `LITERAL` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_VOP_DPP8` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)
- **Encoding `VOP3_VOP_DPP16` (opcode `615`):** `VDST` (FMT_NUM_BF16, OPR_VGPR, 16b), `VSRC0` (FMT_NUM_PK2_BF16, OPR_VGPR, 32b), `SRC1` (FMT_NUM_PK2_BF16, OPR_SRC_VGPR, 32b), `SRC2` (FMT_NUM_BF16, OPR_SRC, 16b)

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

## 4. RDNA 2 (`gfx103x`) vs. RDNA 3 (`gfx110x`) Architecture & Hazard Delta for `hix2`

| Area | RDNA 2 (`gfx103x`) | RDNA 3 (`gfx110x`) | Impact in `hix2` |
| --- | --- | --- | --- |
| VGPR file & granularity | 1024 VGPRs/SIMD, Wave32 alloc gran 16 (`<= 128` for 8w, `<= 256` for 4w/simd) | `gfx1100`/`1101`: 1536 VGPRs/SIMD, Wave32 alloc gran 24 (`<= 192` for 8w, `<= 216` for 7w, `<= 240` for 6w/simd); `gfx1102`/`1103`: 1024 VGPRs/SIMD, gran 16 | Exact pool/granularity occupancy & `.kd` hardware VGPR check in `kernels/check_isa.py`; adjusted RDNA3 caps in `build.zig` (`hix2_prefill_attn_*`: 216, `hix2_hi2_gemv_f16`: 96, `hix2_dspark_mix_rms`: 72) |
| INT8 4-way dot product | `V_DOT4_I32_I8` (`__builtin_amdgcn_sdot4`) | `V_DOT4_I32_IU8` (`__builtin_amdgcn_sudot4`) | Unified via `sdot4_i8()` in `kernels/hip/hix2_rdna.h` |
| Transcendental (`v_exp_f32`) hazard | No `VA_VDST` hazard | `VALUTransUseHazard`: inline-asm TRANS opaque to LLVM scheduler | Emit `s_waitcnt_depctr depctr_va_vdst(0)` inside `hw_exp2_f32()` in `kernels/hip/hix2_rdna.h` |
| Global/LDS memory mnemonics | `global_{load,store}_dword*`, `ds_{read,write}_b128` | Renamed `global_{load,store}_b*`, `ds_{load,store}_b128` | Inline asm in `mega_grid_sync` (`inkling2_megakernel.hip`) & `doorbell_ping.hip` guarded by `HIX2_RDNA3` |
| Wall-clock timer | `S_MEMREALTIME` (SMEM) | `S_SENDMSG_RTN_B64` (`wall_clock64()`) | Unified via `gpu_wall_clock64()` in `kernels/hip/hix2_rdna.h` |
| Wait states & dual-issue | `s_waitcnt`, `s_waitcnt_vscnt` | Adds `S_WAITCNT_DEPCTR`, `S_DELAY_ALU`, `VOPDXY` dual-issue (`V_DUAL_DOT2ACC_F32_*`) | Compiler emits `VOPD` / `S_DELAY_ALU` automatically at `-O3 -mcpu=gfx1100` |
| Matrix cores (`WMMA`) & `BF16` | Scalar/VALU FP16/INT8 only | Wave32 `V_WMMA_{F32,F16,BF16}_16X16X16_*` & `V_WMMA_I32_16X16X16_IU{8,4}`, `V_DOT2_F32_BF16`, `V_DOT2_BF16_BF16` | Candidate fast path for prefill GEMM (`M >= 16`) & native BF16 weights/activations in future `hix2` kernels |

## 5. VCN 4.0 & Cache Hierarchy (`gfx1100` / Navi 31 — RX 7900 XT/XTX, W7800/W7900)

### Cache Hierarchy & L3 / Infinity Cache (MALL)

*(Chiplet architecture: 1× GCD on TSMC 5N + up to 6× MCDs on TSMC 6N.)*

| Level | Size (`gfx1100` / Navi 31) | Line Size | Policy & Notes vs `gfx1030` |
| --- | --- | ---: | --- |
| **LDS (SRAM)** | **64 KiB / CU** (**128 KiB / WGP**) | — | Same 128 KiB/WGP budget (`ds_load_b128` / `ds_store_b128`). |
| **L0 Vector D$** | **32 KiB / CU** | 128 B | **2×** RDNA 2 per-CU capacity. |
| **L0 Scalar D$ / I$** | **16 KiB** sD$ + **32 KiB** I$ / WGP | 64 B | Shared across the 2 CUs in each WGP. |
| **GL1 (per Shader Array)** | **256 KiB / SA** (`12×` = 3 MiB on 96-CU Navi 31) | 128 B | **2×** RDNA 2 per-SA capacity. |
| **GL2 (GPU-wide L2 on GCD)** | **6 MiB** | 128 B | **+50%** over Navi 21 (4 MiB). |
| **L3 / Infinity Cache (MALL)** | **96 MiB** (7900 XTX / W7900: `6× 16 MiB` MCDs); **80 MiB** (7900 XT: 5 MCDs); **64 MiB** (W7800: 4 MCDs) | 64 B | 2nd-gen Infinity Cache across MCD chiplets; halved slice block size doubles bank parallelism vs RDNA 2. |
| **GDDR6 VRAM** | 384-bit (7900 XTX: 24 GiB, **960 GB/s**; W7900: 48 GiB, **864 GB/s**); 256-bit (W7800: 32 GiB, **576 GB/s**) | — | Nearly 2× Navi 21 raw DRAM bandwidth on 7900 XTX compensates for smaller LLC capacity. |

**ISA Cache-Control Bits (`GLC` / `SLC` / `DLC`):**
- **`GLC`:** For loads/stores, `GLC=1` selects device scope and forces L0/GL1 misses down to GL2. For atomics, `GLC=1` instead controls whether the instruction returns the previous value.
- **`SLC`:** Controls GL2 allocation/coherency on RDNA 3 (streaming policy hint for `SLC=1`).
- **`DLC`:** Directly steers the **MALL (Infinity Cache)** (`noalloc` / streaming hint on loads), letting shaders deprioritize cold single-pass MoE weight streams so they are less likely to evict hot KV tiles or dense layers out of the 64–96 MiB Infinity Cache.

### VCN 4.0 Hardware Media Engine

*(Verified against `src/hal/vcn.zig` and RX 7900 XTX `gfx1100` hardware qualification in PR #3.)*

- **IP & Instances:** **VCN 4.0** (`vcn_v4_0`, `jpeg_v4_0`), **2 physical VCN instances** on Navi 31.
- **DRM Queue Model (`amdgpu`):** **Unified Queue** (`vcn_dec_rings == 0`; both decode & encode submit through **`AMDGPU_HW_IP_VCN_ENC`** — detected by `isUnifiedQueue()` in `src/hal/vcn.zig`), plus 1 active **`AMDGPU_HW_IP_VCN_JPEG`** ring (`jpeg_v4_0`) sharing the **identical** `PACKETJ` `0x4000..0x40e3` register layout as VCN 3.0.
- **Codecs:** H.264, HEVC (H.265), VP9, AV1 (8/10-bit decode up to 8K), JPEG decode; H.264, HEVC, and **AV1 hardware encode**.
- **`hix2` Zero-Copy Pipeline:** Uses the identical `PACKETJ` + PRIME `dma-buf` -> KFD VA zero-copy ingest path as VCN 3.0.
