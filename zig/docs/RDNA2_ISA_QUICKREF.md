# RDNA 2 (`gfx1030`) Machine-Readable ISA Quick Reference for `hix2`

Generated directly from AMD's official `specs/amdgpu_isa_rdna2.xml` (`ArchitectureId=6`, Schema `1.1.1`) via `tools/query_isa.py`.

## 1. Core `hix2` Instructions

### `V_DOT2_F32_F16`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 2-D half-precision float inputs in the single-precision float domain, add a single-precision float value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC_NOLDS, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `19`):** `VDST` (FMT_NUM_F32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK2_F16, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK2_F16, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_F32, OPR_SRC_NOLDS, 32b)

### `V_DOT4_I32_I8`
- **Group:** VALU
- **Description:** Compute the dot product of two packed 4-D signed 8-bit integer inputs in the signed 32-bit integer domain, add a signed 32-bit integer value from the third input and store the result into a vector register.
- **Encoding `ENC_VOP3P` (opcode `22`):** `VDST` (FMT_NUM_I32, OPR_VGPR, 32b), `SRC0` (FMT_NUM_PK4_I8, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK4_I8, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_I32, OPR_SRC_NOLDS, 32b)
- **Encoding `VOP3P_INST_LITERAL` (opcode `22`):** `VDST` (FMT_NUM_I32, OPR_VGPR, 32b), `LITERAL` (FMT_NUM_PK4_I8, OPR_SRC, 32b), `SRC1` (FMT_NUM_PK4_I8, OPR_SRC_NOLDS, 32b), `SRC2` (FMT_NUM_I32, OPR_SRC_NOLDS, 32b)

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
- **Description:** Backward permute. This does not access LDS memory and may be called even if no LDS memory is allocated to the wave. It uses LDS hardware to implement an arbitrary swizzle across threads in a wavefront.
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

## 3. VCN 3.0 & Cache Hierarchy (`gfx1030` / Navi 21 — V620 / RX 6800–6950 XT)

### Cache Hierarchy & L3 / Infinity Cache (MALL)

*(Verified against live `par1-cs25` KFD topology `/sys/class/kfd/kfd/topology/nodes/1/caches` on Radeon PRO V620, PCI `0x73a1`.)*

| Level | Size (`gfx1030` / V620) | Line Size | Policy & Notes for `hix2` |
| --- | --- | ---: | --- |
| **LDS (SRAM)** | **64 KiB / CU** (**128 KiB / WGP**) | — | Explicit software scratchpad (`ds_read_b128` / `ds_write_b128`). |
| **L0 Vector D$** | **16 KiB / CU** (`72×` on V620) | 128 B | Private per-CU vector cache; bypassed via `GLC=1`. |
| **L0 Scalar D$ / I$** | **16 KiB** sD$ + **32 KiB** I$ / WGP (`36×` on V620) | 64 B | Shared across the 2 CUs in each WGP. |
| **GL1 (per Shader Array)** | **128 KiB / SA** (`8×` = 1 MiB on V620) | 128 B | Coherent per-array read cache; bypassed via `GLC=1`. |
| **GL2 (GPU-wide L2)** | **4 MiB** (`1× 4096 KiB`) | 128 B | Unified GPU-wide coherence point for all CUs & SDMA. |
| **L3 / Infinity Cache (MALL)** | **128 MiB** on-die (`1× 131072 KiB`, 1st-gen) | 64 B | Monolithic die LLC feeding ~1.5–2 TB/s effective hit BW. |
| **GDDR6 VRAM** | 32 GiB on V620 (16 GiB on RX 6800/6900 XT), 256-bit (`8× UMC 8.7.0`) | — | **512 GB/s** peak physical DRAM bandwidth. |

**ISA Cache-Control Bits (`GLC` / `SLC` / `DLC`) & Partitioning (`docs/ARCHITECTURE.md` §3.1):**
- **`GLC`:** For loads/stores, `GLC=1` bypasses L0/GL1 down to GL2 (globally coherent device scope). For atomics, `GLC=1` instead selects whether the instruction returns the previous value (do not confuse with cache-bypass semantics when writing counters).
- **`SLC`:** For vector loads with `SLC=1, DLC=0`, AMD specifies a GL2 **streaming** (LRU) policy (not a full GL2 bypass), and LLC allocation/retention remains subject to cache pressure rather than being guaranteed by `SLC` alone. `hix2` uses unconditional `__builtin_nontemporal_load` (`global_load_* slc`) in `hi2_gemv.hip` & `hi2_v5.hip` to deprioritize cold streamed MoE expert weights relative to hot looped-core dense weights and active KV tiles (`slc=0`).
- **`DLC`:** L1/GL2 coherency control on RDNA 2 (unlike RDNA 3, `gfx1030` lacks explicit shader-level MALL `noalloc` steering via `DLC`).

### VCN 3.0 Hardware Media Engine

*(Verified against live `par1-cs25` IP discovery `/sys/class/drm/card*/device/ip_discovery/die/0` and `src/hal/vcn.zig`.)*

- **IP & Instances:** **VCN 3.0** (`UVD 0:3.0.0`, `1:3.0.1`), **2 physical VCN instances**.
- **DRM Queue Model (`amdgpu`):** Separate **`AMDGPU_HW_IP_VCN_DEC`** (decode) and **`AMDGPU_HW_IP_VCN_ENC`** (encode) rings, plus 1 active **`AMDGPU_HW_IP_VCN_JPEG`** ring (`jpeg_v3_0`) driven directly via `PACKETJ` registers `0x4000..0x40e3`.
- **Codecs:** H.264, HEVC (H.265), VP9, **AV1** (8/10-bit hardware decode up to 8K — only Navi 24 / `gfx1034` VCN 3.0.33 omitted AV1), JPEG decode; H.264 (with B-frames) & HEVC encode (no AV1 encode).
- **`hix2` Zero-Copy Pipeline:** VCN 3.0 -> VRAM NV12 -> PRIME `dma-buf` -> KFD VA (`AMDKFD_IOC_IMPORT_DMABUF`) -> `hix2_vit_nv12_to_cells` (`0.64–0.67 ms` @ 640², `2.66 ms` @ 1080p on V620).
