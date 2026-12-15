# RDNA 1 (`gfx101x`), RDNA 2 (`gfx103x`), RDNA 3 (`gfx110x`), and RDNA 3.5 (`gfx115x`) Official ISA Specifications

These vendor reference documents live locally under `hix2/specs/` (raw multi-MB files are git-ignored via `.gitignore`; re-download with the exact URLs below).

| File | Description | SHA-256 | Source URL |
|---|---|---|---|
| `rdna1-shader-instruction-set-architecture-25sep2020.pdf` | AMD RDNA 1.0 Instruction Set Architecture Reference Guide (official PDF, 268 pp, ~4.2 MiB) | `4c0de2f448343fc2ced043a1485bf987f7b8b9283ac97747efbca231764adf4d` | `https://gpuopen.com/download/RDNA_Shader_ISA_25September2020.pdf` |
| `rdna2-shader-instruction-set-architecture.pdf` | AMD RDNA 2 Instruction Set Architecture Reference Guide (official PDF, ~4.4 MB) | `22aec03f2706dba2e148ffde1f3a25d5cdd42c71a96f95240aeb48d995d44795` | `https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf` |
| `rdna3-shader-instruction-set-architecture-feb-2023.pdf` | AMD RDNA 3 Instruction Set Architecture Reference Guide (official PDF, ~3.2 MB) | `d87bdd09e85839e86c1374b5485f76c57cbb81a3bfbd4eb8a5ab197509151a72` | `https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf` |
| `rdna35-instruction-set-architecture.pdf` | AMD RDNA 3.5 Instruction Set Architecture Reference Guide (official PDF, 23-Jul-2024, 653 pp, ~3.2 MiB) | `bc42e0f4a1e183521bd419914a0f28d99cdb6363d8c0384e16bd3e44f48e50b8` | `https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf` |
| `amdgpu_isa_rdna1.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 1`, `ArchitectureId=5`, Schema `1.1.1`, Release `2026-02-20`, ~10.6 MiB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `f60248605e8c4cb9ae29130ce3114142467d953a3f1c57a1b0ca6d8de014e722` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `amdgpu_isa_rdna2.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 2`, `ArchitectureId=6`, Schema `1.1.1`, Release `2026-02-20`, ~11.2 MB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `d671ecbc36543674ab59e9b2feffd56718fd2137e7ad913c314f2e2508b9f4f7` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `amdgpu_isa_rdna3.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 3`, `ArchitectureId=8`, Schema `1.1.1`, Release `2026-02-20`, ~12.1 MB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `6eee5f8737172adf08c0e7d5994ea916e9555b9c23ccb9ec80d9ee38678733b4` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `amdgpu_isa_rdna3_5.xml` | Official AMD Machine-Readable GPU ISA XML (`AMD RDNA 3.5`, `ArchitectureId=9`, Schema `1.1.1`, Release `2026-02-20`, ~11.8 MiB, extracted from `AMD_GPU_MR_ISA_XML_2026_08_06.zip`) | `c36b6d79b1e940d74107221c985f5a7fde248025da251d2c6ef756c4cd31391a` | `https://gpuopen.com/download/machine-readable-isa/latest/` |
| `AMDGPUUsage.html` | LLVM AMDGPU Backend Reference (COV6 `.kd` descriptors, `NT_AMDGPU_METADATA`, kernargs, ELF ABI) | `c678a4830f86a76a3211910a5ab9671f9b61f194b5510b770351d9a7a08edd36` | `https://llvm.org/docs/AMDGPUUsage.html` |

## Querying & Regenerating ISA Quick References

```bash
# Search instructions by regex (RDNA 1, RDNA 2, RDNA 3, or RDNA 3.5)
python3 tools/query_isa.py --arch rdna1 --search 'V_PERM|DS_SWIZZLE'
python3 tools/query_isa.py --arch rdna2 --search 'V_DOT|V_PERM'
python3 tools/query_isa.py --arch rdna3 --search 'WMMA|BF16|DOT'
python3 tools/query_isa.py --arch rdna35 --search '^S_.*_F32$'

# Inspect full encoding, bitfields, and operands for one instruction
python3 tools/query_isa.py --arch rdna1 --insn V_PERM_B32
python3 tools/query_isa.py --arch rdna2 --insn V_DOT4_I32_I8
python3 tools/query_isa.py --arch rdna3 --insn V_WMMA_F32_16X16X16_BF16
python3 tools/query_isa.py --arch rdna35 --insn S_ADD_F32

# Regenerate base ISA quick references from the machine-readable XMLs
# (Note: RDNA1/2/3/3.5 quickrefs also include curated architecture/VCN/cache sections.)
python3 tools/query_isa.py --arch rdna1 --emit-quickref /tmp/RDNA1_ISA_BASE.md
python3 tools/query_isa.py --arch rdna2 --emit-quickref /tmp/RDNA2_ISA_BASE.md
python3 tools/query_isa.py --arch rdna3 --emit-quickref /tmp/RDNA3_ISA_BASE.md
python3 tools/query_isa.py --arch rdna35 --emit-quickref /tmp/RDNA35_ISA_BASE.md
```
