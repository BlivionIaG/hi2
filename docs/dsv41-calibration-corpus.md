# DSV4.1 QAD calibration corpus

Location: `~/models/dsv41-calib/corpus-curated-real.txt`

All entries are real text, source, or public records. No generated tokens and
no synthetic activations enter this corpus.

| Category | Bytes | Lines | Real source |
| --- | ---: | ---: | --- |
| agentic | 292,673 | 4,379 | `~/.cursor/projects/**/agent-transcripts/**/*.jsonl` real agent sessions |
| chat | 4,193,709 | 45,632 | `HuggingFaceH4/no_robots` real human/assistant chat |
| agent_tools | 2,936,850 | 49,103 | `openbmb/UltraData-SFT-Agent-2609` real tool-call traces with tool schemas |
| english | 12,589,137 | 371,700 | Tatoeba English + the existing real English corpus |
| french | 6,291,447 | 246,501 | Tatoeba French + long-form French Wikipedia |
| german | 6,291,264 | 255,426 | Tatoeba German + long-form German Wikipedia |
| spanish | 6,291,432 | 264,468 | Tatoeba Spanish + long-form Spanish Wikipedia |
| dutch | 4,194,265 | 190,218 | Tatoeba Dutch + long-form Dutch Wikipedia |
| multilingual_long | 1,420,724 | 11,055 | French/German/Spanish/Dutch Wikipedia extracts |
| math | 4,142,554 | 56,616 | `openai/grade-school-math` train.jsonl |
| code | 10,434,832 | 249,017 | real local `gfx1030_optimized` source |
| complex_tasks | 653,337 | 9,824 | real agentic bench tasks, Cursor plans, repository design docs |
| research | 2,491,565 | 6,000 | arXiv cs.LG abstracts |
| security | 1,042,774 | 11,705 | CISA KEV feed + local security documentation |
| science | 3,904,438 | 9,000 | arXiv physics/chemistry/materials/control/robotics abstracts |
| **total** | **67,171,655** | **1,780,704** | |

The category files and machine-readable manifest are kept beside the corpus:

```text
~/models/dsv41-calib/categories/*.txt
~/models/dsv41-calib/categories/manifest.json
~/models/dsv41-calib/corpus-curated-real.manifest.txt
```

The corpus is 67.2 MB, well above the 524,288-token MoE floor. QAD must use this
file, or a superset preserving the same category coverage:

```bash
qad-dsv41 \
  --checkpoint ~/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-mixed-ptq \
  --calib ~/models/dsv41-calib/corpus-curated-real.txt \
  --report ~/models/dsv41-2.75-qad-report.json
```

Coverage is the acceptance criterion, not the raw byte total: agentic sessions,
chat, tool calls, English, French, German, Spanish, Dutch, long-form
multilingual, math, code, complex tasks, research, security, and
science/engineering must all be present. Keep a disjoint held-out slice for
KLD and agentic probes; do not evaluate on the same rows used for QAD.
