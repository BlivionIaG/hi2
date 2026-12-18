# What well-known quantizers calibrate on

Research date: 2026-12-16. This is evidence for the DSV4.1 QAD corpus, not a
claim that any one mix is best for HI2 v6.2.

## Observed mixes

| Who / project | Method | Calibration mix | Budget / context | Evidence |
| --- | --- | --- | --- | --- |
| Elias Frantar et al. (GPTQ) | GPTQ | C4 or WikiText-2 English web text | 128 samples, 2048 ctx | [datautils.py](https://github.com/IST-DASLab/gptq/blob/master/datautils.py) |
| MIT-HAN Lab (AWQ) | AWQ | Pile validation (`pileval`) | 512 samples, 512 ctx | [calib_data.py](https://github.com/mit-han-lab/llm-awq/blob/main/awq/utils/calib_data.py) |
| Intel AutoRound | AutoRound / QAD | `NeelNanda/pile-10k`; optional FineWeb-Edu, UltraChat, MBPP, GitHub code, UltraData agent/tool traces | 128 samples, 2048 ctx default; agent traces rendered with tool schema | [step_by_step.md](https://github.com/intel/auto-round/blob/main/docs/step_by_step.md) |
| ikawrakow / llama.cpp | imatrix + GGUF | a user text file; docs use `wiki.train.raw` | 512-token chunks; number of chunks user-selected | [imatrix README](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md) |
| Bartowski | imatrix + GGUF | v6: **2:3 prose:conversations**, 400-800 chunks; prose chosen for expert coverage across code, French, fiction, science; conversations are templated tool use | 512 ctx; ~0.2-0.4M tokens in the final set | [New imatrix dataset](https://huggingface.co/blog/bartowski/imatrix-dataset) |
| Unsloth / Daniel Han | Unsloth Dynamic GGUF | high-quality diverse imatrix refined for **agentic coding, chat, multilingual**; no QAD/QAT | v2 states >1.5M tokens; v3 states 50% less token usage than other quants | [Dynamic 3.0](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) |
| turboderp / EXL3 | EXL3 measured recipe | **self-sampled deployment trace**: ~140 seeded conversations, 19 languages, thinking on, tool fraction on evaluation; 250 x 2048 packed rows | ~512k tokens calibration; disjoint trace for eval | [optimize.md](https://github.com/turboderp-org/exllamav3/blob/v1.6.7/doc/optimize.md) |
| Chimoto et al. (multilingual study) | GPTQ / AWQ | C4 or Pile baseline; translated and native Wikipedia; `multi10` equal allocation over 10 languages; code/math augmentation | GPTQ 1024 x 1042; AWQ 512 x 512 | [arXiv:2601.18306](https://arxiv.org/html/2601.18306) |

## What they agree on

1. **0.25-1M tokens is the common PTQ budget** for GPTQ/AWQ/AutoRound; imatrix
   sets are often smaller (Bartowski 400-800 chunks), while QAD/imatrix at low
   bits can use 1-16M. More tokens are not automatically better: Bartowski found
   a larger set could drown out important coverage.
2. **Chat/template formatting matters for instruct models and MoE.** Bartowski
   found pure English tool data left 18 of 512 experts untouched; adding chat
   tokens and multilingual/code content fixed expert coverage. AutoRound now
   renders full tool-call traces with the chat template.
3. **Language balance beats English-only.** The multilingual study found
   `multi10` (equal language allocation) best for GPTQ averages and up to 3.52
   PPL better than English-only; AWQ benefits more from language-matched data.
4. **Code and math are not filler.** They add rare tokens, numerals, operators
   and identifiers, widen activation tails, and improve GPTQ stability.
5. **Calibration should match deployment, then be tested on held-out data.**
   EXL3 uses a self-sampled deployment trace and a disjoint trace for evaluation;
   Unsloth and Bartowski explicitly separate calibration from KLD/benchmark sets.
6. **WikiText/C4 alone is a weak proxy.** It is cheap and reproducible, but it
   over-rewards PPL on the same distribution and misses tool/MoE experts.

## Implication for the DSV4.1 QAD corpus

The current 67 MB corpus now covers: real agent sessions, chat, tool-call
traces, English, French, German, Spanish, Dutch, long-form multilingual,
math, code, complex tasks, research, security and science/engineering. The
remaining gaps relative to the best public practice are:

- **Rendered chat/tool traces**: the raw traces are present, but QAD must
  tokenize them with the DSV4.1 chat template and tool schema rather than as
  plain concatenated text.
- **Held-out evaluation**: keep a disjoint slice for KLD/agentic probes.
- **Expert coverage check**: log which experts activate on the corpus; a corpus
  that leaves many experts untouched is not a valid MoE calibration set.
- **Template fidelity**: QAD tokenization must use the model's real chat
  template for conversation data, not concatenated raw text.

The fair comparison is not "our corpus is 58 MB"; it is held-out KLD plus
agentic/tool/MoE coverage at the target bpw, measured against the same BF16
reference.
