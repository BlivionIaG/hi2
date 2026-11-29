# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Standardized, reproducible multi-domain evaluation suite for HI2 checkpoints.

Scores stock (unquantized) and quantized candidates across three controlled axes:
  A. Held-out multi-domain perplexity, full-vocab KL divergence, and Top-1
     agreement (wiki, mixed chat/tool-calling, pydocs code/docs) against the
     exact same cached teacher logits.
  B. Coding-agent tool-calling decision fidelity (66 prompts from
     ``experiments/decision_fidelity.py``): tool/argument agreement, well-formed
     XML rate, and repetition/garbage checks.
  C. Deterministic 16-task Python function completion (``pass@1`` and AST syntax
     validity executed in isolated 3s-timeout subprocesses).

Supports uniform loading of:
  - unquantized HF stock directories (``bf16`` weights cast to ``--eval-dtype``)
  - HI2 v4.0 safetensors checkpoints (``hi2v4_*``)
  - HI2 v3.2 safetensors checkpoints (``hi2_*``)
  - QAD workdirs (``final_kl.pt`` or ``qad/layer*.pt`` for both v3.2 and v4.0)
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import decision_fidelity as df  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from hi2.checkpoint import FIELDS as FIELDS_V32  # noqa: E402
from hi2.checkpoint import from_tensors, make_resolver, weight_map  # noqa: E402
from hi2.format import HI2Tensor, dequantize, tensor_bpw  # noqa: E402
from hi2.format_v4 import (  # noqa: E402
    TENSOR_PREFIX_V4,
    HI2V4Tensor,
    dequantize_v4,
    from_tensors_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
)

SUITE_VERSION = "1.0"
DEFAULT_CALIB_DIR = Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib")
DEFAULT_TEXT_SETS = (
    ("wiki", DEFAULT_CALIB_DIR / "heldout_wiki.txt", 8),
    ("mixed", DEFAULT_CALIB_DIR / "heldout_mixed.txt", 16),
    ("pydocs", DEFAULT_CALIB_DIR / "heldout_pydocs.txt", 8),
)

CODE_TASKS: tuple[dict[str, str], ...] = (
    {
        "id": "fibonacci",
        "fn_name": "fibonacci",
        "prompt": (
            "def fibonacci(n: int) -> int:\n"
            '    """Return the n-th Fibonacci number (0-indexed: f(0)=0, f(1)=1)."""\n'
        ),
        "tests": (
            "assert fibonacci(0) == 0\n"
            "assert fibonacci(1) == 1\n"
            "assert fibonacci(10) == 55\n"
        ),
    },
    {
        "id": "binary_search",
        "fn_name": "binary_search",
        "prompt": (
            "def binary_search(nums: list[int], target: int) -> int:\n"
            '    """Return the index of target in sorted nums, or -1 if absent."""\n'
        ),
        "tests": (
            "assert binary_search([1, 3, 5, 7, 9], 7) == 3\n"
            "assert binary_search([1, 3, 5], 2) == -1\n"
            "assert binary_search([], 1) == -1\n"
        ),
    },
    {
        "id": "is_balanced",
        "fn_name": "is_balanced",
        "prompt": (
            "def is_balanced(s: str) -> bool:\n"
            '    """Return True iff (), [], {} brackets in s are balanced."""\n'
        ),
        "tests": (
            "assert is_balanced('([{}])') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('(') is False\n"
            "assert is_balanced('') is True\n"
        ),
    },
    {
        "id": "merge_intervals",
        "fn_name": "merge_intervals",
        "prompt": (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            '    """Merge overlapping [start, end] intervals and return sorted result."""\n'
        ),
        "tests": (
            "assert [tuple(x) for x in merge_intervals([(1, 3), (2, 6), (8, 10)])] == [(1, 6), (8, 10)]\n"
            "assert [tuple(x) for x in merge_intervals([(1, 4), (4, 5)])] == [(1, 5)]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "id": "flatten",
        "fn_name": "flatten",
        "prompt": (
            "def flatten(items: list) -> list:\n"
            '    """Recursively flatten arbitrarily nested lists into one flat list."""\n'
        ),
        "tests": (
            "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\n"
            "assert flatten([]) == []\n"
        ),
    },
    {
        "id": "rle_encode",
        "fn_name": "rle_encode",
        "prompt": (
            "def rle_encode(s: str) -> list[tuple[str, int]]:\n"
            '    """Run-length encode string s into (char, count) tuples."""\n'
        ),
        "tests": (
            "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\n"
            "assert rle_encode('') == []\n"
        ),
    },
    {
        "id": "two_sum",
        "fn_name": "two_sum",
        "prompt": (
            "def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n"
            '    """Return sorted indices (i, j) with i < j and nums[i] + nums[j] == target, else None."""\n'
        ),
        "tests": (
            "assert tuple(two_sum([2, 7, 11, 15], 9)) == (0, 1)\n"
            "assert two_sum([1, 2, 3], 7) is None\n"
        ),
    },
    {
        "id": "longest_common_prefix",
        "fn_name": "longest_common_prefix",
        "prompt": (
            "def longest_common_prefix(strs: list[str]) -> str:\n"
            '    """Return longest common prefix among strs."""\n'
        ),
        "tests": (
            "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\n"
            "assert longest_common_prefix(['dog', 'racecar']) == ''\n"
            "assert longest_common_prefix([]) == ''\n"
        ),
    },
    {
        "id": "matrix_transpose",
        "fn_name": "matrix_transpose",
        "prompt": (
            "def matrix_transpose(m: list[list[int]]) -> list[list[int]]:\n"
            '    """Return the transpose of rectangular matrix m (empty list if empty)."""\n'
        ),
        "tests": (
            "assert matrix_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n"
            "assert matrix_transpose([]) == []\n"
        ),
    },
    {
        "id": "chunk_list",
        "fn_name": "chunk_list",
        "prompt": (
            "def chunk_list(items: list, size: int) -> list[list]:\n"
            '    """Split items into consecutive chunks of length at most size."""\n'
        ),
        "tests": (
            "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n"
            "assert chunk_list([], 3) == []\n"
        ),
    },
    {
        "id": "roman_to_int",
        "fn_name": "roman_to_int",
        "prompt": (
            "def roman_to_int(s: str) -> int:\n"
            '    """Convert standard uppercase Roman numeral s to integer."""\n'
        ),
        "tests": (
            "assert roman_to_int('III') == 3\n"
            "assert roman_to_int('MCMXCIV') == 1994\n"
            "assert roman_to_int('XLII') == 42\n"
        ),
    },
    {
        "id": "levenshtein",
        "fn_name": "levenshtein",
        "prompt": (
            "def levenshtein(a: str, b: str) -> int:\n"
            '    """Compute edit distance (insert, delete, substitute) between strings a and b."""\n'
        ),
        "tests": (
            "assert levenshtein('kitten', 'sitting') == 3\n"
            "assert levenshtein('', 'abc') == 3\n"
            "assert levenshtein('abc', 'abc') == 0\n"
        ),
    },
    {
        "id": "valid_anagram",
        "fn_name": "valid_anagram",
        "prompt": (
            "def valid_anagram(a: str, b: str) -> bool:\n"
            '    """Return True iff strings a and b are exact anagrams."""\n'
        ),
        "tests": (
            "assert valid_anagram('anagram', 'nagaram') is True\n"
            "assert valid_anagram('rat', 'car') is False\n"
        ),
    },
    {
        "id": "gcd_list",
        "fn_name": "gcd_list",
        "prompt": (
            "def gcd_list(nums: list[int]) -> int:\n"
            '    """Return the greatest common divisor across non-empty positive list nums."""\n'
        ),
        "tests": (
            "assert gcd_list([24, 36, 60]) == 12\nassert gcd_list([7, 13]) == 1\n"
        ),
    },
    {
        "id": "dedupe_preserve",
        "fn_name": "dedupe_preserve",
        "prompt": (
            "def dedupe_preserve(items: list) -> list:\n"
            '    """Remove duplicates while preserving first-seen order."""\n'
        ),
        "tests": (
            "assert dedupe_preserve([3, 1, 3, 2, 1, 4]) == [3, 1, 2, 4]\n"
            "assert dedupe_preserve([]) == []\n"
        ),
    },
    {
        "id": "top_k_frequent",
        "fn_name": "top_k_frequent",
        "prompt": (
            "def top_k_frequent(nums: list[int], k: int) -> list[int]:\n"
            '    """Return k most frequent integers sorted by (-count, value)."""\n'
        ),
        "tests": (
            "assert top_k_frequent([1, 1, 1, 2, 2, 3], 2) == [1, 2]\n"
            "assert top_k_frequent([4, 4, 2, 2, 1], 2) == [2, 4]\n"
        ),
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _tensor_nbytes_v32(t: HI2Tensor) -> int:
    total = sum(
        getattr(t, f).numel() * getattr(t, f).element_size() for f in FIELDS_V32
    )
    if t.col_scale is not None:
        total += t.col_scale.numel() * t.col_scale.element_size()
    return int(total)


def _summarize_quant_dict(qmap: dict[str, HI2Tensor | HI2V4Tensor]) -> dict:
    if not qmap:
        return {
            "modeled_bpw": 16.0,
            "actual_bpw": 16.0,
            "body_mib": 0.0,
            "frac_by_bits": {},
        }
    total_w = 0
    total_bytes = 0
    modeled_bits = 0.0
    nb_counts: dict[int, int] = {}
    tot_rows = 0
    for t in qmap.values():
        r, k = t.shape
        total_w += r * k
        tot_rows += r
        if isinstance(t, HI2V4Tensor):
            modeled_bits += tensor_bpw_v4(t) * (r * k)
            total_bytes += tensor_nbytes_v4(t)
        else:
            modeled_bits += tensor_bpw(t) * (r * k)
            total_bytes += _tensor_nbytes_v32(t)
        for nb in sorted(set(t.row_nbits.tolist())):
            nb_counts[int(nb)] = nb_counts.get(int(nb), 0) + int(
                (t.row_nbits == nb).sum()
            )
    return {
        "tensors": len(qmap),
        "modeled_bpw": modeled_bits / total_w,
        "actual_bytes": total_bytes,
        "actual_bpw": (total_bytes * 8.0) / total_w,
        "body_mib": total_bytes / (1024.0 * 1024.0),
        "frac_by_bits": {str(k): v / tot_rows for k, v in sorted(nb_counts.items())},
    }


def load_workdir_overlay(
    workdir: Path,
) -> tuple[dict[str, HI2Tensor | HI2V4Tensor], dict[str, torch.Tensor]]:
    """Load quantized tensors and trained norms from ``final_kl.pt`` or ``qad/layer*.pt``."""
    workdir = Path(workdir)
    fk = workdir / "final_kl.pt"
    if fk.exists():
        rec = torch.load(fk, weights_only=False)
        return dict(rec.get("tensors", {})), dict(rec.get("dense", {}))
    qad_dir = workdir / "qad" if (workdir / "qad").is_dir() else workdir / "qad_v4"
    if not qad_dir.is_dir():
        raise FileNotFoundError(
            f"{workdir}: no final_kl.pt and no qad/ or qad_v4/ directory"
        )
    tensors: dict[str, HI2Tensor | HI2V4Tensor] = {}
    dense: dict[str, torch.Tensor] = {}
    for layer_file in sorted(qad_dir.glob("layer*.pt")):
        rec = torch.load(layer_file, weights_only=False)
        tdict = rec.get("tensors", {})
        tensors.update(tdict)
        norms = rec.get("norms", {})
        if norms and tdict:
            sample_key = next(iter(tdict))
            prefix = (
                sample_key.split(".layers.")[0] if ".layers." in sample_key else "model"
            )
            layer_idx = int(layer_file.stem.removeprefix("layer"))
            for n_name, val in norms.items():
                dense[f"{prefix}.layers.{layer_idx}.{n_name}"] = val
    return tensors, dense


def _load_safetensors_dir(
    ckpt_dir: Path,
) -> tuple[str, dict[str, HI2Tensor | HI2V4Tensor]]:
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    qcfg = cfg.get("quantization_config", {})
    wmap = weight_map(ckpt_dir)
    all_keys = set(wmap)
    v4_suffix = f".{TENSOR_PREFIX_V4}codes"
    v32_suffix = ".hi2_codes"
    v4_bases = sorted(k[: -len(v4_suffix)] for k in all_keys if k.endswith(v4_suffix))
    v32_bases = sorted(
        k[: -len(v32_suffix)] for k in all_keys if k.endswith(v32_suffix)
    )
    if not v4_bases and not v32_bases:
        return "stock", {}

    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)

    raw: dict[str, torch.Tensor] = {}
    for sh, keys in by_shard.items():
        with safe_open(ckpt_dir / sh, framework="pt", device="cpu") as f:
            for k in keys:
                if ".hi2" in k:
                    raw[k] = f.get_tensor(k)

    qmap: dict[str, HI2Tensor | HI2V4Tensor] = {}
    if v4_bases:
        codebook = qcfg.get("codebook", "gauss_lm")
        col_seed = int(qcfg.get("col_seed", 0x12345678))
        for base in v4_bases:
            qmap[base + ".weight"] = from_tensors_v4(
                raw, base, codebook=codebook, col_seed=col_seed
            )
        return "hi2v4", qmap

    for base in v32_bases:
        qmap[base + ".weight"] = from_tensors(raw, base)
    return "hi2v32", qmap


def load_model_for_eval(
    src_dir: Path,
    candidate: Path | None,
    eval_dtype: torch.dtype = torch.float32,
) -> tuple[torch.nn.Module, dict]:
    """Load stock or quantized model (HI2 v4.0, HI2 v3.2, or QAD workdir) into CPU RAM."""
    src_dir = Path(src_dir)
    if candidate is None or Path(candidate).resolve() == src_dir.resolve():
        model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=eval_dtype)
        model.eval()
        return model, {"format": "stock", "path": str(src_dir), "size": None}

    candidate = Path(candidate)
    if (
        (candidate / "final_kl.pt").exists()
        or (candidate / "qad").is_dir()
        or (candidate / "qad_v4").is_dir()
    ):
        qmap, dense = load_workdir_overlay(candidate)
        fmt = (
            "workdir_v4"
            if any(isinstance(t, HI2V4Tensor) for t in qmap.values())
            else "workdir_v32"
        )
        model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=eval_dtype)
    else:
        fmt, qmap = _load_safetensors_dir(candidate)
        dense = {}
        ckpt_for_nonquant = candidate if fmt in ("hi2v4", "hi2v32") else src_dir
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_for_nonquant, dtype=eval_dtype
        )

    model.eval()
    if qmap:
        resolve = make_resolver(dict.fromkeys(qmap, "s.safetensors"))
        with torch.no_grad():
            for mod_name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    ck = resolve(f"{mod_name}.weight") or f"{mod_name}.weight"
                    if ck in qmap:
                        qt = qmap[ck]
                        w = (
                            dequantize_v4(qt)
                            if isinstance(qt, HI2V4Tensor)
                            else dequantize(qt)
                        )
                        mod.weight.data.copy_(w.to(mod.weight.dtype))
    if dense:
        with torch.no_grad():
            for p_name, val in dense.items():
                try:
                    prm = model.get_parameter(p_name)
                    prm.data.copy_(val.to(prm.dtype))
                except AttributeError:
                    pass
    return model, {
        "format": fmt,
        "path": str(candidate),
        "size": _summarize_quant_dict(qmap),
    }


def _load_token_windows(
    path: Path, tokenizer, n_seq: int, seq_len: int
) -> torch.Tensor:
    text = path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    need = n_seq * seq_len
    if ids.numel() < need:
        raise ValueError(f"{path}: {ids.numel()} tokens < {need}")
    return ids[:need].reshape(n_seq, seq_len)


@torch.no_grad()
def eval_text_sets(
    model: torch.nn.Module,
    sets: dict[str, dict],
    dev: torch.device,
    teacher_cache: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]]
    | None = None,
    batch_size: int = 1,
    teacher_cache_fp16: bool = True,
) -> tuple[
    dict[str, dict], dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]]
]:
    """Compute PPL / KLD / Top-1 across text domains; returns (metrics, teacher_cache)."""
    out: dict[str, dict] = {}
    cache_out: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]] = {}
    is_teacher = teacher_cache is None
    bs = max(1, int(batch_size))
    for name, spec in sets.items():
        ids: torch.Tensor = spec["ids"]
        n_seqs = int(ids.shape[0])
        nll_sum = 0.0
        kl_sum = 0.0
        agree_sum = 0
        tok_count = 0
        t_lp: list[torch.Tensor] = []
        t_arg: list[torch.Tensor] = []
        ref_lp, ref_arg, ref_ppl = (
            (None, None, None) if is_teacher else teacher_cache[name]
        )
        for start in range(0, n_seqs, bs):
            end = min(start + bs, n_seqs)
            cur_bs = end - start
            batch = ids[start:end].to(dev)
            logits = model(batch, use_cache=False).logits[:, :-1, :]
            labels = batch[:, 1:]
            t_len = int(labels.shape[1])
            tok_count += int(labels.numel())
            if is_teacher:
                seq_lp: list[list[torch.Tensor]] = [[] for _ in range(cur_bs)]
                seq_arg: list[list[torch.Tensor]] = [[] for _ in range(cur_bs)]
            for t0 in range(0, t_len, 256):
                t1 = min(t0 + 256, t_len)
                lg_c = logits[:, t0:t1, :].float()
                lp_c = F.log_softmax(lg_c, dim=-1)
                preds_c = lg_c.argmax(dim=-1)
                del lg_c
                lbl_c = labels[:, t0:t1]
                nll_sum += float(
                    -lp_c.gather(-1, lbl_c.unsqueeze(-1)).squeeze(-1).sum().item()
                )
                if is_teacher:
                    lp_store = lp_c.half() if teacher_cache_fp16 else lp_c
                    for bi in range(cur_bs):
                        seq_lp[bi].append(lp_store[bi : bi + 1].cpu())
                        seq_arg[bi].append(preds_c[bi : bi + 1].cpu())
                else:
                    lp_t = torch.cat(
                        [ref_lp[k][:, t0:t1, :] for k in range(start, end)], dim=0
                    ).to(dev, dtype=torch.float32)
                    arg_t = torch.cat(
                        [ref_arg[k][:, t0:t1] for k in range(start, end)], dim=0
                    ).to(dev)
                    kl_sum += float(
                        (lp_t.exp() * (lp_t - lp_c)).sum(dim=-1).sum().item()
                    )
                    agree_sum += int((preds_c == arg_t).sum().item())
                    del lp_t, arg_t
                del lp_c, preds_c
            del logits, batch, labels
            if is_teacher:
                for bi in range(cur_bs):
                    t_lp.append(torch.cat(seq_lp[bi], dim=1))
                    t_arg.append(torch.cat(seq_arg[bi], dim=1))
        ppl = math.exp(nll_sum / tok_count)
        if is_teacher:
            cache_out[name] = (t_lp, t_arg, ppl)
            out[name] = {
                "sha256": spec["sha256"],
                "n_seqs": n_seqs,
                "seq_len": int(ids.shape[1]),
                "tokens": int(ids.numel()),
                "fp32_ppl": ppl,
                "ppl": ppl,
                "ppl_ratio": 1.0,
                "kl_nats": 0.0,
                "top1": 1.0,
            }
        else:
            out[name] = {
                "sha256": spec["sha256"],
                "n_seqs": n_seqs,
                "seq_len": int(ids.shape[1]),
                "tokens": int(ids.numel()),
                "fp32_ppl": ref_ppl,
                "ppl": ppl,
                "ppl_ratio": ppl / ref_ppl,
                "kl_nats": kl_sum / tok_count,
                "top1": agree_sum / tok_count,
            }
    return out, (cache_out if is_teacher else teacher_cache)


def _format_chat_prompt(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


@torch.no_grad()
def _batched_generate(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    dev: torch.device,
    max_new_tokens: int,
    batch_size: int = 1,
) -> list[tuple[str, int]]:
    """Deterministic greedy generation, optionally batched with left-padding."""
    if not texts:
        return []
    bs = max(1, int(batch_size))
    pad_id = tokenizer.eos_token_id
    if bs <= 1 or len(texts) <= 1:
        out_rows: list[tuple[str, int]] = []
        for text in texts:
            enc = {
                k: v.to(dev) for k, v in tokenizer(text, return_tensors="pt").items()
            }
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            new_toks = out[0, enc["input_ids"].shape[1] :]
            out_rows.append(
                (
                    tokenizer.decode(new_toks, skip_special_tokens=True),
                    int(new_toks.numel()),
                )
            )
        return out_rows

    orig_side = getattr(tokenizer, "padding_side", "right")
    orig_pad = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    results: list[tuple[str, int] | None] = [None] * len(texts)
    try:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = eos_id
        lengths = [len(tokenizer.encode(t)) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: lengths[i], reverse=True)
        for start in range(0, len(order), bs):
            chunk = order[start : start + bs]
            enc = {
                k: v.to(dev)
                for k, v in tokenizer(
                    [texts[i] for i in chunk], return_tensors="pt", padding=True
                ).items()
            }
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            for bi, idx in enumerate(chunk):
                new_toks = out[bi, in_len:]
                if eos_id is not None:
                    eos_pos = (new_toks == eos_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        new_toks = new_toks[: int(eos_pos[0].item()) + 1]
                reply = tokenizer.decode(new_toks, skip_special_tokens=True)
                results[idx] = (reply, int(new_toks.numel()))
    finally:
        tokenizer.padding_side = orig_side
        tokenizer.pad_token_id = orig_pad
    return [r for r in results if r is not None]


@torch.no_grad()
def eval_decision_fidelity(
    model: torch.nn.Module,
    tokenizer,
    dev: torch.device,
    ref_rows: dict[str, dict] | None = None,
    limit: int = 0,
    max_new_tokens: int = 256,
    batch_size: int = 1,
) -> dict:
    """Evaluate coding-agent tool-calling decision fidelity in-process."""
    prompts = json.loads(df.PROMPTS.read_text())
    if limit > 0:
        prompts = prompts[:limit]
    texts = [_format_chat_prompt(tokenizer, p["messages"]) for p in prompts]
    generated = _batched_generate(
        model, tokenizer, texts, dev, max_new_tokens, batch_size=batch_size
    )
    rows: list[dict] = []
    for p, (reply, tok_n) in zip(prompts, generated):
        row = {"id": p["id"], "stage": p["stage"], "tokens": tok_n, "text": reply}
        row |= df.parse(reply) | {"garbage": df.garbage(reply)}
        rows.append(row)

    by_id = {r["id"]: r for r in rows}
    n = len(rows)
    valid_rate = sum(r["valid"] for r in rows) / max(n, 1)
    bad_count = sum(bool(r["garbage"]) for r in rows)
    summary: dict = {
        "n": n,
        "well_formed_rate": valid_rate,
        "garbage_count": bad_count,
        "rows": rows,
    }
    if ref_rows is not None and n > 0:
        tool_agree, arg_agree = df.agreement(ref_rows, by_id)
        lo, hi = df.wilson(tool_agree * n, n)
        stages = sorted({r["stage"] for r in rows})
        by_stage = {}
        for st in stages:
            ids = [r["id"] for r in rows if r["stage"] == st and r["id"] in ref_rows]
            by_stage[st] = (
                statistics.mean(ref_rows[i]["tool"] == by_id[i]["tool"] for i in ids)
                if ids
                else 0.0
            )
        summary.update(
            {
                "tool_agree": tool_agree,
                "tool_agree_ci95": [round(lo, 4), round(hi, 4)],
                "tool_and_arg_agree": arg_agree,
                "by_stage": by_stage,
            }
        )
    elif n > 0:
        summary.update(
            {
                "tool_agree": 1.0,
                "tool_agree_ci95": [1.0, 1.0],
                "tool_and_arg_agree": 1.0,
            }
        )
    return summary


def extract_function_code(prompt: str, completion: str, fn_name: str) -> str:
    """Assemble runnable module source from a prompt + greedy model completion."""
    text = completion.replace("\r\n", "\n")
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            block = parts[1]
            if block.startswith("python\n"):
                block = block[len("python\n") :]
            elif block.startswith("\n"):
                block = block[1:]
            text = block

    if f"def {fn_name}(" in text:
        idx = text.find(f"def {fn_name}(")
        lines = text[idx:].splitlines()
        out = [lines[0]]
        for ln in lines[1:]:
            if ln.strip() == "" or ln.startswith((" ", "\t")):
                out.append(ln)
            else:
                break
        return "\n".join(out) + "\n"

    # Raw body completion after the prompt signature/docstring: keep indented block.
    body_lines: list[str] = []
    for ln in text.splitlines():
        if ln.strip() == "" or ln.startswith((" ", "\t")):
            body_lines.append(ln)
        elif body_lines:
            break
        else:
            break
    return prompt + "\n".join(body_lines) + "\n"


def run_code_task(
    prompt: str, fn_name: str, completion: str, tests: str, timeout: float = 3.0
) -> dict:
    """Syntax-check and execute a single Python completion inside an isolated subprocess."""
    src = extract_function_code(prompt, completion, fn_name)
    try:
        ast.parse(src)
        syntax_ok = True
    except SyntaxError as exc:
        return {
            "syntax_ok": False,
            "passed": False,
            "error": f"SyntaxError: {exc.msg}",
            "code": src,
        }

    script = f"{src}\n{tests}\n"
    try:
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        passed = res.returncode == 0
        err = (
            ""
            if passed
            else (
                res.stderr.strip().splitlines()[-1]
                if res.stderr.strip()
                else f"rc={res.returncode}"
            )
        )
        return {"syntax_ok": syntax_ok, "passed": passed, "error": err, "code": src}
    except subprocess.TimeoutExpired:
        return {
            "syntax_ok": syntax_ok,
            "passed": False,
            "error": "TimeoutExpired",
            "code": src,
        }


@torch.no_grad()
def eval_code_tasks(
    model: torch.nn.Module,
    tokenizer,
    dev: torch.device,
    limit: int = 0,
    max_new_tokens: int = 192,
    batch_size: int = 1,
) -> dict:
    """Evaluate deterministic Python completion tasks."""
    tasks = CODE_TASKS[:limit] if limit > 0 else CODE_TASKS
    generated = _batched_generate(
        model,
        tokenizer,
        [t["prompt"] for t in tasks],
        dev,
        max_new_tokens,
        batch_size=batch_size,
    )
    results: list[dict] = []
    for task, (comp, _) in zip(tasks, generated):
        r = run_code_task(task["prompt"], task["fn_name"], comp, task["tests"])
        results.append({"id": task["id"], **dict(r)})
    n = len(results)
    return {
        "n": n,
        "syntax_ok_rate": sum(r["syntax_ok"] for r in results) / max(n, 1),
        "pass_at_1": sum(r["passed"] for r in results) / max(n, 1),
        "tasks": results,
    }


def _parse_text_sets(specs: list[str], tokenizer, seq_len: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not specs:
        for name, path, n_seq in DEFAULT_TEXT_SETS:
            if path.exists():
                out[name] = {
                    "path": str(path),
                    "sha256": _sha256_file(path),
                    "ids": _load_token_windows(path, tokenizer, n_seq, seq_len),
                }
        return out
    for raw in specs:
        name, rest = raw.split("=", 1)
        path_s, n_s = rest.rsplit(":", 1)
        path = Path(path_s)
        out[name] = {
            "path": str(path),
            "sha256": _sha256_file(path),
            "ids": _load_token_windows(path, tokenizer, int(n_s), seq_len),
        }
    return out


def format_compare_markdown(reports: list[dict]) -> tuple[str, list[str]]:
    """Build a GitHub Markdown comparison table + list of metadata mismatch warnings."""
    warnings: list[str] = []
    rows_flat: list[tuple[str, dict]] = []
    ref_meta: dict | None = None
    for rep in reports:
        meta = {
            "suite_version": rep.get("suite_version"),
            "eval_dtype": rep.get("eval_dtype"),
            "text_sets_sha256": rep.get("text_sets_sha256"),
            "prompts_sha256": rep.get("prompts_sha256"),
        }
        if ref_meta is None:
            ref_meta = meta
        else:
            for k, v in meta.items():
                if v != ref_meta[k]:
                    warnings.append(
                        f"metadata mismatch for {k}: {v!r} != {ref_meta[k]!r}"
                    )
        if "results" in rep:
            for name, entry in rep["results"].items():
                rows_flat.append((name, entry))
        elif "name" in rep:
            rows_flat.append((rep["name"], rep))

    lines = [
        "| Candidate | Format | Body bpw | Body MiB | Wiki KLD (Top-1) | Mixed KLD (Top-1) | Code KLD (Top-1) | Agent Tool (+Arg) | Code pass@1 (Syntax) |",
        "|---|---|---:|---:|---|---|---|---|---|",
    ]
    for name, e in rows_flat:
        sz = e.get("size") or {}
        bpw = f"{sz['actual_bpw']:.3f}" if "actual_bpw" in sz else "16.000"
        mib = f"{sz['body_mib']:.1f}" if "body_mib" in sz else "ref"
        tx = e.get("text") or {}

        def fmt_t(k: str, _tx=tx) -> str:
            if k not in _tx:
                return "n/m"
            return f"{_tx[k]['kl_nats']:.4f} ({100 * _tx[k]['top1']:.1f}%)"

        dc = e.get("decision") or {}
        if dc:
            agent = f"{100 * dc.get('tool_agree', 0.0):.1f}% ({100 * dc.get('tool_and_arg_agree', 0.0):.1f}%)"
        else:
            agent = "n/m"

        cd = e.get("code") or {}
        if cd:
            code_s = f"{100 * cd['pass_at_1']:.1f}% ({100 * cd['syntax_ok_rate']:.0f}%)"
        else:
            code_s = "n/m"

        lines.append(
            f"| {name} | {e.get('format', '?')} | {bpw} | {mib} | "
            f"{fmt_t('wiki')} | {fmt_t('mixed')} | {fmt_t('pydocs')} | {agent} | {code_s} |"
        )
    return "\n".join(lines), warnings


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.time()
    dev = torch.device(args.device)
    eval_dtype = getattr(torch, args.eval_dtype)
    tok = AutoTokenizer.from_pretrained(args.ref)
    text_sets = (
        {} if args.skip_text else _parse_text_sets(args.text_set, tok, args.seq_len)
    )

    candidates: list[tuple[str, Path | None]] = [("stock", None)]
    for raw in args.candidate:
        if "=" not in raw:
            raise SystemExit(f"--candidate must be name=path, got {raw!r}")
        cname, cpath = raw.split("=", 1)
        candidates.append((cname, Path(cpath)))

    teacher_cache = None
    if args.teacher_cache and args.teacher_cache.exists() and not args.skip_text:
        teacher_cache = torch.load(args.teacher_cache, weights_only=False)
    ref_decision_rows = None

    report = {
        "suite_version": SUITE_VERSION,
        "git_sha": _git_sha(),
        "ref_model": str(args.ref),
        "device": args.device,
        "eval_dtype": args.eval_dtype,
        "seq_len": args.seq_len,
        "prompts_sha256": _sha256_file(df.PROMPTS) if not args.skip_decision else None,
        "code_tasks_sha256": _sha256_json(list(CODE_TASKS))
        if not args.skip_code
        else None,
        "text_sets_sha256": {k: v["sha256"] for k, v in text_sets.items()},
        "results": {},
    }

    text_bs = (
        args.text_batch_size
        if args.text_batch_size > 0
        else (4 if dev.type == "cuda" else 1)
    )
    gen_bs = (
        args.gen_batch_size
        if args.gen_batch_size > 0
        else (8 if dev.type == "cuda" else 1)
    )

    for cname, cpath in candidates:
        tc0 = time.time()
        model, meta = load_model_for_eval(args.ref, cpath, eval_dtype=eval_dtype)
        model.to(dev)
        entry: dict = {
            "format": meta["format"],
            "path": meta["path"],
            "size": meta["size"],
        }

        if not args.skip_text and text_sets:
            text_res, got_cache = eval_text_sets(
                model,
                text_sets,
                dev,
                teacher_cache=teacher_cache if cname != "stock" else None,
                batch_size=text_bs,
            )
            entry["text"] = text_res
            if cname == "stock":
                teacher_cache = got_cache
                if args.teacher_cache:
                    args.teacher_cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(teacher_cache, args.teacher_cache)

        if not args.skip_decision:
            dec = eval_decision_fidelity(
                model,
                tok,
                dev,
                ref_rows=ref_decision_rows if cname != "stock" else None,
                limit=args.decision_limit,
                batch_size=gen_bs,
            )
            if cname == "stock":
                ref_decision_rows = {r["id"]: r for r in dec["rows"]}
            entry["decision"] = dec

        if not args.skip_code:
            entry["code"] = eval_code_tasks(
                model, tok, dev, limit=args.code_limit, batch_size=gen_bs
            )

        entry["eval_sec"] = round(time.time() - tc0, 2)
        report["results"][cname] = entry
        model.cpu()
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        report["total_sec"] = round(time.time() - t0, 2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"[eval_suite] finished {cname} ({entry['eval_sec']:.1f}s)", flush=True)

    md, _ = format_compare_markdown([report])
    print("\n" + md, flush=True)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    reps = [json.loads(Path(p).read_text()) for p in args.reports]
    md, warnings = format_compare_markdown(reps)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    print(md)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--ref", type=Path, required=True)
    r.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="name=path to checkpoint or workdir",
    )
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument(
        "--eval-dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    r.add_argument("--seq-len", type=int, default=1024)
    r.add_argument("--text-set", action="append", default=[], help="name=path:n_seqs")
    r.add_argument("--teacher-cache", type=Path, default=None)
    r.add_argument("--text-batch-size", type=int, default=0)
    r.add_argument("--gen-batch-size", type=int, default=0)
    r.add_argument("--decision-limit", type=int, default=0)
    r.add_argument("--code-limit", type=int, default=0)
    r.add_argument("--skip-text", action="store_true")
    r.add_argument("--skip-decision", action="store_true")
    r.add_argument("--skip-code", action="store_true")

    c = sub.add_parser("compare")
    c.add_argument("reports", nargs="+")

    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
