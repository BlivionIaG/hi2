# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU tests for experiments/eval_suite.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import eval_suite as es  # noqa: E402

from hi2.calibrate import Config, build_table, encode_with_picks  # noqa: E402
from hi2.encode_v4 import quantize_linear_v4  # noqa: E402
from hi2.executor import Executor  # noqa: E402
from hi2.format import HI2Tensor  # noqa: E402
from hi2.format_v4 import HI2V4Tensor  # noqa: E402
from hi2.stats import ColumnStats  # noqa: E402

REF_SOLUTIONS = {
    "fibonacci": """
    if n < 2:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
""",
    "binary_search": """
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""",
    "is_balanced": """
    pairs = {')': '(', ']': '[', '}': '{'}
    st = []
    for ch in s:
        if ch in '([{':
            st.append(ch)
        elif ch in pairs:
            if not st or st.pop() != pairs[ch]:
                return False
    return not st
""",
    "merge_intervals": """
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [intervals[0]]
    for a, b in intervals[1:]:
        pa, pb = out[-1]
        if a <= pb:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out
""",
    "flatten": """
    out = []
    for x in items:
        if isinstance(x, list):
            out.extend(flatten(x))
        else:
            out.append(x)
    return out
""",
    "rle_encode": """
    if not s:
        return []
    out = []
    cur, cnt = s[0], 0
    for ch in s:
        if ch == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur, cnt = ch, 1
    out.append((cur, cnt))
    return out
""",
    "two_sum": """
    seen = {}
    for i, v in enumerate(nums):
        if target - v in seen:
            return (seen[target - v], i)
        seen[v] = i
    return None
""",
    "longest_common_prefix": """
    if not strs:
        return ""
    pref = strs[0]
    for s in strs[1:]:
        while not s.startswith(pref):
            pref = pref[:-1]
    return pref
""",
    "matrix_transpose": """
    return [list(col) for col in zip(*m)] if m else []
""",
    "chunk_list": """
    return [items[i : i + size] for i in range(0, len(items), size)]
""",
    "roman_to_int": """
    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    tot = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        if i + 1 < len(s) and v < vals[s[i + 1]]:
            tot -= v
        else:
            tot += v
    return tot
""",
    "levenshtein": """
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            ndp.append(min(ndp[-1] + 1, dp[j] + 1, dp[j - 1] + cost))
        dp = ndp
    return dp[-1]
""",
    "valid_anagram": """
    return sorted(a) == sorted(b)
""",
    "gcd_list": """
    import math
    g = 0
    for v in nums:
        g = math.gcd(g, v)
    return g
""",
    "dedupe_preserve": """
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
""",
    "top_k_frequent": """
    from collections import Counter
    cnt = Counter(nums)
    return [v for v, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
""",
}


def test_code_tasks_reference_solutions_pass_and_bad_code_fails():
    assert len(es.CODE_TASKS) == 16
    for task in es.CODE_TASKS:
        r = es.run_code_task(
            task["prompt"], task["fn_name"], REF_SOLUTIONS[task["id"]], task["tests"]
        )
        assert r["syntax_ok"] and r["passed"], f"{task['id']} failed: {r}"

    t0 = es.CODE_TASKS[0]
    syn_fail = es.run_code_task(
        t0["prompt"], t0["fn_name"], "    if n < 2\n        return n\n", t0["tests"]
    )
    assert not syn_fail["syntax_ok"] and not syn_fail["passed"]

    wrong = es.run_code_task(
        t0["prompt"], t0["fn_name"], "    return 42\n", t0["tests"]
    )
    assert wrong["syntax_ok"] and not wrong["passed"]

    loop = es.run_code_task(
        t0["prompt"],
        t0["fn_name"],
        "    while True:\n        pass\n",
        t0["tests"],
        timeout=0.3,
    )
    assert (
        loop["syntax_ok"] and not loop["passed"] and loop["error"] == "TimeoutExpired"
    )


def test_extract_function_handles_raw_and_fenced_completions():
    prompt = "def foo(x: int) -> int:\n"
    raw = es.extract_function_code(prompt, "    return x + 1\nassert False\n", "foo")
    assert "return x + 1" in raw and "assert False" not in raw

    fenced = es.extract_function_code(
        prompt,
        "```python\ndef foo(x: int) -> int:\n    return x * 2\n```\nextra",
        "foo",
    )
    assert (
        fenced.startswith("def foo(")
        and "return x * 2" in fenced
        and "extra" not in fenced
    )


def test_eval_suite_compare_table_and_mismatch_warning():
    rep_a = {
        "suite_version": es.SUITE_VERSION,
        "eval_dtype": "float32",
        "text_sets_sha256": {"wiki": "aaa"},
        "prompts_sha256": "bbb",
        "results": {
            "stock": {
                "format": "stock",
                "size": None,
                "text": {"wiki": {"kl_nats": 0.0, "top1": 1.0}},
                "decision": {"tool_agree": 1.0, "tool_and_arg_agree": 1.0},
                "code": {"pass_at_1": 0.5, "syntax_ok_rate": 1.0},
            },
            "v4": {
                "format": "hi2v4",
                "size": {"actual_bpw": 3.531, "body_mib": 209.4},
                "text": {"wiki": {"kl_nats": 0.1643, "top1": 0.796}},
                "decision": {"tool_agree": 0.85, "tool_and_arg_agree": 0.75},
                "code": {"pass_at_1": 0.4375, "syntax_ok_rate": 1.0},
            },
        },
    }
    rep_b = json.loads(json.dumps(rep_a))
    rep_b["text_sets_sha256"] = {"wiki": "zzz"}
    md, warnings = es.format_compare_markdown([rep_a, rep_b])
    assert "| v4 | hi2v4 | 3.531 | 209.4 | 0.1643 (79.6%) |" in md
    assert any("text_sets_sha256" in w for w in warnings)


def test_qad_workdir_auto_detects_v32_and_v4_tensors(tmp_path: Path):
    torch.manual_seed(0)
    w = torch.randn(16, 128) * 0.05
    t_v4 = quantize_linear_v4(w, torch.full((16,), 3, dtype=torch.uint8))

    st = ColumnStats(128)
    st.update(torch.randn(64, 128))
    cfg = Config(candidates=[(2, 32), (4, 32)], rounding="nearest", effort="fast")
    ex = Executor(["cpu"])
    tab = build_table("t", w, st, cfg, ex)
    t_v32 = encode_with_picks(w, st, tab, torch.zeros(16, dtype=torch.long), cfg, ex)

    d_v4 = tmp_path / "w_v4" / "qad"
    d_v4.mkdir(parents=True)
    torch.save(
        {
            "tensors": {"model.layers.0.up.weight": t_v4},
            "norms": {"input_layernorm.weight": torch.ones(128, dtype=torch.float16)},
        },
        d_v4 / "layer000.pt",
    )
    t_map, d_map = es.load_workdir_overlay(tmp_path / "w_v4")
    assert isinstance(t_map["model.layers.0.up.weight"], HI2V4Tensor)
    assert "model.layers.0.input_layernorm.weight" in d_map

    d_fk = tmp_path / "w_v32"
    d_fk.mkdir(parents=True)
    torch.save(
        {
            "tensors": {"model.layers.0.up.weight": t_v32},
            "dense": {"model.norm.weight": torch.ones(128, dtype=torch.float16)},
        },
        d_fk / "final_kl.pt",
    )
    t_map2, d_map2 = es.load_workdir_overlay(d_fk)
    assert isinstance(t_map2["model.layers.0.up.weight"], HI2Tensor)
    assert "model.norm.weight" in d_map2


def test_eval_text_sets_batched_parity_and_batched_gen_order():
    class _Out:
        def __init__(self, logits):
            self.logits = logits

    class _DummyLM(torch.nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, use_cache=False):
            return _Out(self.head(self.emb(input_ids)))

        def generate(self, input_ids, attention_mask=None, max_new_tokens=4, **kwargs):
            last = input_ids[:, -1:]
            ext = torch.cat(
                [(last + k) % 32 for k in range(1, max_new_tokens + 1)], dim=1
            )
            return torch.cat([input_ids, ext], dim=1)

    class _DummyTok:
        eos_token_id = 0
        pad_token_id = None
        padding_side = "right"

        def encode(self, text: str):
            return [1 + (ord(c) % 20) for c in text]

        def __call__(self, texts, return_tensors="pt", padding=False):
            if isinstance(texts, str):
                ids = torch.tensor([self.encode(texts)], dtype=torch.long)
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            seqs = [self.encode(t) for t in texts]
            mx = max(len(s) for s in seqs)
            pad = (
                self.pad_token_id
                if self.pad_token_id is not None
                else self.eos_token_id
            )
            out = []
            mask = []
            for s in seqs:
                p = [pad] * (mx - len(s))
                out.append(p + s if self.padding_side == "left" else s + p)
                mask.append(
                    ([0] * len(p) + [1] * len(s))
                    if self.padding_side == "left"
                    else ([1] * len(s) + [0] * len(p))
                )
            return {
                "input_ids": torch.tensor(out, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

        def decode(self, ids, skip_special_tokens=True):
            return ",".join(str(int(x)) for x in ids)

    lm = _DummyLM()
    sets = {
        "d": {
            "sha256": "abc",
            "ids": torch.randint(1, 32, (4, 12)),
        }
    }
    m1, cache1 = es.eval_text_sets(lm, sets, torch.device("cpu"), batch_size=1)
    mb, cacheb = es.eval_text_sets(lm, sets, torch.device("cpu"), batch_size=2)
    assert abs(m1["d"]["ppl"] - mb["d"]["ppl"]) < 1e-4

    # Perturb model slightly and check batched KL matches unbatched KL
    with torch.no_grad():
        lm.head.weight.add_(0.05)
    s1, _ = es.eval_text_sets(
        lm, sets, torch.device("cpu"), teacher_cache=cache1, batch_size=1
    )
    sb, _ = es.eval_text_sets(
        lm, sets, torch.device("cpu"), teacher_cache=cacheb, batch_size=2
    )
    assert abs(s1["d"]["kl_nats"] - sb["d"]["kl_nats"]) < 1e-4
    assert s1["d"]["top1"] == sb["d"]["top1"]

    tok = _DummyTok()
    prompts = ["a", "much longer prompt", "bb", "xyz123"]
    g1 = es._batched_generate(
        lm, tok, prompts, torch.device("cpu"), max_new_tokens=3, batch_size=1
    )
    g2 = es._batched_generate(
        lm, tok, prompts, torch.device("cpu"), max_new_tokens=3, batch_size=2
    )
    assert g1 == g2
    assert tok.padding_side == "right" and tok.pad_token_id is None
