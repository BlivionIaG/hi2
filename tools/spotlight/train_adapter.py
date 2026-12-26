#!/usr/bin/env python3
"""Model-agnostic Spotlight sidecar adapter trainer & bundle generator.

Supports two extraction backends:
  1. `hix2-serve` (zero-BF16 mode): extracts exact `[n_global_layers, n_q_heads]`
     per-head attention scores from a running `hix2 serve` endpoint via
     `POST /v1/spotlight` with `per_head: true`, matching the quantized weights
     being served. Runs in pure Python stdlib (optional NumPy acceleration).
  2. `hf-torch` (optional PyTorch `mps`/`cuda`/`cpu` backbone mode): hooks the
     global full-attention layers of a HuggingFace checkpoint (e.g. LFM3-Omni-2B
     or LFM3-1.7B) and jointly learns per-head softmax temperatures `head_temps`,
     `head_weights`, calibration parameters, and a 2-layer SiLU MLP. All `torch`
     imports are strictly lazy.

Outputs a complete collision-free bundle under `<out-root>/<adapter-slug>/` via
`model_card.write_adapter_bundle(...)`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
import operator
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import model_card  # noqa: E402

_MUL = operator.mul


@dataclass
class SpotlightExample:
    """One context-pruning example (`items + query -> hard/soft labels`)."""

    query: str
    items: list[str]
    hard_labels: list[float]
    soft_scores: list[float] | None = None
    source_id: str = ""
    timestamp: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PooledExample:
    """Pooled per-(item, head) feature matrices matching `hix2` SpotlightHead."""

    f_mean: list[list[float]]  # [N, H]
    f_max: list[list[float]]  # [N, H]
    f_sum: list[list[float]]  # [N, H]
    f_log: list[list[float]]  # [N, H] = log1p(100 * max(0, f_sum))
    hard_labels: list[float]  # [N]
    soft_scores: list[float] | None  # [N] or None
    item_tokens: list[int]  # [N] approximate token lengths
    source_id: str = ""


def resolve_spotlight_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith("/v1/spotlight"):
        return clean
    return f"{clean}/v1/spotlight"


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _silu(x: float) -> tuple[float, float]:
    """Returns `(silu(x), d_silu/dx)`."""
    s = sigmoid(x)
    y = x * s
    dy = s * (1.0 + x * (1.0 - s))
    return y, dy


def _bce_with_logits(logit: float, target: float) -> float:
    if logit >= 0.0:
        return logit - logit * target + math.log1p(math.exp(-min(logit, 60.0)))
    return -logit * target + math.log1p(math.exp(max(logit, -60.0)))


# ---------------------------------------------------------------------------
# Held-out ranking, calibration & token-savings metrics (pure Python)
# ---------------------------------------------------------------------------


def binary_auroc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with average ranks for ties."""
    pos_count = sum(1 for y in labels if y >= 0.5)
    neg_count = len(labels) - pos_count
    if pos_count == 0 or neg_count == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] >= 0.5:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - pos_count * (pos_count + 1) * 0.5) / float(pos_count * neg_count)


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Equal-width bin Expected Calibration Error (ECE)."""
    if not probs:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        pc = min(1.0, max(0.0, float(p)))
        bi = min(n_bins - 1, int(pc * n_bins))
        bins[bi].append((pc, 1.0 if y >= 0.5 else 0.0))
    total = float(len(probs))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        mean_p = sum(x[0] for x in b) / len(b)
        mean_y = sum(x[1] for x in b) / len(b)
        ece += (len(b) / total) * abs(mean_p - mean_y)
    return ece


def tokens_saved_at_recall(
    scores: Sequence[float],
    labels: Sequence[float],
    item_tokens: Sequence[int] | None,
    target_recall: float,
) -> float:
    """Fraction of context tokens pruned when keeping the smallest top prefix reaching `target_recall`.

    Uses pessimistic tie-breaking (negatives ordered before positives on equal scores)
    so degenerate constant scorers cannot report inflated savings.
    """
    n_pos = sum(1 for y in labels if y >= 0.5)
    if n_pos == 0 or not scores:
        return 0.0
    toks = [max(1, int(t)) for t in item_tokens] if item_tokens and len(item_tokens) == len(scores) else [1] * len(scores)
    total_toks = float(sum(toks))
    needed = max(1, math.ceil(target_recall * n_pos - 1e-12))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], 0 if labels[i] < 0.5 else 1, i))
    kept_toks = 0.0
    found_pos = 0
    for idx in order:
        kept_toks += toks[idx]
        if labels[idx] >= 0.5:
            found_pos += 1
            if found_pos >= needed:
                break
    return min(1.0, max(0.0, 1.0 - kept_toks / max(1.0, total_toks)))


def compute_ranking_metrics(
    examples: Sequence[tuple[Sequence[float], Sequence[float], Sequence[int] | None]],
    *,
    scores_are_probs: bool = False,
) -> dict[str, float]:
    """Computes full SWE localization + calibration metrics across examples.

    Each element of `examples` is `(raw_logits_or_probs, hard_labels, item_tokens_or_None)`.
    Uses pessimistic tie-breaking so constant scorers never inflate top-k metrics.
    """
    hit_k = {1: 0, 3: 0, 5: 0, 10: 0}
    mrr_sum = 0.0
    ndcg_sum = 0.0
    macro_aucs: list[float] = []
    all_probs: list[float] = []
    all_labels: list[float] = []
    pos_probs: list[float] = []
    neg_probs: list[float] = []
    bce_total = 0.0
    save95_sum = 0.0
    save99_sum = 0.0
    n_valid = 0

    for vals, labels, toks in examples:
        n_pos = sum(1 for y in labels if y >= 0.5)
        if n_pos == 0 or len(labels) < 2 or len(vals) != len(labels):
            continue
        n_valid += 1
        if scores_are_probs:
            probs = [min(1.0, max(0.0, float(v))) for v in vals]
            bce_total += sum(
                -(
                    (1.0 if y >= 0.5 else 0.0) * math.log(max(1e-7, p))
                    + (0.0 if y >= 0.5 else 1.0) * math.log(max(1e-7, 1.0 - p))
                )
                for p, y in zip(probs, labels)
            ) / len(probs)
        else:
            probs = [sigmoid(float(v)) for v in vals]
            bce_total += sum(_bce_with_logits(float(v), 1.0 if y >= 0.5 else 0.0) for v, y in zip(vals, labels)) / len(vals)

        order = sorted(range(len(probs)), key=lambda i: (-probs[i], 0 if labels[i] < 0.5 else 1, i))
        for k in (1, 3, 5, 10):
            top = order[: min(k, len(order))]
            if any(labels[idx] >= 0.5 for idx in top):
                hit_k[k] += 1

        rr = 0.0
        for rank, idx in enumerate(order[:10], start=1):
            if labels[idx] >= 0.5:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = 0.0
        for rank, idx in enumerate(order[: min(10, len(order))], start=1):
            if labels[idx] >= 0.5:
                dcg += 1.0 / math.log2(rank + 1.0)
        ideal_k = min(10, n_pos)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_k + 1))
        ndcg_sum += dcg / max(1e-12, idcg)

        ex_auc = binary_auroc(probs, labels)
        if ex_auc is not None:
            macro_aucs.append(ex_auc)
        all_probs.extend(probs)
        all_labels.extend(1.0 if y >= 0.5 else 0.0 for y in labels)
        for p, y in zip(probs, labels):
            if y >= 0.5:
                pos_probs.append(p)
            else:
                neg_probs.append(p)

        save95_sum += tokens_saved_at_recall(probs, labels, toks, 0.95)
        save99_sum += tokens_saved_at_recall(probs, labels, toks, 0.99)

    denom = float(max(1, n_valid))
    micro_auc = binary_auroc(all_probs, all_labels)
    return {
        "n_examples": float(n_valid),
        "bce": bce_total / denom,
        "hit@1": hit_k[1] / denom,
        "hit@3": hit_k[3] / denom,
        "hit@5": hit_k[5] / denom,
        "hit@10": hit_k[10] / denom,
        "mrr@10": mrr_sum / denom,
        "ndcg@10": ndcg_sum / denom,
        "macro_auroc": (sum(macro_aucs) / len(macro_aucs)) if macro_aucs else 0.5,
        "micro_auroc": micro_auc if micro_auc is not None else 0.5,
        "ece": expected_calibration_error(all_probs, all_labels),
        "tokens_saved@95%_recall": save95_sum / denom,
        "tokens_saved@99%_recall": save99_sum / denom,
        "pos_mean_prob": (sum(pos_probs) / len(pos_probs)) if pos_probs else 0.0,
        "neg_mean_prob": (sum(neg_probs) / len(neg_probs)) if neg_probs else 0.0,
    }


# ---------------------------------------------------------------------------
# Chronological, file-order-unbiased SWE git diff & JSONL data loaders
# ---------------------------------------------------------------------------


_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")


def parse_unified_diff_to_items(
    diff_text: str,
    *,
    query: str,
    source_id: str = "",
    timestamp: int = 0,
    max_lines_per_file: int = 40,
) -> list[SpotlightExample]:
    """Converts a unified diff into file-tagged candidate items with binary edit labels."""
    by_file: dict[str, tuple[list[str], list[float]]] = {}
    cur_file: str | None = None
    in_hunk = False

    for line in diff_text.splitlines():
        m = _DIFF_FILE_RE.match(line)
        if m:
            cur_file = m.group(2)
            in_hunk = False
            continue
        if line.startswith("@@"):
            in_hunk = True
            continue
        if cur_file is None or not in_hunk:
            continue
        if line.startswith(("--- ", "+++ ", "\\ No newline")):
            continue
        items, labels = by_file.setdefault(cur_file, ([], []))
        if len(items) >= max_lines_per_file:
            continue
        if line.startswith("+"):
            content = line[1:]
            if content.strip():
                items.append(f"{cur_file} | {content}")
                labels.append(1.0)
        elif line.startswith("-"):
            content = line[1:]
            if content.strip():
                items.append(f"{cur_file} | {content}")
                labels.append(1.0)
        elif line.startswith(" "):
            items.append(f"{cur_file} | {line[1:]}")
            labels.append(0.0)

    out: list[SpotlightExample] = []
    for fname, (f_items, f_labels) in by_file.items():
        if any(y >= 0.5 for y in f_labels):
            out.append(
                SpotlightExample(
                    query=query,
                    items=[f"# File: {fname}"] + f_items,
                    hard_labels=[0.0] + f_labels,
                    source_id=f"{source_id}:{fname}" if source_id else fname,
                    timestamp=timestamp,
                    meta={"file": fname, **({"commit_id": source_id} if source_id else {})},
                )
            )
    return out


def extract_git_repo_examples(
    repo_paths: Sequence[str | Path],
    *,
    max_commits_per_repo: int = 40,
    max_items: int = 96,
    max_pos_frac: float = 0.5,
    seed: int = 42,
    add_distractors: bool = True,
) -> list[SpotlightExample]:
    """Extracts chronologically ordered, file-order-unbiased SWE localization examples.

    Commits are sorted oldest -> newest so splitting `train` then `eval` guarantees
    zero future leakage. Distractor file blocks from other commits are interleaved
    and shuffled so the edited file appears uniformly across start/middle/end.
    """
    raw: list[SpotlightExample] = []
    for repo in repo_paths:
        rp = Path(repo)
        if not (rp / ".git").exists():
            # Allow git worktrees where `.git` is a file, or bare check via rev-parse.
            chk = subprocess.run(
                ["git", "-C", str(rp), "rev-parse", "--git-dir"],
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode != 0:
                raise ValueError(f"Not a git repository: {rp}")
        log_proc = subprocess.run(
            ["git", "-C", str(rp), "log", "--no-merges", f"-n{max_commits_per_repo}", "--format=%H\t%ct\t%s"],
            capture_output=True,
            text=True,
            check=True,
        )
        commits: list[tuple[int, str, str]] = []
        for line in log_proc.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) < 3:
                continue
            sha, ct_str, subj = parts
            if not subj.strip():
                continue
            try:
                ct = int(ct_str)
            except ValueError:
                ct = 0
            commits.append((ct, sha, subj.strip()))
        # Oldest first for leak-free chronological train/eval split.
        commits.sort(key=lambda c: (c[0], c[1]))
        for ct, sha, subj in commits:
            diff_proc = subprocess.run(
                ["git", "-C", str(rp), "show", "--unified=5", "--no-color", "--format=", sha],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            if diff_proc.returncode != 0 or not diff_proc.stdout.strip():
                continue
            raw.extend(
                parse_unified_diff_to_items(
                    diff_proc.stdout,
                    query=subj,
                    source_id=f"{rp.name}@{sha[:10]}",
                    timestamp=ct,
                )
            )

    raw.sort(key=lambda ex: (ex.timestamp, ex.source_id))
    return enrich_with_shuffled_distractors(
        raw,
        max_items=max_items,
        max_pos_frac=max_pos_frac,
        seed=seed,
        add_distractors=add_distractors,
    )


def enrich_with_shuffled_distractors(
    raw_examples: Sequence[SpotlightExample],
    *,
    max_items: int = 96,
    max_pos_frac: float = 0.5,
    seed: int = 42,
    add_distractors: bool = True,
) -> list[SpotlightExample]:
    neg_blocks: list[tuple[str, list[str]]] = []
    for ex in raw_examples:
        cur_neg = [it for it, lbl in zip(ex.items, ex.hard_labels) if lbl < 0.5 and not it.startswith("# File: ")]
        if len(cur_neg) >= 4:
            neg_blocks.append((ex.source_id, cur_neg[:32]))

    if not add_distractors or len(neg_blocks) < 2:
        return [
            ex
            for ex in raw_examples
            if sum(1 for y in ex.hard_labels if y >= 0.5) >= 1
            and (sum(1 for y in ex.hard_labels if y >= 0.5) / max(1, len(ex.hard_labels))) <= max_pos_frac
        ]

    rng = random.Random(seed)
    enriched: list[SpotlightExample] = []
    target_cap = max(16, max_items // 2)
    for ex in raw_examples:
        t_items = list(ex.items[:target_cap])
        t_labels = list(ex.hard_labels[:target_cap])
        if sum(1 for y in t_labels if y >= 0.5) == 0:
            continue
        blocks: list[tuple[list[str], list[float]]] = [(t_items, t_labels)]
        rem = max(0, max_items - len(t_items))
        candidates = [blk for sid, blk in neg_blocks if sid != ex.source_id]
        rng.shuffle(candidates)
        for blk in candidates:
            if rem < 4:
                break
            fname = blk[0].split(" | ", 1)[0] if " | " in blk[0] else "distractor.txt"
            take = min(len(blk), max(6, max_items // 5), rem - 1)
            b_items = [f"# File: {fname}"] + blk[:take]
            blocks.append((b_items, [0.0] * len(b_items)))
            rem -= len(b_items)
        rng.shuffle(blocks)
        items = [it for b_it, _ in blocks for it in b_it]
        labels = [lb for _, b_lb in blocks for lb in b_lb]
        n_pos = sum(1 for y in labels if y >= 0.5)
        if n_pos >= 1 and (n_pos / max(1, len(labels))) <= max_pos_frac:
            enriched.append(
                SpotlightExample(
                    query=ex.query,
                    items=items,
                    hard_labels=labels,
                    soft_scores=ex.soft_scores,
                    source_id=ex.source_id,
                    timestamp=ex.timestamp,
                    meta=dict(ex.meta),
                )
            )
    return enriched


def load_jsonl_examples(path: str | Path) -> list[SpotlightExample]:
    examples: list[SpotlightExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts = int(row.get("timestamp") or row.get("commit_time") or 0)
            if "patch" in row and "items" not in row and "lines" not in row:
                q = str(row.get("problem_statement") or row.get("question") or row.get("query") or "")
                if q:
                    examples.extend(
                        parse_unified_diff_to_items(
                            row["patch"],
                            query=q,
                            source_id=str(row.get("instance_id", f"row-{idx}")),
                            timestamp=ts,
                        )
                    )
                continue
            items = [str(x) for x in (row.get("items") or row.get("lines") or [])]
            query = str(row.get("query") or row.get("question") or "")
            hard = [float(x) for x in (row.get("hard_labels") or row.get("labels") or [0.0] * len(items))]
            soft_raw = row.get("soft_scores") or row.get("scores")
            soft = [float(x) for x in soft_raw] if soft_raw is not None else None
            if items and query and len(hard) == len(items):
                if soft is not None and len(soft) != len(items):
                    soft = None
                examples.append(
                    SpotlightExample(
                        query=query,
                        items=items,
                        hard_labels=hard,
                        soft_scores=soft,
                        source_id=str(row.get("id", f"row-{idx}")),
                        timestamp=ts,
                    )
                )
    return examples


def _split_group_key(ex: SpotlightExample, fallback_idx: int) -> tuple[str, str]:
    """Returns a stable grouping key so multi-file commits/patches never split across train/eval."""
    commit_id = ex.meta.get("commit_id") or ex.meta.get("commit_sha")
    if commit_id:
        return ("commit", str(commit_id))
    if "@" in ex.source_id and ":" in ex.source_id:
        return ("commit", ex.source_id.split(":", 1)[0])
    if ex.source_id:
        return ("example", ex.source_id)
    return ("index", str(fallback_idx))


def chronological_split(
    examples: Sequence[SpotlightExample],
    eval_frac: float = 0.25,
) -> tuple[list[SpotlightExample], list[SpotlightExample]]:
    """Splits example groups chronologically (oldest -> train, newest -> eval) with zero future leakage.

    Multi-file examples sharing a commit/patch ID are always kept together in the same split.
    Raises `ValueError` when fewer than 2 distinct groups are provided instead of duplicating
    a training example/commit into held-out evaluation.
    """
    if not examples:
        raise ValueError("Cannot split empty example list into train and eval.")

    has_timestamps = any(ex.timestamp != 0 for ex in examples)
    groups_map: dict[tuple[str, str], list[SpotlightExample]] = {}
    group_order: list[tuple[str, str]] = []
    for idx, ex in enumerate(examples):
        gkey = _split_group_key(ex, idx)
        if gkey not in groups_map:
            groups_map[gkey] = []
            group_order.append(gkey)
        groups_map[gkey].append(ex)

    if len(group_order) < 2:
        raise ValueError(
            "Need at least 2 distinct examples/commits for a leak-free train/eval split; "
            f"got {len(group_order)} group ({len(examples)} example(s))."
        )

    if has_timestamps:
        group_order.sort(key=lambda gk: (min(ex.timestamp for ex in groups_map[gk]), gk))
        for gk in group_order:
            groups_map[gk].sort(key=lambda ex: (ex.timestamp, ex.source_id))

    n_eval_groups = max(1, min(len(group_order) - 1, round(len(group_order) * eval_frac)))
    split_at = len(group_order) - n_eval_groups
    train_out = [ex for gk in group_order[:split_at] for ex in groups_map[gk]]
    eval_out = [ex for gk in group_order[split_at:] for ex in groups_map[gk]]
    return train_out, eval_out


def generate_synthetic_examples(
    *,
    num_examples: int = 20,
    items_per_example: int = 20,
    n_global_layers: int = 6,
    n_q_heads: int = 16,
    seed: int = 42,
) -> tuple[list[SpotlightExample], list[SpotlightExample], list[PooledExample], list[PooledExample]]:
    """Generates deterministic multi-file SWE localization examples and synthetic per-head features."""
    rng = random.Random(seed)
    n_heads = n_global_layers * n_q_heads
    # Select a sparse subset of informative retrieval heads (realistic LLM behavior).
    informative_heads = sorted(rng.sample(range(n_heads), k=max(2, min(8, n_heads // 8))))
    anti_heads = sorted(set(rng.sample(range(n_heads), k=max(1, min(4, n_heads // 16)))) - set(informative_heads))

    raw_examples: list[SpotlightExample] = []
    pooled_all: list[PooledExample] = []
    files = ("src/router.zig", "src/cache.zig", "src/auth.zig", "src/http.zig")

    for ei in range(num_examples):
        target_file = files[ei % len(files)]
        other_files = [f for f in files if f != target_file]
        n_blocks = 3
        blk_sz = max(4, items_per_example // n_blocks)
        target_pos_block = ei % n_blocks  # unbiased start/middle/end rotation
        items: list[str] = []
        labels: list[float] = []
        for bi in range(n_blocks):
            fname = target_file if bi == target_pos_block else other_files[(bi + ei) % len(other_files)]
            items.append(f"# File: {fname}")
            labels.append(0.0)
            for li in range(blk_sz - 1):
                is_pos = bi == target_pos_block and li in (1, 2)
                tag = "verify_patch_target" if is_pos else f"helper_noop_{bi}_{li}"
                items.append(f"{fname} | fn {tag}_{ei}() {{ return {li}; }}")
                labels.append(1.0 if is_pos else 0.0)

        n_it = len(items)
        f_mean = [[0.0] * n_heads for _ in range(n_it)]
        f_max = [[0.0] * n_heads for _ in range(n_it)]
        f_sum = [[0.0] * n_heads for _ in range(n_it)]
        f_log = [[0.0] * n_heads for _ in range(n_it)]

        for ii in range(n_it):
            y = labels[ii]
            for hi in range(n_heads):
                base = rng.uniform(0.005, 0.025)
                if hi in informative_heads:
                    s = base + (rng.uniform(0.14, 0.30) if y >= 0.5 else rng.uniform(0.0, 0.04))
                    mx = s * rng.uniform(1.05, 1.45)
                elif hi in anti_heads:
                    s = base + (rng.uniform(0.0, 0.01) if y >= 0.5 else rng.uniform(0.18, 0.36))
                    mx = s * rng.uniform(1.0, 1.25)
                else:
                    s = base + rng.uniform(0.0, 0.05)
                    mx = s * rng.uniform(1.0, 1.35)
                mn = s * rng.uniform(0.6, 1.0)
                f_mean[ii][hi] = mn
                f_max[ii][hi] = mx
                f_sum[ii][hi] = s
                f_log[ii][hi] = math.log1p(100.0 * max(0.0, s))

        ex = SpotlightExample(
            query=f"Fix bug in {target_file} verify_patch_target_{ei}",
            items=items,
            hard_labels=labels,
            source_id=f"synthetic-{ei:04d}",
            timestamp=1_700_000_000 + ei * 3600,
        )
        raw_examples.append(ex)
        pooled_all.append(
            PooledExample(
                f_mean=f_mean,
                f_max=f_max,
                f_sum=f_sum,
                f_log=f_log,
                hard_labels=list(labels),
                soft_scores=None,
                item_tokens=[estimate_tokens(it) for it in items],
                source_id=ex.source_id,
            )
        )

    split_at = max(1, min(len(raw_examples) - 1, round(len(raw_examples) * 0.70)))
    return raw_examples[:split_at], raw_examples[split_at:], pooled_all[:split_at], pooled_all[split_at:]


# ---------------------------------------------------------------------------
# Backend 1: `hix2-serve` zero-BF16 per-head attention extraction
# ---------------------------------------------------------------------------


def _post_json(url: str, payload: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"POST {url} failed with HTTP {exc.code}: {body}") from exc


def _extract_head_matrix_from_response(
    resp: dict[str, Any],
    n_items: int,
    expected_keys: list[tuple[int, int]] | None,
) -> tuple[list[tuple[int, int]], list[list[float]]]:
    hs_list = resp.get("head_scores")
    if not isinstance(hs_list, list) or not hs_list:
        raise ValueError("Server response missing non-empty 'head_scores' (is per_head supported on this engine?)")
    by_key: dict[tuple[int, int], list[float]] = {}
    for entry in hs_list:
        key = (int(entry["layer"]), int(entry["head"]))
        col = [0.0] * n_items
        for item in entry.get("results", []):
            line_1 = int(item["line"])
            if 1 <= line_1 <= n_items:
                sc = float(item["score"])
                if math.isfinite(sc):
                    col[line_1 - 1] = sc
        by_key[key] = col

    keys = sorted(by_key.keys()) if expected_keys is None else expected_keys
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise ValueError(f"Server response missing expected (layer, head) keys: {missing[:4]}")

    mat = [[by_key[k][ii] for k in keys] for ii in range(n_items)]
    return keys, mat


def extract_pooled_from_hix2_serve(
    url: str,
    examples: Sequence[SpotlightExample],
    *,
    expected_shape: tuple[int, int] | None = None,
    timeout: float = 60.0,
) -> tuple[list[PooledExample], int, int]:
    """Queries `POST /v1/spotlight` with `per_head: true` for exact `mean`, `max`, `sum`, `log1p(100*sum)`."""
    endpoint = resolve_spotlight_url(url)
    head_keys: list[tuple[int, int]] | None = None
    pooled: list[PooledExample] = []

    for ex in examples:
        n_items = len(ex.items)
        mats: dict[str, list[list[float]]] = {}
        for agg in ("mean", "max", "sum"):
            resp = _post_json(
                endpoint,
                {
                    "query": ex.query,
                    "lines": ex.items,
                    "top_k": 0,
                    "threshold": 0.0,
                    "per_head": True,
                    "aggregation": agg,
                },
                timeout=timeout,
            )
            head_keys, mat = _extract_head_matrix_from_response(resp, n_items, head_keys)
            mats[agg] = mat

        f_sum = mats["sum"]
        f_log = [[math.log1p(100.0 * max(0.0, v)) for v in row] for row in f_sum]
        pooled.append(
            PooledExample(
                f_mean=mats["mean"],
                f_max=mats["max"],
                f_sum=f_sum,
                f_log=f_log,
                hard_labels=list(ex.hard_labels),
                soft_scores=list(ex.soft_scores) if ex.soft_scores is not None else None,
                item_tokens=[estimate_tokens(it) for it in ex.items],
                source_id=ex.source_id,
            )
        )

    assert head_keys is not None and len(head_keys) > 0
    layers = sorted({k[0] for k in head_keys})
    heads = sorted({k[1] for k in head_keys})
    n_global = len(layers)
    n_q = len(heads)
    if n_global * n_q != len(head_keys):
        raise ValueError(
            f"Non-rectangular per_head grid from server: {len(head_keys)} entries across {n_global} layers and {n_q} heads"
        )
    if expected_shape is not None and (n_global, n_q) != expected_shape:
        raise ValueError(f"Server reported head shape [{n_global}, {n_q}], expected {list(expected_shape)}")
    return pooled, n_global, n_q


# ---------------------------------------------------------------------------
# Pure-Python sidecar head & AdamW trainer (zero mandatory third-party deps)
# ---------------------------------------------------------------------------


class PurePythonSpotlightHead:
    """Compact Spotlight sidecar head matching `hix2`'s `SpotlightHead` math exactly."""

    def __init__(
        self,
        n_global_layers: int,
        n_q_heads: int,
        mlp_hidden: int = 32,
        *,
        seed: int = 42,
    ) -> None:
        self.n_global_layers = n_global_layers
        self.n_q_heads = n_q_heads
        self.total_heads = n_global_layers * n_q_heads
        self.mlp_hidden = mlp_hidden
        self.mlp_in_dim = (4 * self.total_heads) if mlp_hidden > 0 else 0

        rng = random.Random(seed)
        init_w = 1.0 / float(self.total_heads)
        self.head_weights: list[float] = [init_w] * self.total_heads
        self.head_temps: list[float] = [1.0] * self.total_heads
        self.logit_scale: float = 1.0
        self.logit_bias: float = 0.0

        if mlp_hidden > 0:
            bound = 1.0 / math.sqrt(float(self.mlp_in_dim))
            self.mlp_w1: list[list[float]] = [
                [rng.uniform(-bound, bound) for _ in range(self.mlp_in_dim)] for _ in range(mlp_hidden)
            ]
            self.mlp_b1: list[float] = [0.0] * mlp_hidden
            self.mlp_w2: list[float] = [rng.gauss(0.0, 1e-2) for _ in range(mlp_hidden)]
            self.mlp_b2: float = 0.0
        else:
            self.mlp_w1 = []
            self.mlp_b1 = []
            self.mlp_w2 = []
            self.mlp_b2 = 0.0

    def clone_state(self) -> dict[str, Any]:
        return {
            "head_weights": list(self.head_weights),
            "head_temps": list(self.head_temps),
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
            "mlp_w1": [list(r) for r in self.mlp_w1],
            "mlp_b1": list(self.mlp_b1),
            "mlp_w2": list(self.mlp_w2),
            "mlp_b2": self.mlp_b2,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.head_weights = list(state["head_weights"])
        self.head_temps = list(state["head_temps"])
        self.logit_scale = float(state["logit_scale"])
        self.logit_bias = float(state["logit_bias"])
        self.mlp_w1 = [list(r) for r in state["mlp_w1"]]
        self.mlp_b1 = list(state["mlp_b1"])
        self.mlp_w2 = list(state["mlp_w2"])
        self.mlp_b2 = float(state["mlp_b2"])

    def forward_item(self, f_mean: list[float], f_max: list[float], f_sum: list[float], f_log: list[float]) -> float:
        lin = sum(map(_MUL, self.head_weights, f_sum))
        logit = self.logit_scale * lin + self.logit_bias
        if self.mlp_hidden > 0:
            feats = f_mean + f_max + f_sum + f_log
            mlp_out = self.mlp_b2
            for hid in range(self.mlp_hidden):
                acc = sum(map(_MUL, self.mlp_w1[hid], feats)) + self.mlp_b1[hid]
                mlp_out += self.mlp_w2[hid] * (acc * sigmoid(acc))
            logit += mlp_out
        return logit

    def evaluate(self, dataset: Sequence[PooledExample]) -> dict[str, float]:
        pairs = []
        for rec in dataset:
            logits = [
                self.forward_item(rec.f_mean[i], rec.f_max[i], rec.f_sum[i], rec.f_log[i])
                for i in range(len(rec.hard_labels))
            ]
            pairs.append((logits, rec.hard_labels, rec.item_tokens))
        return compute_ranking_metrics(pairs, scores_are_probs=False)

    def export_tensors(self) -> dict[str, Any]:
        hw_2d = [
            self.head_weights[li * self.n_q_heads : (li + 1) * self.n_q_heads]
            for li in range(self.n_global_layers)
        ]
        ht_2d = [
            self.head_temps[li * self.n_q_heads : (li + 1) * self.n_q_heads]
            for li in range(self.n_global_layers)
        ]
        out: dict[str, Any] = {
            "head_weights": hw_2d,
            "head_temps": ht_2d,
            "logit_scale": [self.logit_scale],
            "logit_bias": [self.logit_bias],
        }
        if self.mlp_hidden > 0:
            out["mlp_w1"] = self.mlp_w1
            out["mlp_b1"] = self.mlp_b1
            out["mlp_w2"] = [self.mlp_w2]
            out["mlp_b2"] = [self.mlp_b2]
        return out


def train_pure_python(
    head: PurePythonSpotlightHead,
    train_data: Sequence[PooledExample],
    eval_data: Sequence[PooledExample],
    *,
    epochs: int = 20,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
    alpha: float = 0.5,
    beta_rank: float = 0.25,
    pos_weight_cap: float = 12.0,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, float]]:
    """Trains `PurePythonSpotlightHead` with AdamW, cosine LR & best-eval checkpointing."""
    eval_before = head.evaluate(eval_data) if eval_data else {}
    h = head.total_heads
    hid_n = head.mlp_hidden
    in_d = head.mlp_in_dim

    # AdamW moments (first and second).
    m_hw = [0.0] * h
    v_hw = [0.0] * h
    m_ls = 0.0
    v_ls = 0.0
    m_lb = 0.0
    v_lb = 0.0
    m_w1 = [[0.0] * in_d for _ in range(hid_n)]
    v_w1 = [[0.0] * in_d for _ in range(hid_n)]
    m_b1 = [0.0] * hid_n
    v_b1 = [0.0] * hid_n
    m_w2 = [0.0] * hid_n
    v_w2 = [0.0] * hid_n
    m_b2 = 0.0
    v_b2 = 0.0

    # Pre-materialize pooled 4*H feature vectors once for fast epochs.
    cached_feats: list[list[list[float]]] = []
    if hid_n > 0:
        for rec in train_data:
            cached_feats.append(
                [rec.f_mean[i] + rec.f_max[i] + rec.f_sum[i] + rec.f_log[i] for i in range(len(rec.hard_labels))]
            )

    best_score = -1e9
    best_state = head.clone_state()
    if eval_before:
        best_score = (
            eval_before["mrr@10"]
            + eval_before["macro_auroc"]
            - 0.5 * eval_before["bce"]
            - 0.25 * eval_before["ece"]
        )

    rng = random.Random(seed)
    step = 0
    b1, b2, eps = 0.9, 0.999, 1e-8

    for epoch in range(epochs):
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))
        cur_lr = lr * (0.1 + 0.9 * cos_mult)
        order = list(range(len(train_data)))
        rng.shuffle(order)

        g_hw = [0.0] * h
        g_ls = 0.0
        g_lb = 0.0
        g_w1 = [[0.0] * in_d for _ in range(hid_n)]
        g_b1 = [0.0] * hid_n
        g_w2 = [0.0] * hid_n
        g_b2 = 0.0
        n_ex = float(max(1, len(order)))

        for ei in order:
            rec = train_data[ei]
            n_it = len(rec.hard_labels)
            if n_it == 0:
                continue
            labels = rec.hard_labels
            soft = rec.soft_scores
            pos_idx = [i for i, y in enumerate(labels) if y >= 0.5]
            neg_idx = [i for i, y in enumerate(labels) if y < 0.5]
            pos_w = min(pos_weight_cap, max(1.0, len(neg_idx) / max(1.0, len(pos_idx))))

            # Forward pass caching activations for backward.
            lin_vals = [0.0] * n_it
            logits = [0.0] * n_it
            h_acts: list[list[float]] = []
            dh_acts: list[list[float]] = []
            feats_ex = cached_feats[ei] if hid_n > 0 else []

            for i in range(n_it):
                lv = sum(map(_MUL, head.head_weights, rec.f_sum[i]))
                lin_vals[i] = lv
                lg = head.logit_scale * lv + head.logit_bias
                if hid_n > 0:
                    fvec = feats_ex[i]
                    ha = [0.0] * hid_n
                    dha = [0.0] * hid_n
                    mlp_out = head.mlp_b2
                    for k in range(hid_n):
                        acc = sum(map(_MUL, head.mlp_w1[k], fvec)) + head.mlp_b1[k]
                        y_silu, dy_silu = _silu(acc)
                        ha[k] = y_silu
                        dha[k] = dy_silu
                        mlp_out += head.mlp_w2[k] * y_silu
                    lg += mlp_out
                    h_acts.append(ha)
                    dh_acts.append(dha)
                logits[i] = lg

            # Gradient wrt logits (`dL/dlogit_i`).
            d_logits = [0.0] * n_it
            inv_n = 1.0 / (float(n_it) * n_ex)
            for i in range(n_it):
                p = sigmoid(logits[i])
                y = 1.0 if labels[i] >= 0.5 else 0.0
                w_bce = pos_w if y >= 0.5 else 1.0
                g_hard = w_bce * (p - y)
                if soft is not None:
                    g_soft = p - min(1.0, max(0.0, soft[i]))
                    d_logits[i] = ((1.0 - alpha) * g_hard + alpha * g_soft) * inv_n
                else:
                    d_logits[i] = g_hard * inv_n

            # Pairwise logistic ranking loss between sampled positives and hard negatives.
            if beta_rank > 0.0 and pos_idx and neg_idx:
                n_pairs = 0
                pair_list: list[tuple[int, int]] = []
                for pi in pos_idx[:8]:
                    for ni in neg_idx[:12]:
                        pair_list.append((pi, ni))
                        n_pairs += 1
                if n_pairs > 0:
                    rw = beta_rank / (float(n_pairs) * n_ex)
                    for pi, ni in pair_list:
                        diff = logits[pi] - logits[ni]
                        # d/d(diff) softplus(-diff) = -sigmoid(-diff)
                        g_pair = -sigmoid(-diff) * rw
                        d_logits[pi] += g_pair
                        d_logits[ni] -= g_pair

            # Backward pass.
            ls = head.logit_scale
            for i in range(n_it):
                dl = d_logits[i]
                if dl == 0.0:
                    continue
                g_ls += dl * lin_vals[i]
                g_lb += dl
                dl_ls = dl * ls
                fs = rec.f_sum[i]
                for hi in range(h):
                    g_hw[hi] += dl_ls * fs[hi]
                if hid_n > 0:
                    g_b2 += dl
                    ha = h_acts[i]
                    dha = dh_acts[i]
                    fvec = feats_ex[i]
                    for k in range(hid_n):
                        g_w2[k] += dl * ha[k]
                        d_acc = dl * head.mlp_w2[k] * dha[k]
                        g_b1[k] += d_acc
                        row_g = g_w1[k]
                        for fi in range(in_d):
                            row_g[fi] += d_acc * fvec[fi]

        # Global gradient norm clipping.
        sq_norm = g_ls * g_ls + g_lb * g_lb + g_b2 * g_b2
        sq_norm += sum(x * x for x in g_hw)
        if hid_n > 0:
            sq_norm += sum(x * x for x in g_b1) + sum(x * x for x in g_w2)
            for k in range(hid_n):
                sq_norm += sum(x * x for x in g_w1[k])
        grad_norm = math.sqrt(sq_norm)
        clip = (2.0 / grad_norm) if grad_norm > 2.0 else 1.0

        step += 1
        bc1 = 1.0 - (b1 ** step)
        bc2 = 1.0 - (b2 ** step)
        lr_t = cur_lr * math.sqrt(bc2) / bc1

        def _adamw_scalar(p: float, g: float, m: float, v: float, wd: float) -> tuple[float, float, float]:
            gc = g * clip
            m = b1 * m + (1.0 - b1) * gc
            v = b2 * v + (1.0 - b2) * (gc * gc)
            p = p * (1.0 - cur_lr * wd) - lr_t * (m / (math.sqrt(v) + eps))
            return p, m, v

        head.logit_scale, m_ls, v_ls = _adamw_scalar(head.logit_scale, g_ls, m_ls, v_ls, 0.0)
        head.logit_bias, m_lb, v_lb = _adamw_scalar(head.logit_bias, g_lb, m_lb, v_lb, 0.0)
        for hi in range(h):
            head.head_weights[hi], m_hw[hi], v_hw[hi] = _adamw_scalar(
                head.head_weights[hi], g_hw[hi], m_hw[hi], v_hw[hi], weight_decay
            )
        if hid_n > 0:
            head.mlp_b2, m_b2, v_b2 = _adamw_scalar(head.mlp_b2, g_b2, m_b2, v_b2, 0.0)
            for k in range(hid_n):
                head.mlp_b1[k], m_b1[k], v_b1[k] = _adamw_scalar(head.mlp_b1[k], g_b1[k], m_b1[k], v_b1[k], 0.0)
                head.mlp_w2[k], m_w2[k], v_w2[k] = _adamw_scalar(
                    head.mlp_w2[k], g_w2[k], m_w2[k], v_w2[k], weight_decay
                )
                rw = head.mlp_w1[k]
                rm = m_w1[k]
                rv = v_w1[k]
                rg = g_w1[k]
                for fi in range(in_d):
                    rw[fi], rm[fi], rv[fi] = _adamw_scalar(rw[fi], rg[fi], rm[fi], rv[fi], weight_decay)

        if eval_data:
            ev = head.evaluate(eval_data)
            key = ev["mrr@10"] + ev["macro_auroc"] - 0.5 * ev["bce"] - 0.25 * ev["ece"]
            if key >= best_score:
                best_score = key
                best_state = head.clone_state()

    head.load_state(best_state)
    eval_after = head.evaluate(eval_data) if eval_data else {}
    return eval_before, eval_after


# ---------------------------------------------------------------------------
# Backend 2: `hf-torch` (lazy torch import; supports LFM3-Omni-2B / LFM3-1.7B)
# ---------------------------------------------------------------------------


def _train_with_hf_torch(
    args: argparse.Namespace,
    train_examples: Sequence[SpotlightExample],
    eval_examples: Sequence[SpotlightExample],
    n_global: int,
    n_q: int,
    global_layers: Sequence[int],
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Optional PyTorch backbone trainer with learned per-head softmax temperatures."""
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    dtype = torch.float16 if device.type == "mps" else (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    )
    if args.dtype == "fp32":
        dtype = torch.float32
    elif args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers")
    if len(global_layers) != n_global:
        raise ValueError(f"--global-layers has {len(global_layers)} entries, expected n_global_layers={n_global}")

    def rotate_half(x: Any) -> Any:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary(x: Any, cos: Any, sin: Any) -> Any:
        c = cos.unsqueeze(1).float()
        s = sin.unsqueeze(1).float()
        return ((x.float() * c) + (rotate_half(x.float()) * s)).to(dtype=x.dtype)

    def build_prompt_ids(ex: SpotlightExample) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]]] | None:
        prefix = "Context:\n"
        ctx_parts: list[str] = []
        spans: list[tuple[int, int]] = []
        pos = len(prefix)
        for it in ex.items:
            chunk = f"{it}\n"
            spans.append((pos, pos + len(it)))
            ctx_parts.append(chunk)
            pos += len(chunk)
        suffix = f"\nQuery: {ex.query}\n"
        full = prefix + "".join(ctx_parts) + suffix
        if len(full) > args.max_seq_len * 6:
            return None
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        if len(ids) > args.max_seq_len:
            return None
        ctx_s, ctx_e = len(prefix), pos
        q_s = pos + len("\nQuery: ")
        c0, c1, q0, q1 = len(ids), 0, len(ids), len(ids)
        iw: list[list[tuple[int, float]]] = [[] for _ in ex.items]
        for ti, (ts, te) in enumerate(offs):
            if te > ctx_s and ts < ctx_e:
                c0 = min(c0, ti)
                c1 = max(c1, ti + 1)
            if te > q_s and ti < len(ids):
                q0 = min(q0, ti)
        if c0 >= c1 or q0 >= q1:
            return None
        for li, (ls, le) in enumerate(spans):
            for ti in range(c0, c1):
                ts, te = offs[ti]
                ov = min(te, le) - max(ts, ls)
                if ov > 0 and te > ts:
                    iw[li].append((ti - c0, ov / float(te - ts)))
        return ids, c0, c1, q0, q1, iw

    @torch.no_grad()
    def cache_qk(examples_in: Sequence[SpotlightExample]) -> list[dict[str, Any]]:
        out = []
        for ex in examples_in:
            prep = build_prompt_ids(ex)
            if prep is None:
                continue
            ids, c0, c1, q0, q1, iw = prep
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            cap_q: dict[int, Any] = {}
            cap_k: dict[int, Any] = {}
            hooks = []

            def make_hook(gi: int):
                def fn(mod: Any, fargs: tuple[Any, ...], fkw: dict[str, Any]) -> None:
                    hs = fkw.get("hidden_states", fargs[0] if fargs else None)
                    pe = fkw.get("position_embeddings", fargs[1] if len(fargs) > 1 else None)
                    if hs is None or pe is None:
                        return
                    hd = getattr(mod, "head_dim", hs.shape[-1] // n_q)
                    q = mod.q_proj(hs[:, q0:q1, :]).view(1, q1 - q0, -1, hd)
                    k = mod.k_proj(hs[:, :q1, :]).view(1, q1, -1, hd)
                    if hasattr(mod, "q_norm"):
                        q = mod.q_norm(q)
                    if hasattr(mod, "k_norm"):
                        k = mod.k_norm(k)
                    q = apply_rotary(q.transpose(1, 2), pe[0][:, q0:q1, :], pe[1][:, q0:q1, :])
                    k = apply_rotary(k.transpose(1, 2), pe[0][:, :q1, :], pe[1][:, :q1, :])
                    cap_q[gi] = q[0].cpu()
                    cap_k[gi] = k[0].cpu()

                return fn

            for gi, li in enumerate(global_layers):
                hooks.append(layers[li].self_attn.register_forward_pre_hook(make_hook(gi), with_kwargs=True))
            try:
                model(input_ids=inp, use_cache=False)
            finally:
                for hk in hooks:
                    hk.remove()
            out.append(
                {
                    "q": torch.stack([cap_q[gi] for gi in range(n_global)], dim=0),
                    "k": torch.stack([cap_k[gi] for gi in range(n_global)], dim=0),
                    "c0": c0,
                    "c1": c1,
                    "q0": q0,
                    "iw": iw,
                    "labels": torch.tensor(ex.hard_labels, dtype=torch.float32),
                    "tokens": [estimate_tokens(it) for it in ex.items],
                }
            )
        return out

    class TorchHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            total = n_global * n_q
            self.head_weights = nn.Parameter(torch.full((n_global, n_q), 1.0 / total))
            self.head_log_temps = nn.Parameter(torch.zeros((n_global, n_q)))
            self.logit_scale = nn.Parameter(torch.tensor([1.0]))
            self.logit_bias = nn.Parameter(torch.tensor([0.0]))
            self.mlp_hidden = args.mlp_hidden
            if self.mlp_hidden > 0:
                self.mlp_w1 = nn.Parameter(torch.empty((self.mlp_hidden, 4 * total)))
                self.mlp_b1 = nn.Parameter(torch.zeros((self.mlp_hidden,)))
                self.mlp_w2 = nn.Parameter(torch.empty((1, self.mlp_hidden)))
                self.mlp_b2 = nn.Parameter(torch.zeros((1,)))
                nn.init.kaiming_uniform_(self.mlp_w1, a=math.sqrt(5))
                nn.init.normal_(self.mlp_w2, mean=0.0, std=1e-2)

        def temps(self) -> Any:
            return torch.exp(self.head_log_temps).clamp(0.05, 20.0)

        def forward_rec(self, rec: dict[str, Any]) -> Any:
            q = rec["q"].to(device).float()
            k = rec["k"].to(device).float()
            inv_t = (1.0 / self.temps()).reshape(n_global, n_q, 1, 1)
            n_kv = k.shape[1]
            k_exp = k.repeat_interleave(n_q // n_kv, dim=1) if n_kv != n_q else k
            sc = torch.matmul(q, k_exp.transpose(-1, -2)) * (q.shape[-1] ** -0.5) * inv_t
            q_pos = torch.arange(rec["q0"], rec["q0"] + q.shape[2], device=device).unsqueeze(1)
            k_pos = torch.arange(0, k.shape[2], device=device).unsqueeze(0)
            sc = sc.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), -1e9)
            mass = F.softmax(sc, dim=-1)[:, :, :, rec["c0"] : rec["c1"]].mean(dim=2).reshape(n_global * n_q, -1)
            num_items = len(rec["iw"])
            f_sum = torch.zeros((num_items, n_global * n_q), device=device)
            w_sum = torch.zeros((num_items, 1), device=device)
            f_max = torch.zeros((num_items, n_global * n_q), device=device)
            for li, pairs in enumerate(rec["iw"]):
                if not pairs:
                    continue
                t_idx = torch.tensor([t for t, _ in pairs], device=device, dtype=torch.long)
                w_val = torch.tensor([w for _, w in pairs], device=device, dtype=torch.float32)
                vals = mass.index_select(1, t_idx).transpose(0, 1)
                f_sum[li] = (vals * w_val.unsqueeze(1)).sum(dim=0)
                w_sum[li] = w_val.sum()
                f_max[li] = vals.max(dim=0).values
            f_mean = f_sum / w_sum.clamp_min(1e-6)
            f_log = torch.log1p(100.0 * f_sum.clamp_min(0.0))
            logits = self.logit_scale[0] * (f_sum * self.head_weights.reshape(-1)).sum(dim=-1) + self.logit_bias[0]
            if self.mlp_hidden > 0:
                feats = torch.cat([f_mean, f_max, f_sum, f_log], dim=-1)
                logits = logits + F.linear(F.silu(F.linear(feats, self.mlp_w1, self.mlp_b1)), self.mlp_w2, self.mlp_b2).squeeze(-1)
            return logits

    train_cached = cache_qk(train_examples)
    eval_cached = cache_qk(eval_examples)
    if not train_cached:
        raise RuntimeError("No training examples fit within --max-seq-len under hf-torch backend")

    head = TorchHead().to(device)

    @torch.no_grad()
    def eval_torch() -> dict[str, float]:
        pairs = [(head.forward_rec(r).cpu().tolist(), r["labels"].tolist(), r["tokens"]) for r in eval_cached]
        return compute_ranking_metrics(pairs, scores_are_probs=False) if pairs else {}

    eval_before = eval_torch()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_score = (
        eval_before.get("mrr@10", 0.0)
        + eval_before.get("macro_auroc", 0.5)
        - 0.5 * eval_before.get("bce", 1.0)
        - 0.25 * eval_before.get("ece", 0.0)
    )

    for _ in range(args.epochs):
        opt.zero_grad()
        for rec in train_cached:
            lg = head.forward_rec(rec)
            lbl = rec["labels"].to(device)
            n_pos = float((lbl >= 0.5).sum().item())
            pw = min(args.pos_weight_cap, max(1.0, (len(lbl) - n_pos) / max(1.0, n_pos)))
            loss = F.binary_cross_entropy_with_logits(lg, lbl, pos_weight=torch.tensor(pw, device=device)) / len(train_cached)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        ev = eval_torch()
        if ev:
            key = ev["mrr@10"] + ev["macro_auroc"] - 0.5 * ev["bce"] - 0.25 * ev["ece"]
            if key >= best_score:
                best_score = key
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    eval_after = eval_torch()
    tensors: dict[str, Any] = {
        "head_weights": head.head_weights.detach(),
        "head_temps": head.temps().detach(),
        "logit_scale": head.logit_scale.detach(),
        "logit_bias": head.logit_bias.detach(),
    }
    if head.mlp_hidden > 0:
        tensors["mlp_w1"] = head.mlp_w1.detach()
        tensors["mlp_b1"] = head.mlp_b1.detach()
        tensors["mlp_w2"] = head.mlp_w2.detach()
        tensors["mlp_b2"] = head.mlp_b2.detach()
    return tensors, eval_before, eval_after


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_arch(args: argparse.Namespace) -> tuple[str, int, int, list[int]]:
    family = args.model_family or model_card.infer_model_family(args.base_model)
    preset = model_card.MODEL_ARCH_PRESETS.get(family, {})
    n_global = args.n_global_layers or int(preset.get("n_global_layers", 6))
    n_q = args.n_q_heads or int(preset.get("n_q_heads", 16))
    if args.global_layers:
        global_layers = [int(x.strip()) for x in args.global_layers.split(",") if x.strip()]
    else:
        global_layers = list(preset.get("global_layers", []))
    return family, n_global, n_q, global_layers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train and package a Spotlight sidecar adapter bundle.")
    p.add_argument("--backend", choices=("hix2-serve", "hf-torch"), default="hix2-serve")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Running hix2 serve base URL for --backend hix2-serve.")
    p.add_argument("--base-model", default="LiquidAI/LFM3-Omni-2B", help="Base model ID or local path.")
    p.add_argument("--model-family", default=None, help="Override inferred family (e.g. qwen4, lfm3).")
    p.add_argument("--adapter-name", default=None, help="Adapter subfolder slug (auto-slugged from base model + version if omitted).")
    p.add_argument("--version", default="v1", help="Adapter version suffix used in auto-slugging.")
    p.add_argument("--out-root", type=Path, default=Path("adapters"), help="Root directory for per-adapter subfolders.")
    p.add_argument("--license", dest="license_id", default="apache-2.0")

    p.add_argument("--n-global-layers", type=int, default=0, help="Number of global full-attention layers.")
    p.add_argument("--n-q-heads", type=int, default=0, help="Number of query heads per global layer.")
    p.add_argument("--global-layers", default="", help="Comma-separated global layer indices (required for non-LFM3 hf-torch).")
    p.add_argument("--mlp-hidden", type=int, default=32, help="2-layer SiLU MLP hidden dim (0 = linear-only).")

    p.add_argument("--from-git-repo", action="append", default=[], help="Git repository for chronological SWE commit split (repeatable).")
    p.add_argument("--max-commits", type=int, default=40, help="Max commits per git repo.")
    p.add_argument("--swe-jsonl", type=Path, default=None, help="JSONL file with SWE localization or unified-diff examples.")
    p.add_argument("--eval-frac", type=float, default=0.25, help="Fraction of newest chronological examples held out for eval.")
    p.add_argument("--max-items", type=int, default=96, help="Max candidate items per example.")
    p.add_argument("--dry-run", action="store_true", help="Run offline with deterministic synthetic SWE examples.")
    p.add_argument("--num-dry-run-examples", type=int, default=20)
    p.add_argument("--dry-run-items", type=int, default=18)

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=0.5, help="Soft-score distillation loss weight.")
    p.add_argument("--beta-rank", type=float, default=0.25, help="Pairwise logistic ranking loss weight.")
    p.add_argument("--pos-weight-cap", type=float, default=12.0)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    family, n_global, n_q, global_layers = _resolve_arch(args)
    slug = args.adapter_name or model_card.slugify_adapter_name(args.base_model, version=args.version)
    feature_mode = "mean_max_sum_log" if args.mlp_hidden > 0 else "linear_sum"

    if args.dry_run:
        train_source = "synthetic-dry-run"
        train_ex, eval_ex, train_pooled, eval_pooled = generate_synthetic_examples(
            num_examples=args.num_dry_run_examples,
            items_per_example=args.dry_run_items,
            n_global_layers=n_global,
            n_q_heads=n_q,
            seed=args.seed,
        )
        head = PurePythonSpotlightHead(n_global, n_q, mlp_hidden=args.mlp_hidden, seed=args.seed)
        eval_before, eval_after = train_pure_python(
            head,
            train_pooled,
            eval_pooled,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            alpha=args.alpha,
            beta_rank=args.beta_rank,
            pos_weight_cap=args.pos_weight_cap,
            seed=args.seed,
        )
        tensors = head.export_tensors()
    else:
        sources: list[SpotlightExample] = []
        source_labels: list[str] = []
        if args.from_git_repo:
            sources.extend(
                extract_git_repo_examples(
                    args.from_git_repo,
                    max_commits_per_repo=args.max_commits,
                    max_items=args.max_items,
                    seed=args.seed,
                )
            )
            source_labels.append("git:" + ",".join(Path(r).name for r in args.from_git_repo))
        if args.swe_jsonl is not None:
            sources.extend(load_jsonl_examples(args.swe_jsonl))
            source_labels.append(f"jsonl:{args.swe_jsonl.name}")
        if not sources:
            raise SystemExit("Provide --from-git-repo, --swe-jsonl, or --dry-run.")
        train_source = ";".join(source_labels)
        train_ex, eval_ex = chronological_split(sources, eval_frac=args.eval_frac)

        if args.backend == "hf-torch":
            if not global_layers:
                raise SystemExit("Specify --global-layers for --backend hf-torch on this model family.")
            tensors, eval_before, eval_after = _train_with_hf_torch(
                args, train_ex, eval_ex, n_global, n_q, global_layers
            )
        else:
            exp_shape = (args.n_global_layers, args.n_q_heads) if (args.n_global_layers and args.n_q_heads) else None
            train_pooled, det_g, det_q = extract_pooled_from_hix2_serve(
                args.url, train_ex, expected_shape=exp_shape, timeout=args.timeout
            )
            eval_pooled, eval_g, eval_q = extract_pooled_from_hix2_serve(
                args.url, eval_ex, expected_shape=(det_g, det_q), timeout=args.timeout
            )
            n_global, n_q = det_g, det_q
            head = PurePythonSpotlightHead(n_global, n_q, mlp_hidden=args.mlp_hidden, seed=args.seed)
            eval_before, eval_after = train_pure_python(
                head,
                train_pooled,
                eval_pooled,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                alpha=args.alpha,
                beta_rank=args.beta_rank,
                pos_weight_cap=args.pos_weight_cap,
                seed=args.seed,
            )
            tensors = head.export_tensors()

    mlp_in_dim = (4 * n_global * n_q) if args.mlp_hidden > 0 else 0
    eval_report = {
        "mode": "dry-run" if args.dry_run else f"train:{args.backend}",
        "train_examples": len(train_ex),
        "eval_examples": len(eval_ex),
        "train_source": train_source,
        "eval_before": eval_before,
        "eval_after": eval_after,
    }
    bundle_dir = model_card.write_adapter_bundle(
        out_root=args.out_root,
        adapter_slug=slug,
        base_model=args.base_model,
        model_family=family,
        n_global_layers=n_global,
        n_q_heads=n_q,
        tensors=tensors,
        feature_mode=feature_mode,
        mlp_hidden=args.mlp_hidden,
        mlp_in_dim=mlp_in_dim,
        train_source=train_source,
        license_id=args.license_id,
        global_layers=global_layers or None,
        eval_report=eval_report,
        extra_config={
            "backend": "dry-run" if args.dry_run else args.backend,
            "epochs": args.epochs,
        },
        version=args.version,
    )
    print(f"[bundle] {bundle_dir}")
    print(f"[eval:before] {json.dumps(eval_before)}")
    print(f"[eval:after ] {json.dumps(eval_after)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
