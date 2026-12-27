#!/usr/bin/env python3
"""Unified pure-stdlib dataset loaders & splitters for Spotlight adapters.

Consolidates:
  - Unified git-diff / SWE patch parsing (deletion-first localization, pure additions,
    graded neighbor labels, hunk header context)
  - Chronological, multi-file-grouped git repository extraction with shuffled
    distractor blocks (zero future leakage, position-unbiased)
  - JSONL loaders (`patch`, `items`/`lines`, `hard_labels`/`labels`, `soft_scores`/`scores`)
  - Multi-domain HI2 v7 calibration corpus integration via
    `tools/calib/corpus_v7_manifest.json` (strict per-category eval tail holdout,
    `public_source` filtering, secret redaction reuse, optional SHA-256 verification)

Uses only the Python standard library.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import subprocess
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS_V7_MANIFEST = _SCRIPT_DIR.parent / "calib" / "corpus_v7_manifest.json"
_BUILD_CORPUS_V7_PATH = _SCRIPT_DIR.parent / "calib" / "build_corpus_v7.py"

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")

_GIT_EXCLUDE_PATHSPECS: tuple[str, ...] = (
    ":!*.lock",
    ":!*.png",
    ":!*.jpg",
    ":!*.jpeg",
    ":!*.svg",
    ":!*.safetensors",
    ":!*.bin",
    ":!*.min.js",
    ":!*.json",
)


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


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _load_secret_redactor():
    """Reuses `redact_secrets` from `tools/calib/build_corpus_v7.py` without duplication."""
    if _BUILD_CORPUS_V7_PATH.is_file():
        spec = importlib.util.spec_from_file_location("_hi2_build_corpus_v7", _BUILD_CORPUS_V7_PATH)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "redact_secrets", None)
            if callable(fn):
                return fn
    return None


# ---------------------------------------------------------------------------
# Unified git-diff parsing (pure additions, deletion-first replacement, graded)
# ---------------------------------------------------------------------------


def parse_unified_diff_to_items(
    diff_text: str,
    query: str,
    *,
    max_items: int = 256,
    max_lines_per_file: int | None = None,
    graded_neighbor_score: float = 0.0,
    include_added_on_replace: bool = False,
    combined: bool = False,
    source_id: str = "",
    timestamp: int = 0,
) -> list[SpotlightExample]:
    """Converts a unified diff into line-level `SpotlightExample`s.

    Features:
      - Deletion-first localization: when `include_added_on_replace=False` (default),
        `+` lines immediately following `-` lines are withheld so models localize on
        the pre-image instead of leaking post-image solution text.
      - Pure additions (new files, start-of-file inserts, pure `+` hunks) are always
        retained with their preceding context anchored when available.
      - Optional `graded_neighbor_score > 0` assigns soft neighbor labels to adjacent
        context lines and `0.25` to hunk header signatures.
      - By default (`combined=False`), emits one `SpotlightExample` per touched file
        sharing `meta["commit_id"] = source_id` for leak-free grouped splitting; set
        `combined=True` to pack all touched files into a single example.
    """
    files: list[tuple[str, list[tuple[str, float]]]] = []
    cur_file: str | None = None
    cur_lines: list[tuple[str, float]] = []
    in_hunk = False
    prev_was_del = False
    per_file_cap = max_lines_per_file if max_lines_per_file is not None else max_items

    def _flush() -> None:
        if cur_file and cur_lines:
            files.append((cur_file, cur_lines))

    for raw_line in diff_text.splitlines():
        m_diff = _DIFF_FILE_RE.match(raw_line)
        if m_diff:
            _flush()
            cur_file = m_diff.group(2).strip()
            cur_lines = []
            in_hunk = False
            prev_was_del = False
            continue
        if raw_line.startswith("diff --git "):
            _flush()
            cur_file = raw_line.split(" b/")[-1].strip()
            cur_lines = []
            in_hunk = False
            prev_was_del = False
            continue
        if raw_line.startswith(("--- ", "+++ ")):
            if raw_line.startswith("+++ b/"):
                cur_file = raw_line[6:].strip()
            elif cur_file is None and raw_line.startswith("--- a/"):
                cur_file = raw_line[6:].strip()
            continue
        m_hunk = _HUNK_HDR_RE.match(raw_line)
        if m_hunk:
            in_hunk = True
            prev_was_del = False
            hdr_ctx = m_hunk.group(5).strip()
            if hdr_ctx and len(cur_lines) < per_file_cap:
                cur_lines.append(
                    (f"// {cur_file or 'file'}: {hdr_ctx}", 0.25 if graded_neighbor_score > 0.0 else 0.0)
                )
            continue
        if not in_hunk or raw_line.startswith("\\ No newline"):
            continue
        if len(cur_lines) >= per_file_cap:
            in_hunk = False
            continue

        fname = cur_file or "file"
        if raw_line.startswith("-") and not raw_line.startswith("---"):
            cur_lines.append((f"{fname} | {raw_line[1:]}", 1.0))
            prev_was_del = True
        elif raw_line.startswith(" "):
            cur_lines.append((f"{fname} | {raw_line[1:]}", 0.0))
            prev_was_del = False
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            if include_added_on_replace:
                if raw_line[1:].strip():
                    cur_lines.append((f"{fname} | {raw_line[1:]}", 1.0))
            elif not prev_was_del:
                if cur_lines and cur_lines[-1][1] == 0.0:
                    prev_txt, _ = cur_lines[-1]
                    cur_lines[-1] = (prev_txt, 1.0)
                cur_lines.append((f"{fname} | {raw_line[1:]}", 1.0))
    _flush()

    def _apply_graded(labels: list[float]) -> None:
        if graded_neighbor_score <= 0.0 or len(labels) < 2:
            return
        for idx, lbl in enumerate(list(labels)):
            if lbl >= 0.9:
                if idx > 0 and labels[idx - 1] == 0.0:
                    labels[idx - 1] = graded_neighbor_score
                if idx + 1 < len(labels) and labels[idx + 1] == 0.0:
                    labels[idx + 1] = graded_neighbor_score

    if combined:
        items: list[str] = []
        labels: list[float] = []
        for fname, lines in files:
            if len(items) >= max_items:
                break
            items.append(f"# File: {fname}")
            labels.append(0.0)
            for text, lbl in lines:
                if len(items) >= max_items:
                    break
                items.append(text)
                labels.append(lbl)
        _apply_graded(labels)
        if not items or not any(y >= 0.5 for y in labels):
            return []
        meta: dict[str, Any] = {"combined": True}
        if source_id:
            meta["commit_id"] = source_id
        return [
            SpotlightExample(
                query=query,
                items=items,
                hard_labels=labels,
                source_id=source_id,
                timestamp=timestamp,
                meta=meta,
            )
        ]

    out: list[SpotlightExample] = []
    for fname, lines in files:
        f_items = [f"# File: {fname}"] + [t for t, _ in lines]
        f_labels = [0.0] + [lbl for _, lbl in lines]
        _apply_graded(f_labels)
        if any(y >= 0.5 for y in f_labels):
            meta = {"file": fname}
            if source_id:
                meta["commit_id"] = source_id
            out.append(
                SpotlightExample(
                    query=query,
                    items=f_items,
                    hard_labels=f_labels,
                    source_id=f"{source_id}:{fname}" if source_id else fname,
                    timestamp=timestamp,
                    meta=meta,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Distractor mixing, chronological git extraction & JSONL loader
# ---------------------------------------------------------------------------


def enrich_with_shuffled_distractors(
    raw_examples: Sequence[SpotlightExample],
    *,
    max_items: int = 96,
    max_pos_frac: float = 0.5,
    min_neg: int = 1,
    seed: int = 42,
    add_distractors: bool = True,
) -> list[SpotlightExample]:
    """Mixes unrelated file blocks and shuffles block order uniformly."""
    neg_blocks: list[tuple[str, list[str]]] = []
    for ex in raw_examples:
        cur_neg = [it for it, lbl in zip(ex.items, ex.hard_labels) if lbl < 0.5 and not it.startswith("# File: ")]
        if len(cur_neg) >= 4:
            neg_blocks.append((ex.source_id, cur_neg[:40]))

    def _keep(ex: SpotlightExample) -> bool:
        n_pos = sum(1 for y in ex.hard_labels if y >= 0.5)
        n_neg = len(ex.hard_labels) - n_pos
        return (
            n_pos >= 1
            and n_neg >= min_neg
            and (n_pos / max(1, len(ex.hard_labels))) <= max_pos_frac
        )

    if not add_distractors or len(neg_blocks) < 2:
        return [ex for ex in raw_examples if _keep(ex)]

    rng = random.Random(seed)
    enriched: list[SpotlightExample] = []
    target_cap = max(16, max_items // 2)
    for ex in raw_examples:
        t_items = list(ex.items[:target_cap])
        t_labels = list(ex.hard_labels[:target_cap])
        if not any(y >= 0.5 for y in t_labels):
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
        cand = SpotlightExample(
            query=ex.query,
            items=items,
            hard_labels=labels,
            soft_scores=ex.soft_scores,
            source_id=ex.source_id,
            timestamp=ex.timestamp,
            meta=dict(ex.meta),
        )
        if _keep(cand):
            enriched.append(cand)
    return enriched


def extract_git_repo_examples(
    repo_paths: Sequence[str | Path],
    *,
    max_commits_per_repo: int = 40,
    max_items: int = 96,
    context_lines: int = 5,
    max_lines_per_file: int = 40,
    graded_neighbor_score: float = 0.0,
    min_neg: int = 1,
    max_pos_frac: float = 0.5,
    add_distractors: bool = True,
    include_added_on_replace: bool = False,
    combined: bool = False,
    seed: int = 42,
) -> list[SpotlightExample]:
    """Extracts chronologically ordered, position-unbiased SWE localization examples."""
    raw: list[SpotlightExample] = []
    for repo in repo_paths:
        rp = Path(repo)
        if not (rp / ".git").exists():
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
            query = " ".join(subj.strip().split())
            if not query:
                continue
            try:
                ct = int(ct_str)
            except ValueError:
                ct = 0
            commits.append((ct, sha, query))
        commits.sort(key=lambda c: (c[0], c[1]))
        for ct, sha, query in commits:
            diff_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(rp),
                    "show",
                    f"--unified={context_lines}",
                    "--no-color",
                    "--format=",
                    sha,
                    "--",
                    ".",
                    *_GIT_EXCLUDE_PATHSPECS,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if diff_proc.returncode != 0 or not diff_proc.stdout.strip():
                continue
            raw.extend(
                parse_unified_diff_to_items(
                    diff_proc.stdout,
                    query=query,
                    max_items=max_items,
                    max_lines_per_file=max_lines_per_file,
                    graded_neighbor_score=graded_neighbor_score,
                    include_added_on_replace=include_added_on_replace,
                    combined=combined,
                    source_id=f"{rp.name}@{sha[:10]}",
                    timestamp=ct,
                )
            )

    raw.sort(key=lambda ex: (ex.timestamp, ex.source_id))
    return enrich_with_shuffled_distractors(
        raw,
        max_items=max_items,
        max_pos_frac=max_pos_frac,
        min_neg=min_neg,
        seed=seed,
        add_distractors=add_distractors,
    )


def load_jsonl_examples(path: str | Path) -> list[SpotlightExample]:
    """Loads SWE patch or distillation JSONL examples (`query`, `items`/`lines`, `labels`, `soft_scores?`)."""
    examples: list[SpotlightExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts = int(row.get("timestamp") or row.get("commit_time") or 0)
            domain = row.get("domain") or row.get("category")
            if "patch" in row and "items" not in row and "lines" not in row:
                q = str(row.get("problem_statement") or row.get("question") or row.get("query") or "")
                if q:
                    parsed = parse_unified_diff_to_items(
                        row["patch"],
                        query=q,
                        source_id=str(row.get("instance_id", f"row-{idx}")),
                        timestamp=ts,
                    )
                    if domain:
                        for ex in parsed:
                            ex.meta["domain"] = str(domain)
                    examples.extend(parsed)
                continue
            items = [str(x) for x in (row.get("items") or row.get("lines") or [])]
            query = str(row.get("query") or row.get("question") or "")
            raw_hard = row.get("hard_labels") if row.get("hard_labels") is not None else row.get("labels")
            has_hard = raw_hard is not None
            hard = [float(x) for x in raw_hard] if has_hard else [0.0] * len(items)
            soft_raw = row.get("soft_scores") if row.get("soft_scores") is not None else row.get("scores")
            soft = [float(x) for x in soft_raw] if soft_raw is not None else None
            if items and query and len(hard) == len(items):
                if soft is not None and len(soft) != len(items):
                    soft = None
                if not has_hard and soft is None:
                    continue
                meta: dict[str, Any] = {}
                if domain:
                    meta["domain"] = str(domain)
                if not has_hard and soft is not None:
                    meta["soft_only"] = True
                examples.append(
                    SpotlightExample(
                        query=query,
                        items=items,
                        hard_labels=hard,
                        soft_scores=soft,
                        source_id=str(row.get("id", f"row-{idx}")),
                        timestamp=ts,
                        meta=meta,
                    )
                )
    return examples


def _split_group_key(ex: SpotlightExample, fallback_idx: int) -> tuple[str, str]:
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
    """Splits example groups chronologically (oldest -> train, newest -> eval).

    Multi-file examples sharing a commit/patch ID stay together in the same split.
    Raises `ValueError` when fewer than 2 distinct groups are provided.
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


# ---------------------------------------------------------------------------
# Multi-domain HI2 v7 calibration corpus (`tools/calib/corpus_v7_manifest.json`)
# ---------------------------------------------------------------------------


def load_corpus_v7_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Loads and validates `corpus_v7_manifest.json`."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_CORPUS_V7_MANIFEST
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("categories"), list):
        raise ValueError(f"Invalid corpus manifest at {path}: missing 'categories' list")
    return data


def _extract_anchor_query(line: str, domain: str, rng: random.Random) -> str:
    """Derives a realistic retrieval probe from distinctive tokens in a real domain line."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_./:-]{3,}", line)
    stop = {"that", "this", "with", "from", "have", "were", "will", "into", "when", "then", "also", "been", "they"}
    picked: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in stop or low in {p.lower() for p in picked}:
            continue
        picked.append(tok)
        if len(picked) >= 4:
            break
    if not picked:
        snippet = " ".join(line.split()[:6])
        return f"Locate the {domain} excerpt matching: {snippet}"
    return f"Locate the {domain} item discussing {' '.join(picked)}"


def _lines_to_corpus_examples(
    lines: Sequence[str],
    *,
    domain: str,
    split: str,
    count: int,
    items_per_example: int,
    rng: random.Random,
) -> list[SpotlightExample]:
    clean = [ln.strip() for ln in lines if len(ln.strip()) >= 24]
    if len(clean) < max(4, min(items_per_example, 6)):
        return []
    n_items = min(items_per_example, len(clean))
    out: list[SpotlightExample] = []
    for ei in range(count):
        chosen = rng.sample(clean, k=n_items)
        pos_idx = rng.randrange(n_items)
        target = chosen[pos_idx]
        items = [f"[{domain}] {txt[:240]}" for txt in chosen]
        labels = [1.0 if i == pos_idx else 0.0 for i in range(n_items)]
        query = _extract_anchor_query(target, domain, rng)
        out.append(
            SpotlightExample(
                query=query,
                items=items,
                hard_labels=labels,
                source_id=f"corpus_v7:{domain}:{split}:{ei:04d}",
                meta={"domain": domain, "split": split, "corpus_v7": True},
            )
        )
    return out


def load_corpus_v7_examples(
    calib_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    categories: Sequence[str] | None = None,
    public_only: bool = False,
    total_train_examples: int = 60,
    total_eval_examples: int = 20,
    items_per_example: int = 24,
    verify_sha256: bool = False,
    redact_non_public: bool = True,
    seed: int = 42,
) -> tuple[list[SpotlightExample], list[SpotlightExample], dict[str, Any]]:
    """Builds strictly disjoint multi-domain train/eval examples from `corpus_v7`.

    Enforces `holdout_policy.per_category_eval_tail_frac` from the manifest so the
    eval tail of every category never overlaps the train pool.
    """
    manifest = load_corpus_v7_manifest(manifest_path)
    root = Path(calib_dir)
    holdout_policy = manifest.get("holdout_policy") or {}
    eval_tail_frac = float(holdout_policy.get("per_category_eval_tail_frac", 0.10))
    eval_tail_frac = min(0.5, max(0.05, eval_tail_frac))

    wanted = {c.strip() for c in categories if c.strip()} if categories else None
    selected_cats: list[dict[str, Any]] = []
    for cat in manifest["categories"]:
        name = str(cat["name"])
        if public_only and not cat.get("public_source", False):
            continue
        if wanted is not None and name not in wanted:
            continue
        src = root / str(cat["file"])
        if not src.is_file():
            continue
        selected_cats.append(cat)

    if not selected_cats:
        raise FileNotFoundError(
            f"No matching corpus_v7 category files found under {root} "
            f"(public_only={public_only}, categories={sorted(wanted) if wanted else 'all'})"
        )

    total_weight = sum(float(c.get("weight_pct", 1.0)) for c in selected_cats) or float(len(selected_cats))
    redactor = _load_secret_redactor() if redact_non_public else None
    rng = random.Random(seed)

    train_out: list[SpotlightExample] = []
    eval_out: list[SpotlightExample] = []
    domain_stats: dict[str, dict[str, Any]] = {}
    redactions_total = 0

    for cat in selected_cats:
        name = str(cat["name"])
        src = root / str(cat["file"])
        if verify_sha256 and cat.get("sha256"):
            actual_sha = _sha256_file(src)
            if actual_sha != str(cat["sha256"]):
                raise ValueError(f"SHA-256 mismatch for category '{name}': {actual_sha} != {cat['sha256']}")

        raw_text = src.read_text(encoding="utf-8", errors="ignore")
        if redactor is not None and not cat.get("public_source", False):
            raw_text, hits = redactor(raw_text)
            redactions_total += int(hits)

        all_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if len(all_lines) < 8:
            continue
        eval_start = max(4, min(len(all_lines) - 4, int(round(len(all_lines) * (1.0 - eval_tail_frac)))))
        train_lines = all_lines[:eval_start]
        eval_lines = all_lines[eval_start:]

        frac = float(cat.get("weight_pct", 1.0)) / total_weight
        n_tr = max(1, round(total_train_examples * frac)) if total_train_examples > 0 else 0
        n_ev = max(1, round(total_eval_examples * frac)) if total_eval_examples > 0 else 0

        tr_ex = _lines_to_corpus_examples(
            train_lines,
            domain=name,
            split="train",
            count=n_tr,
            items_per_example=items_per_example,
            rng=rng,
        )
        ev_ex = _lines_to_corpus_examples(
            eval_lines,
            domain=name,
            split="eval",
            count=n_ev,
            items_per_example=items_per_example,
            rng=rng,
        )
        train_out.extend(tr_ex)
        eval_out.extend(ev_ex)
        domain_stats[name] = {
            "weight_pct": float(cat.get("weight_pct", 0.0)),
            "public_source": bool(cat.get("public_source", False)),
            "train_examples": len(tr_ex),
            "eval_examples": len(ev_ex),
            "eval_tail_frac": eval_tail_frac,
        }

    if not train_out and not eval_out:
        raise ValueError(f"Corpus directory {root} yielded no usable multi-domain examples")

    summary = {
        "bundle_id": manifest.get("bundle_id", "unknown"),
        "schema": manifest.get("schema", "unknown"),
        "public_only": public_only,
        "eval_tail_frac": eval_tail_frac,
        "redactions": redactions_total,
        "domains": domain_stats,
        "train_examples": len(train_out),
        "eval_examples": len(eval_out),
    }
    return train_out, eval_out, summary
