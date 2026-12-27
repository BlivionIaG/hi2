#!/usr/bin/env python3
"""Universal Spotlight sidecar adapter trainer & HF-ready bundle generator.

Consolidates `train_spotlight_qwen4.py`, `train_spotlight_lfm3.py`, and
`spotlight_dataset.py` into a single model-agnostic CLI supporting all 6 model
families (`qwen4`, `lfm3`, `inkling2`, `muse_glimmer`, `mistral5`, `deepseek41`)
with dynamic shape resolution from HF `config.json` or live `/v1/spotlight` probes.

Extraction backends:
  1. `hix2-serve` (zero-BF16 mode, pure Python stdlib): extracts exact
     `[n_global_layers, n_q_heads]` per-head attention scores from a running
     `hix2 serve` endpoint via `POST /v1/spotlight` (`per_head: true`) with
     automatic sidecar bypass (`bypass_layer`).
  2. `hf-torch` (optional PyTorch `mps`/`cuda`/`cpu` backbone mode): hooks the
     global full-attention layers of a HuggingFace checkpoint (including
     `LFM3-Omni` text-only weight stripping), supports optional Q/K-only LoRA
     (`--lora-rank`), Option A teacher distillation, `.pt` Q/K caching, and
     jointly learns `head_temps`, `head_weights`, calibration scale/bias, and
     an optional 2-layer SiLU MLP. All `torch`/`transformers`/`numpy` imports
     are strictly lazy and optional.

Outputs a validated HF-ready bundle under `<out-root>/<adapter-slug>/` via
`model_card.write_adapter_bundle(...)`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path
import random
import sys
import time
from typing import Any
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import calibrate_heads  # noqa: E402
import datasets  # noqa: E402
import model_card  # noqa: E402

# Re-export unified dataset helpers for backward compatibility.
SpotlightExample = datasets.SpotlightExample
estimate_tokens = datasets.estimate_tokens
parse_unified_diff_to_items = datasets.parse_unified_diff_to_items
enrich_with_shuffled_distractors = datasets.enrich_with_shuffled_distractors
extract_git_repo_examples = datasets.extract_git_repo_examples
load_jsonl_examples = datasets.load_jsonl_examples
chronological_split = datasets.chronological_split

_MUL = operator.mul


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
    domain: str = ""
    split: str = ""
    soft_only: bool = False


def resolve_spotlight_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith("/v1/spotlight"):
        return clean
    return f"{clean}/v1/spotlight"


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _silu(x: float) -> tuple[float, float]:
    s = sigmoid(x)
    return x * s, s * (1.0 + x * (1.0 - s))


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
        if b:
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
    """Fraction of context tokens pruned at `target_recall` (pessimistic tie-breaking)."""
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
    """Computes Hit@K, Recall@K, MRR@10, nDCG@10, AUROC, ECE, and token savings."""
    hit_k = {1: 0, 3: 0, 5: 0, 10: 0}
    rec_k = {3: 0.0, 5: 0.0, 10: 0.0}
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
            hits = sum(1 for idx in top if labels[idx] >= 0.5)
            if hits > 0:
                hit_k[k] += 1
            if k in rec_k:
                rec_k[k] += hits / float(n_pos)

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
        "recall@3": rec_k[3] / denom,
        "recall@5": rec_k[5] / denom,
        "recall@10": rec_k[10] / denom,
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
# Pooled feature cache (JSONL, preserves `soft_scores` & domain metadata)
# ---------------------------------------------------------------------------


def save_pooled_cache(
    path: str | Path,
    pooled: Sequence[PooledExample],
    *,
    n_global_layers: int = 0,
    n_q_heads: int = 0,
    base_model: str = "",
) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bm = base_model.strip()
    lines: list[str] = []
    for pe in pooled:
        rec: dict[str, Any] = {
            "source_id": pe.source_id,
            "domain": pe.domain,
            "n_global_layers": int(n_global_layers),
            "n_q_heads": int(n_q_heads),
            "f_mean": pe.f_mean,
            "f_max": pe.f_max,
            "f_sum": pe.f_sum,
            "f_log": pe.f_log,
            "hard_labels": pe.hard_labels,
            "soft_scores": pe.soft_scores,
            "item_tokens": pe.item_tokens,
        }
        if pe.split in ("train", "eval"):
            rec["split"] = pe.split
        if pe.soft_only:
            rec["soft_only"] = True
        if bm:
            rec["base_model"] = bm
        lines.append(json.dumps(rec, separators=(",", ":")))
    out_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_p


def load_pooled_cache(
    path: str | Path,
    *,
    expected_base_model: str | None = None,
) -> tuple[list[PooledExample], int, int]:
    out: list[PooledExample] = []
    det_g = 0
    det_q = 0
    exp_bm = expected_base_model.strip() if expected_base_model else ""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        cached_bm = str(r.get("base_model", "")).strip()
        if exp_bm and cached_bm and cached_bm != exp_bm:
            raise ValueError(
                f"Feature cache {path} was extracted for base_model={cached_bm!r}, "
                f"does not match --base-model {exp_bm!r}."
            )
        if not det_g and int(r.get("n_global_layers", 0)) > 0:
            det_g = int(r["n_global_layers"])
        if not det_q and int(r.get("n_q_heads", 0)) > 0:
            det_q = int(r["n_q_heads"])
        soft_raw = r.get("soft_scores")
        hard = [float(x) for x in r["hard_labels"]]
        toks = [int(t) for t in (r.get("item_tokens") or [1] * len(hard))]
        split_raw = str(r.get("split", "")).strip().lower()
        split_val = split_raw if split_raw in ("train", "eval") else ""
        out.append(
            PooledExample(
                f_mean=r["f_mean"],
                f_max=r["f_max"],
                f_sum=r["f_sum"],
                f_log=r["f_log"],
                hard_labels=hard,
                soft_scores=[float(s) for s in soft_raw] if soft_raw is not None else None,
                item_tokens=toks,
                source_id=str(r.get("source_id", "")),
                domain=str(r.get("domain", "")),
                split=split_val,
                soft_only=bool(r.get("soft_only", False)),
            )
        )
    return out, det_g, det_q


# ---------------------------------------------------------------------------
# Option A teacher soft-score fetcher + `hix2-serve` per-head extractor
# ---------------------------------------------------------------------------


def fetch_option_a_soft_scores(
    url: str,
    query: str,
    items: Sequence[str],
    *,
    timeout: float = 30.0,
) -> list[float]:
    """Queries a running `hix2` Option A `POST /v1/spotlight` server for teacher soft scores."""
    endpoint = resolve_spotlight_url(url)
    payload = json.dumps(
        {
            "query": query,
            "items": list(items),
            "top_k": 0,
            "threshold": 0.0,
            "return_scores": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "scores" in data and len(data["scores"]) == len(items):
        raw = [float(x) for x in data["scores"]]
    else:
        raw = [0.0] * len(items)
        for r in data.get("results", []):
            li = int(r["line"]) - 1
            if 0 <= li < len(raw):
                raw[li] = float(r["score"])
    mx = max(raw) if raw else 1.0
    if mx > 1.0 or (mx > 0.0 and not data.get("calibrated", False)):
        raw = [min(1.0, max(0.0, v / max(mx, 1e-6))) for v in raw]
    return raw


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
    bypass_layer: int | None = None,
    use_zstd: bool = False,
    timeout: float = 60.0,
) -> tuple[list[PooledExample], int, int]:
    """Queries `POST /v1/spotlight` (`per_head: true`) for exact `[mean, max, sum, log1p(100*sum)]`.

    Always sends an explicit `heads` entry targeting `bypass_layer` (auto-discovered
    if omitted) so any auto-loaded sidecar's non-unit `head_temps` are bypassed and
    extracted features match exported unit `head_temps = 1.0`.
    """
    eff_bypass = (
        bypass_layer
        if bypass_layer is not None
        else calibrate_heads.discover_attention_layer(url, use_zstd=use_zstd, timeout=timeout)
    )
    head_keys: list[tuple[int, int]] | None = None
    pooled: list[PooledExample] = []

    for ex in examples:
        n_items = len(ex.items)
        mats: dict[str, list[list[float]]] = {}
        for agg in ("mean", "max", "sum"):
            resp = calibrate_heads.post_spotlight(
                url,
                {
                    "query": ex.query,
                    "lines": ex.items,
                    "top_k": 0,
                    "threshold": 0.0,
                    "per_head": True,
                    "aggregation": agg,
                    "return_lines": False,
                    "heads": [{"layer": int(eff_bypass), "head": 0, "weight": 1.0}],
                },
                use_zstd=use_zstd,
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
                domain=str(ex.meta.get("domain", "")),
                soft_only=bool(ex.meta.get("soft_only", False)),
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
# Composite loss: alpha * BCE_hard + (1 - alpha) * BCE_soft + beta * ListNet KL
# ---------------------------------------------------------------------------


def compute_bce_and_listnet_grads(
    logits: Sequence[float],
    labels: Sequence[float],
    *,
    soft_scores: Sequence[float] | None = None,
    soft_only: bool = False,
    alpha: float = 0.5,
    beta_rank: float = 0.35,
    rank_temp: float = 0.5,
    pos_weight_cap: float = 4.0,
) -> tuple[float, list[float]]:
    """Composite hard BCE + weighted soft-distillation BCE + sharpened ListNet KL.

    Exact analytical match with `hix2`'s legacy Qwen4/LFM3 trainers (`alpha` weights
    hard BCE, `1 - alpha` weights soft distillation BCE). For distillation-only rows
    (`soft_only=True`), fabricated zero hard labels are excluded (`eff_alpha = 0.0`).
    """
    n = len(logits)
    if soft_scores is not None and len(soft_scores) != n:
        raise ValueError(f"soft_scores length {len(soft_scores)} != logits length {n}")
    use_soft_only = bool(soft_only and soft_scores is not None)
    pw_src = soft_scores if (use_soft_only and soft_scores is not None) else labels
    n_pos = max(1.0, sum(1.0 if y >= 0.5 else float(y) for y in pw_src))
    n_neg = max(1.0, float(n) - sum(1.0 if y >= 0.5 else float(y) for y in pw_src))
    pw = min(max(n_neg / n_pos, 1.0), pos_weight_cap)

    dlogits = [0.0] * n
    bce_hard_sum = 0.0
    bce_soft_sum = 0.0
    eff_alpha = 0.0 if use_soft_only else (alpha if soft_scores is not None else 1.0)
    for i in range(n):
        z = float(logits[i])
        y = float(labels[i])
        if z >= 0.0:
            sp_pos = z + math.log1p(math.exp(-min(z, 60.0)))
            sp_neg = math.log1p(math.exp(-min(z, 60.0)))
        else:
            sp_pos = math.log1p(math.exp(max(z, -60.0)))
            sp_neg = -z + math.log1p(math.exp(max(z, -60.0)))
        bce_hard_sum += pw * y * sp_neg + (1.0 - y) * sp_pos
        p = sigmoid(z)
        w_i = pw * y + (1.0 - y)
        d_i = eff_alpha * (w_i * p - pw * y)
        if soft_scores is not None:
            sc = min(max(float(soft_scores[i]), 1e-5), 1.0 - 1e-5)
            sw = 1.0 + (pw - 1.0) * sc
            bce_soft_sum += sw * (sc * sp_neg + (1.0 - sc) * sp_pos)
            d_i += (1.0 - eff_alpha) * sw * (p - sc)
        dlogits[i] = d_i / float(n)
    total_loss = (eff_alpha * bce_hard_sum + (1.0 - eff_alpha) * bce_soft_sum) / float(n)

    target_for_rank = (
        [eff_alpha * float(y) + (1.0 - eff_alpha) * float(s) for y, s in zip(labels, soft_scores)]
        if soft_scores is not None
        else [float(y) for y in labels]
    )
    if beta_rank > 0.0 and n >= 2 and (max(target_for_rank) - min(target_for_rank)) > 1e-4:
        t_max = max(y / 0.15 for y in target_for_rank)
        t_exp = [math.exp(y / 0.15 - t_max) for y in target_for_rank]
        t_sum = sum(t_exp)
        p_t = [v / t_sum for v in t_exp]

        z_max = max(float(z) / rank_temp for z in logits)
        z_exp = [math.exp(float(z) / rank_temp - z_max) for z in logits]
        z_sum = sum(z_exp)
        p_z = [v / z_sum for v in z_exp]

        kl = 0.0
        for i in range(n):
            pt = p_t[i]
            if pt > 1e-12:
                kl += pt * (math.log(pt) - math.log(max(p_z[i], 1e-12)))
            dlogits[i] += beta_rank * (p_z[i] - pt) / rank_temp
        total_loss += beta_rank * max(0.0, kl)

    return total_loss, dlogits


# ---------------------------------------------------------------------------
# Pure-Python synthetic generator & AdamW head trainer (zero third-party deps)
# ---------------------------------------------------------------------------


def generate_synthetic_examples(
    *,
    num_examples: int = 20,
    items_per_example: int = 20,
    n_global_layers: int = 6,
    n_q_heads: int = 16,
    seed: int = 42,
) -> tuple[list[SpotlightExample], list[SpotlightExample], list[PooledExample], list[PooledExample]]:
    rng = random.Random(seed)
    n_heads = n_global_layers * n_q_heads
    informative_heads = sorted(rng.sample(range(n_heads), k=max(2, min(8, max(2, n_heads // 8)))))
    anti_pool = list(set(range(n_heads)) - set(informative_heads))
    anti_heads = sorted(rng.sample(anti_pool, k=min(len(anti_pool), max(1, n_heads // 16)))) if anti_pool else []

    raw_examples: list[SpotlightExample] = []
    pooled_all: list[PooledExample] = []
    files = ("src/router.zig", "src/cache.zig", "src/auth.zig", "src/http.zig")

    for ei in range(num_examples):
        target_file = files[ei % len(files)]
        other_files = [f for f in files if f != target_file]
        n_blocks = 3
        blk_sz = max(4, items_per_example // n_blocks)
        target_pos_block = ei % n_blocks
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

    def apply_affine_calibration(self, scale: float, bias: float) -> None:
        """Applies `logit' = scale * logit + bias` across both linear and MLP branches."""
        self.logit_scale *= scale
        self.logit_bias = self.logit_bias * scale + bias
        if self.mlp_hidden > 0:
            self.mlp_w2 = [w * scale for w in self.mlp_w2]
            self.mlp_b2 *= scale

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
        pairs = [
            (
                [
                    self.forward_item(rec.f_mean[i], rec.f_max[i], rec.f_sum[i], rec.f_log[i])
                    for i in range(len(rec.hard_labels))
                ],
                rec.hard_labels,
                rec.item_tokens,
            )
            for rec in dataset
        ]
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
    beta_rank: float = 0.35,
    rank_temp: float = 0.5,
    pos_weight_cap: float = 12.0,
    loss_mode: str = "listnet",
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, float]]:
    """Trains `PurePythonSpotlightHead` with AdamW, cosine LR & best-eval checkpointing."""
    eval_before = head.evaluate(eval_data) if eval_data else {}
    h = head.total_heads
    hid_n = head.mlp_hidden
    in_d = head.mlp_in_dim

    m_hw = [0.0] * h
    v_hw = [0.0] * h
    m_ls = v_ls = m_lb = v_lb = 0.0
    m_w1 = [[0.0] * in_d for _ in range(hid_n)]
    v_w1 = [[0.0] * in_d for _ in range(hid_n)]
    m_b1 = [0.0] * hid_n
    v_b1 = [0.0] * hid_n
    m_w2 = [0.0] * hid_n
    v_w2 = [0.0] * hid_n
    m_b2 = v_b2 = 0.0

    cached_feats: list[list[list[float]]] = []
    if hid_n > 0:
        for rec in train_data:
            cached_feats.append(
                [rec.f_mean[i] + rec.f_max[i] + rec.f_sum[i] + rec.f_log[i] for i in range(len(rec.hard_labels))]
            )

    best_score = -1e9
    best_state = head.clone_state()
    saw_eval_metric = False
    if eval_before and eval_before.get("n_examples", 0.0) > 0.0:
        saw_eval_metric = True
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
        g_ls = g_lb = 0.0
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

            if loss_mode == "listnet":
                _loss_val, d_raw = compute_bce_and_listnet_grads(
                    logits,
                    labels,
                    soft_scores=soft,
                    soft_only=rec.soft_only,
                    alpha=alpha,
                    beta_rank=beta_rank,
                    rank_temp=rank_temp,
                    pos_weight_cap=pos_weight_cap,
                )
                d_logits = [g / n_ex for g in d_raw]
            else:
                use_soft_only = bool(rec.soft_only and soft is not None)
                eff_alpha = 0.0 if use_soft_only else (alpha if soft is not None else 1.0)
                pos_idx = [i for i, y in enumerate(labels) if y >= 0.5]
                neg_idx = [i for i, y in enumerate(labels) if y < 0.5]
                pos_w = min(pos_weight_cap, max(1.0, len(neg_idx) / max(1.0, len(pos_idx))))
                d_logits = [0.0] * n_it
                inv_n = 1.0 / (float(n_it) * n_ex)
                for i in range(n_it):
                    p = sigmoid(logits[i])
                    y = 1.0 if labels[i] >= 0.5 else 0.0
                    g_hard = (pos_w if y >= 0.5 else 1.0) * (p - y)
                    if soft is not None:
                        g_soft = p - min(1.0, max(0.0, soft[i]))
                        d_logits[i] = (eff_alpha * g_hard + (1.0 - eff_alpha) * g_soft) * inv_n
                    else:
                        d_logits[i] = g_hard * inv_n
                if beta_rank > 0.0 and pos_idx and neg_idx:
                    pair_list = [(pi, ni) for pi in pos_idx[:8] for ni in neg_idx[:12]]
                    rw = beta_rank / (float(len(pair_list)) * n_ex)
                    for pi, ni in pair_list:
                        g_pair = -sigmoid(-(logits[pi] - logits[ni])) * rw
                        d_logits[pi] += g_pair
                        d_logits[ni] -= g_pair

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
                rw, rm, rv, rg = head.mlp_w1[k], m_w1[k], v_w1[k], g_w1[k]
                for fi in range(in_d):
                    rw[fi], rm[fi], rv[fi] = _adamw_scalar(rw[fi], rg[fi], rm[fi], rv[fi], weight_decay)

        if eval_data:
            ev = head.evaluate(eval_data)
            if ev.get("n_examples", 0.0) > 0.0:
                saw_eval_metric = True
                key = ev["mrr@10"] + ev["macro_auroc"] - 0.5 * ev["bce"] - 0.25 * ev["ece"]
                if key >= best_score:
                    best_score = key
                    best_state = head.clone_state()

    if saw_eval_metric:
        head.load_state(best_state)
    eval_after = head.evaluate(eval_data) if eval_data else {}
    return eval_before, eval_after


# ---------------------------------------------------------------------------
# Backend 2: `hf-torch` (strictly lazy torch/transformers imports)
# ---------------------------------------------------------------------------


def _clean_lfm3_rope_params(raw_txt_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(raw_txt_cfg)
    rp = cfg.get("rope_parameters")
    if isinstance(rp, dict):
        cleaned: dict[str, Any] = {}
        for lt, params in rp.items():
            if isinstance(params, dict):
                p = dict(params)
                if p.get("rope_type", "default") == "default":
                    p.pop("factor", None)
                cleaned[lt] = p
            else:
                cleaned[lt] = params
        cfg["rope_parameters"] = cleaned
    return cfg


def build_prompt_and_item_weights(
    tokenizer: Any,
    items: Sequence[str],
    query: str,
    *,
    chat_template: str = "lfm3",
) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]]]:
    """Tokenizes prompt and returns exact `(ids, ctx_t0, ctx_t1, q_t0, q_t1, item_weights)`.

    Excludes trailing assistant / `<think></think>` suffix tokens from the probe span `q_t0:q_t1`.
    """
    if chat_template == "lfm3":
        prefix = "<|startoftext|><|im_start|>user\n"
        sep = "\nQuery: "
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    else:
        prefix = "Context:\n"
        sep = "\nQuery: "
        suffix = "\n"

    ctx_text = "\n".join(items) + "\n"
    full_text = prefix + ctx_text + sep + query + suffix
    ctx_c0 = len(prefix)
    ctx_c1 = ctx_c0 + len(ctx_text)
    q_c0 = ctx_c1 + len(sep)
    q_c1 = q_c0 + len(query)

    item_spans: list[tuple[int, int]] = []
    cur = 0
    for it in items:
        clen = len(it)
        item_spans.append((cur, cur + clen))
        cur += clen + 1

    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    ids: list[int] = [int(x) for x in enc["input_ids"]]
    offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    ctx_t0 = len(ids)
    ctx_t1 = 0
    q_t0 = len(ids)
    q_t1 = 0
    for ti, (a, b) in enumerate(offsets):
        if b > ctx_c0 and a < ctx_c1:
            ctx_t0 = min(ctx_t0, ti)
            ctx_t1 = ti + 1
        if b > q_c0 and a < q_c1:
            q_t0 = min(q_t0, ti)
            q_t1 = ti + 1
    if q_t0 < ctx_t1:
        q_t0 = ctx_t1
    if q_t1 <= q_t0:
        q_t1 = min(len(ids), q_t0 + 1)

    item_weights: list[list[tuple[int, float]]] = [[] for _ in range(len(items))]
    for rel, ti in enumerate(range(ctx_t0, ctx_t1)):
        sa, sb = offsets[ti]
        la = max(sa, ctx_c0) - ctx_c0
        lb = min(sb, ctx_c1) - ctx_c0
        if lb <= la:
            continue
        overlaps: list[tuple[int, int]] = []
        tot_c = 0
        for li, (ia, ib) in enumerate(item_spans):
            if ib <= la:
                continue
            if ia >= lb:
                break
            ov = min(lb, ib) - max(la, ia)
            if ov > 0:
                overlaps.append((li, ov))
                tot_c += ov
        if tot_c > 0:
            for li, ov in overlaps:
                item_weights[li].append((rel, ov / float(tot_c)))

    return ids, ctx_t0, ctx_t1, q_t0, q_t1, item_weights


def _prepare_example_for_max_seq_with_items(
    tokenizer: Any,
    ex: SpotlightExample,
    max_seq_len: int,
    *,
    chat_template: str = "lfm3",
) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]], list[float], list[float] | None, list[str]] | None:
    """Truncates negative tail items in O(1) tokenizer passes if prompt exceeds `max_seq_len`."""
    cur_items = list(ex.items)
    cur_hard = list(ex.hard_labels)
    cur_soft = list(ex.soft_scores) if ex.soft_scores is not None else None
    if len(cur_items) < 4:
        return None

    def _is_pos_flags(hard: Sequence[float], soft: Sequence[float] | None) -> list[bool]:
        has_hp = any(h >= 0.5 for h in hard)
        has_hn = any(h < 0.5 for h in hard)
        if (not has_hp or not has_hn) and soft is not None and len(soft) >= 2 and (max(soft) - min(soft)) > 1e-4:
            thr = (max(soft) + min(soft)) * 0.5
            return [s >= thr for s in soft]
        return [h >= 0.5 for h in hard]

    ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query, chat_template=chat_template)
    if len(ids) > max_seq_len:
        non_ctx_toks = len(ids) - max(0, c1 - c0)
        budget = max(32, max_seq_len - non_ctx_toks - 16)
        item_toks = [max(4, len(w)) for w in iw]
        pos_flags = _is_pos_flags(cur_hard, cur_soft)
        pos_toks = sum(t for t, p in zip(item_toks, pos_flags) if p)
        neg_budget = max(16, budget - pos_toks)
        kept_idx: list[int] = []
        used_neg = 0
        for i, (t, p) in enumerate(zip(item_toks, pos_flags)):
            if p:
                kept_idx.append(i)
            elif used_neg + t <= neg_budget:
                kept_idx.append(i)
                used_neg += t
        cur_items = [cur_items[i] for i in kept_idx]
        cur_hard = [cur_hard[i] for i in kept_idx]
        cur_soft = [cur_soft[i] for i in kept_idx] if cur_soft is not None else None
        if len(cur_items) < 4:
            return None
        ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query, chat_template=chat_template)

    while len(ids) > max_seq_len and len(cur_items) >= 4:
        pos_flags = _is_pos_flags(cur_hard, cur_soft)
        neg_indices = [i for i, p in enumerate(pos_flags) if not p]
        if not neg_indices:
            return None
        drop_n = max(1, len(neg_indices) // 4)
        drop_set = set(neg_indices[-drop_n:])
        cur_items = [v for i, v in enumerate(cur_items) if i not in drop_set]
        cur_hard = [v for i, v in enumerate(cur_hard) if i not in drop_set]
        cur_soft = [v for i, v in enumerate(cur_soft) if i not in drop_set] if cur_soft is not None else None
        if len(cur_items) < 4:
            return None
        ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query, chat_template=chat_template)

    has_hard_both = any(x >= 0.5 for x in cur_hard) and any(x < 0.5 for x in cur_hard)
    has_soft_signal = cur_soft is not None and len(cur_soft) >= 2 and (max(cur_soft) - min(cur_soft)) > 1e-4
    if len(ids) > max_seq_len or (not has_hard_both and not has_soft_signal):
        return None
    return ids, c0, c1, q0, q1, iw, cur_hard, cur_soft, cur_items


def prepare_example_for_max_seq(
    tokenizer: Any,
    ex: SpotlightExample,
    max_seq_len: int,
    *,
    chat_template: str = "lfm3",
) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]], list[float], list[float] | None] | None:
    """Truncates negative tail items in O(1) tokenizer passes if prompt exceeds `max_seq_len`."""
    prep = _prepare_example_for_max_seq_with_items(tokenizer, ex, max_seq_len, chat_template=chat_template)
    if prep is None:
        return None
    return prep[:8]


def resolve_hf_hook_targets(
    global_layers: Sequence[int],
    *,
    physical_layers: Sequence[int] | None = None,
    visit_call_indices: Sequence[int] | None = None,
    num_physical_layers: int | None = None,
) -> list[tuple[int, int]]:
    """Maps logical global layer visits to `(physical_layer_idx, call_idx)` pairs for HF hooks."""
    if physical_layers is not None:
        if len(physical_layers) != len(global_layers):
            raise ValueError(
                f"physical_layers length {len(physical_layers)} != global_layers length {len(global_layers)}"
            )
        calls = list(visit_call_indices) if visit_call_indices is not None else [0] * len(physical_layers)
        if len(calls) != len(physical_layers):
            raise ValueError(
                f"visit_call_indices length {len(calls)} != physical_layers length {len(physical_layers)}"
            )
        targets = [(int(p), int(c)) for p, c in zip(physical_layers, calls)]
    else:
        targets = [(int(li), 0) for li in global_layers]
    if num_physical_layers is not None:
        for phys_li, _c in targets:
            if phys_li < 0 or phys_li >= num_physical_layers:
                raise ValueError(
                    f"Physical global layer index {phys_li} out of range for model with {num_physical_layers} layers; "
                    "pass --config-json for looped architectures."
                )
    return targets


def validate_qk_cache_meta(
    blob: Any,
    *,
    base_model: str,
    n_global: int,
    n_q: int,
    global_layers: Sequence[int],
) -> None:
    """Validates that a `--cache-qk` payload matches the requested checkpoint & head layout."""
    if not isinstance(blob, dict):
        raise ValueError("Invalid Q/K cache payload: expected a mapping with 'meta', 'train', and 'eval'.")
    meta = blob.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("Q/K cache is missing 'meta' checkpoint identity; regenerate with --cache-qk.")
    exp_bm = base_model.strip()
    cached_bm = str(meta.get("base_model", "")).strip()
    if cached_bm != exp_bm:
        raise ValueError(f"Q/K cache was extracted for base_model={cached_bm!r}, expected {exp_bm!r}.")
    if int(meta.get("n_global_layers", -1)) != int(n_global) or int(meta.get("n_q_heads", -1)) != int(n_q):
        raise ValueError(
            f"Q/K cache head shape [{meta.get('n_global_layers')}, {meta.get('n_q_heads')}] "
            f"does not match [{n_global}, {n_q}]."
        )
    exp_gl = [int(x) for x in global_layers]
    cached_gl = [int(x) for x in (meta.get("global_layers") or [])]
    if cached_gl != exp_gl:
        raise ValueError(f"Q/K cache global_layers={cached_gl} does not match expected {exp_gl}.")


def _train_with_hf_torch(
    args: argparse.Namespace,
    train_examples: Sequence[SpotlightExample],
    eval_examples: Sequence[SpotlightExample],
    n_global: int,
    n_q: int,
    global_layers: Sequence[int],
    family: str,
    *,
    physical_layers: Sequence[int] | None = None,
    visit_call_indices: Sequence[int] | None = None,
    is_mla: bool = False,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Optional PyTorch backbone trainer with `LFM3-Omni` text-only load, Q/K LoRA & Q/K caching."""
    if is_mla or family == "deepseek41":
        raise SystemExit(
            f"--backend hf-torch does not support MLA architecture ({family!r}); "
            "use --backend hix2-serve for MLA checkpoints."
        )

    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    if args.dtype == "fp32":
        dtype = torch.float32
    elif args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32

    torch.manual_seed(args.seed)
    chat_tpl = "lfm3" if family == "lfm3" else "generic"

    def _resolve_model_dir(model_name_or_dir: str) -> Path:
        p = Path(model_name_or_dir)
        if p.exists():
            return p
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        allow = [
            "*.json",
            "*.py",
            "chat_template*",
            "tokenizer*",
            "model.safetensors",
            "model-*.safetensors",
            "model.safetensors.index.json",
        ]
        try:
            return Path(snapshot_download(model_name_or_dir, allow_patterns=allow, local_files_only=True))
        except Exception:
            return Path(snapshot_download(model_name_or_dir, allow_patterns=allow))

    def _load_text_only_sd(model_dir: Path, strip_prefix: str) -> dict[str, Any]:
        from safetensors.torch import load_file  # noqa: PLC0415

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            files = sorted({v for k, v in idx.get("weight_map", {}).items() if not strip_prefix or k.startswith(strip_prefix)})
        else:
            files = ["model.safetensors"]
        out_sd: dict[str, Any] = {}
        for fname in files:
            sd = load_file(str(model_dir / fname))
            for k, v in sd.items():
                if not strip_prefix:
                    out_sd[k] = v
                elif k.startswith(strip_prefix):
                    out_sd[k[len(strip_prefix) :]] = v
        return out_sd

    def _load_backbone() -> tuple[Any, Any, Any]:
        model_dir = _resolve_model_dir(args.base_model)
        cfg_path = model_dir / "config.json"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        tok_local = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=(family == "lfm3"), local_files_only=True)
        if raw_cfg.get("model_type") == "lfm3_omni" and isinstance(raw_cfg.get("text_config"), dict):
            from transformers.dynamic_module_utils import get_class_from_dynamic_module  # noqa: PLC0415

            Lfm3Config = get_class_from_dynamic_module("configuration_lfm3.Lfm3Config", str(model_dir), local_files_only=True)
            Lfm3Model = get_class_from_dynamic_module("modeling_lfm3.Lfm3Model", str(model_dir), local_files_only=True)
            txt_cfg = Lfm3Config(**_clean_lfm3_rope_params(raw_cfg["text_config"]))
            old_dt = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                mdl = Lfm3Model(txt_cfg)
            finally:
                torch.set_default_dtype(old_dt)
            lm_sd = _load_text_only_sd(model_dir, "model.language_model.") or _load_text_only_sd(model_dir, "language_model.")
            mdl.load_state_dict(lm_sd, strict=True)
            mdl = mdl.to(device=device, dtype=dtype)
        else:
            cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=(family == "lfm3"), local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                config=cfg,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=(family == "lfm3"),
                local_files_only=True,
            ).to(device)
        for p in mdl.parameters():
            p.requires_grad_(False)
        mdl.eval()
        inner = getattr(mdl, "model", mdl)
        return tok_local, mdl, getattr(inner, "layers")

    if len(global_layers) != n_global:
        raise ValueError(f"--global-layers has {len(global_layers)} entries, expected n_global_layers={n_global}")

    class GlobalQKLoRALinear(nn.Module):
        def __init__(self, base: Any, rank: int, alpha_lora: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.scaling = alpha_lora / max(1, rank)
            dev = base.weight.device
            self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
            return out + delta.to(dtype=out.dtype)

        @torch.no_grad()
        def merged_weight(self) -> Any:
            return (self.base.weight.float() + (self.lora_b @ self.lora_a) * self.scaling).to(dtype=self.base.weight.dtype)

    def _rotate_half(x: Any) -> Any:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rotary(x: Any, cos: Any, sin: Any) -> Any:
        return ((x.float() * cos.unsqueeze(1).float()) + (_rotate_half(x.float()) * sin.unsqueeze(1).float())).to(dtype=x.dtype)

    def _extract_qk(mdl: Any, lyr_list: Any, inp: Any, q0: int, q1: int) -> tuple[Any, Any]:
        targets = resolve_hf_hook_targets(
            global_layers,
            physical_layers=physical_layers,
            visit_call_indices=visit_call_indices,
            num_physical_layers=len(lyr_list),
        )
        visit_to_gi: dict[tuple[int, int], int] = {vc: gi for gi, vc in enumerate(targets)}
        unique_phys = sorted({p for p, _c in targets})
        seen_calls: dict[int, int] = {}
        cap_q: dict[int, Any] = {}
        cap_k: dict[int, Any] = {}
        hooks = []

        def _make_hook(phys_li: int):
            def _fn(mod: Any, fargs: tuple[Any, ...], fkw: dict[str, Any]) -> None:
                call_idx = seen_calls.get(phys_li, 0)
                seen_calls[phys_li] = call_idx + 1
                gi = visit_to_gi.get((phys_li, call_idx))
                if gi is None:
                    return
                if not (hasattr(mod, "q_proj") and hasattr(mod, "k_proj")):
                    raise RuntimeError(
                        f"Attention module at physical layer {phys_li} lacks q_proj/k_proj "
                        "(e.g. MLA checkpoint); use --backend hix2-serve instead."
                    )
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
                q = _apply_rotary(q.transpose(1, 2), pe[0][:, q0:q1, :], pe[1][:, q0:q1, :])
                k = _apply_rotary(k.transpose(1, 2), pe[0][:, :q1, :], pe[1][:, :q1, :])
                cap_q[gi] = q[0]
                cap_k[gi] = k[0]

            return _fn

        for phys_li in unique_phys:
            hooks.append(lyr_list[phys_li].self_attn.register_forward_pre_hook(_make_hook(phys_li), with_kwargs=True))
        try:
            mdl(input_ids=inp, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        if len(cap_q) != len(global_layers):
            raise RuntimeError(f"Expected {len(global_layers)} global Q/K hooks, captured {len(cap_q)}")
        return (
            torch.stack([cap_q[gi] for gi in range(len(global_layers))], dim=0),
            torch.stack([cap_k[gi] for gi in range(len(global_layers))], dim=0),
        )

    def _attn_mass(q: Any, k: Any, c0: int, c1: int, q0: int, inv_t: Any) -> Any:
        ng, nq, q_len, hd = q.shape
        n_kv = k.shape[1]
        q_t1 = k.shape[2]
        k_exp = k.repeat_interleave(nq // n_kv, dim=1) if n_kv != nq else k
        sc = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * ((hd**-0.5) * inv_t.float().reshape(ng, nq, 1, 1))
        q_pos = torch.arange(q0, q0 + q_len, device=sc.device).unsqueeze(1)
        k_pos = torch.arange(0, q_t1, device=sc.device).unsqueeze(0)
        sc = sc.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), -1e9)
        return F.softmax(sc, dim=-1)[:, :, :, c0:c1].mean(dim=2).reshape(ng * nq, c1 - c0)

    def _compute_loss_torch(logits: Any, hard: Any, soft: Any | None, *, soft_only: bool = False) -> Any:
        use_soft_only = bool(soft_only and soft is not None)
        pw_src = soft if (use_soft_only and soft is not None) else hard
        n_pos = pw_src.sum().clamp_min(1.0)
        n_neg = (pw_src.numel() - pw_src.sum()).clamp_min(1.0)
        pw = (n_neg / n_pos).clamp(1.0, args.pos_weight_cap)
        if use_soft_only:
            bce_h = torch.zeros((), device=logits.device, dtype=logits.dtype)
        else:
            bce_h = F.binary_cross_entropy_with_logits(logits, hard, pos_weight=pw)
        if soft is not None:
            sc = soft.clamp(1e-5, 1.0 - 1e-5)
            sw = 1.0 + (pw - 1.0) * sc
            bce_s = (F.binary_cross_entropy_with_logits(logits, sc, reduction="none") * sw).mean()
            eff_a = 0.0 if use_soft_only else args.alpha
            tgt_rank = eff_a * hard + (1.0 - eff_a) * soft
        else:
            bce_s = torch.zeros((), device=logits.device, dtype=logits.dtype)
            eff_a = 1.0
            tgt_rank = hard
        if logits.numel() >= 2 and (tgt_rank.max() - tgt_rank.min()) > 1e-4:
            p_t = F.softmax(tgt_rank / 0.15, dim=0)
            lp_z = F.log_softmax(logits / args.rank_temp, dim=0)
            rank_l = (-(p_t * lp_z).sum() + (p_t * (p_t + 1e-8).log()).sum()).clamp_min(0.0)
        else:
            rank_l = torch.zeros((), device=logits.device, dtype=logits.dtype)
        return eff_a * bce_h + (1.0 - eff_a) * bce_s + args.beta_rank * rank_l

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

        def forward_mass(self, mass: Any, iw: Sequence[Sequence[tuple[int, float]]]) -> Any:
            num_items = len(iw)
            n_h = n_global * n_q
            f_sum = torch.zeros((num_items, n_h), device=device)
            w_sum = torch.zeros((num_items, 1), device=device)
            f_max = torch.zeros((num_items, n_h), device=device)
            for li, pairs in enumerate(iw):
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

    @torch.no_grad()
    def _cache_qk(mdl: Any, lyr_list: Any, tok_local: Any, ex_list: Sequence[SpotlightExample]) -> list[dict[str, Any]]:
        out = []
        t0 = time.time()
        for idx, ex in enumerate(ex_list):
            prep = _prepare_example_for_max_seq_with_items(tok_local, ex, args.max_seq_len, chat_template=chat_tpl)
            if prep is None:
                continue
            ids, c0, c1, q0, q1, iw, hard_l, soft_l, kept_items = prep
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            qa, ka = _extract_qk(mdl, lyr_list, inp, q0, q1)
            out.append(
                {
                    "q": qa.detach().cpu(),
                    "k": ka.detach().cpu(),
                    "c0": c0,
                    "c1": c1,
                    "q0": q0,
                    "iw": iw,
                    "labels": torch.tensor(hard_l, dtype=torch.float32),
                    "soft": torch.tensor(soft_l, dtype=torch.float32) if soft_l is not None else None,
                    "soft_only": bool(ex.meta.get("soft_only", False)),
                    "tokens": [estimate_tokens(it) for it in kept_items],
                }
            )
            if (idx + 1) % 50 == 0:
                print(f"[cache:qk] {idx + 1}/{len(ex_list)} kept={len(out)} ({time.time() - t0:.1f}s)")
        return out

    head = TorchHead().to(device)
    cache_p = Path(args.cache_qk) if args.cache_qk else None

    if args.lora_rank <= 0:
        if cache_p is not None and cache_p.is_file():
            blob = torch.load(str(cache_p), map_location="cpu", weights_only=True)
            validate_qk_cache_meta(
                blob,
                base_model=args.base_model,
                n_global=n_global,
                n_q=n_q,
                global_layers=global_layers,
            )
            train_cached, eval_cached = blob["train"], blob["eval"]
        else:
            tok_local, mdl, lyr_list = _load_backbone()
            train_cached = _cache_qk(mdl, lyr_list, tok_local, train_examples)
            eval_cached = _cache_qk(mdl, lyr_list, tok_local, eval_examples) if eval_examples else []
            del mdl, lyr_list
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if cache_p is not None:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "meta": {
                            "base_model": args.base_model.strip(),
                            "n_global_layers": int(n_global),
                            "n_q_heads": int(n_q),
                            "global_layers": [int(x) for x in global_layers],
                        },
                        "train": train_cached,
                        "eval": eval_cached,
                    },
                    str(cache_p),
                )
        if not train_cached:
            raise RuntimeError("No training examples fit within --max-seq-len under hf-torch backend")

        @torch.no_grad()
        def _eval_cached() -> dict[str, float]:
            pairs = []
            inv_t = 1.0 / head.temps()
            for r in eval_cached:
                mass = _attn_mass(r["q"].to(device), r["k"].to(device), r["c0"], r["c1"], r["q0"], inv_t)
                pairs.append((head.forward_mass(mass, r["iw"]).cpu().tolist(), r["labels"].tolist(), r["tokens"]))
            return compute_ranking_metrics(pairs, scores_are_probs=False) if pairs else {}

        eval_before = _eval_cached()
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        saw_eval_metric = bool(eval_before and eval_before.get("n_examples", 0.0) > 0.0)
        best_score = eval_before.get("mrr@10", 0.0) + eval_before.get("macro_auroc", 0.5) - 0.5 * eval_before.get("bce", 1.0)
        rng_tr = random.Random(args.seed)
        batch_sz = 8
        for _ in range(args.epochs):
            order = list(range(len(train_cached)))
            rng_tr.shuffle(order)
            opt.zero_grad()
            accum = 0
            for si, idx in enumerate(order):
                r = train_cached[idx]
                mass = _attn_mass(r["q"].to(device), r["k"].to(device), r["c0"], r["c1"], r["q0"], 1.0 / head.temps())
                lg = head.forward_mass(mass, r["iw"])
                soft_t = r["soft"].to(device) if r["soft"] is not None else None
                loss = _compute_loss_torch(lg, r["labels"].to(device), soft_t, soft_only=bool(r.get("soft_only", False)))
                denom = float(min(batch_sz, len(order) - (si // batch_sz) * batch_sz))
                (loss / denom).backward()
                accum += 1
                if accum >= batch_sz or si == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad()
                    accum = 0
            sched.step()
            ev = _eval_cached()
            if ev and ev.get("n_examples", 0.0) > 0.0:
                saw_eval_metric = True
                key = ev["mrr@10"] + ev["macro_auroc"] - 0.5 * ev["bce"]
                if key >= best_score:
                    best_score = key
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if saw_eval_metric:
            head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        eval_after = _eval_cached()
    else:
        tok_local, mdl, lyr_list = _load_backbone()
        hook_targets = resolve_hf_hook_targets(
            global_layers,
            physical_layers=physical_layers,
            visit_call_indices=visit_call_indices,
            num_physical_layers=len(lyr_list),
        )
        lora_attached: list[tuple[int, str, Any]] = []
        wrapped_keys: set[tuple[int, str]] = set()
        for phys_li in sorted({p for p, _c in hook_targets}):
            attn = getattr(lyr_list[phys_li], "self_attn", None)
            if attn is None:
                continue
            for pname in ("q_proj", "k_proj"):
                if (phys_li, pname) in wrapped_keys:
                    continue
                mod = getattr(attn, pname, None)
                if isinstance(mod, nn.Linear):
                    wrapped = GlobalQKLoRALinear(mod, rank=args.lora_rank, alpha_lora=args.lora_alpha)
                    setattr(attn, pname, wrapped)
                    lora_attached.append((phys_li, pname, wrapped))
                    wrapped_keys.add((phys_li, pname))
        params = list(head.parameters()) + [p for _, _, m in lora_attached for p in (m.lora_a, m.lora_b)]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        eval_cached_0 = _cache_qk(mdl, lyr_list, tok_local, eval_examples) if eval_examples else []

        @torch.no_grad()
        def _eval_from(cached_list: list[dict[str, Any]]) -> dict[str, float]:
            pairs = []
            inv_t = 1.0 / head.temps()
            for r in cached_list:
                mass = _attn_mass(r["q"].to(device), r["k"].to(device), r["c0"], r["c1"], r["q0"], inv_t)
                pairs.append((head.forward_mass(mass, r["iw"]).cpu().tolist(), r["labels"].tolist(), r["tokens"]))
            return compute_ranking_metrics(pairs, scores_are_probs=False) if pairs else {}

        eval_before = _eval_from(eval_cached_0)
        for _ in range(args.epochs):
            for ex in train_examples:
                prep = prepare_example_for_max_seq(tok_local, ex, args.max_seq_len, chat_template=chat_tpl)
                if prep is None:
                    continue
                ids, c0, c1, q0, q1, iw, hard_l, soft_l = prep
                inp = torch.tensor([ids], device=device, dtype=torch.long)
                qa, ka = _extract_qk(mdl, lyr_list, inp, q0, q1)
                mass = _attn_mass(qa, ka, c0, c1, q0, 1.0 / head.temps())
                lg = head.forward_mass(mass, iw)
                soft_t = torch.tensor(soft_l, device=device, dtype=torch.float32) if soft_l is not None else None
                opt.zero_grad()
                _compute_loss_torch(
                    lg,
                    torch.tensor(hard_l, device=device, dtype=torch.float32),
                    soft_t,
                    soft_only=bool(ex.meta.get("soft_only", False)),
                ).backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
        eval_after = _eval_from(_cache_qk(mdl, lyr_list, tok_local, eval_examples) if eval_examples else [])
        if args.merge_lora_out and lora_attached:
            merged = {f"model.layers.{li}.self_attn.{pname}.weight": mod.merged_weight() for li, pname, mod in lora_attached}
            model_card.write_safetensors(Path(args.merge_lora_out) / "lora_qk_merged.safetensors", merged)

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
# Dynamic architecture resolution & CLI
# ---------------------------------------------------------------------------


def _resolve_arch_details(args: argparse.Namespace) -> dict[str, Any]:
    """Resolves full architecture metadata including looped physical mappings and `is_mla`."""
    derived: dict[str, Any] = {}
    if getattr(args, "config_json", None) is not None:
        derived = model_card.derive_arch_from_hf_config(args.config_json, model_hint=args.base_model)
    else:
        bm_path = Path(args.base_model)
        cfg_candidate = (bm_path / "config.json") if bm_path.is_dir() else (bm_path if bm_path.is_file() and bm_path.suffix == ".json" else None)
        if cfg_candidate is not None and cfg_candidate.is_file():
            derived = model_card.derive_arch_from_hf_config(cfg_candidate, model_hint=args.base_model)

    if not derived and not args.dry_run and args.backend == "hix2-serve":
        try:
            derived = model_card.probe_arch_from_hix2_serve(args.url, timeout=min(15.0, args.timeout))
        except Exception:
            derived = {}

    family = args.model_family or derived.get("model_family") or model_card.infer_model_family(args.base_model)
    preset = model_card.MODEL_ARCH_PRESETS.get(family, {})
    n_global = args.n_global_layers or int(derived.get("n_global_layers") or preset.get("n_global_layers") or 6)
    n_q = args.n_q_heads or int(derived.get("n_q_heads") or preset.get("n_q_heads") or 16)
    if args.global_layers:
        global_layers = [int(x.strip()) for x in args.global_layers.split(",") if x.strip()]
        physical_global_layers: list[int] | None = None
        visit_call_indices: list[int] | None = None
    elif derived.get("global_layers"):
        global_layers = list(derived["global_layers"])
        physical_global_layers = list(derived["physical_global_layers"]) if "physical_global_layers" in derived else None
        visit_call_indices = list(derived["visit_call_indices"]) if "visit_call_indices" in derived else None
    else:
        global_layers = list(preset.get("global_layers") or [])
        physical_global_layers = list(preset["physical_global_layers"]) if "physical_global_layers" in preset else None
        visit_call_indices = list(preset["visit_call_indices"]) if "visit_call_indices" in preset else None
    src = str(derived.get("source") or ("preset_fallback" if preset else "cli_default"))
    return {
        "model_family": family,
        "n_global_layers": n_global,
        "n_q_heads": n_q,
        "global_layers": global_layers,
        "physical_global_layers": physical_global_layers,
        "visit_call_indices": visit_call_indices,
        "is_mla": bool(derived.get("is_mla", family == "deepseek41")),
        "source": src,
    }


def _resolve_arch(args: argparse.Namespace) -> tuple[str, int, int, list[int], str]:
    """Resolves `(family, n_global, n_q, global_layers, source)` dynamically.

    Precedence:
      1. Explicit `--config-json` or local `--base-model/config.json`
      2. Live `hix2-serve` probe (when `--backend hix2-serve` and not `--dry-run`)
      3. `model_card.MODEL_ARCH_PRESETS` fallback
    CLI flags (`--model-family`, `--n-global-layers`, `--n-q-heads`, `--global-layers`) override.
    """
    info = _resolve_arch_details(args)
    return (
        info["model_family"],
        info["n_global_layers"],
        info["n_q_heads"],
        info["global_layers"],
        info["source"],
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train and package a universal Spotlight sidecar adapter bundle.")
    p.add_argument("--backend", choices=("hix2-serve", "hf-torch"), default="hix2-serve")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Running hix2 serve base URL for --backend hix2-serve.")
    p.add_argument("--base-model", default="LiquidAI/LFM3-Omni-2B", help="Base model ID or local path.")
    p.add_argument("--config-json", type=Path, default=None, help="Optional HF config.json for dynamic layer/head derivation.")
    p.add_argument("--model-family", default=None, help="Override inferred family (qwen4, lfm3, inkling2, muse_glimmer, mistral5, deepseek41).")
    p.add_argument("--adapter-name", default=None, help="Adapter subfolder slug (auto-slugged if omitted).")
    p.add_argument("--version", default="v1", help="Adapter version suffix used in auto-slugging.")
    p.add_argument("--out-root", type=Path, default=Path("adapters"), help="Root directory for per-adapter subfolders.")
    p.add_argument("--license", dest="license_id", default="apache-2.0")

    p.add_argument("--n-global-layers", type=int, default=0, help="Number of global full-attention layers.")
    p.add_argument("--n-q-heads", type=int, default=0, help="Number of query heads per global layer.")
    p.add_argument("--global-layers", default="", help="Comma-separated global layer indices.")
    p.add_argument("--bypass-layer", type=int, default=None, help="Layer index sent in `heads` to bypass auto-loaded sidecars.")
    p.add_argument("--mlp-hidden", type=int, default=32, help="2-layer SiLU MLP hidden dim (0 = linear-only).")

    p.add_argument("--from-git-repo", action="append", default=[], help="Git repo for chronological SWE commit split (repeatable).")
    p.add_argument("--max-commits", type=int, default=40, help="Max commits per git repo.")
    p.add_argument("--context-lines", type=int, default=5, help="Unified diff context lines per hunk.")
    p.add_argument("--graded-neighbor-score", type=float, default=0.0, help="Optional soft label for adjacent diff context lines.")
    p.add_argument("--swe-jsonl", type=Path, default=None, help="JSONL file with SWE patches or items/labels.")
    p.add_argument("--distill-jsonl", type=Path, default=None, help="JSONL file with Option A teacher soft scores.")
    p.add_argument("--option-a-url", default=None, help="Live Option A POST /v1/spotlight URL for teacher soft scores.")

    p.add_argument("--corpus-manifest", type=Path, default=None, help="Optional corpus_v7_manifest.json path.")
    p.add_argument("--calib-dir", type=Path, default=None, help="Staged corpus_v7 directory containing categories/*.txt.")
    p.add_argument("--corpus-public-only", action="store_true")
    p.add_argument("--corpus-categories", default="", help="Comma-separated subset of corpus_v7 categories.")
    p.add_argument("--corpus-train-examples", type=int, default=40)
    p.add_argument("--corpus-eval-examples", type=int, default=16)

    p.add_argument("--eval-frac", type=float, default=0.25, help="Fraction of newest chronological groups held out for eval.")
    p.add_argument("--max-items", type=int, default=96, help="Max candidate items per example.")
    p.add_argument("--cache-features", type=Path, default=None, help="Optional JSONL path to save/load pooled hix2-serve features.")
    p.add_argument("--cache-qk", type=Path, default=None, help="Optional .pt path to save/load hf-torch Q/K tensors.")
    p.add_argument("--lora-rank", type=int, default=0, help="Optional Q/K LoRA rank on global layers (hf-torch only).")
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--merge-lora-out", type=Path, default=None, help="Optional directory to save merged Q/K LoRA weights.")

    p.add_argument("--dry-run", action="store_true", help="Run offline with deterministic synthetic SWE examples.")
    p.add_argument("--num-dry-run-examples", type=int, default=20)
    p.add_argument("--dry-run-items", type=int, default=18)

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--loss-mode", choices=("listnet", "pairwise"), default="listnet")
    p.add_argument("--alpha", type=float, default=0.5, help="Hard BCE weight vs (1 - alpha) soft distillation BCE.")
    p.add_argument("--beta-rank", type=float, default=0.35, help="Ranking loss weight (ListNet KL or pairwise logistic).")
    p.add_argument("--rank-temp", type=float, default=0.5, help="Prediction softmax temperature for ListNet KL.")
    p.add_argument("--pos-weight-cap", type=float, default=12.0)
    p.add_argument("--fit-calibration", action="store_true", help="Post-train Platt (logit_scale, logit_bias) tightening.")
    p.add_argument("--zstd", action="store_true", help="Use zstd compression for hix2-serve requests.")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-eval-json", type=Path, default=None, help="Optional extra JSON path to write eval_report.")
    return p


def _split_calibration_and_eval(
    train_pooled: Sequence[PooledExample],
    eval_pooled: Sequence[PooledExample],
    fit_calibration: bool,
) -> tuple[list[PooledExample], list[PooledExample]]:
    """Splits held-out `eval_pooled` chronologically into `(cal_pooled, report_eval)`."""
    if not fit_calibration or not eval_pooled:
        return [], list(eval_pooled)
    if len(eval_pooled) >= 2:
        # Older held-out examples calibrate Platt scaling; newest remain untouched for reporting.
        n_cal = max(1, len(eval_pooled) // 2)
        return list(eval_pooled[:n_cal]), list(eval_pooled[n_cal:])
    # Single held-out example cannot be split; calibrate on train_pooled so report_eval stays untouched.
    return list(train_pooled), list(eval_pooled)


def _fit_and_apply_calibration(
    head: PurePythonSpotlightHead,
    cal_pooled: Sequence[PooledExample],
    report_eval: Sequence[PooledExample],
) -> tuple[bool, dict[str, float]]:
    """Fits Platt `(logit_scale, logit_bias)` on `cal_pooled` and evaluates on untouched `report_eval`."""
    cal_items = [r for r in cal_pooled if not r.soft_only]
    if not cal_items:
        return False, {}
    has_pos = any(y >= 0.5 for r in cal_items for y in r.hard_labels)
    has_neg = any(y < 0.5 for r in cal_items for y in r.hard_labels)
    if not has_pos or not has_neg:
        return False, {}
    raw_pairs = [
        (
            [head.forward_item(r.f_mean[i], r.f_max[i], r.f_sum[i], r.f_log[i]) for i in range(len(r.hard_labels))],
            r.hard_labels,
        )
        for r in cal_items
    ]
    has_finite_pos = any(math.isfinite(s) and y >= 0.5 for scores, labels in raw_pairs for s, y in zip(scores, labels))
    has_finite_neg = any(math.isfinite(s) and y < 0.5 for scores, labels in raw_pairs for s, y in zip(scores, labels))
    if not has_finite_pos or not has_finite_neg:
        return False, {}
    fit = calibrate_heads.fit_temperature_and_bias(raw_pairs, init_scale=1.0, init_bias=0.0)
    head.apply_affine_calibration(fit["logit_scale"], fit["logit_bias"])
    return True, (head.evaluate(report_eval) if report_eval else {})


def _run_pure_python_training(
    args: argparse.Namespace,
    n_global: int,
    n_q: int,
    train_pooled: Sequence[PooledExample],
    eval_pooled: Sequence[PooledExample],
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], bool, int, int, int]:
    """Trains `PurePythonSpotlightHead`, keeping calibration data disjoint from reported eval."""
    cal_pooled, report_eval = _split_calibration_and_eval(train_pooled, eval_pooled, bool(args.fit_calibration))
    sel_eval = cal_pooled if args.fit_calibration else report_eval
    head = PurePythonSpotlightHead(n_global, n_q, mlp_hidden=args.mlp_hidden, seed=args.seed)
    eval_before = head.evaluate(report_eval) if report_eval else {}
    _sel_before, sel_after = train_pure_python(
        head,
        train_pooled,
        sel_eval,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        alpha=args.alpha,
        beta_rank=args.beta_rank,
        rank_temp=args.rank_temp,
        pos_weight_cap=args.pos_weight_cap,
        loss_mode=args.loss_mode,
        seed=args.seed,
    )
    calibrated = False
    if args.fit_calibration and cal_pooled:
        cal_ok, cal_eval = _fit_and_apply_calibration(head, cal_pooled, report_eval)
        if cal_ok:
            calibrated = True
            eval_after = cal_eval
        else:
            eval_after = head.evaluate(report_eval) if report_eval else sel_after
    else:
        eval_after = head.evaluate(report_eval) if report_eval else sel_after
    return (
        head.export_tensors(),
        eval_before,
        eval_after,
        calibrated,
        len(train_pooled),
        len(cal_pooled),
        len(report_eval),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    arch_info = _resolve_arch_details(args)
    family = arch_info["model_family"]
    n_global = arch_info["n_global_layers"]
    n_q = arch_info["n_q_heads"]
    global_layers = arch_info["global_layers"]
    arch_source = arch_info["source"]
    slug = args.adapter_name or model_card.slugify_adapter_name(args.base_model, version=args.version)
    feature_mode = "mean_max_sum_log" if args.mlp_hidden > 0 else "linear_sum"
    corpus_summary: dict[str, Any] | None = None
    calibrated = False
    n_train_examples = 0
    n_cal_examples = 0
    n_eval_examples = 0

    if args.dry_run:
        train_source = "synthetic-dry-run"
        train_ex, eval_ex, train_pooled, eval_pooled = generate_synthetic_examples(
            num_examples=args.num_dry_run_examples,
            items_per_example=args.dry_run_items,
            n_global_layers=n_global,
            n_q_heads=n_q,
            seed=args.seed,
        )
        (
            tensors,
            eval_before,
            eval_after,
            calibrated,
            n_train_examples,
            n_cal_examples,
            n_eval_examples,
        ) = _run_pure_python_training(args, n_global, n_q, train_pooled, eval_pooled)
    elif args.cache_features is not None and args.cache_features.is_file() and args.backend == "hix2-serve":
        cached_pooled, det_g, det_q = load_pooled_cache(args.cache_features, expected_base_model=args.base_model)
        if det_g > 0 and det_q > 0:
            n_global, n_q = det_g, det_q
        elif cached_pooled and cached_pooled[0].f_sum:
            tot = len(cached_pooled[0].f_sum[0])
            if n_global * n_q != tot:
                raise ValueError(f"Cached head count {tot} does not match [{n_global}, {n_q}]")
        has_all_splits = bool(cached_pooled) and all(pe.split in ("train", "eval") for pe in cached_pooled)
        if has_all_splits:
            train_pooled = [pe for pe in cached_pooled if pe.split == "train"]
            eval_pooled = [pe for pe in cached_pooled if pe.split == "eval"]
            if not train_pooled:
                raise ValueError(f"Feature cache {args.cache_features} contains no 'train' examples.")
        else:
            # Legacy caches store chronological train examples followed by newest held-out examples;
            # preserve order instead of shuffling across the chronological boundary.
            n_eval = max(1, min(len(cached_pooled) - 1, round(len(cached_pooled) * args.eval_frac))) if len(cached_pooled) >= 2 else 0
            split_idx = len(cached_pooled) - n_eval
            train_pooled = cached_pooled[:split_idx] if n_eval else cached_pooled
            eval_pooled = cached_pooled[split_idx:] if n_eval else []
        train_source = f"cache:{args.cache_features.name}"
        (
            tensors,
            eval_before,
            eval_after,
            calibrated,
            n_train_examples,
            n_cal_examples,
            n_eval_examples,
        ) = _run_pure_python_training(args, n_global, n_q, train_pooled, eval_pooled)
    else:
        swe_sources: list[SpotlightExample] = []
        source_labels: list[str] = []
        if args.from_git_repo:
            swe_sources.extend(
                extract_git_repo_examples(
                    args.from_git_repo,
                    max_commits_per_repo=args.max_commits,
                    max_items=args.max_items,
                    context_lines=args.context_lines,
                    graded_neighbor_score=args.graded_neighbor_score,
                    seed=args.seed,
                )
            )
            source_labels.append("git:" + ",".join(Path(r).name for r in args.from_git_repo))
        if args.swe_jsonl is not None:
            swe_sources.extend(load_jsonl_examples(args.swe_jsonl))
            source_labels.append(f"jsonl:{args.swe_jsonl.name}")
        if args.distill_jsonl is not None:
            swe_sources.extend(load_jsonl_examples(args.distill_jsonl))
            source_labels.append(f"distill:{args.distill_jsonl.name}")

        train_ex: list[SpotlightExample] = []
        eval_ex: list[SpotlightExample] = []
        if swe_sources:
            try:
                tr_swe, ev_swe = chronological_split(swe_sources, eval_frac=args.eval_frac)
                train_ex.extend(tr_swe)
                eval_ex.extend(ev_swe)
            except ValueError:
                if args.calib_dir is None:
                    raise
                # Keep singleton SWE input in training so corpus_v7 supplies the held-out split.
                train_ex.extend(swe_sources)

        if args.calib_dir is not None:
            cats = [c.strip() for c in args.corpus_categories.split(",") if c.strip()] or None
            c_tr, c_ev, corpus_summary = datasets.load_corpus_v7_examples(
                args.calib_dir,
                manifest_path=args.corpus_manifest,
                categories=cats,
                public_only=args.corpus_public_only,
                total_train_examples=args.corpus_train_examples,
                total_eval_examples=args.corpus_eval_examples,
                items_per_example=min(32, max(8, args.max_items)),
                seed=args.seed,
            )
            train_ex.extend(c_tr)
            eval_ex.extend(c_ev)
            source_labels.append(f"corpus_v7:{corpus_summary.get('bundle_id', 'v7')}")

        if not train_ex:
            raise SystemExit("Provide --from-git-repo, --swe-jsonl, --distill-jsonl, --calib-dir, or --dry-run.")
        train_source = ";".join(source_labels)

        if args.option_a_url:
            for ex in train_ex:
                if ex.soft_scores is None:
                    ex.soft_scores = fetch_option_a_soft_scores(args.option_a_url, ex.query, ex.items, timeout=args.timeout)

        if args.backend == "hf-torch":
            if args.fit_calibration:
                raise SystemExit(
                    "--fit-calibration is not supported with --backend hf-torch; "
                    "omit it or use --backend hix2-serve."
                )
            if not global_layers:
                raise SystemExit("Specify --global-layers or --config-json for --backend hf-torch on this model family.")
            tensors, eval_before, eval_after = _train_with_hf_torch(
                args,
                train_ex,
                eval_ex,
                n_global,
                n_q,
                global_layers,
                family,
                physical_layers=arch_info.get("physical_global_layers"),
                visit_call_indices=arch_info.get("visit_call_indices"),
                is_mla=bool(arch_info.get("is_mla", False)),
            )
            n_train_examples = len(train_ex)
            n_eval_examples = len(eval_ex)
        else:
            exp_shape = (args.n_global_layers, args.n_q_heads) if (args.n_global_layers and args.n_q_heads) else None
            eff_bypass = (
                args.bypass_layer
                if args.bypass_layer is not None
                else calibrate_heads.discover_attention_layer(args.url, use_zstd=args.zstd, timeout=args.timeout)
            )
            train_pooled, det_g, det_q = extract_pooled_from_hix2_serve(
                args.url,
                train_ex,
                expected_shape=exp_shape,
                bypass_layer=eff_bypass,
                use_zstd=args.zstd,
                timeout=args.timeout,
            )
            if eval_ex:
                eval_pooled, _eval_g, _eval_q = extract_pooled_from_hix2_serve(
                    args.url,
                    eval_ex,
                    expected_shape=(det_g, det_q),
                    bypass_layer=eff_bypass,
                    use_zstd=args.zstd,
                    timeout=args.timeout,
                )
            else:
                eval_pooled = []
            n_global, n_q = det_g, det_q
            if args.cache_features is not None:
                for pe in train_pooled:
                    pe.split = "train"
                for pe in eval_pooled:
                    pe.split = "eval"
                save_pooled_cache(
                    args.cache_features,
                    [*train_pooled, *eval_pooled],
                    n_global_layers=n_global,
                    n_q_heads=n_q,
                    base_model=args.base_model,
                )

            (
                tensors,
                eval_before,
                eval_after,
                calibrated,
                n_train_examples,
                n_cal_examples,
                n_eval_examples,
            ) = _run_pure_python_training(args, n_global, n_q, train_pooled, eval_pooled)

    mlp_in_dim = (4 * n_global * n_q) if args.mlp_hidden > 0 else 0
    eval_report: dict[str, Any] = {
        "mode": "dry-run" if args.dry_run else f"train:{args.backend}",
        "arch_source": arch_source,
        "loss_mode": args.loss_mode,
        "alpha": args.alpha,
        "train_examples": n_train_examples,
        "calibration_examples": n_cal_examples,
        "eval_examples": n_eval_examples,
        "per_head_calibrated": calibrated,
        "train_source": train_source,
        "eval_before": eval_before,
        "eval_after": eval_after,
    }
    if corpus_summary is not None:
        eval_report["corpus_v7"] = corpus_summary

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
            "arch_source": arch_source,
            "epochs": args.epochs,
            "loss_mode": args.loss_mode,
            "per_head_calibrated": calibrated,
        },
        version=args.version,
    )
    if args.save_eval_json is not None:
        args.save_eval_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_eval_json.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    print(f"[bundle] {bundle_dir}")
    print(f"[eval:before] {json.dumps(eval_before)}")
    print(f"[eval:after ] {json.dumps(eval_after)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
