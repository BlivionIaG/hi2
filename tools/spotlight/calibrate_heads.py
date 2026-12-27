#!/usr/bin/env python3
"""Offline retrieval-head calibration, Platt temperature/bias fitting & HF bundle export.

Consolidates `hix2/tools/calibrate_spotlight_heads.py` into `hi2/tools/spotlight/`
with zero third-party Python dependencies and adds:
  - Auto-discovered sidecar bypass (`bypass_layer`) so re-calibrating an endpoint
    that already has a sidecar loaded collects uncorrupted unit-temperature scores
  - Multi-depth NIAH probes built from synthetic code OR real `corpus_v7` domains
  - Pure-Python temperature/bias fitting (`head_temps`, `logit_scale`, `logit_bias`)
    minimizing BCE/NLL on calibration probes (with before/after ECE & BCE reporting)
  - Optional `--zstd` transport (CLI or `zstandard`) + Stencil wire roundtrip check
  - Direct HF-ready adapter bundle export (`--export-bundle` -> `adapters/<slug>/`)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import datasets  # noqa: E402
import model_card  # noqa: E402


@dataclass
class ProbeCase:
    probe_id: str
    needle_line: int  # 1-based
    lines: list[str]
    query: str
    needle_key: str
    needle_val: str
    domain: str = "code"


def _base_origin(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith("/v1/spotlight"):
        return clean[: -len("/v1/spotlight")]
    return clean


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _bce_loss(logit: float, target: float) -> float:
    if logit >= 0.0:
        return logit - logit * target + math.log1p(math.exp(-min(logit, 60.0)))
    return -logit * target + math.log1p(math.exp(max(logit, -60.0)))


def _ece_binary(probs: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> float:
    if not probs:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        pc = min(1.0, max(0.0, float(p)))
        bi = min(n_bins - 1, int(pc * n_bins))
        bins[bi].append((pc, 1.0 if y >= 0.5 else 0.0))
    total = float(len(probs))
    out = 0.0
    for b in bins:
        if b:
            mp = sum(x[0] for x in b) / len(b)
            my = sum(x[1] for x in b) / len(b)
            out += (len(b) / total) * abs(mp - my)
    return out


# ---------------------------------------------------------------------------
# Shared HTTP / zstd helpers (reused by `eval_spotlight.py` & `train_adapter.py`)
# ---------------------------------------------------------------------------


def compress_zstd(data: bytes) -> tuple[bytes | None, str]:
    try:
        import zstandard  # type: ignore  # noqa: PLC0415

        return zstandard.ZstdCompressor().compress(data), "zstandard"
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run([zstd_bin, "-q", "-c"], input=data, capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout, zstd_bin
    return None, "zstd unavailable"


def http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], bytes, float]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, raw, dt_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), hdrs, raw, dt_ms


def post_spotlight(
    url: str,
    payload: dict[str, Any],
    *,
    use_zstd: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if use_zstd:
        compressed, src = compress_zstd(raw)
        if compressed is None:
            raise RuntimeError(f"--zstd requested but compression failed: {src}")
        raw = compressed
        headers["Content-Encoding"] = "zstd"

    st, _hdrs, resp_raw, _dt = http_request(
        f"{_base_origin(url)}/v1/spotlight",
        method="POST",
        body=raw,
        headers=headers,
        timeout=timeout,
    )
    if st != 200:
        err_body = resp_raw.decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"POST /v1/spotlight failed ({st}): {err_body}")
    return json.loads(resp_raw.decode("utf-8"))


def probe_access(url: str, *, timeout: float = 10.0) -> int:
    st, _hdrs, _raw, _dt = http_request(f"{_base_origin(url)}/v1/spotlight", method="GET", timeout=timeout)
    return st


def discover_attention_layer(url: str, *, use_zstd: bool = False, timeout: float = 60.0) -> int:
    """Probes `POST /v1/spotlight` once to find a valid global-attention layer for sidecar bypass."""
    probe = post_spotlight(
        url,
        {
            "query": "q",
            "lines": ["a"],
            "per_head": True,
            "aggregation": "sum",
            "top_k": 0,
            "threshold": 0.0,
            "return_lines": False,
        },
        use_zstd=use_zstd,
        timeout=timeout,
    )
    head_scores = probe.get("head_scores")
    if not isinstance(head_scores, list) or not head_scores:
        raise RuntimeError("Server probe missing 'head_scores'; verify engine supports per_head=true.")
    return min(int(h["layer"]) for h in head_scores)


# ---------------------------------------------------------------------------
# Probe builders (code haystack or multi-domain `corpus_v7` haystack)
# ---------------------------------------------------------------------------


def build_probe_cases(
    num_lines: int,
    depths: Sequence[float],
    seed: int,
    *,
    domain_lines: Sequence[tuple[str, str]] | None = None,
) -> list[ProbeCase]:
    """Builds multi-depth needle-in-a-haystack calibration probes.

    When `domain_lines` (`[(domain, text), ...]`) is supplied (e.g. from `corpus_v7`),
    uses those real multi-domain lines as background context.
    """
    if num_lines < 2:
        raise ValueError(f"--lines must be >= 2 for needle/background calibration, got {num_lines}")
    tokens_a = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel")
    tokens_b = ("scheduler", "allocator", "kv_pager", "radix", "megakernel", "tokenizer", "attention", "dispatch")
    rng = random.Random(seed)
    cases: list[ProbeCase] = []
    for idx, depth in enumerate(depths):
        needle_idx0 = max(1, min(num_lines - 2, int(round(depth * (num_lines - 1))))) if num_lines > 2 else 0
        needle_key = f"CALIB_KEY_{seed}_{idx:02d}"
        needle_val = f"TOKEN_{seed}_{idx:02d}_{(seed * 31 + idx * 97) % 10000:04d}"
        domain_tag = "code"
        lines: list[str] = []
        if domain_lines:
            domain_tag = domain_lines[idx % len(domain_lines)][0]
        for li in range(num_lines):
            if li == needle_idx0:
                lines.append(f'const {needle_key} = "{needle_val}"; // anchor target config')
            elif domain_lines:
                d_name, d_text = domain_lines[rng.randrange(len(domain_lines))]
                lines.append(f"[{d_name}] {d_text[:200]}")
            else:
                ta = tokens_a[(li + idx + seed) % len(tokens_a)]
                tb = tokens_b[(li * 3 + idx + seed) % len(tokens_b)]
                lines.append(f"fn {ta}_{tb}_{li:05d}(arg_{li}: u32) u32 {{ return arg_{li} +% {li % 97}; }}")
        cases.append(
            ProbeCase(
                probe_id=f"d{int(depth * 100):02d}",
                needle_line=needle_idx0 + 1,
                lines=lines,
                query=f"What string literal value is assigned to {needle_key}?",
                needle_key=needle_key,
                needle_val=needle_val,
                domain=domain_tag,
            )
        )
    return cases


def _load_corpus_v7_background(
    calib_dir: Path,
    manifest_path: Path | None,
    *,
    public_only: bool,
    categories: Sequence[str] | None,
    seed: int,
) -> list[tuple[str, str]]:
    tr, _ev, _summary = datasets.load_corpus_v7_examples(
        calib_dir,
        manifest_path=manifest_path,
        categories=categories,
        public_only=public_only,
        total_train_examples=24,
        total_eval_examples=0,
        items_per_example=16,
        seed=seed,
    )
    out: list[tuple[str, str]] = []
    for ex in tr:
        dom = str(ex.meta.get("domain", "corpus"))
        for it in ex.items:
            out.append((dom, it))
    return out


# ---------------------------------------------------------------------------
# Pure-Python Platt (scale, bias) & per-head temperature fitting
# ---------------------------------------------------------------------------


def fit_temperature_and_bias(
    raw_scores_and_labels: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    steps: int = 200,
    lr: float = 0.25,
    init_scale: float = 4.0,
    init_bias: float = -2.0,
) -> dict[str, float]:
    """Fits `(logit_scale, logit_bias)` via pure-Python Adam minimizing class-weighted BCE."""
    samples: list[tuple[float, float]] = []
    n_pos = 0.0
    n_neg = 0.0
    for scores, labels in raw_scores_and_labels:
        for sc, y in zip(scores, labels):
            fv = float(sc)
            yv = 1.0 if y >= 0.5 else 0.0
            if math.isfinite(fv):
                samples.append((fv, yv))
                if yv >= 0.5:
                    n_pos += 1.0
                else:
                    n_neg += 1.0
    if not samples or n_pos == 0.0 or n_neg == 0.0:
        return {
            "logit_scale": 1.0,
            "logit_bias": 0.0,
            "bce_before": 0.0,
            "bce_after": 0.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
        }

    # Uncalibrated metrics assume raw score maps via sigmoid(score).
    bce_before = sum(_bce_loss(s, y) for s, y in samples) / len(samples)
    ece_before = _ece_binary([_sigmoid(s) for s, _ in samples], [y for _, y in samples])

    pos_w = min(20.0, max(1.0, n_neg / n_pos))
    scale = float(init_scale)
    bias = float(init_bias)
    m_s = v_s = m_b = v_b = 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / float(len(samples))

    for t in range(1, max(1, steps) + 1):
        gs = 0.0
        gb = 0.0
        for s, y in samples:
            p = _sigmoid(scale * s + bias)
            w = pos_w if y >= 0.5 else 1.0
            g = w * (p - y) * inv_n
            gs += g * s
            gb += g
        m_s = b1 * m_s + (1.0 - b1) * gs
        v_s = b2 * v_s + (1.0 - b2) * (gs * gs)
        m_b = b1 * m_b + (1.0 - b1) * gb
        v_b = b2 * v_b + (1.0 - b2) * (gb * gb)
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t
        step_lr = lr * math.sqrt(bc2) / bc1
        scale = max(0.05, scale - step_lr * (m_s / (math.sqrt(v_s) + eps)))
        bias = bias - step_lr * (m_b / (math.sqrt(v_b) + eps))

    bce_after = sum(_bce_loss(scale * s + bias, y) for s, y in samples) / len(samples)
    ece_after = _ece_binary([_sigmoid(scale * s + bias) for s, _ in samples], [y for _, y in samples])
    return {
        "logit_scale": round(scale, 6),
        "logit_bias": round(bias, 6),
        "bce_before": round(bce_before, 6),
        "bce_after": round(bce_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
    }


def fit_per_head_temps(
    head_contrasts: Sequence[float],
    *,
    min_temp: float = 0.25,
    max_temp: float = 4.0,
) -> list[float]:
    """Maps per-head mean needle-to-background contrasts to smooth inverse-sharpness temperatures."""
    if not head_contrasts:
        return []
    pos = [max(0.0, float(c)) for c in head_contrasts]
    med = sorted(pos)[len(pos) // 2] if pos else 1.0
    ref = max(med, 1.0)
    temps: list[float] = []
    for c in pos:
        # Higher-contrast heads sharpen slightly (temp < 1); noisy heads soften (temp > 1).
        ratio = ref / max(c, 0.25)
        t = max(min_temp, min(max_temp, math.sqrt(ratio)))
        temps.append(round(t, 6))
    return temps


# ---------------------------------------------------------------------------
# Head ranking calibration + Stencil verification + bundle export
# ---------------------------------------------------------------------------


def calibrate_heads(
    url: str,
    model: str,
    cases: Sequence[ProbeCase],
    top_k_heads: int,
    *,
    use_zstd: bool = False,
    bypass_layer: int | None = None,
    fit_temps: bool = True,
    timeout: float = 120.0,
) -> dict[str, Any]:
    eff_bypass = bypass_layer if bypass_layer is not None else discover_attention_layer(url, use_zstd=use_zstd, timeout=timeout)

    mrr_sum: dict[tuple[int, int], float] = defaultdict(float)
    top1_hits: dict[tuple[int, int], int] = defaultdict(int)
    top5_hits: dict[tuple[int, int], int] = defaultdict(int)
    contrast_sum: dict[tuple[int, int], float] = defaultdict(float)
    # Collect per-case head score maps to fit calibrated (logit_scale, logit_bias).
    per_case_scores: list[dict[tuple[int, int], list[float]]] = []
    per_case_labels: list[list[float]] = []

    for case in cases:
        resp = post_spotlight(
            url,
            {
                "model": model,
                "query": case.query,
                "lines": case.lines,
                "top_k": 0,
                "per_head": True,
                "aggregation": "sum",
                "heads": [{"layer": int(eff_bypass), "head": 0, "weight": 1.0}],
            },
            use_zstd=use_zstd,
            timeout=timeout,
        )
        head_entries = resp.get("head_scores", [])
        if not head_entries:
            raise RuntimeError("Server response did not include 'head_scores'; verify engine supports per_head=true.")

        n_lines = len(case.lines)
        score_map: dict[tuple[int, int], list[float]] = {}
        labels = [1.0 if (i + 1) == case.needle_line else 0.0 for i in range(n_lines)]
        per_case_labels.append(labels)

        for he in head_entries:
            key = (int(he["layer"]), int(he["head"]))
            results = he.get("results", [])
            line_vals = [0.0] * n_lines
            rank = None
            needle_score = 0.0
            bg_sum = 0.0
            bg_cnt = 0
            for r_idx, item in enumerate(results, start=1):
                ln = int(item["line"])
                sc = float(item["score"])
                if not math.isfinite(sc):
                    sc = 0.0
                if 1 <= ln <= n_lines:
                    line_vals[ln - 1] = sc
                if ln == case.needle_line:
                    rank = r_idx
                    needle_score = sc
                else:
                    bg_sum += sc
                    bg_cnt += 1
            score_map[key] = line_vals
            if rank is not None and rank > 0:
                mrr_sum[key] += 1.0 / rank
                if rank == 1:
                    top1_hits[key] += 1
                if rank <= 5:
                    top5_hits[key] += 1
            bg_mean = (bg_sum / bg_cnt) if bg_cnt > 0 else 1e-9
            contrast_sum[key] += needle_score / max(bg_mean, 1e-9)
        per_case_scores.append(score_map)

    n_cases = max(len(cases), 1)
    ranked_heads: list[dict[str, Any]] = []
    for key in sorted(mrr_sum.keys()):
        mrr = mrr_sum[key] / n_cases
        mean_contrast = contrast_sum[key] / n_cases
        combined = mrr * math.log1p(max(0.0, mean_contrast))
        ranked_heads.append(
            {
                "layer": key[0],
                "head": key[1],
                "combined_score": round(combined, 6),
                "mrr": round(mrr, 6),
                "top1_rate": round(top1_hits[key] / n_cases, 4),
                "top5_rate": round(top5_hits[key] / n_cases, 4),
                "mean_contrast": round(mean_contrast, 4),
            }
        )

    ranked_heads.sort(key=lambda x: (-x["combined_score"], -x["mrr"], x["layer"], x["head"]))
    selected = ranked_heads[:top_k_heads]
    max_comb = max((h["combined_score"] for h in selected), default=1.0) or 1.0
    heads_cfg = [
        {
            "layer": h["layer"],
            "head": h["head"],
            "weight": round(max(0.05, h["combined_score"] / max_comb), 6),
        }
        for h in selected
    ]

    all_layers = sorted({h["layer"] for h in ranked_heads})
    all_heads = sorted({h["head"] for h in ranked_heads})
    weight_lookup = {(h["layer"], h["head"]): h["weight"] for h in heads_cfg}
    w_sum = sum(weight_lookup.values()) or 1.0
    norm_weights = {k: v / w_sum for k, v in weight_lookup.items()}

    # Build weighted aggregate calibration scores for Platt (scale, bias) fitting.
    agg_pairs: list[tuple[list[float], list[float]]] = []
    for smap, labels in zip(per_case_scores, per_case_labels):
        n_lines = len(labels)
        agg = [0.0] * n_lines
        for k, w in norm_weights.items():
            vals = smap.get(k)
            if vals:
                for i in range(n_lines):
                    agg[i] += w * vals[i]
        agg_pairs.append((agg, labels))

    temp_fit = fit_temperature_and_bias(agg_pairs)
    contrast_by_key = {(h["layer"], h["head"]): h["mean_contrast"] for h in ranked_heads}
    head_temps_grid: list[list[float]] = []
    if fit_temps and all_layers and all_heads:
        flat_contrasts = [contrast_by_key.get((ly, hd), 1.0) for ly in all_layers for hd in all_heads]
        flat_temps = fit_per_head_temps(flat_contrasts)
        nh = len(all_heads)
        head_temps_grid = [flat_temps[gi * nh : (gi + 1) * nh] for gi in range(len(all_layers))]
    else:
        head_temps_grid = [[1.0] * len(all_heads) for _ in all_layers]

    return {
        "model": model,
        "num_probes": len(cases),
        "num_lines": len(cases[0].lines) if cases else 0,
        "n_global_layers": len(all_layers),
        "n_q_heads": len(all_heads),
        "global_layers": all_layers,
        "bypass_layer": eff_bypass,
        "heads": heads_cfg,
        "diagnostics": ranked_heads,
        "temperature_fit": temp_fit,
        "head_temps": head_temps_grid,
    }


def verify_stencil_roundtrip(
    url: str,
    model: str,
    cases: Sequence[ProbeCase],
    heads: Sequence[dict[str, Any]],
    *,
    use_zstd: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    if not cases:
        return {"verified": False}
    ref = cases[0]
    questions = {ref.probe_id: {"probe": ref.query}}
    if len(cases) > 1:
        questions[cases[-1].probe_id] = {"probe": f"Locate line mentioning {ref.needle_key}"}
    resp = post_spotlight(
        url,
        {
            "model": model,
            "state": {
                "task": "Verify calibrated retrieval heads via Stencil spotlight wire API",
                "commands": ["calibrate_heads.py"],
                "said": "checking needle retrieval accuracy",
                "intent": "score relevant lines",
            },
            "source": "calibration_probe.zig",
            "items": ref.lines,
            "questions": questions,
            "thinking": "high",
            "heads": list(heads),
        },
        use_zstd=use_zstd,
        timeout=timeout,
    )
    scores = resp["answers"][ref.probe_id]["scores"]
    top_idx = max(range(len(scores)), key=lambda i: scores[i])
    return {
        "verified": (top_idx + 1 == ref.needle_line),
        "expected_line": ref.needle_line,
        "top_predicted_line": top_idx + 1,
        "top_score": scores[top_idx],
        "input_tokens": resp.get("usage", {}).get("input_tokens", 0),
    }


def export_calibrated_bundle(
    calibration: dict[str, Any],
    *,
    out_root: str | Path = "adapters",
    base_model: str,
    adapter_slug: str | None = None,
    version: str = "v1",
    license_id: str = "apache-2.0",
    train_source: str = "per-head-calibration",
) -> Path:
    """Exports a calibrated head ranking + fitted (temps, scale, bias) as an HF-ready bundle."""
    global_layers: list[int] = list(calibration["global_layers"])
    n_global = int(calibration["n_global_layers"])
    n_q = int(calibration["n_q_heads"])
    layer_to_gi = {ly: gi for gi, ly in enumerate(global_layers)}

    hw = [[0.0] * n_q for _ in range(n_global)]
    heads_cfg = calibration.get("heads") or []
    w_sum = sum(float(h.get("weight", 0.0)) for h in heads_cfg) or 1.0
    for h in heads_cfg:
        gi = layer_to_gi.get(int(h["layer"]))
        hi = int(h["head"])
        if gi is not None and 0 <= hi < n_q:
            hw[gi][hi] = float(h["weight"]) / w_sum

    ht = calibration.get("head_temps") or [[1.0] * n_q for _ in range(n_global)]
    fit = calibration.get("temperature_fit") or {}
    tensors = {
        "head_weights": hw,
        "head_temps": ht,
        "logit_scale": [float(fit.get("logit_scale", 1.0))],
        "logit_bias": [float(fit.get("logit_bias", 0.0))],
    }
    eval_report = {
        "mode": "per-head-calibration",
        "calibration": {k: v for k, v in calibration.items() if k != "head_temps"},
    }
    return model_card.write_adapter_bundle(
        out_root=out_root,
        adapter_slug=adapter_slug,
        base_model=base_model,
        n_global_layers=n_global,
        n_q_heads=n_q,
        tensors=tensors,
        feature_mode="linear_sum",
        mlp_hidden=0,
        mlp_in_dim=0,
        train_source=train_source,
        license_id=license_id,
        global_layers=global_layers,
        eval_report=eval_report,
        extra_config={
            "per_head_calibrated": True,
            "calibration_probes": int(calibration.get("num_probes", 0)),
            "logit_scale": float(fit.get("logit_scale", 1.0)),
            "logit_bias": float(fit.get("logit_bias", 0.0)),
        },
        version=version,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate Spotlight retrieval heads & fit temperatures/bias.")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of running hix2 server")
    p.add_argument("--model", default="qwen4", help="Model name reported/served by hix2")
    p.add_argument("--lines", type=int, default=120, help="Lines per calibration haystack probe")
    p.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9", help="Comma-separated needle depth fractions")
    p.add_argument("--top-k-heads", type=int, default=8, help="Number of top retrieval heads to export")
    p.add_argument("--bypass-layer", type=int, default=None, help="Global layer index for sidecar bypass (auto-discovered if omitted)")
    p.add_argument("--no-fit-temps", action="store_true", help="Keep unit head_temps=1.0 instead of contrast-based fitting")
    p.add_argument("--seed", type=int, default=42, help="Deterministic probe seed")
    p.add_argument("--zstd", action="store_true", help="Compress requests with zstd")
    p.add_argument("--verify-stencil", action="store_true", help="Verify calibrated heads via Stencil POST /v1/spotlight")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--corpus-manifest", type=Path, default=None, help="Optional corpus_v7_manifest.json path")
    p.add_argument("--calib-dir", type=Path, default=None, help="Optional staged corpus_v7 directory for real multi-domain haystacks")
    p.add_argument("--corpus-public-only", action="store_true")
    p.add_argument("--corpus-categories", default="", help="Comma-separated subset of corpus_v7 categories")
    p.add_argument("--out", default="spotlight_heads.json", help="Output JSON path for calibrated heads")
    p.add_argument("--export-bundle", action="store_true", help="Also write an HF-ready adapter bundle under --out-root")
    p.add_argument("--out-root", type=Path, default=Path("adapters"))
    p.add_argument("--adapter-name", default=None)
    p.add_argument("--version", default="v1")
    p.add_argument("--license", dest="license_id", default="apache-2.0")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]
    domain_lines = None
    if args.calib_dir is not None:
        cats = [c.strip() for c in args.corpus_categories.split(",") if c.strip()] or None
        domain_lines = _load_corpus_v7_background(
            args.calib_dir,
            args.corpus_manifest,
            public_only=args.corpus_public_only,
            categories=cats,
            seed=args.seed,
        )
    cases = build_probe_cases(args.lines, depths, args.seed, domain_lines=domain_lines)

    status = probe_access(args.url, timeout=min(10.0, args.timeout))
    if status not in (200, 204):
        print(f"Unexpected GET /v1/spotlight status: {status}", file=sys.stderr)
        return 1

    calibration = calibrate_heads(
        args.url,
        args.model,
        cases,
        args.top_k_heads,
        use_zstd=args.zstd,
        bypass_layer=args.bypass_layer,
        fit_temps=not args.no_fit_temps,
        timeout=args.timeout,
    )
    if args.verify_stencil:
        calibration["stencil_verification"] = verify_stencil_roundtrip(
            args.url,
            args.model,
            cases,
            calibration["heads"],
            use_zstd=args.zstd,
            timeout=args.timeout,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")

    print(f"Calibrated {len(calibration['heads'])} retrieval heads across {len(cases)} probes -> {out_path}")
    for h in calibration["diagnostics"][: args.top_k_heads]:
        print(
            f"  L{h['layer']:02d}.H{h['head']:02d}: mrr={h['mrr']:.4f} "
            f"top1={h['top1_rate']:.2f} contrast={h['mean_contrast']:.2f}"
        )
    fit = calibration["temperature_fit"]
    print(
        f"Fitted scale={fit['logit_scale']:.4f} bias={fit['logit_bias']:.4f} "
        f"ece={fit['ece_before']:.4f}->{fit['ece_after']:.4f}"
    )

    if args.export_bundle:
        bundle = export_calibrated_bundle(
            calibration,
            out_root=args.out_root,
            base_model=args.model,
            adapter_slug=args.adapter_name,
            version=args.version,
            license_id=args.license_id,
            train_source="corpus_v7-calibration" if domain_lines else "niah-calibration",
        )
        print(f"[bundle] {bundle}")

    if args.verify_stencil and not calibration["stencil_verification"]["verified"]:
        print(
            f"Stencil verification FAILED: expected line {calibration['stencil_verification']['expected_line']}, "
            f"got {calibration['stencil_verification']['top_predicted_line']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
