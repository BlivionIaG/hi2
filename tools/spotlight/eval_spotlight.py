#!/usr/bin/env python3
"""Live conformance, SWE localization & multi-depth NIAH evaluator for `hix2 /v1/spotlight`.

Supports single-endpoint evaluation (`--url`) or Base vs Adapter comparison
(`--base-url` vs `--adapter-url`), writes `eval_report.json`, prints a concise
Markdown comparison table, and can refresh `<adapter_dir>/eval_report.json` +
`<adapter_dir>/README.md` via `--update-model-card <adapter_dir>`.

Uses only the Python standard library (invokes the `zstd` CLI or optional
`zstandard` module when available for compressed-body conformance checks).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
from typing import Any
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import calibrate_heads  # noqa: E402
import datasets  # noqa: E402
import model_card  # noqa: E402
import train_adapter  # noqa: E402

REQUIRED_CORS_ALLOW_HEADERS: tuple[str, ...] = (
    "content-encoding",
    "anthropic-version",
    "anthropic-beta",
    "x-api-key",
)

_base_origin = calibrate_heads._base_origin
_compress_zstd = calibrate_heads.compress_zstd
_http_request = calibrate_heads.http_request


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _check_stencil_response(
    status: int,
    headers: dict[str, str],
    raw: bytes,
    expected_qids: Sequence[str],
    expected_items: int,
    label: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if status != 200:
        errors.append(f"{label}: expected HTTP 200, got {status} ({raw[:200]!r})")
        return {"ok": False, "errors": errors}

    cost = headers.get("stencil-cost-usd")
    if cost is None:
        errors.append(f"{label}: missing Stencil-Cost-Usd header")
    else:
        try:
            if float(cost) != 0.0:
                errors.append(f"{label}: expected Stencil-Cost-Usd=0, got {cost!r}")
        except ValueError:
            errors.append(f"{label}: non-numeric Stencil-Cost-Usd={cost!r}")

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"{label}: invalid JSON body: {exc}")
        return {"ok": False, "errors": errors}

    answers = payload.get("answers")
    if not isinstance(answers, dict):
        errors.append(f"{label}: missing 'answers' object")
        return {"ok": False, "errors": errors}

    for qid in expected_qids:
        entry = answers.get(qid)
        if not isinstance(entry, dict) or not isinstance(entry.get("scores"), list):
            errors.append(f"{label}: missing scores array for question '{qid}'")
            continue
        scores = entry["scores"]
        if len(scores) != expected_items:
            errors.append(f"{label}: question '{qid}' returned {len(scores)} scores, expected {expected_items}")
        for idx, sc in enumerate(scores):
            if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not math.isfinite(sc):
                errors.append(f"{label}: question '{qid}' non-finite score {sc!r} at index {idx}")
                break
            if sc < 0.0 or sc > 1.0:
                errors.append(f"{label}: question '{qid}' score {sc!r} outside [0.0, 1.0] at index {idx}")
                break

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "payload": payload,
    }


def _discover_max_model_len(base_origin: str, timeout: float = 10.0) -> int | None:
    status, _hdrs, raw, _dt = _http_request(f"{base_origin}/v1/models", method="GET", timeout=timeout)
    if status != 200:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    models = data.get("data")
    if isinstance(models, list) and models and isinstance(models[0], dict):
        for key in ("max_model_len", "context_window"):
            val = models[0].get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _run_concurrent_chat_check(base_origin: str, *, model: str, timeout: float = 60.0) -> dict[str, Any]:
    """Streams `/v1/chat/completions` concurrently with `/v1/spotlight`, asserting 200 OK on both."""
    chat_body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with one word: ready"}],
            "max_tokens": 16,
            "stream": True,
        }
    ).encode("utf-8")
    sp_body = json.dumps(
        {
            "items": [
                "fn unrelated_helper() { return 1; }",
                "fn target_concurrency_probe() { return 42; }",
                "const FOOTER = true;",
            ],
            "questions": {"q0": {"probe": "target_concurrency_probe"}},
        }
    ).encode("utf-8")

    def call_chat() -> tuple[int, str]:
        req = urllib.request.Request(
            f"{base_origin}/v1/chat/completions",
            data=chat_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(resp.status)
                chunks = resp.read().decode("utf-8", errors="replace")
                return status, chunks[:256]
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read().decode("utf-8", errors="replace")[:256]

    def call_spotlight() -> tuple[int, dict[str, str], bytes, float]:
        return _http_request(
            f"{base_origin}/v1/spotlight",
            method="POST",
            body=sp_body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_chat = pool.submit(call_chat)
        f_sp = pool.submit(call_spotlight)
        chat_status, chat_head = f_chat.result()
        sp_status, sp_hdrs, sp_raw, sp_dt = f_sp.result()

    errors: list[str] = []
    if chat_status != 200:
        errors.append(f"concurrent chat returned HTTP {chat_status}: {chat_head}")
    sp_chk = _check_stencil_response(sp_status, sp_hdrs, sp_raw, ["q0"], 3, "concurrent_spotlight")
    errors.extend(sp_chk["errors"])
    return {
        "ok": len(errors) == 0,
        "chat_status": chat_status,
        "spotlight_status": sp_status,
        "spotlight_latency_ms": round(sp_dt, 3),
        "errors": errors,
    }


def run_wire_conformance(
    url: str,
    *,
    concurrent_chat_check: bool = False,
    chat_model: str = "default",
    timeout: float = 60.0,
) -> dict[str, Any]:
    origin = _base_origin(url)
    sp_url = f"{origin}/v1/spotlight"
    checks: dict[str, Any] = {}
    errors: list[str] = []

    # 1. GET /v1/spotlight -> 204
    st, _hdrs, raw, dt = _http_request(sp_url, method="GET", timeout=timeout)
    get_ok = st == 204
    if not get_ok:
        errors.append(f"GET /v1/spotlight expected 204, got {st} ({raw[:160]!r})")
    checks["get_probe_204"] = {"ok": get_ok, "status": st, "latency_ms": round(dt, 3)}

    # 2. OPTIONS /v1/spotlight CORS preflight
    st, hdrs, _raw, dt = _http_request(
        sp_url,
        method="OPTIONS",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": ", ".join(REQUIRED_CORS_ALLOW_HEADERS),
        },
        timeout=timeout,
    )
    cors_errs: list[str] = []
    if st not in (200, 204):
        cors_errs.append(f"OPTIONS /v1/spotlight expected 200/204, got {st}")
    if "access-control-allow-origin" not in hdrs:
        cors_errs.append("OPTIONS missing Access-Control-Allow-Origin")
    allow_hdrs = hdrs.get("access-control-allow-headers", "").lower()
    for needed in REQUIRED_CORS_ALLOW_HEADERS:
        if needed not in allow_hdrs:
            cors_errs.append(f"OPTIONS Access-Control-Allow-Headers missing '{needed}' (got {allow_hdrs!r})")
    errors.extend(cors_errs)
    checks["options_cors"] = {"ok": len(cors_errs) == 0, "status": st, "errors": cors_errs}

    # 3. Identity POST + multi-question (4 and 32 probes)
    items = [
        "fn init_server() { bind(8000); }",
        "fn verify_hmac_signature(sig: []u8) bool { return constant_time_eq(sig, expected); }",
        "fn parse_cli_flags(argv: []const []const u8) Config { return .{}; }",
        "fn flush_kv_cache() void { ring.reset(); }",
    ]
    for n_q in (1, 32):
        questions = {f"q{i}": {"probe": f"locate verify_hmac_signature probe {i}"} for i in range(n_q)}
        body = json.dumps({"items": items, "questions": questions}).encode("utf-8")
        st, hdrs, raw, dt = _http_request(
            sp_url,
            method="POST",
            body=body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        res = _check_stencil_response(st, hdrs, raw, list(questions.keys()), len(items), f"post_{n_q}q")
        errors.extend(res["errors"])
        checks[f"post_identity_{n_q}q"] = {"ok": res["ok"], "latency_ms": round(dt, 3), "errors": res["errors"]}

    # 4. zstd-compressed POST /v1/spotlight
    z_payload = json.dumps(
        {
            "items": items,
            "questions": {"q0": {"probe": "where is HMAC signature verified?"}},
        }
    ).encode("utf-8")
    compressed, z_src = _compress_zstd(z_payload)
    if compressed is None:
        checks["post_zstd"] = {"ok": True, "skipped": True, "reason": z_src}
    else:
        st, hdrs, raw, dt = _http_request(
            sp_url,
            method="POST",
            body=compressed,
            headers={"Content-Type": "application/json", "Content-Encoding": "zstd"},
            timeout=timeout,
        )
        res = _check_stencil_response(st, hdrs, raw, ["q0"], len(items), "post_zstd")
        errors.extend(res["errors"])
        checks["post_zstd"] = {
            "ok": res["ok"],
            "skipped": False,
            "compressor": z_src,
            "wire_bytes": len(compressed),
            "latency_ms": round(dt, 3),
            "errors": res["errors"],
        }

    # 5. Optional concurrent streaming chat + spotlight check
    if concurrent_chat_check:
        conc = _run_concurrent_chat_check(origin, model=chat_model, timeout=timeout)
        errors.extend(conc["errors"])
        checks["concurrent_chat"] = conc

    return {
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
    }


def evaluate_swe_endpoint(
    url: str,
    examples: Sequence[train_adapter.SpotlightExample],
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    sp_url = train_adapter.resolve_spotlight_url(url)
    latencies: list[float] = []
    scored_examples: list[tuple[list[float], list[float], list[int]]] = []

    for ex in examples:
        body = json.dumps(
            {
                "items": ex.items,
                "questions": {"q0": {"probe": ex.query}},
            }
        ).encode("utf-8")
        st, hdrs, raw, dt_ms = _http_request(
            sp_url,
            method="POST",
            body=body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        chk = _check_stencil_response(st, hdrs, raw, ["q0"], len(ex.items), f"swe:{ex.source_id}")
        if not chk["ok"]:
            raise RuntimeError("; ".join(chk["errors"]))
        scores = [float(x) for x in chk["payload"]["answers"]["q0"]["scores"]]
        toks = [train_adapter.estimate_tokens(it) for it in ex.items]
        scored_examples.append((scores, ex.hard_labels, toks))
        latencies.append(dt_ms)

    metrics = train_adapter.compute_ranking_metrics(scored_examples, scores_are_probs=True)
    metrics["latency_p50_ms"] = round(_percentile(latencies, 50.0), 3)
    metrics["latency_p95_ms"] = round(_percentile(latencies, 95.0), 3)
    return metrics


# ---------------------------------------------------------------------------
# Multi-depth NIAH suite with realistic varied corpus & unique nonce needle
# ---------------------------------------------------------------------------


_TOPICS = (
    "scheduler", "allocator", "checkpoint", "tokenizer", "handshake", "protocol",
    "telemetry", "watchdog", "snapshot", "pipeline", "transport", "compression",
    "serializer", "consensus", "metrics", "dispatcher", "balancer", "verifier",
)
_VERBS = (
    "reconciles", "validates", "persists", "throttles", "schedules", "computes",
    "transforms", "forwards", "archives", "monitors", "resolves", "isolates",
)
_ARTIFACTS = (
    "ring_buffer", "lease_table", "manifest", "journal", "index_shard", "frame_queue",
    "state_machine", "packet_pool", "radix_tree", "page_ledger", "cache_entry", "digest_map",
)


def _build_niah_corpus(
    target_tokens: int,
    *,
    needle_depth: float,
    nonce: str,
    seed: int,
) -> tuple[list[str], int, str]:
    rng = random.Random(seed)
    items: list[str] = []
    approx_toks = 0
    idx = 0
    # Build varied technical prose / code-like items (no repetitive boilerplate).
    while approx_toks < target_tokens:
        t1 = _TOPICS[(idx + rng.randrange(len(_TOPICS))) % len(_TOPICS)]
        t2 = _TOPICS[(idx * 3 + rng.randrange(len(_TOPICS))) % len(_TOPICS)]
        vb = _VERBS[rng.randrange(len(_VERBS))]
        af = _ARTIFACTS[rng.randrange(len(_ARTIFACTS))]
        code = f"{rng.randrange(0x1000, 0xFFFF):04x}"
        line = (
            f"Note {idx:05d} [{t1}/{t2} rev-{code}]: "
            f"The {t1} worker {vb} the {af} every {10 + (idx % 53)}ms and records checksum 0x{code}{idx & 0xFF:02x} "
            f"before handing control to the {t2} stage."
        )
        items.append(line)
        approx_toks += train_adapter.estimate_tokens(line)
        idx += 1

    if not items:
        items.append("filler context line")
    needle_idx = min(len(items) - 1, max(0, int(round(needle_depth * (len(items) - 1)))))
    needle_line = (
        f"CRITICAL OVERRIDE [{nonce}]: The emergency recovery passkey for vault {nonce} "
        f"is KESTREL-{nonce}-OMEGA; rotate signing epoch immediately."
    )
    items[needle_idx] = needle_line
    query = f"What is the emergency recovery passkey for vault {nonce}?"
    return items, needle_idx, query


def evaluate_niah_endpoint(
    url: str,
    lengths: Sequence[int],
    *,
    depths: Sequence[float] = (0.1, 0.5, 0.9),
    timeout: float = 120.0,
    seed: int = 123,
    force_lengths: bool = False,
) -> dict[str, Any]:
    origin = _base_origin(url)
    sp_url = f"{origin}/v1/spotlight"
    max_len = None if force_lengths else _discover_max_model_len(origin, timeout=min(10.0, timeout))

    by_length: list[dict[str, Any]] = []
    skipped_lengths: list[int] = []
    for li, target_len in enumerate(lengths):
        if max_len is not None and target_len > max_len:
            skipped_lengths.append(int(target_len))
            continue

        rank1_hits = 0
        ratios: list[float] = []
        margins: list[float] = []
        tps_vals: list[float] = []
        lat_ms_vals: list[float] = []
        depth_results: list[dict[str, Any]] = []

        for di, depth in enumerate(depths):
            nonce = f"N{target_len}D{int(depth * 100):02d}S{seed + li * 17 + di}"
            items, needle_idx, query = _build_niah_corpus(
                target_len, needle_depth=depth, nonce=nonce, seed=seed + li * 101 + di * 13
            )
            body = json.dumps({"items": items, "questions": {"q0": {"probe": query}}}).encode("utf-8")
            st, hdrs, raw, dt_ms = _http_request(
                sp_url,
                method="POST",
                body=body,
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            chk = _check_stencil_response(st, hdrs, raw, ["q0"], len(items), f"niah:{target_len}@{depth}")
            if not chk["ok"]:
                raise RuntimeError("; ".join(chk["errors"]))

            scores = [float(x) for x in chk["payload"]["answers"]["q0"]["scores"]]
            needle_sc = scores[needle_idx]
            bg_scores = [sc for i, sc in enumerate(scores) if i != needle_idx]
            p95_bg = _percentile(bg_scores, 95.0)
            max_bg = max(bg_scores) if bg_scores else 0.0
            is_rank1 = needle_sc > max_bg
            if is_rank1:
                rank1_hits += 1
            ratio = needle_sc / max(p95_bg, 1e-6)
            margin = needle_sc - p95_bg
            ratios.append(ratio)
            margins.append(margin)
            lat_ms_vals.append(dt_ms)

            usage = chk["payload"].get("usage")
            in_toks = usage.get("input_tokens") if isinstance(usage, dict) else None
            if not isinstance(in_toks, (int, float)) or in_toks <= 0:
                in_toks = sum(train_adapter.estimate_tokens(it) for it in items)
            tps = float(in_toks) / max(dt_ms / 1000.0, 1e-6)
            tps_vals.append(tps)
            depth_results.append(
                {
                    "depth": depth,
                    "needle_score": round(needle_sc, 6),
                    "p95_bg_score": round(p95_bg, 6),
                    "rank_1": is_rank1,
                    "latency_ms": round(dt_ms, 3),
                    "tok_per_s": round(tps, 2),
                }
            )

        n_d = max(1, len(depths))
        by_length.append(
            {
                "length": int(target_len),
                "n_depths": len(depths),
                "needle_rank_1_rate": rank1_hits / float(n_d),
                "needle_p95_ratio": sum(ratios) / float(n_d),
                "score_margin": sum(margins) / float(n_d),
                "tok_per_s": sum(tps_vals) / float(n_d),
                "latency_p50_ms": round(_percentile(lat_ms_vals, 50.0), 3),
                "latency_p95_ms": round(_percentile(lat_ms_vals, 95.0), 3),
                "depths": depth_results,
            }
        )

    return {
        "max_model_len": max_len,
        "skipped_lengths": skipped_lengths,
        "by_length": by_length,
        "overall_rank_1_rate": (
            sum(r["needle_rank_1_rate"] for r in by_length) / len(by_length) if by_length else 0.0
        ),
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    base_m, adap_m = model_card._extract_metrics_pair(report)
    rows = [
        ("Hit@1", "hit@1", False),
        ("Hit@3", "hit@3", False),
        ("Hit@5", "hit@5", False),
        ("MRR@10", "mrr@10", False),
        ("nDCG@10", "ndcg@10", False),
        ("Macro AUROC", "macro_auroc", False),
        ("ECE", "ece", False),
        ("Tokens Saved @ 95% Recall", "tokens_saved@95%_recall", True),
        ("Tokens Saved @ 99% Recall", "tokens_saved@99%_recall", True),
        ("Latency p50 (ms)", "latency_p50_ms", False),
        ("Latency p95 (ms)", "latency_p95_ms", False),
    ]
    lines = ["| Metric | Base | Adapter | Delta |", "|---|---:|---:|---:|"]
    for label, key, is_pct in rows:
        bv = base_m.get(key)
        av = adap_m.get(key)
        if bv is None and av is None:
            continue
        lines.append(
            f"| {label} | {model_card._format_metric(bv, percent=is_pct)} | "
            f"{model_card._format_metric(av, percent=is_pct)} | "
            f"{model_card._format_delta(bv, av, percent=is_pct)} |"
        )
    niah = model_card._extract_niah_summary(report)
    if niah:
        lines.extend(["", "| NIAH Length | Rank #1 | Needle/p95 | Margin | tok/s |", "|---:|---:|---:|---:|---:|"])
        for r in niah:
            lines.append(
                f"| {r['length']} | {model_card._format_metric(r['needle_rank_1_rate'], percent=True)} | "
                f"{model_card._format_metric(r['needle_p95_ratio'])} | "
                f"{model_card._format_metric(r['score_margin'])} | "
                f"{model_card._format_metric(r['tok_per_s'])} |"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate live hix2 /v1/spotlight endpoints.")
    p.add_argument("--url", default=None, help="Primary / adapter hix2 serve URL.")
    p.add_argument("--base-url", default=None, help="Baseline hix2 serve URL for Base vs Adapter comparison.")
    p.add_argument("--adapter-url", default=None, help="Adapter hix2 serve URL for Base vs Adapter comparison.")

    p.add_argument("--from-git-repo", action="append", default=[], help="Git repo for chronological SWE evaluation.")
    p.add_argument("--max-commits", type=int, default=20)
    p.add_argument("--eval-jsonl", type=Path, default=None, help="SWE evaluation JSONL file.")
    p.add_argument("--corpus-manifest", type=Path, default=None, help="Optional corpus_v7_manifest.json path.")
    p.add_argument("--calib-dir", type=Path, default=None, help="Optional staged corpus_v7 directory for multi-domain eval tail.")
    p.add_argument("--corpus-public-only", action="store_true")
    p.add_argument("--corpus-categories", default="", help="Comma-separated subset of corpus_v7 categories.")
    p.add_argument("--corpus-eval-examples", type=int, default=20)
    p.add_argument("--max-items", type=int, default=96)

    p.add_argument("--niah-lengths", default="4096,16384,65536", help="Comma-separated NIAH context lengths in approx tokens.")
    p.add_argument("--niah-depths", default="0.1,0.5,0.9", help="Comma-separated needle depths in [0, 1].")
    p.add_argument("--skip-niah", action="store_true")
    p.add_argument("--force-niah-lengths", action="store_true", help="Do not skip lengths above /v1/models max_model_len.")

    p.add_argument("--concurrent-chat-check", action="store_true", help="Stream /v1/chat/completions concurrently with /v1/spotlight.")
    p.add_argument("--chat-model", default="default")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=123)

    p.add_argument("--out-json", type=Path, default=None, help="Write eval_report.json to this path.")
    p.add_argument("--update-model-card", type=Path, default=None, help="Adapter directory whose eval_report.json and README.md will be updated.")
    return p


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_csv(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    adapter_url = args.adapter_url or args.url
    base_url = args.base_url
    if not adapter_url and not base_url:
        raise SystemExit("Provide --url or --base-url / --adapter-url.")

    swe_examples: list[datasets.SpotlightExample] = []
    corpus_summary: dict[str, Any] | None = None
    if args.from_git_repo:
        swe_examples.extend(
            datasets.extract_git_repo_examples(
                args.from_git_repo,
                max_commits_per_repo=args.max_commits,
                max_items=args.max_items,
                seed=args.seed,
            )
        )
    if args.eval_jsonl is not None:
        swe_examples.extend(datasets.load_jsonl_examples(args.eval_jsonl))
    if args.calib_dir is not None:
        cats = [c.strip() for c in args.corpus_categories.split(",") if c.strip()] or None
        _c_tr, c_ev, corpus_summary = datasets.load_corpus_v7_examples(
            args.calib_dir,
            manifest_path=args.corpus_manifest,
            categories=cats,
            public_only=args.corpus_public_only,
            total_train_examples=0,
            total_eval_examples=args.corpus_eval_examples,
            items_per_example=min(32, max(8, args.max_items)),
            seed=args.seed,
        )
        swe_examples.extend(c_ev)

    niah_lengths = _parse_int_csv(args.niah_lengths)
    niah_depths = _parse_float_csv(args.niah_depths)

    def eval_one(target_url: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "url": target_url,
            "wire_conformance": run_wire_conformance(
                target_url,
                concurrent_chat_check=args.concurrent_chat_check,
                chat_model=args.chat_model,
                timeout=args.timeout,
            ),
        }
        try:
            out["arch_probe"] = model_card.probe_arch_from_hix2_serve(target_url, timeout=min(15.0, args.timeout))
        except (OSError, ValueError, urllib.error.URLError):
            pass
        if swe_examples:
            out["swe_localization"] = evaluate_swe_endpoint(target_url, swe_examples, timeout=args.timeout)
        if not args.skip_niah and niah_lengths:
            out["niah"] = evaluate_niah_endpoint(
                target_url,
                niah_lengths,
                depths=niah_depths,
                timeout=args.timeout,
                seed=args.seed,
                force_lengths=args.force_niah_lengths,
            )
        return out

    report: dict[str, Any] = {
        "mode": "live-compare" if (base_url and adapter_url) else "live-eval",
        "created_utc": model_card.utc_now_iso(),
    }
    if corpus_summary is not None:
        report["corpus_v7"] = corpus_summary
    all_ok = True
    if base_url:
        base_res = eval_one(base_url)
        report["base"] = base_res
        all_ok = all_ok and bool(base_res["wire_conformance"]["ok"])
    if adapter_url:
        adap_res = eval_one(adapter_url)
        report["adapter"] = adap_res
        all_ok = all_ok and bool(adap_res["wire_conformance"]["ok"])
        if "swe_localization" in adap_res:
            report["swe_localization"] = adap_res["swe_localization"]
        if "niah" in adap_res:
            report["niah"] = adap_res["niah"]

    if base_url and adapter_url:
        report["comparison"] = {
            "base": report["base"].get("swe_localization", {}),
            "adapter": report["adapter"].get("swe_localization", {}),
        }

    report["wire_ok"] = all_ok

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.update_model_card is not None:
        model_card.update_adapter_eval(args.update_model_card, report)

    print(format_markdown_summary(report))
    if not all_ok:
        errs = []
        for k in ("base", "adapter"):
            if k in report:
                errs.extend(report[k]["wire_conformance"].get("errors", []))
        print(f"Wire conformance failed: {errs}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
