#!/usr/bin/env python3
"""Pure-Python unit & integration tests for `tools/spotlight/`."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import eval_spotlight  # noqa: E402
import model_card  # noqa: E402
import train_adapter  # noqa: E402


def _has_zstd_compressor() -> bool:
    return shutil.which("zstd") is not None or importlib.util.find_spec("zstandard") is not None


def _decompress_zstd(data: bytes) -> bytes:
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run([zstd_bin, "-q", "-d", "-c"], input=data, capture_output=True, check=True)
        return proc.stdout
    import zstandard  # type: ignore  # noqa: PLC0415

    return zstandard.ZstdDecompressor().decompress(data)


def _make_mock_handler(is_adapter: bool, n_global: int = 6, n_q: int = 16):
    class MockSpotlightHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "authorization, content-type, content-encoding, x-request-id, x-session-id, "
                "anthropic-version, anthropic-beta, x-api-key",
            )
            self.send_header("Access-Control-Expose-Headers", "Stencil-Cost-Usd, X-Request-Id")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/spotlight":
                self.send_response(204)
                self._send_cors()
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-spotlight", "max_model_len": 32768}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._send_cors()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            enc = self.headers.get("Content-Encoding", "identity").lower()
            if enc == "zstd":
                raw = _decompress_zstd(raw)
            req = json.loads(raw.decode("utf-8"))

            if self.path == "/v1/chat/completions":
                # Small delay so /v1/spotlight overlaps concurrently.
                time.sleep(0.05)
                sse = (
                    b'data: {"id":"chat-1","object":"chat.completion.chunk",'
                    b'"choices":[{"index":0,"delta":{"content":"ready"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self._send_cors()
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            if self.path != "/v1/spotlight":
                self.send_response(404)
                self.end_headers()
                return

            if "items" in req or "questions" in req:
                items: list[str] = req["items"]
                questions: dict[str, dict[str, str]] = req["questions"]
                answers: dict[str, dict[str, list[float]]] = {}
                for qid, qspec in questions.items():
                    probe = qspec["probe"].lower()
                    scores: list[float] = []
                    for it in items:
                        low = it.lower()
                        hit = ("override" in low and "passkey" in probe) or ("target" in low) or ("verify" in low)
                        if is_adapter:
                            scores.append(0.92 if hit else 0.04)
                        else:
                            scores.append(0.55 if hit else 0.38)
                    answers[qid] = {"scores": scores}
                in_toks = sum(train_adapter.estimate_tokens(it) for it in items)
                body = json.dumps({"answers": answers, "usage": {"input_tokens": in_toks}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Stencil-Cost-Usd", "0")
                self.send_header("X-Request-Id", "sp-mock-1")
                self._send_cors()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            # Legacy per_head mode used by `train_adapter.py --backend hix2-serve`.
            lines: list[str] = req["lines"]
            agg = req.get("aggregation", "sum")
            mult = {"mean": 0.75, "max": 1.35, "sum": 1.0}.get(agg, 1.0)
            head_scores = []
            for gi in range(n_global):
                for hi in range(n_q):
                    informative = (gi == 0 and hi in (0, 1)) or (gi == n_global - 1 and hi == 2)
                    results = []
                    for idx, line in enumerate(lines, start=1):
                        is_pos = "target" in line.lower() or "patch" in line.lower()
                        base = 0.02 + 0.001 * ((gi + hi + idx) % 5)
                        if informative and is_pos:
                            sc = 0.25 * mult
                        else:
                            sc = base * mult
                        results.append({"line": idx, "score": round(sc, 6)})
                    head_scores.append({"layer": gi * 4 + 2, "head": hi, "results": results})
            body = json.dumps(
                {
                    "object": "spotlight.score",
                    "model": "mock-spotlight",
                    "scored_lines": len(lines),
                    "results": [{"line": i + 1, "score": 0.1} for i in range(len(lines))],
                    "head_scores": head_scores,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return MockSpotlightHandler


class SpotlightToolkitTests(unittest.TestCase):
    def test_slugify_and_dry_run_qwen4_and_lfm3(self) -> None:
        self.assertEqual(model_card.slugify_adapter_name("Qwen/Qwen4-35B-A3B", "v1"), "qwen4-35b-a3b-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("LiquidAI/LFM3-Omni-2B", "v1"), "lfm3-omni-2b-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("LiquidAI/LFM3-1.7B", "v1"), "lfm3-1.7b-spotlight-v1")

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "adapters"
            configs = [
                ("Qwen/Qwen4-35B-A3B", 10, 16, "qwen4-35b-a3b-spotlight-v1", "qwen4"),
                ("LiquidAI/LFM3-Omni-2B", 6, 16, "lfm3-omni-2b-spotlight-v1", "lfm3"),
            ]
            for base_model, n_g, n_q, expected_slug, expected_family in configs:
                rc = train_adapter.main(
                    [
                        "--dry-run",
                        "--base-model",
                        base_model,
                        "--n-global-layers",
                        str(n_g),
                        "--n-q-heads",
                        str(n_q),
                        "--mlp-hidden",
                        "16",
                        "--epochs",
                        "12",
                        "--num-dry-run-examples",
                        "12",
                        "--dry-run-items",
                        "12",
                        "--out-root",
                        str(out_root),
                    ]
                )
                self.assertEqual(rc, 0)
                bundle = out_root / expected_slug
                self.assertTrue(bundle.is_dir())
                val = model_card.validate_adapter_dir(bundle, expected_shape=(n_g, n_q))
                self.assertTrue(val["valid"])
                self.assertEqual(val["frontmatter"]["library_name"], "hix2")
                self.assertEqual(val["frontmatter"]["base_model"], base_model)
                self.assertIn(expected_family, val["frontmatter"]["tags"])
                self.assertEqual(val["tensors"]["head_weights"]["shape"], [n_g, n_q])
                self.assertEqual(val["tensors"]["mlp_w1"]["shape"], [16, 4 * n_g * n_q])

                ev = json.loads((bundle / "eval_report.json").read_text(encoding="utf-8"))
                self.assertGreaterEqual(ev["eval_after"]["macro_auroc"], ev["eval_before"]["macro_auroc"])
                self.assertLess(ev["eval_after"]["bce"], ev["eval_before"]["bce"])
                self.assertGreater(ev["eval_after"]["pos_mean_prob"], ev["eval_after"]["neg_mean_prob"])
                self.assertGreater(ev["eval_after"]["tokens_saved@95%_recall"], 0.0)
                readme = (bundle / "README.md").read_text(encoding="utf-8")
                self.assertIn(f"hix2 serve {base_model}", readme)
                self.assertIn(f"--spotlight-head adapters/{expected_slug}", readme)
                self.assertIn("~/.omp/agent/config.yml", readme)

    def test_validate_rejects_corrupted_sha256_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "adapters"
            train_adapter.main(
                [
                    "--dry-run",
                    "--base-model",
                    "LiquidAI/LFM3-1.7B",
                    "--n-global-layers",
                    "6",
                    "--n-q-heads",
                    "16",
                    "--mlp-hidden",
                    "8",
                    "--epochs",
                    "2",
                    "--num-dry-run-examples",
                    "6",
                    "--dry-run-items",
                    "12",
                    "--out-root",
                    str(out_root),
                ]
            )
            bundle = out_root / "lfm3-1.7b-spotlight-v1"
            cfg_path = bundle / "adapter_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["sha256"] = "0" * 64
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                model_card.validate_adapter_dir(bundle)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

            # Restore sha256 and confirm missing YAML frontmatter is rejected.
            orig_sha = model_card.sha256_file(bundle / "spotlight_head.safetensors")
            cfg["sha256"] = orig_sha
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (bundle / "README.md").write_text("# missing frontmatter\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_fm:
                model_card.validate_adapter_dir(bundle)
            self.assertIn("YAML frontmatter", str(ctx_fm.exception))

            # Writer rejects non-finite tensors.
            with self.assertRaises(ValueError):
                model_card.write_safetensors(Path(tmp) / "bad.safetensors", {"head_weights": [[math.nan]]})

    def test_hix2_serve_training_and_eval_mock_server(self) -> None:
        base_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(is_adapter=False, n_global=6, n_q=16))
        adap_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(is_adapter=True, n_global=6, n_q=16))
        base_url = f"http://127.0.0.1:{base_srv.server_address[1]}"
        adap_url = f"http://127.0.0.1:{adap_srv.server_address[1]}"
        t1 = threading.Thread(target=base_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=adap_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                swe_path = tmp_p / "swe.jsonl"
                rows = []
                for i in range(8):
                    items = [
                        "# File: src/a.zig",
                        "src/a.zig | fn noop_a() void {}",
                        "src/a.zig | fn target_fix() void {}",
                        "src/a.zig | fn noop_b() void {}",
                        "# File: src/b.zig",
                        "src/b.zig | fn noop_c() void {}",
                    ]
                    if i % 2 == 1:
                        items = items[4:] + items[:4]
                        labels = [0, 0, 0, 0, 1, 0]
                    else:
                        labels = [0, 0, 1, 0, 0, 0]
                    rows.append(
                        json.dumps(
                            {
                                "id": f"ex-{i}",
                                "timestamp": 1_700_000_000 + i * 60,
                                "query": "find target_fix",
                                "items": items,
                                "labels": labels,
                            }
                        )
                    )
                swe_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

                out_root = tmp_p / "adapters"
                rc_tr = train_adapter.main(
                    [
                        "--backend",
                        "hix2-serve",
                        "--url",
                        adap_url,
                        "--base-model",
                        "LiquidAI/LFM3-Omni-2B",
                        "--swe-jsonl",
                        str(swe_path),
                        "--mlp-hidden",
                        "8",
                        "--epochs",
                        "6",
                        "--out-root",
                        str(out_root),
                    ]
                )
                self.assertEqual(rc_tr, 0)
                bundle = out_root / "lfm3-omni-2b-spotlight-v1"
                model_card.validate_adapter_dir(bundle, expected_shape=(6, 16))

                out_json = tmp_p / "eval.json"
                rc_ev = eval_spotlight.main(
                    [
                        "--base-url",
                        base_url,
                        "--adapter-url",
                        adap_url,
                        "--eval-jsonl",
                        str(swe_path),
                        "--niah-lengths",
                        "512,2048,65536",
                        "--niah-depths",
                        "0.1,0.5,0.9",
                        "--concurrent-chat-check",
                        "--out-json",
                        str(out_json),
                        "--update-model-card",
                        str(bundle),
                    ]
                )
                self.assertEqual(rc_ev, 0)
                ev = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(ev["wire_ok"])
                checks = ev["adapter"]["wire_conformance"]["checks"]
                self.assertTrue(checks["get_probe_204"]["ok"])
                self.assertTrue(checks["options_cors"]["ok"])
                self.assertTrue(checks["post_identity_32q"]["ok"])
                self.assertTrue(checks["post_zstd"]["ok"])
                if _has_zstd_compressor():
                    self.assertFalse(checks["post_zstd"].get("skipped", False))
                else:
                    self.assertTrue(checks["post_zstd"].get("skipped", False))
                self.assertTrue(checks["concurrent_chat"]["ok"])
                self.assertEqual(ev["adapter"]["niah"]["skipped_lengths"], [65536])
                self.assertEqual(ev["adapter"]["niah"]["overall_rank_1_rate"], 1.0)
                self.assertLess(ev["adapter"]["swe_localization"]["ece"], ev["base"]["swe_localization"]["ece"])

                # Validate updated bundle still passes all checks and contains live NIAH table.
                model_card.validate_adapter_dir(bundle, expected_shape=(6, 16))
                readme = (bundle / "README.md").read_text(encoding="utf-8")
                self.assertIn("Multi-Depth NIAH", readme)
                self.assertIn("2048", readme)
        finally:
            base_srv.shutdown()
            adap_srv.shutdown()
            base_srv.server_close()
            adap_srv.server_close()

    def test_chronological_git_repo_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "sample_repo"
            repo.mkdir()
            env = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "t@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "t@example.com",
            }
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            for idx, (fname, ts, msg) in enumerate(
                [
                    ("alpha.py", 1_700_000_100, "Add alpha helper"),
                    ("beta.py", 1_700_000_200, "Add beta helper"),
                    ("gamma.py", 1_700_000_300, "Update alpha check"),
                ]
            ):
                p = repo / fname
                lines = [f"def fn_{j}(): return {j}" for j in range(10)]
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", fname], check=True, capture_output=True)
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-m", f"init {fname}"],
                    check=True,
                    capture_output=True,
                    env={**env, "GIT_AUTHOR_DATE": str(ts - 50), "GIT_COMMITTER_DATE": str(ts - 50)},
                )
                lines[4] = f"def fn_4(): return {idx + 100}  # {msg}"
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", fname], check=True, capture_output=True)
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-m", msg],
                    check=True,
                    capture_output=True,
                    env={**env, "GIT_AUTHOR_DATE": str(ts), "GIT_COMMITTER_DATE": str(ts)},
                )

            # Add a multi-file commit touching 3 files at the newest timestamp so a flat split
            # would cut inside one commit while grouped splitting keeps all 3 files together.
            ts_multi = 1_700_000_400
            for mf in ("alpha.py", "beta.py", "gamma.py"):
                p = repo / mf
                content = p.read_text(encoding="utf-8") + f"# multi-file bump {mf}\n"
                p.write_text(content, encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", mf], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "Multi-file refactor"],
                check=True,
                capture_output=True,
                env={**env, "GIT_AUTHOR_DATE": str(ts_multi), "GIT_COMMITTER_DATE": str(ts_multi)},
            )

            exs = train_adapter.extract_git_repo_examples([repo], max_commits_per_repo=20, max_items=64, seed=7)
            self.assertGreaterEqual(len(exs), 6)
            # Chronological ordering verified (zero future leakage).
            ts_list = [e.timestamp for e in exs]
            self.assertEqual(ts_list, sorted(ts_list))
            tr, ev = train_adapter.chronological_split(exs, eval_frac=0.33)
            self.assertLess(max(e.timestamp for e in tr), min(e.timestamp for e in ev))
            tr_commits = {e.meta["commit_id"] for e in tr}
            ev_commits = {e.meta["commit_id"] for e in ev}
            self.assertEqual(tr_commits & ev_commits, set())
            multi_evs = [e for e in ev if e.timestamp == ts_multi]
            self.assertEqual(len(multi_evs), 3)

    def test_chronological_split_groups_commits_and_rejects_singleton(self) -> None:
        with self.assertRaises(ValueError):
            train_adapter.chronological_split([])

        singleton = train_adapter.SpotlightExample(
            query="only one",
            items=["a", "b"],
            hard_labels=[1.0, 0.0],
            source_id="repo@aaa1111:a.py",
            timestamp=1_700_000_100,
            meta={"commit_id": "repo@aaa1111"},
        )
        with self.assertRaises(ValueError):
            train_adapter.chronological_split([singleton])

        # Multiple files from the same single commit still represent only 1 group.
        same_commit_second = train_adapter.SpotlightExample(
            query="only one",
            items=["c", "d"],
            hard_labels=[0.0, 1.0],
            source_id="repo@aaa1111:b.py",
            timestamp=1_700_000_100,
            meta={"commit_id": "repo@aaa1111"},
        )
        with self.assertRaises(ValueError):
            train_adapter.chronological_split([singleton, same_commit_second])

        # With 2 commits where commit 2 has 3 files, all 3 files stay in eval.
        c2_files = [
            train_adapter.SpotlightExample(
                query="second commit",
                items=[f"line_{i}", "ctx"],
                hard_labels=[1.0, 0.0],
                source_id=f"repo@bbb2222:f{i}.py",
                timestamp=1_700_000_200,
                meta={"commit_id": "repo@bbb2222"},
            )
            for i in range(3)
        ]
        tr, ev = train_adapter.chronological_split([singleton, same_commit_second, *c2_files], eval_frac=0.25)
        self.assertEqual({e.meta["commit_id"] for e in tr}, {"repo@aaa1111"})
        self.assertEqual({e.meta["commit_id"] for e in ev}, {"repo@bbb2222"})
        self.assertEqual(len(tr), 2)
        self.assertEqual(len(ev), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
