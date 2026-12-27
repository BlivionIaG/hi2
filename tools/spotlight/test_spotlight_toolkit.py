#!/usr/bin/env python3
"""Pure-Python stdlib unit & integration tests for `tools/spotlight/`."""

from __future__ import annotations

import hashlib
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
from unittest import mock

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import calibrate_heads  # noqa: E402
import datasets  # noqa: E402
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


def _make_mock_handler(
    is_adapter: bool,
    n_global: int = 6,
    n_q: int = 16,
    *,
    layer_indices: list[int] | None = None,
    distort_without_heads: bool = False,
    seen_requests: list[dict] | None = None,
    model_id: str = "mock-spotlight",
):
    eff_layers = layer_indices if layer_indices is not None else [gi * 4 + 2 for gi in range(n_global)]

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
                body = json.dumps({"data": [{"id": model_id, "max_model_len": 32768}]}).encode("utf-8")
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
            if seen_requests is not None:
                seen_requests.append(req)

            if self.path == "/v1/chat/completions":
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
                        hit = (
                            ("override" in low and "passkey" in probe)
                            or ("calib_key" in low and "calib_key" in probe)
                            or ("target" in low)
                            or ("verify" in low)
                        )
                        if is_adapter:
                            scores.append(0.92 if hit else 0.04)
                        else:
                            scores.append(0.55 if hit else 0.38)
                    answers[qid] = {"scores": scores}
                in_toks = sum(datasets.estimate_tokens(it) for it in items)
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

            lines: list[str] = req["lines"]
            agg = req.get("aggregation", "sum")
            mult = {"mean": 0.75, "max": 1.35, "sum": 1.0}.get(agg, 1.0)
            if distort_without_heads and not req.get("heads"):
                mult *= 3.0
            head_scores = []
            for gi, layer_idx in enumerate(eff_layers):
                for hi in range(n_q):
                    informative = (gi == 0 and hi in (0, 1)) or (gi == len(eff_layers) - 1 and hi == min(2, n_q - 1))
                    results = []
                    for idx, line in enumerate(lines, start=1):
                        low = line.lower()
                        is_pos = "target" in low or "patch" in low or "anchor target" in low
                        base = 0.02 + 0.001 * ((gi + hi + idx) % 5)
                        sc = (0.35 * mult) if (informative and is_pos) else (base * mult)
                        results.append({"line": idx, "score": round(sc, 6)})
                    # Sort descending to mimic real hix2 per_head ranking order.
                    results.sort(key=lambda r: (-r["score"], r["line"]))
                    head_scores.append({"layer": layer_idx, "head": hi, "results": results})
            body = json.dumps(
                {
                    "object": "spotlight.score",
                    "model": model_id,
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
    def test_zero_third_party_imports_on_load(self) -> None:
        # Run in an isolated Python subprocess with `-S` (no site-packages) to guarantee pure stdlib.
        code = (
            f"import sys; sys.path.insert(0, {str(_SCRIPT_DIR)!r}); "
            "import datasets, model_card, calibrate_heads, train_adapter, eval_spotlight; "
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules and 'transformers' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Pure-stdlib import failed: {proc.stderr}")

    def test_all_six_model_family_profiles_and_dynamic_hf_configs(self) -> None:
        expected_families = {
            "qwen4": (10, 16),
            "lfm3": (6, 16),
            "inkling2": (8, 24),
            "muse_glimmer": (13, 32),
            "mistral5": (8, 16),
            "deepseek41": (50, 64),
        }
        for fam, (exp_g, exp_q) in expected_families.items():
            preset = model_card.MODEL_ARCH_PRESETS[fam]
            self.assertEqual((preset["n_global_layers"], preset["n_q_heads"]), (exp_g, exp_q), fam)
            self.assertEqual(len(preset["global_layers"]), exp_g, fam)

        # Dynamic HF config derivation for all 6 families (no hardcoded table lookup needed).
        qwen_cfg = {"model_type": "qwen4_moe", "num_hidden_layers": 40, "full_attention_interval": 4, "num_attention_heads": 16}
        d_qwen = model_card.derive_arch_from_hf_config(qwen_cfg)
        self.assertEqual((d_qwen["model_family"], d_qwen["n_global_layers"], d_qwen["n_q_heads"]), ("qwen4", 10, 16))
        self.assertEqual(d_qwen["source"], "hf_config:full_attention_interval")

        lfm_cfg = {
            "model_type": "lfm3_omni",
            "text_config": {
                "num_attention_heads": 16,
                "layer_types": ["conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
            },
        }
        d_lfm = model_card.derive_arch_from_hf_config(lfm_cfg)
        self.assertEqual((d_lfm["model_family"], d_lfm["n_global_layers"], d_lfm["global_layers"]), ("lfm3", 2, [2, 6]))

        ink_cfg = {
            "model_type": "inkling2",
            "num_hidden_layers": 24,
            "loop_start": 6,
            "loop_end": 18,
            "loop_num_passes": 3,
            "n_layers_per_attn_res_block": 6,
            "num_attention_heads": 24,
        }
        d_ink = model_card.derive_arch_from_hf_config(ink_cfg)
        self.assertEqual(d_ink["n_global_layers"], 8)
        self.assertEqual(d_ink["global_layers"], [5, 11, 17, 23, 29, 35, 41, 47])
        self.assertEqual(d_ink["source"], "hf_config:looped_visits")

        glim_cfg = {"model_type": "muse_glimmer", "num_hidden_layers": 52, "full_attention_interval": 4, "num_attention_heads": 32}
        d_glim = model_card.derive_arch_from_hf_config(glim_cfg)
        self.assertEqual((d_glim["model_family"], d_glim["n_global_layers"], d_glim["n_q_heads"]), ("muse_glimmer", 13, 32))

        m5_cfg = {
            "model_type": "mistral5",
            "layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "dsa_n_heads": 16,
        }
        d_m5 = model_card.derive_arch_from_hf_config(m5_cfg)
        self.assertEqual((d_m5["model_family"], d_m5["n_global_layers"], d_m5["n_q_heads"]), ("mistral5", 8, 16))
        self.assertEqual(d_m5["source"], "hf_config:layer_pattern")

        ds_cfg = {"model_type": "deepseek_v4", "num_hidden_layers": 50, "num_attention_heads": 64, "kv_lora_rank": 512}
        d_ds = model_card.derive_arch_from_hf_config(ds_cfg)
        self.assertEqual((d_ds["model_family"], d_ds["n_global_layers"], d_ds["n_q_heads"], d_ds["is_mla"]), ("deepseek41", 50, 64, True))

        # Dynamic config.json file overrides CLI defaults cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "config.json"
            cfg_p.write_text(json.dumps(m5_cfg), encoding="utf-8")
            args = train_adapter.build_parser().parse_args(["--dry-run", "--config-json", str(cfg_p)])
            fam, ng, nq, gl, src = train_adapter._resolve_arch(args)
            self.assertEqual((fam, ng, nq, len(gl), src), ("mistral5", 8, 16, 8, "hf_config:layer_pattern"))

    def test_slugify_and_dry_run_qwen4_and_lfm3(self) -> None:
        self.assertEqual(model_card.slugify_adapter_name("Qwen/Qwen4-35B-A3B", "v1"), "qwen4-35b-a3b-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("LiquidAI/LFM3-Omni-2B", "v1"), "lfm3-omni-2b-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("LiquidAI/LFM3-1.7B", "v1"), "lfm3-1.7b-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("Mistral/Mistral-5-Nano", "v1"), "mistral-5-nano-spotlight-v1")
        self.assertEqual(model_card.slugify_adapter_name("deepseek-ai/DeepSeek-V4.1", "v1"), "deepseek-v4.1-spotlight-v1")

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
                        "--fit-calibration",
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

    def test_validate_rejects_corrupted_sha256_nan_and_bad_temps(self) -> None:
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

            orig_sha = model_card.sha256_file(bundle / "spotlight_head.safetensors")
            cfg["sha256"] = orig_sha
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (bundle / "README.md").write_text("# missing frontmatter\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_fm:
                model_card.validate_adapter_dir(bundle)
            self.assertIn("YAML frontmatter", str(ctx_fm.exception))

            with self.assertRaises(ValueError):
                model_card.write_safetensors(Path(tmp) / "bad.safetensors", {"head_weights": [[math.nan]]})

            # Restore README, then verify negative head_temps and per_head_calibrated parity checks.
            bad_bundle = Path(tmp) / "bad_temps_bundle"
            bad_bundle.mkdir()
            bad_st = bad_bundle / "spotlight_head.safetensors"
            model_card.write_safetensors(
                bad_st,
                {
                    "head_weights": [[0.5, 0.5]],
                    "head_temps": [[1.0, -0.5]],
                    "logit_scale": [1.0],
                    "logit_bias": [0.0],
                },
            )
            bad_cfg = {
                "schema_version": model_card.SCHEMA_VERSION,
                "adapter_slug": "bad-temps",
                "model_family": "qwen4",
                "base_model": "Qwen/Qwen4-35B-A3B",
                "n_global_layers": 1,
                "n_q_heads": 2,
                "mlp_hidden": 0,
                "mlp_in_dim": 0,
                "feature_mode": "linear_sum",
                "train_source": "unit-test",
                "sha256": model_card.sha256_file(bad_st),
                "created_utc": model_card.utc_now_iso(),
                "per_head_calibrated": True,
            }
            (bad_bundle / "adapter_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            (bad_bundle / "README.md").write_text(model_card.render_model_card(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_t:
                model_card.validate_adapter_dir(bad_bundle)
            self.assertIn("strictly positive", str(ctx_t.exception))

    def test_parse_unified_diff_pure_additions_replacement_and_graded(self) -> None:
        new_file_diff = (
            "diff --git a/src/new_helper.py b/src/new_helper.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/src/new_helper.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def compute_score(x):\n"
            "+    return x * 2\n"
        )
        exs = datasets.parse_unified_diff_to_items(new_file_diff, query="Add compute_score helper", source_id="new1")
        self.assertEqual(len(exs), 1)
        self.assertTrue(any("compute_score" in it and lbl == 1.0 for it, lbl in zip(exs[0].items, exs[0].hard_labels)))
        self.assertTrue(any("return x * 2" in it and lbl == 1.0 for it, lbl in zip(exs[0].items, exs[0].hard_labels)))

        top_diff = (
            "diff --git a/src/top.py b/src/top.py\n"
            "--- a/src/top.py\n"
            "+++ b/src/top.py\n"
            "@@ -1,3 +1,4 @@ def existing():\n"
            "+import math\n"
            " def existing():\n"
            "     return 1\n"
        )
        top_ex = datasets.parse_unified_diff_to_items(
            top_diff, query="Import math at top", graded_neighbor_score=0.35, source_id="top1"
        )
        self.assertEqual(len(top_ex), 1)
        self.assertTrue(any("import math" in it and lbl == 1.0 for it, lbl in zip(top_ex[0].items, top_ex[0].hard_labels)))
        self.assertTrue(any(lbl == 0.35 for lbl in top_ex[0].hard_labels))

        rep_diff = (
            "diff --git a/src/rep.py b/src/rep.py\n"
            "--- a/src/rep.py\n"
            "+++ b/src/rep.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def f():\n"
            "-    return old_val\n"
            "+    return new_val\n"
            " pass\n"
        )
        rep_ex = datasets.parse_unified_diff_to_items(rep_diff, query="Switch return value", source_id="rep1")
        self.assertEqual(len(rep_ex), 1)
        self.assertTrue(any("old_val" in it and lbl == 1.0 for it, lbl in zip(rep_ex[0].items, rep_ex[0].hard_labels)))
        self.assertFalse(any("new_val" in it for it in rep_ex[0].items))

    def test_listnet_soft_scores_finite_diff_and_alpha_forwarding(self) -> None:
        logits = [-0.5, 0.5, 0.1]
        labels = [0.0, 1.0, 0.0]
        soft = [0.2, 0.75, 0.1]
        eps = 1e-6
        _, gs = train_adapter.compute_bce_and_listnet_grads(
            logits, labels, soft_scores=soft, alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
        )
        for idx in range(len(logits)):
            lp = list(logits)
            lm = list(logits)
            lp[idx] += eps
            lm[idx] -= eps
            fp, _ = train_adapter.compute_bce_and_listnet_grads(
                lp, labels, soft_scores=soft, alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
            )
            fm, _ = train_adapter.compute_bce_and_listnet_grads(
                lm, labels, soft_scores=soft, alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
            )
            self.assertAlmostEqual(gs[idx], (fp - fm) / (2.0 * eps), places=5)

        # Verify pooled cache roundtrip preserves soft_scores + --alpha forwards cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "cache.jsonl"
            out_root = Path(tmp) / "adapters"
            _tr, _ev, tr_p, ev_p = train_adapter.generate_synthetic_examples(
                num_examples=6, items_per_example=9, n_global_layers=2, n_q_heads=2, seed=3
            )
            for pe in tr_p + ev_p:
                pe.soft_scores = [0.2] * len(pe.hard_labels)
            train_adapter.save_pooled_cache(cache_p, tr_p + ev_p, n_global_layers=2, n_q_heads=2)
            loaded, dg, dq = train_adapter.load_pooled_cache(cache_p)
            self.assertEqual((dg, dq), (2, 2))
            self.assertEqual(loaded[0].soft_scores, tr_p[0].soft_scores)

            with mock.patch.object(train_adapter, "train_pure_python", wraps=train_adapter.train_pure_python) as spy:
                rc = train_adapter.main(
                    [
                        "--cache-features",
                        str(cache_p),
                        "--base-model",
                        "Qwen/Qwen4-35B-A3B",
                        "--mlp-hidden",
                        "0",
                        "--epochs",
                        "2",
                        "--alpha",
                        "0.15",
                        "--out-root",
                        str(out_root),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(spy.call_count, 1)
            self.assertAlmostEqual(spy.call_args.kwargs["alpha"], 0.15, places=8)

    def test_corpus_v7_manifest_loading_holdout_and_redaction(self) -> None:
        manifest = datasets.load_corpus_v7_manifest()
        self.assertGreaterEqual(len(manifest["categories"]), 10)
        with tempfile.TemporaryDirectory() as tmp:
            calib_dir = Path(tmp) / "calib"
            cat_dir = calib_dir / "categories"
            cat_dir.mkdir(parents=True)
            pub_text = "\n".join(f"Public math line {i}: solve equation alpha_{i} + beta_{i} = {i * 3}." for i in range(40)) + "\n"
            priv_text = "\n".join(
                f"Private agentic trace {i}: Authorization: Bearer tok_secret_value_{i}_abcdef123456." for i in range(40)
            ) + "\n"
            (cat_dir / "math.txt").write_text(pub_text, encoding="utf-8")
            (cat_dir / "agentic.txt").write_text(priv_text, encoding="utf-8")

            custom_manifest = {
                "schema": "hi2_real_corpus_manifest_v1",
                "bundle_id": "test-v7-mini",
                "holdout_policy": {"per_category_eval_tail_frac": 0.25},
                "categories": [
                    {
                        "name": "math",
                        "file": "categories/math.txt",
                        "sha256": hashlib.sha256(pub_text.encode("utf-8")).hexdigest(),
                        "weight_pct": 60.0,
                        "public_source": True,
                    },
                    {
                        "name": "agentic",
                        "file": "categories/agentic.txt",
                        "sha256": hashlib.sha256(priv_text.encode("utf-8")).hexdigest(),
                        "weight_pct": 40.0,
                        "public_source": False,
                    },
                ],
            }
            m_path = Path(tmp) / "manifest.json"
            m_path.write_text(json.dumps(custom_manifest), encoding="utf-8")

            tr_pub, ev_pub, sum_pub = datasets.load_corpus_v7_examples(
                calib_dir, manifest_path=m_path, public_only=True, total_train_examples=6, total_eval_examples=2, items_per_example=8, verify_sha256=True, seed=11
            )
            self.assertEqual(set(sum_pub["domains"].keys()), {"math"})
            self.assertGreaterEqual(len(tr_pub), 1)
            self.assertGreaterEqual(len(ev_pub), 1)

            tr_all, ev_all, sum_all = datasets.load_corpus_v7_examples(
                calib_dir, manifest_path=m_path, public_only=False, total_train_examples=10, total_eval_examples=4, items_per_example=8, verify_sha256=True, seed=11
            )
            self.assertEqual(set(sum_all["domains"].keys()), {"math", "agentic"})
            self.assertGreater(sum_all["redactions"], 0)
            # Ensure redacted tokens never appear in generated items.
            for ex in tr_all + ev_all:
                for it in ex.items:
                    self.assertNotIn("tok_secret_value_", it)
            # Disjoint tail holdout check: math lines 0..29 train vs 30..39 eval.
            tr_math_lines = {it for ex in tr_all if ex.meta["domain"] == "math" for it in ex.items}
            ev_math_lines = {it for ex in ev_all if ex.meta["domain"] == "math" for it in ex.items}
            self.assertEqual(tr_math_lines & ev_math_lines, set())

    def test_calibrate_heads_bypass_platt_fit_and_bundle_export(self) -> None:
        seen_reqs: list[dict] = []
        qsa_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
        srv = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            _make_mock_handler(
                is_adapter=True,
                n_global=10,
                n_q=16,
                layer_indices=qsa_layers,
                distort_without_heads=True,
                seen_requests=seen_reqs,
                model_id="Qwen/Qwen4-35B-A3B",
            ),
        )
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            probe = model_card.probe_arch_from_hix2_serve(url)
            self.assertEqual((probe["model_family"], probe["n_global_layers"], probe["n_q_heads"]), ("qwen4", 10, 16))
            self.assertEqual(probe["bypass_layer"], 3)

            with tempfile.TemporaryDirectory() as tmp:
                out_json = Path(tmp) / "heads.json"
                out_root = Path(tmp) / "adapters"
                seen_reqs.clear()
                rc = calibrate_heads.main(
                    [
                        "--url",
                        url,
                        "--model",
                        "Qwen/Qwen4-35B-A3B",
                        "--lines",
                        "24",
                        "--depths",
                        "0.1,0.5,0.9",
                        "--top-k-heads",
                        "4",
                        "--verify-stencil",
                        "--export-bundle",
                        "--out-root",
                        str(out_root),
                        "--out",
                        str(out_json),
                    ]
                )
                self.assertEqual(rc, 0)
                cal = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(cal["bypass_layer"], 3)
                self.assertTrue(cal["stencil_verification"]["verified"])
                self.assertLessEqual(cal["temperature_fit"]["ece_after"], cal["temperature_fit"]["ece_before"] + 1e-6)
                # First per_head POST discovers layer; calibration POSTs pass explicit bypass `heads`.
                per_head_reqs = [r for r in seen_reqs if r.get("per_head")]
                self.assertGreaterEqual(len(per_head_reqs), 4)
                self.assertIsNone(per_head_reqs[0].get("heads"))
                for r in per_head_reqs[1:]:
                    self.assertEqual(r.get("heads"), [{"layer": 3, "head": 0, "weight": 1.0}])

                bundle = out_root / "qwen4-35b-a3b-spotlight-v1"
                val = model_card.validate_adapter_dir(bundle, expected_shape=(10, 16))
                self.assertTrue(val["valid"])
                readme = (bundle / "README.md").read_text(encoding="utf-8")
                self.assertIn("Per-Head Calibration", readme)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_hix2_serve_training_and_eval_mock_server(self) -> None:
        base_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(is_adapter=False, n_global=6, n_q=16))
        adap_srv = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            _make_mock_handler(is_adapter=True, n_global=6, n_q=16, distort_without_heads=True),
        )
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

                model_card.validate_adapter_dir(bundle, expected_shape=(6, 16))
                readme = (bundle / "README.md").read_text(encoding="utf-8")
                self.assertIn("Multi-Depth NIAH", readme)
                self.assertIn("2048", readme)
        finally:
            base_srv.shutdown()
            adap_srv.shutdown()
            base_srv.server_close()
            adap_srv.server_close()

    def test_build_prompt_bounds_probe_span_excluding_suffix(self) -> None:
        class CharTok:
            def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = False):
                return {
                    "input_ids": [ord(c) for c in text],
                    "offset_mapping": [(i, i + 1) for i in range(len(text))],
                }

        tok = CharTok()
        ids, c0, c1, q0, q1, iw = train_adapter.build_prompt_and_item_weights(tok, ["alpha", "beta"], "find beta")
        probe_slice = "".join(chr(t) for t in ids[q0:q1])
        self.assertEqual(probe_slice, "find beta")
        self.assertLess(q1, len(ids))
        self.assertEqual(len(iw), 2)
        self.assertTrue(iw[0] and iw[1])
        self.assertLess(c0, c1)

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

            ts_multi = 1_700_000_400
            for mf in ("alpha.py", "beta.py", "gamma.py"):
                p = repo / mf
                p.write_text(p.read_text(encoding="utf-8") + f"# multi-file bump {mf}\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", mf], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-m", "Multi-file refactor"],
                check=True,
                capture_output=True,
                env={**env, "GIT_AUTHOR_DATE": str(ts_multi), "GIT_COMMITTER_DATE": str(ts_multi)},
            )

            exs = train_adapter.extract_git_repo_examples([repo], max_commits_per_repo=20, max_items=64, seed=7)
            self.assertGreaterEqual(len(exs), 6)
            ts_list = [e.timestamp for e in exs]
            self.assertEqual(ts_list, sorted(ts_list))
            tr, ev = train_adapter.chronological_split(exs, eval_frac=0.33)
            self.assertLess(max(e.timestamp for e in tr), min(e.timestamp for e in ev))
            self.assertEqual({e.meta["commit_id"] for e in tr} & {e.meta["commit_id"] for e in ev}, set())
            self.assertEqual(len([e for e in ev if e.timestamp == ts_multi]), 3)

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

    def test_cache_preserves_split_calibration_and_counts(self) -> None:
        # 1. Affine calibration must scale both linear and MLP branches identically.
        head = train_adapter.PurePythonSpotlightHead(2, 2, mlp_hidden=6, seed=13)
        head.mlp_b2 = 0.25
        _tr, _ev, tr_p, ev_p = train_adapter.generate_synthetic_examples(
            num_examples=8, items_per_example=6, n_global_layers=2, n_q_heads=2, seed=13
        )
        sample = ev_p[0]
        before = [
            head.forward_item(sample.f_mean[i], sample.f_max[i], sample.f_sum[i], sample.f_log[i])
            for i in range(len(sample.hard_labels))
        ]
        scale, bias = 1.75, -0.35
        head.apply_affine_calibration(scale, bias)
        after = [
            head.forward_item(sample.f_mean[i], sample.f_max[i], sample.f_sum[i], sample.f_log[i])
            for i in range(len(sample.hard_labels))
        ]
        for b_val, a_val in zip(before, after):
            self.assertAlmostEqual(a_val, scale * b_val + bias, places=10)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_root = tmp_p / "adapters"

            # 2. Split metadata roundtrip overrides --eval-frac without shuffling.
            tagged_cache = tmp_p / "tagged.jsonl"
            for pe in tr_p:
                pe.split = "train"
            for pe in ev_p:
                pe.split = "eval"
            train_adapter.save_pooled_cache(
                tagged_cache,
                [*tr_p, *ev_p],
                n_global_layers=2,
                n_q_heads=2,
                base_model="Qwen/Qwen4-35B-A3B",
            )
            loaded, _, _ = train_adapter.load_pooled_cache(tagged_cache, expected_base_model="Qwen/Qwen4-35B-A3B")
            self.assertEqual([p.split for p in loaded], ["train"] * len(tr_p) + ["eval"] * len(ev_p))
            with self.assertRaises(ValueError):
                train_adapter.load_pooled_cache(tagged_cache, expected_base_model="LiquidAI/LFM3-Omni-2B")

            with mock.patch.object(train_adapter, "train_pure_python", wraps=train_adapter.train_pure_python) as spy:
                rc = train_adapter.main(
                    [
                        "--cache-features",
                        str(tagged_cache),
                        "--base-model",
                        "Qwen/Qwen4-35B-A3B",
                        "--eval-frac",
                        "0.5",
                        "--mlp-hidden",
                        "6",
                        "--epochs",
                        "3",
                        "--fit-calibration",
                        "--out-root",
                        str(out_root),
                        "--adapter-name",
                        "cached-cal-on",
                    ]
                )
            self.assertEqual(rc, 0)
            passed_tr, passed_ev = spy.call_args.args[1], spy.call_args.args[2]
            exp_n_cal = max(1, len(ev_p) // 2)
            self.assertEqual([p.source_id for p in passed_tr], [p.source_id for p in tr_p])
            # Calibration fits on older held-out slice; newest slice remains untouched for reported eval.
            self.assertEqual([p.source_id for p in passed_ev], [p.source_id for p in ev_p[:exp_n_cal]])
            bundle_on = out_root / "cached-cal-on"
            cfg_on = json.loads((bundle_on / "adapter_config.json").read_text(encoding="utf-8"))
            ev_on = json.loads((bundle_on / "eval_report.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg_on["per_head_calibrated"])
            self.assertTrue(ev_on["per_head_calibrated"])
            self.assertEqual(ev_on["train_examples"], len(tr_p))
            self.assertEqual(ev_on["calibration_examples"], exp_n_cal)
            self.assertEqual(ev_on["eval_examples"], len(ev_p) - exp_n_cal)

            # 3. Cached run without --fit-calibration records per_head_calibrated=False.
            rc_off = train_adapter.main(
                [
                    "--cache-features",
                    str(tagged_cache),
                    "--base-model",
                    "Qwen/Qwen4-35B-A3B",
                    "--mlp-hidden",
                    "6",
                    "--epochs",
                    "2",
                    "--out-root",
                    str(out_root),
                    "--adapter-name",
                    "cached-cal-off",
                ]
            )
            self.assertEqual(rc_off, 0)
            cfg_off = json.loads((out_root / "cached-cal-off" / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertFalse(cfg_off["per_head_calibrated"])

            # 4. Legacy cache without split metadata keeps chronological tail boundary (no shuffle).
            legacy_cache = tmp_p / "legacy.jsonl"
            for pe in tr_p + ev_p:
                pe.split = ""
            train_adapter.save_pooled_cache(legacy_cache, [*tr_p, *ev_p], n_global_layers=2, n_q_heads=2)
            with mock.patch.object(train_adapter, "train_pure_python", wraps=train_adapter.train_pure_python) as spy_leg:
                rc_leg = train_adapter.main(
                    [
                        "--cache-features",
                        str(legacy_cache),
                        "--base-model",
                        "Qwen/Qwen4-35B-A3B",
                        "--eval-frac",
                        "0.25",
                        "--mlp-hidden",
                        "0",
                        "--epochs",
                        "2",
                        "--out-root",
                        str(out_root),
                        "--adapter-name",
                        "cached-legacy",
                    ]
                )
            self.assertEqual(rc_leg, 0)
            leg_tr, leg_ev = spy_leg.call_args.args[1], spy_leg.call_args.args[2]
            combined = tr_p + ev_p
            exp_eval = max(1, min(len(combined) - 1, round(len(combined) * 0.25)))
            self.assertEqual([p.source_id for p in leg_tr], [p.source_id for p in combined[: len(combined) - exp_eval]])
            self.assertEqual([p.source_id for p in leg_ev], [p.source_id for p in combined[len(combined) - exp_eval :]])

    def test_hf_torch_prepare_keeps_soft_only_and_aligns_retained_items(self) -> None:
        class CharTok:
            def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = False):
                return {
                    "input_ids": [ord(c) for c in text],
                    "offset_mapping": [(i, i + 1) for i in range(len(text))],
                }

        tok = CharTok()
        # 1. Soft-score-only row (all hard_labels == 0.0) is retained with soft targets aligned.
        soft_ex = train_adapter.SpotlightExample(
            query="find high soft",
            items=["a" * 30, "b" * 30, "c" * 30, "d" * 30, "e" * 30, "HIGH_SOFT_" + "z" * 20],
            hard_labels=[0.0] * 6,
            soft_scores=[0.05, 0.05, 0.05, 0.05, 0.05, 0.95],
            source_id="soft-only",
        )
        prep_soft = train_adapter._prepare_example_for_max_seq_with_items(tok, soft_ex, 260, chat_template="generic")
        self.assertIsNotNone(prep_soft)
        assert prep_soft is not None
        _, _, _, _, _, _, hard_s, soft_s, kept_s = prep_soft
        self.assertEqual(len(kept_s), len(hard_s))
        self.assertEqual(len(kept_s), len(soft_s or []))
        self.assertTrue(any("HIGH_SOFT_" in it for it in kept_s))
        self.assertEqual(max(soft_s or []), 0.95)

        # 2. Truncated hard-labeled row returns retained items matching hard_l (not original prefix).
        items = ["n0 " + ("x" * 20), "n1 " + ("x" * 20), "n2 " + ("x" * 20), "n3 " + ("x" * 20), "n4 " + ("x" * 20), "POS_TAIL_" + ("p" * 80)]
        hard_ex = train_adapter.SpotlightExample(
            query="find pos",
            items=items,
            hard_labels=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            source_id="trunc-pos-tail",
        )
        full_ids, *_ = train_adapter.build_prompt_and_item_weights(tok, items, hard_ex.query, chat_template="generic")
        prep_h = train_adapter._prepare_example_for_max_seq_with_items(
            tok, hard_ex, len(full_ids) - 35, chat_template="generic"
        )
        self.assertIsNotNone(prep_h)
        assert prep_h is not None
        _, _, _, _, _, _, hard_h, _, kept_h = prep_h
        self.assertLess(len(kept_h), len(items))
        self.assertEqual(len(kept_h), len(hard_h))
        self.assertEqual(hard_h[-1], 1.0)
        self.assertTrue(kept_h[-1].startswith("POS_TAIL_"))
        self.assertGreater(
            train_adapter.estimate_tokens(kept_h[-1]),
            train_adapter.estimate_tokens(items[len(hard_h) - 1]),
        )

    def test_looped_visit_physical_mapping_and_mla_rejection(self) -> None:
        ink_cfg = {
            "model_type": "inkling2",
            "num_hidden_layers": 24,
            "loop_start": 6,
            "loop_end": 18,
            "loop_num_passes": 3,
            "n_layers_per_attn_res_block": 6,
            "num_attention_heads": 24,
        }
        d_ink = model_card.derive_arch_from_hf_config(ink_cfg)
        self.assertEqual(d_ink["global_layers"], [5, 11, 17, 23, 29, 35, 41, 47])
        self.assertEqual(d_ink["physical_global_layers"], [5, 11, 17, 11, 17, 11, 17, 23])
        self.assertEqual(d_ink["visit_call_indices"], [0, 0, 0, 1, 1, 2, 2, 0])
        targets = train_adapter.resolve_hf_hook_targets(
            d_ink["global_layers"],
            physical_layers=d_ink["physical_global_layers"],
            visit_call_indices=d_ink["visit_call_indices"],
            num_physical_layers=24,
        )
        self.assertEqual(targets, [(5, 0), (11, 0), (17, 0), (11, 1), (17, 1), (11, 2), (17, 2), (23, 0)])
        with self.assertRaises(ValueError):
            train_adapter.resolve_hf_hook_targets(d_ink["global_layers"], num_physical_layers=24)

        # Fallback preset (no --config-json) also carries physical layer / call index mappings.
        ink_args = train_adapter.build_parser().parse_args(
            ["--backend", "hf-torch", "--base-model", "org/Inkling-2", "--model-family", "inkling2"]
        )
        ink_info = train_adapter._resolve_arch_details(ink_args)
        self.assertEqual(ink_info["physical_global_layers"], [5, 11, 17, 11, 17, 11, 17, 23])
        self.assertEqual(ink_info["visit_call_indices"], [0, 0, 0, 1, 1, 2, 2, 0])

        # MLA models are rejected early before loading torch / model weights.
        args = train_adapter.build_parser().parse_args(["--backend", "hf-torch", "--model-family", "deepseek41"])
        with self.assertRaises(SystemExit) as ctx_mla:
            train_adapter._train_with_hf_torch(args, [], [], 50, 64, list(range(50)), "deepseek41", is_mla=True)
        self.assertIn("hix2-serve", str(ctx_mla.exception))

        # Q/K cache identity validation rejects missing metadata, wrong base_model, and wrong layers.
        good_blob = {
            "meta": {
                "base_model": "LiquidAI/LFM3-Omni-2B",
                "n_global_layers": 6,
                "n_q_heads": 16,
                "global_layers": [2, 6, 10, 14, 18, 22],
            },
            "train": [],
            "eval": [],
        }
        train_adapter.validate_qk_cache_meta(
            good_blob,
            base_model="LiquidAI/LFM3-Omni-2B",
            n_global=6,
            n_q=16,
            global_layers=[2, 6, 10, 14, 18, 22],
        )
        with self.assertRaises(ValueError):
            train_adapter.validate_qk_cache_meta(
                {"train": [], "eval": []},
                base_model="LiquidAI/LFM3-Omni-2B",
                n_global=6,
                n_q=16,
                global_layers=[2, 6, 10, 14, 18, 22],
            )
        with self.assertRaises(ValueError):
            train_adapter.validate_qk_cache_meta(
                good_blob,
                base_model="LiquidAI/LFM3-1.7B",
                n_global=6,
                n_q=16,
                global_layers=[2, 6, 10, 14, 18, 22],
            )
        with self.assertRaises(ValueError):
            train_adapter.validate_qk_cache_meta(
                good_blob,
                base_model="LiquidAI/LFM3-Omni-2B",
                n_global=6,
                n_q=16,
                global_layers=[1, 5, 9, 13, 17, 21],
            )

    def test_train_pure_python_keeps_final_weights_without_eval_split(self) -> None:
        _tr, _ev, tr_p, _ev_p = train_adapter.generate_synthetic_examples(
            num_examples=6, items_per_example=8, n_global_layers=2, n_q_heads=2, seed=21
        )
        head = train_adapter.PurePythonSpotlightHead(2, 2, mlp_hidden=4, seed=21)
        init_weights = list(head.head_weights)
        init_bias = head.logit_bias
        ev_before, ev_after = train_adapter.train_pure_python(head, tr_p, [], epochs=5, lr=0.05, seed=21)
        self.assertEqual(ev_before, {})
        self.assertEqual(ev_after, {})
        self.assertTrue(
            head.head_weights != init_weights or head.logit_bias != init_bias,
            "Expected optimizer updates to be preserved when eval_data is empty",
        )
        # hix2-serve must skip eval extraction when held-out split is empty (e.g. --corpus-eval-examples 0).
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "adapters"
            fake_ex = train_adapter.SpotlightExample(
                query="q", items=["a", "b"], hard_labels=[1.0, 0.0], source_id="c0", timestamp=1
            )
            with (
                mock.patch.object(train_adapter.datasets, "load_corpus_v7_examples", return_value=([fake_ex], [], {"bundle_id": "v7"})),
                mock.patch.object(train_adapter.calibrate_heads, "discover_attention_layer", return_value=2),
                mock.patch.object(train_adapter, "extract_pooled_from_hix2_serve", return_value=(tr_p, 2, 2)) as spy_ext,
            ):
                rc = train_adapter.main(
                    [
                        "--backend",
                        "hix2-serve",
                        "--url",
                        "http://127.0.0.1:9999",
                        "--base-model",
                        "Qwen/Qwen4-35B-A3B",
                        "--calib-dir",
                        str(tmp),
                        "--corpus-eval-examples",
                        "0",
                        "--mlp-hidden",
                        "0",
                        "--epochs",
                        "2",
                        "--out-root",
                        str(out_root),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(spy_ext.call_count, 1)

    def test_soft_only_jsonl_skips_hard_negative_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "soft_only.jsonl"
            p.write_text(
                json.dumps(
                    {
                        "id": "distill-1",
                        "query": "find target",
                        "items": ["a", "b", "c"],
                        "soft_scores": [0.05, 0.95, 0.05],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            exs = datasets.load_jsonl_examples(p)
            self.assertEqual(len(exs), 1)
            self.assertTrue(exs[0].meta.get("soft_only"))
            # With soft_only=True, loss/grad must be invariant to alpha (no fabricated hard negatives).
            logits = [0.0, 0.0, 0.0]
            l_a0, g_a0 = train_adapter.compute_bce_and_listnet_grads(
                logits, exs[0].hard_labels, soft_scores=exs[0].soft_scores, soft_only=True, alpha=0.0
            )
            l_a1, g_a1 = train_adapter.compute_bce_and_listnet_grads(
                logits, exs[0].hard_labels, soft_scores=exs[0].soft_scores, soft_only=True, alpha=0.9
            )
            self.assertAlmostEqual(l_a0, l_a1, places=10)
            for a, b in zip(g_a0, g_a1):
                self.assertAlmostEqual(a, b, places=10)
            # Teacher-positive item (index 1) must be pushed upward (negative logit gradient).
            self.assertLess(g_a1[1], 0.0)

        # Singleton SWE JSONL alongside --calib-dir stays in train_ex while corpus supplies eval.
        with tempfile.TemporaryDirectory() as tmp:
            swe_p = Path(tmp) / "one.jsonl"
            swe_p.write_text(
                json.dumps({"id": "c1", "query": "fix", "items": ["a", "b"], "labels": [1, 0], "timestamp": 100}) + "\n",
                encoding="utf-8",
            )
            c_tr = train_adapter.SpotlightExample(query="cq", items=["x", "y"], hard_labels=[1.0, 0.0], source_id="ct")
            c_ev = train_adapter.SpotlightExample(query="cq", items=["x", "y"], hard_labels=[0.0, 1.0], source_id="ce")
            _, _, tr_p, ev_p = train_adapter.generate_synthetic_examples(
                num_examples=4, items_per_example=6, n_global_layers=2, n_q_heads=2, seed=5
            )
            with (
                mock.patch.object(train_adapter.datasets, "load_corpus_v7_examples", return_value=([c_tr], [c_ev], {"bundle_id": "v7"})),
                mock.patch.object(train_adapter.calibrate_heads, "discover_attention_layer", return_value=2),
                mock.patch.object(
                    train_adapter,
                    "extract_pooled_from_hix2_serve",
                    side_effect=[(tr_p, 2, 2), (ev_p, 2, 2)],
                ) as spy_ext,
            ):
                rc = train_adapter.main(
                    [
                        "--backend",
                        "hix2-serve",
                        "--url",
                        "http://127.0.0.1:9999",
                        "--base-model",
                        "Qwen/Qwen4-35B-A3B",
                        "--swe-jsonl",
                        str(swe_p),
                        "--calib-dir",
                        str(tmp),
                        "--mlp-hidden",
                        "0",
                        "--epochs",
                        "1",
                        "--out-root",
                        str(Path(tmp) / "adapters"),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(spy_ext.call_args_list[0].args[1]), 2)
            self.assertEqual(len(spy_ext.call_args_list[1].args[1]), 1)

        # Single-class or soft-only calibration splits must NOT report per_head_calibrated=True.
        head_nc = train_adapter.PurePythonSpotlightHead(2, 2, mlp_hidden=0, seed=5)
        all_neg = train_adapter.PooledExample(
            f_mean=tr_p[0].f_mean,
            f_max=tr_p[0].f_max,
            f_sum=tr_p[0].f_sum,
            f_log=tr_p[0].f_log,
            hard_labels=[0.0] * len(tr_p[0].hard_labels),
            soft_scores=None,
            item_tokens=tr_p[0].item_tokens,
        )
        ok_nc, _ = train_adapter._fit_and_apply_calibration(head_nc, [all_neg], ev_p)
        self.assertFalse(ok_nc)
        soft_only_pe = train_adapter.PooledExample(
            f_mean=tr_p[0].f_mean,
            f_max=tr_p[0].f_max,
            f_sum=tr_p[0].f_sum,
            f_log=tr_p[0].f_log,
            hard_labels=tr_p[0].hard_labels,
            soft_scores=[0.5] * len(tr_p[0].hard_labels),
            item_tokens=tr_p[0].item_tokens,
            soft_only=True,
        )
        ok_so, _ = train_adapter._fit_and_apply_calibration(head_nc, [soft_only_pe], ev_p)
        self.assertFalse(ok_so)

    def test_mistral5_hybrid_layer_pattern_and_hf_torch_fit_cal_reject(self) -> None:
        m5_cfg = {
            "model_type": "mistral5",
            "num_hidden_layers": 72,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "dsa": {"n_heads": 4},
        }
        d_m5 = model_card.derive_arch_from_hf_config(m5_cfg)
        self.assertEqual(d_m5["source"], "hf_config:layer_pattern")
        self.assertEqual(d_m5["global_layers"], [5, 12, 21, 30, 39, 48, 57, 64])
        self.assertEqual(model_card.MODEL_ARCH_PRESETS["mistral5"]["global_layers"], [5, 12, 21, 30, 39, 48, 57, 64])

        # --backend hf-torch --fit-calibration must fail fast rather than silently ignoring the flag.
        with tempfile.TemporaryDirectory() as tmp:
            swe_p = Path(tmp) / "swe.jsonl"
            swe_p.write_text(
                "\n".join(
                    json.dumps({"id": f"e{i}", "query": "q", "items": ["a", "b"], "labels": [1, 0], "timestamp": 100 + i})
                    for i in range(2)
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                train_adapter.main(
                    [
                        "--backend",
                        "hf-torch",
                        "--base-model",
                        "LiquidAI/LFM3-1.7B",
                        "--swe-jsonl",
                        str(swe_p),
                        "--fit-calibration",
                    ]
                )
            self.assertIn("hf-torch", str(ctx.exception))

    def test_soft_only_eval_and_singleton_report_isolation(self) -> None:
        _tr, _ev, tr_p, ev_p = train_adapter.generate_synthetic_examples(
            num_examples=6, items_per_example=8, n_global_layers=2, n_q_heads=2, seed=31
        )
        # Soft-only eval rows yield n_examples == 0.0; final trained weights must NOT be overwritten.
        soft_ev = train_adapter.PooledExample(
            f_mean=ev_p[0].f_mean,
            f_max=ev_p[0].f_max,
            f_sum=ev_p[0].f_sum,
            f_log=ev_p[0].f_log,
            hard_labels=[0.0] * len(ev_p[0].hard_labels),
            soft_scores=[0.1 if i else 0.9 for i in range(len(ev_p[0].hard_labels))],
            item_tokens=ev_p[0].item_tokens,
            soft_only=True,
        )
        head = train_adapter.PurePythonSpotlightHead(2, 2, mlp_hidden=4, seed=31)
        init_w = list(head.head_weights)
        init_b = head.logit_bias
        ev_b, ev_a = train_adapter.train_pure_python(head, tr_p, [soft_ev], epochs=4, lr=0.05, seed=31)
        self.assertEqual(ev_b.get("n_examples", 0.0), 0.0)
        self.assertEqual(ev_a.get("n_examples", 0.0), 0.0)
        self.assertTrue(head.head_weights != init_w or head.logit_bias != init_b)

        # With --fit-calibration and a singleton eval example, sel_eval must NOT contain report_eval.
        args = train_adapter.build_parser().parse_args(
            ["--dry-run", "--mlp-hidden", "0", "--epochs", "2", "--fit-calibration"]
        )
        singleton_eval = [ev_p[0]]
        with mock.patch.object(train_adapter, "train_pure_python", wraps=train_adapter.train_pure_python) as spy:
            train_adapter._run_pure_python_training(args, 2, 2, tr_p, singleton_eval)
        self.assertEqual([p.source_id for p in spy.call_args.args[2]], [p.source_id for p in tr_p])


if __name__ == "__main__":
    unittest.main(verbosity=2)
