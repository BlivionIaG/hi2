# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU E2E export, QAD, streaming, validation, size, and CLI tests for HI2 v6.0."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from hi2.checkpoint import (
    export_dense,
    load_dequantized,
    validate_checkpoint,
    verify_checkpoint,
)  # noqa: E402
from hi2.export_v6 import quantize_and_export_v6  # noqa: E402
from hi2.pipeline import RunConfig, plan  # noqa: E402
from hi2.service import inspect_artifact  # noqa: E402
from hi2.size import size_report  # noqa: E402
from hi2.streaming_v6 import quantize_streaming_v6  # noqa: E402
from tests.test_export_v4 import _make_tiny_qwen2  # noqa: E402
from tests.test_streaming_v5 import (  # noqa: E402
    _build_meta_qwen4_model,
    _make_qwen4_like_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "hi2", *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _write_calib_txt(path: Path, n_lines: int = 16) -> Path:
    line = " ".join(f"tok{3 + (i % 64)}" for i in range(40))
    path.write_text("\n".join(line for _ in range(n_lines)) + "\n")
    return path


def test_in_memory_export_v6_qad_manifest_plain6_plain8_row_table(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src")
    calib = _write_calib_txt(tmp_path / "calib.txt", n_lines=16)
    dst = tmp_path / "dst"

    rep = quantize_and_export_v6(
        src,
        dst,
        target_bpw=3.0,
        profile="fast",
        calib_path=calib,
        calib_seqs=4,
        seq_len=32,
        allow_short_calib=True,
        plain6_include=r"lm_head",
        plain8_include=r"v_proj",
        row_table_quant="int8row",
        qad=True,
        qad_steps=2,
        qad_batch=1,
        qad_manifest=True,
        device="cpu",
        verify=True,
    )
    assert rep["format_version"] == "6.0"
    assert (dst / "manifests" / "hi2v6-manifest.safetensors").is_file()

    val = validate_checkpoint(dst, require_report=True)
    assert val["format_version"] == "6.0"
    ver = verify_checkpoint(src, dst, max_tensors=8)
    assert ver["checked"] >= 1

    dense = load_dequantized(dst)
    assert "model.layers.0.self_attn.q_proj.weight" in dense
    assert "lm_head.weight" in dense
    assert torch.isfinite(dense["model.layers.0.self_attn.v_proj.weight"]).all()

    dense_dir = tmp_path / "dense_out"
    export_dense(src, dst, dense_dir)
    assert (dense_dir / "config.json").is_file()

    sr = size_report(dst)
    assert sr["linears"]["bytes"] > 0
    insp = inspect_artifact(dst)
    assert insp["validation"]["format_version"] == "6.0"


def test_streaming_v6_moe_nearest_and_calibrated(tmp_path):
    src = _make_qwen4_like_checkpoint(tmp_path / "moe_src", experts=2, layers=1)
    dst_near = tmp_path / "moe_v6_near"
    rep_near = quantize_streaming_v6(
        src,
        dst_near,
        target_bpw=2.0,
        profile="quality",
        plain6_include=r"lm_head",
        row_table_quant="int8row",
        qad=False,
        devices=("cpu",),
        workdir=tmp_path / "work_near",
    )
    assert rep_near["format_version"] == "6.0"
    validate_checkpoint(dst_near, require_report=True)
    verify_checkpoint(src, dst_near, max_tensors=8)

    # Also test calibrated MoE streaming (with routed token mismatch between hidden_q and hidden_c) + tier6_include
    def make_model():
        m = _build_meta_qwen4_model(experts=2, layers=1)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    calib_moe_ids = torch.randint(0, 128, (4, 32), dtype=torch.int64)
    dst_moe_cal = tmp_path / "moe_v6_cal"
    rep_moe_cal = quantize_streaming_v6(
        src,
        dst_moe_cal,
        target_bpw=4.0,
        profile="quality",
        calib_ids=calib_moe_ids,
        seq_len=32,
        allow_short_calib=True,
        tier6_include=r"(self_attn|linear_attn)",
        plain8_include=r"lm_head",
        row_table_quant="int8row",
        qad=False,
        devices=("cpu",),
        workdir=tmp_path / "work_moe_cal",
        model_factory=make_model,
    )
    assert rep_moe_cal["format_version"] == "6.0"
    assert "u24_p4sum_f4" in rep_moe_cal["quantization_config"]["requires"]
    assert "plain8" in rep_moe_cal["quantization_config"]["requires"]
    validate_checkpoint(dst_moe_cal, require_report=True)
    verify_checkpoint(src, dst_moe_cal, max_tensors=8)

    # Also test calibrated dense streaming with short QAD on tiny llama.
    dense_src = _make_tiny_qwen2(tmp_path / "dense_src")
    calib = _write_calib_txt(tmp_path / "calib_stream.txt", n_lines=16)
    dst_cal = tmp_path / "dense_v6_cal"
    rep_cal = quantize_streaming_v6(
        dense_src,
        dst_cal,
        target_bpw=6.0,
        calib_path=calib,
        calib_seqs=2,
        seq_len=32,
        allow_short_calib=True,
        qad=True,
        qad_steps=2,
        devices=("cpu",),
        workdir=tmp_path / "work_cal",
    )
    assert rep_cal["format_version"] == "6.0"
    validate_checkpoint(dst_cal, require_report=True)


def test_pipeline_plan_and_cli_quantize_v6(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src")
    calib = _write_calib_txt(tmp_path / "calib.txt", n_lines=12)
    dst = tmp_path / "cli_dst"

    p = plan(
        RunConfig(
            src=src,
            dst=dst,
            format_version="6.0",
            v6_profile="quality",
            target_bpw=3.5,
            plain6_include=r"lm_head",
            qad_manifest=True,
        )
    )
    assert p["format_version"] == "6.0"
    assert p["v6_profile"] == "quality"

    proc = _run_cli(
        "quantize",
        str(src),
        str(dst),
        "--format-version",
        "6.0",
        "--target-bpw",
        "3.0",
        "--v6-profile",
        "fast",
        "--devices",
        "cpu",
        "--calib",
        str(calib),
        "--calib-seqs",
        "2",
        "--seq-len",
        "32",
        "--allow-short-calib",
        "--no-qad",
        "--qad-manifest",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["status"] == "ok"

    val_proc = _run_cli("validate", str(dst), "--json")
    assert val_proc.returncode == 0, val_proc.stderr
    assert json.loads(val_proc.stdout)["status"] == "ok"

    size_proc = _run_cli("size", str(dst), "--json")
    assert size_proc.returncode == 0, size_proc.stderr
    assert json.loads(size_proc.stdout)["status"] == "ok"


def test_is_eligible_v6_hard_excludes_indexer_and_gdn_ab():
    import regex as re

    from hi2.checkpoint import DEFAULT_EXCLUDE
    from hi2.export_v6 import is_eligible_v6

    default_ex = re.compile(DEFAULT_EXCLUDE)
    t6 = re.compile(
        r"\.(self_attn|linear_attn)\..*\.weight$|\.(shared_expert)\..*\.weight$"
    )
    p6 = re.compile(r"\.self_attn\.indexer\.")
    p8 = re.compile(r"(^|\.)lm_head\.weight$")

    assert not is_eligible_v6(
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        (640, 2048),
        torch.bfloat16,
        None,
        default_ex,
        plain6_include=p6,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert not is_eligible_v6(
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        (32, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert not is_eligible_v6(
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        (32, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert not is_eligible_v6(
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        (16, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert is_eligible_v6(
        "model.language_model.layers.3.self_attn.q_proj.weight",
        (2048, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert is_eligible_v6(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        (2048, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert is_eligible_v6(
        "lm_head.weight",
        (2048, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=p8,
    )
    assert not is_eligible_v6(
        "lm_head.weight",
        (2048, 2048),
        torch.bfloat16,
        None,
        default_ex,
        tier6_include=t6,
        plain8_include=None,
    )


def test_streaming_v6_qad_validation_rollback_and_report(tmp_path, monkeypatch):
    from safetensors import safe_open

    from hi2.checkpoint import source_map
    from hi2.qad_v6 import QuantizedLinearV6QAD

    src = _make_tiny_qwen2(tmp_path / "src_qad")
    calib = _write_calib_txt(tmp_path / "calib_qad.txt", n_lines=16)
    dst_noqad = tmp_path / "dst_noqad"
    dst_qad = tmp_path / "dst_qad"

    quantize_streaming_v6(
        src,
        dst_noqad,
        target_bpw=4.0,
        calib_path=calib,
        calib_seqs=6,
        seq_len=32,
        allow_short_calib=True,
        qad=False,
        devices=("cpu",),
        workdir=tmp_path / "wk_noqad",
    )

    qad_checked_updates = 0
    orig_to_updated = QuantizedLinearV6QAD.to_updated_v6_tensor

    def _spy_to_updated(self):
        nonlocal qad_checked_updates
        updated = orig_to_updated(self)
        assert torch.equal(updated.codes, self._base_tensor.codes)
        qad_checked_updates += 1
        return updated

    monkeypatch.setattr(QuantizedLinearV6QAD, "to_updated_v6_tensor", _spy_to_updated)

    rep = quantize_streaming_v6(
        src,
        dst_qad,
        target_bpw=4.0,
        calib_path=calib,
        calib_seqs=6,
        seq_len=32,
        allow_short_calib=True,
        qad=True,
        qad_steps=4,
        qad_batch=2,
        qad_val=2,
        devices=("cpu",),
        workdir=tmp_path / "wk_qad",
    )
    assert rep["format_version"] == "6.0"
    qad_rep = rep["qad"]
    assert qad_rep["enabled"] is True
    assert qad_rep["qad_steps"] == 4
    assert qad_rep["qad_batch"] == 2
    assert qad_rep["qad_val"] == 2
    assert qad_rep["qad_seqs"] == 6
    assert qad_rep["improved_layers"] + qad_rep["kept_layers"] == len(qad_rep["layers"])
    assert len(qad_rep["layers"]) >= 1
    if qad_rep["improved_layers"] > 0:
        assert qad_checked_updates > 0
    for lmeta in qad_rep["layers"].values():
        assert lmeta["base_val_mse"] is not None and lmeta["post_val_mse"] is not None
        if lmeta["accepted"]:
            assert lmeta["post_val_mse"] < lmeta["base_val_mse"]

    # Frozen bitstream codes must stay identical within each layer (spy above).
    # Across runs, layer 0 sees identical inputs so all layer-0 codes must match
    # qad=False; downstream layers only match when layer 0 QAD was rolled back
    # because closed-loop propagation feeds QAD-updated layer outputs forward.
    idx_n = source_map(dst_noqad)
    idx_q = source_map(dst_qad)
    code_keys = sorted(k for k in idx_n if k.endswith(".hi2v6_codes"))
    assert code_keys == sorted(k for k in idx_q if k.endswith(".hi2v6_codes"))
    assert any(k.startswith("model.layers.0.") for k in code_keys)
    layer0_accepted = bool(
        qad_rep["layers"].get("layer_000", {}).get("accepted", False)
    )
    for k in code_keys:
        if not k.startswith("model.layers.0.") and layer0_accepted:
            continue
        with (
            safe_open(dst_noqad / idx_n[k], "pt") as fn,
            safe_open(dst_qad / idx_q[k], "pt") as fq,
        ):
            assert torch.equal(fn.get_tensor(k), fq.get_tensor(k)), (
                f"codes mutated for {k}"
            )

    val = validate_checkpoint(dst_qad, require_report=True)
    assert val["ok"] is True


def test_v61_streaming_blk128_qad_and_expert_protect(tmp_path):
    from safetensors import safe_open

    from hi2.checkpoint import source_map
    from hi2.format_v6 import code_spec_v6

    src = _make_qwen4_like_checkpoint(tmp_path / "moe_v61_src", experts=4, layers=1)
    dst = tmp_path / "moe_v61_dst"

    def make_model():
        m = _build_meta_qwen4_model(experts=4, layers=1)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    calib_ids = torch.randint(0, 128, (4, 32), dtype=torch.int64)
    rep = quantize_streaming_v6(
        src,
        dst,
        format_version="6.1",
        blk_k=128,
        target_bpw=2.0,
        moe_down_bpw=3.0,
        expert_protect_frac=0.25,
        expert_protect_bpw=4.0,
        profile="quality",
        calib_ids=calib_ids,
        seq_len=32,
        allow_short_calib=True,
        qad=True,
        qad_steps=2,
        qad_batch=2,
        qad_val=2,
        devices=("cpu",),
        workdir=tmp_path / "wk_v61",
        model_factory=make_model,
    )
    assert rep["format_version"] == "6.1"
    assert rep["quantization_config"]["blk_k"] == 128
    assert rep["quantization_config"]["moe_down_bpw"] == 3.0
    assert rep["quantization_config"]["expert_protect_frac"] == 0.25

    val = validate_checkpoint(dst, require_report=True)
    assert val["format_version"] == "6.1"
    ver = verify_checkpoint(src, dst, max_tensors=8)
    assert ver["checked"] >= 1

    # Confirm blk_scale emitted & promoted expert received 4.0 bpw codes while bulk got 2.0/3.0
    wmap = source_map(dst)
    assert any(k.endswith(".hi2v6_blk_scale") for k in wmap)
    gu_cids_key = next(k for k in wmap if k.endswith(".gate_up.hi2v6_tile_code_id"))
    with safe_open(dst / wmap[gu_cids_key], "pt") as f:
        cids = f.get_tensor(gu_cids_key).unique().tolist()
    bpws = {code_spec_v6(int(c)).bpw for c in cids}
    assert 2.0 in bpws and 4.0 in bpws

    size_proc = _run_cli("size", str(dst), "--json")
    assert size_proc.returncode == 0, size_proc.stderr
    assert json.loads(size_proc.stdout)["status"] == "ok"


def test_cli_quantize_and_verify_spec_v61(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src_cli_61")
    calib = _write_calib_txt(tmp_path / "calib61.txt", n_lines=12)
    dst = tmp_path / "dst_cli_61"
    proc = _run_cli(
        "quantize",
        str(src),
        str(dst),
        "--format-version",
        "6.1",
        "--target-bpw",
        "3.0",
        "--v6-profile",
        "quality",
        "--devices",
        "cpu",
        "--calib",
        str(calib),
        "--calib-seqs",
        "2",
        "--seq-len",
        "32",
        "--allow-short-calib",
        "--qad-steps",
        "2",
        "--qad-batch",
        "1",
        "--qad-val",
        "1",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["format_version"] == "6.1"
    vproc = _run_cli("verify-spec", "--checkpoint", str(dst), "--json")
    assert vproc.returncode == 0, vproc.stderr
    vres = json.loads(vproc.stdout)
    assert vres["format_version"] == "6.1"


def test_v61_streaming_stacked_moe_down_protect_mixed_cb3(tmp_path):
    """Regression: protected stacked down_proj mixing 3.75/4.75 bpw must not raise on cb3_a."""
    src = _make_qwen4_like_checkpoint(tmp_path / "moe_cb3_src", experts=4, layers=1)
    dst = tmp_path / "moe_cb3_dst"

    def make_model():
        m = _build_meta_qwen4_model(experts=4, layers=1)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    calib_ids = torch.randint(0, 128, (4, 32), dtype=torch.int64)
    rep = quantize_streaming_v6(
        src,
        dst,
        format_version="6.1",
        blk_k=128,
        target_bpw=3.25,
        moe_down_bpw=3.75,
        expert_protect_frac=0.5,
        expert_protect_bpw=3.75,
        profile="quality",
        calib_ids=calib_ids,
        seq_len=32,
        allow_short_calib=True,
        qad=True,
        qad_steps=2,
        qad_batch=2,
        qad_val=2,
        devices=("cpu",),
        workdir=tmp_path / "wk_cb3",
        model_factory=make_model,
    )
    assert rep["format_version"] == "6.1"
    val = validate_checkpoint(dst, require_report=True)
    assert val["format_version"] == "6.1"
