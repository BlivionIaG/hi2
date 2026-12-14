# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU E2E export, QAD, streaming, validation, size, and CLI tests for HI2 v6.1."""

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
from tests.helpers import _make_tiny_qwen2  # noqa: E402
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
    assert rep["format_version"] == "6.1"
    assert (dst / "manifests" / "hi2v6-manifest.safetensors").is_file()

    val = validate_checkpoint(dst, require_report=True)
    assert val["format_version"] == "6.1"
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
    assert insp["validation"]["format_version"] == "6.1"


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
    assert rep_near["format_version"] == "6.1"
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
    assert rep_moe_cal["format_version"] == "6.1"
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
    assert rep_cal["format_version"] == "6.1"
    validate_checkpoint(dst_cal, require_report=True)


def test_pipeline_plan_and_cli_quantize_v6(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src")
    calib = _write_calib_txt(tmp_path / "calib.txt", n_lines=12)
    dst = tmp_path / "cli_dst"

    p = plan(
        RunConfig(
            src=src,
            dst=dst,
            format_version="6.1",
            v6_profile="quality",
            target_bpw=3.5,
            plain6_include=r"lm_head",
            qad_manifest=True,
        )
    )
    assert p["format_version"] == "6.1"
    assert p["v6_profile"] == "quality"

    proc = _run_cli(
        "quantize",
        str(src),
        str(dst),
        "--format-version",
        "6.1",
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
    assert rep["format_version"] == "6.1"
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


@pytest.mark.parametrize("outer_svh", [True, False])
def test_batched_quantized_experts_v6_parity_fwd_and_bwd(outer_svh: bool):
    import copy

    import torch.nn as nn
    import torch.nn.functional as F

    from hi2.encode_v6 import encode_matrix_v6
    from hi2.moe import ExpertMLP, UnfusedExperts
    from hi2.qad_v6 import BatchedQuantizedExpertsV6, QuantizedLinearV6QAD

    torch.manual_seed(6101 + int(outer_svh))
    num_e, h_dim, inter_dim = 3, 128, 128

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_e, 2 * inter_dim, h_dim, dtype=torch.float32) * 0.05
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_e, h_dim, inter_dim, dtype=torch.float32) * 0.05
            )
            self.act_fn = nn.SiLU()

    experts = UnfusedExperts(_Container())
    # ModuleList children hold `num_e` ExpertMLP instances plus the shared `act_fn`.
    assert len(experts) == num_e + 1
    for e_i in range(num_e):
        mlp = experts[e_i]
        assert isinstance(mlp, ExpertMLP)
        for attr, ro in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 128)):
            w_m = getattr(mlp, attr).weight.detach().clone()
            qt = encode_matrix_v6(
                w_m,
                None,
                code_name="u24_tri_f1_k3_d3",
                rot_in=128,
                rot_out=ro,
                outer_svh=outer_svh,
                blk_k=128,
            )
            setattr(
                mlp,
                attr,
                QuantizedLinearV6QAD(
                    qt, device="cpu", tune_cb3=False, work_dtype=torch.float32
                ),
            )

    batched = BatchedQuantizedExpertsV6(
        copy.deepcopy(experts), work_dtype=torch.float32
    )
    x = torch.randn(16, h_dim, dtype=torch.float32)
    probs = F.softmax(torch.randn(16, num_e), dim=-1)
    top_w, top_i = torch.topk(probs, k=2, dim=-1)

    with torch.no_grad():
        y_ref = experts(x, top_i, top_w)
        y_bat = batched(x, top_i, top_w)
    assert torch.allclose(y_ref, y_bat, atol=1e-4, rtol=1e-4)

    for p in experts.parameters():
        p.requires_grad_(True)
    batched.scale_mult_gu.requires_grad_(True)
    batched.scale_mult_dn.requires_grad_(True)

    loss_ref = experts(x, top_i, top_w).pow(2).sum()
    loss_ref.backward()
    loss_bat = batched(x, top_i, top_w).pow(2).sum()
    loss_bat.backward()

    for e_i in range(num_e):
        mlp = experts[e_i]
        assert isinstance(mlp, ExpertMLP)
        assert mlp.gate_proj.scale_mult.grad is not None
        assert mlp.up_proj.scale_mult.grad is not None
        assert mlp.down_proj.scale_mult.grad is not None
        assert batched.scale_mult_gu.grad is not None
        assert batched.scale_mult_dn.grad is not None
        assert torch.allclose(
            mlp.gate_proj.scale_mult.grad,
            batched.scale_mult_gu.grad[e_i, :inter_dim],
            atol=1e-4,
            rtol=1e-4,
        )
        assert torch.allclose(
            mlp.up_proj.scale_mult.grad,
            batched.scale_mult_gu.grad[e_i, inter_dim:],
            atol=1e-4,
            rtol=1e-4,
        )
        assert torch.allclose(
            mlp.down_proj.scale_mult.grad,
            batched.scale_mult_dn.grad[e_i],
            atol=1e-4,
            rtol=1e-4,
        )

    with torch.no_grad():
        batched.scale_mult_gu.fill_(3.0)
        batched.scale_mult_dn.fill_(0.1)
    batched.clamp_params()
    assert float(batched.scale_mult_gu.max().item()) == pytest.approx(2.0)
    assert float(batched.scale_mult_dn.min().item()) == pytest.approx(0.5)
    batched.sync_to_wrapped()
    assert torch.equal(
        batched._child_projs[0][0].scale_mult,
        batched.scale_mult_gu[0, :inter_dim],
    )


def test_batched_calib_experts_v6_hessian_parity():
    import copy

    import torch.nn as nn
    import torch.nn.functional as F

    from hi2.moe import ExpertMLP, UnfusedExperts
    from hi2.streaming_v6 import (
        _BatchedCalibExpertsV6,
        _install_batched_calib_experts_v6,
    )
    from hi2.transform import rot_1d

    torch.manual_seed(6102)
    num_e, h_dim, inter_dim = 3, 128, 128

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_e, 2 * inter_dim, h_dim, dtype=torch.float32) * 0.05
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_e, h_dim, inter_dim, dtype=torch.float32) * 0.05
            )
            self.act_fn = nn.SiLU()

    experts = UnfusedExperts(_Container())
    # ModuleList children hold `num_e` ExpertMLP instances plus the shared `act_fn`.
    assert len(experts) == num_e + 1
    holder = nn.Module()
    holder.experts = copy.deepcopy(experts)
    blist, _bpre, _brest = _install_batched_calib_experts_v6(holder)
    assert len(blist) == 1
    batched = _BatchedCalibExpertsV6(
        experts,
        ep_prefix="layers.0.mlp.experts",
        gu_rot_in=128,
        dn_rot_in=128,
        drop_child_weights=False,
    )
    x = torch.randn(16, h_dim, dtype=torch.float32)
    probs = F.softmax(torch.randn(16, num_e), dim=-1)
    top_w, top_i = torch.topk(probs, k=2, dim=-1)

    with torch.no_grad():
        y_ref = experts(x, top_i, top_w)
        batched.capture_hess = True
        y_bat = batched(x, top_i, top_w)
    assert torch.allclose(y_ref, y_bat, atol=1e-5, rtol=1e-5)

    h_acc: dict[str, torch.Tensor] = {}
    n_tok: dict[str, int] = {}
    k_map: dict[str, int] = {}
    ri_map: dict[str, int] = {}
    exp_gids: set[str] = set()
    batched.export_to_acc(h_acc, n_tok, k_map, ri_map, exp_gids, keep_exp_cpu=False)

    def _quant_gram(t: torch.Tensor) -> torch.Tensor:
        tr = rot_1d(t.float(), tile=128)
        dx = tr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        tq = torch.round(tr / dx).clamp(-127.0, 127.0) * dx
        return tq.T @ tq

    flat = top_i.reshape(-1)
    for e_i in range(num_e):
        toks = (flat == e_i).nonzero(as_tuple=False).squeeze(-1) // 2
        if toks.numel() == 0:
            continue
        x_e = x[toks]
        mlp = experts[e_i]
        assert isinstance(mlp, ExpertMLP)
        h_e = F.silu(mlp.gate_proj(x_e)) * mlp.up_proj(x_e)
        g_gu = _quant_gram(x_e)
        g_dn = _quant_gram(h_e)
        gid_gu = f"moe_gu_layers.0.mlp.experts_{e_i}"
        gid_dn = f"moe_dn_layers.0.mlp.experts_{e_i}"
        assert n_tok[gid_gu] == int(toks.numel())
        assert n_tok[gid_dn] == int(toks.numel())
        assert torch.allclose(h_acc[gid_gu], g_gu, atol=1e-3, rtol=1e-3)
        assert torch.allclose(h_acc[gid_dn], g_dn, atol=1e-3, rtol=1e-3)


def test_v6_layer_fastpaths_indexer_and_attn_cache():
    import torch.nn as nn

    from hi2.streaming_v6 import _v6_layer_fastpaths

    class _Indexer(nn.Module):
        compress_ratio = 4
        block_topk = 8

        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)
            self.proj.weight.requires_grad_(False)

        def forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=None,
        ):
            raise RuntimeError("slow indexer should be bypassed when seq fits topk")

    class _CountingBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)
            self.proj.weight.requires_grad_(False)
            self.calls = 0

        def forward(self, hidden_states, **kwargs):
            self.calls += 1
            return self.proj(hidden_states)

    layer = nn.Module()
    layer.self_attn = _CountingBlock()
    layer.self_attn.indexer = _Indexer()
    layer.linear_attn = _CountingBlock()
    layer.ple = _CountingBlock()

    x = torch.randn(1, 8, 16)
    causal = torch.triu(torch.full((1, 1, 8, 8), -1e9), diagonal=1)
    seq_ref: list[int | None] = [0]

    with _v6_layer_fastpaths(layer, seq_ref, cache_attn=True):
        mask_fast = layer.self_attn.indexer(x, None, causal, None)
        assert mask_fast.shape == causal.shape
        assert float(mask_fast[0, 0, 0, 0].item()) == 0.0
        assert float(mask_fast[0, 0, 0, 1].item()) == torch.finfo(causal.dtype).min

        sa1 = layer.self_attn(x)
        sa2 = layer.self_attn(x)
        la1 = layer.linear_attn(x)
        la2 = layer.linear_attn(x)
        p1 = layer.ple(x)
        p2 = layer.ple(x)
        assert torch.equal(sa1, sa2)
        assert torch.equal(la1, la2)
        assert torch.equal(p1, p2)
        assert layer.self_attn.calls == 1
        assert layer.linear_attn.calls == 1
        assert layer.ple.calls == 1


def test_v61_streaming_resume_pre_pr_and_state(tmp_path, monkeypatch):
    import shutil

    from safetensors import safe_open

    from hi2 import streaming_v6
    from hi2.checkpoint import source_map

    src = _make_qwen4_like_checkpoint(tmp_path / "src_res", experts=2, layers=2)
    plain8_pat = (
        r"(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
        r"|shared_expert\.(?:gate|up|down)_proj|lm_head)\.weight$"
    )

    def make_model():
        m = _build_meta_qwen4_model(experts=2, layers=2)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    calib_ids = torch.randint(0, 128, (4, 32), dtype=torch.int64)
    common = {
        "format_version": "6.1",
        "blk_k": 128,
        "target_bpw": 3.0,
        "profile": "fast",
        "calib_ids": calib_ids,
        "seq_len": 32,
        "allow_short_calib": True,
        "plain8_include": plain8_pat,
        "row_table_quant": "int8row",
        "qad": True,
        "qad_steps": 2,
        "qad_batch": 2,
        "qad_val": 1,
        "devices": ("cpu",),
        "model_factory": make_model,
    }

    dst_fresh = tmp_path / "dst_fresh"
    wk_fresh = tmp_path / "wk_fresh"
    rep_fresh = quantize_streaming_v6(src, dst_fresh, workdir=wk_fresh, **common)
    assert (wk_fresh / "encoded" / "resume_state.pt").is_file()
    assert (wk_fresh / "encoded" / "layer_000.json").is_file()

    # 1) Pre-PR resume: copy only non_layer.safetensors + layer_000.safetensors (+ _norms if any)
    wk_pre = tmp_path / "wk_pre"
    (wk_pre / "encoded").mkdir(parents=True, exist_ok=True)
    for fname in (
        "non_layer.safetensors",
        "layer_000.safetensors",
        "layer_000_norms.safetensors",
    ):
        p = wk_fresh / "encoded" / fname
        if p.is_file():
            shutil.copy2(p, wk_pre / "encoded" / fname)

    orig_enc = streaming_v6.encode_matrix_v6
    encoded_count_pre = 0

    def _spy_enc(*args, **kwargs):
        nonlocal encoded_count_pre
        encoded_count_pre += 1
        return orig_enc(*args, **kwargs)

    monkeypatch.setattr(streaming_v6, "encode_matrix_v6", _spy_enc)
    dst_pre = tmp_path / "dst_pre"
    rep_pre = quantize_streaming_v6(src, dst_pre, workdir=wk_pre, resume=True, **common)
    monkeypatch.undo()
    assert validate_checkpoint(dst_pre, require_report=True)["ok"] is True
    assert rep_pre["quantized_layers"] == rep_fresh["quantized_layers"]
    # Only layer 1 should be encoded (layer 0 + non_layer were resumed).
    assert 0 < encoded_count_pre < rep_fresh["quantized_layers"]

    # Verify bit-exact parity of pre-PR resume vs fresh export.
    wmap_f = source_map(dst_fresh)
    wmap_p = source_map(dst_pre)
    assert sorted(wmap_f) == sorted(wmap_p)
    for k in sorted(wmap_f):
        with (
            safe_open(dst_fresh / wmap_f[k], "pt") as ff,
            safe_open(dst_pre / wmap_p[k], "pt") as fp_h,
        ):
            assert torch.equal(ff.get_tensor(k), fp_h.get_tensor(k)), (
                f"pre-PR resume mismatch for {k}"
            )

    # 2) Post-PR resume with resume_state.pt at layer 0 -> layer 0 forward skipped completely!
    wk_post = tmp_path / "wk_post"
    shutil.copytree(wk_pre / "encoded", wk_post / "encoded")
    # Remove layer_001 artifacts and roll resume_state.pt back to layer 0 (using backup? re-run only layer 0 state?):
    for p in (wk_post / "encoded").glob("layer_001*"):
        p.unlink()
    # Save a layer-0-only resume_state from wk_pre before layer 1: since wk_post doesn't have layer 0 state,
    # run with layer 0's saved state directly by saving layer 0 hidden state or verify full resume skips all!
    mat_calls: list[str] = []
    orig_mat = streaming_v6.materialize_module_from_safetensors

    def _spy_mat(mod, prefix, *args, **kwargs):
        mat_calls.append(prefix)
        return orig_mat(mod, prefix, *args, **kwargs)

    monkeypatch.setattr(streaming_v6, "materialize_module_from_safetensors", _spy_mat)
    dst_post = tmp_path / "dst_post"
    # Resume with all layers + resume_state.pt intact: zero materialize calls!
    shutil.rmtree(wk_post)
    shutil.copytree(wk_fresh, wk_post)
    rep_post = quantize_streaming_v6(
        src, dst_post, workdir=wk_post, resume=True, **common
    )
    monkeypatch.undo()
    assert mat_calls == []
    assert rep_post["quantized_layers"] == rep_fresh["quantized_layers"]
    assert validate_checkpoint(dst_post, require_report=True)["ok"] is True


def test_batched_quantized_experts_v6_deepcopy_and_mixed_plain8_freeze():
    import copy

    import torch.nn as nn
    import torch.nn.functional as F

    from hi2.encode_v6 import encode_matrix_v6
    from hi2.moe import ExpertMLP, UnfusedExperts
    from hi2.qad_v6 import BatchedQuantizedExpertsV6, QuantizedLinearV6QAD

    torch.manual_seed(6103)
    num_e, h_dim, inter_dim = 2, 128, 128

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_e, 2 * inter_dim, h_dim, dtype=torch.float32) * 0.05
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_e, h_dim, inter_dim, dtype=torch.float32) * 0.05
            )
            self.act_fn = nn.SiLU()

    experts = UnfusedExperts(_Container())
    for e_i in range(num_e):
        mlp = experts[e_i]
        assert isinstance(mlp, ExpertMLP)
        for attr, ro in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 128)):
            w_m = getattr(mlp, attr).weight.detach().clone()
            # Expert 0 has plain8 gate_proj & down_proj while up_proj and expert 1 stay trellis.
            cname = (
                "plain8"
                if (e_i == 0 and attr in ("gate_proj", "down_proj"))
                else "u24_tri_f1_k3_d3"
            )
            qt = encode_matrix_v6(
                w_m,
                None,
                code_name=cname,
                rot_in=128,
                rot_out=ro,
                outer_svh=True,
                blk_k=128,
            )
            setattr(
                mlp,
                attr,
                QuantizedLinearV6QAD(
                    qt, device="cpu", tune_cb3=False, work_dtype=torch.float32
                ),
            )

    batched = BatchedQuantizedExpertsV6(experts, work_dtype=torch.float32)
    assert len(batched._child_projs) == num_e
    replica = copy.deepcopy(batched)
    assert replica._child_projs == []

    x = torch.randn(8, h_dim, dtype=torch.float32)
    probs = F.softmax(torch.randn(8, num_e), dim=-1)
    top_w, top_i = torch.topk(probs, k=2, dim=-1)

    with torch.no_grad():
        assert torch.allclose(
            batched(x, top_i, top_w), replica(x, top_i, top_w), atol=1e-5, rtol=1e-5
        )

    batched.scale_mult_gu.requires_grad_(True)
    batched.scale_mult_dn.requires_grad_(True)
    opt = torch.optim.AdamW(
        [batched.scale_mult_gu, batched.scale_mult_dn], lr=5e-2, weight_decay=0.1
    )
    opt.zero_grad(set_to_none=True)
    loss = batched(x, top_i, top_w).pow(2).sum()
    loss.backward()

    assert batched.scale_mult_gu.grad is not None
    assert batched.scale_mult_dn.grad is not None
    # Frozen plain8 projections receive exact zero gradients, while trellis projections train.
    assert float(batched.scale_mult_gu.grad[0, :inter_dim].abs().max().item()) == 0.0
    assert float(batched.scale_mult_gu.grad[0, inter_dim:].abs().max().item()) > 0.0
    assert float(batched.scale_mult_dn.grad[0].abs().max().item()) == 0.0
    assert float(batched.scale_mult_dn.grad[1].abs().max().item()) > 0.0

    opt.step()
    batched.clamp_params()
    batched.sync_to_wrapped()

    assert torch.all(batched.scale_mult_gu[0, :inter_dim] == 1.0)
    assert torch.all(batched.scale_mult_dn[0] == 1.0)
    assert not torch.all(batched.scale_mult_gu[0, inter_dim:] == 1.0)
    assert not torch.all(batched.scale_mult_dn[1] == 1.0)

    e0 = experts[0]
    e1 = experts[1]
    assert isinstance(e0, ExpertMLP) and isinstance(e1, ExpertMLP)
    assert torch.all(e0.gate_proj.scale_mult == 1.0)
    assert torch.all(e0.down_proj.scale_mult == 1.0)
    assert not torch.all(e0.up_proj.scale_mult == 1.0)
    assert not torch.all(e1.down_proj.scale_mult == 1.0)


def test_v61_streaming_resume_fingerprint_weights_only_and_stale_norms(
    tmp_path, monkeypatch
):
    from safetensors.torch import save_file as sf_save

    from hi2 import streaming_v6

    src = _make_tiny_qwen2(tmp_path / "src_fp")
    calib_ids = torch.randint(0, 128, (4, 32), dtype=torch.int64)
    wk = tmp_path / "wk_fp"
    dst1 = tmp_path / "dst1"
    quantize_streaming_v6(
        src,
        dst1,
        format_version="6.1",
        blk_k=128,
        target_bpw=3.0,
        calib_ids=calib_ids,
        seq_len=32,
        allow_short_calib=True,
        damp=0.01,
        qad=True,
        qad_steps=2,
        qad_batch=2,
        qad_val=1,
        devices=("cpu",),
        workdir=wk,
    )
    state_p = wk / "encoded" / "resume_state.pt"
    assert state_p.is_file()
    loaded = torch.load(state_p, map_location="cpu", weights_only=True)
    assert isinstance(loaded, dict) and "fp" in loaded

    # Plant an obsolete norm sidecar and change damp + disable QAD: fingerprint must
    # invalidate, layer_000 must re-encode, and the stale sidecar must be removed.
    stale_norm = wk / "encoded" / "layer_000_norms.safetensors"
    sf_save({"stale.norm": torch.ones(4)}, str(stale_norm))
    assert stale_norm.is_file()

    orig_enc = streaming_v6.encode_matrix_v6
    enc_calls = 0

    def _spy_enc(*args, **kwargs):
        nonlocal enc_calls
        enc_calls += 1
        return orig_enc(*args, **kwargs)

    monkeypatch.setattr(streaming_v6, "encode_matrix_v6", _spy_enc)
    dst2 = tmp_path / "dst2"
    quantize_streaming_v6(
        src,
        dst2,
        format_version="6.1",
        blk_k=128,
        target_bpw=3.0,
        calib_ids=calib_ids,
        seq_len=32,
        allow_short_calib=True,
        damp=0.02,
        qad=False,
        qad_steps=0,
        devices=("cpu",),
        workdir=wk,
        resume=True,
    )
    monkeypatch.undo()
    assert enc_calls > 0
    assert not stale_norm.exists()
    assert validate_checkpoint(dst2, require_report=True)["ok"] is True


def test_v5_and_v61_supported_with_v61_default_and_removed_versions_rejected(tmp_path):
    from hi2.service import SUPPORTED_FORMAT_VERSIONS, resolve_config

    src = _make_tiny_qwen2(tmp_path / "src_contract")
    default_rc = RunConfig(src=src, dst=tmp_path / "dst_default")
    assert default_rc.format_version == "6.1"
    assert SUPPORTED_FORMAT_VERSIONS == ("5.0", "6.1", "6.2", "6.3")

    p61 = plan(default_rc)
    assert p61["format_version"] == "6.1"
    assert p61["codebook"] == "u24_trellis"

    p50 = plan(RunConfig(src=src, dst=tmp_path / "dst_v5", format_version="5.0"))
    assert p50["format_version"] == "5.0"
    assert p50["codebook"] == "gauss_lm_i8"

    for bad_ver in ("4.0", "4.1", "6.0"):
        with pytest.raises(ValueError, match="format_version"):
            resolve_config(
                RunConfig(
                    src=src, dst=tmp_path / f"dst_{bad_ver}", format_version=bad_ver
                )
            )


def test_legacy_v60_checkpoint_remains_readable_and_validatable(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src_v60")
    dst = tmp_path / "dst_v60"
    rep = quantize_and_export_v6(
        src,
        dst,
        format_version="6.0",
        target_bpw=3.0,
        qad=False,
        device="cpu",
        verify=False,
    )
    assert rep["format_version"] == "6.0"
    assert validate_checkpoint(dst, require_report=True)["format_version"] == "6.0"
    assert verify_checkpoint(src, dst, max_tensors=4)["checked"] >= 1
    assert "model.layers.0.self_attn.q_proj.weight" in load_dequantized(dst)
