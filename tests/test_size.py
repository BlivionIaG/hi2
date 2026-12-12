# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""``hi2 size`` (CPU): the byte accounting equals the sizes of the tensors on disk, the
weight counts match the tensor shapes, and both expert layouts give the same linear
totals."""

import json
import math

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from hi2.encode_v5 import encode_rows_v5  # noqa: E402
from hi2.format_v5 import (  # noqa: E402
    ROW_GROUP_V5,
    assemble_v5,
    build_stack_v5,
    to_tensors_v5,
)
from hi2.size import GROUPS, format_report, size_report  # noqa: E402
from hi2.transform import rot_1d  # noqa: E402


def _make_v5_tensor(r: int, k: int, nbits: int, col_scale: torch.Tensor, seed: int):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(r, k, generator=g) * 0.05
    enc = encode_rows_v5(rot_1d(w / col_scale), torch.ones(k), nbits)
    g_r = math.ceil(r / ROW_GROUP_V5)
    return assemble_v5(
        [(torch.arange(r), enc.codes, enc.row_scale)],
        torch.full((g_r,), nbits, dtype=torch.uint8),
        r,
        k,
        col_scale=col_scale,
    )


def _write_v5_bundle(d, *, layers=2, experts=4, stacked=False):
    d.mkdir(parents=True, exist_ok=True)
    raw: dict[str, torch.Tensor] = {}
    k = 128
    for li in range(layers):
        raw[f"model.layers.{li}.input_layernorm.weight"] = torch.ones(
            k, dtype=torch.float16
        )
        cs_q = torch.ones(k, dtype=torch.float16)
        t_q = _make_v5_tensor(32, k, 4, cs_q, seed=li * 100 + 1)
        raw.update(to_tensors_v5(t_q, f"model.layers.{li}.self_attn.q_proj"))

        gu_parts = []
        dn_parts = []
        for ei in range(experts):
            cs = torch.ones(k, dtype=torch.float16) * (1.0 + 0.01 * ei)
            nb = 2 if ei % 2 == 0 else 3
            t_g = _make_v5_tensor(64, k, nb, cs.clone(), seed=li * 100 + ei * 10 + 2)
            t_u = _make_v5_tensor(64, k, nb, cs.clone(), seed=li * 100 + ei * 10 + 3)
            t_d = _make_v5_tensor(128, k, 4, cs.clone(), seed=li * 100 + ei * 10 + 4)
            if stacked:
                gu_parts.append([t_g, t_u])
                dn_parts.append([t_d])
            else:
                pre = f"model.layers.{li}.mlp.experts.{ei}"
                raw.update(to_tensors_v5(t_g, f"{pre}.gate_proj"))
                raw.update(to_tensors_v5(t_u, f"{pre}.up_proj"))
                raw.update(to_tensors_v5(t_d, f"{pre}.down_proj"))
        if stacked:
            pre = f"model.layers.{li}.mlp.experts"
            for fld, val in build_stack_v5(gu_parts).items():
                raw[f"{pre}.gate_up.hi2v5_{fld}"] = val
            for fld, val in build_stack_v5(dn_parts).items():
                raw[f"{pre}.down.hi2v5_{fld}"] = val

    save_file(raw, str(d / "model.safetensors"))
    (d / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "hi2",
                    "format_version": "5.0",
                    "codebook": "gauss_lm_i8",
                    "moe_layout": "stacked" if stacked else "per-expert",
                }
            }
        )
    )
    (d / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": dict.fromkeys(raw, "model.safetensors"),
            }
        )
    )


def _tensor_bytes(d):
    from safetensors import safe_open

    from hi2.checkpoint import weight_map

    wmap = weight_map(d)
    out = {}
    for sh in sorted(set(wmap.values())):
        with safe_open(d / sh, "pt") as f:
            for k in f.keys():  # noqa: SIM118
                t = f.get_tensor(k)
                out[k] = t.numel() * t.element_size()
    return out


def test_bytes_add_up_to_the_tensors_on_disk(tmp_path):
    d = tmp_path / "pe"
    _write_v5_bundle(d)
    rep = size_report(d)
    on_disk = _tensor_bytes(d)
    assert rep["tensor_bytes"] == sum(on_disk.values())
    hi2 = sum(v for k, v in on_disk.items() if ".hi2v5_" in k)
    assert rep["linears"]["bytes"] == hi2
    assert sum(rep["linears"]["by_field"].values()) == hi2
    assert set(rep["linears"]["by_field"]) == set(GROUPS)
    assert rep["dense_bytes"] == rep["tensor_bytes"] - hi2
    assert rep["layout"] == "per-expert"


def test_weight_counts_and_precision_shares(tmp_path):
    d = tmp_path / "pe"
    _write_v5_bundle(d, layers=2, experts=4)
    rep = size_report(d)
    # per layer: 4 experts x (gate 64x128, up 64x128, down 128x128) + q_proj 32x128
    per_layer = 4 * (64 * 128 + 64 * 128 + 128 * 128) + 32 * 128
    assert rep["linears"]["weights"] == 2 * per_layer
    share = rep["linears"]["precision_share"]
    assert set(share) <= {"INT2", "INT3", "INT4"}
    assert sum(share.values()) == pytest.approx(1.0)
    lin = rep["linears"]
    assert lin["bpw"] == pytest.approx(8 * lin["bytes"] / lin["weights"])
    assert sum(lin["bpw_by_field"].values()) == pytest.approx(lin["bpw"])


def test_stacked_layout_counts_the_same_weights(tmp_path):
    d, s = tmp_path / "pe", tmp_path / "st"
    _write_v5_bundle(d, stacked=False)
    _write_v5_bundle(s, stacked=True)
    a, b = size_report(d), size_report(s)
    assert b["layout"] == "stacked"
    assert a["linears"]["weights"] == b["linears"]["weights"]
    assert a["linears"]["precision_share"] == b["linears"]["precision_share"]
    for g in ("codes", "row constants"):
        assert a["linears"]["by_field"][g] == b["linears"]["by_field"][g]
    # a stack keeps one smoothing vector per expert across gate and up
    assert (
        b["linears"]["by_field"]["smoothing vector"]
        < a["linears"]["by_field"]["smoothing vector"]
    )
    assert b["linears"]["bytes"] < a["linears"]["bytes"]
    assert b["tensor_bytes"] == sum(_tensor_bytes(s).values())


def test_groupings_and_text(tmp_path):
    d = tmp_path / "pe"
    _write_v5_bundle(d)
    kinds = size_report(d, by="kind")["rows"]
    assert "mlp.experts.*.gate_proj" in kinds and "self_attn.q_proj" in kinds
    assert set(size_report(d, by="layer")["rows"]) == {"0", "1"}
    assert len(size_report(d, by="tensor")["rows"]) > len(kinds)
    text = format_report(size_report(d), top=3)
    assert "Quantized linears" in text and "more (use --top)" in text


def test_source_ratio(tmp_path):
    d = tmp_path / "pe"
    _write_v5_bundle(d)
    src = tmp_path / "src"
    src.mkdir()
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": torch.zeros(1000, 1000).half()},
        str(src / "model.safetensors"),
        metadata={"format": "pt"},
    )
    rep = size_report(d, src)
    assert rep["source"]["tensor_bytes"] == 2_000_000
    assert rep["source"]["ratio"] == pytest.approx(2_000_000 / rep["tensor_bytes"])
