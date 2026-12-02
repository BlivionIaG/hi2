# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Stacked MoE layout for HI2 v4.1 (CPU): stack/split and restack are lossless."""

import json

import pytest
import torch

pytest.importorskip("safetensors")

from hi2.encode_v4 import encode_rows_v4  # noqa: E402
from hi2.format_v4 import (  # noqa: E402
    STACK_MARK_V4,
    HI2V4Checkpoint,
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    dequantize_v4,
    split_stack_v4,
    to_tensors_v4,
)
from hi2.stack import restack  # noqa: E402

K, N, H, E = 128, 128, 128, 5


def _mixed(
    r: int, k: int, seed: int, col_scale: torch.Tensor | None = None
) -> HI2V4Tensor:
    """A tensor with per-row INT2/INT3/INT4 encoded via HI2 v4.1."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(r, k, generator=g)
    nbits = torch.tensor([2, 3, 4], dtype=torch.uint8)[
        torch.randint(0, 3, (r,), generator=g)
    ]
    pieces = []
    for nb in (2, 3, 4):
        rows = (nbits == nb).nonzero().flatten()
        if rows.numel():
            enc = encode_rows_v4(w[rows], torch.ones(k), nb, "gauss_lm")
            pieces.append((rows, enc.codes, enc.row_scale))
    return assemble_v4(pieces, nbits, k, col_scale=col_scale)


def _expert(e: int, k: int = K, rows=(N, N), smooth: bool = True):
    g = torch.Generator().manual_seed(100 + e)
    cs = (torch.rand(k, generator=g) + 0.5).half() if smooth else None
    return [
        _mixed(r, k, 10 * e + i, None if cs is None else cs.clone())
        for i, r in enumerate(rows)
    ]


def _same(a: HI2V4Tensor, b: HI2V4Tensor) -> bool:
    for f in ("codes", "code_off", "row_scale", "row_nbits"):
        x, y = getattr(a, f), getattr(b, f)
        if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
            return False
    if (a.col_scale is None) != (b.col_scale is None):
        return False
    if a.col_scale is not None and (
        a.col_scale.dtype != b.col_scale.dtype
        or not torch.equal(a.col_scale, b.col_scale)
    ):
        return False
    return a.shape == b.shape and a.codebook == b.codebook


def test_stack_v4_invariants_and_byte_exact_split():
    experts = [_expert(e) for e in range(E)]
    d = build_stack_v4(experts)
    r = 2 * N * E
    assert d["codes"].dtype == torch.int32 and d["codes"].dim() == 1
    for off in ("code_off", STACK_MARK_V4):
        assert d[off].dtype == torch.int32
    assert d["row_scale"].shape == (r,) and d["row_scale"].dtype == torch.float16
    assert d["row_nbits"].shape == (r,) and d["row_nbits"].dtype == torch.uint8
    assert d["col_scale"].shape == (E, K) and d["col_scale"].dtype == torch.float16
    assert d[STACK_MARK_V4].tolist() == list(range(0, r + 1, N))

    back = split_stack_v4(d, 2)
    for e in range(E):
        for p in range(2):
            assert _same(back[e][p], experts[e][p]), (e, p)
            assert torch.equal(dequantize_v4(back[e][p]), dequantize_v4(experts[e][p]))


def test_down_stack_v4_and_unsmoothed():
    experts = [_expert(e, k=N, rows=(H,), smooth=False) for e in range(3)]
    d = build_stack_v4(experts)
    assert "col_scale" not in d
    assert d[STACK_MARK_V4].tolist() == [0, H, 2 * H, 3 * H]
    for e, (t,) in enumerate(split_stack_v4(d, 1)):
        assert _same(t, experts[e][0])


def test_unstackable_v4_groups_are_rejected():
    ex = [_expert(e, rows=(64, 64)) for e in range(2)]
    bad = [list(x) for x in ex]
    bad[1][1] = _mixed(64, K, 7, col_scale=ex[1][0].col_scale + 0.1)
    with pytest.raises(ValueError, match="smoothing"):
        build_stack_v4(bad)
    mixed = [_expert(0, rows=(64, 64)), _expert(1, rows=(64, 64), smooth=False)]
    with pytest.raises(ValueError, match="smoothing"):
        build_stack_v4(mixed)
    with pytest.raises(ValueError, match="K="):
        build_stack_v4([_expert(0, rows=(64, 64)), _expert(1, k=256, rows=(64, 64))])


def _write_per_expert(d, layers=2, experts=4, unstackable_layer=None):
    """A hand-made per-expert HI2 v4.1 checkpoint over two shards."""
    from safetensors.torch import save_file

    d.mkdir(parents=True)
    shards = [{}, {}]
    report = {}
    for li in range(layers):
        pre = f"model.layers.{li}.mlp.experts"
        for e in range(experts):
            smooth = not (li == unstackable_layer and e == 1)
            gate, up = _expert(10 * li + e, rows=(64, 64), smooth=smooth)
            (down,) = _expert(50 + 10 * li + e, k=N, rows=(H,), smooth=True)
            sh = 0 if li == 0 or e < experts // 2 else 1
            for proj, t in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
                base = f"{pre}.{e}.{proj}"
                shards[sh].update(to_tensors_v4(t, base))
                report[base + ".weight"] = {"bpw": 3.5}
        q = _mixed(32, H, 900 + li)
        shards[li % 2].update(to_tensors_v4(q, f"model.layers.{li}.self_attn.q_proj"))
        shards[li % 2][f"model.layers.{li}.mlp.gate.weight"] = torch.randn(
            experts, H
        ).half()
    wmap = {}
    for i, s in enumerate(shards):
        name = f"model-0000{i + 1}-of-00002.safetensors"
        save_file(s, str(d / name), metadata={"format": "pt"})
        wmap.update(dict.fromkeys(s, name))
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap})
    )
    (d / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "hi2",
                    "format_version": "4.1",
                    "codebook": "gauss_lm",
                    "moe_layout": "per-expert",
                }
            }
        )
    )
    (d / "hi2v4_report.json").write_text(
        json.dumps({"quantized_layers": len(report), "summary": {}, "tensors": report})
    )
    (d / "tokenizer.json").write_text("{}")
    return wmap


def _all_tensors(d):
    from safetensors import safe_open

    from hi2.checkpoint import weight_map

    out = {}
    wmap = weight_map(d)
    for sh in sorted(set(wmap.values())):
        with safe_open(d / sh, "pt") as f:
            for k in f.keys():  # noqa: SIM118
                out[k] = f.get_tensor(k)
    return out


def test_checkpoint_restack_v4_both_ways(tmp_path):
    from hi2.checkpoint import load_dequantized, weight_map

    src = tmp_path / "pe"
    _write_per_expert(src)
    st = tmp_path / "st"
    info = restack(src, st, "stacked", log=lambda *_: None)
    assert info["stacks"] == 4
    assert info["before"]["tensors"] == 2 * 4 * 3 * 5 + 2 * 4 + 2
    assert info["after"]["tensors"] == 2 * 2 * 6 + 2 * 4 + 2
    wmap = weight_map(st)
    for li in range(2):
        pre = f"model.layers.{li}.mlp.experts"
        assert (
            wmap[f"{pre}.gate_up.hi2v4_codes"]
            == wmap[f"{pre}.down.hi2v4_{STACK_MARK_V4}"]
        )
        assert not any(k.startswith(f"{pre}.0.") for k in wmap)
    qc = json.loads((st / "config.json").read_text())["quantization_config"]
    assert qc["moe_layout"] == "stacked"
    assert qc["moe_stacks"] == {
        "down": ["down_proj"],
        "gate_up": ["gate_proj", "up_proj"],
    }
    assert (
        json.loads((st / "hi2v4_report.json").read_text())["summary"]["moe_layout"]
        == "stacked"
    )
    assert (st / "tokenizer.json").exists()
    ck_a, ck_b = HI2V4Checkpoint(src), HI2V4Checkpoint(st)
    assert set(ck_a.logical()) == set(ck_b.logical())
    for base in ck_a.logical():
        assert _same(ck_a.get(base), ck_b.get(base)), base
    da, db = load_dequantized(src), load_dequantized(st)
    assert da.keys() == db.keys()
    for k in da:
        assert da[k].dtype == db[k].dtype and torch.equal(da[k], db[k]), k

    back = tmp_path / "back"
    restack(st, back, "per-expert", log=lambda *_: None)
    ta, tb = _all_tensors(src), _all_tensors(back)
    assert ta.keys() == tb.keys()
    for k in ta:
        assert ta[k].dtype == tb[k].dtype and ta[k].shape == tb[k].shape, k
        assert torch.equal(ta[k], tb[k]), k
    assert (
        "moe_stacks"
        not in json.loads((back / "config.json").read_text())["quantization_config"]
    )
    with pytest.raises(SystemExit):
        restack(src, st, "stacked", log=lambda *_: None)


class _KeyCounting:
    """A safetensors file that counts how often its whole key list is copied."""

    calls = 0

    def __init__(self, f):
        self._f = f

    def keys(self):
        type(self).calls += 1
        return self._f.keys()

    def __getattr__(self, name):
        return getattr(self._f, name)

    def __enter__(self):
        self._f.__enter__()
        return self

    def __exit__(self, *exc):
        return self._f.__exit__(*exc)


def test_restack_copies_the_key_list_once_per_shard(tmp_path, monkeypatch):
    import safetensors

    src = tmp_path / "pe"
    _write_per_expert(src)
    real = safetensors.safe_open
    monkeypatch.setattr(
        safetensors, "safe_open", lambda *a, **k: _KeyCounting(real(*a, **k))
    )
    _KeyCounting.calls = 0
    restack(src, tmp_path / "st", "stacked", log=lambda *_: None)
    assert 0 < _KeyCounting.calls <= 3 * 2
    _KeyCounting.calls = 0
    restack(tmp_path / "st", tmp_path / "back", "per-expert", log=lambda *_: None)
    assert 0 < _KeyCounting.calls <= 3 * 2


def test_unstackable_v4_group_stays_per_expert(tmp_path):
    from hi2.checkpoint import load_dequantized, weight_map

    src = tmp_path / "pe"
    _write_per_expert(src, unstackable_layer=1)
    st = tmp_path / "st"
    msgs = []
    info = restack(src, st, "stacked", log=msgs.append)
    assert info["stacks"] == 3
    assert any("layers.1.mlp.experts.gate_up kept per expert" in m for m in msgs)
    wmap = weight_map(st)
    assert "model.layers.1.mlp.experts.1.gate_proj.hi2v4_codes" in wmap
    assert "model.layers.1.mlp.experts.down.hi2v4_part_off" in wmap
    da, db = load_dequantized(src), load_dequantized(st)
    assert all(torch.equal(da[k], db[k]) for k in da)
