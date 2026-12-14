import json

import torch
from safetensors.torch import save_file

from hi2.checkpoint import load_dequantized
from hi2.hi4 import (
    dequantize_activations_hi4,
    dequantize_hi4,
    pack_int4,
    quantize_activations_hi4,
    quantize_matrix_hi4,
    to_tensors_hi4,
    unpack_int4,
)
from hi2.transform import rot_1d, unrot_1d


def _sqnr(x, y):
    return float(10.0 * torch.log10(x.square().sum() / (x - y).square().sum()))


def test_pack_roundtrip():
    q = torch.randint(-8, 8, (3, 64), dtype=torch.int8)
    w = pack_int4(q)
    assert w.shape == (3, 8) and w.dtype == torch.int32
    assert torch.equal(unpack_int4(w, 64), q)


def test_hi4_quality_and_qad():
    torch.manual_seed(0)
    w = torch.randn(16, 256)
    rtn = quantize_matrix_hi4(w, gptq=False, lwc=False, qad=False)
    qad = quantize_matrix_hi4(w, gptq=False, lwc=True, qad=True)
    d_rtn = unrot_1d(dequantize_hi4(rtn), tile=128)
    d_qad = unrot_1d(dequantize_hi4(qad), tile=128)
    assert d_qad.shape == w.shape and torch.isfinite(d_qad).all()
    assert _sqnr(w, d_qad) > _sqnr(w, d_rtn) + 0.5


def test_hi4_gptq_runs():
    torch.manual_seed(1)
    w = torch.randn(16, 256)
    a = torch.randn(64, 256)
    h = (a.T @ a) / 64.0
    t = quantize_matrix_hi4(w, h, gptq=True, lwc=True, qad=True)
    d = unrot_1d(dequantize_hi4(t), tile=128)
    assert d.shape == w.shape and torch.isfinite(d).all()
    assert t.rot_signs.shape == (2, 128)
    assert set(t.rot_signs.unique().tolist()) <= {-1, 1}


def test_hi4_act_order_and_group_sizes():
    torch.manual_seed(2)
    w = torch.randn(24, 256)
    a = torch.randn(64, 256)
    h = (a.T @ a) / 64.0
    for group in (32, 16):
        t = quantize_matrix_hi4(
            w, h, group=group, act_order=True, escape_rows=0, escape_cols=0
        )
        assert t.group_scale.shape == (24, 256 // group)
        d = unrot_1d(dequantize_hi4(t), tile=128)
        assert d.shape == w.shape and torch.isfinite(d).all()


def test_hi4_escapes_roundtrip_and_gain():
    torch.manual_seed(3)
    w = torch.randn(32, 256)
    base = quantize_matrix_hi4(w, None, gptq=False, lwc=True, qad=True)
    esc = quantize_matrix_hi4(
        w, None, gptq=False, lwc=True, qad=True, escape_rows=4, escape_cols=8
    )
    assert esc.esc_rows.shape == (4,)
    assert esc.esc_weight8.shape == (4, 256)
    assert esc.esc_cols.shape == (8,)
    assert esc.esc_col_weight8.shape == (32, 8)
    assert esc.esc_col_scale.shape == (8,)
    # Escaped rows are stored as int8 in esc_weight8, sorted by index.
    assert esc.esc_rows.tolist() == sorted(esc.esc_rows.tolist())
    assert int(esc.esc_weight8.abs().max()) <= 127
    d_base = dequantize_hi4(base)
    d_esc = dequantize_hi4(esc)
    assert d_esc.shape == w.shape and torch.isfinite(d_esc).all()

    def sq(x, y):
        return float(10.0 * torch.log10(x.square().sum() / (x - y).square().sum()))

    assert sq(w, d_esc) > sq(w, d_base)
    # Column escapes are applied only to non-escaped rows.
    rows = set(esc.esc_rows.tolist())
    col_w = esc.esc_col_weight8.float() * esc.esc_col_scale.float()[None, :]
    for r in rows:
        assert torch.count_nonzero(col_w[r]) == 0
    d_no_col = dequantize_hi4(esc, include_col_escapes=False)
    cols = esc.esc_cols.long()
    for r in range(32):
        if r not in rows:
            assert torch.count_nonzero(d_no_col[r, cols]) == 0
    keys = set(to_tensors_hi4(esc, "m").keys())
    assert "m.hi4_esc_rows" in keys and "m.hi4_esc_cols" in keys


def test_load_dequantized_hi4(tmp_path):
    torch.manual_seed(5)
    w = torch.randn(16, 256)
    t = quantize_matrix_hi4(
        w, None, gptq=False, lwc=True, qad=True, escape_rows=2, escape_cols=4
    )
    tensors = to_tensors_hi4(t, "m")
    tensors["keep.weight"] = torch.randn(2, 2)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "hi4",
                    "version": "hi4-v0",
                    "rotation": "had",
                }
            }
        )
    )
    save_file(tensors, str(tmp_path / "model.safetensors"))
    state = load_dequantized(tmp_path)
    expected = unrot_1d(dequantize_hi4(t), tile=128).float()
    assert torch.equal(state["m.weight"], expected)
    assert "keep.weight" in state and state["keep.weight"].shape == (2, 2)


def test_hi4_activation_qad():
    torch.manual_seed(4)
    x = rot_1d(torch.randn(32, 256), tile=128)
    for group in (32, 16):
        q0, s0, z0 = quantize_activations_hi4(x, group=group, qad=False)
        q1, s1, z1 = quantize_activations_hi4(x, group=group, qad=True)
        assert q1.shape == x.shape and q1.dtype == torch.int8
        assert int(q1.min()) >= -8 and int(q1.max()) <= 7
        assert s1.shape == (32, 256 // group)
        r0 = dequantize_activations_hi4(q0, s0, z0, group=group)
        r1 = dequantize_activations_hi4(q1, s1, z1, group=group)
        mse0 = float((x - r0).square().mean())
        mse1 = float((x - r1).square().mean())
        assert mse1 <= mse0 + 1e-12
