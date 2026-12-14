import torch

from hi2.hi4 import dequantize_hi4, pack_int4, quantize_matrix_hi4, unpack_int4
from hi2.transform import unrot_1d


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
