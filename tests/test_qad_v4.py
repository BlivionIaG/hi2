# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU tests for HI2 v4.0 QAD (FakeQuantLinearV4, ScaleLinearV4, layer-wise QAD, final_kl_v4)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from hi2.encode_v4 import quantize_linear_v4
from hi2.format_v4 import dequantize_stored_v4, dequantize_v4
from hi2.hessian import HessianStats
from hi2.qad import make_config, train_layer
from hi2.qad_v4 import FakeQuantLinearV4, ScaleLinearV4, final_kl_v4


def _x(t: int = 512, k: int = 128, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(k, k, generator=g) * 0.1 + torch.eye(k)
    return (torch.randn(t, k, generator=g) @ mix) * torch.exp(
        0.4 * torch.randn(1, k, generator=g)
    )


def _w(r: int, k: int, seed: int = 1, include_zero_row: bool = False) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(r, k, generator=g) * 0.05
    w = w * torch.exp(0.4 * torch.randn(r, 1, generator=g))
    if include_zero_row and r > 0:
        w[0].zero_()
    return w


def _ptq_v4(
    w: torch.Tensor,
    x: torch.Tensor,
    codebook: str = "gauss_lm",
    smooth: float = 0.0,
    use_gptq: bool = True,
):
    r, k = w.shape
    hs = HessianStats(k)
    hs.update(x)
    sigma = hs.mean() if use_gptq else None
    col_scale = None
    if smooth > 0:
        d = hs.mean().diagonal().float().clamp_min(1e-12)
        col_scale = (d / d.log().mean().exp()).pow(smooth / 2.0).clamp(0.05, 20.0).to(torch.float16)
    row_nbits = torch.tensor([2, 3, 4] * (r // 3 + 1), dtype=torch.uint8)[:r]
    return quantize_linear_v4(
        w,
        row_nbits=row_nbits,
        codebook=codebook,
        col_scale=col_scale,
        sigma=sigma,
    )


def _perturb_v4(fq: FakeQuantLinearV4, seed: int = 7) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        fq.latent.add_(0.05 * torch.randn(fq.latent.shape, generator=g))
        for grp in fq.groups:
            grp.scale_mult.add_(0.1 * torch.randn(grp.scale_mult.shape, generator=g))
    fq.project()


@pytest.mark.parametrize("codebook", ["gauss_lm", "uniform_sym"])
@pytest.mark.parametrize("smooth", [0.0, 0.5])
@pytest.mark.parametrize("units", ["abs", "step"])
@pytest.mark.parametrize("use_gptq", [False, True])
def test_ptq_init_reproduces_v4_tensor_bit_exact(codebook, smooth, units, use_gptq):
    w, x = _w(36, 128, include_zero_row=True), _x()
    t0 = _ptq_v4(w, x, codebook=codebook, smooth=smooth, use_gptq=use_gptq)
    fq = FakeQuantLinearV4(w, t0, init="ptq", units=units)
    t1 = fq.export()
    assert torch.equal(t1.codes, t0.codes)
    assert torch.equal(t1.row_scale, t0.row_scale)
    assert torch.equal(t1.row_nbits, t0.row_nbits)
    assert torch.equal(dequantize_stored_v4(t1), dequantize_stored_v4(t0))
    ref = dequantize_v4(t0).float()
    got = fq().detach()
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max() <= 1e-5 * ref.abs().max()


@pytest.mark.parametrize("smooth", [0.0, 0.5])
@pytest.mark.parametrize("units", ["abs", "step"])
def test_fake_quant_v4_forward_equals_export_after_perturbation(smooth, units):
    w, x = _w(36, 128, include_zero_row=True), _x()
    t0 = _ptq_v4(w, x, smooth=smooth)
    for init in ("ptq", "weights"):
        fq = FakeQuantLinearV4(w, t0, init=init, units=units)
        _perturb_v4(fq)
        t = fq.export()
        assert torch.equal(dequantize_stored_v4(t), fq.stored(False).double())
        assert torch.equal(dequantize_stored_v4(t), fq.stored(True).detach().double())
        ref = dequantize_v4(t).float()
        got = fq().detach()
        assert (got - ref).abs().max() <= 1e-5 * ref.abs().max()
        assert torch.equal(t.row_nbits, t0.row_nbits)


@pytest.mark.parametrize("units", ["abs", "step"])
def test_ste_gradients_v4_finite_and_nonzero(units):
    w, x = _w(36, 128, include_zero_row=True), _x()
    t0 = _ptq_v4(w, x)
    fq = FakeQuantLinearV4(w, t0, init="weights", units=units)
    xb = x[:128]
    loss = ((xb @ fq().T - xb @ w.T) ** 2).mean()
    loss.backward()
    assert torch.isfinite(fq.latent.grad).all() and fq.latent.grad.abs().sum() > 0
    for grp in fq.groups:
        g = grp.scale_mult.grad
        assert g is not None and torch.isfinite(g).all()
    assert sum(grp.scale_mult.grad.abs().sum() for grp in fq.groups) > 0


class _MLP(nn.Module):
    def __init__(self, k: int = 128, h: int = 256, seed: int = 5):
        super().__init__()
        self.up = nn.Linear(k, h, bias=False)
        self.down = nn.Linear(h, k, bias=False)
        with torch.no_grad():
            self.up.weight.copy_(_w(h, k, seed))
            self.down.weight.copy_(_w(k, h, seed + 1))

    def forward(self, x):
        return x + self.down(F.silu(self.up(x)))


def test_qad_v4_layerwise_reduces_output_error_vs_ptq():
    torch.manual_seed(0)
    layer = _MLP()
    xs = [_x(256, 128, seed=10 + i).unsqueeze(0) for i in range(10)]
    with torch.no_grad():
        ys = [layer(x) for x in xs]
    xc = torch.cat([x[0] for x in xs], dim=0)
    hu = HessianStats(128)
    hu.update(xc)
    hd = HessianStats(256)
    hd.update(F.silu(layer.up(xc)))

    t_up = _ptq_v4(layer.up.weight.detach(), xc, use_gptq=True)
    t_dn = _ptq_v4(layer.down.weight.detach(), F.silu(layer.up(xc)), use_gptq=True)
    fq = {
        "up": FakeQuantLinearV4(layer.up.weight.detach(), t_up, init="weights", units="step"),
        "down": FakeQuantLinearV4(layer.down.weight.detach(), t_dn, init="weights", units="step"),
    }
    fb = {
        "up": FakeQuantLinearV4(dequantize_v4(t_up).float(), t_up, init="ptq", units="abs"),
        "down": FakeQuantLinearV4(dequantize_v4(t_dn).float(), t_dn, init="ptq", units="abs"),
    }
    qc = make_config(
        "default",
        {"steps": 40, "batch": 2, "val": 2, "lr_w": 0.01, "lr_p": 1e-3, "seed": 2},
    )
    info = train_layer(
        layer,
        fq,
        xs,
        ys,
        list(range(8)),
        [8, 9],
        {},
        qc,
        torch.device("cpu"),
        lambda *_: None,
        fallback=fb,
    )
    assert info["val_after"] < info["val_before"]
    assert info["kept"] in ("best", "trained")
    for name, mod in fq.items():
        t = mod.export()
        assert (dequantize_v4(t).float() - mod().detach()).abs().max() <= 1e-4


def test_scale_linear_v4_exact_parity_and_gradients():
    w, x = _w(36, 128, include_zero_row=True), _x()
    t0 = _ptq_v4(w, x, smooth=0.5)
    bias = torch.randn(36) * 0.02
    sl = ScaleLinearV4(t0, bias)
    xb = x[:32]
    ref = F.linear(xb, dequantize_v4(t0).float(), bias)
    got = sl(xb)
    assert (got - ref).abs().max() <= 1e-5 * ref.abs().max().clamp_min(1.0)
    (got ** 2).mean().backward()
    for p in sl.scale_mult:
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert sum(p.grad.abs().sum() for p in sl.scale_mult) > 0
    with torch.no_grad():
        for p in sl.scale_mult:
            p.add_(0.05)
        sl.project()
    t1 = sl.export()
    assert torch.equal(t1.codes, t0.codes)
    ref2 = F.linear(xb, dequantize_v4(t1).float(), bias)
    assert (sl(xb).detach() - ref2).abs().max() <= 1e-5 * ref2.abs().max().clamp_min(1.0)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 128, hid: int = 256, seed: int = 0):
        super().__init__()
        self.input_layernorm = _RMSNorm(dim)
        self.up = nn.Linear(dim, hid, bias=False)
        self.down = nn.Linear(hid, dim, bias=False)
        with torch.no_grad():
            self.up.weight.copy_(_w(hid, dim, seed))
            self.down.weight.copy_(_w(dim, hid, seed + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.silu(self.up(self.input_layernorm(x))))


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 128):
        super().__init__()
        torch.manual_seed(11)
        self.embed = nn.Embedding(vocab, dim)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(dim, 256, 1), _TinyBlock(dim, 256, 3)])
        self.model.norm = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for lay in self.model.layers:
            h = lay(h)
        return self.lm_head(self.model.norm(h))


def test_final_kl_v4_reduces_kl_on_tiny_lm():
    torch.manual_seed(0)
    lm = _TinyLM()
    ids = torch.randint(0, 64, (6, 32))
    x = torch.randn(128, 128) * 0.3
    xh = torch.randn(128, 256) * 0.3
    tensors = {}
    for li, lay in enumerate(lm.model.layers):
        tensors[f"model.layers.{li}.up.weight"] = _ptq_v4(lay.up.weight.detach(), x, use_gptq=False)
        tensors[f"model.layers.{li}.down.weight"] = _ptq_v4(lay.down.weight.detach(), xh, use_gptq=False)

    qc = make_config(
        "default",
        {
            "final_kl": 12,
            "final_batch": 2,
            "final_lr_p": 0.05,
            "final_lr_norm": 1e-3,
            "final_evals": 3,
            "seed": 0,
        },
    )
    out_t, out_d, info = final_kl_v4(
        lm,
        ids,
        [0, 1, 2, 3],
        [4, 5],
        tensors,
        {},
        qc,
        [torch.device("cpu")],
        lambda n: n,
        log=lambda *_: None,
    )
    assert info["val_after"] < info["val_before"]
    for k in tensors:
        assert torch.equal(out_t[k].codes, tensors[k].codes)
    assert out_d
