# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Hessian second moments, inverse Cholesky factors, and HI2 v5 1D FWHT-128 GPTQ."""

import math

import pytest
import torch

from hi2.encode_v5 import (
    encode_rows_v5,
    encode_rows_v5_gptq,
    transform_sigma_v5,
)
from hi2.format_v5 import ROW_GROUP_V5, assemble_v5, dequantize_v5
from hi2.hessian import HessianStats, inverse_factor
from hi2.transform import TILE, rot_1d


def _correlated(t=4000, k=TILE, seed=0):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(k, k, generator=g) * 0.15 + torch.eye(k)
    x = torch.randn(t, k, generator=g) @ mix
    x *= torch.exp(0.5 * torch.randn(1, k, generator=g))
    return x


def _dequant(enc, nbits: int, k: int, smooth: torch.Tensor | None = None):
    rows = torch.arange(enc.codes.shape[0])
    g_r = math.ceil(enc.codes.shape[0] / ROW_GROUP_V5)
    qt = assemble_v5(
        [(rows, enc.codes, enc.row_scale)],
        torch.full((g_r,), nbits, dtype=torch.uint8),
        enc.codes.shape[0],
        k,
        col_scale=smooth,
    )
    return dequantize_v5(qt)


def test_hessian_stats_match_direct_second_moment():
    x = _correlated(1000, TILE)
    st = HessianStats(TILE)
    st.update(x[:300])
    st.update(x[300:])
    assert st.n == 1000
    assert torch.allclose(st.mean(), x.T @ x / 1000, rtol=1e-4, atol=1e-4)
    other = HessianStats(TILE)
    other.update(x[:500])
    rest = HessianStats(TILE)
    rest.update(x[500:])
    rest.merge(other)
    assert torch.allclose(rest.mean(), x.T @ x / 1000, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("smooth", [False, True])
def test_transform_sigma_v5_equals_covariance_of_rot_1d_activation(smooth):
    x = _correlated(2000, TILE)
    s = (torch.rand(TILE) * 2 + 0.5).to(torch.float16) if smooth else None
    xt = rot_1d(x / s.float() if smooth else x)
    want = xt.T @ xt / x.shape[0]
    got = transform_sigma_v5(x.T @ x / x.shape[0], s)
    assert torch.allclose(got, want, rtol=1e-3, atol=1e-3 * want.abs().max())


def test_inverse_factor_inverts_and_survives_a_singular_matrix():
    x = _correlated(500, 32)
    hs = x.T @ x / 500
    u = inverse_factor(hs, 0.01)
    hinv = u.T @ u
    damped = hs + 0.01 * hs.diagonal().mean() * torch.eye(32)
    assert torch.allclose(hinv @ damped, torch.eye(32), atol=1e-3)
    singular = torch.zeros(16, 16)
    singular[0, 0] = 1.0
    u2 = inverse_factor(singular, 0.01)
    assert torch.isfinite(u2).all()


@pytest.mark.parametrize("nbits", [2, 3, 4])
def test_compensated_v5_gptq_lowers_hessian_error(nbits):
    torch.manual_seed(1)
    k, rows = TILE, 48
    x = _correlated(6000, k)
    sigma = x.T @ x / x.shape[0]
    hs = transform_sigma_v5(sigma)
    w = torch.randn(rows, k) * torch.exp(0.3 * torch.randn(1, k))
    w_rot = rot_1d(w)
    d = hs.diagonal().clone()
    u = inverse_factor(hs, 0.01)
    near = encode_rows_v5(w_rot, d, nbits)
    comp = encode_rows_v5_gptq(w_rot, d, u, nbits, hs=hs)

    def herr(enc):
        e = (_dequant(enc, nbits, k) - w).float()
        return ((e @ sigma) * e).sum().item()

    assert herr(comp) < herr(near) * 0.98
    assert comp.codes.dtype == torch.uint8 and int(comp.codes.max()) < 2**nbits


def test_diagonal_hessian_gives_nearest_v5_rounding():
    torch.manual_seed(2)
    k, rows = TILE, 24
    w = rot_1d(torch.randn(rows, k))
    d = torch.rand(k) + 0.5
    u = inverse_factor(torch.diag(d), 0.0)
    near = encode_rows_v5(w, d, 3)
    comp = encode_rows_v5_gptq(w, d, u, 3)
    assert torch.equal(near.codes, comp.codes)


@pytest.mark.parametrize("nbits", [2, 3, 4])
def test_act_order_v5_keeps_storage_and_stays_valid(nbits):
    torch.manual_seed(2)
    k, rows = TILE, 32
    x = _correlated(6000, k) * torch.exp(0.5 * torch.randn(1, k))
    sigma = x.T @ x / x.shape[0]
    hs = transform_sigma_v5(sigma)
    w = torch.randn(rows, k)
    w_rot = rot_1d(w)
    d = hs.diagonal().clone()
    perm = torch.argsort(d, descending=True)
    u_p = inverse_factor(hs[perm][:, perm], 0.01)
    base = encode_rows_v5_gptq(w_rot, d, inverse_factor(hs, 0.01), nbits)
    ao = encode_rows_v5_gptq(w_rot, d, u_p, nbits, perm=perm)
    assert ao.codes.shape == base.codes.shape and int(ao.codes.max()) < 2**nbits

    def herr(enc):
        e = (_dequant(enc, nbits, k) - w).float()
        return ((e @ sigma) * e).sum().item()

    assert herr(ao) < herr(base) * 1.15
