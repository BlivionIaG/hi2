# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
import math

import pytest
import torch

from hi2.transform import (
    SEED_COL,
    SEED_ROW,
    TILE,
    _sgn,
    block_rms,
    fwht,
    fwht_ortho,
    gauss_levels,
    hadamard,
    kurtosis,
    quantize_tile_gauss,
    rademacher,
    rot_1d,
    rot_2d,
    rot_activation,
    unrot_1d,
    unrot_output,
)


def test_sign_hash_matches_tfq_pw_sgn():
    # (seed ^ idx) * 2654435761, top bit; the C++ expression from TFQ's header.
    for seed, idx in ((SEED_COL, 0), (SEED_COL, 127), (SEED_ROW, 5), (SEED_ROW, 4096)):
        h = ((seed ^ idx) * 2654435761) & 0xFFFFFFFF
        assert _sgn(seed, idx) == (-1 if (h >> 31) & 1 else 1)


def test_fwht_ortho_equals_the_matrix():
    for n in (2, 4, 8, 128):
        x = torch.randn(
            3, n, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
        )
        assert torch.allclose(fwht_ortho(x), x @ hadamard(n), atol=1e-12)
        assert torch.allclose(fwht_ortho(x, axis=1), x @ hadamard(n), atol=1e-12)
    assert torch.allclose(
        fwht(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)),
        torch.tensor([10.0, -2.0, -4.0, 0.0], dtype=torch.float64),
    )
    assert math.isclose(float(hadamard(16).abs().sum()), 64.0, rel_tol=1e-12)


def test_rot_2d_is_orthogonal_and_matches_the_three_factor_form():
    w = torch.randn(
        256, 384, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )
    v = torch.randn(
        256, 384, dtype=torch.float64, generator=torch.Generator().manual_seed(5)
    )
    # orthogonal: the inner product survives (this is why the transform is invertible)
    assert float((rot_2d(w) * rot_2d(v)).sum()) == pytest.approx(
        float((w * v).sum()), rel=1e-12
    )
    # it is NOT an involution (H and D do not commute); the round trip is via
    # rot_activation / unrot_output, which the next test covers
    assert not torch.allclose(rot_2d(rot_2d(w)), w)
    # one tile, explicit H D_L W D_R H
    dl = rademacher(TILE, SEED_ROW, 128)
    dr = rademacher(TILE, SEED_COL, 256)
    t = w[128:256, 256:384]
    explicit = hadamard(TILE) @ (dl[:, None] * t * dr[None, :]) @ hadamard(TILE)
    assert torch.allclose(rot_2d(w)[128:256, 256:384], explicit, atol=1e-9)


def test_activation_and_output_round_trip_a_linear():
    w = torch.randn(
        256, 256, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    )
    x = torch.randn(4, 256, dtype=torch.float64)
    ref = x @ w.T
    got = unrot_output(rot_activation(x) @ rot_2d(w).T)
    assert torch.allclose(got, ref, atol=1e-9)


def test_offsets_carry_the_shard_origin():
    w = torch.ones(384, TILE, dtype=torch.float64)
    full = rot_2d(w)
    shard = rot_2d(w[128:256], row_off=128)
    assert torch.allclose(shard, full[128:256])
    off = rot_2d(w[128:256])  # no offset: local signs, a different rotation
    assert not torch.allclose(off, full[128:256])


def test_fp16_survives_the_pass():
    w = (torch.randn(128, 256) * 50).to(torch.float16)
    out = rot_2d(w)
    assert out.dtype is torch.float16 and torch.isfinite(out).all()
    x = torch.randn(3, 256).to(torch.float16)
    assert rot_activation(x).dtype is torch.float16


def test_kurtosis_collapses_on_a_heavy_tailed_tile():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(128, 128, generator=g)
    w[:, ::8] *= 14.0  # a few very heavy columns: kurtosis > 10
    before = kurtosis(w)
    after = kurtosis(rot_2d(w))
    assert before > 8.0
    assert after < 1.0


def test_tile_scale_is_one_value_per_128_block():
    w = torch.ones(256, 512)
    sc = block_rms(w)
    assert sc.shape == (2, 4)
    assert torch.allclose(sc, torch.ones(2, 4))


def test_gauss_levels_are_sorted_symmetric_and_finer_with_bits():
    for bits in (2, 3, 4):
        lv = gauss_levels(bits)
        assert lv.numel() == 1 << bits
        assert bool((lv[1:] > lv[:-1]).all())
        assert float(lv.sum()) == pytest.approx(0.0, abs=1e-9)
        assert float(lv.abs().max()) > 1.0  # the tails are represented
    assert float(gauss_levels(4)[2] - gauss_levels(4)[1]) < float(
        gauss_levels(2)[1] - gauss_levels(2)[0]
    )


def test_quantize_tile_gauss_stays_on_the_codebook_and_improves_with_bits():
    g = torch.Generator().manual_seed(4)
    w = rot_2d(torch.randn(128, 256, generator=g))
    prev = None
    for bits in (2, 4):
        deq, sc = quantize_tile_gauss(w, bits)
        lv = gauss_levels(bits)
        spread = sc.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)
        # every dequantised value is exactly level * sigma (no clipping, no drift)
        ratio = (deq.to(torch.float64) / spread).flatten()
        assert (
            torch.isclose(ratio.unsqueeze(1), lv.unsqueeze(0), atol=1e-9)
            .any(dim=1)
            .all()
        )
        err = (deq - w).abs()
        assert torch.isfinite(err).all()
        rms = float(err.pow(2).mean().sqrt())
        if prev is not None:
            assert rms < prev  # more levels must help, tails included
        prev = rms
    assert deq.dtype is torch.float32 and sc.shape == (1, 2)


@pytest.mark.parametrize("shape", [(100, 128), (128, 100), (63, 64)])
def test_rejects_non_tile_shapes(shape):
    with pytest.raises(ValueError):
        rot_2d(torch.zeros(*shape))
    with pytest.raises(ValueError):
        rot_activation(torch.zeros(shape[1] - 1))


def test_gauss_levels_match_true_lloyd_max():
    lv2 = gauss_levels(2)
    want2 = torch.tensor(
        [-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=torch.float64
    )
    assert torch.allclose(lv2, want2, atol=1e-4)
    lv4 = gauss_levels(4)
    assert float(lv4[-1]) == pytest.approx(2.7326, abs=1e-3)
    assert float(lv4[0]) == pytest.approx(-2.7326, abs=1e-3)

    z = torch.randn(
        100_000, dtype=torch.float64, generator=torch.Generator().manual_seed(7)
    )
    for bits, max_mse in ((2, 0.125), (4, 0.011)):
        lv = gauss_levels(bits)
        idx = torch.bucketize(z, (lv[:-1] + lv[1:]) / 2.0)
        mse = float((lv[idx] - z).pow(2).mean())
        assert mse < max_mse


def test_rot_1d_orthogonality_round_trip_and_offsets():
    w = torch.randn(
        192, 256, dtype=torch.float64, generator=torch.Generator().manual_seed(9)
    )
    v = torch.randn(
        192, 256, dtype=torch.float64, generator=torch.Generator().manual_seed(10)
    )
    assert float((rot_1d(w) * rot_1d(v)).sum()) == pytest.approx(
        float((w * v).sum()), rel=1e-12
    )
    x = torch.randn(
        5, 256, dtype=torch.float64, generator=torch.Generator().manual_seed(11)
    )
    assert torch.allclose(rot_activation(x) @ rot_1d(w).T, x @ w.T, atol=1e-9)
    full = rot_1d(w)
    shard = rot_1d(w[:, 128:256], col_off=128)
    assert torch.allclose(shard, full[:, 128:256], atol=1e-12)
    with pytest.raises(ValueError):
        rot_1d(torch.zeros(128, 100))
    assert torch.allclose(unrot_1d(rot_1d(w, col_off=128), col_off=128), w, atol=1e-12)
    assert torch.allclose(
        rot_activation(x[:, 128:], col_off=128), rot_activation(x)[:, 128:], atol=1e-12
    )
    with pytest.raises(ValueError):
        unrot_1d(torch.zeros(128, 100))


def test_quantize_tile_gauss_polish_scale_does_not_worsen_rms():
    g = torch.Generator().manual_seed(12)
    w = rot_2d(torch.randn(128, 256, generator=g))
    for bits in (2, 3, 4):
        deq0, _ = quantize_tile_gauss(w, bits, polish_scale=False)
        deq1, _ = quantize_tile_gauss(w, bits, polish_scale=True)
        rms0 = float((deq0 - w).pow(2).mean().sqrt())
        rms1 = float((deq1 - w).pow(2).mean().sqrt())
        assert rms1 <= rms0 + 1e-7
