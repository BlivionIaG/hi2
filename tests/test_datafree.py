# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
import pytest
import torch

from hi2.datafree import allocate, expert_scores, router_norms, scale_energy, spearman


def test_router_norms_are_row_l2():
    r = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    assert torch.allclose(router_norms(r), torch.tensor([5.0, 2.0]))


def test_scale_energy_averages_projection_rms():
    steps = [torch.full((2, 8), 2.0), torch.full((2, 8), 4.0)]
    e = scale_energy(steps)
    assert torch.allclose(e, torch.tensor([3.0, 3.0]))


def test_scores_follow_tfq_equal_weight_z_average():
    router = torch.tensor([[1.0], [3.0], [9.0]])
    energy = torch.tensor([9.0, 3.0, 1.0])
    s = expert_scores(router, energy)
    # with z(router) = reverse(z(energy)) the ends average to the same value and the
    # middle is below the mean in both signals: s = [a, -2a, a] (measured a = 0.196)
    assert float(s[0]) == pytest.approx(float(s[2]), abs=1e-6)
    assert float(s[1]) == pytest.approx(-2.0 * float(s[0]), abs=1e-6)
    assert float(s[1]) < -0.1


def test_energy_only_when_the_router_is_missing():
    energy = torch.tensor([1.0, 2.0, 3.0])
    assert int(expert_scores(None, energy).argmax()) == 2


def test_allocate_returns_exactly_the_requested_count_and_takes_the_top():
    scores = torch.arange(10, dtype=torch.float32)
    for frac, want in ((0.0, 0), (0.3, 3), (0.5, 5), (1.0, 10)):
        assert int(allocate(scores, frac).sum()) == want
    assert sorted(allocate(scores, 0.3).nonzero().flatten().tolist()) == [7, 8, 9]
    assert set(allocate(scores, 0.3).nonzero().flatten().tolist()) == {7, 8, 9}


def test_allocate_is_stable_on_ties():
    scores = torch.ones(6)
    assert torch.equal(allocate(scores, 0.34), allocate(scores, 0.34))
    assert int(allocate(scores, 0.34).sum()) == 2


def test_spearman_endpoints_and_errors():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert spearman(a, a) == pytest.approx(1.0)
    assert spearman(a, -a) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        spearman(torch.ones(3), torch.ones(4))
    with pytest.raises(ValueError):
        allocate(torch.ones(4), 1.5)
    with pytest.raises(ValueError):
        router_norms(torch.ones(4))
    with pytest.raises(ValueError):
        scale_energy([])
