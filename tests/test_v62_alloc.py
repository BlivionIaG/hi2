# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v6.2 error-driven per-strip codec allocation."""

import torch

from hi2.encode_v6 import allocate_v6_codes_v62
from hi2.format_v6 import (
    FORMAT_VERSION_V62,
    SUPPORTED_V6_VERSIONS,
    code_spec_v6,
)


def test_v62_registered():
    assert FORMAT_VERSION_V62 == "6.2"
    assert FORMAT_VERSION_V62 in SUPPORTED_V6_VERSIONS


def test_v62_forced_code():
    w = torch.randn(32, 256)
    tc = allocate_v6_codes_v62(
        w, None, target_bpw=2.35, force_code_name="u24_tri_k2"
    )
    assert tuple(tc.shape) == (2, 16)
    assert (tc == code_spec_v6("u24_tri_k2").code_id).all()


def test_v62_alloc_lands_in_candidate_rate_band():
    torch.manual_seed(0)
    w = torch.randn(32, 256)
    tc = allocate_v6_codes_v62(
        w,
        None,
        target_bpw=2.35,
        candidates=("u24_tri_k1p5", "u24_tri_k2", "u24_tri_k2p5"),
    )
    bpws = [code_spec_v6(int(c)).bpw for c in tc[:, 0]]
    assert all(1.5 <= b <= 2.5 for b in bpws)
    assert 1.5 <= sum(bpws) / len(bpws) <= 2.5
    # one codec per 16-row strip, uniform across K
    assert torch.equal(tc, tc[:, :1].expand_as(tc))


def test_bpw_map_first_match():
    from hi2.export_v6 import _parse_bpw_map, _resolve_bpw

    rules = _parse_bpw_map(r"model\.vision_tower=3.0,.*=2.5")
    assert _resolve_bpw("model.vision_tower.blocks.0.weight", 4.0, rules) == 3.0
    assert _resolve_bpw("model.language_model.layers.0.weight", 4.0, rules) == 2.5
