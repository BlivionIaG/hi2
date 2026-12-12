# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU tests for placement planning and layer index parsing."""

import json

import pytest
import torch
from safetensors.torch import save_file

from hi2 import sensitivity


def test_plan_placement_tiers():
    assert sensitivity.plan_placement(400, 1000, 1) == "single"
    assert sensitivity.plan_placement(700, 1000, 2) == "shard"
    assert sensitivity.plan_placement(1800, 1000, 2, host_bytes=4000) == "host_shard"
    with pytest.raises(SystemExit):
        sensitivity.plan_placement(5000, 1000, 2, host_bytes=1000)


def test_fp32_weight_bytes_reads_config_and_shards(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    save_file(
        {"w": torch.zeros(16, 128, dtype=torch.bfloat16)},
        str(tmp_path / "a.safetensors"),
    )
    size = (tmp_path / "a.safetensors").stat().st_size
    assert sensitivity.fp32_weight_bytes(tmp_path) == size * 2


def test_layer_index_parsing():
    assert sensitivity._layer_index("model.layers.12.self_attn.q_proj") == 12
    assert sensitivity._layer_index("lm_head") == 0
