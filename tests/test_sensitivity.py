# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU tests for placement planning and HI2 v4 Hessian sensitivity probing."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig
from transformers.modeling_outputs import CausalLMOutput

from hi2 import sensitivity
from hi2.encode_v4 import TensorTableV4, encode_rows_v4, probe_sensitivity_v4
from hi2.hessian import HessianStats


class _TwoBranchLM(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.config = PretrainedConfig(vocab_size=32)
        self.emb = nn.Embedding(32, hidden)
        self.strong = nn.Linear(hidden, 32, bias=False)
        self.weak = nn.Linear(hidden, 32, bias=False)
        with torch.no_grad():
            self.strong.weight.copy_(torch.randn(32, hidden) * 0.4)
            self.weak.weight.copy_(torch.randn(32, hidden) * 0.01)

    def forward(self, ids, **_kw):
        x = self.emb(ids)
        return CausalLMOutput(logits=self.strong(x) + 1e-3 * self.weak(x))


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


def test_probe_sensitivity_v4_ranks_stronger_branch_higher():
    torch.manual_seed(0)
    model = _TwoBranchLM().eval()
    d1 = torch.ones(128, dtype=torch.float32)
    tables = {}
    diags = {}
    for name in ("strong", "weak"):
        mod = getattr(model, name)
        w = mod.weight.detach()
        enc2 = encode_rows_v4(w, d1, 2)
        enc3 = encode_rows_v4(w, d1, 3)
        key = f"{name}.weight"
        tables[key] = TensorTableV4(
            name=key,
            shape=tuple(w.shape),
            sse=torch.stack([enc2.sse, enc3.sse]),
            candidates=(2, 3),
            energy=float((w * w).sum()),
            n_tokens=32,
            codebook="gauss_lm",
        )
        diags[key] = HessianStats(128).mean().diagonal() + 1.0
    ids = torch.randint(0, 32, (4, 8))
    res = probe_sensitivity_v4(
        model,
        tables,
        diags,
        ids,
        torch.device("cpu"),
        ref_nbits=2,
        floor=0.05,
        log=lambda *_: None,
    )
    assert res["strong.weight"] > res["weak.weight"]
