# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""End-to-end streaming HI2 v5.0 tests covering Qwen4-like hybrid MoE/GDN/PLE topology
and bit-exact 1-worker == N-worker export determinism.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from hi2.checkpoint import validate_checkpoint, verify_checkpoint
from hi2.conformance_v5 import MANIFEST_FILENAME, run_spec_conformance_v5
from hi2.format_v5 import HI2V5Checkpoint, dequantize_row_table_v5
from hi2.pipeline import RunConfig, plan, run
from hi2.size import size_report
from hi2.streaming_v5 import quantize_streaming_v5


def _make_qwen4_like_checkpoint(
    root: Path, *, experts: int = 4, layers: int = 2
) -> Path:
    """Create a multi-shard synthetic Qwen4-style hybrid MoE + GDN + QSA + sharded PLE checkpoint."""
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(202612)
    h = 128
    inter = 64

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "vocab_size": 128,
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "torch_dtype": "float16",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))

    # Shard 0: embeddings + PLE shards + layer 0 attention/GDN
    s0: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": torch.randn(
            128, h, dtype=torch.float16
        )
        * 0.05,
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn(
            64, h, dtype=torch.float16
        )
        * 0.05,
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight": torch.randn(
            64, h, dtype=torch.float16
        )
        * 0.05,
        "model.language_model.layers.0.ple.key_proj.weight": torch.randn(
            32, h, dtype=torch.float16
        )
        * 0.05,
        "model.language_model.norm.weight": torch.ones(h, dtype=torch.float16),
        "lm_head.weight": torch.randn(128, h, dtype=torch.float16) * 0.05,
    }
    shards: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("model-00001-of-00003.safetensors", s0)
    ]
    for li in range(layers):
        sd: dict[str, torch.Tensor] = {
            f"model.language_model.layers.{li}.input_layernorm.weight": torch.ones(
                h, dtype=torch.float16
            ),
            f"model.language_model.layers.{li}.post_attention_layernorm.weight": torch.ones(
                h, dtype=torch.float16
            ),
            # GDN projections + tiny in_proj_a/in_proj_b (R=32 < 64)
            f"model.language_model.layers.{li}.linear_attn.in_proj_qkv.weight": torch.randn(
                2 * h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.linear_attn.in_proj_z.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.linear_attn.out_proj.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.linear_attn.in_proj_a.weight": torch.randn(
                32, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.linear_attn.in_proj_b.weight": torch.randn(
                32, h, dtype=torch.float16
            )
            * 0.1,
            # QSA projections
            f"model.language_model.layers.{li}.self_attn.q_proj.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.self_attn.k_proj.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.self_attn.v_proj.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.self_attn.o_proj.weight": torch.randn(
                h, h, dtype=torch.float16
            )
            * 0.1,
            # Shared expert + gate + router + hyper_connection
            f"model.language_model.layers.{li}.mlp.shared_expert.gate_proj.weight": torch.randn(
                inter, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.mlp.shared_expert.up_proj.weight": torch.randn(
                inter, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.mlp.shared_expert.down_proj.weight": torch.randn(
                h, inter, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.mlp.shared_expert_gate.weight": torch.randn(
                1, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.mlp.gate.weight": torch.randn(
                experts, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.hyper_connection_pre.weight": torch.randn(
                16, h, dtype=torch.float16
            )
            * 0.1,
            # Fused 3-D MoE experts
            f"model.language_model.layers.{li}.mlp.experts.gate_up_proj": torch.randn(
                experts, 2 * inter, h, dtype=torch.float16
            )
            * 0.1,
            f"model.language_model.layers.{li}.mlp.experts.down_proj": torch.randn(
                experts, h, inter, dtype=torch.float16
            )
            * 0.1,
        }
        # Note: down_proj has K=inter=64, bump inter to 128 so rot_in=128 divides K cleanly!
        sd[f"model.language_model.layers.{li}.mlp.shared_expert.gate_proj.weight"] = (
            torch.randn(128, h, dtype=torch.float16) * 0.1
        )
        sd[f"model.language_model.layers.{li}.mlp.shared_expert.up_proj.weight"] = (
            torch.randn(128, h, dtype=torch.float16) * 0.1
        )
        sd[f"model.language_model.layers.{li}.mlp.shared_expert.down_proj.weight"] = (
            torch.randn(h, 128, dtype=torch.float16) * 0.1
        )
        sd[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"] = (
            torch.randn(experts, 256, h, dtype=torch.float16) * 0.1
        )
        sd[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = (
            torch.randn(experts, h, 128, dtype=torch.float16) * 0.1
        )
        shards.append((f"model-{li + 2:05d}-of-00003.safetensors", sd))

    wmap: dict[str, str] = {}
    tot_bytes = 0
    for sh_name, sd in shards:
        save_file(sd, str(root / sh_name), metadata={"format": "pt"})
        for k, v in sd.items():
            wmap[k] = sh_name
            tot_bytes += int(v.numel() * v.element_size())
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": tot_bytes}, "weight_map": wmap}, indent=2
        )
    )
    return root


def test_streaming_v5_qwen4_layout_and_determinism(tmp_path):
    src = _make_qwen4_like_checkpoint(tmp_path / "src", experts=2, layers=2)
    plain8_pat = r"(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|shared_expert\.(?:gate|up|down)_proj|lm_head)"

    dst1 = tmp_path / "dst_1w"
    dst2 = tmp_path / "dst_2w"

    rep1 = quantize_streaming_v5(
        src,
        dst1,
        target_bpw=4.0,
        bits=(4,),
        plain8_include=plain8_pat,
        row_table_quant="int8row",
        moe_layout="stacked",
        devices=("cpu",),
        workdir=tmp_path / "work1",
    )
    rep2 = quantize_streaming_v5(
        src,
        dst2,
        target_bpw=4.0,
        bits=(4,),
        plain8_include=plain8_pat,
        row_table_quant="int8row",
        moe_layout="stacked",
        devices=("cpu", "cpu"),
        workdir=tmp_path / "work2",
    )
    assert rep2["format_version"] == "5.0"

    # Validate structural + manifest + conformance
    assert rep1["format_version"] == "5.0"
    assert rep1["row_tables"]["tables"] == 3  # embed_tokens + 2 PLE shards
    cfg1 = json.loads((dst1 / "config.json").read_text())
    qcfg1 = cfg1["quantization_config"]
    assert qcfg1["bit_widths"] == [4]
    assert "bits" not in qcfg1
    val = validate_checkpoint(dst1)
    assert val["ok"] is True
    assert val["row_tables"] == 3
    ver = verify_checkpoint(src, dst1, max_tensors=8)
    assert ver["status"] == "ok"
    conf = run_spec_conformance_v5(checkpoint=dst1)
    assert conf["checkpoint"]["manifest"]["manifest_ok"] is True

    # Verify precision layout expectations:
    # - MoE gate_up has NO col_scale and is 4-bit
    # - lm_head / linear_attn.in_proj_qkv / shared_expert are 8-bit plain8
    # - in_proj_a / shared_expert_gate / ple.key_proj / hyper_connection stayed dense FP16
    # - embed_tokens & ngram_embedding shards became int8row
    with HI2V5Checkpoint(dst1) as ck:
        gu = ck.get("model.language_model.layers.0.mlp.experts.0.gate_proj")
        assert gu.col_scale is None
        assert set(gu.block_nbits.tolist()) == {4}

        qkv = ck.get("model.language_model.layers.0.linear_attn.in_proj_qkv")
        assert set(qkv.block_nbits.tolist()) == {8}

        lm_h = ck.get("lm_head")
        assert set(lm_h.block_nbits.tolist()) == {8}

        ple0 = ck.get_row_table(
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0"
        )
        assert ple0.mode == "int8row"
        assert dequantize_row_table_v5(ple0).shape == (64, 128)

        assert "model.language_model.layers.0.linear_attn.in_proj_a.weight" in ck.wmap
        assert "model.language_model.layers.0.mlp.shared_expert_gate.weight" in ck.wmap
        assert "model.language_model.layers.0.ple.key_proj.weight" in ck.wmap

    # Size accounting works cleanly for v5
    srep = size_report(dst1, src=src)
    assert srep["linears"]["precision_share"].get("INT4", 0) > 0
    assert srep["linears"]["precision_share"].get("INT8", 0) > 0

    # Bit-exact 1-worker == 2-worker determinism gate (0 tensor diffs!)
    m1 = json.loads((dst1 / MANIFEST_FILENAME).read_text())
    m2 = json.loads((dst2 / MANIFEST_FILENAME).read_text())
    assert m1["tensors"] == m2["tensors"]
    with (
        safe_open(dst1 / "model.safetensors", "pt") as f1,
        safe_open(dst2 / "model.safetensors", "pt") as f2,
    ):
        assert sorted(f1.keys()) == sorted(f2.keys())
        for k in f1.keys():  # noqa: SIM118
            assert torch.equal(f1.get_tensor(k), f2.get_tensor(k))


def test_pipeline_plan_and_run_v5(tmp_path):
    src = _make_qwen4_like_checkpoint(tmp_path / "src", experts=2, layers=1)
    dst = tmp_path / "dst"
    rc = RunConfig(
        src=src,
        dst=dst,
        workdir=tmp_path / "work",
        format_version="5.0",
        target_bpw=4.0,
        bits=(4,),
        plain8_include=r"(?:self_attn|linear_attn|shared_expert\.|lm_head)",
        row_table_quant="int8row",
        devices=["cpu"],
    )
    planned = plan(rc)
    assert planned["format_version"] == "5.0"
    assert planned["codebook"] == "gauss_lm_i8"
    out = run(rc)
    assert out["format_version"] == "5.0"
    assert validate_checkpoint(dst)["ok"] is True


def _build_meta_qwen4_model(experts: int = 2, layers: int = 2) -> torch.nn.Module:
    import torch.nn.functional as F
    from torch import nn

    class _FusedExperts(nn.Module):
        def __init__(self, e: int, h: int, inter: int):
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.empty(e, 2 * inter, h, device="meta")
            )
            self.down_proj = nn.Parameter(torch.empty(e, h, inter, device="meta"))
            self.act_fn = F.silu

        def forward(self, hidden_states, top_k_index, top_k_weights):
            raise RuntimeError("must be unfused before forward")

    class _Layer(nn.Module):
        def __init__(self, h: int, e: int):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(
                h, elementwise_affine=True, device="meta"
            )
            self.post_attention_layernorm = nn.LayerNorm(
                h, elementwise_affine=True, device="meta"
            )
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(h, h, bias=False, device="meta")
            self.self_attn.k_proj = nn.Linear(h, h, bias=False, device="meta")
            self.self_attn.v_proj = nn.Linear(h, h, bias=False, device="meta")
            self.self_attn.o_proj = nn.Linear(h, h, bias=False, device="meta")
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(
                h, 2 * h, bias=False, device="meta"
            )
            self.linear_attn.in_proj_z = nn.Linear(h, h, bias=False, device="meta")
            self.linear_attn.out_proj = nn.Linear(h, h, bias=False, device="meta")
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(h, e, bias=False, device="meta")
            self.mlp.shared_expert = nn.Module()
            self.mlp.shared_expert.gate_proj = nn.Linear(
                h, 128, bias=False, device="meta"
            )
            self.mlp.shared_expert.up_proj = nn.Linear(
                h, 128, bias=False, device="meta"
            )
            self.mlp.shared_expert.down_proj = nn.Linear(
                128, h, bias=False, device="meta"
            )
            self.mlp.experts = _FusedExperts(e, h, 128)

        def forward(self, hidden_states, **kwargs):
            # Simplified hybrid attention + GDN + routed MoE + shared expert residual block
            x = hidden_states + 0.1 * (
                self.self_attn.o_proj(
                    self.self_attn.q_proj(hidden_states)
                    + self.self_attn.k_proj(hidden_states)
                    + self.self_attn.v_proj(hidden_states)
                )
            )
            qkv = self.linear_attn.in_proj_qkv(x)
            z = self.linear_attn.in_proj_z(x)
            x = x + 0.05 * self.linear_attn.out_proj(qkv[..., :128] * z)
            flat = x.reshape(-1, x.shape[-1])
            probs = F.softmax(self.mlp.gate(flat), dim=-1)
            topk_w, topk_i = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1)
            routed = self.mlp.experts(flat, topk_i, topk_w).reshape_as(x)
            shared = self.mlp.shared_expert.down_proj(
                F.silu(self.mlp.shared_expert.gate_proj(x))
                * self.mlp.shared_expert.up_proj(x)
            )
            return x + 0.1 * (routed + shared)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(
                128, 128, device="meta"
            )
            self.model.language_model.layers = nn.ModuleList(
                [_Layer(128, experts) for _ in range(layers)]
            )
            self.model.language_model.norm = nn.LayerNorm(
                128, elementwise_affine=True, device="meta"
            )
            self.lm_head = nn.Linear(128, 128, bias=False, device="meta")

        def forward(self, input_ids, **kwargs):
            h = self.model.language_model.embed_tokens(input_ids)
            for layer in self.model.language_model.layers:
                h = layer(h, **kwargs)
            return self.lm_head(h)

    return _Model()


def test_streaming_v5_calibrated_closed_loop_and_qad(tmp_path):
    src = _make_qwen4_like_checkpoint(tmp_path / "src", experts=2, layers=2)

    def make_model():
        m = _build_meta_qwen4_model(experts=2, layers=2)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    calib_ids = torch.randint(0, 128, (6, 32), dtype=torch.int64)
    for surrogate in ("ste", "rfs"):
        dst = tmp_path / f"dst_{surrogate}"
        rep = quantize_streaming_v5(
            src,
            dst,
            target_bpw=4.0,
            bits=(4,),
            calib_ids=calib_ids,
            allow_short_calib=True,
            plain8_include=r"(?:self_attn\.(?:q|k|v|o)_proj|shared_expert\.(?:gate|up|down)_proj|lm_head)",
            row_table_quant="int8row",
            moe_layout="stacked",
            qad=True,
            qad_steps=4,
            qad_batch=2,
            qad_val=2,
            qad_surrogate=surrogate,
            devices=("cpu",),
            workdir=tmp_path / f"work_{surrogate}",
            model_factory=make_model,
        )
        assert rep["format_version"] == "5.0"
        assert rep["calibration"]["closed_loop_quantized_prefix"] is True
        assert rep["qad"]["enabled"] is True
        assert rep["qad"]["activation_quant"] == "a8_pertok_ste"
        assert rep["qad"]["surrogate"] == surrogate
        assert validate_checkpoint(dst)["ok"] is True
        assert verify_checkpoint(src, dst, max_tensors=6)["status"] == "ok"
        with HI2V5Checkpoint(dst) as ck:
            gu = ck.get("model.language_model.layers.0.mlp.experts.0.gate_proj")
            assert gu.col_scale is None


def test_sharded_mmap_embedding_table_lookup_and_rematerialize(tmp_path):
    from safetensors.torch import save_file as sf_save
    from torch import nn

    from hi2.model_loader import (
        materialize_module_from_safetensors,
        release_module_to_meta,
    )

    s0 = torch.randn(10, 128, dtype=torch.bfloat16)
    s1 = torch.randn(14, 128, dtype=torch.bfloat16)
    src = tmp_path / "sharded_src"
    src.mkdir()
    sf_save(
        {
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": s0,
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": s1,
        },
        str(src / "model.safetensors"),
    )
    wmap = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "model.safetensors",
    }

    mod = nn.Module()
    mod.ple = nn.Module()
    mod.ple.ple_embedding = nn.Module()
    mod.ple.ple_embedding.ngram_embedding = nn.Embedding(24, 128, device="meta")

    handles = materialize_module_from_safetensors(
        mod, "model.language_model.layers.1", src, wmap
    )
    ids = torch.tensor([[0, 10, 23, 10, 5]], dtype=torch.int64)
    full = torch.cat([s0, s1], dim=0)
    out1 = mod.ple.ple_embedding.ngram_embedding(ids)
    assert torch.equal(out1, full[ids])

    release_module_to_meta(mod)
    handles.clear()
    handles2 = materialize_module_from_safetensors(
        mod, "model.language_model.layers.1", src, wmap
    )
    out2 = mod.ple.ple_embedding.ngram_embedding(ids)
    assert torch.equal(out2, full[ids])
    handles2.clear()


def test_materialize_preserves_non_persistent_rope_buffers(tmp_path):
    """Non-persistent RoPE buffers must not be zero-filled before re-initialization."""
    from types import SimpleNamespace

    import pytest
    import torch.nn as nn

    from hi2.model_loader import (
        materialize_module_from_safetensors,
        release_module_to_meta,
    )

    class _FakeRotary(nn.Module):
        def __init__(self, config, device=None):
            super().__init__()
            self.config = config
            self.rope_type = "default"
            inv_freq = 1.0 / (
                config.rope_theta
                ** (torch.arange(0, config.dim, 2, dtype=torch.float32, device=device) / config.dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    class _FakeOtherNonPersistent(nn.Module):
        def __init__(self, device=None):
            super().__init__()
            self.register_buffer("scratch", torch.ones(4, device=device), persistent=False)

    src = tmp_path / "rope_src"
    src.mkdir()
    save_file({"model.embed_tokens.weight": torch.randn(4, 8)}, str(src / "model.safetensors"))
    wmap = {"model.embed_tokens.weight": "model.safetensors"}

    cfg = SimpleNamespace(rope_theta=10000.0, dim=8)
    expected_inv_freq = _FakeRotary(cfg, device="cpu").inv_freq

    with torch.device("meta"):
        mod = nn.Module()
        mod.embed_tokens = nn.Embedding(4, 8)
        mod.rotary_emb = _FakeRotary(cfg)
        mod.other = _FakeOtherNonPersistent()

    handles = materialize_module_from_safetensors(mod, "model", src, wmap)
    assert torch.allclose(mod.rotary_emb.inv_freq, expected_inv_freq)
    assert torch.allclose(mod.rotary_emb.original_inv_freq, expected_inv_freq)
    assert float(mod.rotary_emb.inv_freq[0]) == pytest.approx(1.0)
    assert "inv_freq" in mod.rotary_emb._non_persistent_buffers_set
    assert "original_inv_freq" in mod.rotary_emb._non_persistent_buffers_set
    assert mod.other.scratch.device.type == "cpu"
    assert torch.equal(mod.other.scratch, torch.zeros(4))
    assert "scratch" in mod.other._non_persistent_buffers_set

    release_module_to_meta(mod)
    assert mod.rotary_emb.inv_freq.device.type == "meta"
    assert "inv_freq" in mod.rotary_emb._non_persistent_buffers_set
    assert "scratch" in mod.other._non_persistent_buffers_set
    handles.clear()

    handles2 = materialize_module_from_safetensors(mod, "model", src, wmap)
    assert torch.allclose(mod.rotary_emb.inv_freq, expected_inv_freq)
    assert torch.allclose(mod.rotary_emb.original_inv_freq, expected_inv_freq)
    assert "inv_freq" in mod.rotary_emb._non_persistent_buffers_set
    assert mod.other.scratch.device.type == "cpu"
    assert "scratch" in mod.other._non_persistent_buffers_set
    handles2.clear()
