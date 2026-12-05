# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""End-to-end streaming HI2 v5.0 tests covering Qwen4-like hybrid MoE/GDN/PLE topology
and bit-exact 1-worker == N-worker export determinism.
"""

import json
from pathlib import Path

import pytest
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
                ** (
                    torch.arange(0, config.dim, 2, dtype=torch.float32, device=device)
                    / config.dim
                )
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.register_buffer(
                "original_inv_freq", inv_freq.clone(), persistent=False
            )

    class _FakeOtherNonPersistent(nn.Module):
        def __init__(self, device=None):
            super().__init__()
            self.register_buffer(
                "scratch", torch.ones(4, device=device), persistent=False
            )

    src = tmp_path / "rope_src"
    src.mkdir()
    save_file(
        {"model.embed_tokens.weight": torch.randn(4, 8)}, str(src / "model.safetensors")
    )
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


def test_fake_quant_v5_ste_latents_and_cb_i8_improve_and_roundtrip():
    """Verify STE latents + cb_i8 actually flip codes, refine codebooks, and round-trip cleanly."""
    import math

    import torch.nn.functional as F

    from hi2.encode_v5 import quantize_linear_v5
    from hi2.format_v5 import (
        codebook_i8_v5,
        dequantize_stored_v5,
        unpack_i8_stored_v5,
    )
    from hi2.qad_v5 import FakeQuantLinearV5, _nmse

    torch.manual_seed(42)
    eig = torch.logspace(-2, 1.5, 128)
    q_orth, _ = torch.linalg.qr(torch.randn(128, 128))
    x_tr = (torch.randn(512, 128) * eig) @ q_orth.T
    x_va = (torch.randn(256, 128) * eig) @ q_orth.T
    w_init = torch.randn(128, 128, dtype=torch.float32) * 0.2
    qt0 = quantize_linear_v5(
        w_init,
        torch.tensor([4, 4], dtype=torch.uint8),
        name="model.layers.0.self_attn.q_proj.weight",
        codebook="gauss_lm_i8",
    )
    with torch.no_grad():
        y_tr = F.linear(x_tr, w_init)
        y_va = F.linear(x_va, w_init)

    cb_orig = codebook_i8_v5(4, "gauss_lm_i8", "cpu")
    for surrogate in ("ste", "rfs"):
        fq = FakeQuantLinearV5(
            qt0,
            name="model.layers.0.self_attn.q_proj.weight",
            ste_latents=True,
            train_codebook=True,
            train_col_scale=True,
            surrogate=surrogate,
        )
        # Step-0 export preserves exact GPTQ codes prior to gradient steps.
        assert torch.equal(fq.export_v5().codes, qt0.codes)

        with torch.no_grad():
            loss0 = float(_nmse(fq(x_va), y_va).item())

        opt = torch.optim.AdamW(
            [
                {"params": [fq.w_lat], "lr": 1e-2},
                {"params": list(fq.cb_params.values()), "lr": 2e-3},
                {"params": [fq.scale_mult, fq.cs_mult], "lr": 2e-3},
            ],
            weight_decay=0.0,
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (
                (s + 1) / 8 if s < 8 else 0.5 * (1.0 + math.cos(math.pi * (s - 8) / 72))
            ),
        )
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            loss = _nmse(fq(x_tr), y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fq.parameters(), 1.0)
            opt.step()
            fq.project()
            sched.step()

        with torch.no_grad():
            loss1 = float(_nmse(fq(x_va), y_va).item())
        assert loss1 < loss0 * 0.5, (
            f"{surrogate}: expected >2x val nMSE drop, got {loss0:.4e} -> {loss1:.4e}"
        )

        qt_new = fq.export_v5()
        assert not torch.equal(qt_new.codes, qt0.codes), (
            f"{surrogate}: STE latents did not flip any 4-bit codes"
        )
        assert qt_new.codebook_tables is not None and 4 in qt_new.codebook_tables
        assert not torch.equal(qt_new.codebook_tables[4], cb_orig), (
            f"{surrogate}: cb4_i8 did not update"
        )

        w_deq = dequantize_stored_v5(qt_new).float()
        assert w_deq.shape == (128, 128)
        assert torch.isfinite(w_deq).all()
        assert torch.isfinite(unpack_i8_stored_v5(qt_new)).all()


def test_prerot_experts_v5_no_grad_isolation():
    """Verify multi-shard _PreRotUnfusedExpertsV5 respects torch.no_grad() across pool threads."""
    import torch.nn.functional as F
    from torch import nn

    from hi2.encode_v5 import encode_rows_v5
    from hi2.format_v5 import assemble_v5_from_blocks
    from hi2.moe import unfuse_experts
    from hi2.qad_v5 import FakeQuantLinearV5, _PreRotUnfusedExpertsV5

    class _DummyFusedMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(4, 256, 128) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(4, 128, 128) * 0.1)
            self.act_fn = F.silu

    class _Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _DummyFusedMoE()

    torch.manual_seed(7)
    blk = _Blk()
    unfuse_experts(blk)
    for mname, mod in list(blk.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        enc = encode_rows_v5(
            mod.weight.detach(), torch.ones(128), 4, codebook="gauss_lm_i8"
        )
        qt = assemble_v5_from_blocks(
            [enc.codes[:64], enc.codes[64:]],
            torch.tensor([4, 4], dtype=torch.uint8),
            enc.row_scale,
            128,
            128,
            codebook="gauss_lm_i8",
        )
        blk.set_submodule(
            mname,
            FakeQuantLinearV5(
                qt,
                name=f"model.layers.0.mlp.{mname}.weight",
                ste_latents=True,
                train_col_scale=False,
            ),
        )
    wrapper = _PreRotUnfusedExpertsV5(
        blk.experts, devs=[torch.device("cpu"), torch.device("cpu")]
    )
    try:
        x = torch.randn(8, 128)
        idx = torch.randint(0, 4, (8, 2))
        w = torch.full((8, 2), 0.5)
        with torch.no_grad():
            out_ng = wrapper(x, idx, w)
        assert not out_ng.requires_grad
        assert out_ng.grad_fn is None
        out_g = wrapper(x, idx, w)
        assert out_g.requires_grad
        out_g.sum().backward()
        assert blk.experts[0].gate_proj.w_lat.grad is not None
    finally:
        wrapper.close()


def test_qad_streaming_v5_ste_improves_val_nmse(tmp_path):
    """Verify qad_streaming_v5 with ste_latents=True lowers validation nMSE and exports valid checkpoints."""
    src = _make_qwen4_like_checkpoint(tmp_path / "src_ste", experts=2, layers=2)
    # Give routed experts larger signal over residual + anisotropic embeddings so
    # 4-bit PTQ error is material and QAD improvement on validation nMSE is decisive.
    for sh_p in sorted(src.glob("model-*.safetensors")):
        with safe_open(sh_p, framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        changed = False
        if "model.language_model.embed_tokens.weight" in sd:
            torch.manual_seed(99)
            scale_c = torch.logspace(-1.0, 1.0, 128, dtype=torch.float16)
            sd["model.language_model.embed_tokens.weight"] = (
                torch.randn(128, 128, dtype=torch.float16) * 0.2 * scale_c
            )
            changed = True
        for k in list(sd):
            if "mlp.experts." in k:
                sd[k] = (sd[k].float() * 4.0).to(torch.float16)
                changed = True
        if changed:
            save_file(sd, str(sh_p), metadata={"format": "pt"})

    calib_ids = torch.randint(0, 128, (12, 32), dtype=torch.long)

    def make_model():
        m = _build_meta_qwen4_model(experts=2, layers=2)
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.bias = None
        return m

    work = tmp_path / "work_ste"
    dst = tmp_path / "dst_ste"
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
        qad_steps=100,
        qad_batch=4,
        qad_val=4,
        qad_lr_w=1e-2,
        qad_lr_p=1e-3,
        qad_lr_cb=2e-3,
        qad_surrogate="ste",
        devices=("cpu",),
        workdir=work,
        model_factory=make_model,
    )
    assert rep["qad"]["enabled"] is True
    assert rep["qad"]["mode"] == "ste"
    assert rep["qad"]["improved_layers"] >= 1
    assert rep["standard_compliance"]["calibrated"] is True
    assert rep["standard_compliance"]["qad_ste_latents"] is True
    assert (
        rep["standard_compliance"]["production_conformant"] is False
    )  # allow_short_calib (<128k)
    assert any(
        "short_calib_below_" in r
        for r in rep["standard_compliance"]["non_conformant_reasons"]
    )
    assert validate_checkpoint(dst)["ok"] is True
    assert verify_checkpoint(src, dst, max_tensors=6)["status"] == "ok"
    m0 = json.loads((work / "qad_encoded" / "layer_000.json").read_text())
    assert m0["qad_final_val"] < m0["qad_init_val"]
    with (
        safe_open(work / "encoded" / "layer_000.safetensors", "pt") as f_enc,
        safe_open(work / "qad_encoded" / "layer_000.safetensors", "pt") as f_qad,
    ):
        f_qad_keys = set(f_qad.keys())  # noqa: SIM118
        flips = sum(
            int((f_enc.get_tensor(k) != f_qad.get_tensor(k)).sum())
            for k in f_enc.keys()  # noqa: SIM118
            if k.endswith("hi2v5_codes") and k in f_qad_keys
        )
        cb4_keys = [k for k in f_qad_keys if k.endswith("hi2v5_cb4_i8")]
        assert flips > 0, "expected real 4-bit code flips from STE QAD"
        assert cb4_keys, "expected learned hi2v5_cb4_i8 codebook tables"


def test_v5_standard_compliance_metadata():
    """Verify standard_compliance flags short calib, data-free, PTQ-only, scales-only, and full QAD."""
    from hi2.calib import assess_v5_standard_compliance

    ok = assess_v5_standard_compliance(
        calibrated=True,
        calib_tokens=524_288,
        is_moe=True,
        num_experts=256,
        allow_short_calib=False,
        qad_enabled=True,
        qad_ste_latents=True,
    )
    assert ok["production_conformant"] is True
    assert ok["non_conformant_reasons"] == []

    no_qad = assess_v5_standard_compliance(
        calibrated=True,
        calib_tokens=524_288,
        is_moe=True,
        num_experts=256,
        allow_short_calib=False,
        qad_enabled=False,
        qad_ste_latents=False,
    )
    assert no_qad["production_conformant"] is False
    assert "ptq_only_no_qad" in no_qad["non_conformant_reasons"]

    small_calib_moe = assess_v5_standard_compliance(
        calibrated=True,
        calib_tokens=262_144,
        is_moe=True,
        num_experts=256,
        allow_short_calib=False,
        qad_enabled=True,
        qad_ste_latents=True,
    )
    assert small_calib_moe["production_conformant"] is False
    assert any(
        "large_moe_calib_below_" in r for r in small_calib_moe["non_conformant_reasons"]
    )

    scales_only = assess_v5_standard_compliance(
        calibrated=True,
        calib_tokens=524_288,
        is_moe=True,
        num_experts=256,
        allow_short_calib=False,
        qad_enabled=True,
        qad_ste_latents=False,
    )
    assert scales_only["production_conformant"] is False
    assert "qad_without_ste_latents" in scales_only["non_conformant_reasons"]


def test_prerot_experts_v5_cached_step_parity():
    """Verify prepare_step/finish_step matches uncached forward outputs and gradients."""
    import torch.nn.functional as F
    from torch import nn

    from hi2.encode_v5 import encode_rows_v5
    from hi2.format_v5 import assemble_v5_from_blocks
    from hi2.moe import unfuse_experts
    from hi2.qad_v5 import FakeQuantLinearV5, _PreRotUnfusedExpertsV5

    class _DummyFusedMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(4, 256, 128) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(4, 128, 128) * 0.1)
            self.act_fn = F.silu

    class _Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _DummyFusedMoE()

    def _build_quantized_blk() -> _Blk:
        torch.manual_seed(13)
        blk = _Blk()
        unfuse_experts(blk)
        for mname, mod in list(blk.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            enc = encode_rows_v5(
                mod.weight.detach(), torch.ones(128), 4, codebook="gauss_lm_i8"
            )
            qt = assemble_v5_from_blocks(
                [enc.codes[:64], enc.codes[64:]],
                torch.tensor([4, 4], dtype=torch.uint8),
                enc.row_scale,
                128,
                128,
                codebook="gauss_lm_i8",
            )
            blk.set_submodule(
                mname,
                FakeQuantLinearV5(
                    qt,
                    name=f"model.layers.0.mlp.{mname}.weight",
                    ste_latents=True,
                    train_codebook=True,
                    train_col_scale=True,
                ),
            )
        return blk

    blk_u = _build_quantized_blk()
    blk_c = _build_quantized_blk()
    wrap_u = _PreRotUnfusedExpertsV5(
        blk_u.experts, devs=[torch.device("cpu"), torch.device("cpu")]
    )
    wrap_c = _PreRotUnfusedExpertsV5(
        blk_c.experts, devs=[torch.device("cpu"), torch.device("cpu")]
    )
    try:
        torch.manual_seed(29)
        x1 = torch.randn(8, 128)
        idx1 = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [2, 0], [3, 1]],
            dtype=torch.int64,
        )
        w1 = torch.full((8, 2), 0.5)
        x2 = torch.randn(8, 128)
        idx2 = idx1.flip(-1)
        w2 = torch.full((8, 2), 0.25)

        wrap_c.prepare_step(grad=False)
        with torch.no_grad():
            out_u_ng = wrap_u(x1, idx1, w1)
            out_c_ng = wrap_c(x1, idx1, w1)
        wrap_c.clear_cache()
        assert not out_c_ng.requires_grad
        assert torch.allclose(out_c_ng, out_u_ng, atol=1e-4, rtol=1e-4)

        out_u1 = wrap_u(x1, idx1, w1)
        out_u2 = wrap_u(x2, idx2, w2)
        ((out_u1**2).sum() + (out_u2**2).sum()).backward()

        wrap_c.prepare_step(grad=True)
        out_c1 = wrap_c(x1, idx1, w1)
        out_c2 = wrap_c(x2, idx2, w2)
        ((out_c1**2).sum() + (out_c2**2).sum()).backward()
        wrap_c.finish_step()

        assert torch.allclose(out_c1, out_u1, atol=1e-4, rtol=1e-4)
        assert torch.allclose(out_c2, out_u2, atol=1e-4, rtol=1e-4)

        for ei in range(4):
            eu = blk_u.experts[ei]
            ec = blk_c.experts[ei]
            for proj in ("gate_proj", "up_proj", "down_proj"):
                lu = getattr(eu, proj)
                lc = getattr(ec, proj)
                assert lu.w_lat.grad is not None and lc.w_lat.grad is not None
                assert torch.allclose(
                    lc.w_lat.grad, lu.w_lat.grad, atol=1e-4, rtol=1e-4
                )
                assert lu.scale_mult.grad is not None and lc.scale_mult.grad is not None
                assert torch.allclose(
                    lc.scale_mult.grad, lu.scale_mult.grad, atol=1e-4, rtol=1e-4
                )
                assert torch.allclose(
                    lc.cb_params["4"].grad,
                    lu.cb_params["4"].grad,
                    atol=1e-4,
                    rtol=1e-4,
                )
                if proj == "down_proj":
                    assert (
                        lu.cs_mult is not None
                        and lc.cs_mult is not None
                        and lu.cs_mult.grad is not None
                        and lc.cs_mult.grad is not None
                    )
                    assert torch.allclose(
                        lc.cs_mult.grad, lu.cs_mult.grad, atol=1e-4, rtol=1e-4
                    )
                else:
                    assert lu.cs_mult is None and lc.cs_mult is None
    finally:
        wrap_u.close()
        wrap_c.close()


@pytest.mark.parametrize("surrogate", ["ste", "rfs"])
def test_stacked_moe_shard_v5_parity(surrogate: str):
    """Verify _StackedMoEShardV5 matches per-module FakeQuantLinearV5 on fwd, bwd, project, export."""
    import torch.nn.functional as F
    from torch import nn

    from hi2.encode_v5 import encode_rows_v5
    from hi2.format_v5 import assemble_v5_from_blocks
    from hi2.moe import unfuse_experts
    from hi2.qad_v5 import FakeQuantLinearV5, _PreRotUnfusedExpertsV5

    class _DummyFusedMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(4, 256, 128) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(4, 128, 128) * 0.1)
            self.act_fn = F.silu

    class _Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _DummyFusedMoE()

    def _build_quantized_blk() -> _Blk:
        torch.manual_seed(17)
        blk = _Blk()
        unfuse_experts(blk)
        for mname, mod in list(blk.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            enc = encode_rows_v5(
                mod.weight.detach(), torch.ones(128), 4, codebook="gauss_lm_i8"
            )
            qt = assemble_v5_from_blocks(
                [enc.codes[:64], enc.codes[64:]],
                torch.tensor([4, 4], dtype=torch.uint8),
                enc.row_scale,
                128,
                128,
                codebook="gauss_lm_i8",
            )
            blk.set_submodule(
                mname,
                FakeQuantLinearV5(
                    qt,
                    name=f"model.layers.0.mlp.{mname}.weight",
                    ste_latents=True,
                    train_codebook=True,
                    train_col_scale=True,
                    surrogate=surrogate,
                ),
            )
        return blk

    blk_ref = _build_quantized_blk()
    blk_stk = _build_quantized_blk()
    wrap_ref = _PreRotUnfusedExpertsV5(
        blk_ref.experts,
        devs=[torch.device("cpu"), torch.device("cpu")],
        stacked_shards=False,
    )
    wrap_stk = _PreRotUnfusedExpertsV5(
        blk_stk.experts,
        devs=[torch.device("cpu"), torch.device("cpu")],
        stacked_shards=True,
    )
    try:
        assert all(st is not None for st in wrap_stk._stacked_list)
        assert len(wrap_stk.consumed_mnames) == 12

        torch.manual_seed(31)
        x1 = torch.randn(8, 128)
        idx1 = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [2, 0], [3, 1]],
            dtype=torch.int64,
        )
        w1 = torch.full((8, 2), 0.5)
        x2 = torch.randn(8, 128)
        idx2 = idx1.flip(-1)
        w2 = torch.full((8, 2), 0.25)

        wrap_ref.prepare_step(grad=True)
        out_r1 = wrap_ref(x1, idx1, w1)
        out_r2 = wrap_ref(x2, idx2, w2)
        ((out_r1**2).sum() + (out_r2**2).sum()).backward()
        wrap_ref.finish_step()

        wrap_stk.prepare_step(grad=True)
        out_s1 = wrap_stk(x1, idx1, w1)
        out_s2 = wrap_stk(x2, idx2, w2)
        ((out_s1**2).sum() + (out_s2**2).sum()).backward()
        wrap_stk.finish_step()

        assert torch.allclose(out_s1, out_r1, atol=1e-4, rtol=1e-4)
        assert torch.allclose(out_s2, out_r2, atol=1e-4, rtol=1e-4)

        for ei in range(4):
            s_i = ei // 2
            le = ei % 2
            st = wrap_stk._stacked_list[s_i]
            assert st is not None
            eu = blk_ref.experts[ei]
            for proj, grp in (
                ("gate_proj", st.gate),
                ("up_proj", st.up),
                ("down_proj", st.down),
            ):
                lu = getattr(eu, proj)
                assert torch.allclose(
                    grp.w_lat.grad[le], lu.w_lat.grad, atol=1e-4, rtol=1e-4
                )
                assert torch.allclose(
                    grp.scale_mult.grad[le], lu.scale_mult.grad, atol=1e-4, rtol=1e-4
                )
                assert torch.allclose(
                    grp.cb_param.grad[le], lu.cb_params["4"].grad, atol=1e-4, rtol=1e-4
                )
                if proj == "down_proj":
                    assert torch.allclose(
                        grp.cs_mult.grad[le], lu.cs_mult.grad, atol=1e-4, rtol=1e-4
                    )

        opt_ref = torch.optim.AdamW(blk_ref.parameters(), lr=2e-2, eps=1e-12)
        opt_stk = torch.optim.AdamW(wrap_stk.parameters(), lr=2e-2, eps=1e-12)
        opt_ref.step()
        opt_stk.step()
        wrap_ref.project_all()
        wrap_stk.project_all()

        stk_exported = {
            qt_base: qt for qt_base, _ref, qt in wrap_stk.export_stacked_v5(True)
        }
        for ei in range(4):
            eu = blk_ref.experts[ei]
            for proj in ("gate_proj", "up_proj", "down_proj"):
                lu = getattr(eu, proj)
                qt_ref = lu.export_v5()
                qt_stk = stk_exported[f"model.layers.0.mlp.experts.{ei}.{proj}"]
                assert torch.equal(qt_stk.codes, qt_ref.codes)
                assert torch.allclose(qt_stk.row_scale, qt_ref.row_scale, atol=1e-5)
                assert (
                    qt_stk.codebook_tables is not None
                    and qt_ref.codebook_tables is not None
                )
                assert torch.equal(qt_stk.codebook_tables[4], qt_ref.codebook_tables[4])
                if qt_ref.col_scale is not None:
                    assert torch.allclose(qt_stk.col_scale, qt_ref.col_scale, atol=1e-4)
    finally:
        wrap_ref.close()
        wrap_stk.close()


def test_frozen_qad_fastpaths_indexer_and_ple_parity():
    """Verify indexer causal mask short-circuit and PLE sequence cache match unpatched outputs."""
    from torch import nn

    from hi2.qad_v5 import _frozen_qad_fastpaths

    class _DummyIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.compress_ratio = 4
            self.block_topk = 4
            self.p = nn.Parameter(torch.ones(1), requires_grad=False)
            self.calls = 0

        def forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=None,
        ):
            self.calls += 1
            if attention_mask.dtype == torch.bool:
                return attention_mask
            min_dt = torch.finfo(attention_mask.dtype).min
            return torch.where(
                attention_mask == 0, attention_mask.new_zeros(()), min_dt
            )

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.indexer = _DummyIndexer()

    class _DummyPLE(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)
            for p in self.parameters():
                p.requires_grad_(False)
            self.calls = 0

        def forward(
            self,
            hidden_states,
            ple_input_ids=None,
            past_key_values=None,
            conv_mask=None,
        ):
            self.calls += 1
            return self.proj(hidden_states)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _DummyAttn()
            self.ple = _DummyPLE()

    layer = _DummyLayer()
    x0 = torch.randn(1, 16, 8)
    x1 = torch.randn(1, 16, 8)
    bool_mask = torch.tril(torch.ones(16, 16, dtype=torch.bool)).reshape(1, 1, 16, 16)
    f_mask = torch.where(
        bool_mask, torch.zeros(1, 1, 16, 16), torch.finfo(torch.float32).min
    )
    big_mask = torch.tril(torch.ones(20, 20, dtype=torch.bool)).reshape(1, 1, 20, 20)

    ref_b = layer.self_attn.indexer(x0, None, bool_mask)
    ref_f = layer.self_attn.indexer(x0, None, f_mask)
    ref_ple0 = layer.ple(x0)
    ref_ple1 = layer.ple(x1)
    layer.self_attn.indexer.calls = 0
    layer.ple.calls = 0

    seq_ref: list[int | None] = [None]
    orig_idx_fwd = layer.self_attn.indexer.forward
    orig_ple_fwd = layer.ple.forward
    with _frozen_qad_fastpaths(layer, seq_ref):
        out_b = layer.self_attn.indexer(x0, None, bool_mask)
        out_f = layer.self_attn.indexer(x0, None, f_mask)
        assert torch.equal(out_b, ref_b)
        assert torch.equal(out_f, ref_f)
        assert layer.self_attn.indexer.calls == 0

        # Exceeds compress_ratio * block_topk -> falls back cleanly
        _ = layer.self_attn.indexer(x0, None, big_mask)
        assert layer.self_attn.indexer.calls == 1
        # Non-empty past_key_values -> falls back cleanly
        _ = layer.self_attn.indexer(x0, None, bool_mask, past_key_values=object())
        assert layer.self_attn.indexer.calls == 2

        seq_ref[0] = 0
        p0_a = layer.ple(x0)
        p0_b = layer.ple(x0)
        seq_ref[0] = 1
        p1_a = layer.ple(x1)
        p1_b = layer.ple(x1)
        assert torch.allclose(p0_a, ref_ple0, atol=1e-6)
        assert torch.allclose(p0_b, ref_ple0, atol=1e-6)
        assert torch.allclose(p1_a, ref_ple1, atol=1e-6)
        assert torch.allclose(p1_b, ref_ple1, atol=1e-6)
        assert layer.ple.calls == 2

    assert layer.self_attn.indexer.forward == orig_idx_fwd
    assert layer.ple.forward == orig_ple_fwd


def test_frozen_qad_fastpaths_caches_frozen_attn_and_skips_trainable():
    """Verify cache_attn=True caches frozen self_attn/linear_attn outputs and skips trainable ones."""
    from torch import nn

    from hi2.qad_v5 import _frozen_qad_fastpaths

    class _DummySelfAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)
            for p in self.parameters():
                p.requires_grad_(False)
            self.calls = 0

        def forward(self, hidden_states, past_key_values=None):
            self.calls += 1
            return self.proj(hidden_states), None

    class _DummyLinAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)
            for p in self.parameters():
                p.requires_grad_(False)
            self.calls = 0

        def forward(self, hidden_states, cache_params=None):
            self.calls += 1
            return self.proj(hidden_states)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _DummySelfAttn()
            self.linear_attn = _DummyLinAttn()

    layer = _DummyLayer()
    x0 = torch.randn(1, 8, 8)
    seq_ref: list[int | None] = [0]

    ref_sa0, ref_sa1 = layer.self_attn(x0)
    ref_la = layer.linear_attn(x0)
    layer.self_attn.calls = 0
    layer.linear_attn.calls = 0

    with _frozen_qad_fastpaths(layer, seq_ref, cache_attn=False):
        _ = layer.self_attn(x0)
        _ = layer.self_attn(x0)
        _ = layer.linear_attn(x0)
        _ = layer.linear_attn(x0)
        assert layer.self_attn.calls == 2
        assert layer.linear_attn.calls == 2

        with _frozen_qad_fastpaths(layer, seq_ref, cache_attn=True):
            sa_a0, sa_a1 = layer.self_attn(x0)
            sa_b0, sa_b1 = layer.self_attn(x0)
            la_a = layer.linear_attn(x0)
            la_b = layer.linear_attn(x0)
            assert sa_a1 is None and sa_b1 is None and ref_sa1 is None
            assert torch.allclose(sa_a0, ref_sa0, atol=1e-6)
            assert torch.allclose(sa_b0, ref_sa0, atol=1e-6)
            assert torch.allclose(la_a, ref_la, atol=1e-6)
            assert torch.allclose(la_b, ref_la, atol=1e-6)
            assert layer.self_attn.calls == 3
            assert layer.linear_attn.calls == 3

            # Non-None cache / KV bypasses cache cleanly
            _ = layer.self_attn(x0, past_key_values=object())
            _ = layer.linear_attn(x0, cache_params=object())
            assert layer.self_attn.calls == 4
            assert layer.linear_attn.calls == 4

            # Trainable module skips cache and preserves gradients
            layer.self_attn.proj.weight.requires_grad_(True)
            sa_t, _ = layer.self_attn(x0)
            assert sa_t.requires_grad
            assert layer.self_attn.calls == 5
