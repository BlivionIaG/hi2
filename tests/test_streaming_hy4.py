# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""End-to-end streaming HI2 v4.1 tests on a tiny synthetic HYV4Flash-like BF16 model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from hi2.checkpoint import (
    DEFAULT_EXCLUDE,
    validate_checkpoint,
    verify_checkpoint,
    weight_map,
)
from hi2.encode_v4 import quantize_linear_v4
from hi2.format_v4 import (
    HI2V4Checkpoint,
    build_stack_v4,
    dequantize_v4,
)
from hi2.pipeline import RunConfig, plan
from hi2.qad_streaming_v4 import (
    FakeQuantFusedExpertsV4,
    _PartV4,
    _StackedProjV4,
)
from hi2.qad_v4 import v41_default_options
from hi2.streaming_v4 import (
    probe_activation_ranges,
    quantize_checkpoint_engrams_int8,
    quantize_streaming_v4,
)

H = 128
INTER = 128
N_EXP = 4
TOP_K = 2
HC_MULT = 4
VOCAB = 64
ENGRAM_VOCAB = 128
ENGRAM_DIM = 32


class _TinyClampedExperts(nn.Module):
    def __init__(self, swiglu_limit: float = 10.0):
        super().__init__()
        self.num_experts = N_EXP
        self.swiglu_limit = swiglu_limit
        self.gate_up_proj = nn.Parameter(
            torch.empty(N_EXP, 2 * INTER, H, dtype=torch.bfloat16)
        )
        self.down_proj = nn.Parameter(
            torch.empty(N_EXP, H, INTER, dtype=torch.bfloat16)
        )

    def forward(
        self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ):
        out = torch.zeros_like(x)
        for e in range(N_EXP):
            tok, pos = torch.where(top_k_index == e)
            if tok.numel() == 0:
                continue
            g, u = F.linear(x[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            g = g.clamp(max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            y = (
                F.linear(F.silu(g) * u, self.down_proj[e])
                * top_k_weights[tok, pos, None]
            )
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class _TinyEngram(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(ENGRAM_VOCAB, ENGRAM_DIM, dtype=torch.bfloat16)


class _TinyEngramLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.multi_head_embedding = _TinyEngram()
        self.value_proj = nn.Linear(ENGRAM_DIM, H, bias=False, dtype=torch.bfloat16)

    def forward(
        self, h_streams: torch.Tensor, ngram_tokens: torch.Tensor | None = None
    ):
        if ngram_tokens is None:
            return torch.zeros_like(h_streams)
        emb = self.multi_head_embedding.embedding(ngram_tokens % ENGRAM_VOCAB).to(
            h_streams.dtype
        )
        return self.value_proj(emb)[:, :, None, :] * 0.05


class _TinyDecoderLayer(nn.Module):
    def __init__(self, sparse: bool, attention_type: str):
        super().__init__()
        self.attention_type = attention_type
        self.q_proj = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        self.engram_layer = _TinyEngramLayer() if sparse else None
        if sparse:
            self.mlp = nn.Module()
            self.mlp.routed_expert_down_proj = nn.Linear(
                H, H, bias=False, dtype=torch.bfloat16
            )
            self.mlp.routed_expert_up_proj = nn.Linear(
                H, H, bias=False, dtype=torch.bfloat16
            )
            self.mlp.gate = nn.Linear(H, N_EXP, bias=False, dtype=torch.float32)
            self.mlp.experts = _TinyClampedExperts(swiglu_limit=10.0)
            self.mlp.shared_experts = nn.Module()
            self.mlp.shared_experts.gate_proj = nn.Linear(
                H, INTER, bias=False, dtype=torch.bfloat16
            )
            self.mlp.shared_experts.up_proj = nn.Linear(
                H, INTER, bias=False, dtype=torch.bfloat16
            )
            self.mlp.shared_experts.down_proj = nn.Linear(
                INTER, H, bias=False, dtype=torch.bfloat16
            )
        else:
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(H, INTER, bias=False, dtype=torch.bfloat16)
            self.mlp.up_proj = nn.Linear(H, INTER, bias=False, dtype=torch.bfloat16)
            self.mlp.down_proj = nn.Linear(INTER, H, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states, attention_mask=None, ngram_tokens=None, **_):
        if self.engram_layer is not None:
            assert (
                self.engram_layer.multi_head_embedding.embedding.weight.device.type
                == "cpu"
            )
            hidden_states = hidden_states + self.engram_layer(
                hidden_states, ngram_tokens
            )
        x = hidden_states[:, :, 0, :]
        h = x + 0.05 * self.o_proj(self.q_proj(x))
        if hasattr(self.mlp, "experts"):
            # Force expert 3 to get 0 tokens so fallback is always exercised.
            scores = self.mlp.gate(h.float().reshape(-1, H))
            scores[:, 3] = -1e9
            wts, idx = torch.topk(scores.softmax(dim=-1), TOP_K, dim=-1)
            r_in = self.mlp.routed_expert_down_proj(h.reshape(-1, H))
            r_out = self.mlp.experts(r_in, idx, wts.to(h.dtype))
            r_out = self.mlp.routed_expert_up_proj(r_out).reshape_as(h)
            sh = self.mlp.shared_experts.down_proj(
                F.silu(self.mlp.shared_experts.gate_proj(h))
                * self.mlp.shared_experts.up_proj(h)
            )
            mlp_out = r_out + sh
        else:
            mlp_out = self.mlp.down_proj(
                F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
            )
        return hidden_states + 0.05 * mlp_out[:, :, None, :].expand(-1, -1, HC_MULT, -1)


class _TinyHY4TextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, H, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(
            [
                _TinyDecoderLayer(sparse=False, attention_type="sliding_attention"),
                _TinyDecoderLayer(sparse=True, attention_type="indexed_attention"),
            ]
        )

    def forward(self, input_ids, **_):
        h = (
            self.embed_tokens(input_ids)
            .unsqueeze(2)
            .expand(-1, -1, HC_MULT, -1)
            .contiguous()
        )
        for layer in self.layers:
            h = layer(h, ngram_tokens=input_ids)
        return h


class _TinyHY4Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _TinyHY4TextModel()

    def forward(self, input_ids, **_):
        return self.model.language_model(input_ids)


def _build_synthetic_hy4_checkpoint(root: Path) -> tuple[Path, torch.Tensor]:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    model = _TinyHY4Model()
    with torch.no_grad():
        for _name, prm in model.named_parameters():
            if prm.is_floating_point():
                prm.copy_(
                    (torch.randn_like(prm, dtype=torch.float32) * 0.02).to(prm.dtype)
                )

    sd = {
        k.replace("model.language_model.", "model."): v.detach().cpu()
        for k, v in model.state_dict().items()
    }
    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    engram_ref = sd[engram_key].clone()

    # Shard 1 holds only the huge Engram table (untouched during quantization -> file-copied).
    # Shard 2 holds L0 + L1 model weights.
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    s1_tensors = {engram_key: sd.pop(engram_key)}
    s2_tensors = sd
    save_file(s1_tensors, root / shard1)
    save_file(s2_tensors, root / shard2)

    wmap = dict.fromkeys(s1_tensors, shard1)
    wmap.update(dict.fromkeys(s2_tensors, shard2))
    total_size = sum(t.numel() * t.element_size() for t in s1_tensors.values()) + sum(
        t.numel() * t.element_size() for t in s2_tensors.values()
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2
        )
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "hy_v4_flash",
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "text_config": {
                    "model_type": "hy_v4_flash_text",
                    "hidden_size": H,
                    "num_hidden_layers": 2,
                    "num_local_experts": N_EXP,
                },
            },
            indent=2,
        )
    )
    return root, engram_ref


def test_hy4_plan_auto_selects_streaming_and_stacked(tmp_path):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src")
    rc = RunConfig(src=src, dst=tmp_path / "dst", workdir=tmp_path / "work")
    out = plan(rc, log=lambda *_: None)
    assert out["execution_mode"] == "streaming"
    assert out["moe_layout"] == "stacked"
    assert out["model_dtype"] == "auto"
    assert out["eligible"]["fused_expert_tensors"] == 2
    assert out["eligible"]["fused_logical_tensors"] == N_EXP * 3
    assert out["resource_estimates"]["full_model_stages"] == []


def test_streaming_hy4_datafree_sharded_and_engram_passthrough(tmp_path):
    src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / "src")
    dst = tmp_path / "dst"
    rep = quantize_streaming_v4(
        src,
        dst,
        target_bpw=3.5,
        moe_layout="stacked",
        max_shard_mb=1,  # force sharded index output
        workdir=tmp_path / "work",
        verify=True,
        log=lambda *_: None,
    )
    assert rep["mode"] == "streaming"
    assert rep["quantized_layers"] > 0
    assert (dst / "model.safetensors.index.json").is_file()
    wout = weight_map(dst)
    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    assert engram_key in wout
    with safe_open(dst / wout[engram_key], "pt") as f:
        got_engram = f.get_tensor(engram_key)
        assert got_engram.dtype == torch.bfloat16
        assert torch.equal(got_engram, engram_ref)
    assert "model.layers.1.mlp.experts.gate_up.hi2v4_part_off" in wout
    assert "model.layers.1.mlp.experts.down.hi2v4_part_off" in wout
    assert rep["verification"]["structural"]["ok"] is True
    assert rep["verification"]["numerical"]["checked"] > 0


def test_streaming_hy4_calibrated_bf16_mmap_and_expert_fallback(tmp_path):
    src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / "src")
    dst = tmp_path / "dst_cal"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    calib_ids = torch.randint(0, VOCAB, (4, 16))
    rep = quantize_streaming_v4(
        src,
        dst,
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        expert_min_tokens=32,
        moe_layout="stacked",
        model_dtype="auto",
        workdir=tmp_path / "work_cal",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    cal = rep["calibration"]
    assert cal["calibrated"] is True
    # 4 experts * 2 projections mapped (gate_proj/up_proj + down_proj -> 3 per expert = 12)
    assert cal["total_experts"] == N_EXP * 3
    # Expert 3 was forced to 0 routed tokens across all projections
    assert cal["zero_token_experts"] >= 3
    assert cal["fallback_experts"] >= 3
    assert rep["quantization_config"]["rounding"] == "gptq"
    assert rep["quantization_config"]["moe_layout"] == "stacked"

    val = validate_checkpoint(dst, log=lambda *_: None)
    assert val["ok"] is True
    assert val["stacks"] == 2
    num = verify_checkpoint(src, dst, max_tensors=12, log=lambda *_: None)
    assert num["checked"] == 12

    ck = HI2V4Checkpoint(dst)
    assert "model.layers.1.mlp.experts.gate_up" in ck.stacked
    assert "model.layers.1.mlp.experts.down" in ck.stacked
    # Verify DEFAULT_EXCLUDE kept routers and engram tables out of quantized tensors.
    import regex as re_mod

    exc = re_mod.compile(DEFAULT_EXCLUDE)
    assert exc.search("model.layers.1.mlp.gate.weight") is not None
    assert (
        exc.search("model.layers.1.engram_layer.multi_head_embedding.embedding.weight")
        is not None
    )
    # Verify Engram table survived unchanged.
    wout = weight_map(dst)
    with safe_open(
        dst / wout["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"],
        "pt",
    ) as f:
        assert torch.equal(
            f.get_tensor(
                "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
            ),
            engram_ref,
        )


def test_hy4_dense_dtype_fp16_and_hardlink_engram(tmp_path):
    src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / "src_fp16")
    dst = tmp_path / "dst_fp16"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    calib_ids = torch.randint(0, VOCAB, (2, 16))
    rep = quantize_streaming_v4(
        src,
        dst,
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        expert_min_tokens=16,
        moe_layout="stacked",
        model_dtype="auto",
        dense_dtype="float16",
        hardlink_untouched=True,
        include=r"\.mlp\.experts\.",
        workdir=tmp_path / "work_fp16",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    assert rep["dense_dtype"] == "float16"
    assert rep["quantization_config"]["dense_dtype"] == "float16"

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["torch_dtype"] == "float16"

    wout = weight_map(dst)
    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    engram_shard = dst / wout[engram_key]
    src_engram_shard = src / "model-00001-of-00002.safetensors"
    assert engram_shard.stat().st_ino == src_engram_shard.stat().st_ino
    with safe_open(engram_shard, "pt") as f:
        t_eng = f.get_tensor(engram_key)
        assert t_eng.dtype == torch.bfloat16
        assert torch.equal(t_eng, engram_ref)

    with safe_open(dst / wout["model.layers.0.q_proj.weight"], "pt") as f:
        assert f.get_tensor("model.layers.0.q_proj.weight").dtype == torch.float16
    with safe_open(dst / wout["model.embed_tokens.weight"], "pt") as f:
        assert f.get_tensor("model.embed_tokens.weight").dtype == torch.float16
    with safe_open(dst / wout["model.layers.1.mlp.gate.weight"], "pt") as f:
        assert f.get_tensor("model.layers.1.mlp.gate.weight").dtype == torch.float32


def test_hy4_probe_activation_ranges(tmp_path):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src_probe")
    probe_json = tmp_path / "probe.json"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    calib_ids = torch.randint(0, VOCAB, (4, 16))
    rep = probe_activation_ranges(
        src,
        calib_ids=calib_ids,
        device="cpu",
        out_path=probe_json,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    assert probe_json.is_file()
    assert rep["n_layers"] == 2
    assert rep["calib_tokens"] == 64
    assert rep["fp16_overflow_risk"] == []
    assert rep["nonfinite_modules"] == []
    assert "layer" in rep["global_by_module"]
    assert rep["global_by_module"]["layer"]["out_max"] > 0.0
    assert len(rep["per_layer"]) == 2


def test_load_token_windows_streaming_chat_jsonl(tmp_path):
    from types import SimpleNamespace

    from hi2.export_v4 import _load_token_windows

    p = tmp_path / "mix.jsonl"
    recs = [
        {"messages": [{"role": "user", "content": "one two three four five"}]},
        {"text": "six seven eight nine ten eleven twelve"},
        {
            "messages": [
                {"role": "user", "content": "thirteen fourteen fifteen sixteen"}
            ]
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    class _FakeTok:
        def __call__(self, text: str, return_tensors=None, add_special_tokens=False):
            toks = [len(w) for w in text.split()]
            return SimpleNamespace(input_ids=torch.tensor([toks], dtype=torch.long))

    win = _load_token_windows(p, _FakeTok(), n_seq=2, seq_len=6)
    assert win.shape == (2, 6)


def test_hy4_streaming_qad_ste_and_scales_end_to_end(tmp_path):
    for mode in ("ste", "scales"):
        src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / f"src_{mode}")
        dst = tmp_path / f"dst_{mode}"

        def meta_factory():
            with torch.device("meta"):
                return _TinyHY4Model()

        calib_ids = torch.randint(0, VOCAB, (6, 16))
        rep = quantize_streaming_v4(
            src,
            dst,
            target_bpw=3.5,
            calib_ids=calib_ids,
            allow_short_calib=True,
            expert_min_tokens=16,
            moe_layout="stacked",
            model_dtype="auto",
            dense_dtype="float16",
            include=r"\.mlp\.experts\.",
            qad=True,
            qad_mode=mode,
            qad_steps=4,
            qad_batch=2,
            qad_val=2,
            workdir=tmp_path / f"work_{mode}",
            verify=True,
            model_factory=meta_factory,
            log=lambda *_: None,
        )
        assert rep["quantization_config"]["qad"] is True
        assert rep["qad"]["enabled"] is True
        assert rep["qad"]["mode"] == mode
        assert len(rep["qad"]["layers"]) == 1
        qinfo = rep["qad"]["layers"][0]
        assert qinfo["layer"] == 1
        assert qinfo["val_after"] <= qinfo["val_before"]
        val = validate_checkpoint(dst, log=lambda *_: None)
        assert val["ok"] is True
        num = verify_checkpoint(src, dst, max_tensors=8, log=lambda *_: None)
        assert num["checked"] == 8
        assert isinstance(engram_ref, torch.Tensor)


def test_hy4_qad_unvisited_expert_col_scale_consistency():
    torch.manual_seed(0)
    mod = _TinyClampedExperts(swiglu_limit=10.0)
    nn.init.normal_(mod.gate_up_proj, std=0.05)
    nn.init.normal_(mod.down_proj, std=0.05)

    nb_gu = torch.full((INTER,), 4, dtype=torch.uint8)
    nb_dn = torch.full((H,), 3, dtype=torch.uint8)
    gu_orig = []
    dn_orig = []
    for e in range(N_EXP):
        g_w, u_w = mod.gate_up_proj[e].detach().float().chunk(2, dim=0)
        d_w = mod.down_proj[e].detach().float()
        qt_g = quantize_linear_v4(g_w, nb_gu, codebook="gauss_lm", col_scale=None)
        qt_u = quantize_linear_v4(u_w, nb_gu, codebook="gauss_lm", col_scale=None)
        qt_d = quantize_linear_v4(d_w, nb_dn, codebook="gauss_lm", col_scale=None)
        assert qt_g.col_scale is None
        gu_orig.append([qt_g, qt_u])
        dn_orig.append(qt_d)

    fq = FakeQuantFusedExpertsV4(
        mod,
        gu_orig,
        dn_orig,
        devs=[torch.device("cpu")],
        ste_latents=True,
        v4_opts=v41_default_options(),
    )
    opts = fq.make_optimizers(lr_w=1e-2, lr_p=1e-2, lr_cb=1e-2, lr_cs=1e-2)
    x = torch.randn(6, H, dtype=torch.float32)
    top_k_idx = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 1], [1, 2], [2, 0]])
    top_k_w = torch.full((6, 2), 0.5, dtype=torch.float32)

    for opt in opts:
        opt.zero_grad()
    y = fq(x, top_k_idx, top_k_w)
    y.pow(2).mean().backward()
    for opt in opts:
        opt.step()
    fq.project()

    gu_all, dn_all = fq.export_stacks(only_visited=True)
    fq.close()

    # Both stacks must pass build_stack_v4 despite expert 3 being unvisited and PTQ smooth=0.0.
    st_gu = build_stack_v4(gu_all)
    st_dn = build_stack_v4(dn_all)
    assert "col_scale" in st_gu
    assert "col_scale" in st_dn
    assert torch.equal(gu_all[3][0].col_scale, torch.ones(H, dtype=torch.float16))
    assert torch.equal(gu_all[3][1].col_scale, torch.ones(H, dtype=torch.float16))
    assert torch.equal(dn_all[3][0].col_scale, torch.ones(INTER, dtype=torch.float16))
    assert torch.equal(dequantize_v4(gu_all[3][0]), dequantize_v4(gu_orig[3][0]))
    assert torch.equal(dequantize_v4(gu_all[3][1]), dequantize_v4(gu_orig[3][1]))
    assert torch.equal(dequantize_v4(dn_all[3][0]), dequantize_v4(dn_orig[3]))


def test_hy4_streaming_qad_cleanup_encoded(tmp_path):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src_clean")
    dst = tmp_path / "dst_clean"
    workdir = tmp_path / "work_clean"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    calib_ids = torch.randint(0, VOCAB, (6, 16))
    rep = quantize_streaming_v4(
        src,
        dst,
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        expert_min_tokens=16,
        moe_layout="stacked",
        model_dtype="auto",
        dense_dtype="float16",
        include=r"\.mlp\.experts\.",
        qad=True,
        qad_mode="ste",
        qad_steps=2,
        qad_batch=2,
        qad_val=2,
        qad_cleanup_encoded=True,
        workdir=workdir,
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    assert rep["qad"]["enabled"] is True
    assert not (workdir / "encoded" / "layer_001.safetensors").exists()
    assert (workdir / "qad_encoded" / "layer_001.safetensors").is_file()
    assert validate_checkpoint(dst, log=lambda *_: None)["ok"] is True
    assert (
        verify_checkpoint(src, dst, max_tensors=8, log=lambda *_: None)["checked"] == 8
    )


def test_stacked_proj_v4_matches_part_v4_grads():
    torch.manual_seed(42)
    r, k = 12, H
    # Include bitwidths {2, 3, 4} and an exact zero-scale row across both smooth=0 and smooth=0.5.
    row_nbits = torch.tensor([2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4], dtype=torch.uint8)
    opts = v41_default_options()
    for ste_latents in (True, False):
        for col_smooth in (False, True):
            qts = []
            for _ in range(4):
                w = torch.randn(r, k, dtype=torch.float32) * 0.05
                w[0].zero_()
                cs = (0.5 + torch.rand(k, dtype=torch.float16)) if col_smooth else None
                qt = quantize_linear_v4(w, row_nbits, codebook="gauss_lm", col_scale=cs)
                qts.append(qt)

            ref_parts = [
                _PartV4(qt, ste_latents=ste_latents, v4_opts=opts) for qt in qts
            ]
            stacked_cached = _StackedProjV4(
                qts,
                dev=torch.device("cpu"),
                ste_latents=ste_latents,
                v4_opts=opts,
            )
            stacked_auto = _StackedProjV4(
                qts,
                dev=torch.device("cpu"),
                ste_latents=ste_latents,
                v4_opts=opts,
            )

            w_ref = torch.stack([p.stored_weight(True) for p in ref_parts], dim=0)
            w_cached, q_all = stacked_cached.dequant_forward()
            w_auto = stacked_auto.dequant_autograd()
            assert torch.allclose(w_cached, w_ref, atol=1e-6)
            assert torch.allclose(w_auto, w_ref, atol=1e-6)

            dw = torch.randn_like(w_ref)
            (w_ref * dw).sum().backward()
            stacked_cached.dequant_backward(dw, q_all)
            (w_auto * dw).sum().backward()

            for stk in (stacked_cached, stacked_auto):
                for e_i, p in enumerate(ref_parts):
                    for g in p.groups:
                        assert stk.scale_mult.grad is not None
                        assert g.scale_mult.grad is not None
                        assert torch.allclose(
                            stk.scale_mult.grad[e_i, g.rows],
                            g.scale_mult.grad,
                            atol=1e-5,
                            rtol=1e-4,
                        )
                        if g.cb_param is not None:
                            cbp = stk._cb_param(g.nbits)
                            assert cbp is not None and cbp.grad is not None
                            assert g.cb_param.grad is not None
                            assert torch.allclose(
                                cbp.grad[e_i],
                                g.cb_param.grad,
                                atol=1e-5,
                                rtol=1e-4,
                            )
                if ste_latents:
                    assert stk.latent is not None and stk.latent.grad is not None
                    lat_ref = torch.stack([p.latent.grad for p in ref_parts], dim=0)
                    assert torch.allclose(
                        stk.latent.grad, lat_ref, atol=1e-5, rtol=1e-4
                    )

            cs_ref = torch.stack(
                [p.col_scale_fp16_and_ste(True)[1] for p in ref_parts], dim=0
            )
            cs_stk = stacked_cached.col_scale_fp16_and_ste(True)[1]
            assert cs_ref is not None and cs_stk is not None
            assert torch.allclose(cs_stk, cs_ref, atol=1e-6)
            d_cs = torch.randn_like(cs_ref)
            (cs_ref * d_cs).sum().backward()
            (cs_stk * d_cs).sum().backward()
            for e_i, p in enumerate(ref_parts):
                assert p.cs_mult is not None and p.cs_mult.grad is not None
                assert stacked_cached.cs_mult is not None
                assert stacked_cached.cs_mult.grad is not None
                assert torch.allclose(
                    stacked_cached.cs_mult.grad[e_i],
                    p.cs_mult.grad,
                    atol=1e-5,
                    rtol=1e-4,
                )


def test_hy4_export_hardlinks_hf_symlink_snapshots_and_resumes_after_qad_cleanup(
    tmp_path,
):
    import shutil

    raw_src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / "raw_src")
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    snap = tmp_path / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)

    for item in raw_src.iterdir():
        if item.suffix == ".safetensors":
            blob_target = blobs / f"blob_{item.name}"
            shutil.move(str(item), str(blob_target))
            (snap / item.name).symlink_to(Path("../..") / "blobs" / blob_target.name)
        else:
            shutil.copy2(item, snap / item.name)

    dst = tmp_path / "dst_hf"
    workdir = tmp_path / "work_hf"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    calib_ids = torch.randint(0, VOCAB, (6, 16))
    kwargs = dict(
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        expert_min_tokens=16,
        moe_layout="stacked",
        model_dtype="auto",
        dense_dtype="float16",
        hardlink_untouched=True,
        include=r"\.mlp\.experts\.",
        qad=True,
        qad_mode="ste",
        qad_steps=2,
        qad_batch=2,
        qad_val=2,
        qad_cleanup_encoded=True,
        workdir=workdir,
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    rep = quantize_streaming_v4(snap, dst, **kwargs)
    assert rep["qad"]["enabled"] is True
    assert not (workdir / "encoded" / "layer_001.safetensors").exists()

    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    wout = weight_map(dst)
    out_engram_shard = dst / wout[engram_key]
    real_blob = blobs / "blob_model-00001-of-00002.safetensors"
    assert not out_engram_shard.is_symlink()
    assert out_engram_shard.is_file()
    assert out_engram_shard.stat().st_ino == real_blob.stat().st_ino
    with safe_open(out_engram_shard, "pt") as f:
        assert torch.equal(f.get_tensor(engram_key), engram_ref)
    assert validate_checkpoint(dst, log=lambda *_: None)["ok"] is True
    assert (
        verify_checkpoint(snap, dst, max_tensors=8, log=lambda *_: None)["checked"] == 8
    )

    # Simulate an interrupted prior export and verify QAD-cleanup resume succeeds cleanly.
    stale_pending = dst / ".pending-shard-00099.safetensors"
    stale_pending.write_bytes(b"stale")
    rep2 = quantize_streaming_v4(snap, dst, **kwargs)
    assert not stale_pending.exists()
    assert rep2["qad"]["trained_layers"] == 1
    assert rep2["qad"]["steps"] == 2
    assert validate_checkpoint(dst, log=lambda *_: None)["ok"] is True
    assert (
        verify_checkpoint(snap, dst, max_tensors=8, log=lambda *_: None)["checked"] == 8
    )


def test_hy4_engram_int8_streaming_and_post_export(tmp_path):
    from hi2.model_loader import build_meta_model, materialize_module_from_safetensors

    src, engram_ref = _build_synthetic_hy4_checkpoint(tmp_path / "src_eq")
    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    scale_key = (
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv"
    )

    dst_direct = tmp_path / "dst_eq_direct"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    rep_direct = quantize_streaming_v4(
        src,
        dst_direct,
        target_bpw=3.5,
        dense_dtype="float16",
        engram_quant="int8",
        include=r"\.mlp\.experts\.",
        workdir=tmp_path / "work_eq_direct",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    assert rep_direct["engram_quant"]["scheme"] == "per_row_sym_int8"
    assert rep_direct["engram_quant"]["tables"] == 1
    assert rep_direct["engram_quant"]["max_nmse"] < 1e-4
    cfg_d = json.loads((dst_direct / "config.json").read_text())
    assert cfg_d["quantization_config"]["engram_quant"]["scheme"] == "per_row_sym_int8"
    assert validate_checkpoint(dst_direct, log=lambda *_: None)["ok"] is True

    wmap_d = weight_map(dst_direct)
    assert engram_key in wmap_d and scale_key in wmap_d
    with safe_open(dst_direct / wmap_d[engram_key], "pt") as f:
        q_w = f.get_tensor(engram_key)
        q_s = f.get_tensor(scale_key)
        assert q_w.dtype == torch.int8
        assert q_s.dtype == torch.float16
        deq = q_w.float() * q_s.float().unsqueeze(-1)
        nmse = (engram_ref.float() - deq).pow(2).sum() / engram_ref.float().pow(2).sum()
        assert float(nmse) < 1e-4

    # Verify _MmapEmbeddingTable dequantizes INT8 + scale cleanly
    m = meta_factory()
    layer1 = m.model.language_model.layers[1]
    handles = materialize_module_from_safetensors(
        layer1,
        "model.language_model.layers.1",
        dst_direct,
        wmap_d,
        target_dtype=torch.float16,
    )
    assert len(handles) >= 1
    out_emb = layer1.engram_layer.multi_head_embedding.embedding(
        torch.tensor([[0, 3, 7]])
    )
    assert out_emb.dtype == torch.float16
    ref_emb = engram_ref[[0, 3, 7]].to(torch.float16)
    assert torch.allclose(out_emb.float(), ref_emb.float(), atol=0.05)

    # Post-export conversion on a checkpoint originally exported with stock BF16 Engram
    dst_post = tmp_path / "dst_eq_post"
    quantize_streaming_v4(
        src,
        dst_post,
        target_bpw=3.5,
        dense_dtype="float16",
        hardlink_untouched=True,
        engram_quant="none",
        include=r"\.mlp\.experts\.",
        workdir=tmp_path / "work_eq_post",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    engram_blob_inode = (src / "model-00001-of-00002.safetensors").stat().st_ino
    eq_res = quantize_checkpoint_engrams_int8(
        dst_post, chunk_rows=32, log=lambda *_: None
    )
    assert eq_res["tables"] == 1
    assert eq_res["max_nmse"] < 1e-4
    with safe_open(src / "model-00001-of-00002.safetensors", "pt") as f:
        assert f.get_tensor(engram_key).dtype == torch.bfloat16
    assert (src / "model-00001-of-00002.safetensors").stat().st_ino == engram_blob_inode
    wmap_p = weight_map(dst_post)
    with safe_open(dst_post / wmap_p[engram_key], "pt") as f:
        assert f.get_tensor(engram_key).dtype == torch.int8
        assert f.get_tensor(scale_key).dtype == torch.float16
    assert validate_checkpoint(dst_post, log=lambda *_: None)["ok"] is True
    _ = build_meta_model


def test_hy4_shard_boundary_never_splits_hi2v4_or_engram_groups(tmp_path):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src_split")
    dst = tmp_path / "dst_split"

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    rep = quantize_streaming_v4(
        src,
        dst,
        target_bpw=3.5,
        dense_dtype="float16",
        engram_quant="int8",
        moe_layout="stacked",
        max_shard_mb=0.05,  # type: ignore[arg-type]
        include=r"\.mlp\.experts\.",
        workdir=tmp_path / "work_split",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    assert rep["shards"] > 2
    assert validate_checkpoint(dst, log=lambda *_: None)["ok"] is True

    wmap = weight_map(dst)
    engram_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    scale_key = (
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv"
    )
    assert wmap[engram_key] == wmap[scale_key]
    for base in (
        "model.layers.1.mlp.experts.gate_up",
        "model.layers.1.mlp.experts.down",
    ):
        shards_for_base = {v for k, v in wmap.items() if k.startswith(base + ".hi2v4_")}
        assert len(shards_for_base) == 1


def test_hy4_streaming_refuses_32k_and_64k_moe_calib_without_override(tmp_path):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src_guard")
    for seqs in (16, 32):
        calib_ids = torch.randint(0, VOCAB, (seqs, 2048))
        with pytest.raises(ValueError, match="MoE"):
            quantize_streaming_v4(
                src,
                tmp_path / f"dst_{seqs}",
                target_bpw=3.5,
                calib_ids=calib_ids,
                workdir=tmp_path / f"work_{seqs}",
                verify=False,
                log=lambda *_: None,
            )


def test_streaming_post_gptq_col_scale_keeps_w13_clean_and_multigpu_deterministic(
    tmp_path,
):
    src, _ = _build_synthetic_hy4_checkpoint(tmp_path / "src_det")

    def meta_factory():
        with torch.device("meta"):
            return _TinyHY4Model()

    torch.manual_seed(1234)
    calib_ids = torch.randint(0, VOCAB, (4, 16))
    dst1 = tmp_path / "dst_1w"
    dst2 = tmp_path / "dst_2w"

    rep1 = quantize_streaming_v4(
        src,
        dst1,
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        post_gptq_col_scale=True,
        expert_min_tokens=16,
        moe_layout="stacked",
        devices=("cpu",),
        workdir=tmp_path / "work_1w",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )
    rep2 = quantize_streaming_v4(
        src,
        dst2,
        target_bpw=3.5,
        calib_ids=calib_ids,
        allow_short_calib=True,
        post_gptq_col_scale=True,
        expert_min_tokens=16,
        moe_layout="stacked",
        devices=("cpu", "cpu"),
        workdir=tmp_path / "work_2w",
        verify=True,
        model_factory=meta_factory,
        log=lambda *_: None,
    )

    assert rep1["quantization_config"]["post_gptq_col_scale"] is True
    assert rep2["quantization_config"]["post_gptq_col_scale"] is True

    wmap1 = weight_map(dst1)
    wmap2 = weight_map(dst2)
    assert set(wmap1) == set(wmap2)
    # Critical prefill-speed invariant: MoE w13 (`gate_up`) MUST NOT receive col_scale!
    assert "model.layers.1.mlp.experts.gate_up.hi2v4_col_scale" not in wmap1
    # Dense siblings / MoE `down` may receive post-GPTQ col_scale.
    assert any(k.endswith(".hi2v4_col_scale") and ".gate_up." not in k for k in wmap1)

    # Multi-worker Gate: 0 tensor diffs across every exported safetensor key.
    for key in sorted(wmap1):
        with (
            safe_open(dst1 / wmap1[key], "pt") as f1,
            safe_open(dst2 / wmap2[key], "pt") as f2,
        ):
            t1, t2 = f1.get_tensor(key), f2.get_tensor(key)
            assert t1.dtype == t2.dtype and t1.shape == t2.shape
            assert torch.equal(t1, t2), f"multi-worker mismatch on {key}"
    assert rep1["actual_quant_bytes"] == rep2["actual_quant_bytes"]
    assert abs(rep1["modeled_bpw"] - rep2["modeled_bpw"]) == 0.0
