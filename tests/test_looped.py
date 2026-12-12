# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Phase 1 and the teacher pass of a looped model (``hi2.looped``), CPU only.

The fork's tiny Inkling-2 checkpoint (``make_tiny_checkpoint.py``: six layers, layers 2-3
run twice per forward, eight experts, top-2) is the model: its decoder layers need
``block_states`` and, in the second pass, ``messages``, so the generic layer loop cannot
feed them. Set ``INKLING2_TOOLS`` to the fork's ``tools/rdna/inkling2`` directory; the
sibling worktree is found by itself."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("safetensors")
pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402

from hi2.executor import Executor  # noqa: E402
from hi2.looped import (  # noqa: E402
    Call,
    is_looped,
    is_looped_source,
    record_calls,
    schedule,
    teacher_head_inputs,
)
from hi2.moe import unfuse_experts  # noqa: E402
from hi2.pipeline import RunConfig  # noqa: E402


def _load_model(rc, _log=print):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(rc.src, dtype=torch.float32).eval()
    unfuse_experts(m)
    return m


N_SEQ, T = 4, 12
EXPERTS = r"\.mlp\.experts\."


def _tools_dir() -> Path | None:
    cands = (
        [Path(os.environ["INKLING2_TOOLS"])] if os.environ.get("INKLING2_TOOLS") else []
    )
    cands.append(
        Path(__file__).resolve().parents[2] / "vllm-inkling2-merge/tools/rdna/inkling2"
    )
    return next((c for c in cands if (c / "make_tiny_checkpoint.py").exists()), None)


def _import(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    d = _tools_dir()
    if d is None:
        pytest.skip("the fork's tools/rdna/inkling2 is not available (INKLING2_TOOLS)")
    make = _import("hi2_test_make_tiny", d / "make_tiny_checkpoint.py")
    path = tmp_path_factory.mktemp("looped_tiny")
    make.write_checkpoint(path, make.TinySpec(num_hidden_layers=6), seed=11)
    return path


@pytest.fixture(scope="module")
def ids():
    return torch.randint(0, 50, (N_SEQ, T), generator=torch.Generator().manual_seed(5))


def _rc(src, tmp_path, **kw):
    return RunConfig(
        src=src,
        dst=tmp_path / "out",
        workdir=tmp_path / "work",
        include=EXPERTS,
        devices=["cpu"],
        target_bpw=3.5,
        **kw,
    )


@pytest.fixture(scope="module")
def model(src, tmp_path_factory):
    """The tiny model in fp32 with its experts unfused, as phase 1 loads it."""
    return _load_model(
        _rc(src, tmp_path_factory.mktemp("looped_model")), lambda *_: None
    )


def test_only_the_inkling_model_type_takes_the_program(src):
    assert is_looped_source(src)
    assert not is_looped(SimpleNamespace(config=SimpleNamespace(model_type="llama")))
    assert not is_looped(nn.Linear(2, 2))


def test_the_schedule_is_what_the_model_calls(model, ids):
    from hi2.layerwise import find_layers

    path, layers = find_layers(model)
    text = model.get_submodule(path.rsplit(".", 1)[0])
    cfg = text.config
    assert (cfg.loop_layer_index_start, cfg.loop_layer_index_end) == (2, 4)
    sched = schedule(cfg)
    assert [(c.layer, c.messages) for c in sched] == [
        (0, False),
        (1, False),
        (2, False),
        (3, False),
        (2, True),
        (3, True),
        (4, False),
        (5, False),
    ]
    calls = record_calls(model, layers, text, ids)
    assert [(c.layer, c.messages) for c in calls] == [
        (c.layer, c.messages) for c in sched
    ]
    assert all(isinstance(c, Call) for c in calls)
    # what the model gave each call: the pass offset of a loop layer's cache, the masks
    assert [("cache_offset" in c.kwargs) for c in calls] == [c.messages for c in calls]
    assert all(c.kwargs["position_ids"].shape == (1, T) for c in calls)
    assert all("attention_mask" in c.kwargs for c in calls)
    assert all(layers[i] is layer for i, layer in enumerate(layers))  # restored


@pytest.mark.parametrize(("seqs", "atol"), [("1", 1e-5), ("8", 2e-4)])
def test_the_program_reproduces_the_models_head_input(
    model, ids, monkeypatch, seqs, atol
):
    """The replay of ``Inkling2LoopTextModel.forward`` (block states, the messages of the
    second pass, the final attention residual and norm) gives the LM head's input of the
    model's own forward, sequence by sequence."""
    from hi2.qad_common import _head_input

    monkeypatch.setenv("HI2_LOOP_SEQS", seqs)
    with torch.no_grad():
        want = torch.stack([_head_input(model, ids[i : i + 1]) for i in range(N_SEQ)])
    got = teacher_head_inputs(model, ids, Executor("cpu"), log=lambda *_: None)
    assert got.shape == want.shape == (N_SEQ, T, model.config.text_config.hidden_size)
    assert torch.allclose(got, want.float(), rtol=1e-4, atol=atol), (
        (got - want).abs().max()
    )


@pytest.fixture(scope="module")
def src3(tmp_path_factory):
    """Twelve layers in blocks of three, layers 3-8 looped three times."""
    d = _tools_dir()
    if d is None:
        pytest.skip("the fork's tools/rdna/inkling2 is not available (INKLING2_TOOLS)")
    make = _import("hi2_test_make_tiny", d / "make_tiny_checkpoint.py")
    path = tmp_path_factory.mktemp("looped_tiny3")
    spec = make.TinySpec(
        num_hidden_layers=12,
        n_layers_per_attn_res_block=3,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
    )
    make.write_checkpoint(path, spec, seed=13)
    return path


@pytest.fixture(scope="module")
def model3(src3, tmp_path_factory):
    return _load_model(
        _rc(src3, tmp_path_factory.mktemp("looped_model3")), lambda *_: None
    )


def test_three_passes_are_what_the_model_calls(model3, ids):
    from hi2.layerwise import find_layers

    path, layers = find_layers(model3)
    text = model3.get_submodule(path.rsplit(".", 1)[0])
    sched = schedule(text.config)
    assert len(sched) == 9 + 2 * 6 + 3
    assert [c.messages for c in sched] == [False] * 9 + [True] * 12 + [False] * 3
    calls = record_calls(model3, layers, text, ids)
    assert [(c.layer, c.messages) for c in calls] == [
        (c.layer, c.messages) for c in sched
    ]
    assert [("cache_offset" in c.kwargs) for c in calls] == [c.messages for c in calls]


def test_three_passes_reproduce_the_models_head_input(model3, ids, monkeypatch):
    from hi2.qad_common import _head_input

    monkeypatch.setenv("HI2_LOOP_SEQS", "1")
    with torch.no_grad():
        want = torch.stack([_head_input(model3, ids[i : i + 1]) for i in range(N_SEQ)])
    got = teacher_head_inputs(model3, ids, Executor("cpu"), log=lambda *_: None)
    assert torch.allclose(got, want.float(), rtol=1e-4, atol=1e-4), (
        (got - want).abs().max()
    )


def test_the_include_preset_is_the_routed_experts_of_a_looped_model(src, tmp_path):
    """``--include`` omitted: Inkling-2 quantizes its routed experts."""
    from hi2.looped import DEFAULT_INCLUDE, default_include
    from hi2.service import resolve_config

    rc = _rc(src, tmp_path)
    rc.include = None
    resolved = resolve_config(rc, check_ownership=False)
    assert resolved.include == DEFAULT_INCLUDE == EXPERTS
    rc.include = r"\.self_attn\."
    assert resolve_config(rc, check_ownership=False).include == r"\.self_attn\."
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text('{"model_type": "qwen2"}')
    assert default_include(other) is None
    assert default_include(tmp_path / "nothing") is None


def test_the_logit_softcap_is_part_of_the_kl_loss(model):
    """The model's logits are ``softcap(lm_head(h).float())``."""
    from hi2.qad_common import _kl_loss, _logits_fn

    cap = model.logit_softcap.softcap
    g = torch.Generator().manual_seed(2)
    hs = torch.randn(7, model.config.text_config.hidden_size, generator=g) * 14
    ht = torch.randn(7, model.config.text_config.hidden_size, generator=g) * 14
    lm = _logits_fn(model)
    with torch.no_grad():
        raw = model.lm_head(hs).float()
        assert raw.abs().max() > cap
        assert torch.equal(lm(hs), torch.tanh(raw / cap) * cap)
        want = torch.nn.functional.kl_div(
            torch.log_softmax(torch.tanh(model.lm_head(hs).float() / cap) * cap, -1),
            torch.log_softmax(torch.tanh(model.lm_head(ht).float() / cap) * cap, -1),
            log_target=True,
            reduction="batchmean",
        )
        got = _kl_loss(lm, hs, ht, grad=False)
        plain = _kl_loss(model.lm_head, hs, ht, grad=False)
    assert got == pytest.approx(float(want), rel=1e-5)
    assert abs(got - plain) > 1e-3 * plain


def test_a_half_precision_head_takes_the_float32_loss_inputs(model):
    """The loss hands the head float32 hidden states even when the head is fp16."""
    import math

    from hi2.qad_common import _kl_loss, _logits_fn

    cap = model.logit_softcap.softcap
    head = nn.Linear(16, 40).half()
    plain = nn.Module()
    plain.get_output_embeddings = lambda: head
    plain.logit_softcap = model.logit_softcap
    lm = _logits_fn(plain)
    g = torch.Generator().manual_seed(4)
    hs, ht = torch.randn(5, 16, generator=g), torch.randn(5, 16, generator=g)
    with torch.no_grad():
        assert torch.equal(lm(hs), torch.tanh(head(hs.half()).float() / cap) * cap)
        assert math.isfinite(_kl_loss(lm, hs, ht, grad=False))
    hs.requires_grad_(True)
    _kl_loss(lm, hs, ht)
    assert hs.grad is not None and hs.grad.dtype == torch.float32
    assert torch.isfinite(hs.grad).all() and hs.grad.abs().max() > 0


def test_a_model_without_a_soft_cap_keeps_its_head(model):
    from hi2.qad_common import _logits_fn

    plain = nn.Module()
    plain.get_output_embeddings = lambda: model.lm_head
    assert _logits_fn(plain) is model.lm_head
    plain.logit_softcap = 30.0
    assert _logits_fn(plain) is model.lm_head


def test_shard_layers_places_what_reads_the_layers_outputs(src, tmp_path, monkeypatch):
    """Layers 0-2 on the first device, 3-5 on the last, with tail/message modules."""
    import hi2.sensitivity as sens

    placed: dict[int, torch.device] = {}
    monkeypatch.setattr(
        sens, "_move_own", lambda mod, dev: placed.__setitem__(id(mod), dev)
    )
    monkeypatch.setattr(
        sens,
        "module_to_device",
        lambda mod, dev, *a, **k: placed.__setitem__(id(mod), dev) or mod,
    )
    import hi2.layerwise as lw

    moved: list[torch.device] = []
    monkeypatch.setattr(lw, "to_device", lambda obj, dev: (moved.append(dev), obj)[1])
    m = _load_model(_rc(src, tmp_path), lambda *_: None)
    first, last = torch.device("cpu"), torch.device("meta")
    handles = sens.shard_layers(m, [first, last])
    text = m.model.language_model
    assert [placed[id(layer)] for layer in text.layers] == [first] * 3 + [last] * 3
    for tail in (text.final_input, text.norm, m.lm_head):
        assert placed[id(tail)] == last
    for head in (text.embed_tokens, text.message_input):
        assert placed[id(head)] == first
    assert len(handles) == 6 + 2
    h = text.config.hidden_size
    states = (torch.zeros(1, 2, 1, h), torch.zeros(1, 2, h))

    def moves_to(module, *args):
        moved.clear()
        with contextlib.suppress(Exception):
            module(*args)
        return set(moved)

    assert moves_to(text.final_input, *states) == {last}
    assert moves_to(text.message_input, *states, 0) == {first}
    assert moves_to(text.layers[0], states[1], states[0]) == {first}
    assert moves_to(text.layers[5], states[1], states[0]) == {last}
    for handle in handles:
        handle.remove()


def test_expert_checkpointing_changes_the_memory_not_the_values(model):
    """With ``checkpoint_experts`` the weight graph is rebuilt in backward."""
    from hi2.moe import UnfusedExperts

    experts = next(m for m in model.modules() if isinstance(m, UnfusedExperts))
    h = experts[0].gate_proj.in_features
    g = torch.Generator().manual_seed(3)
    x = torch.randn(10, h, generator=g)
    n_experts = sum(hasattr(m, "gate_proj") for m in experts)
    idx = torch.randint(0, n_experts, (10, 2), generator=g)
    w = torch.rand(10, 2, generator=g)

    def run(flag):
        experts.checkpoint_experts = flag
        saved = [0]

        def pack(t):
            saved[0] += t.numel() * t.element_size()
            return t

        params = [
            lin.weight
            for mlp in experts
            if hasattr(mlp, "gate_proj")
            for lin in (mlp.gate_proj, mlp.up_proj)
        ]
        for p in params:
            p.requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = experts(x.clone().requires_grad_(True), idx, w)
        out.square().sum().backward()
        grads = [p.grad.clone() for p in params if p.grad is not None]
        for p in params:
            p.grad = None
            p.requires_grad_(False)
        experts.checkpoint_experts = False
        return out.detach(), grads, saved[0]

    out0, g0, kept0 = run(False)
    out1, g1, kept1 = run(True)
    assert torch.equal(out0, out1)
    assert len(g0) == len(g1) > 0 and all(torch.equal(a, b) for a, b in zip(g0, g1))
    assert kept1 < kept0
