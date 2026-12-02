# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""The layer program of looped models (Inkling-2) for HI2 v4.1 QAD."""

import contextlib
import dataclasses
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from .executor import Executor
from .layerwise import (
    _layer_pass,
    _Stop,
    capture_inputs,
    find_layers,
)

LOOPED_MODEL_TYPES = ("inkling2_loop",)


def is_looped(model) -> bool:
    """Whether ``model`` is a looped model this module replays."""
    return (
        getattr(getattr(model, "config", None), "model_type", None)
        in LOOPED_MODEL_TYPES
    )


def is_looped_source(src) -> bool:
    """:func:`is_looped` for a model directory, before the model is loaded."""
    cfg = json.loads((Path(src) / "config.json").read_text())
    return cfg.get("model_type") in LOOPED_MODEL_TYPES


DEFAULT_INCLUDE = r"\.mlp\.experts\."


def default_include(src) -> str | None:
    """Default ``--include`` filter for looped models."""
    try:
        return DEFAULT_INCLUDE if is_looped_source(src) else None
    except (OSError, ValueError):
        return None


def seqs_per_forward() -> int:
    return max(1, int(os.environ.get("HI2_LOOP_SEQS", "4")))


@dataclasses.dataclass(frozen=True)
class Call:
    """One layer call of the program."""

    layer: int
    messages: bool
    kwargs: dict = dataclasses.field(default_factory=dict, compare=False)


def schedule(config) -> list[Call]:
    """The layer calls of one forward, in order."""
    a, b = config.loop_layer_index_start, config.loop_layer_index_end
    calls = [Call(i, False) for i in range(b)]
    for _ in range(1, config.loop_num_passes):
        calls += [Call(i, True) for i in range(a, b)]
    return calls + [Call(i, False) for i in range(b, config.num_hidden_layers)]


class _Recorder(nn.Module):
    def __init__(self, layer: nn.Module, index: int, seen: list, total: int):
        super().__init__()
        self.layer = layer
        self.index = index
        self.seen = seen
        self.total = total

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, hidden_states, block_states, *args, **kwargs):
        kw = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in kwargs.items()
        }
        self.seen.append((self.index, bool(args), kw))
        if len(self.seen) == self.total:
            raise _Stop
        return hidden_states


def record_calls(model: nn.Module, layers: nn.ModuleList, text, ids) -> list[Call]:
    sched = schedule(text.config)
    seen: list = []
    originals = list(layers)
    for i, layer in enumerate(originals):
        layers[i] = _Recorder(layer, i, seen, len(sched))
    try:
        with torch.no_grad(), contextlib.suppress(_Stop):
            model(ids[:1], use_cache=False)
    finally:
        for i, layer in enumerate(originals):
            layers[i] = layer
    if [(i, m) for i, m, _ in seen] != [(c.layer, c.messages) for c in sched]:
        raise RuntimeError(
            "the model calls its decoder layers in another order than the looped "
            f"layer program: {[(i, m) for i, m, _ in seen][:8]}... vs "
            f"{[(c.layer, c.messages) for c in sched][:8]}..."
        )
    return [dataclasses.replace(c, kwargs=kw) for c, (_, _, kw) in zip(sched, seen)]


class _Messages:
    def __init__(self, module, blocks, hidden, k):
        self.module, self.blocks, self.hidden, self.k = module, blocks, hidden, k

    def __getitem__(self, i):
        with torch.no_grad():
            return self.module(self.blocks[i], self.hidden[i], self.k)


def run_program(text, hidden: list, call) -> tuple[list, list]:
    """Replay ``Inkling2LoopTextModel.forward`` over per-sequence states."""
    cfg = text.config
    layers = text.layers
    a, b = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    sched = schedule(cfg)
    index = 0

    def step(li, h, bs, messages=None):
        nonlocal index
        new = call(index, sched[index], h, bs, messages)
        index += 1
        if layers[li].is_block_boundary:
            bs = [torch.cat([s, x.unsqueeze(-2)], dim=-2) for s, x in zip(bs, h)]
        return new, bs

    h = list(hidden)
    bs = [x.new_zeros(*x.shape[:-1], 0, x.shape[-1]) for x in h]
    for li in range(a):
        h, bs = step(li, h, bs)
    pre_h, pre_bs = h, bs
    n_pre = pre_bs[0].shape[-2]
    for li in range(a, b):
        h, bs = step(li, h, bs)
    for _ in range(1, cfg.loop_num_passes):
        prev_bs = [s[..., n_pre + 1 :, :] for s in bs]
        prev_h = h
        h, bs = pre_h, pre_bs
        for k, li in enumerate(range(a, b)):
            h, bs = step(li, h, bs, _Messages(text.message_input, prev_bs, prev_h, k))
    for li in range(b, cfg.num_hidden_layers):
        h, bs = step(li, h, bs)
    return h, bs


def head_input(text, h: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return text.norm(text.final_input(bs, h)[0]).to(h.dtype)


class _Program:
    """The model, its recorded layer calls and the calibration states."""

    def __init__(self, model, ids, ex: Executor, log):
        self.path, self.layers = find_layers(model)
        self.prefix = self.path + "."
        self.text = model.get_submodule(self.path.rsplit(".", 1)[0])
        self.ex = ex
        self.hidden, _ = capture_inputs(model, self.layers, ids)
        self.n_seq = len(self.hidden)
        self.calls = record_calls(model, self.layers, self.text, ids)
        self.batch = seqs_per_forward()
        log(
            f"captured {self.n_seq} calibration sequences of "
            f"{tuple(self.hidden[0].shape)}; looped program of {len(self.calls)} "
            f"layer calls, {self.batch} sequence(s) per forward"
        )

    def run(self, ci, h, bs, messages, linears=None, k_of=None, want_h=False):
        extras = {"block_states": bs}
        if messages is not None:
            extras["messages"] = messages
        results = _layer_pass(
            self.layers[self.calls[ci].layer],
            self.ex.devices,
            self.n_seq,
            h,
            self.calls[ci].kwargs,
            linears or {},
            k_of or {},
            want_h,
            False,
            extras=extras,
            batch=self.batch,
            cast=False,
        )
        out: list = [None] * self.n_seq
        for outs, *_ in results:
            for i, o in outs.items():
                out[i] = o
        for d in self.ex.devices:
            if d.type != "cpu":
                torch.accelerator.synchronize(d)
        return out, results

    def heads(self, h, bs) -> list[torch.Tensor]:
        return [head_input(self.text, x, s) for x, s in zip(h, bs)]


def teacher_head_inputs(model: nn.Module, ids: torch.Tensor, ex: Executor, log=print):
    prog = _Program(model, ids, ex, log)
    t0 = time.perf_counter()

    def call(ci, c, h, bs, messages):
        out, _ = prog.run(ci, h, bs, messages)
        if (ci + 1) % 12 == 0 or ci + 1 == len(prog.calls):
            log(
                f"  teacher pass: layer call {ci + 1}/{len(prog.calls)} "
                f"({time.perf_counter() - t0:.0f}s)"
            )
        return out

    h, bs = run_program(prog.text, prog.hidden, call)
    heads = prog.heads(h, bs)
    return torch.cat([x.float() for x in heads], dim=0)


def saved_input_bytes(text, seq_len: int, hidden_bytes: int) -> list[tuple[int, int]]:
    cfg = text.config
    h = cfg.hidden_size
    a = cfg.loop_layer_index_start
    blocks = pre_blocks = 0
    out = []
    for c in schedule(cfg):
        if c.layer == a and not c.messages:
            pre_blocks = blocks
        if c.layer == a and c.messages:
            blocks = pre_blocks
        size = seq_len * h * hidden_bytes * (1 + blocks)
        if c.messages:
            size += seq_len * h * 4
        out.append((c.layer, size))
        if text.layers[c.layer].is_block_boundary:
            blocks += 1
    return out
