# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.1 teacher-forced layer-wise QAD for looped models (Inkling-2-Mini).

Credits & Attribution:
    The ``1D FWHT-128`` Gaussianisation domain (``SEED_COL = 0x12345678``) and
    coarse-scale metadata elimination used in HI2 v4.x are inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).

This module reuses the teacher-forced looped trajectory machinery from
:mod:`hi2.qad_looped` while leaving all v3.2 core modules untouched, and adds
two v4.1 quantization-aware training adapters for stacked Inkling experts:

* ``mode="continuous"`` (:class:`ScaleWeightAdapterV4`): keeps packed INT3/INT4
  codes fixed and trains per-row ``fp16`` scale multipliers, per-tensor ``fp16``
  codebooks (antisymmetric positive half for INT3), and expert-shared
  ``col_scale`` across all 128 experts of a layer jointly (``expert_groups=1``).
* ``mode="full"`` (:class:`SharedFakeQuantV4`): initializes float32 latents at
  exact PTQ (``init="ptq"``) alongside trainable row scales, codebooks, and
  expert-shared ``col_scale`` across ``expert_groups`` (default ``4``) groups.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path

import regex as re
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .checkpoint import open_source, source_map
from .format_v4 import (
    QUANT_METHOD_V4,
    SPEC_VERSION_V4,
    TENSOR_PREFIX_V4,
    HI2V4Checkpoint,
    HI2V4Tensor,
    build_stack_v4,
    dequantize_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
)
from .inkling_source import (
    HF_PREFIX,
    STALE_FILES,
    carry_vision,
    expert_name,
)
from .layerwise import _layer_linears, _rss_gib, _Stop, find_layers, to_device
from .looped import _Program, run_program, schedule
from .moe import expert_parts
from .pinned import PinnedWindow, module_to_device
from .qad import (
    QadConfig,
    QadResult,
    StepBudget,
    parse_layers,
    split_indices,
    train_layer,
)
from .qad_v4 import (
    FakeQuantLinearV4,
    ScaleLinearV4,
    V4QadOptions,
    _unrot_1d_fast,
    v41_default_options,
)
from .runtime import atomic_json, atomic_torch_save

GROUP_WEIGHTS = 300_000_000
EXPERT_NAME = re.compile(r"(?:^|\.)experts\.(\d+)\.")


@dataclasses.dataclass
class _Layout:
    """How the calls of the looped program relate to each other."""

    calls_of: dict[int, list[int]]
    blocks_of: list[list[int]]
    pass_of: list[int]
    pass_end: list[int]
    prev_blocks: dict[int, list[int]]
    n_pre: int


def _layout(calls, layers, cfg) -> _Layout:
    a, b = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    calls_of: dict[int, list[int]] = {}
    blocks_of: list[list[int]] = []
    pass_of: list[int] = []
    pass_end: list[int] = []
    blocks: list[int] = []
    pre: list[int] | None = None
    p = 0
    blocks_after: dict[int, list[int]] = {}
    for ci, c in enumerate(calls):
        calls_of.setdefault(c.layer, []).append(ci)
        if c.layer == a:
            if not c.messages:
                pre = list(blocks)
                p = 0
            else:
                blocks = list(pre or [])
                p = len(pass_end)
        pass_of.append(p)
        blocks_of.append(list(blocks))
        if layers[c.layer].is_block_boundary:
            blocks.append(ci)
        nxt = calls[ci + 1] if ci + 1 < len(calls) else None
        if (nxt is None or nxt.layer != c.layer + 1) and a <= c.layer < b:
            pass_end.append(ci)
            blocks_after[ci] = list(blocks)
    n_pre = len(pre or [])
    prev_blocks = {}
    for ci, c in enumerate(calls):
        if c.messages:
            end = pass_end[pass_of[ci] - 1]
            prev_blocks[ci] = blocks_after[end][n_pre + 1 :]
    return _Layout(calls_of, blocks_of, pass_of, pass_end, prev_blocks, n_pre)


def _needed(layout: _Layout, calls, selected: list[int]) -> tuple[set[int], set[int]]:
    inputs: set[int] = set()
    outputs: set[int] = set()
    for li in selected:
        inputs.update(layout.calls_of[li])
        outputs.update(layout.calls_of[li])
    changed = True
    while changed:
        changed = False
        for ci in list(inputs):
            for src in layout.blocks_of[ci]:
                if src not in inputs:
                    inputs.add(src)
                    changed = True
            if calls[ci].messages:
                end = layout.pass_end[layout.pass_of[ci] - 1]
                if end not in outputs:
                    outputs.add(end)
                    changed = True
                for src in layout.prev_blocks[ci]:
                    if src not in inputs:
                        inputs.add(src)
                        changed = True
    return inputs, outputs


def _state_count(calls, inputs: set[int], outputs: set[int], a: int) -> int:
    first = next(
        (ci for ci, c in enumerate(calls) if c.layer == a and not c.messages),
        None,
    )
    keys: set[tuple] = set()

    def key(ci: int):
        c = calls[ci]
        if c.messages and c.layer == a and first is not None:
            return ("call", first)
        return ("call", ci)

    for ci in inputs:
        keys.add(key(ci))
    for ci in outputs:
        nxt = ci + 1
        if nxt < len(calls) and calls[nxt].layer == calls[ci].layer + 1:
            keys.add(key(nxt))
        else:
            keys.add(("out", ci))
    return len(keys)


class _Teacher:
    """The teacher's per-call states, one CPU tensor per window, deduplicated."""

    def __init__(self, n_seq: int):
        self.n_seq = n_seq
        self.slots: list[list[torch.Tensor]] = []
        self._by = {}
        self.inputs: dict[int, int] = {}
        self.outputs: dict[int, int] = {}

    def add(self, states: list[torch.Tensor]) -> int:
        k = tuple(id(t) for t in states)
        slot = self._by.get(k)
        if slot is None:
            slot = len(self.slots)
            self.slots.append(list(states))
            self._by[k] = slot
        return slot

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for s in self.slots for t in s)

    def __del__(self):
        self.slots.clear()


def _capture(
    prog: _Program, selected: list[int], qc: QadConfig, qdir: Path, fp: str, log
):
    if not selected:
        return None
    calls = prog.calls
    cfg = prog.text.config
    layout = _layout(calls, prog.layers, cfg)
    inputs, outputs = _needed(layout, calls, selected)
    n_slots = _state_count(calls, inputs, outputs, cfg.loop_layer_index_start)
    hidden = prog.hidden[0]
    per = hidden[0].numel() * hidden[0].element_size()
    need = n_slots * prog.n_seq * per
    cap = float(os.environ.get("HI2_QAD_STATES_GIB", "128")) * 2**30
    log(
        f"QAD looped: {len(selected)} layer(s), {len(inputs)} call inputs and "
        f"{len(outputs)} outputs -> {n_slots} unique teacher states, "
        f"{need / 2**30:.1f} GiB of host RAM (cap {cap / 2**30:.0f} GiB)"
    )
    if need > cap:
        raise SystemExit(
            f"the teacher states of this selection need {need / 2**30:.1f} GiB "
            f"(HI2_QAD_STATES_GIB={cap / 2**30:.0f}); lower --qad-samples / --seq-len "
            "or raise HI2_QAD_STATES_GIB"
        )
    teacher = _Teacher(prog.n_seq)
    stop_at = max(inputs | outputs)
    last = len(calls) - 1
    reached_end = stop_at == last
    t0 = time.perf_counter()

    def call(ci, c, h, bs, messages):
        if ci in inputs:
            teacher.inputs[ci] = teacher.add(h)
        out, _ = prog.run(ci, h, bs, messages)
        if ci in outputs:
            teacher.outputs[ci] = teacher.add(out)
        if (ci + 1) % 12 == 0 or ci == stop_at:
            log(
                f"  teacher call {ci + 1}/{stop_at + 1}: {time.perf_counter() - t0:.0f}s, "
                f"{len(teacher.slots)} states"
            )
        if ci == stop_at and not reached_end:
            raise _Stop
        return out

    h, bs = None, None
    with contextlib.suppress(_Stop):
        h, bs = run_program(prog.text, prog.hidden, call)
    got = len(teacher.slots)
    if got > n_slots:
        raise RuntimeError(f"{got} teacher states for the {n_slots} the count promised")
    log(
        f"QAD looped: the teacher pass took {time.perf_counter() - t0:.0f}s; "
        f"{got} states, {teacher.nbytes() / 2**30:.1f} GiB, rss {_rss_gib()} GiB"
    )
    if reached_end and qc.final_kl > 0:
        t1 = time.perf_counter()
        heads = prog.heads(h, bs)
        out = torch.empty((prog.n_seq, *heads[0].shape[1:]), dtype=torch.float32)
        with torch.no_grad():
            for i, x in enumerate(heads):
                out[i].copy_(x.float()[0])
        atomic_torch_save(
            {"fingerprint": fp, "head_inputs": out}, Path(qdir) / "head_inputs.pt"
        )
        log(
            f"QAD looped: saved the teacher's head inputs "
            f"({out.numel() * 4 / 2**30:.1f} GiB) for the final logit-KL phase "
            f"({time.perf_counter() - t1:.0f}s)"
        )
        del out
    return teacher


class _Samples:
    """Per-sample keyword inputs of a looped layer's calls."""

    def __init__(self, prog, teacher, layout: _Layout, samples, devices):
        self.prog, self.teacher, self.layout, self.samples = (
            prog,
            teacher,
            layout,
            samples,
        )
        self.a = prog.text.config.loop_layer_index_start
        self.stager = PinnedWindow()
        cis = {ci for _, ci in samples}
        self.base = {
            (ci, d): to_device(prog.calls[ci].kwargs, d) for ci in cis for d in devices
        }
        self.msg = {}
        for d in devices:
            m = module_to_device(copy.deepcopy(prog.text.message_input), d).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            m.requires_grad_(False)
            self.msg[d] = m

    def _blocks(self, ci: int, w: int, dev, dtype):
        parts = [
            self.stager.to_device(
                self.teacher.slots[self.teacher.inputs[s]][w], dev
            ).unsqueeze(-2)
            for s in self.layout.blocks_of[ci]
        ]
        x = self.teacher.slots[self.teacher.inputs[ci]][w]
        if parts:
            bs = torch.cat(parts, dim=-2)
        else:
            bs = x.new_empty((x.shape[0], x.shape[1], 0, x.shape[2]), device=dev)
        return bs if bs.dtype == dtype else bs.to(dtype)

    def _messages(self, ci: int, w: int, dev, dtype):
        lay = self.layout
        end = lay.pass_end[lay.pass_of[ci] - 1]
        prev = self.stager.to_device(
            self.teacher.slots[self.teacher.outputs[end]][w], dev
        )
        parts = [
            self.stager.to_device(
                self.teacher.slots[self.teacher.inputs[s]][w], dev
            ).unsqueeze(-2)
            for s in lay.prev_blocks[ci]
        ]
        if parts:
            blocks = torch.cat(parts, dim=-2)
        else:
            blocks = prev.new_empty(
                (prev.shape[0], prev.shape[1], 0, prev.shape[2]), device=dev
            )
        k = self.prog.calls[ci].layer - self.a
        with torch.no_grad():
            return self.msg[dev](blocks, prev, k).detach().to(dtype)

    def kwargs(self, i: int, dev, dtype) -> dict:
        w, ci = self.samples[i]
        kw = dict(self.base[(ci, dev)])
        kw["block_states"] = self._blocks(ci, w, dev, dtype)
        if self.prog.calls[ci].messages:
            kw["messages"] = self._messages(ci, w, dev, dtype)
        return kw


def _samples_for(
    teacher: _Teacher, layout: _Layout, li: int, qc: QadConfig, n_seq: int
):
    calls = layout.calls_of[li]
    samples = [(w, ci) for w in range(n_seq) for ci in calls]
    xs = [teacher.slots[teacher.inputs[ci]][w] for w, ci in samples]
    ys = [teacher.slots[teacher.outputs[ci]][w] for w, ci in samples]
    tr, va = split_indices(n_seq, qc)
    n = len(calls)
    train_idx = [w * n + p for w in tr for p in range(n)]
    val_idx = [w * n + p for w in va for p in range(n)]
    groups = None if n == 1 else [w for w in range(n_seq) for _ in range(n)]
    return samples, xs, ys, train_idx, val_idx, groups


def _group_names(layer, linears: dict[str, str], n_groups: int):
    experts: dict[int, list[str]] = {}
    other: list[str] = []
    for name in linears:
        m = EXPERT_NAME.search(name)
        if m:
            experts.setdefault(int(m.group(1)), []).append(name)
        else:
            other.append(name)
    if not experts:
        return [list(linears)] if linears else [], 1
    total = sum(
        layer.get_submodule(n).weight.numel()
        for names in experts.values()
        for n in names
    )
    if n_groups <= 0:
        n_groups = math.ceil(total / GROUP_WEIGHTS)
    n_groups = max(1, min(int(n_groups), len(experts)))
    ids = sorted(experts)
    groups = []
    for g in range(n_groups):
        names = [n for e in ids[g::n_groups] for n in experts[e]]
        if g == 0:
            names = other + names
        groups.append(names)
    return [g for g in groups if g], n_groups


def _merge_infos(infos: list[dict]) -> dict:
    first, last = infos[0], infos[-1]
    out = {k: v for k, v in first.items() if k not in ("trace", "step_trace")}
    out["trace"] = [row for i in infos for row in i.get("trace", [])]
    out["step_trace"] = [row for i in infos for row in i.get("step_trace", [])]
    out["group_records"] = [
        {
            "group": i.get("group", gi),
            "size": i.get("group_size"),
            "val_before": i["val_before"],
            "val_after": i["val_after"],
            "val_final": i["val_final"],
            "kept": i["kept"],
            "steps": i["steps"],
            "allotted": i["allotted"],
            "seconds": i["seconds"],
        }
        for gi, i in enumerate(infos)
    ]
    out["layer_val_before"] = first["val_before"]
    out["layer_val_after"] = last["val_after"]
    out.update(
        val_after=last["val_after"],
        val_final=last["val_final"],
        train_last=last["train_last"],
        kept=last["kept"],
        steps=sum(i["steps"] for i in infos),
        allotted=sum(i["allotted"] for i in infos),
        early_stop=any(i["early_stop"] for i in infos),
        seconds=sum(i["seconds"] for i in infos),
        gpu_peak_gib=max(
            (i["gpu_peak_gib"] for i in infos if i["gpu_peak_gib"] is not None),
            default=None,
        ),
        groups=len(infos),
        group_sizes=[i.get("group_size") for i in infos],
        kept_per_group=[i["kept"] for i in infos],
    )
    return out


class ScaleWeightAdapterV4(nn.Module):
    """Weight-returning adapter over :class:`ScaleLinearV4` for :func:`hi2.qad.train_layer`."""

    def __init__(
        self,
        t0: HI2V4Tensor,
        v4_opts: V4QadOptions | None = None,
        shared_cs_owner: ScaleWeightAdapterV4 | None = None,
    ):
        super().__init__()
        opts = v4_opts or v41_default_options()
        inner_t = (
            dataclasses.replace(t0, col_scale=None)
            if shared_cs_owner is not None
            else t0
        )
        inner_opts = dataclasses.replace(
            opts,
            final_code_flips=False,
            train_col_scale=False
            if shared_cs_owner is not None
            else opts.train_col_scale,
        )
        self.inner = ScaleLinearV4(inner_t, bias=None, v4_opts=inner_opts)
        # Keep non-Module list reference so nn.Module never registers owner as a submodule.
        self._cs_owner: list[ScaleWeightAdapterV4] = (
            [shared_cs_owner] if shared_cs_owner is not None else []
        )

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        g_scales = list(self.inner.scale_mult)
        g_aux = list(self.inner.cb_params) + (
            [self.inner.cs_mult] if self.inner.cs_mult is not None else []
        )
        if not g_aux and len(g_scales) > 1:
            return g_scales[:-1], g_scales[-1:]
        return g_scales, g_aux

    def forward(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.inner.stored(), self.inner.h128, self.inner.dr)
        if self._cs_owner:
            _, cs_h = self._cs_owner[0].inner._col_scale(grad=True)
            w = w / cs_h
        elif self.inner.has_scale:
            _, cs_h = self.inner._col_scale(grad=True)
            w = w / cs_h
        return w

    @torch.no_grad()
    def project(self) -> None:
        self.inner.project()

    @torch.no_grad()
    def export(self, stager: PinnedWindow | None = None) -> HI2V4Tensor:
        t = self.inner.export(stager=stager)
        if self._cs_owner:
            to_host = (
                (lambda x: stager.to_host(x))
                if stager is not None
                else (lambda x: x.cpu())
            )
            cs_q, _ = self._cs_owner[0].inner._col_scale(grad=False)
            t = dataclasses.replace(t, col_scale=to_host(cs_q.to(torch.float16)))
        return t


class SharedFakeQuantV4(FakeQuantLinearV4):
    """:class:`FakeQuantLinearV4` with optional shared ``col_scale`` owner across ``gate_up``."""

    def __init__(
        self,
        w: torch.Tensor,
        t0: HI2V4Tensor,
        init: str = "ptq",
        units: str = "step",
        v4_opts: V4QadOptions | None = None,
        shared_cs_owner: SharedFakeQuantV4 | None = None,
    ):
        opts = v4_opts or v41_default_options()
        use_t0 = (
            dataclasses.replace(t0, col_scale=None)
            if shared_cs_owner is not None
            else t0
        )
        use_opts = (
            dataclasses.replace(opts, train_col_scale=False)
            if shared_cs_owner is not None
            else opts
        )
        super().__init__(w, use_t0, init=init, units=units, v4_opts=use_opts)
        self._cs_owner: list[SharedFakeQuantV4] = (
            [shared_cs_owner] if shared_cs_owner is not None else []
        )

    def forward(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.stored(True), self.h128, self.dr)
        if self._cs_owner:
            _, cs_h = self._cs_owner[0]._col_scale_fp16_and_ste(True)
            w = w / cs_h
        elif self.has_scale:
            _, cs_h = self._col_scale_fp16_and_ste(True)
            w = w / cs_h
        return w

    @torch.no_grad()
    def export(self, stager: PinnedWindow | None = None) -> HI2V4Tensor:
        t = super().export(stager=stager)
        if self._cs_owner:
            to_host = (
                (lambda x: stager.to_host(x))
                if stager is not None
                else (lambda x: x.cpu())
            )
            cs_q, _ = self._cs_owner[0]._col_scale_fp16_and_ste(False)
            t = dataclasses.replace(t, col_scale=to_host(cs_q.to(torch.float16)))
        return t


def _ordered_group_names(names: list[str]) -> list[str]:
    """Order ``gate_proj`` before ``up_proj`` inside each expert so shared ``col_scale`` attaches cleanly."""
    rank = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}

    def key(n: str):
        m = EXPERT_NAME.search(n)
        eid = int(m.group(1)) if m else -1
        proj = n.rsplit(".", 1)[-1]
        return (eid, rank.get(proj, 3), n)

    return sorted(names, key=key)


def build_group_quants_v4(
    layer: nn.Module,
    names: list[str],
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    wstager: PinnedWindow,
    mode: str,
    v4_opts: V4QadOptions,
) -> dict[str, nn.Module]:
    """Instantiate training fake-quant/adapter modules with expert ``gate_up`` shared ``col_scale``."""
    ordered = _ordered_group_names(names)
    fq: dict[str, nn.Module] = {}
    cs_owners: dict[int, nn.Module] = {}

    for name in ordered:
        m = EXPERT_NAME.search(name)
        eid = int(m.group(1)) if m else None
        proj = name.rsplit(".", 1)[-1]
        owner = cs_owners.get(eid) if (eid is not None and proj == "up_proj") else None

        if mode == "continuous":
            mod: nn.Module = ScaleWeightAdapterV4(
                inits[name],
                v4_opts=v4_opts,
                shared_cs_owner=owner,  # type: ignore[arg-type]
            )
        elif mode == "full":
            w = wstager.to_host(layer.get_submodule(name).weight.detach().float())
            mod = SharedFakeQuantV4(
                w,
                inits[name],
                init=qc.init,
                units=qc.latent_units,
                v4_opts=v4_opts,
                shared_cs_owner=owner,  # type: ignore[arg-type]
            )
        else:
            raise ValueError(
                f"Unsupported QAD v4 mode {mode!r}; expected 'continuous' or 'full'"
            )

        fq[name] = mod
        if eid is not None and proj == "gate_proj":
            cs_owners[eid] = mod
    return fq


def _ptq_inits_v4(
    ck: HI2V4Checkpoint, linears: dict[str, str]
) -> dict[str, HI2V4Tensor]:
    out: dict[str, HI2V4Tensor] = {}
    for name, ckpt in linears.items():
        base = ckpt.removesuffix(".weight")
        out[name] = ck.get(base)
    return out


def extract_continuous_delta_v4(tensors: dict[str, HI2V4Tensor]) -> dict[str, dict]:
    """Extract compact scale/codebook/smoothing deltas (~120 MiB vs ~14 GiB full codes)."""
    deltas: dict[str, dict] = {}
    for ckpt, t in tensors.items():
        deltas[ckpt] = {
            "row_scale": t.row_scale.to(torch.float16).cpu().clone(),
            "codebook_tables": (
                {
                    int(b): v.to(torch.float16).cpu().clone()
                    for b, v in t.codebook_tables.items()
                }
                if t.codebook_tables is not None
                else None
            ),
            "col_scale": t.col_scale.to(torch.float16).cpu().clone()
            if t.col_scale is not None
            else None,
        }
    return deltas


def apply_continuous_delta_v4(base: HI2V4Tensor, delta: dict) -> HI2V4Tensor:
    """Apply saved ``continuous`` scale/codebook/smoothing deltas onto a base ``HI2V4Tensor``."""
    return dataclasses.replace(
        base,
        row_scale=delta["row_scale"].to(torch.float16),
        codebook_tables=(
            {int(b): v.to(torch.float16) for b, v in delta["codebook_tables"].items()}
            if delta.get("codebook_tables") is not None
            else None
        ),
        col_scale=delta["col_scale"].to(torch.float16)
        if delta.get("col_scale") is not None
        else None,
    )


def load_delta_overlays_v4(
    delta_dir: Path | None,
) -> tuple[dict[str, dict], dict[str, torch.Tensor]]:
    """Load all ``layer*.delta.pt`` overlays and trained norm tensors from ``delta_dir``."""
    deltas: dict[str, dict] = {}
    dense: dict[str, torch.Tensor] = {}
    if delta_dir is None:
        return deltas, dense
    for path in sorted(Path(delta_dir).glob("layer*.delta.pt")):
        rec = torch.load(path, map_location="cpu", weights_only=False)
        deltas.update(rec.get("deltas", {}))
        for k, v in rec.get("norms", {}).items():
            dense[k] = v.to(torch.float16).cpu()
    return deltas, dense


def load_tensors_with_deltas_v4(
    ptq_dir: Path,
    delta_dir: Path | None = None,
) -> tuple[dict[str, HI2V4Tensor], dict[str, torch.Tensor]]:
    """Materialize ``{ckpt_weight_name: HI2V4Tensor}`` from ``ptq_dir`` with optional delta overlays."""
    deltas, dense = load_delta_overlays_v4(delta_dir)
    tensors: dict[str, HI2V4Tensor] = {}
    with HI2V4Checkpoint(ptq_dir) as ck:
        for base in ck.single:
            ckpt = f"{base}.weight"
            t = ck.get(base)
            tensors[ckpt] = (
                apply_continuous_delta_v4(t, deltas[ckpt]) if ckpt in deltas else t
            )
        for stack in ck.stacked:
            pre = stack.rpartition(".")[0]
            parts = ck.parts(stack)
            for eid, member_ts in enumerate(ck.members(stack)):
                for proj, t in zip(parts, member_ts):
                    ckpt = f"{pre}.{eid}.{proj}.weight"
                    tensors[ckpt] = (
                        apply_continuous_delta_v4(t, deltas[ckpt])
                        if ckpt in deltas
                        else t
                    )
    return tensors, dense


def _train_groups_v4(
    layer: nn.Module,
    li: int,
    linears: dict[str, str],
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    ex,
    steps: int,
    xs,
    ys,
    train_idx,
    val_idx,
    groups_of_samples,
    calls,
    log,
    wstager: PinnedWindow,
    layer_prefix: str,
    resolve,
    mode: str,
    v4_opts: V4QadOptions,
):
    groups, _ = _group_names(layer, linears, qc.expert_groups)
    tensors = {linears[n]: t for n, t in inits.items()}
    if not groups or steps == 0:
        return (
            tensors,
            {"kept": "ptq", "seconds": 0.0, "groups": max(len(groups), 1)},
            {},
        )

    shares = [steps // len(groups)] * len(groups)
    shares[-1] += steps % len(groups)
    orig = {n: layer.get_submodule(n).weight.data for n in linears}
    orig_norms: dict[str, torch.Tensor] = {}
    current: dict[str, torch.Tensor] = {}
    if len(groups) > 1:
        for n in linears:
            current[n] = dequantize_v4(inits[n]).to(orig[n].dtype)

    dense: dict[str, torch.Tensor] = {}
    infos: list[dict] = []
    try:
        for gi, names in enumerate(groups):
            if len(groups) > 1:
                for n in linears:
                    mod = layer.get_submodule(n)
                    mod.weight.data = orig[n] if n in names else current[n]
            try:
                fq = build_group_quants_v4(
                    layer, names, inits, qc, wstager, mode=mode, v4_opts=v4_opts
                )
                info = train_layer(
                    layer,
                    fq,
                    xs,
                    ys,
                    train_idx,
                    val_idx,
                    {},
                    qc,
                    ex.primary,
                    log,
                    f"L{li}g{gi}" if len(groups) > 1 else f"L{li}",
                    None,  # init == 'ptq', so step 0 IS the exact PTQ baseline
                    shares[gi],
                    None,
                    ex.devices,
                    calls=calls,
                    groups=groups_of_samples,
                )
            finally:
                if len(groups) > 1:
                    for n in linears:
                        layer.get_submodule(n).weight.data = orig[n]

            norms = info.pop("norms", {})
            info["group_size"] = len(names)
            info["group"] = gi
            reverted_to_ptq = info["kept"] == "init"
            if reverted_to_ptq:
                info["kept"] = "ptq"
            for nm, m in fq.items():
                tensors[linears[nm]] = (
                    inits[nm] if reverted_to_ptq else m.export(wstager)
                )  # type: ignore[operator]
                if len(groups) > 1:
                    current[nm] = dequantize_v4(tensors[linears[nm]]).to(orig[nm].dtype)
            if not reverted_to_ptq:
                for pn, val in norms.items():
                    prm = layer.get_parameter(pn)
                    orig_norms.setdefault(pn, prm.data)
                    prm.data = val.to(prm.dtype)
                    full = f"{layer_prefix}{li}.{pn}"
                    dense[(resolve(full) if resolve else full) or full] = val.to(
                        torch.float16
                    )

            infos.append(info)
            peak = info.get("gpu_peak_gib")
            log(
                f"  QAD-v4 ({mode}) L{li} group {gi + 1}/{len(groups)}: {len(names)} linears, "
                f"nMSE {info['val_before']:.4e} -> {info['val_after']:.4e} "
                f"(kept {info['kept']}), {info['steps']}/{info['allotted']} steps, "
                f"{info['seconds']:.0f}s"
                + (f", peak {peak:.1f} GiB" if peak is not None else "")
            )
            del fq
            gc.collect()
            if ex.primary.type == "cuda":
                torch.accelerator.empty_cache()
    finally:
        for n, w in orig.items():
            layer.get_submodule(n).weight.data = w
        for pn, w in orig_norms.items():
            layer.get_parameter(pn).data = w
    return tensors, _merge_infos(infos), dense


def qad_looped_v4(
    model: nn.Module,
    ids: torch.Tensor,
    ptq_dir: Path,
    qc: QadConfig,
    ex,
    workdir: Path,
    include,
    exclude,
    resolve,
    fp: str,
    mode: str = "continuous",
    v4_opts: V4QadOptions | None = None,
    limit_layers: int | None = None,
    pre_captured: tuple | None = None,
    log=print,
    qdir: Path | None = None,
    chunk_layers: int = 0,
    return_tensors: bool = True,
) -> QadResult:
    """Layer-wise HI2 v4.1 QAD on looped Inkling models, returning trained ``HI2V4Tensor``s."""
    opts = v4_opts or v41_default_options()
    if isinstance(include, str):
        include = re.compile(include)
    if isinstance(exclude, str):
        exclude = re.compile(exclude)
    path, layers = find_layers(model)
    prefix = path + "."
    text = model.get_submodule(path.rsplit(".", 1)[0])
    n_layers = len(layers) if limit_layers is None else min(limit_layers, len(layers))

    selected = sorted(i for i in parse_layers(qc.layers, len(layers)) if i < n_layers)
    calls_per_layer = [0] * len(layers)
    for c in schedule(text.config):
        calls_per_layer[c.layer] += 1

    qdir = Path(qdir or workdir / "qad_v4")
    qdir.mkdir(parents=True, exist_ok=True)
    wstager = PinnedWindow()
    res = QadResult()
    t_start = time.time()
    use_delta = mode == "continuous"

    def art_path(li: int) -> Path:
        return qdir / (f"layer{li:03d}.delta.pt" if use_delta else f"layer{li:03d}.pt")

    def rec_tensors(
        rec: dict, inits: dict[str, HI2V4Tensor], linears: dict[str, str]
    ) -> dict[str, HI2V4Tensor]:
        if not return_tensors:
            return {}
        if use_delta:
            deltas = rec.get("deltas", {})
            return {
                linears[nm]: (
                    apply_continuous_delta_v4(inits[nm], deltas[linears[nm]])
                    if linears[nm] in deltas
                    else inits[nm]
                )
                for nm in linears
            }
        return rec["tensors"]

    with HI2V4Checkpoint(ptq_dir) as ck:
        ptq_logical = set(ck.stacked) | set(ck.single)

        def linears_of(li: int) -> dict[str, str]:
            lin = _layer_linears(layers[li], li, prefix, include, exclude, resolve, log)
            # Keep every expert linear backed by ckpt stack/single entry.
            out = {}
            for n, ckpt in lin.items():
                base = ckpt.removesuffix(".weight")
                if base in ptq_logical:
                    out[n] = ckpt
                    continue
                p = expert_parts(base)
                if p is not None:
                    out[n] = ckpt
            return out

        missing = []
        for li in selected:
            art = art_path(li)
            rec = (
                torch.load(art, weights_only=False, mmap=True) if art.exists() else None
            )
            if rec is None or rec.get("fingerprint") != fp:
                missing.append(li)

        log(
            f"QAD-v4 looped ({mode}): {n_layers} layers ({len(selected)} selected, {len(missing)} to train), "
            f"{len(ids)} seqs x {ids.shape[1]} tok, {qc.steps} steps x {qc.batch}, lr={qc.lr_w:g}/{qc.lr_p:g}, "
            f"expert_groups={qc.expert_groups}, chunk_layers={chunk_layers}, "
            f"train_cb={opts.train_codebook}, train_cs={opts.train_col_scale}"
        )

        budget = StepBudget(qc, len(selected))
        todo = set(selected)
        layer_info: dict[int, dict] = {}
        layer_norms: dict[int, dict] = {}
        trained_time, trained_n = 0.0, 0

        # Reuse cached layer records first cleanly before capturing any remaining chunks.
        for li in range(n_layers):
            if li not in todo or li in missing:
                continue
            art = art_path(li)
            rec = torch.load(art, weights_only=False, mmap=True)
            info = rec["info"]
            norms = rec.get("norms", {})
            layer_info[li] = info
            layer_norms[li] = norms
            budget.record(info)
            log(f"QAD-v4 layer {li:02d}: reusing {art.name}")
            if return_tensors:
                linears = linears_of(li)
                inits = _ptq_inits_v4(ck, linears)
                res.tensors.update(rec_tensors(rec, inits, linears))
                del inits
                gc.collect()

        prog = layout = None
        if missing:
            if pre_captured is not None:
                prog, layout, pre_teacher = pre_captured
                log("QAD-v4 looped: reusing pre-captured teacher states")
                chunks = [missing]
            else:
                prog = _Program(model, ids, ex, log)
                layout = _layout(prog.calls, prog.layers, text.config)
                step_c = chunk_layers if chunk_layers > 0 else len(missing)
                chunks = [
                    missing[i : i + step_c] for i in range(0, len(missing), step_c)
                ]

            for ci_chunk, ch in enumerate(chunks):
                teacher = (
                    pre_teacher
                    if pre_captured is not None
                    else _capture(prog, ch, qc, qdir, fp, log)
                )
                if len(chunks) > 1:
                    log(
                        f"QAD-v4 looped: training chunk {ci_chunk + 1}/{len(chunks)} layers={ch}"
                    )
                for li in ch:
                    layer = layers[li]
                    linears = linears_of(li)
                    if not linears:
                        layer_info[li] = {
                            "kept": "ptq",
                            "seconds": 0.0,
                            "passes": calls_per_layer[li],
                        }
                        continue
                    inits = _ptq_inits_v4(ck, linears)
                    assert (
                        prog is not None and teacher is not None and layout is not None
                    )
                    tl = time.time()
                    samples, xs, ys, train_idx, val_idx, groups = _samples_for(
                        teacher, layout, li, qc, teacher.n_seq
                    )
                    calls = _Samples(prog, teacher, layout, samples, ex.devices)
                    tensors, info, norms = _train_groups_v4(
                        layer,
                        li,
                        linears,
                        inits,
                        qc,
                        ex,
                        budget.allot(),
                        xs,
                        ys,
                        train_idx,
                        val_idx,
                        groups,
                        calls,
                        log,
                        wstager,
                        prefix,
                        resolve,
                        mode=mode,
                        v4_opts=opts,
                    )
                    info["passes"] = calls_per_layer[li]
                    del samples, xs, ys, calls
                    gc.collect()
                    trained_time += time.time() - tl
                    trained_n += 1
                    art = art_path(li)
                    if use_delta:
                        rec_save = {
                            "fingerprint": fp,
                            "deltas": extract_continuous_delta_v4(tensors),
                            "info": info,
                        }
                    else:
                        rec_save = {"fingerprint": fp, "tensors": tensors, "info": info}
                    if norms:
                        rec_save["norms"] = norms
                    atomic_torch_save(rec_save, art)
                    budget.record(info)
                    layer_info[li] = info
                    layer_norms[li] = norms
                    lb = info.get("layer_val_before", info.get("val_before", 0.0))
                    la = info.get("layer_val_after", info.get("val_after", 0.0))
                    log(
                        f"QAD-v4 layer {li:02d}/{n_layers - 1}: {len(linears)} linears, "
                        f"nMSE {lb:.4e} -> {la:.4e} ({-100 * (1 - la / max(lb, 1e-30)):+.1f}%), "
                        f"kept={info.get('kept')}, {info['seconds']:.0f}s, rss {_rss_gib()} GiB"
                    )
                    if return_tensors:
                        res.tensors.update(tensors)
                    del tensors, inits, rec_save
                    gc.collect()
                if pre_captured is None:
                    del teacher
                    gc.collect()
        elif selected:
            log("QAD-v4 looped: all selected layers cached; teacher capture skipped")

        # Guarantee head_inputs.pt exists whenever Final-KL is requested, even if L23 was already cached.
        if selected and qc.final_kl > 0 and not (qdir / "head_inputs.pt").exists():
            if prog is None:
                prog = _Program(model, ids, ex, log)
            t_hi = _capture(prog, [selected[-1]], qc, qdir, fp, log)
            del t_hi
            gc.collect()
        if pre_captured is None and prog is not None:
            del prog
            gc.collect()

        for li in range(n_layers):
            norms = layer_norms.get(li, {})
            if norms:
                for pn, val in norms.items():
                    full = f"{prefix}{pn}" if not pn.startswith(prefix) else pn
                    res.dense[(resolve(full) if resolve else full) or full] = val.to(
                        torch.float16
                    )
            if li in layer_info:
                info = layer_info[li]
            else:
                info = {"kept": "ptq", "seconds": 0.0, "passes": calls_per_layer[li]}
                if return_tensors:
                    linears = linears_of(li)
                    inits = _ptq_inits_v4(ck, linears)
                    res.tensors.update({linears[nm]: inits[nm] for nm in linears})
                    del inits
            res.layers.append(
                {"layer": li, **{k: v for k, v in info.items() if k != "trace"}}
            )

        if selected:
            log(budget.summary())
        log(
            f"QAD-v4 looped: finished in {(time.time() - t_start) / 60:.1f} min, "
            f"{trained_n} layer(s) trained, rss {_rss_gib()} GiB"
        )
    return res


def export_qad_v4_checkpoint(
    src: Path,
    dst: Path,
    qad_res: QadResult,
    n_layers: int,
    n_experts: int,
    quant_meta: dict,
    log=print,
) -> dict:
    """Export trained ``HI2V4Tensor``s + dense tensors into a stacked HF safetensors checkpoint."""
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    main_shard = "model-00001-of-00001.safetensors"
    out_tensors: dict[str, torch.Tensor] = {}

    wmap = source_map(src)
    for shard in sorted(set(wmap.values())):
        names = [n for n, s in wmap.items() if s == shard and expert_parts(n) is None]
        if not names:
            continue
        with open_source(src, shard) as f:
            for name in names:
                out_tensors[name] = (
                    qad_res.dense[name].contiguous()
                    if name in qad_res.dense
                    else f.get_tensor(name).contiguous()
                )

    report: dict[str, dict] = {}
    for layer in range(n_layers):
        gu_experts: list[list[HI2V4Tensor]] = []
        dn_experts: list[list[HI2V4Tensor]] = []
        for e in range(n_experts):
            g_name = expert_name(layer, e, "gate_proj")
            u_name = expert_name(layer, e, "up_proj")
            d_name = expert_name(layer, e, "down_proj")
            gt, ut, dt = (
                qad_res.tensors[g_name],
                qad_res.tensors[u_name],
                qad_res.tensors[d_name],
            )
            gu_experts.append([gt, ut])
            dn_experts.append([dt])
            for nm, t in ((g_name, gt), (u_name, ut), (d_name, dt)):
                nb = t.row_nbits.to(torch.int64)
                report[nm] = {
                    "shape": list(t.shape),
                    "bpw": tensor_bpw_v4(t),
                    "nbytes": tensor_nbytes_v4(t),
                    "frac_by_bits": {
                        str(b): float((nb == b).float().mean())
                        for b in sorted(set(nb.tolist()))
                    },
                }

        for group, stk in (
            ("gate_up", build_stack_v4(gu_experts)),
            ("down", build_stack_v4(dn_experts)),
        ):
            base = f"{HF_PREFIX}.layers.{layer}.mlp.experts.{group}"
            for fld, val in stk.items():
                out_tensors[f"{base}.{TENSOR_PREFIX_V4}{fld}"] = val.contiguous()

    shard_path = dst / main_shard
    with tempfile.NamedTemporaryFile(
        dir=dst, prefix=f".{main_shard}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        save_file(out_tensors, str(tmp_path), metadata={"format": "pt"})
        os.replace(tmp_path, shard_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    new_map = dict.fromkeys(out_tensors, main_shard)
    del out_tensors
    with safe_open(str(shard_path), "pt") as f:
        if set(f.keys()) != set(new_map):
            raise RuntimeError(f"{shard_path}: key mismatch after QAD export")

    carry_vision(src, dst, new_map)
    atomic_json(
        dst / "model.safetensors.index.json", {"metadata": {}, "weight_map": new_map}
    )

    clean_meta = {
        k: v
        for k, v in quant_meta.items()
        if k not in ("stats_dir", "workdir", "ptq_dir", "calib")
    }
    cfgj = json.loads((src / "config.json").read_text())
    cfgj["quantization_config"] = {
        "quant_method": QUANT_METHOD_V4,
        "format_version": "4.1",
        "version": "4.1",
        "spec_version": SPEC_VERSION_V4,
        **clean_meta,
        "moe_layout": "stacked",
        "moe_stacks": {"down": ["down_proj"], "gate_up": ["gate_proj", "up_proj"]},
    }
    atomic_json(dst / "config.json", cfgj)

    params = sum(r["shape"][0] * r["shape"][1] for r in report.values())
    bpw = sum(r["bpw"] * r["shape"][0] * r["shape"][1] for r in report.values()) / max(
        params, 1
    )
    summary = {
        "tensors": len(report),
        "params": params,
        "avg_bpw": bpw,
        "quantized_bytes": sum(r["nbytes"] for r in report.values()),
        "main_shard_bytes": shard_path.stat().st_size,
        "vision_shard_bytes": (dst / "model-vision.safetensors").stat().st_size
        if (dst / "model-vision.safetensors").exists()
        else 0,
    }
    atomic_json(
        dst / "hi2v4_report.json",
        {"summary": summary, "config": clean_meta, "tensors": report},
    )

    skip = {"config.json", "model.safetensors.index.json", main_shard, *STALE_FILES}
    for entry in src.iterdir():
        if (
            entry.name in skip
            or entry.name.startswith(".")
            or entry.suffix == ".safetensors"
        ):
            continue
        link = dst / entry.name
        if not link.exists():
            os.symlink(entry.resolve(), link)
    log(
        f"[export] QAD v4.1 checkpoint saved to {dst} in {time.time() - t0:.1f}s "
        f"(expert_bpw={summary['avg_bpw']:.4f}, main={summary['main_shard_bytes'] / 2**30:.2f} GiB)"
    )
    return summary
