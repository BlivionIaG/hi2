# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Layer-wise quantization-aware distillation (QAD), spec section 13.

After the PTQ pipeline has allocated every row's ``(nbits, B)`` (and computed the
smoothing vectors, rotation flags and Hessians), the decoder layers are trained one
at a time, like the sequential encode pass of spec 8.4:

* the student input of layer ``L`` is the output of the already quantized prefix,
  the target is the unquantized layer applied to the unquantized prefix's output;
  both sets of hidden states live in RAM, one layer is on the GPU;
* every eligible Linear of the layer is replaced by :class:`FakeQuantLinear`: fp32
  latent weights in the stored basis plus the per-block ladder parameters (in 8-bit
  units), with the row picks, the per-row fp16 constants, ``s`` and the Hadamard
  flags frozen. The forward is the format's exact decode (codes, 8-bit parameters,
  one fp16 rounding) with straight-through gradients, mapped back to the original
  basis so the layer runs unchanged;
* the loss is the normalised MSE of the layer output; AdamW, cosine schedule; the
  layer keeps whichever of the PTQ initialisation and the trained state has the
  lower loss on held-out calibration sequences.

The export takes the codes and the 8-bit parameters exactly as the last forward saw
them, so a QAD checkpoint is a normal v3.2 checkpoint (no format change).
"""

import contextlib
import copy
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from functools import partial

import torch
from torch import nn

from .pinned import PinnedWindow, module_to_device

# ---- configuration -----------------------------------------------------------


@dataclass
class QadConfig:
    steps: int = 300  # optimizer steps per layer (the most any layer gets)
    # Step budget: the run spends at most budget x steps x (trained layers) optimizer steps.
    # Below 1, each layer's allotment follows the gain the previous layers showed (layers
    # that improve little get fewer steps), between min_steps and steps.
    budget: float = 1.0
    # Early stop: a layer stops when one evaluation interval improves its held-out nMSE by
    # less than this fraction (0 = never), once it has run min_steps.
    min_gain: float = 0.0
    min_steps: int = 0
    eval_every: int = 0  # steps between held-out evaluations (0 = steps / evals)
    batch: int = 4  # sequences per micro-batch
    # Micro-batches per optimizer step: batch x accum sequences are forwarded before one
    # step. 1 keeps the historical behaviour; 2 halves the live activation set.
    accum: int = 1
    # Global gradient-norm clip over the latents, ladder parameters and norms; 0 = off.
    clip: float = 0.0
    # AdamW lr of the latent weights, in latent_units: with "step" the latent is stored in
    # units of its block's quantization step, so lr_w is a fraction of a step per update
    # and transfers across models; "abs" (lr ~1e-4) over-steps on Qwen3.5-4B early layers.
    lr_w: float = 0.01
    latent_units: str = "step"
    lr_p: float = 0.05  # AdamW lr of lo/step, in 8-bit levels per step
    samples: int = 256  # training sequences of seq_len tokens
    val: int = 8  # extra held-out calibration sequences (loss before/after, keep-best)
    # weights: latents start at the unquantized weights (step 0 = nearest rounding on the PTQ
    # ladders; measured slightly better on Qwen3.5-0.8B); ptq: at the GPTQ-compensated weights
    # (step 0 reproduces the PTQ checkpoint exactly). Keep-best guards both.
    init: str = "weights"
    # A PTQ checkpoint directory to take the selected (and unselected) layers' initial
    # encodings from byte for byte. The QAD run's Config has refine_passes=0 and may see
    # the source in another dtype; re-encoding can change single codes at ties, so the
    # stage-4 PTQ output is the exact steps=0 control.
    init_from: str | None = None
    layers: str | None = None  # e.g. "0-5,9"; None = every layer
    warmup: float = 0.05  # fraction of steps with linear warm-up
    keep_best: bool = True
    buffer_dtype: str = "auto"  # hidden-state buffers in RAM: auto | float32 | bfloat16
    # Math dtype of the layer forward and backward: float32 | float16 | bfloat16. Only the
    # matrix products of the layer change (the latents, the ladder bytes and the loss stay
    # float32), so the matrix units of the GPU can be used. On gfx1030 the float32 step is
    # compute-bound with the matrix path idle (docs/qad.md, "The 27B at four GPUs").
    dtype: str = "float32"
    # Split the sequences of every step over all of the run's devices (each holds a copy of
    # the layer; the decoded weights go out and the gradients come back). Same gradient up
    # to summation order; off for train_norms and the KL term, which run on the first device.
    data_parallel: bool = True
    # A looped model's expert layer (hi2.qad_looped): the fake-quantised Linears hold 20 bytes per
    # weight (latent, step unit, gradient, two Adam moments), 19 GiB for the 1.02 G weights of one
    # Inkling-2-Mini layer. The layer's experts train in this many sequential groups, the others
    # frozen at their current decode; 0 = as many as keep a group under 300 M weights.
    expert_groups: int = 0
    seed: int = 0
    evals: int = 4  # held-out evaluations per layer (logged)
    # random: windows across the whole calibration text; balanced: equal windows per
    # calibration file; head: the first tokens
    sampling: str = "random"
    # ---- low-bit options (docs/lowbit.md); all off by default -------------
    # Train the layer's RMSNorm weights (fp32, AdamW lr_norm) together with its Linears;
    # they are written to the checkpoint in fp16 (the runtime dtype on RDNA).
    train_norms: bool = False
    lr_norm: float = 1e-4
    # For the last kl_layers layers, add kl_weight x KL(teacher || student) of the logits
    # (final norm + LM head applied to the layer output; exact at the last layer, a logit
    # lens before it) on kl_tokens random positions per sequence to the nMSE.
    kl_layers: int = 0
    kl_weight: float = 1.0
    kl_tokens: int = 256
    # Final logit-KL phase after the layer-wise one (hi2.finalkl): final_kl optimizer steps
    # of KL(teacher || student) over the whole network, training only the per-block ladder
    # bytes and the RMSNorm weights (codes frozen); 0 = off. The presets set it (default and thorough: on; 200 is the
    # Qwen3.5-4B study value). The network is split layer-wise over the devices, and the phase is
    # skipped with a note if it still does not fit.
    final_kl: int = 0
    final_batch: int = 2  # sequences per step
    # ladder bytes, in 8-bit levels per step: 0.03 is the Qwen3.5-4B value (sweep 0.02 / 0.025 /
    # 0.03 / 0.035 / 0.04 in docs/surfaces.md; 0.04 and 0.05 raise the held-out KL; 0.05 was best
    # on Qwen3.5-0.8B). Only the 4B has been swept: the 27B is untested.
    final_lr_p: float = 0.03
    final_lr_norm: float = 5e-5
    final_norms: bool = True
    final_bytes: bool = True
    final_tokens: int = 0  # positions per sequence in the loss (0 = all)
    final_evals: int = 4


# Fields of the final logit-KL phase: never part of the layer-wise fingerprint (they do
# not change the layer artifacts), fingerprinted separately by hi2.finalkl.
FINAL_FIELDS = {f for f in QadConfig.__dataclass_fields__ if f.startswith("final_")}


# Chosen on Qwen3.5-0.8B at 3.0 bpw (docs/qad.md); everything else default.
# WARNING: "fast" is NOT recommended for production checkpoints (reduced step
# budget, aggressive early stopping, and no final logit-KL; regressed 27B mix
# KLD by +36% and tool-calling by 32 points). Use "default" or "thorough".
FINAL_KL_STEPS = 200  # the Qwen3.5-4B study value (docs/lowbit.md)
NOT_RECOMMENDED_PRESETS = frozenset({"fast"})
PRESETS: dict[str, dict] = {
    "fast": dict(budget=0.5, min_gain=0.01, min_steps=75, eval_every=50),
    "default": dict(final_kl=FINAL_KL_STEPS),
    "thorough": dict(steps=600, batch=8, samples=512, final_kl=FINAL_KL_STEPS),
}


def make_config(preset: str = "default", overrides: dict | None = None) -> QadConfig:
    """Build a :class:`QadConfig` from ``preset`` (``'fast'`` is NOT recommended for production)."""
    if preset not in PRESETS:
        raise SystemExit(f"unknown QAD preset {preset!r} (choose {list(PRESETS)})")
    if preset in NOT_RECOMMENDED_PRESETS:
        warnings.warn(
            "QAD preset 'fast' is NOT recommended for production HI2 checkpoints "
            "(reduced step budget, aggressive early stopping, and no final logit-KL). "
            "Use 'default' or 'thorough' instead.",
            UserWarning,
            stacklevel=2,
        )
    qc = QadConfig(**PRESETS[preset])
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if not hasattr(qc, k):
            raise SystemExit(
                f"unknown QAD option {k!r}; valid: {list(asdict(QadConfig()))}"
            )
        cur = getattr(qc, k)
        if isinstance(cur, bool):
            v = (
                v
                if isinstance(v, bool)
                else str(v).lower() in ("1", "true", "yes", "on")
            )
        elif cur is not None:
            v = type(cur)(v)
        setattr(qc, k, v)
    if qc.sampling not in ("random", "balanced", "head"):
        raise SystemExit("QAD sampling must be 'random', 'balanced' or 'head'")
    if qc.latent_units not in ("abs", "step"):
        raise SystemExit("QAD latent_units must be 'abs' or 'step'")
    if qc.init not in ("ptq", "weights"):
        raise SystemExit("QAD init must be 'ptq' or 'weights'")
    if qc.dtype not in ("float32", "float16", "bfloat16"):
        raise SystemExit("QAD dtype must be 'float32', 'float16' or 'bfloat16'")
    if qc.samples < 1 or qc.steps < 0 or qc.batch < 1 or qc.val < 1:
        raise SystemExit("QAD samples/batch/val must be >= 1 and steps >= 0")
    if qc.accum < 1:
        raise SystemExit("QAD accum must be >= 1")
    if qc.clip < 0:
        raise SystemExit("QAD clip must be >= 0 (0 = off)")
    if qc.expert_groups < 0:
        raise SystemExit("QAD expert_groups must be >= 0 (0 = as many as fit)")
    return qc


# Measured QAD step time on one Radeon PRO V620 (4 x 2048 tokens per step): 0.35 s for the
# 21.5M quantized parameters per layer of Qwen3.5-0.8B, about 0.95 s for Qwen3.5-4B.
_STEP_S, _STEP_P, _STEP_EXP, _OVERHEAD = 0.35, 21.5e6, 0.6, 1.15


def estimate_seconds(
    src, qc: "QadConfig", seq_len: int, include=None, exclude=None, gpu: bool = True
) -> tuple[float, int]:
    """Rough QAD wall time (seconds) and the number of decoder layers, from the checkpoint's
    tensor shapes (no weights read). Scales the measured step time by parameters per layer
    (power 0.6) and tokens per step; a CPU is assumed 30x slower."""
    import json as _json
    from pathlib import Path as _Path

    import regex as re

    from .checkpoint import DEFAULT_EXCLUDE, is_eligible, open_source, source_map

    src = _Path(src)
    cfg = _json.loads((src / "config.json").read_text())
    n_layers = int(cfg.get("text_config", cfg).get("num_hidden_layers", 0) or 0)
    inc = re.compile(include) if include else None
    exc = re.compile(exclude or DEFAULT_EXCLUDE)
    total = 0
    wmap = source_map(src)
    for shard in sorted(set(wmap.values())):
        with open_source(src, shard) as f:
            for name in f.keys():  # noqa: SIM118
                if "layers." not in name or name.startswith("mtp"):
                    continue
                sl = f.get_slice(name)
                shape = sl.get_shape()
                dt = (
                    torch.float16
                    if sl.get_dtype() in ("F16", "BF16", "F32")
                    else torch.int8
                )
                if is_eligible(name, shape, dt, inc, exc):
                    total += shape[0] * shape[1]
    if n_layers <= 0 or total == 0:
        return 0.0, n_layers
    per_layer = total / n_layers
    step = (
        _STEP_S
        * (per_layer / _STEP_P) ** _STEP_EXP
        * (qc.batch * qc.accum * seq_len / 8192)
    )
    steps = qc.steps * min(qc.budget, 1.0) * len(parse_layers(qc.layers, n_layers))
    sec = step * steps * _OVERHEAD
    return (sec if gpu else 30 * sec), n_layers


def parse_layers(spec: str | None, n_layers: int) -> set[int]:
    """``"0-3,7"`` -> {0, 1, 2, 3, 7}; None -> every layer; ``"none"`` -> no layer (each
    is encoded by PTQ and only the final logit-KL phase trains)."""
    if spec is not None and spec.strip() == "none":
        return set()
    if spec is None or spec.strip() in ("", "all"):
        return set(range(n_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    bad = [i for i in out if i < 0 or i >= n_layers]
    if bad:
        raise SystemExit(
            f"--qad-layers {spec!r}: no layer {bad[0]} (model has {n_layers})"
        )
    return out


# ---- fake-quantised Linear ---------------------------------------------------


def _ste(value: torch.Tensor, surrogate: torch.Tensor) -> torch.Tensor:
    """``value`` exactly in the forward, the gradient of ``surrogate`` in the backward
    (``s - s.detach()`` is exactly zero in floating point)."""
    return value + (surrogate - surrogate.detach())


# ---- one layer ---------------------------------------------------------------


def _nmse(out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return ((out - tgt) ** 2).mean() / (tgt**2).mean().clamp_min(1e-30)


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def is_norm_param(name: str, p: torch.Tensor) -> bool:
    """RMSNorm/LayerNorm weights (``input_layernorm.weight``, ``q_norm.weight``,
    ``norm.weight``, ...): 1-D parameters of a module whose name contains ``norm``."""
    parts = name.split(".")
    return (
        p.ndim == 1 and parts[-1] == "weight" and len(parts) > 1 and "norm" in parts[-2]
    )


def head_kl(head, out: torch.Tensor, tgt: torch.Tensor, pos) -> torch.Tensor:
    """Mean KL(teacher || student) of the logits ``lm_head(norm(h))`` at the positions
    ``pos`` of ``[1, T, H]`` hidden states (teacher ``tgt``, student ``out``)."""
    norm, lm = head
    with torch.no_grad():
        lt = torch.log_softmax(lm(norm(tgt[0, pos])).float(), -1)
    ls = torch.log_softmax(lm(norm(out[0, pos])).float(), -1)
    return (lt.exp() * (lt - ls)).sum(-1).mean()


def _kw(kw, i):
    """The keyword inputs of sample ``i``: ``kw`` itself, or ``kw(i)`` when they depend on
    the sample (:func:`train_layer`'s ``calls``)."""
    return kw(i) if callable(kw) else kw


def _parallel_step(w, wd, batch, xs, ys, workers, dtype=torch.float32):
    """One data-parallel step: worker ``k`` (device, layer copy, kwargs) takes every
    ``len(workers)``-th sequence of ``batch``, runs its forward and backward on its own
    copy of the decoded weights, and the gradients are summed on the first device.
    Returns ``(loss, [gradient per weight in w's order])``."""
    from concurrent.futures import ThreadPoolExecutor

    from torch.func import functional_call

    n = len(workers)

    def work(k):
        dev, lay, kw = workers[k]
        stager = PinnedWindow()
        wk = (
            wd
            if k == 0
            else {
                a: stager.to_device(v.detach(), dev, dtype=dtype) for a, v in w.items()
            }
        )
        if k:
            for v in wk.values():
                v.requires_grad_(True)
        tot = 0.0
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            for i in batch[k::n]:
                x = stager.to_device(xs[i], dev, dtype=dtype)
                out = _out(functional_call(lay, wk, (x,), _kw(kw, i)))
                tgt = stager.to_device(ys[i], dev).float()
                loss = _nmse(out.float(), tgt) / len(batch)
                loss.backward()
                tot += loss.item()
        return wk, tot

    with ThreadPoolExecutor(n) as pool:
        res = list(pool.map(work, range(n)))
    first = workers[0][0]
    grads = []
    for a in w:
        g = None
        for wk, _ in res:
            gk = wk[a].grad
            if gk is not None:
                gk = gk.to(first).float()
                g = gk if g is None else g + gk
        grads.append(torch.zeros_like(wd[a], dtype=torch.float32) if g is None else g)
    return sum(t for _, t in res), grads


class _GroupBatches:
    """Batches of complete sample groups (:func:`train_layer`'s ``groups``).

    A looped model's layer is called once per pass; its passes of one window must reach one
    optimizer step together so their nMSE is summed (a mean over the batch is the sum up to
    the constant 1 / batch, which AdamW's update does not depend on). Groups are drawn in a
    shuffled order, whole; a batch is at least ``batch`` samples and may be larger when the
    batch does not divide the group size."""

    def __init__(
        self,
        groups: list[int],
        batch: int,
        generator: torch.Generator,
        allowed: list[int] | None = None,
    ):
        self.by: dict[int, list[int]] = {}
        self.key: dict[int, int] = {}
        allowed = set(range(len(groups))) if allowed is None else set(allowed)
        for i, g in enumerate(groups):
            if i not in allowed:
                continue
            self.by.setdefault(g, []).append(i)
            self.key[i] = g
        self.ids = list(self.by)
        self.batch, self.g, self.order = batch, generator, []

    def next(self) -> list[int]:
        while len(self.order) < self.batch:
            for j in torch.randperm(len(self.ids), generator=self.g).tolist():
                self.order += self.by[self.ids[j]]
        batch = []
        while len(batch) < self.batch:
            k = len(self.by[self.key[self.order[0]]])
            batch += self.order[:k]
            self.order = self.order[k:]
        return batch


def _sample_batches(
    order: list[int],
    batch: int,
    accum: int,
    train_idx: list[int],
    generator: torch.Generator,
) -> tuple[list[list[int]], list[int]]:
    """``accum`` consecutive micro-batches of ``batch`` training samples, and the order
    left over. The generator draws complete shuffled permutations, so a sequence can
    repeat only after every training sequence was seen (the old single-batch path)."""
    need = batch * accum
    while len(order) < need:
        order += [
            train_idx[j]
            for j in torch.randperm(len(train_idx), generator=generator).tolist()
        ]
    batches = [order[i : i + batch] for i in range(0, need, batch)]
    return batches, order[need:]


def train_layer(
    layer: nn.Module,
    fq: dict[str, nn.Module],
    xs: list[torch.Tensor],
    ys: list[torch.Tensor],
    train_idx: list[int],
    val_idx: list[int],
    kwargs: dict,
    qc: QadConfig,
    dev: torch.device,
    log=print,
    tag: str = "",
    fallback: dict[str, nn.Module] | None = None,
    steps: int | None = None,
    head: tuple | None = None,
    replicas: list[torch.device] | None = None,
    calls=None,
    groups: list[int] | None = None,
) -> dict:
    """Train the fake-quantised Linears ``fq`` (submodule name -> module) of ``layer``
    so that ``layer(xs[i]) ~ ys[i]``. Returns loss/time info; ``fq`` is left at the
    best state (trained, or the initialisation when ``keep_best`` and it was better).
    ``fallback`` (same structure, e.g. the PTQ encoding) is scored on the held-out
    sequences too; with ``keep_best`` its state is taken when it beats training, and
    ``val_before`` is its loss.

    With ``qc.train_norms`` the layer's norm weights train too (``info["norms"]`` holds
    the kept values, empty when the PTQ fallback wins); ``head`` = (final norm, LM head)
    adds ``qc.kl_weight`` x the logit KL on ``qc.kl_tokens`` positions to the loss.

    ``calls`` (a looped model, :mod:`hi2.qad_looped`): an object whose ``kwargs(i, dev,
    dtype)`` returns the keyword inputs of sample ``i`` (the mask and position tensors of
    its layer call, its block states and messages) instead of the one ``kwargs`` for all.
    ``groups``: one integer per sample; samples of one group reach an optimizer step
    together (a looped layer's passes of one window), whole groups only."""
    from torch.func import functional_call

    from .layerwise import to_device

    t0 = time.time()
    acc = getattr(torch, "accelerator", None)
    on_gpu = (
        dev.type != "cpu"
        and acc is not None
        and hasattr(acc, "reset_peak_memory_stats")
    )
    if on_gpu:
        acc.reset_peak_memory_stats()
    dt = getattr(torch, qc.dtype)  # the math dtype of the layer forward and backward
    if dt is torch.bfloat16 and dev.type == "cuda" and torch.version.hip:
        arch = torch.cuda.get_device_properties(dev).gcnArchName
        if arch.startswith("gfx10"):
            raise SystemExit(
                f"bfloat16 matrix math is not available on {arch}: RDNA2 has no "
                "fdot2.bf16 instruction and the compiler stops with 'Cannot select: "
                "intrinsic %llvm.amdgcn.fdot2.bf16.bf16'. Use --qad-dtype float16."
            )
    layer = copy.deepcopy(layer)
    reps = []
    if (
        replicas
        and len(replicas) > 1
        and qc.data_parallel
        and not qc.train_norms
        and head is None
    ):
        from .executor import serialize_triton_autotune

        serialize_triton_autotune()
        for d in replicas:
            if d != dev:
                r = module_to_device(copy.deepcopy(layer), d, dtype=dt)
                for p in r.parameters():
                    p.requires_grad_(False)
                reps.append((d, r))
    layer = module_to_device(layer, dev, dtype=dt)
    for p in layer.parameters():
        p.requires_grad_(False)
    for m in fq.values():
        module_to_device(m, dev)
    stager = PinnedWindow()
    if calls is None:
        kw = to_device(kwargs, dev, stager)
        reps = [(d, r, to_device(kwargs, d, stager)) for d, r in reps]
    else:
        kw = partial(calls.kwargs, dev=dev, dtype=dt)
        reps = [(d, r, partial(calls.kwargs, dev=d, dtype=dt)) for d, r in reps]
    norm_params = {}
    if qc.train_norms:
        for n, p in layer.named_parameters():
            if is_norm_param(n, p):
                p.data = p.data.float()
                p.requires_grad_(True)
                norm_params[n] = p
    hd = None
    if head is not None:
        hd = tuple(module_to_device(copy.deepcopy(m), dev).float() for m in head)
        for m in hd:
            for p in m.parameters():
                p.requires_grad_(False)
        kg = torch.Generator().manual_seed(qc.seed + 1)
        n_tok = xs[0].shape[-2]
        k_tok = min(qc.kl_tokens, n_tok) if qc.kl_tokens > 0 else n_tok
        val_pos = {i: torch.randperm(n_tok, generator=kg)[:k_tok] for i in val_idx}

    def loss_fn(out, i, pos=None):
        tgt = stager.to_device(ys[i], dev).float()
        loss = _nmse(out.float(), tgt)
        if hd is not None:
            if pos is None:
                pos = torch.randperm(n_tok, generator=kg)[:k_tok]
            loss = loss + qc.kl_weight * head_kl(
                hd, out.float(), tgt, stager.to_device(pos, dev)
            )
        return loss

    def weights(mods=None):
        return {f"{n}.weight": m() for n, m in (mods or fq).items()}

    def run(wd, i):
        return _out(
            functional_call(
                layer, wd, (stager.to_device(xs[i], dev, dtype=dt),), _kw(kw, i)
            )
        )

    @torch.no_grad()
    def val_loss(mods=None) -> float:
        wd = {k: v.detach().to(dt) for k, v in weights(mods).items()}
        return sum(
            loss_fn(run(wd, i), i, val_pos[i] if hd is not None else None).item()
            for i in val_idx
        ) / max(len(val_idx), 1)

    def snapshot():
        st = {
            n: {k: v.detach().clone() for k, v in m.state_dict().items()}
            for n, m in fq.items()
        }
        st["__norms__"] = {n: p.detach().clone() for n, p in norm_params.items()}
        return st

    def restore(st):
        for n, m in fq.items():
            m.load_state_dict(st[n])
        for n, p in norm_params.items():
            p.data.copy_(st["__norms__"][n])

    loss0 = val_loss()
    loss_fb = None
    if fallback is not None:
        for m in fallback.values():
            module_to_device(m, dev)
        loss_fb = val_loss(fallback)
    best, best_state = loss0, snapshot() if qc.keep_best else None
    lat, prm = [], []
    for m in fq.values():
        a, b = m.param_groups()
        lat += a
        prm += b
    param_groups = [{"params": lat, "lr": qc.lr_w}, {"params": prm, "lr": qc.lr_p}]
    if norm_params:
        param_groups.append({"params": list(norm_params.values()), "lr": qc.lr_norm})
    try:  # the fused implementation halves the optimizer step on a GPU
        opt = torch.optim.AdamW(
            param_groups, weight_decay=0.0, fused=dev.type == "cuda"
        )
    except (RuntimeError, ValueError):
        opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    n_steps = qc.steps if steps is None else steps  # this layer's allotment
    warm = max(1, int(qc.warmup * n_steps))

    def lr_scale(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    g = torch.Generator().manual_seed(qc.seed)
    if groups is not None and len(groups) != len(xs):
        raise ValueError(f"groups has {len(groups)} entries for {len(xs)} samples")
    gb = _GroupBatches(groups, qc.batch, g, train_idx) if groups is not None else None
    order: list[int] = []
    every = qc.eval_every or max(1, n_steps // max(1, qc.evals))
    trace = [(0, None, loss0)]
    step_trace: list[dict] = []
    accum = max(1, int(qc.accum))
    train_loss = float("nan")
    spent, stopped = 0, False
    for step in range(n_steps):
        spent = step + 1
        if gb is not None:
            batches = [gb.next() for _ in range(accum)]
        else:
            batches, order = _sample_batches(order, qc.batch, accum, train_idx, g)
        total_n = sum(len(b) for b in batches)
        w = weights()
        # the detached copies are the leaves the backward writes into: the rounding of the
        # math dtype is a straight-through (the gradient of the rounded weight goes to the
        # float32 latent unchanged)
        wd = {k: v.detach().to(dt).detach().requires_grad_(True) for k, v in w.items()}
        tot = 0.0
        if not reps:
            for batch in batches:
                for i in batch:
                    loss = loss_fn(run(wd, i), i) / total_n
                    loss.backward()
                    tot += loss.item()
            grads = [wd[k].grad.float() if wd[k].grad is not None else None for k in w]
        else:
            grads = None
            for batch in batches:
                tot_b, grads_b = _parallel_step(
                    w, wd, batch, xs, ys, [(dev, layer, kw)] + reps, dtype=dt
                )
                scale = len(batch) / total_n
                tot += tot_b * scale
                if grads is None:
                    grads = [g * scale for g in grads_b]
                else:
                    grads = [a + g * scale for a, g in zip(grads, grads_b)]
                for v in wd.values():
                    v.grad = None
        if not reps:
            names = [k for k in w if wd[k].grad is not None]
            torch.autograd.backward([w[k] for k in names], [wd[k].grad for k in names])
        else:
            torch.autograd.backward(list(w.values()), grads)
        # Global gradient norm of the trained tensors (latents, ladder parameters, norms)
        # before the clip; the per-step trace records it and clipping keeps it bounded.
        grad_norm = math.sqrt(
            sum(
                (p.grad.float().pow(2).sum().item() if p.grad is not None else 0.0)
                for p in [*lat, *prm, *norm_params.values()]
            )
        )
        if qc.clip > 0 and grad_norm > qc.clip:
            coef = qc.clip / (grad_norm + 1e-12)
            for p in [*lat, *prm, *norm_params.values()]:
                if p.grad is not None:
                    p.grad.mul_(coef)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        for m in fq.values():
            m.project()
        train_loss = tot
        step_trace.append({"step": step + 1, "train": tot, "grad_norm": grad_norm})
        if (step + 1) % every == 0 or step + 1 == n_steps:
            prev = trace[-1][2]
            vl = val_loss()
            trace.append((step + 1, tot, vl))
            if qc.keep_best and vl < best:
                best, best_state = vl, snapshot()
            log(
                f"  {tag} step {step + 1}/{n_steps} train {tot:.4e} "
                f"val {vl:.4e} grad {grad_norm:.3e}"
            )
            if event := getattr(log, "event", None):
                event(
                    "qad",
                    "running",
                    layer=tag,
                    step=step + 1,
                    total_steps=n_steps,
                    elapsed_s=time.time() - t0,
                    validation_nmse=vl,
                )
            if (
                qc.min_gain > 0
                and step + 1 >= qc.min_steps
                and step + 1 < n_steps
                and prev - vl < qc.min_gain * prev
            ):
                stopped = True
                log(
                    f"  {tag} early stop at step {step + 1}: gain under {qc.min_gain:.1%}"
                )
                break
    final = trace[-1][2]
    kept = "trained"
    if qc.keep_best and best_state is not None and (best < final or n_steps == 0):
        restore(best_state)
        kept = "init" if best == loss0 else "best"
    after = min(best, final) if qc.keep_best else final
    norms = {n: p.detach().cpu().clone() for n, p in norm_params.items()}
    if qc.keep_best and loss_fb is not None and loss_fb <= after:
        for n in list(fq):  # the caller exports from fq: hand it the fallback modules
            fq[n] = fallback[n]
        kept, after, norms = "ptq", loss_fb, {}
    out = {
        "val_before": loss0 if loss_fb is None else loss_fb,
        "val_init": loss0,
        "val_after": after,
        "val_final": final,
        "train_last": None if math.isnan(train_loss) else train_loss,
        "kept": kept,
        "steps": spent,
        "allotted": n_steps,
        "early_stop": stopped,
        "seconds": time.time() - t0,
        "gpu_peak_gib": acc.max_memory_allocated() / 2**30 if on_gpu else None,
        "trace": trace,
        "step_trace": step_trace,
    }
    if qc.train_norms:
        out["norms"] = norms
    return out


# ---- shared QAD buffers and helpers --------------------------------------------


def _avail_ram() -> int:
    """Bytes of RAM a new allocation can use: ``MemAvailable`` (free memory plus the page cache the
    kernel gives back on demand). ``sysconf(SC_AVPHYS_PAGES)`` counts only never-used pages, which
    on a box that has read a few model files is a small fraction of the real headroom."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 1 << 62


def buffer_dtype(qc: QadConfig, n_seq: int, seq_len: int, hidden: int, log=print):
    """fp32 hidden-state buffers if they (three sets plus one transient) fit in half the free RAM, else bf16."""
    need = 4 * n_seq * seq_len * hidden * 4  # three buffers + one transient output set
    if qc.buffer_dtype != "auto":
        return getattr(torch, qc.buffer_dtype)
    if need <= 0.5 * _avail_ram():
        return torch.float32
    if need / 2 <= 0.8 * _avail_ram():
        log(
            f"QAD: {need / 2**30:.1f} GiB of fp32 hidden states do not fit; using bf16 buffers"
        )
        return torch.bfloat16
    raise SystemExit(
        f"QAD needs about {need / 2**31:.1f} GiB of RAM for hidden states even in bf16; "
        "lower --qad-samples or --seq-len"
    )


def _propagate(layer, ex, src, kwargs, dst) -> None:
    """``dst[i] = layer(src[i])`` for every sequence, written in place (``dst`` may be
    ``src``: each output is computed before it is stored)."""
    from .layerwise import _layer_pass

    res = _layer_pass(layer, ex.devices, len(src), src, kwargs, {}, {}, False)
    stager = PinnedWindow()
    for o, *_ in res:
        for i, v in o.items():
            dst[i].copy_(stager.to_host(v))
    del res


def _buffers(hidden, dtype, n_sets: int = 3):
    """``n_sets`` preallocated ``[n, 1, T, H]`` buffers (as lists of per-sequence views),
    each initialised with ``hidden``. They are reused for every layer, so the RAM held by
    hidden states is constant over the run."""
    shape = (len(hidden), *hidden[0].shape)
    out = []
    for _ in range(n_sets):
        buf = torch.empty(shape, dtype=dtype)
        for i, h in enumerate(hidden):
            buf[i].copy_(h)
        out.append(list(buf.unbind(0)))
    return out


class StepBudget:
    """Spreads ``budget x steps x n_layers`` optimizer steps over the trained layers, in
    order. Each layer gets the remaining budget per remaining layer, scaled by how much
    the previous layer gained relative to the mean gain so far (clamped to 0.5x..2x,
    the first layer 2x), within ``[min_steps, steps]``. Steps a layer leaves unused
    (early stop) go to the later layers. ``budget >= 1`` gives every layer ``steps``."""

    def __init__(self, qc: QadConfig, n_layers: int):
        self.cap = qc.steps
        self.floor = min(max(qc.min_steps, 1), qc.steps)
        self.full = qc.budget >= 1
        self.n = n_layers
        self.total = (
            qc.steps * n_layers if self.full else round(qc.budget * qc.steps * n_layers)
        )
        self.left, self.spent = n_layers, 0
        self.gains: list[float] = []
        self.step_sec: list[float] = []

    def allot(self) -> int:
        if self.full:
            return self.cap
        base = (self.total - self.spent) / max(1, self.left)
        w = 2.0
        if self.gains:
            mean = sum(self.gains) / len(self.gains)
            w = min(2.0, max(0.5, self.gains[-1] / mean)) if mean > 0 else 0.5
        return int(max(self.floor, min(self.cap, round(base * w))))

    def record(self, info: dict) -> None:
        self.left -= 1
        steps = info.get("steps", self.cap)
        self.spent += steps
        if "val_before" in info:
            before = max(info["val_before"], 1e-30)
            self.gains.append(max(0.0, 1 - info["val_after"] / before))
        if steps and info.get("seconds"):
            self.step_sec.append(info["seconds"] / steps)

    def summary(self) -> str:
        nominal = self.cap * self.n
        sec = sum(self.step_sec) / len(self.step_sec) if self.step_sec else 0.0
        saved = max(0, nominal - self.spent) * sec
        return (
            f"QAD steps spent {self.spent} of {nominal} ({100 * self.spent / max(nominal, 1):.0f} %), "
            f"saved about {saved / 60:.0f} min"
        )


def split_indices(n: int, qc: QadConfig) -> tuple[list[int], list[int]]:
    """Training and held-out sequence indices; the held-out ones are spread over the set
    (with random sampling the windows are sorted by position, so the tail would be one
    domain)."""
    val_idx = sorted(range(n - 1, -1, -max(1, n // qc.val))[: qc.val])
    train_idx = [i for i in range(n) if i not in set(val_idx)]
    return train_idx, val_idx


@dataclass
class QadResult:
    tensors: dict = field(default_factory=dict)  # checkpoint name -> HI2Tensor
    layers: list = field(default_factory=list)  # per-layer info
    dense: dict = field(default_factory=dict)  # checkpoint name -> trained dense tensor


def final_norm(model: nn.Module, layers_path: str) -> nn.Module:
    """The decoder's final norm (sibling ``norm`` of the layer list)."""
    base = layers_path.rsplit(".", 1)[0]
    for name in (f"{base}.norm", f"{base}.final_layernorm", f"{base}.ln_f"):
        try:
            return model.get_submodule(name)
        except AttributeError:
            continue
    raise SystemExit(f"cannot find the final norm next to {layers_path}")
