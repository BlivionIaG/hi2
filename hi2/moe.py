# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Mixture-of-experts support: per-expert Linear views, routed-token statistics,
per-expert allocation weights.

Checkpoints such as OLMoE store every expert as 2-D tensors
(``mlp.experts.E.{gate,up,down}_proj.weight``), which is also what the fork loads, but
recent transformers fuse them into 3-D parameters (``experts.gate_up_proj [E, 2I, H]``,
``experts.down_proj [E, H, I]``) when the model is built. :func:`unfuse_experts`
replaces such a module by a ModuleList of per-expert ``gate_proj`` / ``up_proj`` /
``down_proj`` Linears (views of the same storage) whose module paths are the checkpoint
names, with the same forward. Every expert Linear then gets the existing Linear hooks
and sees only the tokens routed to it; gate and up receive the very same tensor, so
they share one statistics accumulator and one Hessian.
"""

import inspect
import statistics
from pathlib import Path

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# ``<prefix>experts.<E>.<proj>`` (module path or checkpoint name, with or without .weight)
EXPERT_RE = re.compile(
    r"^(?P<pre>.*?\bexperts)\.(?P<e>\d+)\.(?P<proj>[^.]+)(?:\.weight)?$"
)
# Fused 3-D expert parameters on disk: ``<prefix>experts.{gate_up_proj|down_proj}``
FUSED_EXPERT_RE = re.compile(
    r"^(?P<pre>.*?\bexperts)\.(?P<kind>gate_up_proj|down_proj)(?:\.weight)?$"
)
# Siblings of an expert that always receive the same input (gate/up; Mixtral w1/w3).
SHARED_INPUT = {"up_proj": "gate_proj", "w3": "w1"}
_MOE_W13_RE = re.compile(
    r"(?:^|\.)experts?(?:\.\d+)?\."
    r"(?:gate_proj|up_proj|gate_up_proj|gate_up|w1|w3|w13)(?:\.|$)"
)


def is_moe_w13_name(name: str) -> bool:
    """Return True for MoE gate/up (``w13``) projections that must keep ``col_scale=None``.

    Keeping ``col_scale=None`` on MoE ``w13`` preserves ``R_out = T`` shared-token
    ``FWHT-128`` activation transforms in ``vllm-rdna`` instead of ``T * top_k``.
    """
    return bool(_MOE_W13_RE.search(name))


def expert_parts(name: str) -> tuple[str, int, str] | None:
    """``(group prefix, expert index, projection)`` or None for a non-expert name."""
    m = EXPERT_RE.match(name)
    if m is None:
        return None
    return m.group("pre"), int(m.group("e")), m.group("proj")


def group_key(name: str) -> str:
    """Name with the expert index replaced by ``*``: one key per layer and projection."""
    p = expert_parts(name)
    return name if p is None else f"{p[0]}.*.{p[2]}"


def sibling_leader(name: str) -> str | None:
    """For an expert ``up_proj`` (``w3``), the ``gate_proj`` (``w1``) it shares its input with."""
    p = expert_parts(name)
    if p is None or p[2] not in SHARED_INPUT:
        return None
    return f"{p[0]}.{p[1]}.{SHARED_INPUT[p[2]]}"


def is_gated_activation(act) -> bool:
    """True for a two-argument ``act(gate, up)`` (Inkling-2's soft-capped SwiGLU), False for
    the one-argument ``act(gate)`` of every other model (``nn.SiLU``, ``F.silu``, a lambda,
    a builtin without a signature)."""
    fn = act.forward if isinstance(act, nn.Module) else act
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    return sum(p.kind in positional and p.default is p.empty for p in params) == 2


def _view_linear(w: torch.Tensor) -> nn.Linear:
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
    lin.weight = nn.Parameter(w, requires_grad=False)
    return lin


class ClampedSwiGLU:
    """Two-argument clamped SwiGLU matching ``HYV4FlashExperts._apply_gate``."""

    def __init__(self, limit: float):
        self.limit = float(limit)

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate = gate.clamp(min=None, max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return F.silu(gate) * up


class ExpertMLP(nn.Module):
    def __init__(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
        super().__init__()
        self.gate_proj = _view_linear(gate)
        self.up_proj = _view_linear(up)
        self.down_proj = _view_linear(down)


class UnfusedExperts(nn.ModuleList):
    """Per-expert Linear view of fused 3-D experts, same forward as transformers'
    ``*Experts(hidden_states, top_k_index, top_k_weights)``.

    Standard models compute ``down(act_fn(gate) * up)`` and accumulate in
    ``hidden_states.dtype``. Two-argument ``act_fn(gate, up)`` (Inkling-2) accumulates
    in float32; ``swiglu_limit`` (HY4-Flash) uses :class:`ClampedSwiGLU` and
    accumulates in ``hidden_states.dtype``."""

    def __init__(self, fused: nn.Module):
        gu = fused.gate_up_proj.data
        down = fused.down_proj.data
        e, two_i, h = gu.shape
        i = two_i // 2
        if two_i % 2 or tuple(down.shape) != (e, h, i):
            raise NotImplementedError(
                f"unsupported fused expert layout gate_up {tuple(gu.shape)} down {tuple(down.shape)}"
            )
        super().__init__(ExpertMLP(gu[x, :i], gu[x, i:], down[x]) for x in range(e))
        if hasattr(fused, "act_fn"):
            self.act_fn = fused.act_fn
            self.gated = is_gated_activation(self.act_fn)
            self.acc_fp32 = self.gated
        elif hasattr(fused, "swiglu_limit"):
            self.act_fn = ClampedSwiGLU(float(fused.swiglu_limit))
            self.gated = True
            self.acc_fp32 = False
        else:
            raise ValueError(f"{type(fused).__name__}: missing act_fn or swiglu_limit")
        # The final logit-KL phase sets this on a model whose experts it trains: the
        # weight of every expert Linear is then rebuilt from its ladder in the backward
        # instead of being kept (128 experts of a layer hold gigabytes of it).
        self.checkpoint_experts = False

    def _expert(self, mlp, x):
        if self.gated:
            h = self.act_fn(mlp.gate_proj(x), mlp.up_proj(x))
        else:
            h = self.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
        return mlp.down_proj(h)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        acc = torch.float32 if self.acc_fp32 else hidden_states.dtype
        out = torch.zeros_like(hidden_states, dtype=acc)
        k = top_k_index.shape[-1]
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)  # token order kept inside an expert
        counts = torch.bincount(flat, minlength=len(self)).tolist()  # one host sync
        start = 0
        for e, mlp in enumerate(self):
            sel = order[start : start + counts[e]]
            start += counts[e]
            if sel.numel() == 0:
                continue
            tok, pos = sel // k, sel % k
            x = hidden_states[tok]  # one tensor for gate and up: shared statistics
            if self.checkpoint_experts and torch.is_grad_enabled():
                y = checkpoint(self._expert, mlp, x, use_reentrant=False)
            else:
                y = self._expert(mlp, x)
            y = y * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out.to(hidden_states.dtype)


def is_fused_experts(mod: nn.Module) -> bool:
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        isinstance(gu, torch.Tensor)
        and isinstance(dn, torch.Tensor)
        and gu.ndim == 3
        and dn.ndim == 3
        and (hasattr(mod, "act_fn") or hasattr(mod, "swiglu_limit"))
        and not getattr(mod, "has_bias", False)
    )


def fused_expert_parts(name: str) -> tuple[str, str] | None:
    """``(experts prefix, 'gate_up_proj'|'down_proj')`` or None."""
    m = FUSED_EXPERT_RE.match(name)
    return None if m is None else (m.group("pre"), m.group("kind"))


def is_fused_expert_tensor(name: str, shape, dtype, include, exclude) -> bool:
    """True for 3-D ``experts.{gate_up_proj,down_proj}`` weights eligible for HI2 (K % 128 == 0)."""
    parts = fused_expert_parts(name)
    if parts is None or len(shape) != 3 or not dtype.is_floating_point:
        return False
    pre, kind = parts
    if shape[0] <= 0 or shape[2] <= 0 or shape[2] % 128 != 0:
        return False
    if kind == "gate_up_proj" and (shape[1] <= 0 or shape[1] % 2 != 0):
        return False
    sample_names = (
        (f"{pre}.0.gate_proj.weight", f"{pre}.0.up_proj.weight")
        if kind == "gate_up_proj"
        else (f"{pre}.0.down_proj.weight",)
    )
    if include is not None and (
        include.search(name) is None
        and not any(include.search(s) is not None for s in sample_names)
    ):
        return False
    return exclude.search(name) is None and all(
        exclude.search(s) is None for s in sample_names
    )


def fused_expert_logical_names(
    name: str, shape: tuple[int, ...]
) -> list[tuple[str, tuple[int, int]]]:
    """Expand a 3-D fused expert tensor into its logical ``(name, (R, K))`` 2-D projections."""
    parts = fused_expert_parts(name)
    if parts is None or len(shape) != 3:
        raise ValueError(f"{name}: not a 3-D fused expert tensor (shape={shape})")
    pre, kind = parts
    e_cnt, rows, k = (int(shape[0]), int(shape[1]), int(shape[2]))
    out: list[tuple[str, tuple[int, int]]] = []
    if kind == "gate_up_proj":
        if rows % 2:
            raise ValueError(f"{name}: gate_up_proj rows {rows} must be even")
        inter = rows // 2
        for e in range(e_cnt):
            out.append((f"{pre}.{e}.gate_proj.weight", (inter, k)))
            out.append((f"{pre}.{e}.up_proj.weight", (inter, k)))
    else:
        for e in range(e_cnt):
            out.append((f"{pre}.{e}.down_proj.weight", (rows, k)))
    return out


def read_fused_expert_slice(
    src: Path | str, wmap: dict[str, str], logical_name: str
) -> torch.Tensor | None:
    """Slice one logical 2-D expert projection directly from a fused 3-D safetensor."""
    from .checkpoint import open_source
    from .model_loader import candidate_checkpoint_keys

    p = expert_parts(logical_name)
    if p is None:
        return None
    pre, e, proj = p
    if proj in ("gate_proj", "up_proj", "w1", "w3"):
        kind = "gate_up_proj"
    elif proj in ("down_proj", "w2"):
        kind = "down_proj"
    else:
        return None
    src_path = Path(src)
    for base in (f"{pre}.{kind}", f"{pre}.{kind}.weight"):
        for cand in candidate_checkpoint_keys(base):
            shard = wmap.get(cand)
            if shard is None:
                continue
            with open_source(src_path, shard) as f:
                sl = f.get_slice(cand)
                shape = sl.get_shape()
                if len(shape) != 3 or e >= int(shape[0]):
                    continue
                if kind == "gate_up_proj":
                    inter = int(shape[1]) // 2
                    if proj in ("gate_proj", "w1"):
                        return sl[e, :inter, :].contiguous()
                    return sl[e, inter:, :].contiguous()
                return sl[e, :, :].contiguous()
    return None


def apply_expert_hessian_fallback(
    hess_by_name: dict[str, object], *, min_tokens: int = 128
) -> tuple[dict[str, torch.Tensor], dict]:
    """Return mean second moments with layer-average shrinkage for under-sampled experts.

    For each ``(layer_prefix, proj)`` group among experts present in ``hess_by_name``,
    computes ``sigma_avg = sum(S_e) / sum(n_e)``; experts with ``n_e < min_tokens`` smoothly
    shrink toward ``sigma_avg`` (identical to :func:`blend` divided by ``min_tokens``).
    """
    groups: dict[str, list[tuple[str, object]]] = {}
    for name, h in hess_by_name.items():
        if expert_parts(name) is not None:
            groups.setdefault(group_key(name), []).append((name, h))

    sigmas: dict[str, torch.Tensor] = {}
    fallback_names: set[str] = set()
    counts: dict[str, int] = {}
    zero_experts = 0
    total_experts = 0

    for _gkey, items in groups.items():
        k = items[0][1].k
        avg_sum = torch.zeros(k, k, dtype=torch.float32)
        avg_n = 0
        for _name, h in items:
            avg_sum += h.S.detach().cpu().float()
            avg_n += int(h.n)
        for name, h in items:
            total_experts += 1
            n = int(h.n)
            counts[name] = n
            if n == 0:
                zero_experts += 1
            if n < min_tokens and avg_n > 0:
                fallback_names.add(name)
                if n == 0:
                    sigmas[name] = avg_sum / avg_n
                else:
                    blended_s, blended_n = blend(
                        h.S.detach().cpu().float(), n, avg_sum, avg_n, min_tokens
                    )
                    sigmas[name] = blended_s / blended_n
            elif n == 0:
                fallback_names.add(name)
                sigmas[name] = torch.eye(k, dtype=torch.float32)
            else:
                sigmas[name] = h.S.detach().cpu().float() / n

    for name, h in hess_by_name.items():
        if name not in sigmas:
            n = int(h.n)
            if n == 0:
                sigmas[name] = torch.eye(h.k, dtype=torch.float32)
            else:
                sigmas[name] = h.S.detach().cpu().float() / n

    ns = list(counts.values())
    stats = {
        "total_experts": total_experts,
        "zero_token_experts": zero_experts,
        "fallback_experts": len(fallback_names),
        "min_tokens_threshold": int(min_tokens),
        "min_tokens_seen": min(ns) if ns else 0,
        "median_tokens_seen": float(statistics.median(ns)) if ns else 0.0,
        "max_tokens_seen": max(ns) if ns else 0,
        "by_group": coverage(counts, fallback_names),
    }
    return sigmas, stats


def unfuse_experts(model: nn.Module) -> int:
    """Replace every fused-expert module of ``model`` in place; returns how many."""
    targets = [n for n, m in model.named_modules() if is_fused_experts(m)]
    for n in targets:
        model.set_submodule(n, UnfusedExperts(model.get_submodule(n)))
    return len(targets)


def _within_ulps(ref: torch.Tensor, got: torch.Tensor, ulps: int) -> bool:
    """``ref`` equals ``got`` bit for bit (``ulps`` 0), or differs by at most ``ulps`` units
    in the last place of ``got``'s dtype (``ulps * eps * |ref|``, and one subnormal step)."""
    if not ulps:
        return torch.equal(ref, got)
    fi = torch.finfo(got.dtype)
    ref, got = ref.double(), got.double()
    return bool(((ref - got).abs() <= ulps * fi.eps * (ref.abs() + fi.tiny)).all())


def check_unfused(model: nn.Module, src, resolve, log=print) -> None:
    """Compare the first expert Linear views with the checkpoint tensors they claim to
    be, so a wrong split (e.g. up before gate) fails loudly instead of silently.

    The tensors are read through :func:`hi2.checkpoint.open_source`. For a stock
    Inkling-2 directory (decoded on the fly) the model's own loader is the other side, a
    second implementation of the NVFP4 and MXFP8 formats: it multiplies the block scale,
    the code and the per-expert factor in another order than the reader (float32: one unit
    in the last place, in about a tenth of the elements of an NVFP4 layer) and casts the
    NVFP4 ``amax`` to the model's dtype first (float16 and bfloat16: up to two units, in
    about a fifth of them). The comparison allows two units there; every other model must
    match exactly."""
    from .checkpoint import open_source, source_map
    from .inkling_source import stock_view

    wmap = source_map(src)
    stock = stock_view(src) is not None
    checked = 0
    for name, p in model.named_parameters():
        if expert_parts(name) is None or expert_parts(name)[1] != 0:
            continue
        ckpt = resolve(name)
        if ckpt is None:
            raise SystemExit(f"{name}: no checkpoint tensor (fused experts on disk?)")
        with open_source(src, wmap[ckpt]) as f:
            ref = f.get_tensor(ckpt).to(p.dtype)
        ulps = 2 if stock else 0
        if ref.shape != p.shape or not _within_ulps(ref, p.data.cpu(), ulps):
            raise SystemExit(f"{name}: unfused expert view differs from {ckpt}")
        checked += 1
        if checked >= 3:
            break
    log(f"unfused experts: {checked} views match the checkpoint")


# ---------------------------------------------------------------- statistics


def blend(own_sum, own_n: int, avg_sum, avg_n: int, need: int):
    """Fill an expert's accumulator up to ``need`` tokens with the layer average:
    ``own + (need - n) * avg / avg_n`` (``need`` tokens in total)."""
    fill = (need - own_n) / max(avg_n, 1)
    return own_sum + fill * avg_sum.to(own_sum.device), need


def coverage(counts: dict[str, int], fallback) -> dict:
    """Per layer and projection group: min / median / max routed tokens per expert
    and the experts that borrowed statistics (``fallback``: a set of names)."""
    by: dict[str, list[tuple[int, int, bool]]] = {}
    for name, n in counts.items():
        p = expert_parts(name)
        if p is not None:
            by.setdefault(group_key(name), []).append((p[1], n, name in fallback))
    out = {}

    def natural(key):  # layers.2 before layers.10
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", key)]

    for key in sorted(by, key=natural):
        rows = by[key]
        ns = [n for _, n, _ in rows]
        out[key] = {
            "experts": len(rows),
            "min": min(ns),
            "median": statistics.median(ns),
            "max": max(ns),
            "fallback": sorted(e for e, _, fb in rows if fb),
        }
    return out


# ---------------------------------------------------------------- allocation


def expert_weights(
    tables: dict, share_floor: float = 0.05, power: float = 1.0
) -> dict[str, float]:
    """Allocation multiplier per tensor: 1 for dense tensors, ``share_e / E`` for the
    E experts of one layer and projection, with ``share_e = n_e / mean(n)`` (routed
    tokens relative to a uniform router, floored at ``share_floor``).

    All experts of a group together weigh as much as one dense projection (each token
    sees a router-weighted average of its experts' errors), and inside the group an
    expert counts in proportion to the tokens it serves.

    ``power`` p flattens (p < 1) or sharpens (p > 1) that dependence on the load: an
    expert counts as ``share_e ** p`` and the group still weighs 1 (``share_e ** p``
    over the sum of the group's). p = 0 weighs every expert alike whatever it serves,
    p = 1 (the default) is the weight above to the bit."""
    groups: dict[str, list[str]] = {}
    for name in tables:
        if expert_parts(name) is not None:
            groups.setdefault(group_key(name), []).append(name)
    out: dict[str, float] = {}
    for names in groups.values():
        ns = [tables[n].n_tokens for n in names]
        mean = sum(ns) / len(ns)
        shares = [max(c / mean if mean > 0 else 1.0, share_floor) for c in ns]
        total: float = len(names)
        if power != 1.0:
            shares = [s**power for s in shares]
            total = sum(shares)
        for n, s in zip(names, shares):
            out[n] = s / total
    return out


def probe_units(
    tables: dict, weights: dict[str, float]
) -> list[list[tuple[str, float]]]:
    """Units of the sensitivity probe: a dense tensor alone (weight 1), or all experts
    of a layer and projection together with their :func:`expert_weights`."""
    units: dict[str, list[tuple[str, float]]] = {}
    for name in tables:
        units.setdefault(group_key(name), []).append((name, weights.get(name, 1.0)))
    return list(units.values())
