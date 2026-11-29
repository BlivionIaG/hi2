# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Stacked layout of routed-expert HI2 v4.1 tensors (`hi2v4_*`)."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch

from .format_v4 import (
    GROUPS,
    PART_GROUP,
    SEED_COL,
    STACK_MARK_V4,
    SUPPORTED_NBITS,
    TENSOR_PREFIX_V4,
    HI2V4Checkpoint,
    HI2V4Tensor,
    build_stack_v4,
    split_stack_v4,
    to_tensors_v4,
)

LAYOUTS = ("per-expert", "stacked")


def header_bytes(path: Path) -> int:
    """Length of a safetensors file's JSON header."""
    with open(path, "rb") as fh:
        return int.from_bytes(fh.read(8), "little")


def checkpoint_stats(d: Path) -> dict:
    """Tensor count, header and file sizes of a checkpoint's shards."""
    from .checkpoint import weight_map

    wmap = weight_map(d)
    shards = sorted(set(wmap.values()))
    return {
        "tensors": len(wmap),
        "shards": len(shards),
        "header_bytes": sum(header_bytes(d / s) for s in shards),
        "file_bytes": sum((d / s).stat().st_size for s in shards),
        "per_shard": {
            s: {
                "tensors": sum(1 for v in wmap.values() if v == s),
                "header_bytes": header_bytes(d / s),
                "file_bytes": (d / s).stat().st_size,
            }
            for s in shards
        },
    }


def _stack_groups_v4(single: list[str]) -> dict[str, list[list[str]]]:
    from .moe import expert_parts

    found: dict[tuple[str, str], dict[int, dict[str, str]]] = {}
    for b in single:
        p = expert_parts(b)
        if p is None or p[2] not in PART_GROUP:
            continue
        g, _ = PART_GROUP[p[2]]
        found.setdefault((p[0], g), {}).setdefault(p[1], {})[p[2]] = b
    out: dict[str, list[list[str]]] = {}
    for (pre, g), by_e in found.items():
        parts = GROUPS[g]
        if sorted(by_e) != list(range(len(by_e))):
            continue
        if any(set(by_e[e]) != set(parts) for e in by_e):
            continue
        out[f"{pre}.{g}"] = [[by_e[e][p] for p in parts] for e in range(len(by_e))]
    return out


def _plan_stacked_v4(
    ck: HI2V4Checkpoint, files: dict, keys: dict, log
) -> dict[str, list[list[str]]]:
    plan: dict[str, list[list[str]]] = {}
    prefix = f".{TENSOR_PREFIX_V4}"
    for s, members in _stack_groups_v4(ck.single).items():
        try:
            small: list[list[HI2V4Tensor]] = []
            for parts in members:
                row: list[HI2V4Tensor] = []
                for b in parts:
                    sh = ck.shard(b)
                    f = files[sh]
                    names = keys[sh]
                    cs_k = f"{b}{prefix}col_scale"
                    co = f.get_tensor(f"{b}{prefix}code_off")
                    nb = f.get_tensor(f"{b}{prefix}row_nbits")
                    nb0 = int(nb[0].item())
                    k = (int(co[1].item() - co[0].item()) * 32) // nb0
                    cbt = {
                        nb_i: f.get_tensor(f"{b}{prefix}cb{nb_i}")
                        for nb_i in SUPPORTED_NBITS
                        if f"{b}{prefix}cb{nb_i}" in names
                    } or None
                    row.append(
                        HI2V4Tensor(
                            codes=torch.empty(0, dtype=torch.int32),
                            code_off=co,
                            row_scale=torch.empty(nb.shape[0], dtype=torch.float16),
                            row_nbits=nb,
                            shape=(nb.shape[0], k),
                            codebook=ck.codebook,
                            col_seed=ck.col_seed,
                            col_off=ck.col_off,
                            col_scale=f.get_tensor(cs_k) if cs_k in names else None,
                            codebook_tables=cbt,
                        )
                    )
                small.append(row)
            build_stack_v4(small)
            plan[s] = members
        except ValueError as err:
            log(f"restack: {s} kept per expert ({err})")
    return plan


def restack(
    src: Path, out: Path, layout: str, log=print, overwrite: bool = False
) -> dict:
    """Rewrite an HI2 v4.x checkpoint ``src`` into ``out`` in ``stacked`` or
    ``per-expert`` MoE layout without re-encoding."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        raise ValueError("restack needs a different output directory")
    if out.exists() and any(out.glob("*.safetensors")) and not overwrite:
        raise SystemExit(f"{out} already holds a checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    ck = HI2V4Checkpoint(src)
    shards = sorted(set(ck.wmap.values()))
    mark = f".{TENSOR_PREFIX_V4}"
    moves: dict[str, list] = {s: [] for s in shards}

    with ExitStack() as es:
        files = {s: es.enter_context(safe_open(src / s, "pt")) for s in shards}
        keys = {s: frozenset(f.keys()) for s, f in files.items()}
        if layout == "stacked":
            plan = _plan_stacked_v4(ck, files, keys, log)
            member_of = {
                b: s for s, members in plan.items() for parts in members for b in parts
            }
            by_pre: dict[str, Counter] = {}
            for s, members in plan.items():
                c = by_pre.setdefault(s.rpartition(".")[0], Counter())
                for parts in members:
                    for b in parts:
                        c[ck.shard(b)] += 1
            target = {
                s: min(
                    by_pre[s.rpartition(".")[0]].items(), key=lambda kv: (-kv[1], kv[0])
                )[0]
                for s in plan
            }
            placed: set[str] = set()
            for sh in shards:
                for name in files[sh].keys():  # noqa: SIM118
                    b = name.rsplit(mark, 1)[0] if mark in name else None
                    if b is not None and b in member_of:
                        s = member_of[b]
                        if s not in placed and target[s] == sh:
                            moves[sh].append(("stack", s))
                            placed.add(s)
                        continue
                    moves[sh].append(("copy", name))
            for s in plan:
                if s not in placed:
                    moves[target[s]].append(("stack", s))
            stacks_out = plan
        else:
            stack_set = set(ck.stacked)
            for sh in shards:
                done: set[str] = set()
                for name in files[sh].keys():  # noqa: SIM118
                    b = name.rsplit(mark, 1)[0] if mark in name else None
                    if b in stack_set:
                        if b not in done:
                            moves[sh].append(("split", b))
                            done.add(b)
                        continue
                    moves[sh].append(("copy", name))
            stacks_out = {}

        new_map: dict[str, str] = {}
        total = 0
        for sh in shards:
            f = files[sh]
            data: dict[str, torch.Tensor] = {}
            for kind, x in moves[sh]:
                if kind == "copy":
                    data[x] = f.get_tensor(x)
                elif kind == "stack":
                    members = [[ck.get(b) for b in parts] for parts in stacks_out[x]]
                    for fld, t in build_stack_v4(members).items():
                        data[f"{x}{mark}{fld}"] = t
                else:
                    pre = x.rpartition(".")[0]
                    parts = ck.parts(x)
                    for e, ts in enumerate(ck.members(x)):
                        for pname, t in zip(parts, ts):
                            base = f"{pre}.{e}.{pname}"
                            data.update(to_tensors_v4(t, base))
            tmp = out / (sh + ".tmp")
            save_file(data, str(tmp), metadata={"format": "pt"})
            os.replace(tmp, out / sh)
            for k, v in data.items():
                new_map[k] = sh
                total += v.numel() * v.element_size()
            log(f"restack: wrote {sh} ({len(data)} tensors)")
            del data

    src_idx = src / "model.safetensors.index.json"
    meta = (
        json.loads(src_idx.read_text()).get("metadata", {}) if src_idx.exists() else {}
    )
    meta = dict(meta) | {"total_size": total}
    if len(shards) > 1 or src_idx.exists():
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": meta, "weight_map": new_map}, indent=2) + "\n"
        )
    groups_used = sorted(
        {s.rpartition(".")[2] for s in (stacks_out if layout == "stacked" else [])}
    )
    cfg = json.loads((src / "config.json").read_text())
    qc = cfg.get("quantization_config", {})
    qc.pop("moe_stacks", None)
    qc["moe_layout"] = layout
    if groups_used:
        qc["moe_stacks"] = {g: list(GROUPS[g]) for g in groups_used}
    cfg["quantization_config"] = qc
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    rep = src / "hi2v4_report.json"
    if rep.exists():
        r = json.loads(rep.read_text())
        r.setdefault("summary", {})["moe_layout"] = layout
        r["summary"]["moe_stacks"] = len(stacks_out)
        (out / "hi2v4_report.json").write_text(json.dumps(r, indent=2) + "\n")

    skip = {
        "config.json",
        "model.safetensors.index.json",
        "hi2v4_report.json",
        *shards,
    }
    for entry in src.iterdir():
        if (
            entry.name in skip
            or entry.name.startswith(".")
            or entry.name.endswith(".tmp")
        ):
            continue
        dest = out / entry.name
        if dest.is_symlink() or dest.exists():
            if not overwrite:
                continue
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        if entry.is_symlink():
            os.symlink(os.readlink(entry), dest)
        elif entry.is_dir():
            shutil.copytree(entry, dest, symlinks=True)
        else:
            shutil.copy2(entry, dest)

    return {
        "layout": layout,
        "stacks": len(stacks_out),
        "before": checkpoint_stats(src),
        "after": checkpoint_stats(out),
    }


__all__ = [
    "GROUPS",
    "LAYOUTS",
    "PART_GROUP",
    "SEED_COL",
    "STACK_MARK_V4",
    "checkpoint_stats",
    "header_bytes",
    "restack",
    "split_stack_v4",
]
