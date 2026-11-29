# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Quantize Inkling-2-Mini with locked HI2 v4.1 defaults and export stacked safetensors.

Credits & Attribution:
    The 128-wide randomized Walsh-Hadamard transform (``1D FWHT-128``,
    ``SEED_COL = 0x12345678``) and coarse-scale metadata elimination are inspired
    by Ash (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ,
    Apache-2.0). HI2 v4.1 pairs 1D FWHT-128 with Hessian-aware lazy-block
    GPTQ (``act_order=True``, ``refine_passes=2``), Gaussian Lloyd-Max codebooks,
    and MoE load-weighted global allocation across ``bits=(3, 4)``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from hi2.checkpoint import open_source, source_map
from hi2.encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq_batched,
    transform_sigma_v4,
)
from hi2.executor import Executor, activate
from hi2.export_v4 import default_bits_v4
from hi2.format_v4 import (
    QUANT_METHOD_V4,
    SPEC_VERSION_V4,
    TENSOR_PREFIX_V4,
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
)
from hi2.hessian import inverse_factor
from hi2.inkling_source import (
    HF_PREFIX,
    PROJECTIONS,
    STALE_FILES,
    InklingSource,
    carry_vision,
    expert_name,
)
from hi2.moe import expert_parts, expert_weights
from hi2.pinned import PinnedWindow
from hi2.runtime import atomic_json, atomic_torch_save
from hi2.transform import SEED_COL, rot_1d


def _fname(name: str) -> str:
    return name.replace("/", "_") + ".pt"


def _load_sigma_fast(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        return obj.float()
    if "full" in obj:
        return obj["full"].float()
    k = int(obj["k"])
    up = torch.ones(k, k, dtype=torch.bool).triu_()
    s = torch.zeros(k, k, dtype=torch.float32)
    s.masked_scatter_(up, obj["tri"].float())
    return torch.where(up, s, s.T)


def load_stats_index(stats_dir: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Read cached ``layers.json`` (sigma leader map + token counts) from ``stats_dir``."""
    layers_meta = json.loads((stats_dir / "layers.json").read_text())
    leader: dict[str, str] = layers_meta["leader"]
    counts: dict[str, int] = layers_meta.get("counts", {})
    if not counts:
        et_path = stats_dir / "expert_tokens.json"
        if et_path.exists():
            counts = json.loads(et_path.read_text()).get("counts", {})
    return leader, {k: int(v) for k, v in counts.items()}


def _layer_split(n_layers: int, n_devs: int) -> list[list[int]]:
    buckets: list[list[int]] = [[] for _ in range(max(1, n_devs))]
    for layer in range(n_layers):
        buckets[layer % len(buckets)].append(layer)
    return [b for b in buckets if b]


def _tabulate_layers(
    src: Path,
    stats_dir: Path,
    leader: dict[str, str],
    counts: dict[str, int],
    n_layers: int,
    n_experts: int,
    inter: int,
    bits: tuple[int, ...],
    codebook: str,
    ex: Executor,
    log=print,
) -> dict[str, TensorTableV4]:
    """Phase 1: compute per-row SSE tables for all routed experts using cached Sigmas."""
    t0 = time.time()
    tables_lock = threading.Lock()
    tables: dict[str, TensorTableV4] = {}
    sigma_dir = stats_dir / "sigma"
    bits_list = list(bits)

    def run_worker(dev: torch.device, layer_ids: list[int]) -> None:
        activate(dev)
        stager = PinnedWindow()
        with InklingSource(src, device=dev, stager=stager) as source:
            for layer in layer_ids:
                tl = time.time()
                gate_up, down = source.fused_layer(
                    layer, chunk=16, device=dev, dtype=torch.float32
                )
                local_tables: dict[str, TensorTableV4] = {}
                for e in range(n_experts):
                    g_name = expert_name(layer, e, "gate_proj")
                    u_name = expert_name(layer, e, "up_proj")
                    d_name = expert_name(layer, e, "down_proj")

                    sig_gu_cpu = _load_sigma_fast(sigma_dir / _fname(leader[g_name]))
                    sig_gu = stager.to_device(sig_gu_cpu, dev, dtype=torch.float32)
                    hs_gu = transform_sigma_v4(sig_gu)
                    d_gu = hs_gu.diagonal().clamp_min(0.0)
                    del sig_gu_cpu, sig_gu, hs_gu

                    w_rot_gu = rot_1d(gate_up[e])
                    sse_gu = torch.stack(
                        [
                            encode_rows_v4(w_rot_gu, d_gu, nb, codebook).sse
                            for nb in bits_list
                        ]
                    )
                    w_g, w_u = w_rot_gu[:inter], w_rot_gu[inter:]
                    local_tables[g_name] = TensorTableV4(
                        name=g_name,
                        shape=tuple(w_g.shape),
                        sse=sse_gu[:, :inter].cpu(),
                        candidates=bits_list,
                        energy=float((d_gu * (w_g * w_g)).sum().item()),
                        n_tokens=counts.get(g_name, 0),
                        codebook=codebook,
                        col_scale=None,
                    )
                    local_tables[u_name] = TensorTableV4(
                        name=u_name,
                        shape=tuple(w_u.shape),
                        sse=sse_gu[:, inter:].cpu(),
                        candidates=bits_list,
                        energy=float((d_gu * (w_u * w_u)).sum().item()),
                        n_tokens=counts.get(u_name, 0),
                        codebook=codebook,
                        col_scale=None,
                    )
                    del w_rot_gu, sse_gu, d_gu

                    sig_dn_cpu = _load_sigma_fast(sigma_dir / _fname(leader[d_name]))
                    sig_dn = stager.to_device(sig_dn_cpu, dev, dtype=torch.float32)
                    hs_dn = transform_sigma_v4(sig_dn)
                    d_dn = hs_dn.diagonal().clamp_min(0.0)
                    del sig_dn_cpu, sig_dn, hs_dn

                    w_rot_dn = rot_1d(down[e])
                    sse_dn = torch.stack(
                        [
                            encode_rows_v4(w_rot_dn, d_dn, nb, codebook).sse
                            for nb in bits_list
                        ]
                    ).cpu()
                    local_tables[d_name] = TensorTableV4(
                        name=d_name,
                        shape=tuple(w_rot_dn.shape),
                        sse=sse_dn,
                        candidates=bits_list,
                        energy=float((d_dn * (w_rot_dn * w_rot_dn)).sum().item()),
                        n_tokens=counts.get(d_name, 0),
                        codebook=codebook,
                        col_scale=None,
                    )
                    del w_rot_dn, d_dn

                del gate_up, down
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                with tables_lock:
                    tables.update(local_tables)
                    done_layers = len(tables) // (n_experts * 3)
                    log(
                        f"[phase1] layer {layer:02d} tabulated in {time.time() - tl:.1f}s "
                        f"({done_layers}/{n_layers}, dev={dev})"
                    )

    splits = _layer_split(n_layers, len(ex.devices))
    if len(splits) == 1:
        run_worker(ex.devices[0], splits[0])
    else:
        with ThreadPoolExecutor(len(splits)) as pool:
            futs = [
                pool.submit(run_worker, ex.devices[i], sp)
                for i, sp in enumerate(splits)
            ]
            for fut in futs:
                fut.result()
    log(f"[phase1] completed {len(tables)} expert tables in {time.time() - t0:.1f}s")
    return tables


def _split_assemble_pair(
    codes: torch.Tensor,
    row_scale: torch.Tensor,
    nb_row: torch.Tensor,
    k: int,
    codebook: str,
    stager: PinnedWindow,
) -> HI2V4Tensor:
    nb_cpu = nb_row.to(torch.int64).cpu()
    pieces = []
    for nb in sorted(set(nb_cpu.tolist())):
        rows = (nb_cpu == nb).nonzero().flatten()
        rows_d = rows.to(codes.device)
        pieces.append((rows, codes[rows_d], row_scale[rows_d]))
    return assemble_v4(
        pieces, row_nbits=nb_cpu.to(torch.uint8), k=k, codebook=codebook, stager=stager
    )


def _tensor_report_v4(
    table: TensorTableV4,
    picks: torch.Tensor,
    encoded_sse: torch.Tensor,
    t: HI2V4Tensor,
) -> dict:
    r = table.shape[0]
    nb = t.row_nbits.to(torch.int64)
    chosen_sse = float(table.sse[picks.cpu(), torch.arange(r)].sum().item())
    return {
        "shape": list(table.shape),
        "bpw": tensor_bpw_v4(t),
        "nbytes": tensor_nbytes_v4(t),
        "pred_rel_err": chosen_sse / max(table.energy, 1e-30),
        "gptq_rel_err": float(encoded_sse.sum().item()) / max(table.energy, 1e-30),
        "frac_by_bits": {
            str(b): float((nb == b).float().mean()) for b in sorted(set(nb.tolist()))
        },
        "n_tokens": table.n_tokens,
    }


def _prepare_hessians_batch(
    sig_names: list[str],
    sigma_dir: Path,
    leader: dict[str, str],
    stager: PinnedWindow,
    dev: torch.device,
    act_order: bool,
    refine_passes: int,
    damp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    d_list, u_list, perm_list, hs_list = [], [], [], []
    for name in sig_names:
        sig_cpu = _load_sigma_fast(sigma_dir / _fname(leader[name]))
        sig = stager.to_device(sig_cpu, dev, dtype=torch.float32)
        hs = transform_sigma_v4(sig)
        d = hs.diagonal().clone()
        perm = torch.argsort(d, descending=True) if act_order else None
        hs_perm = hs[perm][:, perm] if perm is not None else hs
        u = inverse_factor(hs_perm, damp)
        d_list.append(d)
        u_list.append(u)
        if perm is not None:
            perm_list.append(perm)
        if refine_passes > 0:
            hs_list.append(hs)
        elif hs_perm is not hs:
            del hs_perm
        del sig_cpu, sig
        if refine_passes <= 0:
            del hs
    return (
        torch.stack(d_list),
        torch.stack(u_list),
        torch.stack(perm_list) if perm_list else None,
        torch.stack(hs_list) if hs_list else None,
    )


def _encode_layers(
    src: Path,
    stats_dir: Path,
    workdir: Path,
    leader: dict[str, str],
    tables: dict[str, TensorTableV4],
    picks: dict[str, torch.Tensor],
    n_layers: int,
    n_experts: int,
    hidden: int,
    inter: int,
    codebook: str,
    act_order: bool,
    refine_passes: int,
    damp: float,
    ex: Executor,
    expert_batch: int = 64,
    log=print,
) -> dict[str, dict]:
    """Phase 3: batched ``[B, R, K]`` GPTQ across experts per layer and stack per layer."""
    layers_dir = workdir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    sigma_dir = stats_dir / "sigma"

    report: dict[str, dict] = {}
    todo: list[int] = []
    for layer in range(n_layers):
        lpath = layers_dir / f"layer_{layer:02d}.pt"
        if lpath.exists():
            obj = torch.load(lpath, map_location="cpu", weights_only=False)
            report.update(obj["report"])
            log(f"[phase3] reusing {lpath.name}")
        else:
            todo.append(layer)

    if not todo:
        return report

    t0 = time.time()
    progress_lock = threading.Lock()
    completed = [0]
    b_gu = max(1, min(n_experts, expert_batch))
    b_dn = max(1, min(n_experts, expert_batch * 2))

    def run_worker(dev: torch.device, layer_ids: list[int]) -> None:
        activate(dev)
        stager = PinnedWindow()
        with InklingSource(src, device=dev, stager=stager) as source:
            for layer in layer_ids:
                tl = time.time()
                gate_up, down = source.fused_layer(
                    layer, chunk=16, device=dev, dtype=torch.float32
                )
                gu_experts: list[list[HI2V4Tensor]] = [None] * n_experts  # type: ignore[list-item]
                dn_experts: list[list[HI2V4Tensor]] = [None] * n_experts  # type: ignore[list-item]
                layer_rep: dict[str, dict] = {}

                # Batched gate_proj + up_proj GPTQ across b_gu experts at a time
                for e0 in range(0, n_experts, b_gu):
                    e1 = min(e0 + b_gu, n_experts)
                    g_names = [
                        expert_name(layer, e, "gate_proj") for e in range(e0, e1)
                    ]
                    u_names = [expert_name(layer, e, "up_proj") for e in range(e0, e1)]
                    nb_gs = [
                        torch.tensor(
                            [tables[n].candidates[i] for i in picks[n].tolist()],
                            dtype=torch.uint8,
                        )
                        for n in g_names
                    ]
                    nb_us = [
                        torch.tensor(
                            [tables[n].candidates[i] for i in picks[n].tolist()],
                            dtype=torch.uint8,
                        )
                        for n in u_names
                    ]
                    nb_gu = torch.stack(
                        [torch.cat([g, u], dim=0) for g, u in zip(nb_gs, nb_us)]
                    )
                    d_b, u_b, perm_b, hs_b = _prepare_hessians_batch(
                        g_names,
                        sigma_dir,
                        leader,
                        stager,
                        dev,
                        act_order,
                        refine_passes,
                        damp,
                    )
                    w_rot_gu = rot_1d(gate_up[e0:e1])
                    enc_gu = encode_rows_v4_gptq_batched(
                        w_rot_gu,
                        d_b,
                        u_b,
                        nb_gu,
                        codebook=codebook,
                        ls_steps=2,
                        perm=perm_b,
                        refine_passes=refine_passes,
                        hs=hs_b,
                    )
                    for idx, e in enumerate(range(e0, e1)):
                        g_name, u_name = g_names[idx], u_names[idx]
                        gate_t = _split_assemble_pair(
                            enc_gu.codes[idx, :inter],
                            enc_gu.row_scale[idx, :inter],
                            nb_gs[idx],
                            hidden,
                            codebook,
                            stager,
                        )
                        up_t = _split_assemble_pair(
                            enc_gu.codes[idx, inter:],
                            enc_gu.row_scale[idx, inter:],
                            nb_us[idx],
                            hidden,
                            codebook,
                            stager,
                        )
                        layer_rep[g_name] = _tensor_report_v4(
                            tables[g_name],
                            picks[g_name],
                            enc_gu.sse[idx, :inter].cpu(),
                            gate_t,
                        )
                        layer_rep[u_name] = _tensor_report_v4(
                            tables[u_name],
                            picks[u_name],
                            enc_gu.sse[idx, inter:].cpu(),
                            up_t,
                        )
                        gu_experts[e] = [gate_t, up_t]
                    del d_b, u_b, perm_b, hs_b, w_rot_gu, enc_gu
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                del gate_up
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                # Batched down_proj GPTQ across b_dn experts at a time
                for e0 in range(0, n_experts, b_dn):
                    e1 = min(e0 + b_dn, n_experts)
                    d_names = [
                        expert_name(layer, e, "down_proj") for e in range(e0, e1)
                    ]
                    nb_ds = [
                        torch.tensor(
                            [tables[n].candidates[i] for i in picks[n].tolist()],
                            dtype=torch.uint8,
                        )
                        for n in d_names
                    ]
                    nb_dn = torch.stack(nb_ds)
                    d_b, u_b, perm_b, hs_b = _prepare_hessians_batch(
                        d_names,
                        sigma_dir,
                        leader,
                        stager,
                        dev,
                        act_order,
                        refine_passes,
                        damp,
                    )
                    w_rot_dn = rot_1d(down[e0:e1])
                    enc_dn = encode_rows_v4_gptq_batched(
                        w_rot_dn,
                        d_b,
                        u_b,
                        nb_dn,
                        codebook=codebook,
                        ls_steps=2,
                        perm=perm_b,
                        refine_passes=refine_passes,
                        hs=hs_b,
                    )
                    for idx, e in enumerate(range(e0, e1)):
                        d_name = d_names[idx]
                        down_t = _split_assemble_pair(
                            enc_dn.codes[idx],
                            enc_dn.row_scale[idx],
                            nb_ds[idx],
                            inter,
                            codebook,
                            stager,
                        )
                        layer_rep[d_name] = _tensor_report_v4(
                            tables[d_name], picks[d_name], enc_dn.sse[idx].cpu(), down_t
                        )
                        dn_experts[e] = [down_t]
                    del d_b, u_b, perm_b, hs_b, w_rot_dn, enc_dn
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                del down
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                gu_stack = build_stack_v4(gu_experts)
                dn_stack = build_stack_v4(dn_experts)
                lpath = layers_dir / f"layer_{layer:02d}.pt"
                atomic_torch_save(
                    {"gate_up": gu_stack, "down": dn_stack, "report": layer_rep}, lpath
                )

                with progress_lock:
                    report.update(layer_rep)
                    completed[0] += 1
                    done_n = completed[0]
                    elapsed = time.time() - t0
                    eta = (elapsed / done_n) * (len(todo) - done_n)
                    mean_bpw = sum(r["bpw"] for r in layer_rep.values()) / len(
                        layer_rep
                    )
                    mean_rel = sum(r["gptq_rel_err"] for r in layer_rep.values()) / len(
                        layer_rep
                    )
                    log(
                        f"[phase3] layer {layer:02d} done in {time.time() - tl:.1f}s "
                        f"({done_n}/{len(todo)}, dev={dev}) | bpw={mean_bpw:.4f} "
                        f"gptq_rel_err={mean_rel:.4f} | ETA {eta / 60:.1f}m"
                    )

    splits = _layer_split(len(todo), len(ex.devices))
    assigned = [
        [todo[idx] for idx in range(i, len(todo), len(splits))]
        for i in range(len(splits))
    ]
    if len(splits) == 1:
        run_worker(ex.devices[0], assigned[0])
    else:
        with ThreadPoolExecutor(len(splits)) as pool:
            futs = [
                pool.submit(run_worker, ex.devices[i], lst)
                for i, lst in enumerate(assigned)
            ]
            for fut in futs:
                fut.result()
    return report


def _summarize_report(report: dict[str, dict]) -> dict:
    params = sum(r["shape"][0] * r["shape"][1] for r in report.values())
    bpw = sum(r["bpw"] * r["shape"][0] * r["shape"][1] for r in report.values()) / max(
        params, 1
    )
    nbytes = sum(r["nbytes"] for r in report.values())
    rows = sum(r["shape"][0] for r in report.values())
    by_bits: dict[str, float] = {}
    for r in report.values():
        nr = r["shape"][0]
        for b, f in r["frac_by_bits"].items():
            by_bits[b] = by_bits.get(b, 0.0) + f * nr
    by_proj: dict[str, list[float]] = {}
    for name, r in report.items():
        proj = name.rsplit(".", 2)[-2]
        by_proj.setdefault(proj, []).append(r["bpw"])
    return {
        "tensors": len(report),
        "params": params,
        "avg_bpw": bpw,
        "quantized_bytes": nbytes,
        "frac_by_bits": {b: c / max(rows, 1) for b, c in sorted(by_bits.items())},
        "bpw_by_projection": {k: sum(v) / len(v) for k, v in sorted(by_proj.items())},
        "mean_pred_rel_err": sum(r["pred_rel_err"] for r in report.values())
        / max(len(report), 1),
        "mean_gptq_rel_err": sum(r["gptq_rel_err"] for r in report.values())
        / max(len(report), 1),
    }


def _export_stacked_checkpoint(
    src: Path,
    dst: Path,
    workdir: Path,
    n_layers: int,
    quant_meta: dict,
    report: dict[str, dict],
    clean_layers: bool = True,
    log=print,
) -> dict:
    """Phase 4: combine dense source tensors + stacked ``hi2v4_*`` layers into HF checkpoint."""
    t0 = time.time()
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
                out_tensors[name] = f.get_tensor(name).contiguous()
    log(f"[phase4] loaded {len(out_tensors)} dense non-expert tensors")

    layers_dir = workdir / "layers"
    for layer in range(n_layers):
        obj = torch.load(
            layers_dir / f"layer_{layer:02d}.pt", map_location="cpu", weights_only=False
        )
        for group in ("gate_up", "down"):
            base = f"{HF_PREFIX}.layers.{layer}.mlp.experts.{group}"
            for fld, val in obj[group].items():
                out_tensors[f"{base}.{TENSOR_PREFIX_V4}{fld}"] = val.contiguous()
    log(f"[phase4] packed {len(out_tensors)} total tensors into {main_shard}")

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

    # Verify the written shard opens cleanly and carries all indexed keys.
    with safe_open(str(shard_path), "pt") as f:
        keys = set(f.keys())
        if keys != set(new_map):
            raise RuntimeError(
                f"{shard_path}: key mismatch after save ({len(keys)} vs {len(new_map)})"
            )

    carry_vision(src, dst, new_map)
    atomic_json(
        dst / "model.safetensors.index.json", {"metadata": {}, "weight_map": new_map}
    )

    cfgj = json.loads((src / "config.json").read_text())
    cfgj["quantization_config"] = {
        "quant_method": QUANT_METHOD_V4,
        "format_version": "4.1",
        "version": "4.1",
        "spec_version": SPEC_VERSION_V4,
        **quant_meta,
        "moe_layout": "stacked",
        "moe_stacks": {"down": ["down_proj"], "gate_up": ["gate_proj", "up_proj"]},
    }
    atomic_json(dst / "config.json", cfgj)

    summary = _summarize_report(report)
    main_bytes = shard_path.stat().st_size
    vision_path = dst / "model-vision.safetensors"
    vision_bytes = vision_path.stat().st_size if vision_path.exists() else 0
    summary["main_shard_bytes"] = main_bytes
    summary["vision_shard_bytes"] = vision_bytes
    summary["total_safetensors_bytes"] = main_bytes + vision_bytes
    atomic_json(
        dst / "hi2v4_report.json",
        {"summary": summary, "config": quant_meta, "tensors": report},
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

    if clean_layers and layers_dir.exists():
        shutil.rmtree(layers_dir)
        log(f"[phase4] cleaned {layers_dir}")

    log(
        f"[phase4] exported {dst} in {time.time() - t0:.1f}s "
        f"(main={main_bytes / 2**30:.2f} GiB, vision={vision_bytes / 2**30:.2f} GiB, "
        f"expert_bpw={summary['avg_bpw']:.4f})"
    )
    return summary


def quantize_inkling_v41(
    src: Path,
    stats_dir: Path,
    dst: Path,
    workdir: Path,
    target_bpw: float = 3.5,
    bits: tuple[int, ...] | None = None,
    codebook: str = "gauss_lm",
    act_order: bool = True,
    refine_passes: int = 2,
    damp: float = 0.01,
    devices: list[str] | str = "cuda:0,cuda:1",
    limit_layers: int | None = None,
    expert_batch: int = 64,
    clean_layers: bool = True,
    log=print,
) -> dict:
    """Quantize Inkling-2-Mini experts with HI2 v4.1 defaults and cached Hessians."""
    t_all = time.time()
    src, stats_dir, dst, workdir = Path(src), Path(stats_dir), Path(dst), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if bits is None:
        bits = default_bits_v4(target_bpw)

    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    if limit_layers is not None:
        n_layers = min(n_layers, int(limit_layers))
    n_experts = int(tc["n_routed_experts"])
    hidden = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])

    leader, counts = load_stats_index(stats_dir)
    expected = [
        expert_name(L, e, proj)
        for L in range(n_layers)
        for e in range(n_experts)
        for proj in PROJECTIONS
    ]
    missing_sig = [
        n
        for n in expected
        if n not in leader or not (stats_dir / "sigma" / _fname(leader[n])).exists()
    ]
    if missing_sig:
        raise FileNotFoundError(
            f"Missing {len(missing_sig)} cached Sigmas, first: {missing_sig[0]}"
        )

    ex = Executor(devices)
    log(
        f"Inkling-2-Mini HI2 v4.1: src={src}, layers={n_layers}, experts={n_experts}, "
        f"target_bpw={target_bpw}, bits={bits}, codebook={codebook}, smooth=0.0, "
        f"act_order={act_order}, refine_passes={refine_passes}, damp={damp}, devices={[str(d) for d in ex.devices]}"
    )

    p1_path = workdir / "phase1_tables.pt"
    spec_key = {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "bits": list(bits),
        "codebook": codebook,
        "stats_dir": str(stats_dir),
    }
    tables: dict[str, TensorTableV4] | None = None
    if p1_path.exists():
        cached = torch.load(p1_path, map_location="cpu", weights_only=False)
        if cached.get("spec") == spec_key:
            tables = cached["tables"]
            log(f"[phase1] reused {p1_path} ({len(tables)} tables)")
    if tables is None:
        tables = _tabulate_layers(
            src,
            stats_dir,
            leader,
            counts,
            n_layers,
            n_experts,
            inter,
            bits,
            codebook,
            ex,
            log=log,
        )
        atomic_torch_save({"spec": spec_key, "tables": tables}, p1_path)

    weights = expert_weights(tables, share_floor=0.05, power=1.0)
    alloc = allocate_global_v4(list(tables.values()), target_bpw, sensitivity=weights)
    mix = ", ".join(
        f"INT{b}={100 * f:.1f}%" for b, f in sorted(alloc.frac_by_bits.items())
    )
    log(
        f"[phase2] allocated bpw={alloc.bpw:.4f} (lam={alloc.lam:.4g}, feasible={alloc.feasible}): {mix}"
    )

    report = _encode_layers(
        src,
        stats_dir,
        workdir,
        leader,
        tables,
        alloc.picks,
        n_layers,
        n_experts,
        hidden,
        inter,
        codebook,
        act_order,
        refine_passes,
        damp,
        ex,
        expert_batch=expert_batch,
        log=log,
    )

    quant_meta = {
        "target_bpw": target_bpw,
        "allocated_bpw": alloc.bpw,
        "bits": list(bits),
        "codebook": codebook,
        "smooth": 0.0,
        "act_order": act_order,
        "refine_passes": refine_passes,
        "damp": damp,
        "rotation": "1d_fwht_128",
        "col_seed": SEED_COL,
        "col_off": 0,
        "load_weighting": {"share_floor": 0.05, "power": 1.0},
        "alloc_frac_by_bits": {
            str(k): v for k, v in sorted(alloc.frac_by_bits.items())
        },
        "n_layers": n_layers,
    }
    summary = _export_stacked_checkpoint(
        src,
        dst,
        workdir,
        n_layers,
        quant_meta,
        report,
        clean_layers=clean_layers,
        log=log,
    )
    summary["elapsed_seconds"] = round(time.time() - t_all, 1)
    log(f"Inkling-2-Mini v4.1 complete in {summary['elapsed_seconds'] / 60:.1f} min")
    return {"summary": summary, "config": quant_meta}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--src", type=Path, default=Path("/home/chenco_adm/hfcache/inkling2-mini")
    )
    ap.add_argument(
        "--stats-dir",
        type=Path,
        default=Path(
            "/home/chenco_adm/w4a8_runs/inkling-hi2/stage8/cache/stats/1c05567dbd0073ffe31a3af7"
        ),
    )
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--bits", type=int, nargs="+", default=None)
    ap.add_argument("--codebook", default="gauss_lm")
    ap.add_argument("--act-order", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--refine-passes", type=int, default=2)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--limit-layers", type=int, default=None)
    ap.add_argument("--expert-batch", type=int, default=64)
    ap.add_argument(
        "--clean-layers", action=argparse.BooleanOptionalAction, default=True
    )
    args = ap.parse_args(argv)

    bits = tuple(args.bits) if args.bits else None
    quantize_inkling_v41(
        src=args.src,
        stats_dir=args.stats_dir,
        dst=args.dst,
        workdir=args.workdir,
        target_bpw=args.target_bpw,
        bits=bits,
        codebook=args.codebook,
        act_order=args.act_order,
        refine_passes=args.refine_passes,
        damp=args.damp,
        devices=args.devices,
        limit_layers=args.limit_layers,
        expert_batch=args.expert_batch,
        clean_layers=args.clean_layers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
