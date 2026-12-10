# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""``hi2 size``: where the bytes of an HI2 v4.x checkpoint go."""

import re
from collections import defaultdict
from pathlib import Path

DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U64": 8,
    "U32": 4,
    "U16": 2,
    "U8": 1,
    "BOOL": 1,
}

FIELD_GROUP = {
    "codes": "codes",
    "row_i8": "codes",
    "row_codes": "codes",
    "row_scale": "row constants",
    "blk_scale": "row constants",
    "cb2": "row constants",
    "cb3": "row constants",
    "cb4": "row constants",
    "cb2_i8": "row constants",
    "cb3_i8": "row constants",
    "cb4_i8": "row constants",
    "cb3_a": "row constants",
    "cb3_b": "row constants",
    "col_scale": "smoothing vector",
    "code_off": "row index",
    "row_nbits": "row index",
    "block_off": "row index",
    "block_nbits": "row index",
    "tile_off": "row index",
    "tile_code_id": "row index",
    "part_off": "row index",
}
GROUPS = ("codes", "row constants", "smoothing vector", "row index")

_HI2 = re.compile(r"^(?P<base>.+)\.hi2v(?P<ver>[456])_(?P<field>[a-z0-9_]+)$")
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def _tensor_info(d: Path) -> dict[str, tuple[tuple[int, ...], int, Path]]:
    """Tensor name -> (shape, bytes, shard file), from the headers only."""
    from safetensors import safe_open

    from .checkpoint import weight_map

    out = {}
    for shard in sorted(set(weight_map(d).values())):
        with safe_open(d / shard, "pt") as f:
            for name in f.keys():  # noqa: SIM118
                sl = f.get_slice(name)
                shape = tuple(sl.get_shape())
                n = 1
                for s in shape:
                    n *= s
                out[name] = (shape, n * DTYPE_BYTES[sl.get_dtype()], d / shard)
    return out


def kind(base: str) -> str:
    """A tensor family name: the layer index and the expert index dropped."""
    s = re.sub(r"^.*?\.layers\.\d+\.", "", base)
    return re.sub(r"\.experts\.\d+\.", ".experts.*.", s)


def layer(base: str) -> str:
    m = _LAYER.search(base)
    return m.group(1) if m else "other"


def dense_kind(name: str) -> str:
    low = name.lower()
    for key, label in (
        ("embed", "embeddings"),
        ("lm_head", "lm_head"),
        ("norm", "norms"),
    ):
        if key in low:
            return label
    return "other dense (routers, convolutions, biases)"


def _precision_weights(path: Path, name: str, k: int) -> dict[int, int]:
    """Weights per row precision of one HI2 base (reads its ``row_nbits`` array)."""
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        nb = f.get_tensor(name)
    return {int(b): int((nb == b).sum()) * k for b in nb.unique().tolist()}


def _precision_weights_v5(
    nbits_path: Path, nbits_name: str, rows: int, k: int
) -> dict[int, int]:
    """Weights per block precision of an HI2 v5.0 base (reads ``block_nbits``)."""
    import torch
    from safetensors import safe_open

    with safe_open(nbits_path, "pt") as f:
        bn = f.get_tensor(nbits_name).to(torch.int64).tolist()
    counts: dict[int, int] = {}
    for g, b in enumerate(bn):
        br = min(64, rows - g * 64)
        counts[int(b)] = counts.get(int(b), 0) + br * k
    return counts


def _precision_weights_v6(cid_path: Path, cid_name: str) -> dict[int, int]:
    """Weights per rounded bit precision of an HI2 v6.0 base (reads ``tile_code_id``)."""
    import torch
    from safetensors import safe_open

    from .format_v6 import code_spec_v6

    with safe_open(cid_path, "pt") as f:
        cids = f.get_tensor(cid_name).to(torch.int64)
    counts: dict[int, int] = {}
    for cid in cids.unique().tolist():
        nb = int(round(code_spec_v6(int(cid)).bpw))
        counts[nb] = counts.get(nb, 0) + int((cids == cid).sum()) * 256
    return counts


def _v4_k(code_off_at: tuple[Path, str], nbits_at: tuple[Path, str]) -> int:
    from safetensors import safe_open

    with safe_open(code_off_at[0], "pt") as f:
        co = f.get_slice(code_off_at[1])[0:2]
    with safe_open(nbits_at[0], "pt") as f:
        nb0 = int(f.get_slice(nbits_at[1])[0:1].item())
    return (int(co[1].item() - co[0].item()) * 32) // nb0


def _v5_k(block_off_at: tuple[Path, str], nbits_at: tuple[Path, str], rows: int) -> int:
    from safetensors import safe_open

    with safe_open(block_off_at[0], "pt") as f:
        bo = f.get_slice(block_off_at[1])[0:2]
    with safe_open(nbits_at[0], "pt") as f:
        nb0 = int(f.get_slice(nbits_at[1])[0:1].item())
    br0 = min(64, rows)
    return (int(bo[1].item() - bo[0].item()) // br0) * 32 // nb0


def size_report(ckpt: Path, src: Path | None = None, by: str = "kind") -> dict:
    """Byte accounting of the checkpoint ``ckpt``; with ``src``, compression ratio."""
    info = _tensor_info(ckpt)
    bases: dict[str, dict] = {}
    dense: dict[str, int] = defaultdict(int)
    for name, (shape, nbytes, path) in info.items():
        m = _HI2.match(name)
        if not m:
            dense[dense_kind(name)] += nbytes
            continue
        b = bases.setdefault(
            m["base"],
            {
                "ver": m["ver"],
                "bytes": defaultdict(int),
                "rows": 0,
                "k": 0,
                "prec": {},
                "stacked": False,
                "row_table": None,
            },
        )
        field = m["field"]
        b["bytes"][FIELD_GROUP.get(field, "row index")] += nbytes
        if field == "row_nbits":
            b["rows"] = shape[0]
            b["nbits_at"] = (path, name)
        elif field == "block_nbits":
            b["block_nbits_at"] = (path, name)
        elif field == "tile_code_id":
            b["tile_code_id_at"] = (path, name)
            b["n_tiles"] = shape[0]
        elif field == "row_scale":
            b["rows"] = shape[0]
        elif field == "row_i8":
            b["rows"] = shape[0]
            b["k"] = shape[1]
            b["row_table"] = "int8row"
        elif field == "row_codes":
            b["row_table"] = "packedrow"
            b["row_codes_len"] = shape[0]
        elif field == "code_off":
            b["code_off_at"] = (path, name)
        elif field == "block_off":
            b["block_off_at"] = (path, name)
        elif field == "col_scale" and b["k"] == 0:
            b["k"] = shape[-1]
        elif field == "part_off":
            b["stacked"] = True
    for b in bases.values():
        if b["row_table"] == "int8row":
            b["prec"] = {8: b["rows"] * b["k"]}
        elif b["row_table"] == "packedrow":
            nb_path, nb_name = b["nbits_at"]
            from safetensors import safe_open

            with safe_open(nb_path, "pt") as f:
                rnb = f.get_tensor(nb_name)
            nb0 = int(rnb[0].item())
            if b["k"] == 0 and b.get("row_codes_len", 0) and b["rows"]:
                b["k"] = ((b["row_codes_len"] // b["rows"]) * 32) // nb0
            b["prec"] = _precision_weights(nb_path, nb_name, b["k"])
        elif b["ver"] == "6":
            n_tiles = b.get("n_tiles", 0)
            if b["k"] == 0 and b["rows"] and n_tiles:
                b["k"] = (n_tiles // (b["rows"] // 16)) * 16
            b["prec"] = _precision_weights_v6(*b["tile_code_id_at"])
            b["weights"] = n_tiles * 256
            continue
        elif b["ver"] == "5":
            if b["k"] == 0 and "block_off_at" in b:
                b["k"] = _v5_k(b["block_off_at"], b["block_nbits_at"], b["rows"])
            b["prec"] = _precision_weights_v5(
                b["block_nbits_at"][0], b["block_nbits_at"][1], b["rows"], b["k"]
            )
        else:
            if b["k"] == 0 and "code_off_at" in b:
                b["k"] = _v4_k(b["code_off_at"], b["nbits_at"])
            b["prec"] = _precision_weights(*b["nbits_at"], b["k"])
        b["weights"] = b["rows"] * b["k"]

    key = {"kind": kind, "layer": layer, "tensor": lambda base: base}[by]
    rows: dict[str, dict] = {}
    totals: dict[str, int] = defaultdict(int)
    prec: dict[int, int] = defaultdict(int)
    for base, b in bases.items():
        r = rows.setdefault(key(base), {"bases": 0, "weights": 0, "bytes": 0})
        r["bases"] += 1
        r["weights"] += b["weights"]
        r["bytes"] += sum(b["bytes"].values())
        for g, n in b["bytes"].items():
            totals[g] += n
        for nb, w in b["prec"].items():
            prec[nb] += w
    weights = sum(b["weights"] for b in bases.values())
    linear_bytes = sum(totals.values())
    for r in rows.values():
        r["bpw"] = 8 * r["bytes"] / r["weights"] if r["weights"] else 0.0

    files = {p for _, _, p in info.values()}
    is_moe = any(".experts." in base for base in bases)
    layout = (
        "stacked"
        if any(b["stacked"] for b in bases.values())
        else "per-expert"
        if is_moe
        else "dense"
    )
    out = {
        "path": str(ckpt),
        "layout": layout,
        "shards": len(files),
        "file_bytes": sum(p.stat().st_size for p in files),
        "linears": {
            "bases": len(bases),
            "weights": weights,
            "bytes": linear_bytes,
            "bpw": 8 * linear_bytes / weights if weights else 0.0,
            "by_field": {g: totals.get(g, 0) for g in GROUPS},
            "bpw_by_field": {
                g: 8 * totals.get(g, 0) / weights if weights else 0.0 for g in GROUPS
            },
            "precision_share": {
                f"INT{nb}": w / weights for nb, w in sorted(prec.items())
            },
        },
        "dense": dict(sorted(dense.items(), key=lambda kv: -kv[1])),
        "dense_bytes": sum(dense.values()),
        "tensor_bytes": linear_bytes + sum(dense.values()),
        "by": by,
        "rows": dict(sorted(rows.items(), key=lambda kv: -kv[1]["bytes"])),
    }
    if src is not None:
        sinfo = _tensor_info(src)
        sbytes = sum(n for _, n, _ in sinfo.values())
        out["source"] = {
            "path": str(src),
            "tensor_bytes": sbytes,
            "ratio": sbytes / out["tensor_bytes"] if out["tensor_bytes"] else 0.0,
        }
    return out


def _mib(n: float) -> str:
    return f"{n / 2**20:,.1f}"


def format_report(rep: dict, top: int = 20) -> str:
    """The report as aligned text."""
    lin = rep["linears"]
    lines = [
        f"{rep['path']}  ({rep['layout']} layout, {rep['shards']} shard(s), "
        f"{_mib(rep['file_bytes'])} MiB on disk)",
        "",
        f"Quantized linears: {lin['bases']} tensor(s), {lin['weights'] / 1e6:,.1f} M "
        f"weights, {_mib(lin['bytes'])} MiB, {lin['bpw']:.3f} bpw",
    ]
    for g in GROUPS:
        if lin["by_field"][g]:
            lines.append(
                f"  {g:<18}{_mib(lin['by_field'][g]):>12} MiB{lin['bpw_by_field'][g]:>9.3f} bpw"
            )
    share = ", ".join(f"{k} {v:.1%}" for k, v in lin["precision_share"].items())
    lines += [f"  weights by precision: {share}", ""]
    lines.append(f"Dense tensors kept: {_mib(rep['dense_bytes'])} MiB")
    for k, v in rep["dense"].items():
        lines.append(f"  {k:<46}{_mib(v):>12} MiB")
    lines += ["", f"Tensor bytes in total: {_mib(rep['tensor_bytes'])} MiB"]
    if "source" in rep:
        s = rep["source"]
        lines.append(
            f"Source tensors: {_mib(s['tensor_bytes'])} MiB, "
            f"compression {s['ratio']:.2f}x"
        )
    lines += ["", f"By {rep['by']} (largest first):"]
    lines.append(f"  {'name':<44}{'tensors':>8}{'M weights':>11}{'MiB':>10}{'bpw':>8}")
    for i, (name, r) in enumerate(rep["rows"].items()):
        if i == top:
            lines.append(f"  ... {len(rep['rows']) - top} more (use --top)")
            break
        lines.append(
            f"  {name:<44}{r['bases']:>8}{r['weights'] / 1e6:>11.2f}"
            f"{_mib(r['bytes']):>10}{r['bpw']:>8.3f}"
        )
    return "\n".join(lines)
