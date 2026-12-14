"""Rewrite an HI2 v6.2 checkpoint from the full layout to the slim layout.

The slim container drops the per-tile ``tile_off`` plane and stores one
``tile_code_id`` per 16-row strip (offsets are derived on load).  v6.2
readers accept both layouts; this tool converts existing checkpoints.

Usage::

    python tools/slimify_v62.py SRC DST
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

from hi2.format_v6 import (
    TENSOR_PREFIX_V6,
    from_tensors_v6,
    tensor_nbytes_v6,
    to_tensors_v6,
)


def _convert_shard(shard: Path) -> tuple[int, int]:
    d = load_file(str(shard))
    bases = sorted(
        {
            k.rsplit("." + TENSOR_PREFIX_V6 + "codes", 1)[0]
            for k in d
            if k.endswith(TENSOR_PREFIX_V6 + "codes")
        }
    )
    bits = 0
    weights = 0
    for base in bases:
        sub = {k: v for k, v in d.items() if k.startswith(base + ".")}
        t = from_tensors_v6(sub, base)
        new = to_tensors_v6(t, base, slim=True)
        for fld in (
            "codes",
            "tile_off",
            "tile_code_id",
            "row_scale",
            "stack",
            "cb3_a",
            "cb3_b",
            "blk_scale",
        ):
            d.pop(f"{base}.{TENSOR_PREFIX_V6}{fld}", None)
        d.update(new)
        bits += tensor_nbytes_v6(from_tensors_v6(new, base)) * 8
        weights += t.shape[0] * t.shape[1]
    shard.unlink()
    save_file(
        {k: v.contiguous() for k, v in d.items()}, str(shard), metadata={"format": "pt"}
    )
    return bits, weights


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.dst.exists():
        shutil.rmtree(a.dst)
    shutil.copytree(a.src, a.dst, copy_function=os.link)
    shards = sorted(a.dst.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no *.safetensors under {a.dst}")
    bits = 0
    weights = 0
    for shard in shards:
        b, w = _convert_shard(shard)
        bits += b
        weights += w
    print(
        f"{len(shards)} shard(s); avg wire bpw {bits / weights:.4f} over {weights} weights"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
