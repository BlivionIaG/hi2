"""HI4 TCQ vs scalar int4 SQNR on real LFM3 matrices.

Usage: ``PYTHONPATH=hi2-v6 python experiments/hi2_v6/bench_hi4_tcq.py``
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from hi2.hi4 import HI4_GROUP, HI4_ROT, quantize_matrix_hi4, unpack_int4
from hi2.hi4_tcq import tcq_decode, tcq_encode
from hi2.transform import rot_1d

SRC = Path(
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--LiquidAI--LFM3-Omni-2B/snapshots/"
    "8a1db8d1217a2d50931d2b2e65038c9b362e2a83/model.safetensors"
)
NAMES = [
    "model.language_model.layers.0.conv.in_proj.weight",
    "model.language_model.layers.0.conv.out_proj.weight",
    "model.language_model.layers.0.feed_forward.w1.weight",
    "model.language_model.layers.0.feed_forward.w3.weight",
    "model.language_model.layers.12.feed_forward.w1.weight",
]


def sqnr_db(ref: torch.Tensor, rec: torch.Tensor) -> float:
    num = float((ref * ref).sum().item())
    den = float(((ref - rec) ** 2).sum().item())
    return 10.0 * math.log10(num / max(den, 1e-30))


def main() -> int:
    dev = torch.device("cuda:0")
    with safe_open(str(SRC), "pt") as f:
        avail = set(f.keys())
        names = [n for n in NAMES if n in avail]
        print("matrices:", len(names), flush=True)
        for name in names:
            w = f.get_tensor(name).to(dev, torch.float32)
            r, k = w.shape
            # scalar Hi4 scales (RTN, no Hessian): row std + per-32 clip/QAD
            h = quantize_matrix_hi4(
                w, None, group=HI4_GROUP, gptq=False, lwc=True, qad=True
            )
            s1 = h.row_scale.to(dev, torch.float32)
            gs = h.group_scale.to(dev, torch.float32)  # [R, K/32]
            gs_exp = gs.repeat_interleave(HI4_GROUP, dim=1)
            u = rot_1d(w / s1.unsqueeze(1), tile=HI4_ROT).to(torch.float32)
            q_s = unpack_int4(h.weight.to(dev), k).to(torch.float32)
            d_s = sqnr_db(u, q_s * gs_exp)
            x = u / gs_exp.clamp_min(1e-30)
            q_3 = ((x / 2.0).round().clamp(-4, 3) * 2.0).to(torch.float32)
            d_3 = sqnr_db(u, q_3 * gs_exp)
            line = [
                f"{name.split('language_model.')[-1]:28s}",
                f"scalar4 {d_s:6.2f}",
                f"scalar3 {d_3:6.2f}",
            ]
            # verify the 3-bit stream roundtrip on a slice
            q_chk, b_chk, k_chk = tcq_encode(
                x[:64], n_states=16, chunk=64, return_stream=True
            )
            q_dec = tcq_decode(b_chk, k_chk, n_states=16)
            assert bool((q_chk == q_dec).all()), "TCQ stream roundtrip mismatch"
            for ns in (4, 8, 16, 32, 64):
                q_t = tcq_encode(x, n_states=ns, chunk=512).to(torch.float32)
                d_t = sqnr_db(u, q_t * gs_exp)
                line.append(
                    f"S{ns:2d} {d_t:5.2f} (s3 {d_t - d_3:+.2f}, s4 {d_t - d_s:+.2f})"
                )
            print(" | ".join(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
