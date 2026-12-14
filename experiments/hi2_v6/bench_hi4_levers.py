#!/usr/bin/env python3
"""Hi4 lever benchmark on LFM3-1.7B real activations.

Compares act-order GPTQ, g16 scales, A8 row/column escapes and activation QAD
by held-out output relative error (weight-only and full runtime simulation
with int4 activations + column-escape fp16 correction).
"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hi2.hi4 import (
    dequantize_activations_hi4,
    dequantize_hi4,
    quantize_activations_hi4,
    quantize_matrix_hi4,
    to_tensors_hi4,
)
from hi2.transform import rot_1d, unrot_1d

MAX_TOKENS = 512
CHUNK = 128
LAYERS = [
    (12, "self_attn.q_proj"),
    (12, "self_attn.o_proj"),
    (22, "feed_forward.w2"),
    (22, "feed_forward.w1"),
]
CONFIGS = [
    dict(name="base_g32", group=32, act_order=False, esc_r=0.0, esc_c=0.0),
    dict(name="ao_g32", group=32, act_order=True, esc_r=0.0, esc_c=0.0),
    dict(name="ao_g16", group=16, act_order=True, esc_r=0.0, esc_c=0.0),
    dict(name="ao_g32_esc2", group=32, act_order=True, esc_r=0.02, esc_c=0.01),
    dict(name="ao_g16_esc2", group=16, act_order=True, esc_r=0.02, esc_c=0.01),
]


def rel_err(y: torch.Tensor, yq: torch.Tensor) -> float:
    return float((y - yq).norm() / y.norm())


def sqnr(w: torch.Tensor, q: torch.Tensor) -> float:
    d = (w - q).square().sum()
    return float(10.0 * torch.log10(w.square().sum() / d.clamp_min(1e-30)))


def tensor_bpw(t, r: int, k: int) -> float:
    b = sum(
        int(v.numel()) * int(v.element_size()) for v in to_tensors_hi4(t, "x").values()
    )
    return 8.0 * b / (r * k)


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    snap = glob.glob(
        "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*"
    )[0]
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    text = Path("/home/chenco_adm/w4a8_runs/hadamard-int2/calib_qad.txt").read_text(
        encoding="utf-8", errors="ignore"
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    print(f"tokens available: {ids.numel()} dev={dev}", flush=True)
    t0 = time.time()
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    # transformers 5.15 canonicalizes the remote code's "conv" layer type to
    # "linear_attention"; the LFM3-1.7B remote modeling expects "conv".
    if hasattr(cfg, "layer_types"):
        cfg.layer_types = [
            "conv" if t == "linear_attention" else t for t in cfg.layer_types
        ]
    try:
        model = AutoModelForCausalLM.from_pretrained(
            snap,
            config=cfg,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            snap,
            config=cfg,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    model = model.to(dev).eval()
    print(f"model loaded {time.time() - t0:.1f}s", flush=True)

    mods = dict(model.named_modules())
    targets = {}
    for layer, suffix in LAYERS:
        name = f"model.layers.{layer}.{suffix}"
        targets[name] = mods[name]
    store: dict[str, list[torch.Tensor]] = {n: [] for n in targets}

    def mk_hook(name: str):
        def hook(_mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            store[name].append(x.to(dev))

        return hook

    for n, m in targets.items():
        m.register_forward_pre_hook(mk_hook(n))

    got = 0
    with torch.no_grad():
        for off in range(0, ids.numel(), CHUNK):
            if got >= MAX_TOKENS:
                break
            chunk = ids[off : off + CHUNK].unsqueeze(0).to(dev)
            model(chunk)
            got += chunk.numel()
    print(f"ran {got} tokens in {time.time() - t0:.1f}s", flush=True)

    rows = []
    for name, mod in targets.items():
        w = mod.weight.detach().float()
        x = torch.cat(store[name], 0)[:MAX_TOKENS, : w.shape[1]]
        n_cal = int(x.shape[0] * 0.75)
        x_cal, x_held = x[:n_cal], x[n_cal:]
        x_cal_rot = rot_1d(x_cal, tile=128)
        x_held_rot = rot_1d(x_held, tile=128)
        w_rot = rot_1d(w, tile=128)
        h_rot = (x_cal_rot.double().T @ x_cal_rot.double()) / x_cal_rot.shape[0]
        y_ref = x_held @ w.T
        r, k = w.shape
        print(f"\n{name} W=({r},{k}) held={x_held.shape[0]}", flush=True)

        act_err_base = None
        for cfg in CONFIGS:
            t_start = time.time()
            t = quantize_matrix_hi4(
                w,
                h_rot,
                group=cfg["group"],
                gptq=True,
                lwc=True,
                qad=True,
                act_order=cfg["act_order"],
                escape_rows=int(round(cfg["esc_r"] * r)),
                escape_cols=int(round(cfg["esc_c"] * k)),
            )
            wq_rot = dequantize_hi4(t).to(dev)
            sq = sqnr(w, unrot_1d(wq_rot, tile=128))
            rel_w = rel_err(y_ref, x_held_rot @ wq_rot.T)
            bpw = tensor_bpw(t, r, k)
            # full simulation with int4 activations, QAD off and on
            full = {}
            for qad in (False, True):
                xq, sa, zp = quantize_activations_hi4(
                    x_held_rot, group=cfg["group"], qad=qad
                )
                xdq = dequantize_activations_hi4(xq, sa, zp, group=cfg["group"])
                w_i4 = dequantize_hi4(t, include_col_escapes=False).to(dev)
                y_sim = xdq @ w_i4.T
                if t.esc_cols is not None and t.esc_cols.numel():
                    cols = t.esc_cols.long().to(dev)
                    cw = (
                        t.esc_col_weight8.float() * t.esc_col_scale.float().unsqueeze(0)
                    ).to(dev)
                    y_sim = y_sim + x_held_rot[:, cols] @ cw.T
                full[qad] = rel_err(y_ref, y_sim)
                if not qad and act_err_base is None:
                    act_err_base = rel_err(y_ref, xdq @ w_rot.T)
            row = dict(
                layer=name,
                config=cfg["name"],
                group=cfg["group"],
                act_order=cfg["act_order"],
                esc_r=cfg["esc_r"],
                esc_c=cfg["esc_c"],
                bpw=round(bpw, 4),
                sqnr=round(sq, 3),
                rel_w=round(rel_w, 5),
                rel_full_noqad=round(full[False], 5),
                rel_full_qad=round(full[True], 5),
                n_esc_rows=int(t.esc_rows.numel()) if t.esc_rows is not None else 0,
                n_esc_cols=int(t.esc_cols.numel()) if t.esc_cols is not None else 0,
                elapsed_s=round(time.time() - t_start, 1),
            )
            rows.append(row)
            print(
                f"  {cfg['name']:14s} bpw={bpw:.4f} sqnr={sq:6.2f} "
                f"rel_w={rel_w:.4f} full={full[False]:.4f}->{full[True]:.4f} "
                f"({row['elapsed_s']}s)",
                flush=True,
            )
        print(f"  act-only rel_err={act_err_base:.4f}", flush=True)
        del store[name]
    out = Path("/home/chenco_adm/w4a8_runs/hi4-levers/lever_results.json")
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
