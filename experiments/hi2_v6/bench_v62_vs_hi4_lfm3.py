#!/usr/bin/env python3
"""v6.2 trellis vs Hi4 int4 on LFM3-1.7B, same rows, same held-out activations.

For four linear layers: sample 32 output rows, capture the real input
activations (384 calibration tokens / 128 held-out tokens), then compare
  Hi4 RTN (int4 g32, max clip)
  Hi4 GPTQ+LWC (int4 g32, real Hessian, per-group output-aware clip)
  v6.2 trellis 4.25 bpw (`u24_tri_f2_k4p25_d2`)
by weight SQNR and by held-out output relative error on the sampled rows.
"""

import glob
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
torch.manual_seed(0)

MAX_TOKENS = 512
CHUNK = 128
ROWS = 32
G = 32
LAYERS = [
    (12, "self_attn.q_proj"),
    (12, "self_attn.o_proj"),
    (22, "feed_forward.w2"),
    (22, "feed_forward.w1"),
]


def sqnr(w: torch.Tensor, q: torch.Tensor) -> float:
    wf, qf = w.reshape(-1), q.reshape(-1)
    return float(10 * math.log10(float(wf.var()) / float(((wf - qf) ** 2).mean())))


def rel_err(x: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> float:
    y = x @ w.T
    return float((y - x @ q.T).norm() / y.norm())


def quant_groups(u: torch.Tensor, c: float):
    m, n = u.shape
    b = u.reshape(m, n // G, G)
    s = b.abs().amax(2, keepdim=True) / c
    return ((b / s).round().clamp(-8, 7) * s).reshape(m, n)


def gptq_lwc(w: torch.Tensor, x: torch.Tensor, cs=(6.5, 7.0, 7.5, 8.0)) -> torch.Tensor:
    m, k = w.shape
    h = x.T @ x / x.shape[0]
    h = h + 0.01 * torch.diag(h).mean() * torch.eye(k)
    hinv = torch.linalg.inv(h)
    diag = torch.diag(hinv)
    wq = torch.empty_like(w)
    corr = torch.zeros_like(w)
    for b0 in range(0, k, 128):
        b1 = min(b0 + 128, k)
        u = w[:, b0:b1] + corr[:, b0:b1]
        q = torch.empty_like(u)
        for g0 in range(0, b1 - b0, G):
            g1 = min(g0 + G, b1 - b0)
            ug = u[:, g0:g1]
            xg = x[:, b0 + g0 : b0 + g1]
            best = None
            for c in cs:
                s = ug.abs().amax(1, keepdim=True) / c
                qc = (ug / s).round().clamp(-8, 7) * s
                e = float((xg @ (ug - qc).T).norm())
                if best is None or e < best[0]:
                    best = (e, qc)
            q[:, g0:g1] = best[1]
        wq[:, b0:b1] = q
        if b1 < k:
            e = (u - q) / diag[b0:b1].unsqueeze(0)
            corr[:, b1:] -= e @ hinv[b0:b1, b1:]
    return wq


def main() -> None:
    from hi2.encode_v6 import encode_matrix_v6, prepare_hessian_bundle_v6
    from hi2.format_v6 import dequantize_v6
    from hi2.transform import SEED_COL, rot_1d

    snap = glob.glob(
        "/Users/kletorch/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*"
    )[0]
    tok = AutoTokenizer.from_pretrained(snap)
    text = ""
    from pathlib import Path

    for name in ("README.md", "docs/format-spec-v5.md", "docs/format-spec-v6.md"):
        fp = Path(name)
        if fp.exists():
            text += fp.read_text(encoding="utf-8", errors="ignore") + "\n"
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]

    model = AutoModelForCausalLM.from_pretrained(
        snap, dtype=torch.float32, low_cpu_mem_usage=True
    )
    model.eval()
    mods = dict(model.named_modules())
    targets = {}
    for layer, suffix in LAYERS:
        name = f"model.layers.{layer}.{suffix}"
        if name in mods:
            targets[name] = mods[name]
    store = {n: [] for n in targets}

    def mk_hook(name: str):
        def hook(_mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            store[name].append(x)

        return hook

    for n, m in targets.items():
        m.register_forward_pre_hook(mk_hook(n))
    got = 0
    with torch.no_grad():
        for off in range(0, ids.numel(), CHUNK):
            if got >= MAX_TOKENS:
                break
            chunk = ids[off : off + CHUNK].unsqueeze(0)
            model(chunk)
            got += chunk.numel()

    print(f"layers={len(targets)} tokens={got}")
    for name, mod in targets.items():
        w = mod.weight.detach().float()
        n_out = w.shape[0]
        idx = torch.linspace(0, n_out - 1, ROWS).long()
        w = w[idx]
        x = torch.cat(store[name], 0)[:MAX_TOKENS, : w.shape[1]]
        n_cal = int(x.shape[0] * 0.75)
        xc, xh = x[:n_cal], x[n_cal:]
        print(f"\n{name} rows={ROWS} calib={n_cal} held={xh.shape[0]}")
        rtn = quant_groups(w, 7.0)
        gpt = gptq_lwc(w, xc)
        tri = dequantize_v6(
            encode_matrix_v6(w, None, code_name="u24_tri_f2_k4p25_d2", rot_in=128)
        ).float()
        xr = rot_1d(xc, col_seed=SEED_COL, col_off=0, tile=128)
        h_rot = xr.T @ xr / xr.shape[0]
        bundle = prepare_hessian_bundle_v6(h_rot)
        tri_h = dequantize_v6(
            encode_matrix_v6(
                w,
                h_rot,
                code_name="u24_tri_f2_k4p25_d2",
                rot_in=128,
                prepared_hess=bundle,
            )
        ).float()
        for tag, q in (
            ("Hi4 RTN", rtn),
            ("Hi4 GPTQ+LWC", gpt),
            ("v6.2 4.25", tri),
            ("v6.2 4.25 +H", tri_h),
        ):
            print(
                f"  {tag:<13s} sqnr={sqnr(w, q):6.2f} dB  rel_err(held)={rel_err(xh, w, q):.4f}"
            )


if __name__ == "__main__":
    main()
