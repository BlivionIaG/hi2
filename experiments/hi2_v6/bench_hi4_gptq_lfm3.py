#!/usr/bin/env python3
"""Hi4 stage 2 on LFM3-1.7B: GPTQ + clip search vs RTN for int4 g32 weights.

Loads LiquidAI/LFM3-1.7B on CPU, captures the real input activations of four
linear layers from a short calibration text, then compares, per layer:
  RTN max-clip / RTN best-clip / GPTQ max-clip / GPTQ best-clip
by held-out output relative error and weight SQNR. H = X^T X from the real
activations (damped 1 %), block 128, groups 32, symmetric int4.
"""

import glob
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
torch.manual_seed(0)

MAX_TOKENS = 512
CHUNK = 128
LAYERS = [
    (12, "self_attn.q_proj"),
    (12, "self_attn.o_proj"),
    (22, "feed_forward.w2"),
    (22, "feed_forward.w1"),
]
CLIPS = (7.0, 8.0)
G = 32


def quant_groups(u: torch.Tensor, g: int, c: float):
    m, n = u.shape
    b = u.reshape(m, n // g, g)
    s = b.abs().amax(2, keepdim=True) / c
    return ((b / s).round().clamp(-8, 7) * s).reshape(m, n)


def sqnr(w: torch.Tensor, q: torch.Tensor) -> float:
    wf, qf = w.reshape(-1), q.reshape(-1)
    return float(10 * math.log10(float(wf.var()) / float(((wf - qf) ** 2).mean())))


def rel_err(x: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> float:
    y = x @ w.T
    return float((y - x @ q.T).norm() / y.norm())


def gptq_lwc(
    w: torch.Tensor, x: torch.Tensor, cs: tuple[float, ...], block: int = 128
) -> torch.Tensor:
    """GPTQ with per-group learned clipping: pick c minimizing the group's
    output error ||X_g (u_g - q_g)|| at each group, then propagate."""
    m, k = w.shape
    h = x.T @ x / x.shape[0]
    h = h + 0.01 * torch.diag(h).mean() * torch.eye(k)
    hinv = torch.linalg.inv(h)
    diag = torch.diag(hinv)
    wq = torch.empty_like(w)
    corr = torch.zeros_like(w)
    for b0 in range(0, k, block):
        b1 = min(b0 + block, k)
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


def gptq(w: torch.Tensor, h: torch.Tensor, c: float, block: int = 128) -> torch.Tensor:
    m, k = w.shape
    h = h + 0.01 * torch.diag(h).mean() * torch.eye(k)
    hinv = torch.linalg.inv(h)
    diag = torch.diag(hinv)
    wq = torch.empty_like(w)
    corr = torch.zeros_like(w)
    for b0 in range(0, k, block):
        b1 = min(b0 + block, k)
        u = w[:, b0:b1] + corr[:, b0:b1]
        q = quant_groups(u, G, c)
        wq[:, b0:b1] = q
        if b1 < k:
            e = (u - q) / diag[b0:b1].unsqueeze(0)
            corr[:, b1:] -= e @ hinv[b0:b1, b1:]
    return wq


def main() -> None:
    snap = glob.glob(
        "/Users/kletorch/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*"
    )[0]
    tok = AutoTokenizer.from_pretrained(snap)
    from pathlib import Path

    text = ""
    for name in ("README.md", "docs/format-spec-v5.md", "docs/format-spec-v6.md"):
        fp = Path(name)
        if fp.exists():
            text += fp.read_text(encoding="utf-8", errors="ignore") + "\n"
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    print(f"calibration tokens available: {ids.numel()}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        snap, dtype=torch.float32, low_cpu_mem_usage=True
    )
    model.eval()
    print(f"model loaded in {time.time() - t0:.1f}s")

    mods = dict(model.named_modules())
    targets = {}
    for layer, suffix in LAYERS:
        name = f"model.layers.{layer}.{suffix}"
        if name not in mods:
            print(f"skip missing {name}")
            continue
        targets[name] = mods[name]
    store: dict[str, list[torch.Tensor]] = {n: [] for n in targets}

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
    print(f"ran {got} tokens in {time.time() - t0:.1f}s")

    for name, mod in targets.items():
        w = mod.weight.detach().float()
        x = torch.cat(store[name], 0)[:MAX_TOKENS, : w.shape[1]]
        n_cal = int(x.shape[0] * 0.75)
        xc, xh = x[:n_cal], x[n_cal:]
        h = xc.T @ xc / xc.shape[0]
        print(
            f"\n{name}  W{tuple(w.shape)}  X{tuple(x.shape)}  calib={n_cal} held={xh.shape[0]}"
        )
        for c in CLIPS:
            r = quant_groups(w, G, c)
            print(
                f"  RTN  c={c:.1f}  rel_err={rel_err(xh, w, r):.4f}  sqnr={sqnr(w, r):6.2f} dB"
            )
        for c in CLIPS:
            g = gptq(w, h, c)
            print(
                f"  GPTQ c={c:.1f}  rel_err={rel_err(xh, w, g):.4f}  sqnr={sqnr(w, g):6.2f} dB"
            )
        g = gptq_lwc(w, xc, (6.5, 7.0, 7.5, 8.0))
        print(
            f"  GPTQ+LWC    rel_err={rel_err(xh, w, g):.4f}  sqnr={sqnr(w, g):6.2f} dB"
        )


if __name__ == "__main__":
    main()
