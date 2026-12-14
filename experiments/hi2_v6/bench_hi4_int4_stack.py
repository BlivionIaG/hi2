#!/usr/bin/env python3
"""Hi4 stage 1: per-group clip search, error feedback, learned block signs.

Runs on real LFM3 tensors with no activation Hessian (H = I), so it measures
the *encoder-side* gains that do not need calibration: clip search, GPTQ-style
error feedback along K, and a learned 128-block sign pattern (shared across
rows, the `suh` slot). Weight-only SQNR, symmetric int4, g32 groups.
"""

import glob
import math

import torch
from safetensors import safe_open


def hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def sqnr(x: torch.Tensor, xq: torch.Tensor) -> float:
    xf, qf = x.reshape(-1), xq.reshape(-1)
    mse = float(((xf - qf) ** 2).mean())
    return float(10 * math.log10(float(xf.var()) / mse))


def quantize(x: torch.Tensor, g: int, c: float, fb: bool) -> torch.Tensor:
    """Symmetric int4, per-g symmetric scale, optional error feedback along K."""
    r, k = x.shape
    b = x.reshape(r, k // g, g)
    s = b.abs().amax(2, keepdim=True) / c
    out = ((b / s).round().clamp(-8, 7) * s).reshape(r, k).clone()
    if not fb:
        return out
    res = torch.zeros(r, k)
    for g0 in range(0, k, g):
        blk = x[:, g0 : g0 + g] + res[:, g0 : g0 + g]
        s = blk.abs().amax(1, keepdim=True) / c
        q = (blk / s).round().clamp(-8, 7) * s
        out[:, g0 : g0 + g] = q
        if g0 + g < k:
            res[:, g0 + g : min(g0 + 2 * g, k)] += blk - q
    return out


def rotate(x: torch.Tensor, signs: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    r, k = x.shape
    nb = signs.numel()
    block = k // nb
    xr = (x.reshape(r, nb, block) * signs[None, :, None]) @ h.T
    xr = xr.reshape(r, k)
    return xr / xr.std(1, keepdim=True)


def best_clip(x: torch.Tensor, g: int, fb: bool, cs=(5.0, 5.5, 6.0, 6.5, 7.0, 7.5)):
    return max(((sqnr(x, quantize(x, g, c, fb)), c) for c in cs), key=lambda t: t[0])


def learn_signs(
    x: torch.Tensor, sample: torch.Tensor, block: int = 128, iters: int = 2
):
    h = hadamard(block)
    k = x.shape[1]
    nb = k // block
    signs = torch.ones(nb)
    cur = best_clip(rotate(sample, signs, h), 32, False)[0]
    for _ in range(iters):
        for b in range(nb):
            signs[b] = -signs[b]
            s = best_clip(rotate(sample, signs, h), 32, False)[0]
            if s <= cur + 1e-9:
                signs[b] = -signs[b]
            else:
                cur = s
    return signs, cur


def main() -> None:
    torch.manual_seed(0)
    path = glob.glob(
        "/Users/kletorch/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*/model.safetensors"
    )[0]
    names = [
        "model.layers.12.self_attn.q_proj.weight",
        "model.layers.22.feed_forward.w2.weight",
        "model.layers.22.feed_forward.w1.weight",
    ]
    with safe_open(path, framework="pt") as f:
        for name in names:
            w = f.get_tensor(name).float()[::32][:24]
            k = (w.shape[1] // 128) * 128
            w = w[:, :k]
            sample = w[:4]
            signs, _ = learn_signs(w, sample)
            for label, sg in (("fixed", torch.ones_like(signs)), ("learned", signs)):
                xr = rotate(w, sg, hadamard(128))
                for fb in (False, True):
                    q, c = best_clip(xr, 32, fb)
                    print(
                        f"{name.split('.')[-2]:>9s} {label:>7s} fb={int(fb)} "
                        f"sqnr={q:6.2f} dB (clip c={c})"
                    )
            print()


if __name__ == "__main__":
    main()
