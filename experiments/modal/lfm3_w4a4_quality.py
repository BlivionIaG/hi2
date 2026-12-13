"""Full-model W4A4 / W4A16 / W4A8 quality gate for LFM3-1.7B on Modal.

Arch-agnostic fake-quant proxy: weights are quantized to int4 per (row, 32)
group with a max-clip; activations are quantized per (token, 32) group with
an asymmetric zero point (W4A4/W4A8). This is the model-level PPL gate for
Hi4; it does not exercise `v_dot8` (Modal GPUs are NVIDIA, not gfx1030).

Run:
    modal run experiments/modal/lfm3_w4a4_quality.py --n-chunks 24

Needs a Modal token (``modal token new``) and, if LiquidAI/LFM3-1.7B is
gated for the workspace, a Modal secret named ``huggingface`` with ``HF_TOKEN``.
"""

import math

import modal

APP_NAME = "lfm3-w4a4-quality"
MODEL = "LiquidAI/LFM3-1.7B"
GROUP = 32
N_CHUNKS = 24
SEQ = 2048

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.9.0",
        "transformers>=5.26.0",
        "datasets>=4.0.0",
        "accelerate>=1.0.0",
        "safetensors",
        "sentencepiece",
        "hf-transfer",
    )
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

hf_cache = modal.Volume.from_name("hi2-hf-cache", create_if_missing=True)

_SECRETS: list = []
try:
    _s = modal.Secret.from_name("huggingface", required=False)
    if _s is not None:
        _SECRETS = [_s]
except TypeError:
    try:
        _SECRETS = [modal.Secret.from_name("huggingface")]
    except Exception:
        _SECRETS = []
except Exception:
    _SECRETS = []


def quant_weight_int4(w, group: int = GROUP, clip: float = 8.0):
    """Symmetric int4, per (row, group) scale, max|w|/clip, q in [-8, 7]."""
    o, i = w.shape
    b = w.reshape(o, i // group, group)
    s = b.abs().amax(2, keepdim=True) / clip
    q = (b / s).round().clamp(-8, 7)
    return (q * s).reshape(o, i)


def quant_act(x, bits: int, group: int = GROUP):
    """Per (token, group) asymmetric, q in [0, 2**bits-1]."""
    k = x.shape[-1]
    xf = x.float().reshape(-1, k // group, group)
    levels = (1 << bits) - 1
    lo = xf.amin(2, keepdim=True)
    hi = xf.amax(2, keepdim=True)
    s = (hi - lo).clamp(min=1e-8) / levels
    q = ((xf - lo) / s).round().clamp(0, levels)
    return (q * s + lo).reshape(*x.shape).to(x.dtype)


def act_hook(bits: int):
    def hook(_mod, args):
        return (quant_act(args[0], bits),) + tuple(args[1:])

    return hook


def patch_model(model, a_bits: int, clip: float = 8.0):
    """Quantize every decoder Linear except lm_head; optionally the inputs."""
    import torch

    patched = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if name.endswith("lm_head") or mod.in_features % GROUP or mod.out_features % 16:
            continue
        with torch.no_grad():
            q = quant_weight_int4(mod.weight.float(), GROUP, clip)
            mod.weight.copy_(q.to(mod.weight.dtype))
        if a_bits:
            mod.register_forward_pre_hook(act_hook(a_bits))
        patched += 1
    return patched


def load_chunks(n_chunks: int):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip())
    ids = torch.tensor(tok(text, return_tensors="pt").input_ids[0])
    need = n_chunks * SEQ
    if ids.numel() < need:
        raise RuntimeError(f"need {need} tokens, have {ids.numel()}")
    return tok, ids[:need].reshape(n_chunks, SEQ)


def eval_ppl(model, chunks, device):
    import torch

    model.eval()
    nll = 0.0
    ntok = 0
    with torch.no_grad():
        for ids in chunks:
            ids = ids.to(device)
            out = model(input_ids=ids, labels=ids)
            nll += float(out.loss) * (ids.numel() - 1)
            ntok += ids.numel() - 1
    return math.exp(nll / ntok)


@app.function(
    gpu="L4",
    image=image,
    volumes={"/hf": hf_cache},
    secrets=_SECRETS,
    timeout=3600,
    memory=32768,
)
def run(n_chunks: int = N_CHUNKS):
    import json

    import torch
    from transformers import AutoModelForCausalLM

    tok, chunks = load_chunks(n_chunks)
    device = "cuda"
    out = {}

    def fresh():
        m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16)
        return m.to(device).eval()

    m = fresh()
    out["fp16"] = eval_ppl(m, chunks, device)
    del m
    torch.cuda.empty_cache()

    for a_bits, tag in ((0, "w4a16"), (8, "w4a8"), (4, "w4a4")):
        m = fresh()
        patched = patch_model(m, a_bits)
        out[tag] = eval_ppl(m, chunks, device)
        out[tag + "_layers"] = patched
        del m
        torch.cuda.empty_cache()

    return json.dumps(out, indent=2)


@app.local_entrypoint()
def main(n_chunks: int = N_CHUNKS):
    print(run.remote(n_chunks))
