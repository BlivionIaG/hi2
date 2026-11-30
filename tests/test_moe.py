# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""MoE support (CPU): routed-token statistics, the token floor, shared gate/up (and
q/k/v) transforms, checkpoint name layout and the export round trip."""

import pytest
import torch
from torch import nn

pytest.importorskip("safetensors")

from types import SimpleNamespace  # noqa: E402

from hi2.moe import (  # noqa: E402
    UnfusedExperts,
    expert_parts,
    expert_weights,
    is_gated_activation,
)

H, INTER, E, TOPK, V = 128, 64, 4, 2, 64
RARE = E - 1  # only token V-1 is routed to it
RES = 1e-3  # residual scale: keeps the routing channels of the embedding intact


class FusedExperts(nn.Module):
    """transformers-5 style experts: 3-D parameters, ``(x, top_k_index, top_k_weights)``."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * INTER, H) / H**0.5)
        self.down_proj = nn.Parameter(torch.randn(E, H, INTER) / INTER**0.5)
        self.act_fn = nn.SiLU()

    def forward(self, x, idx, wts):
        out = torch.zeros_like(x)
        for e in range(E):
            tok, pos = torch.where(idx == e)
            g, u = nn.functional.linear(x[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = nn.functional.linear(self.act_fn(g) * u, self.down_proj[e])
            out.index_add_(0, tok, y * wts[tok, pos, None])
        return out


class SoftcappedSwiGLU(nn.Module):
    """The experts' activation of Inkling-2: the sigmoid sees the raw gate, the soft caps
    bound the linear gate factor and ``up``; float32 inside, cast back."""

    def forward(self, gate, up):
        dtype = gate.dtype
        gate, up = gate.float(), up.float()
        return (
            torch.tanh(gate / 4.0)
            * 4.0
            * torch.sigmoid(gate)
            * torch.tanh(up / 25.0)
            * 25.0
        ).to(dtype)


class GatedFusedExperts(FusedExperts):
    """The experts of Inkling-2 as transformers builds them: a two-argument activation
    and the top-k outputs added in float32."""

    def __init__(self):
        super().__init__()
        self.act_fn = SoftcappedSwiGLU()

    def forward(self, x, idx, wts):
        out = torch.zeros_like(x, dtype=torch.float32)
        for e in range(E):
            tok, pos = torch.where(idx == e)
            gate, up = nn.functional.linear(x[tok], self.gate_up_proj[e]).chunk(
                2, dim=-1
            )
            y = nn.functional.linear(self.act_fn(gate, up), self.down_proj[e])
            out.index_add_(0, tok, (y * wts[tok, pos, None]).to(out.dtype))
        return out.to(x.dtype)


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = FusedExperts()

    def forward(self, h):
        flat = h.reshape(-1, H)
        w, idx = torch.topk(torch.softmax(flat[:, :E], -1), TOPK, dim=-1)
        return self.experts(flat, idx, w / w.sum(-1, keepdim=True)).reshape(h.shape)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(H, H, bias=False)
        self.k_proj = nn.Linear(H, H, bias=False)
        self.v_proj = nn.Linear(H, H, bias=False)
        self.o_proj = nn.Linear(H, H, bias=False)
        self.mlp = Mlp()

    def attn_out(self, x):
        return x + RES * self.o_proj(
            self.q_proj(x) * torch.sigmoid(self.k_proj(x)) + self.v_proj(x)
        )

    def forward(self, x, **_):
        h = self.attn_out(x)
        return h + RES * self.mlp(h)


class Inner(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.embed = nn.Embedding(V, H)
        self.layers = nn.ModuleList(Block() for _ in range(layers))


class Toy(nn.Module):
    """Routing is set by the embedding: channel e of token t is 10 for its two experts
    (t % 3 and (t + 1) % 3; token V-1 goes to RARE and 0), 0 otherwise."""

    def __init__(self, layers=2):
        super().__init__()
        self.model = Inner(layers)
        with torch.no_grad():
            emb = self.model.embed.weight
            emb[:, :E] = 0
            for t in range(V):
                pair = (RARE, 0) if t == V - 1 else (t % 3, (t + 1) % 3)
                emb[t, list(pair)] = 10.0

    def forward(self, ids, use_cache=False):
        h = self.model.embed(ids)
        for layer in self.model.layers:
            h = layer(h)
        return h


def _ids():
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, V - 1, (8, 64), generator=g)
    ids[0, 5] = ids[3, 9] = V - 1  # two tokens for the rare expert
    return ids


def test_expert_weights_split_one_dense_weight_by_share():
    counts = _routed(_ids()).double()
    tables = {
        f"model.layers.0.mlp.experts.{e}.{proj}.weight": SimpleNamespace(
            n_tokens=int(counts[e].item())
        )
        for e in range(E)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    tables["model.layers.0.q_proj.weight"] = SimpleNamespace(n_tokens=512)
    w = expert_weights(tables)
    names = [f"model.layers.0.mlp.experts.{e}.down_proj.weight" for e in range(E)]
    share = counts / counts.mean()
    for e, n in enumerate(names):
        assert w[n] == pytest.approx(max(share[e].item(), 0.05) / E)
    assert sum(w[n] for n in names) == pytest.approx(1.0, abs=0.06)
    assert "model.layers.0.q_proj.weight" not in w


def _routed(ids):
    """Routed token count per expert (layer-independent by construction)."""
    counts = torch.zeros(E, dtype=torch.long)
    for t in ids.flatten().tolist():
        pair = (RARE, 0) if t == V - 1 else (t % 3, (t + 1) % 3)
        for e in pair:
            counts[e] += 1
    return counts


def test_unfused_view_matches_fused_forward():
    torch.manual_seed(0)
    fused = FusedExperts()
    x = torch.randn(10, H)
    idx = torch.randint(0, E, (10, TOPK))
    w = torch.rand(10, TOPK)
    ref = fused(x, idx, w)
    un = UnfusedExperts(fused)
    assert torch.allclose(un(x, idx, w), ref, atol=1e-6)
    assert torch.equal(un[2].up_proj.weight, fused.gate_up_proj[2, INTER:])
    assert un[2].gate_proj.weight.data_ptr() == fused.gate_up_proj[2].data_ptr()


def _routed_inputs(dtype, tokens=24, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, H, generator=g).to(dtype)
    idx = torch.randint(0, E, (tokens, TOPK), generator=g)
    w = torch.rand(
        tokens, TOPK, generator=g
    )  # float32 routing weights, as the routers give
    return x, idx, w


def _first_unfused_forward(experts, hidden_states, top_k_index, top_k_weights):
    """``UnfusedExperts.forward`` as it was before the two-argument activation, verbatim."""
    out = torch.zeros_like(hidden_states)
    k = top_k_index.shape[-1]
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=len(experts)).tolist()
    start = 0
    for e, mlp in enumerate(experts):
        sel = order[start : start + counts[e]]
        start += counts[e]
        if sel.numel() == 0:
            continue
        tok, pos = sel // k, sel % k
        x = hidden_states[tok]
        y = mlp.down_proj(experts.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
        y = y * top_k_weights[tok, pos, None]
        out.index_add_(0, tok, y.to(out.dtype))
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_one_argument_activation_keeps_the_forward_bit_for_bit(dtype):
    torch.manual_seed(0)
    un = UnfusedExperts(FusedExperts().to(dtype))
    assert not un.gated
    x, idx, w = _routed_inputs(dtype)
    got = un(x, idx, w)
    assert got.dtype == dtype and got.abs().sum() > 0
    assert torch.equal(got, _first_unfused_forward(un, x, idx, w))


@pytest.mark.parametrize(
    ("dtype", "tol"), [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]
)
def test_two_argument_activation_matches_the_fused_forward(dtype, tol):
    torch.manual_seed(0)
    fused = GatedFusedExperts().to(dtype)
    un = UnfusedExperts(fused)
    assert un.gated
    x, idx, w = _routed_inputs(dtype)
    got, want = un(x, idx, w), fused(x, idx, w)
    assert got.dtype == dtype and got.abs().sum() > 0
    assert torch.allclose(got.float(), want.float(), atol=tol, rtol=tol)
    # gate and up are not interchangeable in this activation
    swapped = GatedFusedExperts().to(dtype)
    swapped.load_state_dict(fused.state_dict())
    swapped.gate_up_proj.data = torch.cat(
        [fused.gate_up_proj[:, INTER:], fused.gate_up_proj[:, :INTER]], dim=1
    )
    assert not torch.allclose(
        UnfusedExperts(swapped)(x, idx, w).float(), want.float(), atol=tol
    )


class _FirstOfTwo(nn.Module):
    def forward(self, gate, up):
        return gate


def test_gated_forward_adds_the_top_k_outputs_in_float32():
    """One token, two experts that both return ones, weights 1 and 2^-8 + 2^-20: in float32
    the sum rounds up to 1 + 2^-7 in bfloat16; added in bfloat16 it is the tie 1 + 2^-8 and
    rounds to 1 (the one-argument forward keeps that hidden-dtype sum)."""
    h = 8
    eye = torch.eye(h)

    def fused(act):
        mod = nn.Module()
        mod.gate_up_proj = nn.Parameter(torch.stack([torch.cat([eye, eye])] * 2))
        mod.down_proj = nn.Parameter(torch.stack([eye] * 2))
        mod.act_fn = act
        return mod.to(torch.bfloat16)

    x = torch.ones(1, h, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 1]])
    w = torch.tensor([[1.0, 2.0**-8 + 2.0**-20]])
    gated = UnfusedExperts(fused(_FirstOfTwo()))(x, idx, w)
    plain = UnfusedExperts(fused(nn.Identity()))(x, idx, w)
    assert gated.dtype == plain.dtype == torch.bfloat16
    assert torch.equal(gated, torch.full_like(x, 1 + 2.0**-7))
    assert torch.equal(plain, torch.ones_like(x))


def test_gated_activation_detection():
    class Two(nn.Module):
        def forward(self, gate, up):
            return gate * up

    class KeywordOnly(nn.Module):
        def forward(self, x, *, scale):
            return x * scale

    assert is_gated_activation(Two())
    assert is_gated_activation(lambda gate, up: gate * up)
    for act in (
        nn.SiLU(),
        nn.GELU(),
        nn.Identity(),
        nn.functional.silu,
        torch.tanh,  # a builtin without a signature
        lambda x: x,
        lambda x, scale=2.0: x * scale,
        KeywordOnly(),
    ):
        assert not is_gated_activation(act)


# ------------------------------------------------- end to end on a tiny OLMoE


def _save_per_expert(model, d):
    """Write ``model`` as the OLMoE checkpoint stores it: one 2-D tensor per expert
    projection (transformers may hold them fused in 3-D)."""
    from safetensors.torch import save_file

    out = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            pre = k.removesuffix("gate_up_proj")
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                out[f"{pre}{e}.gate_proj.weight"] = g.clone()
                out[f"{pre}{e}.up_proj.weight"] = u.clone()
        elif k.endswith("experts.down_proj"):
            pre = k.removesuffix("down_proj")
            for e in range(v.shape[0]):
                out[f"{pre}{e}.down_proj.weight"] = v[e].clone()
        else:
            out[k] = v.clone().contiguous()
    d.mkdir(parents=True, exist_ok=True)
    save_file(out, str(d / "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(d)
    return out


@pytest.fixture(scope="module")
def olmoe(tmp_path_factory):
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "OlmoeForCausalLM"):
        pytest.skip("transformers without OLMoE")
    cfg = tr.OlmoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = tr.OlmoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" not in n and "embed" not in n:
                p.normal_(0, 0.05)
    d = tmp_path_factory.mktemp("olmoe")
    state = _save_per_expert(model, d)
    ids = torch.randint(0, 256, (8, 64), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = model(ids[:1]).logits
        again = tr.AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        assert torch.allclose(again(ids[:1]).logits, ref, atol=1e-5)
    return d, state, ids, ref


def test_olmoe_end_to_end_layout_and_export(olmoe, tmp_path):
    from transformers import AutoModelForCausalLM

    from hi2.checkpoint import export_dense, load_dequantized, weight_map
    from hi2.pipeline import RunConfig, run

    d, state, ids, ref = olmoe
    dst = tmp_path / "q"
    summary = run(
        RunConfig(
            src=d,
            dst=dst,
            workdir=tmp_path / "w",
            target_bpw=3.5,
            qad=False,
            use_sensitivity=False,
            verify=False,
        ),
        log=lambda *_: None,
    )
    assert summary["quantized_layers"] == 2 * (4 + 8 * 3)
    wmap = weight_map(dst)
    expert_src = [k for k in state if expert_parts(k) is not None]
    assert len(expert_src) == 2 * 8 * 3
    for k in expert_src:
        base = k.removesuffix(".weight")
        assert k not in wmap
        for f in ("codes", "code_off", "row_scale", "row_nbits"):
            assert f"{base}.hi2v4_{f}" in wmap
    for li in range(2):
        assert f"model.layers.{li}.mlp.gate.weight" in wmap  # router stays dense
        assert f"model.layers.{li}.post_attention_layernorm.weight" in wmap

    deq = load_dequantized(dst)
    g = "model.layers.1.mlp.experts.3.gate_proj.weight"
    assert deq[g].shape == state[g].shape
    rel = ((deq[g] - state[g]) ** 2).sum() / (state[g] ** 2).sum()
    assert rel < 0.2
    out = tmp_path / "dense"
    export_dense(d, dst, out)
    m = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    sd = m.state_dict()
    fused = [k for k in sd if k.endswith("experts.gate_up_proj")]
    if fused:  # transformers fuses the per-expert tensors again on load
        gu = sd["model.layers.1.mlp.experts.gate_up_proj"][3]
        assert torch.equal(gu[:128], deq[g].half().float())
    else:
        assert torch.equal(sd[g], deq[g].half().float())
    with torch.no_grad():
        lg = m(ids[:1]).logits
    assert torch.isfinite(lg).all()
    assert ((lg - ref) ** 2).mean() < (ref**2).mean()


def test_olmoe_restack_roundtrip_is_bit_identical(olmoe, tmp_path):
    """``hi2 restack`` converts between per-expert and stacked HI2 v4.1 without re-encoding."""
    import hashlib

    from safetensors import safe_open

    from hi2.checkpoint import (
        export_dense,
        load_dequantized,
        verify_checkpoint,
        weight_map,
    )
    from hi2.format_v4 import HI2V4Checkpoint
    from hi2.pipeline import RunConfig, run
    from hi2.stack import restack

    d, _, _, _ = olmoe
    pe = tmp_path / "pe"
    run(
        RunConfig(
            src=d,
            dst=pe,
            workdir=tmp_path / "w-pe",
            target_bpw=3.5,
            qad=False,
            use_sensitivity=False,
            verify=False,
        ),
        log=lambda *_: None,
    )
    st = tmp_path / "st"
    restack(pe, st, "stacked", log=lambda *_: None)
    wst = weight_map(st)
    stacks = [k for k in wst if k.endswith(".hi2v4_part_off")]
    assert len(stacks) == 2 * 2  # gate_up and down per layer
    assert not any(".experts.0." in k for k in wst)
    for li in range(2):
        pre = f"model.layers.{li}.mlp.experts"
        with safe_open(st / wst[f"{pre}.gate_up.hi2v4_codes"], "pt") as f:
            assert f.get_tensor(f"{pre}.gate_up.hi2v4_part_off").tolist() == list(
                range(0, 2 * 128 * 8 + 1, 128)
            )
    a, b = HI2V4Checkpoint(pe), HI2V4Checkpoint(st)
    assert set(a.logical()) == set(b.logical())
    for base in a.logical():
        ta, tb = a.get(base), b.get(base)
        for fld in ("codes", "code_off", "row_scale", "row_nbits"):
            x, y = getattr(ta, fld), getattr(tb, fld)
            assert x.dtype == y.dtype and torch.equal(x, y), (base, fld)
    da, db = load_dequantized(pe), load_dequantized(st)
    assert da.keys() == db.keys() and all(torch.equal(da[k], db[k]) for k in da)
    assert verify_checkpoint(d, st, max_tensors=200, log=lambda *_: None)["checked"] > 0

    def export_hash(q):
        out = tmp_path / f"{q.name}.dense"
        export_dense(d, q, out)
        return hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()

    assert export_hash(pe) == export_hash(st)
    pe2 = tmp_path / "pe2"
    restack(st, pe2, "per-expert", log=lambda *_: None)
    wpe, wpe2 = weight_map(pe), weight_map(pe2)
    assert wpe.keys() == wpe2.keys()
    for k in wpe:
        with safe_open(pe / wpe[k], "pt") as f, safe_open(pe2 / wpe2[k], "pt") as g:
            assert torch.equal(f.get_tensor(k), g.get_tensor(k)), k


class ClampedFusedExperts(nn.Module):
    """HYV4Flash-style fused 3-D experts: no ``act_fn``, clamped SwiGLU (``swiglu_limit``)."""

    def __init__(self, limit: float = 10.0, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.num_experts = E
        self.swiglu_limit = limit
        self.gate_up_proj = nn.Parameter((torch.randn(E, 2 * INTER, H) * 2.0).to(dtype))
        self.down_proj = nn.Parameter((torch.randn(E, H, INTER) / INTER**0.5).to(dtype))

    def forward(self, x, idx, wts):
        out = torch.zeros_like(x)
        for e in range(E):
            tok, pos = torch.where(idx == e)
            if tok.numel() == 0:
                continue
            g, u = nn.functional.linear(x[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            g = g.clamp(min=None, max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            h = nn.functional.silu(g) * u
            y = nn.functional.linear(h, self.down_proj[e]) * wts[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hy4_clamped_swiglu_unfused_matches_fused(dtype):
    from hi2.moe import is_fused_experts

    torch.manual_seed(7)
    fused = ClampedFusedExperts(limit=10.0, dtype=dtype)
    assert is_fused_experts(fused)
    unfused = UnfusedExperts(fused)
    assert unfused.acc_fp32 is False
    # Scale inputs so values exceed ±10.0 and actually exercise the SwiGLU clamps.
    x = (torch.randn(12, H) * 4.0).to(dtype)
    idx = torch.randint(0, E, (12, TOPK))
    w = torch.rand(12, TOPK, dtype=dtype)
    assert torch.allclose(fused(x, idx, w), unfused(x, idx, w), atol=1e-2, rtol=1e-2)
    if dtype == torch.float32:
        assert torch.allclose(
            fused(x, idx, w), unfused(x, idx, w), atol=5e-4, rtol=1e-5
        )


def test_apply_expert_hessian_fallback_blends_to_layer_average():
    from hi2.hessian import HessianStats
    from hi2.moe import apply_expert_hessian_fallback

    pre = "model.layers.0.mlp.experts"
    h0 = HessianStats(4)
    h0.S = torch.eye(4) * 200.0
    h0.n = 200  # above min_tokens=100

    h1 = HessianStats(4)
    h1.S = torch.eye(4) * 50.0 * 4.0  # mean = 4 * I
    h1.n = 50  # half min_tokens

    h2 = HessianStats(4)  # 0 tokens
    h2.n = 0

    sigmas, stats = apply_expert_hessian_fallback(
        {
            f"{pre}.0.down_proj.weight": h0,
            f"{pre}.1.down_proj.weight": h1,
            f"{pre}.2.down_proj.weight": h2,
        },
        min_tokens=100,
    )
    avg = (h0.S + h1.S) / 250.0
    assert torch.allclose(sigmas[f"{pre}.0.down_proj.weight"], torch.eye(4))
    assert torch.allclose(sigmas[f"{pre}.2.down_proj.weight"], avg)
    assert torch.allclose(
        sigmas[f"{pre}.1.down_proj.weight"], 0.5 * (4.0 * torch.eye(4)) + 0.5 * avg
    )
    assert stats["total_experts"] == 3
    assert stats["zero_token_experts"] == 1
    assert stats["fallback_experts"] == 2
    assert stats["min_tokens_seen"] == 0
    assert stats["max_tokens_seen"] == 200


def test_fused_3d_safetensor_helpers_and_slice_read(tmp_path):
    import regex as re_mod
    from safetensors.torch import save_file

    from hi2.checkpoint import DEFAULT_EXCLUDE, weight_map
    from hi2.moe import (
        fused_expert_logical_names,
        is_fused_expert_tensor,
        read_fused_expert_slice,
    )

    exc = re_mod.compile(DEFAULT_EXCLUDE)
    assert is_fused_expert_tensor(
        "model.layers.1.mlp.experts.gate_up_proj",
        (4, 128, 128),
        torch.bfloat16,
        None,
        exc,
    )
    assert not is_fused_expert_tensor(
        "model.layers.1.mlp.experts.down_proj", (4, 128, 96), torch.bfloat16, None, exc
    )
    logical = fused_expert_logical_names(
        "model.layers.1.mlp.experts.gate_up_proj", (2, 128, 256)
    )
    assert [n for n, _ in logical] == [
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.experts.0.up_proj.weight",
        "model.layers.1.mlp.experts.1.gate_proj.weight",
        "model.layers.1.mlp.experts.1.up_proj.weight",
    ]
    gu = torch.randn(2, 128, 256, dtype=torch.bfloat16)
    dn = torch.randn(2, 256, 64, dtype=torch.bfloat16)
    save_file(
        {
            "model.layers.1.mlp.experts.gate_up_proj": gu,
            "model.layers.1.mlp.experts.down_proj": dn,
        },
        tmp_path / "model.safetensors",
    )
    wmap = weight_map(tmp_path)
    assert torch.equal(
        read_fused_expert_slice(
            tmp_path, wmap, "model.layers.1.mlp.experts.1.gate_proj.weight"
        ),
        gu[1, :64, :],
    )
    assert torch.equal(
        read_fused_expert_slice(
            tmp_path, wmap, "model.layers.1.mlp.experts.1.up_proj.weight"
        ),
        gu[1, 64:, :],
    )
    assert torch.equal(
        read_fused_expert_slice(
            tmp_path, wmap, "model.layers.1.mlp.experts.0.down_proj.weight"
        ),
        dn[0],
    )
