# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Unit tests for HI2 v4.1 Inkling-2-Mini mixed-width GPTQ, stacked storage, and checkpoint loading.

Credits & Attribution:
    Verifies HI2 v4.x storage and encoding atop the 1D FWHT-128 transform inspired by
    Ash (``ashhart``) and ``ashhart/TFQ`` (Apache-2.0).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from hi2.encode_v4 import (
    encode_rows_v4_gptq,
    encode_rows_v4_gptq_batched,
    encode_rows_v4_gptq_mixed,
    quantize_linear_v4,
    transform_sigma_v4,
)
from hi2.format_v4 import (
    TENSOR_PREFIX_V4,
    HI2V4Checkpoint,
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    codebook_fp16,
    dequantize_v4,
    split_stack_v4,
)
from hi2.hessian import inverse_factor
from hi2.qad import QadConfig
from hi2.qad_looped_v4 import (
    apply_continuous_delta_v4,
    build_group_quants_v4,
    extract_continuous_delta_v4,
    load_tensors_with_deltas_v4,
)
from hi2.qad_v4 import final_kl_v4, v41_default_options
from hi2.transform import TILE, rot_1d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval_inkling_v41_kl import aggregate_eval_set  # noqa: E402


def test_encode_rows_v4_gptq_mixed_bit_identical():
    torch.manual_seed(17)
    rows, k = 12, TILE * 2
    w = torch.randn(rows, k, dtype=torch.float32) * 0.03
    x = torch.randn(64, k, dtype=torch.float32)
    sigma = (x.T @ x) / 64.0 + 0.05 * torch.eye(k)

    hs = transform_sigma_v4(sigma)
    d = hs.diagonal().clone()
    perm = torch.argsort(d, descending=True)
    u = inverse_factor(hs[perm][:, perm], damp=0.01)
    w_rot = rot_1d(w)

    row_nbits = torch.tensor([3, 4, 3, 4, 4, 3, 3, 4, 3, 4, 4, 3], dtype=torch.uint8)
    enc_mix = encode_rows_v4_gptq_mixed(
        w_rot,
        d,
        u,
        row_nbits,
        codebook="gauss_lm",
        ls_steps=2,
        perm=perm,
        refine_passes=2,
        hs=hs,
    )

    for nb in (3, 4):
        idx = (row_nbits == nb).nonzero().flatten()
        enc_ref = encode_rows_v4_gptq(
            w_rot[idx],
            d,
            u,
            nb,
            codebook="gauss_lm",
            ls_steps=2,
            perm=perm,
            refine_passes=2,
            hs=hs,
        )
        assert torch.equal(enc_mix.codes[idx], enc_ref.codes)
        assert torch.equal(enc_mix.row_scale[idx], enc_ref.row_scale)

    qt_direct = quantize_linear_v4(
        w, row_nbits, sigma=sigma, act_order=True, refine_passes=2
    )
    assert dequantize_v4(qt_direct).shape == (rows, k)


def test_encode_rows_v4_gptq_batched_bit_identical():
    torch.manual_seed(42)
    bsz, rows, k = 4, 10, TILE * 2
    w = torch.randn(bsz, rows, k, dtype=torch.float32) * 0.03
    w_rot = rot_1d(w)

    d_list, u_list, perm_list, hs_list, nb_list = [], [], [], [], []
    for b in range(bsz):
        x = torch.randn(48, k, dtype=torch.float32)
        sigma = (x.T @ x) / 48.0 + (0.04 + 0.01 * b) * torch.eye(k)
        hs = transform_sigma_v4(sigma)
        d = hs.diagonal().clone()
        perm = torch.argsort(d, descending=True)
        u = inverse_factor(hs[perm][:, perm], damp=0.01)
        d_list.append(d)
        u_list.append(u)
        perm_list.append(perm)
        hs_list.append(hs)
        nb = torch.tensor(
            [(3 if (r + b) % 2 == 0 else 4) for r in range(rows)], dtype=torch.uint8
        )
        nb_list.append(nb)

    row_nbits = torch.stack(nb_list)
    enc_batched = encode_rows_v4_gptq_batched(
        w_rot,
        torch.stack(d_list),
        torch.stack(u_list),
        row_nbits,
        codebook="gauss_lm",
        ls_steps=2,
        perm=torch.stack(perm_list),
        refine_passes=2,
        hs=torch.stack(hs_list),
    )

    for b in range(bsz):
        for nb in (3, 4):
            idx = (row_nbits[b] == nb).nonzero().flatten()
            enc_ref = encode_rows_v4_gptq(
                w_rot[b, idx],
                d_list[b],
                u_list[b],
                nb,
                codebook="gauss_lm",
                ls_steps=2,
                perm=perm_list[b],
                refine_passes=2,
                hs=hs_list[b],
            )
            assert torch.equal(enc_batched.codes[b, idx], enc_ref.codes)
            assert torch.equal(enc_batched.row_scale[b, idx], enc_ref.row_scale)


def test_build_split_stack_v4_roundtrip_and_codebooks():
    torch.manual_seed(23)
    k = TILE * 2
    r = 8
    experts: list[list[HI2V4Tensor]] = []
    for e in range(4):
        parts = []
        for p_idx in range(2):
            row_nbits = torch.tensor([3, 4, 3, 4, 3, 4, 3, 4], dtype=torch.uint8)
            pieces = []
            for nb in (3, 4):
                rows = (row_nbits == nb).nonzero().flatten()
                c = torch.randint(0, 1 << nb, (rows.numel(), k), dtype=torch.uint8)
                rs = torch.rand(rows.numel(), dtype=torch.float16) * 0.2 + 0.05
                pieces.append((rows, c, rs))
            cb_ovr = {
                3: codebook_fp16(3, "gauss_lm") * (1.0 + 0.01 * (e + p_idx)),
                4: codebook_fp16(4, "gauss_lm") * (1.0 - 0.01 * p_idx),
            }
            parts.append(assemble_v4(pieces, row_nbits, k=k, codebook_tables=cb_ovr))
        experts.append(parts)

    stacked = build_stack_v4(experts)
    assert "cb3" in stacked and "cb4" in stacked
    restored = split_stack_v4(stacked, nparts=2)
    assert len(restored) == 4
    for e in range(4):
        for p_idx in range(2):
            assert torch.equal(
                dequantize_v4(restored[e][p_idx]), dequantize_v4(experts[e][p_idx])
            )

    # Also verify no cb* keys emitted when codebook_tables is None (PTQ path)
    ptq_experts = [
        [
            assemble_v4(
                [
                    (
                        torch.arange(r),
                        torch.randint(0, 8, (r, k), dtype=torch.uint8),
                        torch.ones(r, dtype=torch.float16),
                    )
                ],
                torch.full((r,), 3, dtype=torch.uint8),
                k=k,
            )
        ]
        for _ in range(3)
    ]
    ptq_stack = build_stack_v4(ptq_experts)
    assert "cb3" not in ptq_stack and "cb4" not in ptq_stack
    ptq_restored = split_stack_v4(ptq_stack, nparts=1)
    for e in range(3):
        assert torch.equal(
            dequantize_v4(ptq_restored[e][0]), dequantize_v4(ptq_experts[e][0])
        )


def test_hi2v4_checkpoint_stacked_roundtrip(tmp_path: Path):
    torch.manual_seed(31)
    k = TILE
    r = 6
    n_layers, n_experts = 2, 3
    tensors: dict[str, torch.Tensor] = {}
    expected: dict[str, HI2V4Tensor] = {}

    for layer in range(n_layers):
        gu_ex: list[list[HI2V4Tensor]] = []
        dn_ex: list[list[HI2V4Tensor]] = []
        for e in range(n_experts):
            nb_g = torch.tensor([3, 4, 3, 4, 3, 4], dtype=torch.uint8)
            nb_u = torch.tensor([4, 3, 4, 3, 4, 3], dtype=torch.uint8)
            nb_d = torch.tensor([3, 3, 4, 4, 3, 4], dtype=torch.uint8)
            g_t = quantize_linear_v4(torch.randn(r, k) * 0.05, nb_g)
            u_t = quantize_linear_v4(torch.randn(r, k) * 0.05, nb_u)
            d_t = quantize_linear_v4(torch.randn(r, k) * 0.05, nb_d)
            gu_ex.append([g_t, u_t])
            dn_ex.append([d_t])
            pre = f"model.language_model.layers.{layer}.mlp.experts.{e}"
            expected[f"{pre}.gate_proj"] = g_t
            expected[f"{pre}.up_proj"] = u_t
            expected[f"{pre}.down_proj"] = d_t

        for group, stk in (
            ("gate_up", build_stack_v4(gu_ex)),
            ("down", build_stack_v4(dn_ex)),
        ):
            base = f"model.language_model.layers.{layer}.mlp.experts.{group}"
            for fld, val in stk.items():
                tensors[f"{base}.{TENSOR_PREFIX_V4}{fld}"] = val.contiguous()

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard), metadata={"format": "pt"})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, shard)})
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "rdna_hint_flex_v4",
                    "version": "4.1",
                    "codebook": "gauss_lm",
                    "moe_layout": "stacked",
                    "moe_stacks": {
                        "down": ["down_proj"],
                        "gate_up": ["gate_proj", "up_proj"],
                    },
                }
            }
        )
    )

    with HI2V4Checkpoint(tmp_path) as ck:
        assert len(ck.stacked) == n_layers * 2
        for name, ref_t in expected.items():
            got = ck.get(name)
            assert torch.equal(dequantize_v4(got), dequantize_v4(ref_t))


def test_eval_set_aggregation_schema():
    def make_st(kl_vals, top_vals, nll_t, nll_s):
        return {
            "kl": torch.tensor(kl_vals, dtype=torch.float64),
            "top1": torch.tensor(top_vals, dtype=torch.float64),
            "ear": torch.tensor(top_vals, dtype=torch.float64),
            "nll_teacher": torch.tensor(nll_t, dtype=torch.float64),
            "nll_student": torch.tensor(nll_s, dtype=torch.float64),
        }

    entries = [
        (
            "code__python__2048",
            {"category": "code", "language": "python", "length": 2048},
            make_st([0.02, 0.04], [0.95, 0.93], [1.5, 1.6], [1.52, 1.64]),
        ),
        (
            "code__rust__2048",
            {"category": "code", "language": "rust", "length": 2048},
            make_st([0.03], [0.94], [1.7], [1.73]),
        ),
        (
            "agentic__en__2048",
            {"category": "agentic", "language": "en", "length": 2048},
            make_st([0.10, 0.14], [0.91, 0.89], [1.4, 1.5], [1.50, 1.64]),
        ),
    ]
    agg = aggregate_eval_set(entries)
    assert set(agg["sets"]) == {
        "code__python__2048",
        "code__rust__2048",
        "agentic__en__2048",
    }
    assert abs(agg["category"]["code"]["kl_mean"] - 0.03) < 1e-12
    assert abs(agg["category"]["agentic"]["kl_mean"] - 0.12) < 1e-12
    assert agg["student"]["windows"] == 5
    assert (
        abs(agg["student"]["kl_mean"] - (0.02 + 0.04 + 0.03 + 0.10 + 0.14) / 5) < 1e-12
    )


def _make_synthetic_expert_layer(r: int = 8, k: int = TILE):
    import torch.nn as nn

    torch.manual_seed(55)
    layer = nn.Module()
    experts = nn.ModuleList()
    inits: dict[str, HI2V4Tensor] = {}
    targets: dict[str, torch.Tensor] = {}
    for e in range(2):
        mlp = nn.Module()
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = nn.Linear(k, r, bias=False)
            with torch.no_grad():
                lin.weight.normal_(0.0, 0.05)
            setattr(mlp, proj, lin)
            nm = f"mlp.experts.{e}.{proj}"
            nb = torch.tensor([3, 4] * (r // 2), dtype=torch.uint8)
            inits[nm] = quantize_linear_v4(lin.weight.detach(), nb)
            targets[nm] = lin.weight.detach().clone() + 0.01 * torch.randn_like(
                lin.weight
            )
        experts.append(mlp)
    layer.mlp = nn.Module()
    layer.mlp.experts = experts
    return layer, inits, targets


def _run_adapter_steps_and_stack(mode: str):
    layer, inits, targets = _make_synthetic_expert_layer()
    names = list(inits.keys())
    qc = QadConfig(init="ptq", latent_units="step", dtype="float32")
    opts = v41_default_options()
    from hi2.pinned import PinnedWindow

    fq = build_group_quants_v4(
        layer, names, inits, qc, PinnedWindow(), mode=mode, v4_opts=opts
    )
    # up_proj shares gate_proj's cs_mult cleanly without duplicate submodule registration
    assert len(fq["mlp.experts.0.up_proj"]._cs_owner) == 1
    assert "shared_cs_owner" not in fq["mlp.experts.0.up_proj"].state_dict()

    lat, aux = [], []
    for m in fq.values():
        a, b = m.param_groups()
        lat += a
        aux += b
    opt = torch.optim.AdamW([{"params": lat, "lr": 5e-3}, {"params": aux, "lr": 5e-3}])
    for _ in range(3):
        opt.zero_grad()
        loss = sum(((m() - targets[n]) ** 2).mean() for n, m in fq.items())
        loss.backward()
        if mode == "continuous":
            g_mod = fq["mlp.experts.0.gate_proj"].inner
            assert (
                g_mod.scale_mult[0].grad is not None
                and g_mod.scale_mult[0].grad.abs().sum() > 0
            )
            assert (
                g_mod.cb_params[0].grad is not None
                and g_mod.cb_params[0].grad.abs().sum() > 0
            )
            assert (
                g_mod.cs_mult is not None
                and g_mod.cs_mult.grad is not None
                and g_mod.cs_mult.grad.abs().sum() > 0
            )
        else:
            g_mod = fq["mlp.experts.0.gate_proj"]
            assert g_mod.latent.grad is not None and g_mod.latent.grad.abs().sum() > 0
            assert (
                g_mod.cs_mult is not None
                and g_mod.cs_mult.grad is not None
                and g_mod.cs_mult.grad.abs().sum() > 0
            )
        opt.step()
        for m in fq.values():
            m.project()

    exported = {n: m.export() for n, m in fq.items()}
    gu_experts = [
        [exported[f"mlp.experts.{e}.gate_proj"], exported[f"mlp.experts.{e}.up_proj"]]
        for e in range(2)
    ]
    dn_experts = [[exported[f"mlp.experts.{e}.down_proj"]] for e in range(2)]
    for e in range(2):
        assert torch.equal(gu_experts[e][0].col_scale, gu_experts[e][1].col_scale)

    gu_stk = build_stack_v4(gu_experts)
    dn_stk = build_stack_v4(dn_experts)
    assert "col_scale" in gu_stk and "cb3" in gu_stk and "cb4" in gu_stk
    gu_back = split_stack_v4(gu_stk, nparts=2)
    dn_back = split_stack_v4(dn_stk, nparts=1)
    for e in range(2):
        assert torch.equal(
            dequantize_v4(gu_back[e][0]), dequantize_v4(gu_experts[e][0])
        )
        assert torch.equal(
            dequantize_v4(gu_back[e][1]), dequantize_v4(gu_experts[e][1])
        )
        assert torch.equal(
            dequantize_v4(dn_back[e][0]), dequantize_v4(dn_experts[e][0])
        )


def test_scale_weight_adapter_shared_col_scale_and_stack():
    _run_adapter_steps_and_stack("continuous")


def test_fake_quant_v4_shared_col_scale_and_stack():
    _run_adapter_steps_and_stack("full")


def test_continuous_delta_roundtrip_and_load(tmp_path: Path):
    torch.manual_seed(77)
    k = TILE
    r = 6
    base_names = ("gate_proj", "up_proj", "down_proj")
    gu_ex, dn_ex = [], []
    orig: dict[str, HI2V4Tensor] = {}
    for e in range(2):
        per_e = {}
        for proj in base_names:
            nb = torch.tensor([3, 4] * (r // 2), dtype=torch.uint8)
            per_e[proj] = quantize_linear_v4(torch.randn(r, k) * 0.04, nb)
            orig[f"model.language_model.layers.0.mlp.experts.{e}.{proj}.weight"] = (
                per_e[proj]
            )
        gu_ex.append([per_e["gate_proj"], per_e["up_proj"]])
        dn_ex.append([per_e["down_proj"]])

    ckpt_dir = tmp_path / "ptq"
    ckpt_dir.mkdir()
    tensors_st: dict[str, torch.Tensor] = {}
    for group, stk in (
        ("gate_up", build_stack_v4(gu_ex)),
        ("down", build_stack_v4(dn_ex)),
    ):
        base = f"model.language_model.layers.0.mlp.experts.{group}"
        for fld, val in stk.items():
            tensors_st[f"{base}.{TENSOR_PREFIX_V4}{fld}"] = val.contiguous()
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors_st, str(ckpt_dir / shard), metadata={"format": "pt"})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors_st, shard)})
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "rdna_hint_flex_v4",
                    "version": "4.1",
                }
            }
        )
    )

    modified = {}
    for nm, t in orig.items():
        cbt = (
            {b: (cb * 1.05).to(torch.float16) for b, cb in t.codebook_tables.items()}
            if t.codebook_tables
            else None
        )
        modified[nm] = apply_continuous_delta_v4(
            t,
            {
                "row_scale": (t.row_scale * 1.1).to(torch.float16),
                "codebook_tables": cbt,
                "col_scale": (t.col_scale * 0.95).to(torch.float16)
                if t.col_scale is not None
                else None,
            },
        )
    delta_dir = tmp_path / "qad_v4"
    delta_dir.mkdir()
    torch.save(
        {
            "fingerprint": "fp",
            "deltas": extract_continuous_delta_v4(modified),
            "info": {},
        },
        delta_dir / "layer000.delta.pt",
    )

    reloaded, dense = load_tensors_with_deltas_v4(ckpt_dir, delta_dir)
    assert dense == {}
    assert set(reloaded) == set(modified)
    for nm, ref_t in modified.items():
        got = reloaded[nm]
        assert torch.equal(got.codes, orig[nm].codes)
        assert torch.equal(got.row_scale, ref_t.row_scale)
        assert torch.equal(dequantize_v4(got), dequantize_v4(ref_t))


def test_final_kl_v4_looped_shared_col_scale(monkeypatch):
    import torch.nn as nn

    import hi2.looped as looped_mod
    from hi2.moe import UnfusedExperts

    torch.manual_seed(23)
    dim, inter, vocab = TILE, TILE, 32

    class _TinyNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))

        def forward(self, x):
            return x * self.weight * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    class _FusedStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(2, 2 * inter, dim) * 0.08)
            self.down_proj = nn.Parameter(torch.randn(2, dim, inter) * 0.08)
            self.act_fn = lambda g, u: torch.nn.functional.silu(g) * u

    class _TinyLoopBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = _TinyNorm(dim)
            self.mlp = nn.Module()
            self.mlp.experts = UnfusedExperts(_FusedStub())
            self.router = nn.Linear(dim, 2, bias=False)

        def forward(self, x):
            h = self.norm(x)
            scores = torch.softmax(self.router(h), dim=-1)
            idx = (
                torch.arange(2, device=x.device)
                .view(1, 2)
                .expand(h.shape[0] * h.shape[1], 2)
            )
            wts = scores.reshape(-1, 2)
            out = self.mlp.experts(h.reshape(-1, dim), idx, wts).reshape_as(h)
            return x + out

    class _TinyLoopLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_TinyLoopBlock()])
            self.model.norm = _TinyNorm(dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.embed(input_ids)
            for lay in self.model.layers:
                h = lay(h)
            return self.lm_head(self.model.norm(h))

    lm = _TinyLoopLM()
    monkeypatch.setattr(looped_mod, "is_looped", lambda m: True)

    tensors: dict[str, HI2V4Tensor] = {}
    for e in range(2):
        mlp = lm.model.layers[0].mlp.experts[e]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = getattr(mlp, proj).weight.detach().float()
            nb = torch.tensor([3, 4] * (w.shape[0] // 2), dtype=torch.uint8)
            tensors[f"model.layers.0.mlp.experts.{e}.{proj}.weight"] = (
                quantize_linear_v4(w, nb)
            )

    ids = torch.randint(0, vocab, (6, 16))
    qc = QadConfig(
        final_kl=6,
        final_batch=2,
        final_lr_p=2e-2,
        final_lr_norm=1e-3,
        final_evals=2,
        seed=0,
    )
    opts = v41_default_options()
    out_t, _, info = final_kl_v4(
        lm,
        ids,
        [0, 1, 2, 3],
        [4, 5],
        tensors,
        {},
        qc,
        [torch.device("cpu")],
        lambda n: n,
        log=lambda *_: None,
        v4_opts=opts,
    )
    assert lm.model.layers[0].mlp.experts.checkpoint_experts is True
    for e in range(2):
        g_mod = lm.model.layers[0].mlp.experts[e].gate_proj
        u_mod = lm.model.layers[0].mlp.experts[e].up_proj
        assert u_mod.cs_mult is None
        assert len(u_mod._cs_owner) == 1 and u_mod._cs_owner[0] is g_mod
        gt = out_t[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"]
        ut = out_t[f"model.layers.0.mlp.experts.{e}.up_proj.weight"]
        dt = out_t[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
        assert torch.equal(gt.col_scale, ut.col_scale)
        stk = build_stack_v4([[gt, ut]])
        assert "col_scale" in stk and "cb3" in stk and "cb4" in stk
        assert torch.equal(
            dt.codes, tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"].codes
        )
    assert info["val_after"] <= info["val_before"]
