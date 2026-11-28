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
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    codebook_fp16,
    dequantize_v4,
    split_stack_v4,
)
from hi2.hessian import inverse_factor
from hi2.transform import TILE, rot_1d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval_inkling_v41_kl import HI2V4Checkpoint  # noqa: E402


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
        w_rot, d, u, row_nbits, codebook="gauss_lm", ls_steps=2, perm=perm, refine_passes=2, hs=hs
    )

    for nb in (3, 4):
        idx = (row_nbits == nb).nonzero().flatten()
        enc_ref = encode_rows_v4_gptq(
            w_rot[idx], d, u, nb, codebook="gauss_lm", ls_steps=2, perm=perm, refine_passes=2, hs=hs
        )
        assert torch.equal(enc_mix.codes[idx], enc_ref.codes)
        assert torch.equal(enc_mix.row_scale[idx], enc_ref.row_scale)

    qt_direct = quantize_linear_v4(w, row_nbits, sigma=sigma, act_order=True, refine_passes=2)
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
        nb = torch.tensor([(3 if (r + b) % 2 == 0 else 4) for r in range(rows)], dtype=torch.uint8)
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
            assert torch.equal(dequantize_v4(restored[e][p_idx]), dequantize_v4(experts[e][p_idx]))

    # Also verify no cb* keys emitted when codebook_tables is None (PTQ path)
    ptq_experts = [
        [
            assemble_v4(
                [(torch.arange(r), torch.randint(0, 8, (r, k), dtype=torch.uint8), torch.ones(r, dtype=torch.float16))],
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
        assert torch.equal(dequantize_v4(ptq_restored[e][0]), dequantize_v4(ptq_experts[e][0]))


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

        for group, stk in (("gate_up", build_stack_v4(gu_ex)), ("down", build_stack_v4(dn_ex))):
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
                    "moe_stacks": {"down": ["down_proj"], "gate_up": ["gate_proj", "up_proj"]},
                }
            }
        )
    )

    with HI2V4Checkpoint(tmp_path) as ck:
        assert len(ck.stacked) == n_layers * 2
        for name, ref_t in expected.items():
            got = ck.get(name)
            assert torch.equal(dequantize_v4(got), dequantize_v4(ref_t))
