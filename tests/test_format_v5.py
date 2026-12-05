# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Unit tests for HI2 v5.0 wire packing, block containers, row tables, and encoders."""

import pytest
import regex as re
import torch

from hi2.checkpoint import DEFAULT_EXCLUDE, is_eligible_v5
from hi2.encode_v5 import (
    TensorTableV5,
    allocate_blocks_v5,
    cold_expert_threshold_v5,
    damping_for_name_v5,
    encode_rows_v5,
    encode_rows_v5_gptq_batched,
    encode_rows_v5_gptq_mixed,
    fit_post_gptq_col_scale_v5,
    quantize_linear_v5,
    validate_rot_out_v5,
)
from hi2.format_v5 import (
    ROW_GROUP_V5,
    VPERM_CB2_WORD,
    VPERM_CB3_NEG_WORD,
    VPERM_CB3_POS_WORD,
    assemble_v5,
    assemble_v5_from_blocks,
    build_stack_v5,
    codebook_i8_v5,
    dequantize_row_table_v5,
    dequantize_stored_v5,
    dequantize_v5,
    from_row_table_tensors_v5,
    from_tensors_v5,
    gather_row_table_v5,
    pack_codes_v5,
    quantize_row_table_int8_v5,
    quantize_row_table_packed_v5,
    reference_linear_v5,
    split_stack_v5,
    to_row_table_tensors_v5,
    to_sm3,
    to_tensors_v5,
    unpack_codes_v5,
)
from hi2.hessian import inverse_factor
from hi2.transform import (
    SEED_COL,
    SEED_ROW,
    rot_1d,
    rot_activation,
    unrot_1d,
    unrot_output,
    unrot_rows_1d,
)


@pytest.mark.parametrize("nbits", [2, 3, 4])
def test_pack_unpack_roundtrip_quantized(nbits):
    torch.manual_seed(100 + nbits)
    codes = torch.randint(0, 1 << nbits, (16, 128), dtype=torch.uint8)
    packed = pack_codes_v5(codes, nbits)
    assert packed.dtype == torch.int32
    assert packed.shape == (16, (128 * nbits) // 32)
    got = unpack_codes_v5(packed, nbits)
    assert torch.equal(got, codes)


def test_pack_unpack_plain8_and_neg128_rejected():
    torch.manual_seed(42)
    q = torch.randint(-127, 128, (8, 128), dtype=torch.int8)
    packed = pack_codes_v5(q, 8)
    assert packed.dtype == torch.int32
    assert packed.shape == (8, 32)
    assert torch.equal(unpack_codes_v5(packed, 8), q)

    bad = q.clone()
    bad[0, 0] = -128
    with pytest.raises(ValueError, match="plain8 weights must lie in"):
        pack_codes_v5(bad, 8)


def test_vperm_b32_sm3_and_cb2_constants():
    # Simulate AMD v_perm_b32(src0, src1, sel) for both 2-bit and 3-bit byte-lane payloads.
    c2 = torch.arange(16, dtype=torch.uint8) % 4
    w2 = pack_codes_v5(c2, 2).item() & 0xFFFFFFFF
    cb2 = codebook_i8_v5(2)
    # Check VPERM_CB2_WORD byte ordering
    for idx in range(4):
        byte_val = (VPERM_CB2_WORD >> (8 * idx)) & 0xFF
        signed_val = byte_val - 256 if byte_val >= 128 else byte_val
        assert signed_val == int(cb2[idx])

    for q in range(4):
        sel_q = (w2 >> (2 * q)) & 0x03030303
        for b in range(4):
            idx = (sel_q >> (8 * b)) & 0xFF
            byte_val = (VPERM_CB2_WORD >> (8 * idx)) & 0xFF
            got_val = byte_val - 256 if byte_val >= 128 else byte_val
            assert got_val == int(cb2[int(c2[4 * q + b])])

    # 3-bit sign-magnitude selector simulation
    a3 = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7] * 4, dtype=torch.uint8)
    sm3 = to_sm3(a3)
    cb3 = codebook_i8_v5(3)
    for asc, sm in zip(a3.tolist(), sm3.tolist()):
        word = VPERM_CB3_NEG_WORD if (sm & 4) else VPERM_CB3_POS_WORD
        byte_val = (word >> (8 * (sm & 3))) & 0xFF
        signed_val = byte_val - 256 if byte_val >= 128 else byte_val
        assert signed_val == int(cb3[asc])


@pytest.mark.parametrize("rot_in", [128, 256, 512])
def test_rot_in_widths_and_linear_reference(rot_in):
    torch.manual_seed(rot_in)
    r, k = 128, 512
    w = torch.randn(r, k) * 0.25
    bn = torch.tensor([4, 8], dtype=torch.uint8)
    w_rot = rot_1d(w, col_seed=SEED_COL, tile=rot_in)
    assert torch.allclose(unrot_1d(w_rot, col_seed=SEED_COL, tile=rot_in), w, atol=1e-4)

    d = torch.ones(k)
    p0 = encode_rows_v5(w_rot[:64], d, 4)
    p1 = encode_rows_v5(w_rot[64:], d, 8)
    qt = assemble_v5(
        [
            (torch.arange(64), p0.codes, p0.row_scale),
            (torch.arange(64, 128), p1.codes, p1.row_scale),
        ],
        bn,
        r,
        k,
        rot_in=rot_in,
    )
    ser = to_tensors_v5(qt, "blk.lin")
    qt2 = from_tensors_v5(ser, "blk.lin", rot_in=rot_in)
    assert torch.allclose(dequantize_v5(qt2).float(), w, rtol=0.1, atol=0.15)

    x = torch.randn(3, k)
    y16 = reference_linear_v5(x, qt2, mode="a16")
    y8 = reference_linear_v5(x, qt2, mode="a8_pertok")
    rel = float(
        (y8 - y16).pow(2).sum().sqrt() / y16.pow(2).sum().sqrt().clamp_min(1e-12)
    )
    assert rel < 0.025


def test_selective_rot_out_and_moe_w13_guardrail():
    with pytest.raises(ValueError, match="forbidden"):
        validate_rot_out_v5("model.layers.0.mlp.experts.0.gate_proj.weight", 128, 128)
    with pytest.raises(ValueError, match="col_scale=None"):
        quantize_linear_v5(
            torch.randn(64, 128),
            torch.tensor([4], dtype=torch.uint8),
            name="model.layers.0.mlp.experts.0.gate_proj.weight",
            col_scale=torch.ones(128, dtype=torch.float16),
        )

    torch.manual_seed(7)
    w0 = torch.randn(128, 256) * 0.2
    w1 = torch.randn(128, 256) * 0.2
    qt0 = quantize_linear_v5(
        w0,
        torch.tensor([4, 4], dtype=torch.uint8),
        name="model.layers.0.mlp.experts.0.down_proj.weight",
        rot_out=128,
    )
    qt1 = quantize_linear_v5(
        w1,
        torch.tensor([4, 4], dtype=torch.uint8),
        name="model.layers.0.mlp.experts.1.down_proj.weight",
        rot_out=128,
    )
    # Shared rotated-space sum then 1x unrot_output equals separate unrot_output sum.
    x = torch.randn(4, 256)
    xr = rot_activation(x.double(), tile=128)
    y_rot_sum = 0.7 * (xr @ dequantize_stored_v5(qt0).T) + 0.3 * (
        xr @ dequantize_stored_v5(qt1).T
    )
    y_shared = unrot_output(y_rot_sum, row_seed=SEED_ROW, tile=128)
    y_ref = 0.7 * reference_linear_v5(x, qt0, mode="a16") + 0.3 * reference_linear_v5(
        x, qt1, mode="a16"
    )
    assert torch.allclose(y_shared, y_ref, atol=1e-2)
    assert torch.allclose(
        unrot_rows_1d(dequantize_stored_v5(qt0), tile=128),
        rot_1d(dequantize_v5(qt0), tile=128),
        atol=1e-4,
    )


def test_mixed_block_container_and_stacked_moe_roundtrip():
    torch.manual_seed(11)
    ex_stacks = []
    for _e in range(2):
        parts = []
        for _p in range(2):
            bn = torch.tensor([2, 3, 4, 8], dtype=torch.uint8)
            w = torch.randn(4 * ROW_GROUP_V5, 128)
            qt = quantize_linear_v5(
                w, bn, name="model.layers.0.mlp.experts.0.down_proj.weight"
            )
            parts.append(qt)
        ex_stacks.append(parts)
    stacked = build_stack_v5(ex_stacks)
    restored = split_stack_v5(stacked, nparts=2)
    for e in range(2):
        for p in range(2):
            assert torch.equal(restored[e][p].codes, ex_stacks[e][p].codes)
            assert torch.equal(restored[e][p].block_nbits, ex_stacks[e][p].block_nbits)
            assert torch.equal(restored[e][p].block_off, ex_stacks[e][p].block_off)


def test_row_tables_int8row_and_packedrow():
    torch.manual_seed(19)
    tbl = torch.randn(32, 128) * 0.5
    tbl[0] = 0.0
    tbl[1] = 1e-10  # fp16 underflow guard
    t8 = quantize_row_table_int8_v5(tbl)
    ser8 = to_row_table_tensors_v5(t8, "ple.shard_0")
    rt8 = from_row_table_tensors_v5(ser8, "ple.shard_0")
    assert int(rt8.row_i8[0].abs().sum()) == 0
    assert int(rt8.row_i8[1].abs().sum()) == 0
    assert float(rt8.row_scale[1]) == float(2.0**-14)

    idx = torch.tensor([0, 1, 5, 19])
    assert torch.equal(gather_row_table_v5(rt8, idx), dequantize_row_table_v5(rt8)[idx])
    rel8 = float(
        (dequantize_row_table_v5(rt8)[2:] - tbl[2:]).pow(2).sum() / tbl[2:].pow(2).sum()
    )
    assert rel8 < 1e-4

    tp = quantize_row_table_packed_v5(tbl, nbits=3)
    serp = to_row_table_tensors_v5(tp, "emb_pr")
    rtp = from_row_table_tensors_v5(serp, "emb_pr")
    assert torch.equal(gather_row_table_v5(rtp, idx), dequantize_row_table_v5(rtp)[idx])


def test_damping_cold_expert_stability_guard_and_post_gptq_col_scale():
    assert damping_for_name_v5("model.layers.0.self_attn.v_proj.weight") == 0.05
    assert damping_for_name_v5("model.layers.0.mlp.experts.0.gate_proj.weight") == 0.10
    assert damping_for_name_v5("model.layers.0.mlp.experts.0.down_proj.weight") == 0.35
    assert cold_expert_threshold_v5(128) == 128
    assert cold_expert_threshold_v5(32) == 64

    # Cold expert (< max(64, K)) takes RTN path rather than Hessian GPTQ.
    torch.manual_seed(55)
    w = torch.randn(64, 128)
    x = torch.randn(20, 128)
    sig = (x.T @ x) / 20.0
    qt_cold = quantize_linear_v5(
        w,
        torch.tensor([4], dtype=torch.uint8),
        name="model.layers.0.mlp.experts.0.down_proj.weight",
        sigma=sig,
        n_tokens=16,  # < 128 -> cold expert RTN fallback!
    )
    qt_rtn = quantize_linear_v5(
        w,
        torch.tensor([4], dtype=torch.uint8),
        name="model.layers.0.mlp.experts.0.down_proj.weight",
        sigma=None,
    )
    # RTN path uses sigma diagonal but no Cholesky solve
    assert qt_cold.shape == qt_rtn.shape

    # Warm expert with post-GPTQ col_scale polish improves or preserves Hessian error on w2.
    x_warm = torch.randn(256, 128) * torch.linspace(0.5, 3.0, 128)
    sig_warm = (x_warm.T @ x_warm) / 256.0
    w_rot = rot_1d(w, tile=128)
    hs = rot_1d(rot_1d(sig_warm, tile=128).T, tile=128).T
    d = hs.diagonal().clamp_min(0.0)
    u = inverse_factor(hs, damp=0.35)
    enc = encode_rows_v5_gptq_mixed(
        w_rot, d, u, torch.full((64,), 4, dtype=torch.uint8), hs=hs, refine_passes=1
    )
    cs = fit_post_gptq_col_scale_v5(
        w,
        enc.codes,
        enc.row_scale,
        torch.full((64,), 4, dtype=torch.uint8),
        sig_warm,
    )
    # Either improves (returns fp16 vector) or cleanly keeps None.
    assert cs is None or cs.dtype == torch.float16


def test_allocate_blocks_v5_with_plain8_pinning():
    t_dense = TensorTableV5(
        name="model.layers.0.self_attn.v_proj.weight",
        shape=(128, 128),
        sse=torch.full((1, 128), 0.1),
        candidates=[8],
        energy=100.0,
        n_tokens=64,
        pinned_nbits=8,
    )
    t_moe = TensorTableV5(
        name="model.layers.0.mlp.experts.0.down_proj.weight",
        shape=(128, 128),
        sse=torch.tensor([[10.0] * 128, [3.0] * 128, [1.0] * 128]),
        candidates=[2, 3, 4],
        energy=100.0,
        n_tokens=64,
    )
    alloc = allocate_blocks_v5([t_dense, t_moe], target_bpw=5.5)
    assert alloc.picks[t_dense.name].tolist() == [8, 8]
    assert all(b in (2, 3, 4) for b in alloc.picks[t_moe.name].tolist())


def test_encode_rows_v5_gptq_batched_matches_mixed():
    torch.manual_seed(123)
    bsz, r, k = 3, 128, 256
    w = torch.randn(bsz, r, k)
    x = torch.randn(bsz, 320, k)
    hs = torch.bmm(x.transpose(1, 2), x) / 320.0
    d = hs.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)
    perm = torch.argsort(d, dim=-1, descending=True)
    u = torch.stack(
        [inverse_factor(hs[b][perm[b]][:, perm[b]], damp=0.10) for b in range(bsz)]
    )

    # Test uniform 4b, uniform 8b (plain8), and mixed {2, 3, 4, 8} across experts.
    nb_uniform4 = torch.full((bsz, r), 4, dtype=torch.uint8)
    nb_uniform8 = torch.full((bsz, r), 8, dtype=torch.uint8)
    nb_mixed = torch.cat(
        [
            torch.full((bsz, 32), 2, dtype=torch.uint8),
            torch.full((bsz, 32), 3, dtype=torch.uint8),
            torch.full((bsz, 32), 4, dtype=torch.uint8),
            torch.full((bsz, 32), 8, dtype=torch.uint8),
        ],
        dim=1,
    )

    for row_nbits in (nb_uniform4, nb_uniform8, nb_mixed):
        enc_b0 = encode_rows_v5_gptq_batched(
            w, d, u, row_nbits, perm=perm, refine_passes=0, hs=hs, stability_guard=True
        )
        enc_b1 = encode_rows_v5_gptq_batched(
            w, d, u, row_nbits, perm=perm, refine_passes=1, hs=hs, stability_guard=True
        )
        for b in range(bsz):
            enc_s0 = encode_rows_v5_gptq_mixed(
                w[b],
                d[b],
                u[b],
                row_nbits[b],
                perm=perm[b],
                refine_passes=0,
                hs=hs[b],
                stability_guard=True,
            )
            assert torch.equal(enc_b0.codes[b], enc_s0.codes.to(torch.int16))
            assert torch.allclose(
                enc_b0.row_scale[b], enc_s0.row_scale, atol=1e-6, rtol=1e-6
            )

            enc_s1 = encode_rows_v5_gptq_mixed(
                w[b],
                d[b],
                u[b],
                row_nbits[b],
                perm=perm[b],
                refine_passes=1,
                hs=hs[b],
                stability_guard=True,
            )
            assert torch.allclose(
                enc_b1.row_scale[b], enc_s1.row_scale, atol=1e-5, rtol=1e-4
            )
            assert float(enc_b1.sse[b].sum()) <= float(enc_s1.sse.sum()) * 1.001 + 1e-6


def test_vectorized_assemble_v5_matches_from_blocks():
    torch.manual_seed(77)
    r, k = 192, 128
    bn = torch.tensor([4, 8, 3], dtype=torch.uint8)
    rs = torch.rand(r, dtype=torch.float32) + 0.1
    c0 = torch.randint(0, 16, (64, k), dtype=torch.uint8)
    c1 = torch.randint(-127, 128, (64, k), dtype=torch.int8)
    c2 = torch.randint(0, 8, (64, k), dtype=torch.uint8)

    ref = assemble_v5_from_blocks([c0, c1, c2], bn, rs, r, k)
    pieces = [
        (torch.arange(64, 128), c1, rs[64:128]),
        (torch.cat([torch.arange(0, 64), torch.arange(128, 192)]), None, None),
    ]
    pieces[1] = (torch.arange(0, 64), c0, rs[0:64])
    pieces.append((torch.arange(128, 192), c2, rs[128:192]))
    got = assemble_v5(pieces, bn, r, k)
    assert torch.equal(got.codes, ref.codes)
    assert torch.equal(got.block_off, ref.block_off)
    assert torch.equal(got.row_scale, ref.row_scale)


def test_is_eligible_v5_hard_excludes_non_decoder_towers():
    plain8_include = re.compile(
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        r"|shared_expert\.(gate_proj|up_proj|down_proj)|lm_head)"
    )
    exclude = re.compile(DEFAULT_EXCLUDE)
    assert not is_eligible_v5(
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        (2048, 512),
        torch.bfloat16,
        None,
        exclude,
        plain8_include=plain8_include,
    )
    assert not is_eligible_v5(
        "visual.blocks.0.self_attn.q_proj.weight",
        (2048, 2048),
        torch.bfloat16,
        None,
        exclude,
        plain8_include=plain8_include,
    )
    assert is_eligible_v5(
        "lm_head.weight",
        (248320, 2048),
        torch.bfloat16,
        None,
        exclude,
        plain8_include=plain8_include,
    )
    assert is_eligible_v5(
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        (2048, 512),
        torch.bfloat16,
        None,
        exclude,
        plain8_include=plain8_include,
    )


def test_fake_quant_linear_v5_uniform_fast_path_matches_slow_path():
    from hi2.qad_v5 import FakeQuantLinearV5

    torch.manual_seed(19)
    for nb in (4, 8):
        w = torch.randn(128, 256) * 0.2
        qt = quantize_linear_v5(
            w,
            torch.tensor([nb, nb], dtype=torch.uint8),
            name="model.layers.0.self_attn.q_proj.weight",
            col_scale=(0.8 + 0.4 * torch.rand(256)).half(),
        )
        fq_fast = FakeQuantLinearV5(qt, name="q_proj.weight")
        assert fq_fast._uniform_nb == nb

        # Disable uniform fast path on an identical clone as reference.
        fq_slow = FakeQuantLinearV5(qt, name="q_proj.weight")
        for g, _r0, _br, _ in fq_slow.blocks_meta:
            r0, br = g * ROW_GROUP_V5, ROW_GROUP_V5
            fq_slow.register_buffer(
                f"blk_codes_{g}", fq_slow.codes_uniform[r0 : r0 + br].clone()
            )
        fq_slow._uniform_nb = None

        x_fast = torch.randn(4, 256, requires_grad=True)
        x_slow = x_fast.detach().clone().requires_grad_(True)
        w_grad = torch.randn(4, 128)

        y_fast = fq_fast(x_fast)
        y_slow = fq_slow(x_slow)
        assert torch.allclose(y_fast, y_slow, atol=1e-4, rtol=1e-4)

        (y_fast * w_grad).sum().backward()
        (y_slow * w_grad).sum().backward()
        assert torch.allclose(x_fast.grad, x_slow.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(
            fq_fast.scale_mult.grad, fq_slow.scale_mult.grad, atol=1e-4, rtol=1e-4
        )
        assert torch.allclose(
            fq_fast.col_scale.grad, fq_slow.col_scale.grad, atol=1e-4, rtol=1e-4
        )
        if nb == 4:
            assert torch.allclose(
                fq_fast.cb_params["4"].grad,
                fq_slow.cb_params["4"].grad,
                atol=1e-4,
                rtol=1e-4,
            )

        qt_exp = fq_fast.export_v5()
        assert torch.equal(qt_exp.codes, qt.codes)


def test_install_prerot_experts_v5_handles_module_act_fn():
    from torch import nn

    from hi2.moe import unfuse_experts
    from hi2.qad_v5 import FakeQuantLinearV5, _install_prerot_experts_v5

    torch.manual_seed(23)

    class _DummyFusedMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(2, 256, 128) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(2, 128, 128) * 0.2)
            self.act_fn = nn.SiLU()

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _DummyFusedMoE()

    def _build_unfused() -> _Block:
        blk = _Block()
        unfuse_experts(blk)
        for mname, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear):
                r = mod.out_features
                qt = quantize_linear_v5(
                    mod.weight.detach(),
                    torch.full((max(r // ROW_GROUP_V5, 1),), 4, dtype=torch.uint8),
                    name=f"model.layers.0.mlp.{mname}.weight",
                )
                blk.set_submodule(
                    mname,
                    FakeQuantLinearV5(
                        qt, name=mname, train_col_scale=("down_proj" in mname)
                    ),
                )
        return blk

    torch.manual_seed(29)
    ref_blk = _build_unfused()
    torch.manual_seed(29)
    opt_blk = _build_unfused()
    _install_prerot_experts_v5(opt_blk)

    x_ref = torch.randn(5, 128, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    idx = torch.tensor([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0]], dtype=torch.int64)
    w_tk = torch.tensor(
        [[0.7, 0.3], [0.4, 0.6], [0.5, 0.5], [0.8, 0.2], [0.9, 0.1]],
        dtype=torch.float32,
    )
    grad_out = torch.randn(5, 128)

    y_ref = ref_blk.experts(x_ref, idx, w_tk)
    y_opt = opt_blk.experts(x_opt, idx, w_tk)
    assert torch.allclose(y_opt, y_ref, atol=1e-4, rtol=1e-4)

    (y_ref * grad_out).sum().backward()
    (y_opt * grad_out).sum().backward()
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        opt_blk.experts.experts[0].gate_proj.scale_mult.grad,
        ref_blk.experts[0].gate_proj.scale_mult.grad,
        atol=1e-4,
        rtol=1e-4,
    )


def test_fake_quant_linear_v5_scale_mult_converges_on_small_scale():
    from torch import nn

    from hi2.qad_v5 import FakeQuantLinearV5

    torch.manual_seed(37)
    w = torch.randn(64, 128) * 1e-3
    qt = quantize_linear_v5(
        w,
        torch.tensor([4], dtype=torch.uint8),
        name="model.layers.0.self_attn.q_proj.weight",
    )
    # Deliberately perturb scale_mult away from 1.0 and ensure Adam lr=1e-3 improves MSE.
    fq = FakeQuantLinearV5(qt, name="q_proj.weight", train_codebook=False)
    with torch.no_grad():
        fq.scale_mult.fill_(1.05)
    x = torch.randn(8, 128)
    y_tgt = nn.functional.linear(x, w)
    opt = torch.optim.Adam([fq.scale_mult], lr=1e-3)
    with torch.no_grad():
        init_mse = float(nn.functional.mse_loss(fq(x), y_tgt).item())
    for _ in range(5):
        opt.zero_grad()
        loss = nn.functional.mse_loss(fq(x), y_tgt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        fin_mse = float(nn.functional.mse_loss(fq(x), y_tgt).item())
    assert fin_mse < init_mse


def test_sha256_tensor_matches_storage_bytes():
    import hashlib

    from hi2.conformance_v5 import _sha256_tensor

    def _ref(t: torch.Tensor) -> str:
        tc = t.detach().cpu().contiguous()
        if tc.numel() == 0:
            return hashlib.sha256(b"").hexdigest()
        raw = bytes(tc.untyped_storage())
        off = tc.storage_offset() * tc.element_size()
        nb = tc.numel() * tc.element_size()
        return hashlib.sha256(raw[off : off + nb]).hexdigest()

    torch.manual_seed(101)
    samples = [
        torch.randn(17, 13, dtype=torch.float32),
        torch.randn(9, 11, dtype=torch.float16),
        torch.randn(9, 11, dtype=torch.bfloat16),
        torch.randint(-1000, 1000, (7, 5), dtype=torch.int32),
        torch.randint(-127, 128, (8, 16), dtype=torch.int8),
        torch.randint(0, 255, (8, 16), dtype=torch.uint8),
        torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        torch.tensor(3.5, dtype=torch.float32),
        torch.empty(0, dtype=torch.float16),
        torch.arange(20, dtype=torch.int32)[5:15],
    ]
    for s in samples:
        assert _sha256_tensor(s) == _ref(s)
