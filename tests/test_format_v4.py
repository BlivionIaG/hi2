# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project

import pytest
import torch

from hi2.encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    quantize_linear_v4,
    transform_sigma_v4,
)
from hi2.format import unpack_codes
from hi2.format_v4 import (
    SEED_COL,
    TILE,
    assemble_v4,
    build_stack_v4,
    codebook_fp16,
    codebook_mag_fp16,
    dequantize_v4,
    from_tensors_v4,
    pack_codes_v4,
    reference_linear_v4,
    split_stack_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
    to_tensors_v4,
    unpack_codes_v4,
)
from hi2.transform import hadamard, rademacher


@pytest.mark.parametrize("nbits", [2, 3, 4])
def test_pack_unpack_v4_round_trip(nbits):
    g = torch.Generator().manual_seed(100 + nbits)
    codes = torch.randint(0, 1 << nbits, (5, 128), dtype=torch.uint8, generator=g)
    if nbits == 3:
        # Code 0 at index 31 forces sign bit 31 = 1 in w2 (signed int32 MSB edge case).
        codes[:, 31] = 0
        codes[:, 63] = 3
        codes[:, 0] = 7
    packed = pack_codes_v4(codes, nbits)
    assert packed.dtype is torch.int32
    assert packed.shape == (5, (128 * nbits) // 32)
    unpacked = unpack_codes_v4(packed, nbits)
    assert torch.equal(unpacked, codes.to(torch.int64))


@pytest.mark.parametrize("kind", ["gauss_lm", "uniform_sym"])
def test_int3_wire_format_is_sign_magnitude_and_bit_exact_with_mag_lut(kind):
    # First 8 entries cover every logical code 0..7; weight 31 is negative to exercise bit 31.
    codes = torch.zeros(1, 32, dtype=torch.uint8)
    codes[0, :8] = torch.arange(8, dtype=torch.uint8)
    codes[0, 31] = 3  # -m0
    packed = pack_codes_v4(codes, 3)  # [1, 3]
    w0, w1, w2 = packed[0, 0], packed[0, 1], int(packed[0, 2].item()) & 0xFFFFFFFF

    # Check exact wire layout: codes 0..3 -> mag [3,2,1,0], sign=1; 4..7 -> mag [0,1,2,3], sign=0
    mag = torch.cat(
        [unpack_codes(w0.reshape(1, 1), 2), unpack_codes(w1.reshape(1, 1), 2)], dim=-1
    )[0]
    assert mag[:8].tolist() == [3, 2, 1, 0, 0, 1, 2, 3]
    assert mag[31].item() == 0
    assert (w2 & 0xFF) == 0b00001111
    assert ((w2 >> 31) & 1) == 1

    # Hardware-equivalent decode: 4-entry fp16 magnitude LUT + IEEE-754 sign bit XOR (0x8000)
    mag_lut_u16 = codebook_mag_fp16(3, kind).view(torch.uint16).to(torch.int64)
    sign_bits = torch.tensor([(w2 >> i) & 1 for i in range(32)], dtype=torch.int64)
    hw_u16 = (mag_lut_u16[mag] ^ (sign_bits << 15)).to(torch.uint16)
    ref_u16 = codebook_fp16(3, kind)[unpack_codes_v4(packed, 3)[0]].view(torch.uint16)
    assert torch.equal(hw_u16, ref_u16)


@pytest.mark.parametrize("codebook", ["gauss_lm", "uniform_sym"])
@pytest.mark.parametrize("with_smooth", [False, True])
def test_v4_container_serialize_and_reference_linear(codebook, with_smooth):
    g = torch.Generator().manual_seed(200)
    r, k = 12, 256
    w = torch.randn(r, k, generator=g)
    row_nbits = torch.tensor([2, 3, 4] * 4, dtype=torch.uint8)
    col_scale = torch.linspace(0.5, 1.5, k).to(torch.float16) if with_smooth else None
    t = quantize_linear_v4(
        w, row_nbits, codebook=codebook, col_scale=col_scale, col_off=128
    )

    # Serialization round-trip
    sd = to_tensors_v4(t, "layer0.proj")
    t2 = from_tensors_v4(
        sd, "layer0.proj", codebook=codebook, col_seed=SEED_COL, col_off=128
    )
    assert torch.equal(t2.codes, t.codes)
    assert torch.equal(t2.code_off, t.code_off)
    assert torch.equal(t2.row_scale, t.row_scale)
    assert torch.equal(t2.row_nbits, t.row_nbits)
    assert t2.shape == (r, k)

    # Exact linear equivalence against dequantize_v4
    x = torch.randn(3, k, generator=g)
    ref = x.double() @ dequantize_v4(t2).T
    got = reference_linear_v4(x, t2)
    assert torch.allclose(got, ref, atol=1e-9, rtol=1e-9)

    # Bit & byte accounting
    expected_bpw = (
        (row_nbits.to(torch.float64) * k + 16.0).sum().item()
        + r * 2  # 3 widths -> ceil(log2(3)) = 2 bits/row
        + (16 * k if with_smooth else 0)
    ) / (r * k)
    assert tensor_bpw_v4(t2) == pytest.approx(expected_bpw, rel=1e-12)
    expected_bytes = (
        t2.codes.numel() * 4
        + t2.code_off.numel() * 4
        + t2.row_scale.numel() * 2
        + t2.row_nbits.numel() * 1
        + (t2.col_scale.numel() * 2 if with_smooth else 0)
    )
    assert tensor_nbytes_v4(t2) == expected_bytes


def test_build_and_split_stack_v4_round_trip():
    g = torch.Generator().manual_seed(300)
    experts = []
    for _e in range(3):
        cs = torch.linspace(0.8, 1.2, 128).to(torch.float16)
        p0 = quantize_linear_v4(
            torch.randn(8, 128, generator=g),
            torch.tensor([2, 3, 4, 2, 3, 4, 2, 3], dtype=torch.uint8),
            col_scale=cs,
        )
        p1 = quantize_linear_v4(
            torch.randn(8, 128, generator=g),
            torch.tensor([4, 3, 2, 4, 3, 2, 4, 3], dtype=torch.uint8),
            col_scale=cs,
        )
        experts.append([p0, p1])

    stacked = build_stack_v4(experts)
    restored = split_stack_v4(stacked, nparts=2)
    assert len(restored) == 3
    for e in range(3):
        for p in range(2):
            assert torch.equal(restored[e][p].codes, experts[e][p].codes)
            assert torch.equal(restored[e][p].row_scale, experts[e][p].row_scale)
            assert torch.equal(restored[e][p].row_nbits, experts[e][p].row_nbits)
            assert torch.allclose(
                dequantize_v4(restored[e][p]), dequantize_v4(experts[e][p])
            )


def test_transform_sigma_v4_matches_explicit_matrix():
    g = torch.Generator().manual_seed(400)
    k = 256
    x = torch.randn(64, k, dtype=torch.float64, generator=g)
    sigma = x.T @ x / x.shape[0]
    cs = torch.linspace(0.6, 1.4, k).to(torch.float16)

    # Explicit block-diagonal T = diag(H_128 D_R_strip) diag(1 / cs)
    h128 = hadamard(TILE, dtype=torch.float64)
    blocks = []
    for c0 in range(0, k, TILE):
        dr = rademacher(TILE, SEED_COL, offset=128 + c0)
        blocks.append(h128 * dr[None, :])
    t_rot = torch.block_diag(*blocks)
    t_full = t_rot / cs.double()[None, :]
    want = t_full @ sigma @ t_full.T

    got64 = transform_sigma_v4(sigma, col_scale=cs, col_off=128)
    assert torch.allclose(got64, want, atol=1e-11, rtol=1e-11)
    got32 = transform_sigma_v4(sigma.float(), col_scale=cs, col_off=128)
    assert torch.allclose(got32.double(), want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nbits", [2, 3, 4])
def test_gptq_v4_beats_nearest_on_correlated_activations(nbits):
    g = torch.Generator().manual_seed(500 + nbits)
    r, k = 16, 128
    # Strongly correlated activations across columns so off-diagonal Hessian compensation matters
    z = torch.randn(512, k, generator=g)
    mix = torch.tril(torch.randn(k, k, generator=g) * 0.25 + torch.eye(k))
    x = z @ mix.T
    sigma = (x.T @ x) / x.shape[0]
    w = torch.randn(r, k, generator=g)
    t = quantize_linear_v4(w, torch.full((r,), nbits, dtype=torch.uint8), sigma=None)
    t_gptq = quantize_linear_v4(
        w, torch.full((r,), nbits, dtype=torch.uint8), sigma=sigma, damp=0.01
    )

    err_near = float(
        ((x.double() @ dequantize_v4(t).T) - (x.double() @ w.double().T)).pow(2).sum()
    )
    err_gptq = float(
        ((x.double() @ dequantize_v4(t_gptq).T) - (x.double() @ w.double().T))
        .pow(2)
        .sum()
    )
    assert err_gptq < err_near

    # Also verify act_order perm path produces finite lower error than nearest
    t_act = quantize_linear_v4(
        w,
        torch.full((r,), nbits, dtype=torch.uint8),
        sigma=sigma,
        damp=0.01,
        act_order=True,
    )
    err_act = float(
        ((x.double() @ dequantize_v4(t_act).T) - (x.double() @ w.double().T))
        .pow(2)
        .sum()
    )
    assert err_act < err_near


def test_allocate_global_v4_targets_bpw_and_orders_errors():
    k = 256
    r = 12
    # Rows 0..5 have 10x larger error than rows 6..11
    sse = torch.tensor(
        [
            [100.0] * 6 + [1.0] * 6,
            [25.0] * 6 + [0.25] * 6,
            [4.0] * 6 + [0.04] * 6,
        ],
        dtype=torch.float32,
    )
    tbl = TensorTableV4(
        name="t0",
        shape=(r, k),
        sse=sse,
        candidates=[2, 3, 4],
        energy=1000.0,
        n_tokens=100,
    )
    for target in (3.0, 3.5, 4.0):
        alloc = allocate_global_v4([tbl], target_bpw=target)
        assert alloc.feasible
        assert alloc.bpw <= target + 1e-6
        picks = alloc.picks["t0"]
        # High-error first half should receive >= bits of low-error second half
        assert float(picks[:6].float().mean()) >= float(picks[6:].float().mean())


def test_export_and_verify_v4_safetensors_round_trip(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    g = torch.Generator().manual_seed(600)
    w_lin = torch.randn(8, 128, dtype=torch.bfloat16, generator=g)
    w_norm = torch.randn(128, dtype=torch.bfloat16, generator=g)
    save_file(
        {"model.layers.0.proj.weight": w_lin, "model.layers.0.norm.weight": w_norm},
        str(src / "model.safetensors"),
    )
    (src / "config.json").write_text('{"model_type": "dummy"}\n')

    qt = quantize_linear_v4(
        w_lin.float(),
        torch.tensor([2, 3, 4, 3, 2, 3, 4, 3], dtype=torch.uint8),
        codebook="gauss_lm",
    )
    out = dict(to_tensors_v4(qt, "model.layers.0.proj"))
    out["model.layers.0.norm.weight"] = w_norm
    save_file(out, str(dst / "model.safetensors"))

    with safe_open(dst / "model.safetensors", framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "model.layers.0.norm.weight" in keys
        assert torch.equal(f.get_tensor("model.layers.0.norm.weight"), w_norm)
        loaded = {k: f.get_tensor(k) for k in keys if ".hi2v4_" in k}
        qt2 = from_tensors_v4(loaded, "model.layers.0.proj", codebook="gauss_lm")

    x = torch.randn(3, 128, dtype=torch.float64, generator=g)
    assert torch.allclose(
        reference_linear_v4(x, qt2), x @ dequantize_v4(qt2).T, atol=1e-9
    )
    assert torch.equal(qt2.codes, qt.codes)


def test_codebook_tables_roundtrip_and_gptq_refine():
    from hi2.format_v4 import codebook_fp16, tensor_nbytes_v4

    g = torch.Generator().manual_seed(701)
    r, k = 16, 128
    z = torch.randn(256, k, generator=g)
    mix = torch.tril(torch.randn(k, k, generator=g) * 0.2 + torch.eye(k))
    x = z @ mix.T
    sigma = (x.T @ x) / x.shape[0]
    w = torch.randn(r, k, generator=g)

    qt0 = quantize_linear_v4(
        w, torch.full((r,), 3, dtype=torch.uint8), sigma=sigma, refine_passes=0
    )
    qt2 = quantize_linear_v4(
        w, torch.full((r,), 3, dtype=torch.uint8), sigma=sigma, refine_passes=2
    )
    e0 = float(
        ((x.double() @ dequantize_v4(qt0).T) - (x.double() @ w.double().T)).pow(2).sum()
    )
    e2 = float(
        ((x.double() @ dequantize_v4(qt2).T) - (x.double() @ w.double().T)).pow(2).sum()
    )
    assert e2 <= e0 + 1e-6

    cb2 = codebook_fp16(2, "gauss_lm") * 1.07
    cb3_pos = torch.tensor([0.22, 0.72, 1.31, 2.11], dtype=torch.float16)
    cb3 = torch.cat([-cb3_pos.flip(0), cb3_pos])
    cbt = {2: cb2, 3: cb3}
    qt_custom = assemble_v4(
        [
            (
                torch.arange(0, 8),
                torch.zeros(8, k, dtype=torch.uint8),
                torch.ones(8, dtype=torch.float16),
            ),
            (
                torch.arange(8, 16),
                torch.ones(8, k, dtype=torch.uint8) * 5,
                torch.ones(8, dtype=torch.float16) * 0.5,
            ),
        ],
        row_nbits=torch.tensor([2] * 8 + [3] * 8, dtype=torch.uint8),
        k=k,
        codebook_tables=cbt,
    )
    assert tensor_nbytes_v4(qt_custom) > tensor_nbytes_v4(
        assemble_v4(
            [
                (
                    torch.arange(0, 8),
                    torch.zeros(8, k, dtype=torch.uint8),
                    torch.ones(8, dtype=torch.float16),
                ),
                (
                    torch.arange(8, 16),
                    torch.ones(8, k, dtype=torch.uint8) * 5,
                    torch.ones(8, dtype=torch.float16) * 0.5,
                ),
            ],
            row_nbits=torch.tensor([2] * 8 + [3] * 8, dtype=torch.uint8),
            k=k,
        )
    )
    d = to_tensors_v4(qt_custom, "m.layers.0.proj")
    assert "m.layers.0.proj.hi2v4_cb2" in d and "m.layers.0.proj.hi2v4_cb3" in d
    qt_rt = from_tensors_v4(d, "m.layers.0.proj")
    assert qt_rt.codebook_tables is not None
    assert torch.equal(qt_rt.codebook_tables[2], cb2)
    assert torch.equal(qt_rt.codebook_tables[3], cb3)
    assert torch.allclose(dequantize_v4(qt_rt), dequantize_v4(qt_custom), atol=1e-12)
