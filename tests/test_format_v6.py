# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Unit tests for HI2 v6.0 24-codec wire packing, tile containers, stacking, and CPU encoders."""

import struct

import pytest
import torch

from hi2.encode_v6 import (
    allocate_v6_codes,
    encode_matrix_v6,
    encode_u24_tiles_v6,
    prepare_hessian_bundle_v6,
)
from hi2.format_v6 import (
    CODES_V6,
    HI2V6Tensor,
    build_stack_v6,
    code_bpw_v6,
    code_spec_v6,
    code_words_v6,
    decode_tile_v6,
    decode_tiles_v6,
    dequantize_v6,
    from_tensors_v6,
    pack_plain6_tiles_v6,
    pack_plain7_tiles_v6,
    pack_plain8_tiles_v6,
    reference_linear_v6,
    select_v6_code_plan,
    split_stack_v6,
    tensor_bpw_v6,
    to_tensors_v6,
    unpack_i8_stored_v6,
    unpack_plain6_tiles_v6,
    unpack_plain7_tiles_v6,
    unpack_plain8_tiles_v6,
)
from hi2.streaming_v6 import _slice_v6_row_range


def test_code_registry_has_35_codecs():
    assert len(CODES_V6) == 35
    seen_ids = set()
    for spec in CODES_V6.values():
        assert code_spec_v6(spec.code_id) == spec
        assert code_spec_v6(spec.name) == spec
        assert code_words_v6(spec.code_id) == spec.n_words
        assert code_bpw_v6(spec.code_id) == pytest.approx(spec.n_words * 32.0 / 256.0)
        seen_ids.add(spec.code_id)
    assert seen_ids == set(range(35))


@pytest.mark.parametrize("profile", ["fast", "quality"])
@pytest.mark.parametrize(
    "bpw", [1.5, 2.0, 2.5, 2.9, 3.0, 3.25, 3.5, 4.0, 4.25, 5.0, 5.25, 6.0, 7.0, 8.0]
)
def test_select_v6_code_plan_monotone(profile, bpw):
    plan = select_v6_code_plan(bpw, profile=profile)
    assert plan["low_code"] in CODES_V6
    assert plan["high_code"] in CODES_V6
    assert 0.0 <= plan["high_frac"] <= 1.0
    assert plan["eff_code_bpw"] == pytest.approx(bpw)
    if bpw == 5.0:
        want = "u24_p3sum_f3" if profile == "fast" else "u24_p4sum_f3"
        assert plan["low_code"] == want
    if bpw == 6.0:
        want = "u24_p3sum_f4" if profile == "fast" else "u24_p4sum_f4"
        assert plan["low_code"] == want
    if bpw == 7.0:
        want_low = "u24_p3sum_f4" if profile == "fast" else "u24_p4sum_f4"
        assert plan["low_code"] == want_low
        assert plan["high_code"] == "plain8"
        assert plan["high_frac"] == pytest.approx(0.5)


def test_quality_plan_uses_coarse_trellis_at_2p5():
    # The quality ladder anchors 2.50 on the coarse kS=10 trellis, which beats
    # the 1-bit-fine fast code by ~1.2 dB of weight SQNR at the same 20 words.
    exact = select_v6_code_plan(2.5, profile="quality")
    assert exact["low_code"] == exact["high_code"] == "u24_tri_k2p5"
    assert exact["high_frac"] == 0.0

    # 2.35 interpolates 2.0 p3sum -> 2.5 tri (70% high), not 2.0 -> 2.75.
    # The 2.25 coarse anchor is registered but not wired in 6.1; it joins the
    # ladders with the `format_version: 6.2` gate.
    mix = select_v6_code_plan(2.35, profile="quality")
    assert mix["low_code"] == "u24_p3sum_k2"
    assert mix["high_code"] == "u24_tri_k2p5"
    assert mix["high_frac"] == pytest.approx(0.7)

    # The fast profile keeps the 2.65x-3.35x faster fine code.
    fast = select_v6_code_plan(2.5, profile="fast")
    assert fast["low_code"] == "u24_tri_f1_k2p5_d6"
    assert fast["high_frac"] == 0.0


def test_select_v6_code_plan_rejects_out_of_range():
    with pytest.raises(ValueError):
        select_v6_code_plan(1.4)
    with pytest.raises(ValueError):
        select_v6_code_plan(8.1)


@pytest.mark.parametrize(
    "code_id", [cid for cid in range(35) if code_spec_v6(cid).fam not in (5, 6, 7)]
)
def test_u24_scalar_vs_batch_decode_parity(code_id):
    spec = code_spec_v6(code_id)
    torch.manual_seed(6000 + code_id)
    n_tiles = 4
    raw = torch.randint(-(2**31), 2**31, (n_tiles, spec.n_words), dtype=torch.int32)
    cb3_a = torch.tensor([1, 3, 6, 9, 13, 18, 24, 31], dtype=torch.int8)
    cb3_b = torch.tensor([2, 5, 8, 12, 16, 21, 26, 31], dtype=torch.int8)

    flat = raw.reshape(-1)
    tile_off = torch.arange(0, n_tiles + 1, dtype=torch.int32) * spec.n_words
    tile_cid = torch.full((n_tiles,), code_id, dtype=torch.uint8)
    batched = decode_tiles_v6(
        flat,
        tile_off,
        tile_cid,
        rows=32,
        cols=32,
        cb3_a=cb3_a,
        cb3_b=cb3_b,
        strict=True,
    )
    for ti in range(n_tiles):
        r0 = (ti // 2) * 16
        c0 = (ti % 2) * 16
        raw_bytes = struct.pack(f"<{spec.n_words}i", *raw[ti].tolist())
        scalar = decode_tile_v6(
            spec.name,
            raw_bytes,
            cb3_a=tuple(cb3_a.tolist()),
            cb3_b=tuple(cb3_b.tolist()),
        )
        got = batched[r0 : r0 + 16, c0 : c0 + 16].reshape(-1).tolist()
        assert got == scalar


def test_plain6_pack_unpack_and_range_validation():
    torch.manual_seed(601)
    q = torch.randint(-31, 32, (2, 256), dtype=torch.int8)
    packed = pack_plain6_tiles_v6(q)
    assert packed.dtype == torch.int32
    assert packed.shape == (2, 48)
    got = unpack_plain6_tiles_v6(packed, strict=True)
    assert torch.equal(got, q)

    # Scalar conformance parity against decode_tile_v6("plain6", ...)
    for ti in range(2):
        raw_bytes = struct.pack("<48i", *packed[ti].tolist())
        assert q[ti].tolist() == decode_tile_v6("plain6", raw_bytes)

    bad = q.clone()
    bad[0, 0] = -32
    with pytest.raises(ValueError):
        pack_plain6_tiles_v6(bad)


def test_plain7_pack_unpack_and_neg64_rejected():
    torch.manual_seed(6015)
    q = torch.randint(-63, 64, (2, 256), dtype=torch.int8)
    packed = pack_plain7_tiles_v6(q)
    assert packed.dtype == torch.int32
    assert packed.shape == (2, 56)
    got = unpack_plain7_tiles_v6(packed, strict=True)
    assert torch.equal(got, q)
    for ti in range(2):
        raw_bytes = struct.pack("<56i", *packed[ti].tolist())
        assert q[ti].tolist() == decode_tile_v6("plain7", raw_bytes)
    bad = q.clone()
    bad[0, 17] = -64
    with pytest.raises(ValueError):
        pack_plain7_tiles_v6(bad)


def test_plain8_pack_unpack_and_neg128_rejected():
    torch.manual_seed(602)
    q = torch.randint(-127, 128, (2, 256), dtype=torch.int8)
    packed = pack_plain8_tiles_v6(q)
    assert packed.dtype == torch.int32
    assert packed.shape == (2, 64)
    got = unpack_plain8_tiles_v6(packed, strict=True)
    assert torch.equal(got, q)

    bad = q.clone()
    bad[0, 55] = -128
    with pytest.raises(ValueError):
        pack_plain8_tiles_v6(bad)


def test_v6_tensor_container_linear_and_stack_roundtrip():
    torch.manual_seed(603)
    w1 = torch.randn(32, 128) * 0.08
    w2 = torch.randn(32, 128) * 0.08
    t1 = encode_matrix_v6(w1, None, code_name="u24_tri_f1_k3_d3", rot_in=128)
    t2 = encode_matrix_v6(w2, None, code_name="plain6", rot_in=128)

    assert 3.0 <= tensor_bpw_v6(t1) <= 3.5
    assert 6.0 <= tensor_bpw_v6(t2) <= 6.5

    raw1 = to_tensors_v6(t1, "layer0.w")
    rt1 = from_tensors_v6(raw1, "layer0.w", rot_in=128, rot_out=1, outer_svh=True)
    assert torch.equal(dequantize_v6(t1), dequantize_v6(rt1))

    x = torch.randn(2, 5, 128) * 0.5
    y_a16 = reference_linear_v6(x, t1, mode="a16")
    y_a8 = reference_linear_v6(x, t1, mode="a8_pertok")
    assert y_a16.shape == (2, 5, 32)
    assert y_a8.shape == (2, 5, 32)
    assert torch.isfinite(y_a8).all()
    assert (y_a16 - y_a8).abs().mean().item() < 0.05

    stacked = build_stack_v6([[t1], [t2]])
    split = split_stack_v6(stacked, 1, rot_in=128, rot_out=1, outer_svh=True)
    assert len(split) == 2
    assert isinstance(split[0][0], HI2V6Tensor)
    assert torch.equal(dequantize_v6(t1), dequantize_v6(split[0][0]))
    assert torch.equal(dequantize_v6(t2), dequantize_v6(split[1][0]))


@pytest.mark.parametrize(
    "code_name",
    [
        "u24_tri_k2",
        "u24_p3sum_k2",
        "u24_tri_f1_k3_d3",
        "u24_p4sum_k4p25",
        "u24_p3sum_f3",
        "u24_p4sum_f4",
        "u24_p3sum_f5",
        "plain6",
        "plain7",
        "plain8",
    ],
)
def test_encode_matrix_v6_calibrated_and_nearest_modes(code_name):
    torch.manual_seed(604 + hash(code_name) % 100)
    w = torch.randn(32, 128) * 0.05
    x = torch.randn(64, 128)
    h = x.double().T @ x.double()
    spec = code_spec_v6(code_name)
    if spec.hip_mode_id > 0:
        targets = torch.randn(3, 256) * spec.sigma_c
        q_i8, words = encode_u24_tiles_v6(spec, targets)
        assert q_i8.shape == (3, 256)
        assert words.shape == (3, spec.n_words)

    t_cal = encode_matrix_v6(w, h, code_name=code_name, rot_in=128)
    prep = prepare_hessian_bundle_v6(h, damp_frac=0.01)
    t_prep = encode_matrix_v6(
        w, None, code_name=code_name, rot_in=128, prepared_hess=prep
    )
    assert torch.equal(t_cal.codes, t_prep.codes)
    assert torch.allclose(t_cal.row_scale, t_prep.row_scale, atol=1e-6)
    t_near = encode_matrix_v6(w, None, code_name=code_name, rot_in=128)
    rel_err_cal = (dequantize_v6(t_cal) - w).pow(2).mean().sqrt() / w.std()
    rel_err_near = (dequantize_v6(t_near) - w).pow(2).mean().sqrt() / w.std()
    assert rel_err_cal < 0.55
    assert rel_err_near < 0.55


def test_slice_v6_row_range_stacked_parity():
    torch.manual_seed(609)
    w = torch.randn(64, 128) * 0.05
    x = torch.randn(48, 128)
    h = x.double().T @ x.double()
    prep = prepare_hessian_bundle_v6(h, damp_frac=0.01)
    qt_full = encode_matrix_v6(
        w, None, code_name="u24_tri_f2_k4_d2", rot_in=128, prepared_hess=prep
    )
    qt_top = _slice_v6_row_range(qt_full, 0, 32)
    qt_bot = _slice_v6_row_range(qt_full, 32, 64)
    assert torch.equal(
        unpack_i8_stored_v6(qt_full),
        torch.cat([unpack_i8_stored_v6(qt_top), unpack_i8_stored_v6(qt_bot)], dim=0),
    )
    assert torch.equal(
        qt_full.row_scale,
        torch.cat([qt_top.row_scale, qt_bot.row_scale], dim=0),
    )
    w_rec = torch.cat([dequantize_v6(qt_top), dequantize_v6(qt_bot)], dim=0)
    assert torch.allclose(dequantize_v6(qt_full), w_rec, atol=1e-6, rtol=1e-6)


def test_allocate_v6_codes_mixed_tile_plan():
    tile_ids = allocate_v6_codes(
        torch.randn(64, 128), None, target_bpw=3.0, profile="fast"
    )
    assert tile_ids.shape == (4, 8)
    assert tile_ids.dtype == torch.uint8
    assert set(tile_ids.unique().tolist()).issubset(set(range(35)))


@pytest.mark.parametrize("code_name", ["u24_tri_f1_k3_d3", "plain6", "plain8"])
@pytest.mark.parametrize("rot_out", [1, 128])
def test_encode_matrix_v61_blk128_roundtrip_and_linear_parity(code_name, rot_out):
    torch.manual_seed(610 + hash(code_name) % 100 + rot_out)
    r, k = 128, 256
    # Construct weights with strong per-128-K block scale contrast (4x across blocks)
    w_raw = torch.randn(r, k) * 0.04
    w_raw[:, 128:] *= 4.0
    x = torch.randn(16, k)
    h = x.double().T @ x.double()

    qt = encode_matrix_v6(
        w_raw,
        h,
        code_name=code_name,
        rot_in=128,
        rot_out=rot_out,
        blk_k=128,
    )
    assert qt.blk_k == 128
    assert qt.blk_scale is not None
    assert qt.blk_scale.dtype == torch.float16
    assert qt.blk_scale.shape == (r, 2)
    assert (qt.blk_scale[:, 1] > qt.blk_scale[:, 0]).all()

    raw = to_tensors_v6(qt, "blk.w")
    assert "blk.w.hi2v6_blk_scale" in raw
    rt = from_tensors_v6(raw, "blk.w", rot_in=128, rot_out=rot_out, outer_svh=True)
    assert rt.blk_k == 128
    assert torch.equal(dequantize_v6(qt), dequantize_v6(rt))

    stacked = build_stack_v6([[qt], [qt]])
    assert "blk_scale" in stacked
    split = split_stack_v6(stacked, 1, rot_in=128, rot_out=rot_out, outer_svh=True)
    assert split[0][0].blk_k == 128
    assert torch.equal(dequantize_v6(qt), dequantize_v6(split[1][0]))

    qt_top = _slice_v6_row_range(qt, 0, r)
    assert qt_top.blk_k == 128 and qt_top.blk_scale is not None

    w_rec = dequantize_v6(qt, dtype=torch.float64)
    y_true = x.double() @ w_rec.T
    y_a16 = reference_linear_v6(x, qt, mode="a16")
    y_a8 = reference_linear_v6(x, qt, mode="a8_pertok")
    assert (y_a16 - y_true).abs().max().item() < 5e-2
    assert (y_a8 - y_true).abs().max().item() < 0.8

    # Verify blk128 strictly beats blk_k=None on dynamic-range-skewed inputs
    qt_v60 = encode_matrix_v6(
        w_raw, h, code_name=code_name, rot_in=128, rot_out=rot_out, blk_k=None
    )
    err_v61 = float((dequantize_v6(qt) - w_raw).pow(2).mean().item())
    err_v60 = float((dequantize_v6(qt_v60) - w_raw).pow(2).mean().item())
    assert err_v61 < err_v60


def test_v61_blk128_rotout128_outer_svh_reconstruction() -> None:
    """Regression: rot_out=128 + outer_svh + blk_k=128 must match dequantize_v6 scaling."""
    g = torch.Generator(device="cpu").manual_seed(77)
    r, k = 128, 256
    w = torch.randn((r, k), generator=g, dtype=torch.float32) * 0.05
    row_mult = torch.exp(torch.linspace(-1.5, 1.5, r)).unsqueeze(1)
    w = w * row_mult
    w[:, 128:] *= 12.0
    h = torch.eye(k, dtype=torch.float32)
    qt = encode_matrix_v6(
        w,
        h,
        code_name="u24_tri_f1_k3",
        rot_in=128,
        rot_out=128,
        outer_svh=True,
        blk_k=128,
    )
    w_rec = dequantize_v6(qt)
    rel_l2 = float(((w_rec - w).pow(2).sum() / w.pow(2).sum()).sqrt().item())
    assert rel_l2 < 0.25, f"rot_out=128 blk_k=128 rel_l2={rel_l2:.4f} too large"


def test_v63_slim_wire_roundtrip_and_bytes() -> None:
    """v6.3: per-strip code ids, tile_off derived, wire bytes exclude tile_off."""
    from hi2.format_v6 import (
        TILE_H_V6,
        TILE_W_V6,
        HI2V6Tensor,
        code_spec_v6,
        from_tensors_v6,
        tensor_nbytes_v6,
        to_tensors_v6,
    )

    r, k = 32, 128
    n_rt, n_kt = r // TILE_H_V6, k // TILE_W_V6
    spec = code_spec_v6(2)  # u24_tri_k2p5
    words = n_rt * n_kt * spec.n_words
    t = HI2V6Tensor(
        codes=torch.zeros(words, dtype=torch.int32),
        tile_off=(torch.arange(n_rt * n_kt + 1, dtype=torch.int32) * spec.n_words),
        tile_code_id=torch.full((n_rt * n_kt,), 2, dtype=torch.uint8),
        row_scale=torch.ones(r, dtype=torch.float32),
        shape=(r, k),
    )
    out = to_tensors_v6(t, "x", slim=True)
    assert "x.hi2v6_tile_off" not in out
    assert out["x.hi2v6_tile_code_id"].numel() == n_rt
    back = from_tensors_v6(out, "x")
    assert back.slim
    assert back.tile_code_id.numel() == n_rt * n_kt
    assert int(back.tile_off[-1]) == words
    assert tensor_nbytes_v6(back) == words * 4 + n_rt + r * 4


def test_plan_codec_names_covers_2_to_8_continuously() -> None:
    from hi2.encode_v6 import plan_codec_names
    from hi2.format_v6 import code_spec_v6

    for t in (2.0, 2.3, 2.5, 2.67, 3.0, 3.42, 4.0, 4.5, 5.5, 6.0, 7.0, 7.5, 8.0):
        names = plan_codec_names(t)
        assert 1 <= len(names) <= 8, (t, names)
        b = [code_spec_v6(n).bpw for n in names]
        assert min(b) <= t + 1e-9 and max(b) >= t - 1e-9, (t, names)
    assert plan_codec_names(8.0) == ("plain8",)
    low = plan_codec_names(2.3)
    assert any(code_spec_v6(n).bpw == 2.0 for n in low)
    assert any(code_spec_v6(n).bpw == 2.5 for n in low)
