# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v6.0 normative conformance suite, ``--plant-fault`` negative controls,
and SHA-256 tensor integrity verification.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import torch

from .conformance_v5 import (
    MANIFEST_FILENAME,
    _sha256_file,
    _sha256_tensor,
    verify_sha256_manifest,
    xorshift32_codes,
    xorshift32_float,
)
from .format_v6 import (
    CODES_V6,
    DEFAULT_CB3_A,
    DEFAULT_CB3_B,
    FORMAT_VERSION_V61,
    SUPPORTED_ROT_IN_V6,
    SUPPORTED_V6_VERSIONS,
    HI2V6Tensor,
    build_stack_v6,
    code_spec_v6,
    decode_tile_v6,
    decode_tiles_v6,
    dequantize_v6,
    pack_plain6_tiles_v6,
    pack_plain7_tiles_v6,
    pack_plain8_tiles_v6,
    reference_linear_v6,
    split_stack_v6,
    unpack_plain6_tiles_v6,
    unpack_plain7_tiles_v6,
    unpack_plain8_tiles_v6,
)
from .runtime import atomic_json
from .transform import SEED_COL, SEED_ROW, rot_1d, rot_rows_1d

PLANT_FAULT_MODES_V6 = (
    "payload_bit",
    "fine_word",
    "scale_byte",
    "blk_scale_byte",
    "header_rot_in",
    "header_rot_out",
    "tile_code_id",
    "cb3_byte",
    "plain6_bit",
)

# Canonical 256-weight conformance vectors from docs/format-spec-v6.md §3.2
CONFORMANCE_VECTORS_V6: dict[str, tuple[int, list[int], str]] = {
    "u24_tri_k1p5": (48, [9, -7, 0, 0, 5, -4, -12, -1], "ac1e0572f3861b42"),
    "u24_tri_k2": (64, [-3, 7, 3, 4, 0, -6, 2, 1], "52aa85572bd6d815"),
    "u24_tri_k2p5": (80, [-7, 1, 13, -5, 2, -1, -7, 4], "af8f8421fa1d2983"),
    "u24_tri_f1_k2p5": (80, [13, -11, 4, -4, 9, -8, -16, 3], "145bc56c71b4d51a"),
    "u24_tri_f1_k2p5_d6": (80, [15, -13, 6, -6, 11, -10, -18, 5], "24828e5aec149932"),
    "u24_tri_f1_k2p75_d4": (88, [-6, -1, 8, -7, 8, -12, 6, 1], "934fdeda7cc747ed"),
    "u24_tri_f1_k3_d3": (96, [0, 4, 6, 1, 3, -9, -1, 4], "23ef2317e0901688"),
    "u24_tri_f1_k3": (96, [3, 1, 9, -2, 6, -12, -4, 7], "770bf811d8291f78"),
    "u24_tri_k3": (96, [12, -4, 6, 9, 3, 9, -5, -8], "25556a9638f9285f"),
    "u24_tri_f2_k4_d2": (128, [3, 1, 1, 6, 2, -12, 0, 3], "1a950769c30e8434"),
    "u24_tri_f2_k4p25_d2": (136, [0, -4, -8, 12, -5, 11, -6, -4], "6043bbb6b0ba4de4"),
    "u24_ih4s_k3p5_d3": (112, [15, -3, 15, -8, 4, -12, 6, 8], "033fed9425098676"),
    "u24_ih4s_k3p5": (112, [18, -6, 14, -7, 5, -15, 5, 9], "ad7b35b9143e64bd"),
    "u24_q2z_k4": (128, [0, 2, 6, -7, -3, -9, 7, 2], "d31a9430142d0a40"),
    "u24_p3sum_k2": (64, [-21, 39, 25, -31, -15, -19, 25, 2], "c1b9507830961001"),
    "u24_p3sum_k2p75": (88, [-17, -57, 2, -41, 14, -15, 17, -33], "6d03e0a039f15d42"),
    "u24_p3sum_k3": (96, [-1, 19, 45, -51, 5, -39, 5, 22], "2c2f992c43aaa37b"),
    "u24_p3sum_k3p25": (104, [24, -57, 40, -27, 1, 17, -43, 65], "5a6a7b3427b47734"),
    "u24_p3sum_k3p75": (120, [-3, -71, -24, -15, -32, 11, 63, -79], "9a6bfaf8a0543caf"),
    "u24_p4sum_k3": (96, [-6, 35, 55, -50, 3, -40, 17, 21], "78f1cc447ab39488"),
    "u24_p4sum_k3p25": (104, [19, -72, 49, -17, -3, 19, -60, 84], "ef8702dc31b044b8"),
    "u24_p4sum_k4p25": (136, [33, -86, 23, 9, -49, 45, -14, 38], "cce9b77be6282926"),
    "plain6": (192, [-21, 16, -11, 26, 28, -16, 5, 25], "5f6e3a4eeb462ae4"),
    "plain8": (256, [11, 48, 85, 122, -97, -60, -23, 14], "d343deca35b6990f"),
    "u24_p3sum_f3": (160, [-27, 15, 31, -43, -33, -7, 13, 20], "2140be4f2253a30f"),
    "u24_p4sum_f3": (160, [-34, 23, 43, -46, -41, -4, 21, 25], "8cf88a1ef9a8bf08"),
    "u24_p3sum_f3_k5p25": (168, [4, -75, 36, -26, -6, 36, -16, 62], "288356f92c63f0a2"),
    "u24_p4sum_f3_k5p25": (
        168,
        [-5, -88, 41, -17, -3, 27, -20, 68],
        "f6ed01b499d707ff",
    ),
    "u24_p3sum_f4": (192, [-12, 15, 16, -25, -27, -22, 28, 11], "1714b5d2d1867f58"),
    "u24_p4sum_f4": (192, [-14, 23, 23, -22, -33, -24, 41, 13], "29b26d1b8709d769"),
    "u24_p3sum_f5": (224, [-42, 59, 48, -27, -3, -54, 30, 12], "17f73364830504d6"),
    "u24_p4sum_f5": (224, [-36, 55, 45, -10, 3, -46, 29, 11], "b74cb219368884c5"),
    "plain7": (224, [-53, -16, 21, 58, -2, -56, 18, -36], "9c143510dc16532c"),
}


def write_sha256_manifest_v6(
    ckpt_dir: Path, *, format_version: str = FORMAT_VERSION_V61
) -> Path:
    """Write ``tensor_sha256_manifest.json`` for every v6 tensor and metadata file."""
    from safetensors import safe_open

    from .checkpoint import weight_map

    ckpt_dir = Path(ckpt_dir)
    wmap = weight_map(ckpt_dir)
    tensors_meta: dict[str, dict] = {}
    for shard in sorted(set(wmap.values())):
        with safe_open(ckpt_dir / shard, framework="pt", device="cpu") as f:
            for name in sorted(f.keys()):  # noqa: SIM118
                ten = f.get_tensor(name)
                tensors_meta[name] = {
                    "shard": shard,
                    "dtype": str(ten.dtype).removeprefix("torch."),
                    "shape": list(ten.shape),
                    "nbytes": int(ten.numel() * ten.element_size()),
                    "sha256": _sha256_tensor(ten),
                }

    aux_digests: dict[str, str] = {}
    for fname in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
    ):
        p = ckpt_dir / fname
        if p.is_file():
            aux_digests[fname] = _sha256_file(p)

    payload = {
        "manifest_version": 1,
        "format_version": format_version,
        "tensor_count": len(tensors_meta),
        "files": aux_digests,
        "tensors": tensors_meta,
    }
    out_path = ckpt_dir / MANIFEST_FILENAME
    atomic_json(out_path, payload)
    return out_path


def _verify_golden_vectors_v6(*, plant_fault: str | None = None) -> dict:
    vector_digests: dict[str, str] = {}
    for code_name, (nbytes, first8, want_dig) in CONFORMANCE_VECTORS_V6.items():
        spec = code_spec_v6(code_name)
        raw = bytes((37 * j + 11) & 0xFF for j in range(nbytes))
        words_i32 = torch.tensor(
            list(struct.unpack(f"<{spec.n_words}i", raw)), dtype=torch.int32
        )
        if plant_fault == "payload_bit" and code_name == "u24_tri_k2":
            words_i32[0] ^= 1
            raw = words_i32.numpy().tobytes()
        if plant_fault == "fine_word" and code_name == "u24_tri_f1_k3":
            words_i32[-1] ^= 1
            raw = words_i32.numpy().tobytes()

        vals = decode_tile_v6(code_name, raw)
        got_dig = hashlib.sha256(struct.pack("<256b", *vals)).hexdigest()[:16]
        if vals[:8] != first8 or got_dig != want_dig:
            raise ValueError(
                f"conformance vector mismatch for {code_name}: "
                f"got {(vals[:8], got_dig)}, expected {(first8, want_dig)}"
            )
        # Verify vectorized PyTorch decoder matches scalar reference bit-for-bit.
        t_off = torch.tensor([0, spec.n_words], dtype=torch.int32)
        t_cid = torch.tensor([spec.code_id], dtype=torch.uint8)
        pt_dec = decode_tiles_v6(words_i32, t_off, t_cid, 16, 16, strict=False).reshape(
            -1
        )
        if not torch.equal(pt_dec, torch.tensor(vals, dtype=torch.int8)):
            raise ValueError(
                f"PyTorch decode_tiles_v6 mismatch vs Python ref on {code_name}"
            )
        vector_digests[code_name] = got_dig

    # Verify plain6 pack/unpack roundtrip and strict zero/range enforcement.
    src_p6 = (xorshift32_codes((8, 256), 63, seed=0x6060) - 31).to(torch.int8)
    packed_p6 = pack_plain6_tiles_v6(src_p6)
    if plant_fault == "plain6_bit":
        packed_p6 = packed_p6.clone()
        packed_p6[0, 0] ^= 1
    got_p6 = unpack_plain6_tiles_v6(packed_p6, strict=True)
    if not torch.equal(got_p6, src_p6):
        raise ValueError("plain6 roundtrip mismatch")

    bad_p6 = torch.full((1, 256), -32, dtype=torch.int8)
    try:
        pack_plain6_tiles_v6(bad_p6)
    except ValueError:
        pass
    else:
        raise ValueError("plain6 failed to reject -32")

    # Verify plain7 pack/unpack roundtrip and strict zero/range enforcement.
    src_p7 = (xorshift32_codes((6, 256), 127, seed=0x7070) - 63).to(torch.int8)
    packed_p7 = pack_plain7_tiles_v6(src_p7)
    got_p7 = unpack_plain7_tiles_v6(packed_p7, strict=True)
    if not torch.equal(got_p7, src_p7):
        raise ValueError("plain7 roundtrip mismatch")
    bad_p7 = torch.full((1, 256), -64, dtype=torch.int8)
    try:
        pack_plain7_tiles_v6(bad_p7)
    except ValueError:
        pass
    else:
        raise ValueError("plain7 failed to reject -64")

    # Verify plain8 roundtrip and -128 rejection.
    src_p8 = xorshift32_codes((4, 256), 255, signed_sym=True, seed=0x8080)
    if not torch.equal(unpack_plain8_tiles_v6(pack_plain8_tiles_v6(src_p8)), src_p8):
        raise ValueError("plain8 roundtrip mismatch")
    bad_p8 = torch.full((1, 256), -128, dtype=torch.int8)
    try:
        pack_plain8_tiles_v6(bad_p8)
    except ValueError:
        pass
    else:
        raise ValueError("plain8 failed to reject -128")

    # Verify outer_svh + rot_in/rot_out + A8 pertok vs A16 parity + cb3 fault check.
    for rot_in in SUPPORTED_ROT_IN_V6:
        r, k = 128, max(512, rot_in)
        w = xorshift32_float((r, k), seed=0x900 + rot_in)
        rot_out = 128 if rot_in == 128 else 1
        svh = w.std(dim=1).clamp_min(1e-6)
        w_n = rot_1d(w / svh[:, None], col_seed=SEED_COL, tile=rot_in)
        if rot_out > 1:
            w_n = rot_rows_1d(w_n, row_seed=SEED_ROW, tile=rot_out)
        q_i8 = (
            (w_n / (w_n.abs().amax(dim=1, keepdim=True) / 31.0))
            .round()
            .clamp(-31, 31)
            .to(torch.int8)
        )
        rs = svh * (w_n.abs().amax(dim=1) / 31.0)
        n_rt, n_kt = r // 16, k // 16
        tiles = (
            q_i8.reshape(n_rt, 16, n_kt, 16)
            .permute(0, 2, 1, 3)
            .reshape(n_rt * n_kt, 256)
        )
        packed = pack_plain6_tiles_v6(tiles).reshape(-1)
        t_off = torch.arange(0, (n_rt * n_kt + 1) * 48, 48, dtype=torch.int32)
        t_cid = torch.full(
            (n_rt * n_kt,), CODES_V6["plain6"].code_id, dtype=torch.uint8
        )
        qt = HI2V6Tensor(
            codes=packed,
            tile_off=t_off,
            tile_code_id=t_cid,
            row_scale=rs,
            shape=(r, k),
            rot_in=rot_in,
            rot_out=rot_out,
            outer_svh=True,
        )
        if plant_fault == "header_rot_in" and rot_in == 256:
            qt.rot_in = 128
        if plant_fault == "header_rot_out" and rot_in == 128:
            qt.rot_out = 1
        if plant_fault == "tile_code_id" and rot_in == 128:
            qt.tile_code_id[0] = CODES_V6["u24_tri_k2"].code_id
        if plant_fault == "scale_byte" and rot_in == 128:
            rs_i32 = qt.row_scale.view(torch.int32).clone()
            rs_i32[0] ^= 1 << 30
            qt.row_scale = rs_i32.view(torch.float32)

        x = xorshift32_float((4, k), seed=0xA00 + rot_in)
        w_rec = dequantize_v6(qt, dtype=torch.float64)
        mse = float((w_rec - w.double()).pow(2).mean().item())
        if not torch.isfinite(w_rec).all() or mse > 5e-3:
            raise ValueError(
                f"v6 dequantize error too high for rot_in={rot_in}: mse={mse}"
            )
        y_true = x.double() @ w_rec.T
        y_a16 = reference_linear_v6(x, qt, mode="a16")
        y_a8 = reference_linear_v6(x, qt, mode="a8_pertok")
        if (y_a16 - y_true).abs().max().item() > 5e-2:
            raise ValueError(f"v6 a16 parity check failed for rot_in={rot_in}")
        if (y_a8 - y_true).abs().max().item() > 0.5:
            raise ValueError(f"v6 a8_pertok parity check failed for rot_in={rot_in}")

    # Verify v6.1 blk_scale (blk_k == rot_in) dequantize, a16/a8_pertok parity, stacking, & fault control.
    bs_objs: list[HI2V6Tensor] = []
    for rot_in in SUPPORTED_ROT_IN_V6:
        r, k = 128, max(512, rot_in)
        n_bk = k // rot_in
        w = xorshift32_float((r, k), seed=0x961 + rot_in)
        blk_amp = (
            torch.linspace(0.5, 2.0, n_bk, dtype=torch.float32)
            .repeat(r, 1)
            .to(torch.float16)
        )
        w = (w.reshape(r, n_bk, rot_in) * blk_amp.float()[:, :, None]).reshape(r, k)
        rot_out = 128 if rot_in == 128 else 1
        svh = w.std(dim=1).clamp_min(1e-6)
        w_n = rot_1d(w / svh[:, None], col_seed=SEED_COL, tile=rot_in)
        if rot_out > 1:
            w_n = rot_rows_1d(w_n, row_seed=SEED_ROW, tile=rot_out)
        q_i8 = (
            (
                w_n.reshape(r, n_bk, rot_in)
                / (
                    w_n.reshape(r, n_bk, rot_in).abs().amax(dim=2, keepdim=True) / 31.0
                ).clamp_min(1e-12)
            )
            .round()
            .clamp(-31, 31)
            .reshape(r, k)
            .to(torch.int8)
        )
        blk_raw = (w_n.reshape(r, n_bk, rot_in).abs().amax(dim=2) / 31.0).clamp_min(
            1e-12
        )
        base_r = blk_raw.mean(dim=1).clamp_min(1e-12)
        bs_f16 = (blk_raw / base_r[:, None]).clamp(1e-4, 65504.0).to(torch.float16)
        rs = svh * base_r
        n_rt, n_kt = r // 16, k // 16
        tiles = (
            q_i8.reshape(n_rt, 16, n_kt, 16)
            .permute(0, 2, 1, 3)
            .reshape(n_rt * n_kt, 256)
        )
        packed = pack_plain6_tiles_v6(tiles).reshape(-1)
        t_off = torch.arange(0, (n_rt * n_kt + 1) * 48, 48, dtype=torch.int32)
        t_cid = torch.full(
            (n_rt * n_kt,), CODES_V6["plain6"].code_id, dtype=torch.uint8
        )
        qt_b = HI2V6Tensor(
            codes=packed,
            tile_off=t_off,
            tile_code_id=t_cid,
            row_scale=rs,
            shape=(r, k),
            rot_in=rot_in,
            rot_out=rot_out,
            outer_svh=True,
            blk_scale=bs_f16,
            blk_k=rot_in,
        )
        if rot_in == 128:
            bs_objs.append(qt_b)
        if plant_fault == "blk_scale_byte" and rot_in == 128:
            bs_u16 = qt_b.blk_scale.view(torch.int16).clone()  # type: ignore[union-attr]
            bs_u16[0, 0] ^= 0x4000
            qt_b.blk_scale = bs_u16.view(torch.float16)

        x = xorshift32_float((4, k), seed=0xA61 + rot_in)
        w_rec = dequantize_v6(qt_b, dtype=torch.float64)
        mse = float((w_rec - w.double()).pow(2).mean().item())
        if not torch.isfinite(w_rec).all() or mse > 5e-3:
            raise ValueError(
                f"v6.1 blk_scale dequantize error too high for rot_in={rot_in}: mse={mse}"
            )
        y_true = x.double() @ w_rec.T
        y_a16 = reference_linear_v6(x, qt_b, mode="a16")
        y_a8 = reference_linear_v6(x, qt_b, mode="a8_pertok")
        if (y_a16 - y_true).abs().max().item() > 5e-2:
            raise ValueError(f"v6.1 a16 parity check failed for rot_in={rot_in}")
        if (y_a8 - y_true).abs().max().item() > 0.5:
            raise ValueError(f"v6.1 a8_pertok parity check failed for rot_in={rot_in}")
    if bs_objs:
        st_b = build_stack_v6([bs_objs, bs_objs])
        sp_b = split_stack_v6(st_b, len(bs_objs), rot_in=128, rot_out=128)
        if not torch.equal(
            dequantize_v6(sp_b[0][0], dtype=torch.float32),
            dequantize_v6(bs_objs[0], dtype=torch.float32),
        ):
            raise ValueError("v6.1 blk_scale stack/split roundtrip mismatch")

    # Verify CB3 table sensitivity / fault control.
    p3_raw = bytes((37 * j + 11) & 0xFF for j in range(64))
    p3_ref = decode_tile_v6(
        "u24_p3sum_k2", p3_raw, cb3_a=DEFAULT_CB3_A, cb3_b=DEFAULT_CB3_B
    )
    cb3_a_use = list(DEFAULT_CB3_A)
    if plant_fault == "cb3_byte":
        cb3_a_use[4] += 1
        cb3_a_use[3] -= 1
    p3_got = decode_tile_v6(
        "u24_p3sum_k2", p3_raw, cb3_a=tuple(cb3_a_use), cb3_b=DEFAULT_CB3_B
    )
    if p3_got != p3_ref:
        raise ValueError("cb3 LUT fault detected in conformance check")

    return vector_digests


def run_spec_conformance_v6(
    *,
    checkpoint: Path | None = None,
    plant_fault: str | None = None,
    format_version: str = FORMAT_VERSION_V61,
) -> dict:
    """Run ``HI2 v6.0 / v6.1`` conformance vectors and optional checkpoint / fault checks."""
    if format_version not in SUPPORTED_V6_VERSIONS:
        raise ValueError(
            f"--format-version must be in {SUPPORTED_V6_VERSIONS}, got {format_version!r}"
        )
    if plant_fault is not None and plant_fault not in PLANT_FAULT_MODES_V6:
        raise ValueError(
            f"--plant-fault must be in {PLANT_FAULT_MODES_V6}, got {plant_fault!r}"
        )
    digests = _verify_golden_vectors_v6(plant_fault=plant_fault)
    result: dict[str, object] = {
        "schema_version": 1,
        "format_version": format_version,
        "vectors_verified": len(digests),
        "vector_digests": digests,
    }
    if checkpoint is not None:
        from .export_v6 import validate_v6_checkpoint

        ckpt = Path(checkpoint)
        val = validate_v6_checkpoint(ckpt, require_report=False, verify_manifest=True)
        result["checkpoint_validation"] = val
        if isinstance(val, dict) and val.get("format_version"):
            result["format_version"] = val["format_version"]
        if (ckpt / MANIFEST_FILENAME).is_file():
            result["manifest"] = verify_sha256_manifest(ckpt)
    return result


__all__ = [
    "CONFORMANCE_VECTORS_V6",
    "MANIFEST_FILENAME",
    "PLANT_FAULT_MODES_V6",
    "run_spec_conformance_v6",
    "verify_sha256_manifest",
    "write_sha256_manifest_v6",
]
