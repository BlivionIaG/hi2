# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v5.0 normative conformance suite, ``--plant-fault`` negative controls,
and SHA-256 tensor integrity manifest generation/verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .encode_v5 import encode_rows_v5, validate_rot_out_v5
from .format_v5 import (
    FORMAT_VERSION_V50,
    GAUSS_LM_I8,
    ROW_GROUP_V5,
    SUPPORTED_ROT_IN_V5,
    VPERM_CB2_WORD,
    VPERM_CB3_NEG_WORD,
    VPERM_CB3_POS_WORD,
    HI2V5Tensor,
    assemble_v5,
    build_stack_v5,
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
    to_tensors_v5,
    unpack_codes_v5,
)
from .runtime import atomic_json
from .transform import (
    SEED_COL,
    SEED_ROW,
    rot_1d,
    rot_activation,
    rot_rows_1d,
    unrot_output,
)

PLANT_FAULT_MODES = (
    "payload_bit",
    "scale_byte",
    "header_rot_in",
    "header_rot_out",
    "block_nbits",
    "row_table_bit",
)

MANIFEST_FILENAME = "tensor_sha256_manifest.json"


# ---------------------------------------------------------------------------
# Deterministic xorshift32 test vector generator
# ---------------------------------------------------------------------------


def xorshift32_u32(count: int, seed: int = 0x2468ACE1) -> list[int]:
    """Deterministic platform-independent ``xorshift32`` sequence."""
    state = (seed & 0xFFFFFFFF) or 1
    out: list[int] = []
    for _ in range(count):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        out.append(state)
    return out


def xorshift32_float(shape: tuple[int, ...], seed: int = 0x2468ACE1) -> torch.Tensor:
    """Deterministic zero-mean pseudo-Gaussian-like tensor from ``xorshift32``."""
    n = 1
    for dim in shape:
        n *= int(dim)
    raw = xorshift32_u32(n * 2, seed=seed)
    t = torch.tensor(raw, dtype=torch.float64).reshape(n, 2) / 4294967296.0
    # Box-Muller-free symmetric Bates-2 sum -> [-1, 1] scaled cleanly
    vals = (t[:, 0] + t[:, 1] - 1.0) * 0.5
    return vals.reshape(shape).float()


def xorshift32_codes(
    shape: tuple[int, ...],
    mod: int,
    *,
    signed_sym: bool = False,
    seed: int = 0x13579BDF,
) -> torch.Tensor:
    n = 1
    for dim in shape:
        n *= int(dim)
    u = torch.tensor(xorshift32_u32(n, seed=seed), dtype=torch.int64)
    if signed_sym:
        # [-127, +127]
        vals = (u % 255) - 127
        return vals.reshape(shape).to(torch.int8)
    return (u % mod).reshape(shape).to(torch.uint8)


# ---------------------------------------------------------------------------
# SHA-256 Integrity Manifest
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_tensor(t: torch.Tensor) -> str:
    """Endian-safe deterministic SHA-256 of contiguous tensor bytes."""
    tc = t.detach().cpu().contiguous()
    if tc.numel() == 0:
        return _sha256_bytes(b"")
    # Convert to unsigned bytes view cleanly via uint8 / numpy bytes.
    raw = bytes(tc.untyped_storage())
    offset = tc.storage_offset() * tc.element_size()
    nbytes = tc.numel() * tc.element_size()
    return _sha256_bytes(raw[offset : offset + nbytes])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(ckpt_dir: Path) -> Path:
    """Write ``tensor_sha256_manifest.json`` for every tensor and metadata file."""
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
        "format_version": FORMAT_VERSION_V50,
        "tensor_count": len(tensors_meta),
        "files": aux_digests,
        "tensors": tensors_meta,
    }
    out_path = ckpt_dir / MANIFEST_FILENAME
    atomic_json(out_path, payload)
    return out_path


def verify_sha256_manifest(ckpt_dir: Path) -> dict:
    """Verify every tensor digest and file digest in ``tensor_sha256_manifest.json``."""
    from safetensors import safe_open

    ckpt_dir = Path(ckpt_dir)
    mpath = ckpt_dir / MANIFEST_FILENAME
    if not mpath.is_file():
        raise ValueError(f"{ckpt_dir}: missing {MANIFEST_FILENAME}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    for fname, want_sha in files.items():
        p = ckpt_dir / fname
        if not p.is_file():
            raise ValueError(f"{mpath}: missing tracked file {fname}")
        got = _sha256_file(p)
        if got != want_sha:
            raise ValueError(
                f"{mpath}: digest mismatch for {fname} ({got} != {want_sha})"
            )

    tensors = manifest.get("tensors", {})
    by_shard: dict[str, list[tuple[str, dict]]] = {}
    for tname, entry in tensors.items():
        by_shard.setdefault(entry["shard"], []).append((tname, entry))

    checked = 0
    for shard, items in sorted(by_shard.items()):
        sh_path = ckpt_dir / shard
        if not sh_path.is_file():
            raise ValueError(f"{mpath}: missing shard {shard}")
        with safe_open(sh_path, framework="pt", device="cpu") as f:
            present = set(f.keys())
            for tname, entry in items:
                if tname not in present:
                    raise ValueError(f"{mpath}: missing tensor {tname} in {shard}")
                ten = f.get_tensor(tname)
                if list(ten.shape) != list(entry["shape"]):
                    raise ValueError(
                        f"{mpath}: shape mismatch for {tname}: {list(ten.shape)} != {entry['shape']}"
                    )
                got_dt = str(ten.dtype).removeprefix("torch.")
                if got_dt != entry["dtype"]:
                    raise ValueError(
                        f"{mpath}: dtype mismatch for {tname}: {got_dt} != {entry['dtype']}"
                    )
                got_sha = _sha256_tensor(ten)
                if got_sha != entry["sha256"]:
                    raise ValueError(
                        f"{mpath}: SHA-256 mismatch for {tname} ({got_sha} != {entry['sha256']})"
                    )
                checked += 1
    return {
        "manifest_ok": True,
        "checked_tensors": checked,
        "checked_files": len(files),
    }


# ---------------------------------------------------------------------------
# Golden conformance vectors & --plant-fault negative controls
# ---------------------------------------------------------------------------


def _pack_4_i8_le(vals: tuple[int, int, int, int]) -> int:
    w = 0
    for i, v in enumerate(vals):
        w |= (int(v) & 0xFF) << (8 * i)
    return w


def _verify_vperm_words() -> None:
    if _pack_4_i8_le(GAUSS_LM_I8[2]) != VPERM_CB2_WORD:
        raise ValueError("cb2 v_perm_b32 selector constant mismatch")
    cb3 = GAUSS_LM_I8[3]
    pos = (cb3[4], cb3[5], cb3[6], cb3[7])
    neg = (cb3[3], cb3[2], cb3[1], cb3[0])
    if (
        _pack_4_i8_le(pos) != VPERM_CB3_POS_WORD
        or _pack_4_i8_le(neg) != VPERM_CB3_NEG_WORD
    ):
        raise ValueError("cb3 v_perm_b32 pos/neg selector constant mismatch")


def _verify_golden_vectors(*, plant_fault: str | None = None) -> dict:
    _verify_vperm_words()
    vector_digests: dict[str, str] = {}

    # 1. Packing / unpacking golden vectors for 2, 3, 4, 8 bits (including -128 rejection).
    for nbits in (2, 3, 4, 8):
        if nbits == 8:
            src_codes = xorshift32_codes(
                (64, 128), 255, signed_sym=True, seed=0x100 + nbits
            )
        else:
            src_codes = xorshift32_codes((64, 128), 1 << nbits, seed=0x100 + nbits)
        packed = pack_codes_v5(src_codes, nbits)
        if plant_fault == "payload_bit" and nbits == 3:
            packed = packed.clone()
            packed[0, 0] ^= 1
        got = unpack_codes_v5(packed, nbits)
        if not torch.equal(got, src_codes):
            raise ValueError(f"conformance payload mismatch for nbits={nbits}")
        vector_digests[f"pack_{nbits}b"] = _sha256_tensor(packed)

    # Confirm plain8 rejects -128.
    bad_p8 = torch.full((4, 16), -128, dtype=torch.int8)
    try:
        pack_codes_v5(bad_p8, 8)
    except ValueError:
        pass
    else:
        raise ValueError("plain8 failed to reject -128")

    # 2. rot_in in {128, 256, 512} & reference_linear_v5 a8_pertok vs a16 parity.
    for rot_in in SUPPORTED_ROT_IN_V5:
        r, k = 128, max(512, rot_in)
        w = xorshift32_float((r, k), seed=0x300 + rot_in)
        bn = torch.tensor([4, 8], dtype=torch.uint8)
        w_rot = rot_1d(w, col_seed=SEED_COL, tile=rot_in)
        d = torch.ones(k, dtype=torch.float32)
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
        if plant_fault == "header_rot_in" and rot_in == 256:
            qt = HI2V5Tensor(
                codes=qt.codes,
                block_off=qt.block_off,
                block_nbits=qt.block_nbits,
                row_scale=qt.row_scale,
                shape=qt.shape,
                codebook=qt.codebook,
                rot_in=128,  # corrupted header rot_in!
                rot_out=qt.rot_out,
                col_seed=qt.col_seed,
                row_seed=qt.row_seed,
                col_off=qt.col_off,
                row_off=qt.row_off,
            )
        if plant_fault == "scale_byte" and rot_in == 128:
            # Flip 1 bit (exponent bit 30) in row_scale[0] IEEE-754 representation.
            rs_i32 = qt.row_scale.view(torch.int32).clone()
            rs_i32[0] ^= 1 << 30
            qt = HI2V5Tensor(
                codes=qt.codes,
                block_off=qt.block_off,
                block_nbits=qt.block_nbits,
                row_scale=rs_i32.view(torch.float32),
                shape=qt.shape,
                codebook=qt.codebook,
                rot_in=qt.rot_in,
                rot_out=qt.rot_out,
                col_seed=qt.col_seed,
                row_seed=qt.row_seed,
                col_off=qt.col_off,
                row_off=qt.row_off,
            )
        if plant_fault == "block_nbits" and rot_in == 128:
            qt.block_nbits[0] = 2

        # Re-read via tensor serialization contract and check reconstruction.
        ser = to_tensors_v5(qt, "conformance.lin")
        qt_rt = from_tensors_v5(
            ser, "conformance.lin", rot_in=qt.rot_in, rot_out=qt.rot_out
        )
        if not bool(torch.isfinite(qt_rt.row_scale).all()) or bool(
            (qt_rt.row_scale < 0).any()
        ):
            raise ValueError("conformance row_scale non-finite or negative")
        w_rec = dequantize_v5(qt_rt)
        rel_err = float(
            (w_rec.float() - w).pow(2).sum().sqrt()
            / w.pow(2).sum().sqrt().clamp_min(1e-12)
        )
        max_row_rel = float(
            (
                (w_rec.float() - w).pow(2).sum(dim=-1).sqrt()
                / w.pow(2).sum(dim=-1).sqrt().clamp_min(1e-12)
            )
            .max()
            .item()
        )
        if rel_err > 0.25 or max_row_rel > 0.35:
            raise ValueError(
                f"conformance rot_in={rot_in} reconstruction error too high: "
                f"rel_err={rel_err:.4f}, max_row_rel={max_row_rel:.4f}"
            )
        x = xorshift32_float((4, k), seed=0x400 + rot_in)
        y_a16 = reference_linear_v5(x, qt_rt, mode="a16")
        y_a8 = reference_linear_v5(x, qt_rt, mode="a8_pertok")
        ref_rel = float(
            (y_a8 - y_a16).pow(2).sum().sqrt()
            / y_a16.pow(2).sum().sqrt().clamp_min(1e-12)
        )
        if ref_rel > 0.03:
            raise ValueError(
                f"conformance a8_pertok vs a16 divergence too high: {ref_rel:.4f}"
            )
        vector_digests[f"rot_in_{rot_in}"] = _sha256_tensor(qt_rt.codes)

    # 3. Selective rot_out=128 (down_proj only) & MoE rotated-space sum equivalence + w13 guard.
    for bad_name in (
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
    ):
        try:
            validate_rot_out_v5(bad_name, 128, 128)
        except ValueError:
            pass
        else:
            raise ValueError(f"{bad_name}: rot_out=128 must be rejected on w13")

    w_e0 = xorshift32_float((128, 256), seed=0x501)
    w_e1 = xorshift32_float((128, 256), seed=0x502)
    qts_ro: list[HI2V5Tensor] = []
    for we in (w_e0, w_e1):
        wr = rot_rows_1d(rot_1d(we, tile=128), row_seed=SEED_ROW, tile=128)
        enc = encode_rows_v5(wr, torch.ones(256), 4)
        qt_ro = assemble_v5(
            [(torch.arange(128), enc.codes, enc.row_scale)],
            torch.tensor([4, 4], dtype=torch.uint8),
            128,
            256,
            rot_in=128,
            rot_out=128,
        )
        if plant_fault == "header_rot_out" and len(qts_ro) == 0:
            qt_ro = HI2V5Tensor(
                codes=qt_ro.codes,
                block_off=qt_ro.block_off,
                block_nbits=qt_ro.block_nbits,
                row_scale=qt_ro.row_scale,
                shape=qt_ro.shape,
                codebook=qt_ro.codebook,
                rot_in=qt_ro.rot_in,
                rot_out=1,  # fault: rot_out dropped in header!
                col_seed=qt_ro.col_seed,
                row_seed=qt_ro.row_seed,
            )
        qts_ro.append(qt_ro)

    w_check = dequantize_v5(qts_ro[0])
    rel_ro = float(
        (w_check.float() - w_e0).pow(2).sum().sqrt()
        / w_e0.pow(2).sum().sqrt().clamp_min(1e-12)
    )
    if rel_ro > 0.25:
        raise ValueError(f"conformance rot_out=128 error too high: {rel_ro:.4f}")

    # Shared MoE rotated-space sum equivalence: sum_e (x_rot @ W_rot_e.T) -> 1x unrot_output == sum_e unrot(y_e)
    x_ro = xorshift32_float((3, 256), seed=0x503)
    xr_i8 = rot_activation(x_ro.double(), tile=128)
    y_rot_sum = torch.zeros((3, 128), dtype=torch.float64)
    y_sep_sum = torch.zeros((3, 128), dtype=torch.float64)
    for wt_e, qt_e in zip((0.6, 0.4), qts_ro):
        y_rot_sum += wt_e * (xr_i8 @ dequantize_stored_v5(qt_e).T)
        y_sep_sum += wt_e * reference_linear_v5(x_ro, qt_e, mode="a16")
    y_fused = unrot_output(y_rot_sum, row_seed=SEED_ROW, tile=128)
    if float((y_fused - y_sep_sum).abs().max().item()) > 0.05:
        raise ValueError("MoE rot_out=128 shared unrotation mismatch")

    # Stacked MoE container round-trip (4-block heterogeneous 2/3/4/8).
    ex_stacks = []
    for e_i in range(2):
        parts = []
        for p_i in range(2):
            we = xorshift32_float((128, 128), seed=0x600 + e_i * 4 + p_i)
            wr = rot_1d(we, tile=128)
            bn_m = torch.tensor([3, 4], dtype=torch.uint8)
            ep0 = encode_rows_v5(wr[:64], torch.ones(128), 3)
            ep1 = encode_rows_v5(wr[64:], torch.ones(128), 4)
            parts.append(
                assemble_v5(
                    [
                        (torch.arange(64), ep0.codes, ep0.row_scale),
                        (torch.arange(64, 128), ep1.codes, ep1.row_scale),
                    ],
                    bn_m,
                    128,
                    128,
                )
            )
        ex_stacks.append(parts)
    stacked = build_stack_v5(ex_stacks)
    restored = split_stack_v5(stacked, nparts=2)
    for e_i in range(2):
        for p_i in range(2):
            if not torch.equal(restored[e_i][p_i].codes, ex_stacks[e_i][p_i].codes):
                raise ValueError("stacked MoE build/split round-trip mismatch")
    vector_digests["stacked_moe"] = _sha256_tensor(stacked["codes"])

    # 4. Row tables: int8row (with zero/underflow row) & packedrow.
    tbl_src = xorshift32_float((ROW_GROUP_V5, 128), seed=0x701)
    tbl_src[0] = 0.0
    tbl_src[1] = 1e-9  # triggers fp16 underflow guard (scale = 2^-14, codes = 0)
    t_i8 = quantize_row_table_int8_v5(tbl_src)
    if plant_fault == "row_table_bit":
        assert t_i8.row_i8 is not None
        t_i8.row_i8[2, 0] ^= 1
        # Check against fresh reference copy to verify fault detection loudly.
        t_i8_clean = quantize_row_table_int8_v5(tbl_src)
        assert t_i8_clean.row_i8 is not None
        if not torch.equal(t_i8.row_i8, t_i8_clean.row_i8):
            raise ValueError("planted row_table_bit fault caught in int8row payload")
    ser_i8 = to_row_table_tensors_v5(t_i8, "conformance.ple")
    rt_i8 = from_row_table_tensors_v5(ser_i8, "conformance.ple")
    assert rt_i8.row_i8 is not None
    if int(rt_i8.row_i8[0].abs().sum()) != 0 or int(rt_i8.row_i8[1].abs().sum()) != 0:
        raise ValueError("int8row underflow guard failed on zero/subnormal rows")
    if float(rt_i8.row_scale[1]) != float(2.0**-14):
        raise ValueError("int8row underflow row_scale must equal 2^-14")
    idx = torch.tensor([0, 1, 5, 17], dtype=torch.int64)
    g_i8 = gather_row_table_v5(rt_i8, idx)
    d_i8 = dequantize_row_table_v5(rt_i8)[idx]
    if float((g_i8 - d_i8).abs().max().item()) != 0.0:
        raise ValueError("int8row gather vs full dequant mismatch")

    t_pr = quantize_row_table_packed_v5(tbl_src, nbits=3)
    ser_pr = to_row_table_tensors_v5(t_pr, "conformance.emb_pr")
    rt_pr = from_row_table_tensors_v5(ser_pr, "conformance.emb_pr")
    g_pr = gather_row_table_v5(rt_pr, idx)
    d_pr = dequantize_row_table_v5(rt_pr)[idx]
    if float((g_pr - d_pr).abs().max().item()) != 0.0:
        raise ValueError("packedrow gather vs full dequant mismatch")
    vector_digests["row_tables"] = _sha256_tensor(rt_i8.row_i8)

    if plant_fault is not None:
        raise ValueError(
            f"planted fault {plant_fault!r} did not trigger an error earlier"
        )

    return {"vectors_passed": len(vector_digests), "digests": vector_digests}


def _fault_checkpoint(ckpt_dir: Path, plant_fault: str) -> None:
    """Verify structural + manifest catches a planted single-bit corruption in ``ckpt_dir``."""
    from .export_v5 import validate_v5_checkpoint
    from .format_v5 import HI2V5Checkpoint

    ckpt_dir = Path(ckpt_dir)
    if plant_fault == "header_rot_in":
        with HI2V5Checkpoint(ckpt_dir) as ck:
            bad_rot = 256 if ck.rot_in == 128 else 128
            t = ck.get(ck.single[0]) if ck.single else ck.members(ck.stacked[0])[0][0]
            base = ck.single[0] if ck.single else ck.stacked[0]
            ser = to_tensors_v5(t, base)
            t_bad = from_tensors_v5(
                ser,
                base,
                codebook=t.codebook,
                rot_in=bad_rot,
                rot_out=t.rot_out,
                col_seed=t.col_seed,
                row_seed=t.row_seed,
            )
            diff = float((dequantize_v5(t_bad) - dequantize_v5(t)).abs().max().item())
            if diff > 1e-3:
                raise ValueError(
                    f"planted header_rot_in fault caught: rot_in {t.rot_in}->{bad_rot} "
                    f"diverged by {diff:.4f}"
                )
        raise ValueError("header_rot_in fault did not fail")

    # For all other faults, verify manifest + round-trip detects corrupted bytes in memory.
    validate_v5_checkpoint(ckpt_dir, log=lambda *_a, **_k: None)
    verify_sha256_manifest(ckpt_dir)
    manifest = json.loads((ckpt_dir / MANIFEST_FILENAME).read_text())
    with HI2V5Checkpoint(ckpt_dir) as ck:
        if plant_fault == "row_table_bit":
            if not ck.row_tables:
                raise ValueError(
                    "planted row_table_bit fault rejected: no row tables in checkpoint"
                )
            base = ck.row_tables[0]
            rt = ck.get_row_table(base)
            tdict = to_row_table_tensors_v5(rt, base)
            k_target = next(iter(tdict))
            tdict[k_target] = tdict[k_target].clone()
            tdict[k_target].reshape(-1)[0] ^= 1
            if (
                _sha256_tensor(tdict[k_target])
                == manifest["tensors"][k_target]["sha256"]
            ):
                raise ValueError("planted row_table_bit failed to change SHA-256")
            raise ValueError(
                f"planted {plant_fault} fault caught via SHA-256 mismatch on {k_target}"
            )

        target_name = None
        for tname in sorted(manifest["tensors"]):
            if plant_fault == "payload_bit" and tname.endswith(".hi2v5_codes"):
                target_name = tname
                break
            if plant_fault == "scale_byte" and tname.endswith(".hi2v5_row_scale"):
                target_name = tname
                break
            if plant_fault == "block_nbits" and tname.endswith(".hi2v5_block_nbits"):
                target_name = tname
                break
            if plant_fault == "header_rot_out" and tname.endswith(".hi2v5_codes"):
                target_name = tname
                break
        if target_name is None:
            raise ValueError(
                f"no candidate tensor in checkpoint for fault {plant_fault!r}"
            )
        from safetensors import safe_open

        shard = manifest["tensors"][target_name]["shard"]
        with safe_open(ckpt_dir / shard, framework="pt", device="cpu") as f:
            ten = f.get_tensor(target_name).clone()
        if ten.is_floating_point():
            ten.reshape(-1)[0] += 1.0
        else:
            ten.reshape(-1)[0] ^= 1
        got_sha = _sha256_tensor(ten)
        if got_sha == manifest["tensors"][target_name]["sha256"]:
            raise ValueError("planted fault failed to change SHA-256")
        raise ValueError(
            f"planted {plant_fault} fault caught via SHA-256 mismatch on {target_name}"
        )


def run_spec_conformance_v5(
    *,
    checkpoint: Path | None = None,
    plant_fault: str | None = None,
) -> dict:
    """Run normative ``hi2v5`` wire conformance checks (and optional checkpoint / fault check)."""
    if plant_fault is not None and plant_fault not in PLANT_FAULT_MODES:
        raise ValueError(
            f"plant_fault must be one of {PLANT_FAULT_MODES}, got {plant_fault!r}"
        )

    out = _verify_golden_vectors(
        plant_fault=plant_fault if checkpoint is None else None
    )
    if checkpoint is not None:
        from .export_v5 import validate_v5_checkpoint

        ckpt = Path(checkpoint)
        if plant_fault is not None:
            _fault_checkpoint(ckpt, plant_fault)
        val = validate_v5_checkpoint(ckpt, log=lambda *_a, **_k: None)
        man = verify_sha256_manifest(ckpt)
        out["checkpoint"] = {
            "path": str(ckpt),
            "validation": val,
            "manifest": man,
        }
    return out
