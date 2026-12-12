# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Conformance vectors, --plant-fault negative controls, and SHA-256 integrity tests for HI2 v5.0."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hi2.conformance_v5 import (
    MANIFEST_FILENAME,
    PLANT_FAULT_MODES,
    run_spec_conformance_v5,
    verify_sha256_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args, no_torch=False):
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
    }
    cmd = [sys.executable, *(["-S"] if no_torch else []), "-m", "hi2", *map(str, args)]
    return subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )


def test_conformance_vectors_pass():
    res = run_spec_conformance_v5()
    assert res["vectors_passed"] >= 5
    assert "pack_3b" in res["digests"]
    assert "row_tables" in res["digests"]


@pytest.mark.parametrize("fault", PLANT_FAULT_MODES)
def test_conformance_plant_fault_fails_loudly(fault):
    with pytest.raises(ValueError):
        run_spec_conformance_v5(plant_fault=fault)

    proc = _cli(
        "verify-spec", "--format-version", "5.0", "--plant-fault", fault, "--json"
    )
    assert proc.returncode != 0
    payload = json.loads(proc.stdout)
    assert payload["status"] == "error"


def test_verify_spec_cli_and_no_torch_help():
    help_proc = _cli("verify-spec", "--help", no_torch=True)
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--plant-fault" in help_proc.stdout

    ok_proc = _cli("verify-spec", "--format-version", "5.0", "--json")
    assert ok_proc.returncode == 0, ok_proc.stderr
    payload = json.loads(ok_proc.stdout)
    assert payload["status"] == "ok"
    assert payload["vectors_passed"] >= 5


def test_sha256_manifest_tamper_detection(tmp_path):
    # Create a tiny valid v5 checkpoint then tamper with config.json & manifest.
    from hi2.streaming_v5 import quantize_streaming_v5
    from tests.test_streaming_v5 import _make_qwen4_like_checkpoint

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _make_qwen4_like_checkpoint(src, experts=2, layers=1)
    quantize_streaming_v5(
        src,
        dst,
        target_bpw=4.0,
        bits=(4,),
        plain8_include=r"(?:self_attn|linear_attn|shared_expert\.|lm_head)",
        row_table_quant="int8row",
        devices=("cpu",),
        workdir=tmp_path / "work",
    )
    assert (dst / MANIFEST_FILENAME).is_file()
    man = verify_sha256_manifest(dst)
    assert man["manifest_ok"] is True

    # Negative controls across all checkpoint fault modes
    for fault in PLANT_FAULT_MODES:
        with pytest.raises(ValueError):
            run_spec_conformance_v5(checkpoint=dst, plant_fault=fault)

    # Tampering config.json must fail verify_sha256_manifest
    cfg_p = dst / "config.json"
    orig_txt = cfg_p.read_text()
    cfg_p.write_text(orig_txt.replace('"rot_in": 128', '"rot_in": 256'))
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_sha256_manifest(dst)
