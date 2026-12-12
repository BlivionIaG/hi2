# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Conformance vectors, --plant-fault controls, and SHA-256 integrity tests for HI2 v6.0."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hi2.conformance_v6 import (
    MANIFEST_FILENAME,
    PLANT_FAULT_MODES_V6,
    run_spec_conformance_v6,
    verify_sha256_manifest,
)
from hi2.export_v6 import quantize_and_export_v6
from tests.helpers import _make_tiny_qwen2

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args, no_torch=False):
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    cmd = [sys.executable, *(["-S"] if no_torch else []), "-m", "hi2", *map(str, args)]
    return subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )


def test_conformance_v6_33_vectors_pass():
    res = run_spec_conformance_v6()
    assert res["format_version"] == "6.1"
    res61 = run_spec_conformance_v6(format_version="6.1")
    assert res61["format_version"] == "6.1"
    assert res61["vectors_verified"] == 33
    assert res["vectors_verified"] == 33
    assert len(res["vector_digests"]) == 33
    assert "plain6" in res["vector_digests"]
    assert "plain7" in res["vector_digests"]
    assert "plain8" in res["vector_digests"]
    assert "u24_p3sum_f4" in res["vector_digests"]
    assert "u24_p4sum_f4" in res["vector_digests"]


@pytest.mark.parametrize("fault", PLANT_FAULT_MODES_V6)
def test_conformance_v6_plant_fault_fails_loudly(fault):
    with pytest.raises(ValueError):
        run_spec_conformance_v6(plant_fault=fault)

    proc = _cli(
        "verify-spec", "--format-version", "6.1", "--plant-fault", fault, "--json"
    )
    assert proc.returncode != 0
    payload = json.loads(proc.stdout)
    assert payload["status"] == "error"


def test_verify_spec_v6_cli_and_no_torch_help():
    help_proc = _cli("verify-spec", "--help", no_torch=True)
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--format-version" in help_proc.stdout
    assert "--plant-fault" in help_proc.stdout

    ok_proc = _cli("verify-spec", "--json")
    assert ok_proc.returncode == 0, ok_proc.stderr
    payload = json.loads(ok_proc.stdout)
    assert payload["status"] == "ok"
    assert payload["format_version"] == "6.1"
    assert payload["vectors_verified"] == 33


def test_v6_checkpoint_manifest_and_tamper_detection(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src")
    dst = tmp_path / "dst"
    quantize_and_export_v6(
        src,
        dst,
        target_bpw=3.0,
        qad=False,
        device="cpu",
    )
    assert (dst / MANIFEST_FILENAME).is_file()
    man = verify_sha256_manifest(dst)
    assert man["manifest_ok"] is True

    # Auto-detect v6.1 via checkpoint config.json without explicit --format-version.
    res = run_spec_conformance_v6(checkpoint=dst)
    assert res["manifest"]["manifest_ok"] is True

    proc = _cli("verify-spec", "--checkpoint", str(dst), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["format_version"] == "6.1"
    assert payload["vectors_verified"] == 33

    # Corrupt config.json and verify tamper detection triggers.
    cfg_path = dst / "config.json"
    cfg_path.write_text(cfg_path.read_text() + " ")
    with pytest.raises(ValueError):
        verify_sha256_manifest(dst)
