# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU tests for HI2 v4.1 export, QAD round-trip, validation, size, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from hi2.checkpoint import validate_checkpoint  # noqa: E402
from hi2.encode_v4 import quantize_linear_v4  # noqa: E402
from hi2.export_v4 import (  # noqa: E402
    V41Config,
    default_bits_v4,
    quantize_and_export_v4,
    quantize_v41,
    v41_default_config,
    validate_v4_checkpoint,
    verify_v4_checkpoint,
)
from hi2.format_v4 import (  # noqa: E402
    build_stack_v4,
    dequantize_v4,
    from_tensors_v4,
)
from hi2.service import inspect_artifact  # noqa: E402
from hi2.size import size_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_qwen2(model_dir: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, 128):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tok.save_pretrained(model_dir)

    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    torch.manual_seed(42)
    model = LlamaForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 2 and "proj" in n:
                p.mul_(torch.exp(0.35 * torch.randn(p.shape[0], 1)))
    model.save_pretrained(model_dir, safe_serialization=True)
    return model_dir


def _make_calib_txt(path: Path, n_tokens: int = 800) -> Path:
    words = [f"tok{(i % 120) + 3}" for i in range(n_tokens)]
    path.write_text(" ".join(words) + "\n", encoding="utf-8")
    return path


def test_v41_default_config_contract():
    assert default_bits_v4(3.5) == (3, 4)
    assert default_bits_v4(3.2) == (3, 4)
    assert default_bits_v4(3.0) == (2, 3, 4)

    c35 = v41_default_config(3.5)
    assert isinstance(c35, V41Config)
    assert c35.codebook == "gauss_lm"
    assert c35.bits == (3, 4)
    assert c35.smooth == 0.0
    assert c35.act_order is True
    assert c35.refine_passes == 2
    assert c35.use_sensitivity is True
    assert c35.qad is True
    assert c35.qad_steps == 200
    assert c35.qad_batch == 4
    assert c35.qad_lr_w == 2e-3
    assert c35.qad_lr_p == 1e-3
    assert c35.final_kl == 0

    c28 = v41_default_config(2.8)
    assert c28.bits == (2, 3, 4)


def test_quantize_v41_qad_roundtrip_preserves_cb_and_col_scale(tmp_path):
    src = _make_tiny_qwen2(tmp_path / "src")
    calib = _make_calib_txt(tmp_path / "calib.txt", n_tokens=600)
    dst = tmp_path / "dst_qad"
    work = tmp_path / "work_qad"

    cfg = v41_default_config(3.5)
    cfg.qad_steps = 8
    cfg.qad_batch = 2
    cfg.qad_val = 2
    cfg.qad_train_norms = True
    cfg.final_kl = 4
    cfg.final_batch = 2

    rep = quantize_v41(
        src=src,
        dst=dst,
        config=cfg,
        calib_path=calib,
        calib_seqs=6,
        seq_len=64,
        eval_path=calib,
        eval_seqs=4,
        device="cpu",
        workdir=work,
        verify=True,
    )
    assert rep["format_version"] == "4.1"
    assert rep["qad"]["enabled"] is True
    assert "final_kl" in rep["qad"]
    assert rep["modified_dense_tensors"]
    assert rep["verification"]["reloaded_v4_tensors"] == 14
    assert rep["verification"]["kl_nats"] >= 0.0

    # Disk tensors carry trained cb{3,4} and col_scale, and verify/validate both pass.
    with safe_open(dst / "model.safetensors", framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert any(k.endswith(".hi2v4_col_scale") for k in keys)
        assert any(k.endswith((".hi2v4_cb3", ".hi2v4_cb4")) for k in keys)
        base = next(
            k.removesuffix(".hi2v4_codes") for k in keys if k.endswith(".hi2v4_codes")
        )
        raw = {k: f.get_tensor(k) for k in keys if k.startswith(base + ".hi2v4_")}
        qt = from_tensors_v4(raw, base)
        assert qt.codebook_tables is not None
        assert qt.col_scale is not None
        assert torch.isfinite(dequantize_v4(qt)).all()

    v4_val = validate_v4_checkpoint(dst, log=lambda *_: None)
    assert v4_val["ok"] is True
    assert v4_val["format_version"] == "4.1"
    assert v4_val["tensors"] == 14
    assert v4_val["has_codebook_tables"] is True
    assert v4_val["has_col_scale"] is True

    # Unified dispatcher validate_checkpoint and inspect_artifact also work on v4.1.
    via_ckpt = validate_checkpoint(dst, log=lambda *_: None)
    assert via_ckpt["ok"] is True
    sz = size_report(dst, src)
    assert sz["linears"]["bases"] == 14
    assert sz["linears"]["bpw"] > 0
    art = inspect_artifact(dst)
    assert art["validation"]["ok"] is True
    assert art["size"]["linears"]["bases"] == 14

    # Re-running verify_v4_checkpoint standalone also passes (reads modified_dense_tensors).
    ver2 = verify_v4_checkpoint(
        dst, src, eval_path=calib, eval_seqs=4, seq_len=64, prompts=()
    )
    assert ver2["reloaded_v4_tensors"] == 14


def test_validate_v4_checkpoint_stacked_and_negative_cases(tmp_path):
    g = torch.Generator().manual_seed(99)
    experts = []
    for _ in range(2):
        cs = torch.linspace(0.7, 1.3, 128).to(torch.float16)
        cb3_pos = torch.tensor([0.24, 0.75, 1.34, 2.15], dtype=torch.float16)
        cb3 = torch.cat([-cb3_pos.flip(0), cb3_pos])
        parts = []
        for _p in range(2):
            qt = quantize_linear_v4(
                torch.randn(8, 128, generator=g),
                torch.full((8,), 3, dtype=torch.uint8),
                col_scale=cs,
            )
            qt.codebook_tables = {3: cb3}
            parts.append(qt)
        experts.append(parts)

    stk = build_stack_v4(experts)
    tensors = {
        f"model.layers.0.mlp.experts.gate_up.hi2v4_{k}": v for k, v in stk.items()
    }
    tensors["model.norm.weight"] = torch.ones(128, dtype=torch.float16)

    ckpt = tmp_path / "stacked_v41"
    ckpt.mkdir()
    save_file(tensors, str(ckpt / "model-00001-of-00001.safetensors"))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": dict.fromkeys(
                    tensors, "model-00001-of-00001.safetensors"
                ),
            }
        )
    )
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "hi2",
                    "format_version": "4.1",
                    "codebook": "gauss_lm",
                    "moe_layout": "stacked",
                    "moe_stacks": {"gate_up": ["gate_proj", "up_proj"]},
                }
            }
        )
    )

    res = validate_checkpoint(ckpt, require_report=False, log=lambda *_: None)
    assert res["ok"] is True
    assert res["stacks"] == 1
    assert res["tensors"] == 4
    assert res["has_codebook_tables"] is True
    assert res["has_col_scale"] is True

    # Legacy alias rdna_hint_flex_v4 remains readable.
    cfg_data = json.loads((ckpt / "config.json").read_text())
    cfg_data["quantization_config"]["quant_method"] = "rdna_hint_flex_v4"
    (ckpt / "config.json").write_text(json.dumps(cfg_data))
    assert (
        validate_checkpoint(ckpt, require_report=False, log=lambda *_: None)["ok"]
        is True
    )
    cfg_data["quantization_config"]["quant_method"] = "hi2"
    (ckpt / "config.json").write_text(json.dumps(cfg_data))

    def _mutate(fn):
        with safe_open(
            ckpt / "model-00001-of-00001.safetensors", framework="pt", device="cpu"
        ) as f:
            cur = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118
        fn(cur)
        save_file(cur, str(ckpt / "model-00001-of-00001.safetensors"))

    # 1. Corrupted code_off
    bad_co = tmp_path / "bad_co"
    bad_co.mkdir()
    for p in ckpt.iterdir():
        if p.is_file():
            (bad_co / p.name).write_bytes(p.read_bytes())
    with safe_open(
        bad_co / "model-00001-of-00001.safetensors", framework="pt", device="cpu"
    ) as f:
        cur = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118
    cur["model.layers.0.mlp.experts.gate_up.hi2v4_code_off"][2] += 5
    save_file(cur, str(bad_co / "model-00001-of-00001.safetensors"))
    with pytest.raises(ValueError, match="stride|offset"):
        validate_v4_checkpoint(bad_co, log=lambda *_: None)

    # 2. NaN row_scale
    _mutate(
        lambda c: c["model.layers.0.mlp.experts.gate_up.hi2v4_row_scale"].__setitem__(
            0, float("nan")
        )
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_v4_checkpoint(ckpt, log=lambda *_: None)

    # Restore valid, then test non-monotonic cb3
    save_file(tensors, str(ckpt / "model-00001-of-00001.safetensors"))
    _mutate(
        lambda c: c["model.layers.0.mlp.experts.gate_up.hi2v4_cb3"][0].__setitem__(
            0, 10.0
        )
    )
    with pytest.raises(ValueError, match="ascending"):
        validate_v4_checkpoint(ckpt, log=lambda *_: None)

    # Restore valid, then test negative col_scale
    save_file(tensors, str(ckpt / "model-00001-of-00001.safetensors"))
    _mutate(
        lambda c: c["model.layers.0.mlp.experts.gate_up.hi2v4_col_scale"][
            0
        ].__setitem__(0, -0.5)
    )
    with pytest.raises(ValueError, match="non-positive"):
        validate_v4_checkpoint(ckpt, log=lambda *_: None)


def test_cli_quantize_v4_help_and_validate_json(tmp_path):
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(ROOT),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
    }
    proc = subprocess.run(
        [sys.executable, "-S", "-m", "hi2", "quantize-v4", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--target-bpw" in proc.stdout
    assert "--no-qad" in proc.stdout
    assert "--final-kl" in proc.stdout

    # Run quantize_and_export_v4 PTQ-only on tiny model, then test `hi2 validate --json`.
    src = _make_tiny_qwen2(tmp_path / "src")
    dst = tmp_path / "ptq"
    quantize_and_export_v4(
        src=src,
        dst=dst,
        target_bpw=3.5,
        use_sensitivity=False,
        qad=False,
        prompts=(),
        verify=True,
    )
    val_proc = subprocess.run(
        [sys.executable, "-m", "hi2", "validate", str(dst), "--json"],
        cwd=ROOT,
        env={**env, "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_proc.returncode == 0, val_proc.stderr
    payload = json.loads(val_proc.stdout)
    assert payload["ok"] is True
    assert payload["format_version"] == "4.1"
    assert payload["tensors"] == 14
