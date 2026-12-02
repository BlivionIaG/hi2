# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""End-to-end HI2 v4.1 pipeline on a tiny random Llama model (CPU)."""

import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from hi2.checkpoint import (  # noqa: E402
    load_dequantized,
    make_resolver,
    verify_checkpoint,
)
from hi2.pipeline import RunConfig, run  # noqa: E402
from hi2.sensitivity import plan_placement  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny_v41")
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 2 and "proj" in n:
                p.mul_(torch.exp(0.5 * torch.randn(p.shape[0], 1)))
                p.mul_(torch.exp(0.4 * torch.randn(1, p.shape[1])))
    model.save_pretrained(d, safe_serialization=True)

    vocab = {"[UNK]": 0, **{f"tok{i}": i + 1 for i in range(63)}}
    tok_backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok_backend, unk_token="[UNK]"
    ).save_pretrained(d)

    calib = d / "calib.txt"
    calib.write_text(" ".join(f"tok{i % 63}" for i in range(512)))
    ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(1))
    return d, model, calib, ids


def _logits_err(model, state, ids):
    from transformers import LlamaForCausalLM

    q = LlamaForCausalLM(model.config).float().eval()
    q.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    with torch.no_grad():
        a, b = model(ids).logits, q(ids).logits
    return ((a - b).norm() / a.norm()).item()


def test_calibrated_v41_qad_end_to_end(tiny, tmp_path):
    src, model, calib, ids = tiny
    rc = RunConfig(
        src=src,
        dst=tmp_path / "out-qad",
        workdir=tmp_path / "work-qad",
        calib=calib,
        calib_seqs=2,
        seq_len=16,
        target_bpw=3.5,
        qad=True,
        qad_steps=4,
        qad_batch=1,
        qad_val=1,
        use_sensitivity=False,
        verify=True,
    )
    rep = run(rc, log=lambda *_: None)
    assert rep["format_version"] == "4.1"
    assert rep["quantized_layers"] == 14
    cfgj = json.loads((rc.dst / "config.json").read_text())
    assert cfgj["quantization_config"]["quant_method"] == "hi2"
    assert cfgj["quantization_config"]["format_version"] == "4.1"
    assert cfgj["quantization_config"]["rounding"] == "gptq"
    assert cfgj["quantization_config"]["qad"] is True
    assert verify_checkpoint(rc.src, rc.dst, 5, log=lambda *_: None)["checked"] == 5
    assert _logits_err(model, load_dequantized(rc.dst), ids) < 0.8


def test_more_bits_means_less_logit_error(tiny, tmp_path):
    src, model, calib, ids = tiny
    errs = {}
    for bpw in (2.5, 4.0):
        rc = RunConfig(
            src=src,
            dst=tmp_path / f"out-{bpw}",
            workdir=tmp_path / f"work-{bpw}",
            calib=calib,
            calib_seqs=2,
            seq_len=16,
            target_bpw=bpw,
            qad=False,
            use_sensitivity=False,
            verify=False,
        )
        run(rc, log=lambda *_: None)
        errs[bpw] = _logits_err(model, load_dequantized(rc.dst), ids)
    assert errs[4.0] < errs[2.5]


def test_data_free_v41_run(tiny, tmp_path):
    src, _, _, _ = tiny
    rc = RunConfig(
        src=src,
        dst=tmp_path / "out-df",
        workdir=tmp_path / "work-df",
        calib=None,
        qad=False,
        use_sensitivity=False,
        verify=True,
    )
    rep = run(rc, log=lambda *_: None)
    assert rep["quantized_layers"] == 14
    qc = json.loads((rc.dst / "config.json").read_text())["quantization_config"]
    assert qc["rounding"] == "nearest"
    assert qc["qad"] is False


def test_resolver_maps_text_model_names_to_multimodal_checkpoint():
    wmap = {
        "model.language_model.layers.0.mlp.down_proj.weight": "a",
        "mtp.layers.0.mlp.down_proj.weight": "a",
        "model.visual.blocks.0.attn.qkv.weight": "a",
        "model.layers.2.self_attn.q_proj.weight": "a",
    }
    r = make_resolver(wmap)
    assert r("model.layers.0.mlp.down_proj.weight") == (
        "model.language_model.layers.0.mlp.down_proj.weight"
    )
    assert r("model.layers.2.self_attn.q_proj.weight") == (
        "model.layers.2.self_attn.q_proj.weight"
    )
    assert r("model.layers.7.mlp.down_proj.weight") is None


def test_probe_placement_single_shard_or_error():
    gib = 2**30
    assert plan_placement(8 * gib, 30 * gib, 1) == "single"
    assert plan_placement(52 * gib, 30 * gib, 4) == "shard"
    assert plan_placement(52 * gib, 30 * gib, 3) == "shard"
    with pytest.raises(SystemExit, match="do not fit 2 device"):
        plan_placement(52 * gib, 30 * gib, 2)
    with pytest.raises(SystemExit, match="do not fit 1 device"):
        plan_placement(111 * gib, 30 * gib, 1)
