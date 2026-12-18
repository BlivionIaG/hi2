# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Consumer-visible CPU planning, artifact ownership and recovery contracts (HI2 v5.0 / v6.2)."""

import dataclasses
import json

import pytest
import torch
from safetensors.torch import save_file

from hi2.pipeline import RunConfig, plan, run
from hi2.runtime import atomic_file, exclusive_lock, read_run
from hi2.service import config_from_dict, resolve_config, save_recipe


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 32,
            }
        )
    )
    weights = {
        "model.embed_tokens.weight": torch.randn(32, 128) * 0.02,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128) * 0.02,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(64, 128) * 0.02,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(64, 128) * 0.02,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(128, 128) * 0.02,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 128) * 0.02,
        "model.layers.0.mlp.up_proj.weight": torch.randn(256, 128) * 0.02,
        "model.layers.0.mlp.down_proj.weight": torch.randn(128, 256) * 0.02,
        "model.layers.0.input_layernorm.weight": torch.ones(128),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(128),
        "model.norm.weight": torch.ones(128),
        "lm_head.weight": torch.randn(32, 128) * 0.02,
    }
    save_file(weights, root / "model.safetensors")
    return root


def configuration(source, tmp_path, **kwargs):
    values = dict(
        src=source,
        dst=tmp_path / "output",
        workdir=tmp_path / "work",
        qad=False,
        use_sensitivity=False,
        verify=True,
        allow_nonproduction=True,
    )
    values.update(kwargs)
    return RunConfig(**values)


def test_plan_resolves_data_free_defaults_without_writes(source, tmp_path):
    rc = configuration(source, tmp_path)
    result = plan(rc, log=lambda _: None)
    assert result["format_version"] == "6.2"
    assert result["rounding"] == "nearest"
    assert result["target_bpw"] == 3.5
    assert result["bits"] == [11]
    assert result["phases"] == ["preflight", "ptq", "export", "verify"]
    assert result["outputs"] == [str(rc.dst)]
    assert not rc.workdir.exists() and not rc.dst.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"devices": ["cuda:99999"]},
        {"seq_len": 0},
        {"target_bpw": float("nan")},
        {"bits": (2, 5)},
        {"codebook": "unknown"},
        {"format_version": "3.2"},
        {"format_version": "4.0"},
        {"format_version": "4.1"},
        {"format_version": "6.0"},
        {"format_version": "6.1"},
    ],
)
def test_invalid_plan_rejected_before_work(source, tmp_path, changes):
    rc = configuration(source, tmp_path, **changes)
    with pytest.raises((ValueError, RuntimeError)):
        plan(rc, log=lambda _: None)
    assert not rc.workdir.exists() and not rc.dst.exists()


def test_output_source_alias_is_rejected(source, tmp_path):
    link = tmp_path / "alias"
    link.symlink_to(source, target_is_directory=True)
    rc = configuration(source, tmp_path, dst=link)
    before = (source / "model.safetensors").read_bytes()
    with pytest.raises(ValueError):
        run(rc, log=lambda _: None)
    assert (source / "model.safetensors").read_bytes() == before
    assert not rc.workdir.exists()


def test_unchanged_resume_preserves_complete_report_and_rejects_changed_recipe(
    source, tmp_path
):
    rc = configuration(source, tmp_path)
    first = run(rc, log=lambda _: None)
    report = json.loads((rc.dst / "hi2v6_report.json").read_text())
    assert report["quantized_layers"] == 7
    assert first["quantized_layers"] == 7
    manifest = read_run(rc.workdir)
    assert manifest["state"] == "succeeded"
    assert (rc.dst / "hi2_run.json").is_file()
    with pytest.raises(ValueError, match="incompatible resume"):
        run(dataclasses.replace(rc, target_bpw=3.0), log=lambda _: None)
    assert json.loads((rc.dst / "hi2v6_report.json").read_text()) == report


def test_same_size_source_change_rejects_resume(source, tmp_path):
    rc = configuration(source, tmp_path)
    run(rc, log=lambda _: None)
    original_size = (source / "model.safetensors").stat().st_size
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(32, 128) * 0.02,
            "model.layers.0.self_attn.q_proj.weight": torch.ones(128, 128),
            "model.layers.0.self_attn.k_proj.weight": torch.ones(64, 128),
            "model.layers.0.self_attn.v_proj.weight": torch.ones(64, 128),
            "model.layers.0.self_attn.o_proj.weight": torch.ones(128, 128),
            "model.layers.0.mlp.gate_proj.weight": torch.ones(256, 128),
            "model.layers.0.mlp.up_proj.weight": torch.ones(256, 128),
            "model.layers.0.mlp.down_proj.weight": torch.ones(128, 256),
            "model.layers.0.input_layernorm.weight": torch.ones(128),
            "model.layers.0.post_attention_layernorm.weight": torch.ones(128),
            "model.norm.weight": torch.ones(128),
            "lm_head.weight": torch.randn(32, 128) * 0.02,
        },
        source / "model.safetensors",
    )
    assert (source / "model.safetensors").stat().st_size == original_size
    with pytest.raises(ValueError, match="incompatible resume"):
        run(rc, log=lambda _: None)


def test_unowned_output_is_not_overwritten(source, tmp_path):
    rc = configuration(source, tmp_path)
    rc.dst.mkdir()
    sentinel = rc.dst / "valuable.txt"
    sentinel.write_text("preserve me")
    with pytest.raises(ValueError, match="unowned output"):
        run(rc, log=lambda _: None)
    assert sentinel.read_text() == "preserve me"
    assert not (rc.workdir / "run.json").exists()


def test_recipe_roundtrip_and_explicit_override(source, tmp_path):
    rc = resolve_config(configuration(source, tmp_path))
    recipe = tmp_path / "recipe.json"
    save_recipe(recipe, rc)
    doc = json.loads(recipe.read_text())
    restored = config_from_dict(doc, {"target_bpw": 3.0})
    assert resolve_config(restored).target_bpw == 3.0
    assert restored.codebook == rc.codebook
    with pytest.raises(ValueError, match="unknown recipe"):
        config_from_dict(doc, {"unexpected": 1})
    with pytest.raises(ValueError, match="schema_version"):
        config_from_dict({**doc, "schema_version": 999})


class _RocmBeforeInit:
    """torch.cuda as torch 2.12+rocm7.14 answers under HIP_VISIBLE_DEVICES=0,1."""

    def __init__(self, count=2, available=True):
        self.count, self.available, self.initialized = count, available, False

    def install(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: self.available)
        monkeypatch.setattr(torch.cuda, "init", self.init)
        monkeypatch.setattr(torch.cuda, "device_count", self.device_count)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"gpu{i}")
        return self

    def init(self):
        self.initialized = True

    def device_count(self):
        return self.count if self.initialized else 0


def test_a_device_count_of_zero_before_the_runtime_starts_is_not_unavailable(
    source, tmp_path, monkeypatch
):
    cuda = _RocmBeforeInit().install(monkeypatch)
    assert torch.cuda.device_count() == 0
    rc = resolve_config(
        configuration(source, tmp_path, devices=["cuda:0", "cuda:1"]),
        check_ownership=False,
    )
    assert rc.devices == ["cuda:0", "cuda:1"] and cuda.initialized
    with pytest.raises(RuntimeError, match="unavailable: cuda:2"):
        resolve_config(
            configuration(source, tmp_path, devices=["cuda:2"]), check_ownership=False
        )


def test_without_an_accelerator_a_cuda_device_is_still_refused(
    source, tmp_path, monkeypatch
):
    _RocmBeforeInit(count=0, available=False).install(monkeypatch)
    with pytest.raises(RuntimeError, match="unavailable: cuda:0"):
        resolve_config(
            configuration(source, tmp_path, devices=["cuda:0"]), check_ownership=False
        )


def test_doctor_lists_the_devices_the_runtime_opens(monkeypatch):
    from hi2.service import doctor

    _RocmBeforeInit().install(monkeypatch)
    assert doctor()["devices"] == [
        {"index": 0, "name": "gpu0"},
        {"index": 1, "name": "gpu1"},
    ]


def test_failed_atomic_write_preserves_previous_artifact(tmp_path):
    artifact = tmp_path / "record.json"
    artifact.write_bytes(b"original")
    with pytest.raises(RuntimeError), atomic_file(artifact) as stream:
        stream.write(b"incomplete")
        raise RuntimeError("interrupted writer")
    assert artifact.read_bytes() == b"original"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["record.json"]


def test_workdir_lock_excludes_second_writer_without_unlinking(tmp_path):
    lock = tmp_path / ".run.lock"
    with exclusive_lock(lock):
        inode = lock.stat().st_ino
        with (
            pytest.raises(RuntimeError, match="resource is busy"),
            exclusive_lock(lock),
        ):
            pass
    assert lock.stat().st_ino == inode
    with exclusive_lock(lock):
        assert lock.stat().st_ino == inode


def test_quality_rejects_an_unrelated_reference_before_evaluation(source, tmp_path):
    import shutil

    from hi2.quality import evaluate_quality

    rc = configuration(source, tmp_path)
    run(rc, log=lambda _: None)
    other = tmp_path / "different-model"
    shutil.copytree(source, other)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(32, 128) * 0.02,
            "model.layers.0.self_attn.q_proj.weight": torch.ones(128, 128),
            "model.layers.0.self_attn.k_proj.weight": torch.ones(64, 128),
            "model.layers.0.self_attn.v_proj.weight": torch.ones(64, 128),
            "model.layers.0.self_attn.o_proj.weight": torch.ones(128, 128),
            "model.layers.0.mlp.gate_proj.weight": torch.ones(256, 128),
            "model.layers.0.mlp.up_proj.weight": torch.ones(256, 128),
            "model.layers.0.mlp.down_proj.weight": torch.ones(128, 256),
            "model.layers.0.input_layernorm.weight": torch.ones(128),
            "model.layers.0.post_attention_layernorm.weight": torch.ones(128),
            "model.norm.weight": torch.ones(128),
            "lm_head.weight": torch.randn(32, 128) * 0.02,
        },
        other / "model.safetensors",
    )
    text = tmp_path / "held-out.txt"
    text.write_text("independent evaluation text")
    with pytest.raises(ValueError, match="reference differs"):
        evaluate_quality(other, rc.dst, text, samples=1, seq_len=8, log=lambda _: None)
    assert not (rc.dst / "hi2_quality.json").exists()


@pytest.mark.parametrize("operation", [plan, run], ids=["plan", "run"])
@pytest.mark.parametrize(
    "placement",
    [
        "output_in_cache",
        "cache_in_output",
        "work_in_cache",
        "cache_in_work",
        "same_output",
        "same_work",
        "symlink_parent",
    ],
)
def test_cache_cannot_overlap_owned_run_paths(source, tmp_path, operation, placement):
    cache, output, work = (tmp_path / name for name in ("cache", "output", "work"))
    if placement == "output_in_cache":
        output = cache / "stats" / "result"
    elif placement == "cache_in_output":
        cache = output / "cache"
    elif placement == "work_in_cache":
        work = cache / "tables" / "work"
    elif placement == "cache_in_work":
        cache = work / "cache"
    elif placement == "same_output":
        output = cache
    elif placement == "same_work":
        work = cache
    else:
        cache.mkdir()
        alias = tmp_path / "cache-alias"
        alias.symlink_to(cache, target_is_directory=True)
        output = alias / "stats" / "result"
    before = set(tmp_path.rglob("*"))
    weights = (source / "model.safetensors").read_bytes()
    rc = configuration(source, tmp_path, dst=output, workdir=work, cache_dir=cache)
    with pytest.raises(ValueError):
        operation(rc, log=lambda _: None)
    assert set(tmp_path.rglob("*")) == before
    assert (source / "model.safetensors").read_bytes() == weights


def test_pruning_disjoint_cache_preserves_published_checkpoint(source, tmp_path):
    from hi2.cache import prune
    from hi2.checkpoint import validate_checkpoint

    cache = tmp_path / "cache"
    rc = configuration(source, tmp_path, cache_dir=cache)
    run(rc, log=lambda _: None)
    published = (rc.dst / "hi2_run.json").read_bytes()
    abandoned = cache / "stats" / "abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / "partial").write_bytes(b"incomplete cache product")
    removed = prune(cache)
    assert [entry["path"] for entry in removed] == [str(abandoned)]
    assert (rc.dst / "hi2_run.json").read_bytes() == published
    assert validate_checkpoint(rc.dst, log=lambda _: None)["status"] == "ok"
