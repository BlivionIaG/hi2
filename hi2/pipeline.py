# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.1+ quantization orchestrator: config, dry-run planning, and run lifecycle."""

from dataclasses import dataclass, field
from pathlib import Path

import regex as re

from .calib import DEFAULT_CALIB_SEQS, DEFAULT_SEQ_LEN, min_calib_tokens
from .checkpoint import DEFAULT_EXCLUDE, is_eligible, open_source, source_map
from .export_v4 import default_bits_v4, quantize_and_export_v4
from .format_v4 import FORMAT_VERSION_V41
from .moe import fused_expert_logical_names, is_fused_expert_tensor
from .runtime import SCHEMA_VERSION, RunSession, atomic_file


@dataclass
class RunConfig:
    """Typed, recipe-serializable configuration for HI2 v4.1+ quantization."""

    src: Path
    dst: Path
    workdir: Path | None = None
    cache_dir: Path | None = None
    format_version: str = FORMAT_VERSION_V41
    mode: str = "auto"
    model_dtype: str = "auto"
    dense_dtype: str = "preserve"
    hardlink_untouched: bool = True
    engram_quant: str = "none"
    moe_layout: str = "auto"
    expert_min_tokens: int = 128
    max_shard_mb: int = 4096
    target_bpw: float = 3.5
    codebook: str = "gauss_lm"
    bits: tuple[int, ...] | None = None
    smooth: float = 0.0
    damp: float = 0.01
    act_order: bool = True
    refine_passes: int = 2
    post_gptq_col_scale: bool = True
    use_sensitivity: bool = True
    calib: Path | list[Path] | None = None
    calib_seqs: int = DEFAULT_CALIB_SEQS
    seq_len: int = DEFAULT_SEQ_LEN
    allow_short_calib: bool = False
    qad: bool = True
    qad_mode: str = "auto"
    qad_layers: str | None = None
    qad_cleanup_encoded: bool = False
    qad_steps: int = 200
    qad_batch: int = 4
    qad_val: int = 8
    qad_lr_w: float = 2e-3
    qad_lr_p: float = 1e-3
    qad_lr_cb: float = 5e-3
    qad_train_norms: bool = False
    qad_kl_layers: int = 0
    qad_surrogate: str = "ste"
    qad_rfs_amp: float = 0.184
    qad_rfs_norm: bool = True
    final_kl: int = 0
    final_batch: int = 2
    final_lr_p: float = 2e-4
    final_lr_cb: float = 3e-4
    final_lr_cs: float = 2e-4
    final_lr_norm: float = 5e-5
    warmup: float = 0.15
    devices: list[str] = field(default_factory=lambda: ["cpu"])
    verify: bool = True
    eval_path: Path | None = None
    eval_seqs: int = 8
    include: str | None = None
    exclude: str = DEFAULT_EXCLUDE
    rot_in: int = 128
    rot_out: int = 1
    v6_profile: str = "fast"
    plain6_include: str | None = None
    tier6_include: str | None = None
    plain8_include: str | None = None
    row_table_quant: str = "none"
    row_table_include: str | None = None
    row_table_bits: int = 4
    qad_manifest: bool = False
    blk_k: int | None = None
    moe_down_bpw: float | None = None
    expert_protect_frac: float = 0.0
    expert_protect_bpw: float | None = None


def calib_paths(value: Path | list[Path] | tuple[Path, ...] | str) -> list[Path]:
    if isinstance(value, (list, tuple)):
        return [Path(p) for p in value]
    return [Path(value)]


def check_inputs(rc: RunConfig, log=print) -> dict:
    """Validate source eligibility without allocating GPU memory."""
    import torch

    from .checkpoint import is_eligible_v5
    from .export_v5 import DEFAULT_ROW_TABLE_INCLUDE
    from .export_v6 import is_eligible_v6

    src = Path(rc.src)
    wmap = source_map(src)
    inc = re.compile(rc.include) if rc.include else None
    exc = re.compile(rc.exclude)
    is_v5 = rc.format_version == "5.0"
    is_v6 = rc.format_version in ("6.0", "6.1")
    is_v56 = is_v5 or is_v6
    p6_re = re.compile(rc.plain6_include) if (is_v6 and rc.plain6_include) else None
    t6_re = re.compile(rc.tier6_include) if (is_v6 and rc.tier6_include) else None
    p8_re = re.compile(rc.plain8_include) if (is_v56 and rc.plain8_include) else None
    rt_re = (
        re.compile(
            rc.row_table_include
            if rc.row_table_include is not None
            else DEFAULT_ROW_TABLE_INCLUDE
        )
        if (is_v56 and rc.row_table_quant != "none")
        else None
    )
    eligible = 0
    fused_expert_tensors = 0
    fused_logical_tensors = 0
    total_weights = 0
    for shard in sorted(set(wmap.values())):
        with open_source(src, shard) as f:
            for name in f.keys():  # noqa: SIM118
                sl = f.get_slice(name)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                dt = torch.float16 if dt_str in ("F16", "BF16", "F32") else torch.int8
                if is_fused_expert_tensor(name, shape, dt, inc, exc):
                    fused_expert_tensors += 1
                    logical = fused_expert_logical_names(name, shape)
                    fused_logical_tensors += len(logical)
                    total_weights += shape[0] * shape[1] * shape[2]
                elif (
                    is_eligible_v6(
                        name,
                        shape,
                        dt,
                        inc,
                        exc,
                        rot_in=rc.rot_in,
                        plain6_include=p6_re,
                        tier6_include=t6_re,
                        plain8_include=p8_re,
                        row_table_include=rt_re,
                    )
                    if is_v6
                    else (
                        is_eligible_v5(
                            name,
                            shape,
                            dt,
                            inc,
                            exc,
                            rot_in=rc.rot_in,
                            plain8_include=p8_re,
                            row_table_include=rt_re,
                        )
                        if is_v5
                        else is_eligible(name, shape, dt, inc, exc)
                    )
                ):
                    eligible += 1
                    total_weights += shape[0] * shape[1]
    total_logical = eligible + fused_logical_tensors
    if total_logical == 0:
        raise ValueError(
            f"{src}: no eligible linear weights (need 2-D float or 3-D fused experts, K % 128 == 0)"
        )
    if rc.calib is not None:
        for p in calib_paths(rc.calib):
            if not Path(p).is_file():
                raise ValueError(f"calibration file not found: {p}")
    if rc.eval_path is not None and not Path(rc.eval_path).is_file():
        raise ValueError(f"evaluation file not found: {rc.eval_path}")
    log(
        f"preflight: {total_logical} eligible logical weights "
        f"({eligible} dense + {fused_expert_tensors} fused 3-D expert tensors, {total_weights:,} weights)"
    )
    return {
        "eligible_tensors": total_logical,
        "eligible_dense_tensors": eligible,
        "fused_expert_tensors": fused_expert_tensors,
        "fused_logical_tensors": fused_logical_tensors,
        "total_weights": total_weights,
    }


def resolve_execution_mode(rc: RunConfig, info: dict, facts: dict) -> tuple[str, str]:
    """Resolve ``(mode, moe_layout)`` from ``rc`` and model metadata."""
    mode = rc.mode
    if mode == "auto":
        is_large = (
            facts.get("fused_expert_tensors", 0) > 0
            or info.get("model_type") == "hy_v4_flash"
            or info.get("shard_bytes", 0) >= 8 * 2**30
        )
        mode = "streaming" if is_large else "in_memory"
    moe_layout = rc.moe_layout
    if moe_layout == "auto":
        moe_layout = (
            "stacked"
            if (mode == "streaming" and facts.get("fused_expert_tensors", 0) > 0)
            else "per-expert"
        )
    return mode, moe_layout


def _materialize_calib(calib: Path | list[Path] | None, workdir: Path) -> Path | None:
    if calib is None:
        return None
    paths = calib_paths(calib)
    if len(paths) == 1:
        return paths[0]
    workdir.mkdir(parents=True, exist_ok=True)
    merged = workdir / "calib_merged.txt"
    with atomic_file(merged) as out:
        for i, p in enumerate(paths):
            if i:
                out.write(b"\n\n")
            out.write(Path(p).read_bytes())
    return merged


def plan(rc: RunConfig, log=print) -> dict:
    """Resolve and validate the HI2 v4.1 quantization plan without mutating disk."""
    from .service import config_dict, output_paths, resolve_config

    resolved = resolve_config(rc, log=log)
    if resolved.format_version in ("6.0", "6.1"):
        from .format_v6 import code_spec_v6, select_v6_code_plan

        v6_plan = select_v6_code_plan(resolved.target_bpw, profile=resolved.v6_profile)
        bits_out = sorted(
            {
                code_spec_v6(v6_plan["low_code"]).code_id,
                code_spec_v6(v6_plan["high_code"]).code_id,
            }
        )
    else:
        bits_out = list(resolved.bits or default_bits_v4(resolved.target_bpw))
    calibrated = resolved.calib is not None
    exec_mode, moe_layout = resolve_execution_mode(
        resolved, resolved._checkpoint_info, resolved._input_facts
    )
    will_qad = bool(resolved.qad and calibrated)
    is_moe = bool(
        resolved._checkpoint_info.get("is_moe")
        or resolved._input_facts.get("fused_expert_tensors", 0) > 0
    )
    phases = [
        "preflight",
        "ptq",
        *(["qad"] if will_qad else []),
        "export",
        *(["verify"] if resolved.verify else []),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "plan",
        "execution_mode": exec_mode,
        "model_dtype": resolved.model_dtype,
        "dense_dtype": resolved.dense_dtype,
        "hardlink_untouched": resolved.hardlink_untouched,
        "engram_quant": resolved.engram_quant,
        "format_version": resolved.format_version,
        **(
            {"v6_profile": resolved.v6_profile}
            if resolved.format_version in ("6.0", "6.1")
            else {}
        ),
        "codebook": resolved.codebook,
        "target_bpw": resolved.target_bpw,
        "bits": bits_out,
        "rounding": "gptq" if calibrated else "nearest",
        "post_gptq_col_scale": bool(resolved.post_gptq_col_scale and calibrated),
        "calibrated": calibrated,
        "calib_tokens_requested": (
            resolved.calib_seqs * resolved.seq_len if calibrated else 0
        ),
        "min_calib_tokens": min_calib_tokens(is_moe=is_moe) if calibrated else 0,
        "allow_short_calib": resolved.allow_short_calib,
        "qad": will_qad,
        "devices": list(resolved.devices),
        "layers": resolved._checkpoint_info.get("layers"),
        "moe_layout": moe_layout,
        "expert_min_tokens": resolved.expert_min_tokens,
        "max_shard_mb": resolved.max_shard_mb,
        "outputs": [str(p) for p in output_paths(resolved)],
        "phases": phases,
        "native_runtime": "not_measured",
        "resource_estimates": resolved._resource_estimates,
        "config": config_dict(resolved),
        "eligible": resolved._input_facts,
        "src": str(resolved.src),
        "dst": str(resolved.dst),
        "workdir": str(resolved.workdir),
    }


def run(rc: RunConfig, log=print) -> dict:
    """Execute HI2 v4.1 quantization + optional QAD under run-ownership locks."""
    from .service import output_paths, resolve_config, run_identity
    from .streaming_v4 import quantize_streaming_v4

    resolved = resolve_config(rc, log=log)
    exec_mode, moe_layout = resolve_execution_mode(
        resolved, resolved._checkpoint_info, resolved._input_facts
    )
    identity = (
        resolved._identity
        if getattr(resolved, "_identity", None) is not None
        else run_identity(resolved)
    )
    outputs = output_paths(resolved)

    with RunSession(resolved.workdir, identity, outputs) as session:
        run_status = "reused" if session.previous is not None else "running"
        run_info = {
            "workdir": str(resolved.workdir.resolve()),
            "run_id": session.run_id,
            "attempt_id": session.attempt_id,
        }
        session.phase("run", run_status, **run_info)
        if hasattr(log, "event"):
            log.event("run", run_status, **run_info)
        session.phase("preflight", "ok", **resolved._input_facts)
        log(
            f"preflight: {resolved._input_facts.get('eligible_tensors', 0)} source tensors"
        )
        calib_file = _materialize_calib(resolved.calib, resolved.workdir)
        bits = resolved.bits or default_bits_v4(resolved.target_bpw)
        has_tok = any(
            (Path(resolved.src) / name).exists()
            for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
        )
        prompts = (
            ()
            if (not has_tok and calib_file is None and resolved.eval_path is None)
            else None
        )
        kwargs = {}
        if prompts is not None:
            kwargs["prompts"] = prompts
        log(
            f"quantize v{resolved.format_version} ({exec_mode}, dtype={resolved.model_dtype}, moe={moe_layout}): "
            f"target_bpw={resolved.target_bpw} codebook={resolved.codebook}"
        )
        log(f"allocate: bits={bits} calibrated={calib_file is not None}")
        if resolved.format_version == "5.0":
            if exec_mode == "streaming":
                from .streaming_v5 import quantize_streaming_v5

                report = quantize_streaming_v5(
                    src=Path(resolved.src),
                    dst=Path(resolved.dst),
                    target_bpw=resolved.target_bpw,
                    calib_path=calib_file,
                    calib_seqs=resolved.calib_seqs,
                    seq_len=resolved.seq_len,
                    allow_short_calib=resolved.allow_short_calib,
                    codebook=resolved.codebook,
                    bits=bits,
                    rot_in=resolved.rot_in,
                    rot_out=resolved.rot_out,
                    plain8_include=resolved.plain8_include,
                    row_table_quant=resolved.row_table_quant,
                    row_table_include=resolved.row_table_include,
                    row_table_bits=resolved.row_table_bits,
                    smooth=resolved.smooth,
                    damp=resolved.damp,
                    act_order=resolved.act_order,
                    refine_passes=resolved.refine_passes,
                    post_gptq_col_scale=resolved.post_gptq_col_scale,
                    moe_layout=moe_layout,
                    expert_min_tokens=resolved.expert_min_tokens,
                    max_shard_mb=resolved.max_shard_mb,
                    model_dtype=resolved.model_dtype,
                    dense_dtype=resolved.dense_dtype,
                    hardlink_untouched=resolved.hardlink_untouched,
                    qad=bool(resolved.qad and calib_file is not None),
                    qad_mode=resolved.qad_mode,
                    qad_steps=resolved.qad_steps,
                    qad_batch=resolved.qad_batch,
                    qad_val=resolved.qad_val,
                    qad_lr_w=resolved.qad_lr_w,
                    qad_lr_p=resolved.qad_lr_p,
                    qad_lr_cb=resolved.qad_lr_cb,
                    qad_surrogate=resolved.qad_surrogate,
                    qad_rfs_amp=resolved.qad_rfs_amp,
                    qad_rfs_norm=resolved.qad_rfs_norm,
                    qad_layers=resolved.qad_layers,
                    devices=resolved.devices,
                    workdir=resolved.workdir / "v5_work",
                    verify=resolved.verify,
                    include=resolved.include,
                    exclude=resolved.exclude,
                    log=log,
                )
            else:
                from .export_v5 import quantize_and_export_v5

                report = quantize_and_export_v5(
                    src=Path(resolved.src),
                    dst=Path(resolved.dst),
                    target_bpw=resolved.target_bpw,
                    calib_path=calib_file,
                    calib_seqs=resolved.calib_seqs,
                    seq_len=resolved.seq_len,
                    allow_short_calib=resolved.allow_short_calib,
                    codebook=resolved.codebook,
                    bits=bits,
                    rot_in=resolved.rot_in,
                    rot_out=resolved.rot_out,
                    plain8_include=resolved.plain8_include,
                    row_table_quant=resolved.row_table_quant,
                    row_table_include=resolved.row_table_include,
                    row_table_bits=resolved.row_table_bits,
                    smooth=resolved.smooth,
                    damp=resolved.damp,
                    act_order=resolved.act_order,
                    refine_passes=resolved.refine_passes,
                    post_gptq_col_scale=resolved.post_gptq_col_scale,
                    use_sensitivity=resolved.use_sensitivity,
                    expert_min_tokens=resolved.expert_min_tokens,
                    qad=bool(resolved.qad and calib_file is not None),
                    qad_steps=resolved.qad_steps,
                    qad_batch=resolved.qad_batch,
                    qad_lr_w=resolved.qad_lr_w,
                    qad_lr_p=resolved.qad_lr_p,
                    qad_lr_cb=resolved.qad_lr_cb,
                    qad_surrogate=resolved.qad_surrogate,
                    qad_rfs_amp=resolved.qad_rfs_amp,
                    device=resolved.devices[0],
                    workdir=resolved.workdir / "v5_work",
                    verify=resolved.verify,
                    include=resolved.include,
                    exclude=resolved.exclude,
                    model_dtype=resolved.model_dtype,
                    log=log,
                )
        elif resolved.format_version in ("6.0", "6.1"):
            if exec_mode == "streaming":
                from .streaming_v6 import quantize_streaming_v6

                report = quantize_streaming_v6(
                    src=Path(resolved.src),
                    dst=Path(resolved.dst),
                    format_version=resolved.format_version,
                    blk_k=resolved.blk_k,
                    moe_down_bpw=resolved.moe_down_bpw,
                    expert_protect_frac=resolved.expert_protect_frac,
                    expert_protect_bpw=resolved.expert_protect_bpw,
                    target_bpw=resolved.target_bpw,
                    profile=resolved.v6_profile,
                    calib_path=calib_file,
                    calib_seqs=resolved.calib_seqs,
                    seq_len=resolved.seq_len,
                    allow_short_calib=resolved.allow_short_calib,
                    rot_in=resolved.rot_in,
                    rot_out=resolved.rot_out,
                    plain6_include=resolved.plain6_include,
                    tier6_include=resolved.tier6_include,
                    plain8_include=resolved.plain8_include,
                    row_table_quant=resolved.row_table_quant,
                    row_table_include=resolved.row_table_include,
                    row_table_bits=resolved.row_table_bits,
                    damp=resolved.damp,
                    use_sensitivity=resolved.use_sensitivity,
                    moe_layout=moe_layout,
                    expert_min_tokens=resolved.expert_min_tokens,
                    max_shard_mb=resolved.max_shard_mb,
                    model_dtype=resolved.model_dtype,
                    dense_dtype=resolved.dense_dtype,
                    hardlink_untouched=resolved.hardlink_untouched,
                    qad=bool(resolved.qad and calib_file is not None),
                    qad_steps=resolved.qad_steps,
                    qad_batch=resolved.qad_batch,
                    qad_val=resolved.qad_val,
                    qad_lr_p=resolved.qad_lr_p,
                    qad_lr_cb=resolved.qad_lr_cb,
                    devices=resolved.devices,
                    workdir=resolved.workdir / "v6_work",
                    verify=resolved.verify,
                    include=resolved.include,
                    exclude=resolved.exclude,
                    log=log,
                )
            else:
                from .export_v6 import quantize_and_export_v6

                report = quantize_and_export_v6(
                    src=Path(resolved.src),
                    dst=Path(resolved.dst),
                    format_version=resolved.format_version,
                    blk_k=resolved.blk_k,
                    target_bpw=resolved.target_bpw,
                    profile=resolved.v6_profile,
                    calib_path=calib_file,
                    calib_seqs=resolved.calib_seqs,
                    seq_len=resolved.seq_len,
                    allow_short_calib=resolved.allow_short_calib,
                    rot_in=resolved.rot_in,
                    rot_out=resolved.rot_out,
                    plain6_include=resolved.plain6_include,
                    tier6_include=resolved.tier6_include,
                    plain8_include=resolved.plain8_include,
                    row_table_quant=resolved.row_table_quant,
                    row_table_include=resolved.row_table_include,
                    row_table_bits=resolved.row_table_bits,
                    damp=resolved.damp,
                    use_sensitivity=resolved.use_sensitivity,
                    qad=bool(resolved.qad and calib_file is not None),
                    qad_steps=resolved.qad_steps,
                    qad_batch=resolved.qad_batch,
                    qad_lr_p=resolved.qad_lr_p,
                    qad_lr_cb=resolved.qad_lr_cb,
                    qad_manifest=resolved.qad_manifest,
                    device=resolved.devices[0],
                    workdir=resolved.workdir / "v6_work",
                    verify=resolved.verify,
                    include=resolved.include,
                    exclude=resolved.exclude,
                    model_dtype=resolved.model_dtype,
                    log=log,
                )
        elif exec_mode == "streaming":
            report = quantize_streaming_v4(
                src=Path(resolved.src),
                dst=Path(resolved.dst),
                target_bpw=resolved.target_bpw,
                calib_path=calib_file,
                calib_seqs=resolved.calib_seqs,
                seq_len=resolved.seq_len,
                allow_short_calib=resolved.allow_short_calib,
                codebook=resolved.codebook,
                bits=bits,
                smooth=resolved.smooth,
                damp=resolved.damp,
                act_order=resolved.act_order,
                refine_passes=resolved.refine_passes,
                post_gptq_col_scale=resolved.post_gptq_col_scale,
                moe_layout=moe_layout,
                expert_min_tokens=resolved.expert_min_tokens,
                max_shard_mb=resolved.max_shard_mb,
                model_dtype=resolved.model_dtype,
                dense_dtype=resolved.dense_dtype,
                hardlink_untouched=resolved.hardlink_untouched,
                engram_quant=resolved.engram_quant,
                qad=bool(resolved.qad and calib_file is not None),
                qad_mode=resolved.qad_mode,
                qad_steps=resolved.qad_steps,
                qad_batch=resolved.qad_batch,
                qad_val=resolved.qad_val,
                qad_lr_w=resolved.qad_lr_w,
                qad_lr_p=resolved.qad_lr_p,
                qad_layers=resolved.qad_layers,
                qad_cleanup_encoded=resolved.qad_cleanup_encoded,
                devices=resolved.devices,
                workdir=resolved.workdir / "v4_work",
                verify=resolved.verify,
                include=resolved.include,
                exclude=resolved.exclude,
                log=log,
            )
        else:
            report = quantize_and_export_v4(
                src=Path(resolved.src),
                dst=Path(resolved.dst),
                target_bpw=resolved.target_bpw,
                calib_path=calib_file,
                calib_seqs=resolved.calib_seqs,
                seq_len=resolved.seq_len,
                allow_short_calib=resolved.allow_short_calib,
                codebook=resolved.codebook,
                bits=bits,
                smooth=resolved.smooth,
                damp=resolved.damp,
                act_order=resolved.act_order,
                refine_passes=resolved.refine_passes,
                post_gptq_col_scale=resolved.post_gptq_col_scale,
                use_sensitivity=resolved.use_sensitivity,
                qad=bool(resolved.qad and calib_file is not None),
                qad_steps=resolved.qad_steps,
                qad_batch=resolved.qad_batch,
                qad_val=resolved.qad_val,
                qad_lr_w=resolved.qad_lr_w,
                qad_lr_p=resolved.qad_lr_p,
                qad_train_norms=resolved.qad_train_norms,
                qad_kl_layers=resolved.qad_kl_layers,
                qad_surrogate=resolved.qad_surrogate,
                qad_rfs_amp=resolved.qad_rfs_amp,
                qad_rfs_norm=resolved.qad_rfs_norm,
                final_kl=resolved.final_kl,
                final_batch=resolved.final_batch,
                final_lr_p=resolved.final_lr_p,
                final_lr_cb=resolved.final_lr_cb,
                final_lr_cs=resolved.final_lr_cs,
                final_lr_norm=resolved.final_lr_norm,
                warmup=resolved.warmup,
                device=resolved.devices[0],
                workdir=resolved.workdir / "v4_work",
                eval_path=resolved.eval_path,
                eval_seqs=resolved.eval_seqs,
                verify=resolved.verify,
                include=resolved.include,
                exclude=resolved.exclude,
                model_dtype=resolved.model_dtype,
                **kwargs,
            )
        log(
            f"encode: {report['quantized_layers']} layers, "
            f"{report['actual_quant_bpw']:.3f} actual bpw"
        )
        if hasattr(log, "event"):
            log.event(
                "encode", "completed", quantized_layers=report["quantized_layers"]
            )
        session.phase("encode", "completed")
        log(f"validation: recording committed v{resolved.format_version} checkpoint")
        session.phase("validation", "running")
        if hasattr(log, "event"):
            log.event("export", "completed", format_version=resolved.format_version)
        session.phase("export", "ok", format_version=resolved.format_version)
        session.complete(report)
        return report
