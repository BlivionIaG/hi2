# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""``hi2 quantize|verify|eval|quality|export-dense|export-portable|size|calib|cache`` (or ``python -m hi2``).

``quantize`` writes HI2 v6.2 by default (``u24_trellis`` + strip rate allocation +
``1D FWHT-128`` + GPTQ + layer-wise QAD). Production defaults use ``quality`` code
selection, 256x2048 = 524,288 calibration tokens, and QAD; ``--allow-nonproduction``
is required for fast/no-QAD/data-free/short-calibration research and smoke runs.
``--format-version 5.0`` selects HI2 v5.0 (scalar A8). HI2 v6.0/v6.1 are legacy
read-only profiles; ``6.3`` normalizes to ``6.2``.
"""

import argparse
import json
import os
import sys
from contextlib import contextmanager, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .calib import (
    DEFAULT_CALIB_SEQS,
    DEFAULT_CALIB_TOKENS,
    DEFAULT_SEQ_LEN,
    MIN_QAD_CALIB_TOKENS_DENSE,
    validate_calib_budget,
)

RESULT_SCHEMA_VERSION = 1


class _UsageError(ValueError):
    def __init__(self, message, command=None):
        super().__init__(message)
        self.command = command


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message, self.prog.partition(" ")[2] or None)


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    pass


def _version() -> str:
    try:
        return f"hi2 {version('hi2')}"
    except PackageNotFoundError:
        return f"hi2 (uninstalled source checkout: {Path(__file__).parent.parent})"


@contextmanager
def _stderr_logs():
    """Keep Python, subprocess and native stdout chatter off the result channel.

    This is a process-wide CLI boundary, not a redirection for concurrent service
    requests. Services should pass their own log callbacks to the core APIs.
    """
    import ctypes

    # Native libraries may buffer C stdout even after their Python call returns.
    fflush = ctypes.CDLL("msvcrt" if os.name == "nt" else None).fflush
    fflush.argtypes = [ctypes.c_void_p]
    fflush.restype = ctypes.c_int
    sys.stdout.flush()
    sys.stderr.flush()
    fflush(None)
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            try:
                yield
            finally:
                sys.stdout.flush()
                fflush(None)
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def _parse_bits(tokens: list[str] | None) -> tuple[int, ...] | None:
    if tokens is None:
        return None
    bits = tuple(int(part) for tok in tokens for part in str(tok).split(",") if part)
    if not bits:
        raise ValueError("--bits cannot be empty")
    return bits


def _add_quantize_args(
    parser: argparse.ArgumentParser, *, is_alias: bool = False
) -> None:
    parser.add_argument("src", type=Path, help="source HF model directory")
    parser.add_argument("dst", type=Path, help="output checkpoint directory")

    common = parser.add_argument_group("common workflow and resource controls")
    common.add_argument(
        "--target-bpw",
        type=float,
        default=3.5,
        help="model-wide target bits per weight (default: 3.5)",
    )
    common.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow the checkpoint's custom modeling code (e.g. LFM3-Omni)",
    )
    common.add_argument(
        "--bpw-map",
        default=None,
        help=(
            "per-module target bpw overrides, 'regex=bpw[,regex=bpw]'; "
            "first match wins; put specific rules first (v6.2)"
        ),
    )
    common.add_argument(
        "--format-version",
        choices=("5.0", "6.2", "6.3"),
        default="6.2",
        help=(
            "HI2 checkpoint format version (6.2 default = v6.2; 6.3 normalizes to "
            "6.2; 5.0 = v5-A8; v6.0/v6.1 are legacy read-only profiles)"
        ),
    )
    common.add_argument(
        "--mode",
        choices=("auto", "in_memory", "streaming"),
        default="auto",
        help="execution mode: auto selects streaming for fused 3-D MoE or large (>=8 GiB) models",
    )
    common.add_argument(
        "--dtype",
        dest="model_dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="model load dtype during calibration (auto keeps native checkpoint dtype, never fp32)",
    )
    common.add_argument(
        "--dense-dtype",
        dest="dense_dtype",
        choices=("preserve", "float16"),
        default="preserve",
        help="cast non-quantized BF16 tensors (except Engram lookup tables) to float16 on export",
    )
    common.add_argument(
        "--no-hardlink",
        dest="hardlink_untouched",
        action="store_false",
        default=True,
        help="copy untouched shards instead of hardlinking when exporting",
    )
    common.add_argument(
        "--engram-quant",
        choices=("none", "int8"),
        default="none",
        help="quantize 2-D Engram embedding tables to per-row symmetric INT8 + FP16 scales",
    )
    common.add_argument(
        "--moe-layout",
        choices=("auto", "stacked", "per-expert"),
        default="auto",
        help="routed expert export layout: stacked uses hi2v6_part_off / hi2v5_part_off",
    )
    common.add_argument(
        "--expert-min-tokens",
        type=int,
        default=128,
        help="minimum calibration tokens per expert before blending layer-average Hessian",
    )
    common.add_argument(
        "--max-shard-mb",
        type=int,
        default=4096,
        help="maximum shard size in MiB for streaming multi-shard export",
    )
    common.add_argument(
        "--codebook",
        choices=("u24_trellis", "gauss_lm_i8", "gauss_lm"),
        default=None,
        help="centroid codebook table (defaults to u24_trellis for v6.2, gauss_lm_i8 for v5.0)",
    )
    common.add_argument(
        "--bits",
        nargs="+",
        default=None,
        help="allowed bit widths from {2,3,4} (or {2,3,4,8} for v5.0); omitted selects (3,4) at >=3.2 bpw else (2,3,4)",
    )
    common.add_argument(
        "--rot-in",
        type=int,
        choices=(128, 256, 512),
        default=128,
        help="v5.0 input FWHT block size (default 128; must divide K and K/TP)",
    )
    common.add_argument(
        "--rot-out",
        type=int,
        choices=(1, 128),
        default=1,
        help="v5.0 selective output rotation on w2/down_proj/o_proj only (never w13)",
    )
    common.add_argument(
        "--encode-devices",
        default=None,
        help="comma list of cuda devices for a per-tensor encode pool (e.g. cuda:0,cuda:1)",
    )
    common.add_argument(
        "--v62-candidates",
        default=None,
        help="comma list of codec names for v6.2 rate allocation (default: built-in 6)",
    )
    common.add_argument(
        "--v6-profile",
        choices=("fast", "quality"),
        default="quality",
        help=(
            "v6.2 code schedule profile (quality default; fast is non-production "
            "and requires --allow-nonproduction)"
        ),
    )
    common.add_argument(
        "--allow-nonproduction",
        action="store_true",
        default=False,
        help=(
            "explicitly allow non-production settings: --no-qad/PTQ-only, data-free "
            "PTQ without --calib, --allow-short-calib, and --v6-profile fast; "
            "NOT recommended for production checkpoints"
        ),
    )
    common.add_argument(
        "--plain6-include",
        default=None,
        help="v6.2 regex matching linear projections to pin to plain6 (6-bit signed int6)",
    )
    common.add_argument(
        "--tier6-include",
        default=None,
        help="v6.2 regex matching linear projections to pin to 6.0 bpw trellis (u24_p3sum_f4/u24_p4sum_f4)",
    )
    common.add_argument(
        "--plain8-include",
        default=None,
        help="v5.0/v6.2 regex matching sensitive linear projections to pin to plain8 (8-bit direct int8)",
    )
    common.add_argument(
        "--qad-manifest",
        action="store_true",
        help="v6.2 emit qheal manifest alongside checkpoint when in-memory QAD runs",
    )
    common.add_argument(
        "--blk-k",
        type=int,
        default=None,
        help=(
            "v6.2 per-block scale group size along K (default auto: off at <=2.5 bpw, "
            "on at >=3.0 bpw; explicit value overrides, must be a multiple of --rot-in)"
        ),
    )
    common.add_argument(
        "--moe-down-bpw",
        type=float,
        default=None,
        help="v6.2 optional target bpw override for MoE down_proj / w2",
    )
    common.add_argument(
        "--expert-protect-frac",
        type=float,
        default=0.0,
        help="v6.2 fraction of top sensitive experts per layer to promote to higher bpw",
    )
    common.add_argument(
        "--expert-protect-bpw",
        type=float,
        default=None,
        help="v6.2 target bpw for promoted experts gate/up_proj (default: min(8.0, target_bpw + 0.5))",
    )
    common.add_argument(
        "--row-table-quant",
        choices=("none", "int8row", "packedrow"),
        default="none",
        help="v5.0 unrotated row lookup table compression for embeddings / PLE / engram tables",
    )
    common.add_argument(
        "--row-table-include",
        default=None,
        help="v5.0 regex selecting 2-D lookup tables for --row-table-quant (default: embeddings + PLE/engram)",
    )
    common.add_argument(
        "--row-table-bits",
        type=int,
        choices=(2, 3, 4),
        default=4,
        help="bit width when --row-table-quant packedrow is selected",
    )
    common.add_argument(
        "--calib",
        default=None,
        help=".txt or text-field .jsonl (comma-separated for multiple files). "
        "Production QAD needs >=262,144 dense / >=524,288 MoE tokens; prefer a "
        "mixed-domain corpus built with `hi2 calib`. Omitting --calib runs data-free "
        "nearest PTQ and requires --allow-nonproduction (NOT recommended for production)",
    )
    common.add_argument(
        "--dry-run",
        action="store_true",
        help="check inputs and print the resolved plan without quantizing",
    )
    common.add_argument(
        "--devices",
        default="auto",
        help="auto uses the visible accelerator, else CPU; cpu, cuda:0, cuda:0,cuda:1 "
        "(HIP on ROCm), or mps (Apple Metal). Narrow CUDA auto with "
        "HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES",
    )
    common.add_argument(
        "--device",
        dest="device_alias",
        default=None,
        help="single accelerator override (alias for --devices)"
        if is_alias
        else argparse.SUPPRESS,
    )
    common.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="run state and resume directory (when omitted: <dst>.work)",
    )
    common.add_argument(
        "--qad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="distill every layer after PTQ when calibrated (mandatory in production); "
        "--no-qad = PTQ-only fallback, requires --allow-nonproduction and is NOT "
        "recommended for production quality",
    )

    data = parser.add_argument_group("calibration, refinement and evaluation")
    data.add_argument(
        "--calib-seqs",
        type=int,
        default=DEFAULT_CALIB_SEQS,
        help="calibration sequences of --seq-len tokens "
        "(default 256x2048 = 524,288; production QAD floors: 262,144 dense / "
        "524,288 MoE; below requires --allow-short-calib + --allow-nonproduction)",
    )
    data.add_argument(
        "--calib-samples",
        dest="calib_seqs",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    data.add_argument(
        "--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="tokens per sequence"
    )
    data.add_argument(
        "--allow-short-calib",
        action="store_true",
        default=False,
        help="allow calibration budgets below the QAD floors (262,144 dense / "
        "524,288 MoE, or PTQ floors); requires --allow-nonproduction and is for "
        "quick smoke tests only (NOT recommended / non-conformant for production)",
    )
    data.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="persistent cache root; see `hi2 cache`",
    )
    data.add_argument(
        "--no-cache",
        action="store_true",
        help="keep working artifacts inside --workdir only",
    )
    data.add_argument(
        "--smooth", type=float, default=0.0, help="channel smoothing alpha (0 = off)"
    )
    data.add_argument(
        "--damp", type=float, default=0.01, help="Hessian damping for GPTQ"
    )
    data.add_argument(
        "--act-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="round columns in descending Hessian-diagonal order",
    )
    data.add_argument(
        "--refine-passes",
        type=int,
        default=2,
        help="post-GPTQ local code refinement passes",
    )
    data.add_argument(
        "--post-gptq-col-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="closed-form Hessian-optimal post-GPTQ col_scale polish on dense and "
        "MoE w2 (down_proj) projections (skipped on MoE w13 to preserve R_out=T prefill)",
    )
    data.add_argument(
        "--sensitivity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="weight row bit allocation using Hessian sensitivity",
    )
    data.add_argument(
        "--eval",
        type=Path,
        default=None,
        help="optional held-out text for inline KLD/PPL check during export",
    )
    data.add_argument("--eval-seqs", type=int, default=8)
    data.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify exported checkpoint structure and dequantized error",
    )
    data.add_argument(
        "--include",
        default=None,
        help="regex: only these weights (looped models default to routed experts)",
    )
    data.add_argument(
        "--exclude",
        default=None,
        help="regex: keep dense; omitted uses default exclusions",
    )

    qad_group = parser.add_argument_group("quantization-aware distillation")
    qad_group.add_argument(
        "--qad-mode",
        choices=("auto", "ste", "scales"),
        default="auto",
        help="streaming QAD mode: auto picks STE latents when VRAM allows (recommended); "
        "scales is a faster VRAM-saving fallback (not recommended when STE fits)",
    )
    qad_group.add_argument(
        "--qad-layers",
        default=None,
        help="subset of layers for streaming QAD (e.g. '1' or '1-5'); default all",
    )
    qad_group.add_argument(
        "--qad-cleanup-encoded",
        action="store_true",
        default=False,
        help="unlink intermediate workdir/encoded layer safetensors once qad_encoded commits",
    )
    qad_group.add_argument("--qad-steps", type=int, default=200)
    qad_group.add_argument("--qad-batch", type=int, default=4)
    qad_group.add_argument("--qad-val", type=int, default=8)
    qad_group.add_argument("--qad-lr-w", type=float, default=2e-3)
    qad_group.add_argument("--qad-lr-p", type=float, default=1e-3)
    qad_group.add_argument("--qad-seq-len", type=int, default=None,
        help="split QAD calibration windows into chunks of this length")
    qad_group.add_argument("--qad-lr-cb", type=float, default=5e-3)
    qad_group.add_argument(
        "--qad-train-norms", action=argparse.BooleanOptionalAction, default=False
    )
    qad_group.add_argument("--qad-kl-layers", type=int, default=0)
    qad_group.add_argument(
        "--qad-surrogate",
        choices=("ste", "rfs"),
        default="ste",
        help="backward gradient surrogate for codebook rounding (default: ste; opt-in rfs = arXiv:2612.00568)",
    )
    qad_group.add_argument(
        "--qad-rfs-amp",
        type=float,
        default=0.184,
        help="Rotated Fourier Surrogate amplitude A in [0.0, 0.2206] (default: 0.184)",
    )
    qad_group.add_argument(
        "--qad-rfs-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mean-normalize RFS gradient multipliers per group during QAD",
    )
    qad_group.add_argument("--final-kl", type=int, default=0)
    qad_group.add_argument("--final-batch", type=int, default=2)


def cache_command(a) -> dict:
    from . import cache as C

    root = a.cache_dir or C.default_root()
    if a.action == "prune":
        gone = C.prune(root, a.older_than, a.keep_gb, a.digest, a.dry_run)
        return {
            "root": str(root),
            "dry_run": a.dry_run,
            "removed": [f"{e['kind']}/{e['digest']}" for e in gone],
            "freed_gib": round(sum(e["bytes"] for e in gone) / 2**30, 3),
        }
    es = C.entries(root)
    by_kind: dict[str, float] = {}
    for e in es:
        by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + e["bytes"] / 2**30
    out = {
        "root": str(root),
        "entries": len(es),
        "gib": round(sum(e["bytes"] for e in es) / 2**30, 3),
        "gib_by_kind": {k: round(v, 3) for k, v in by_kind.items()},
    }
    if a.action == "list":
        import time

        out["list"] = [
            {
                "entry": f"{e['kind']}/{e['digest']}",
                "gib": round(e["bytes"] / 2**30, 3),
                "complete": e["complete"],
                "last_used": time.strftime(
                    "%Y-%m-%d %H:%M", time.localtime(e["last_used"])
                ),
                "model": (e["key"] or {}).get("_src"),
                "calib": (e["key"] or {}).get("_calib"),
            }
            for e in es
        ]
    return out


def resolve_devices(spec: str) -> list[str]:
    """``auto`` = the visible accelerator, else CPU; otherwise a comma list.

    ``auto`` returns ``mps`` on Apple Metal, ``cuda:N`` on CUDA/ROCm, and
    ``cpu`` when no accelerator is visible. Narrow CUDA auto with
    ``HIP_VISIBLE_DEVICES`` / ``CUDA_VISIBLE_DEVICES``; MPS has one device.
    """
    if spec != "auto":
        return [d for d in spec.split(",") if d]
    import torch

    acc = getattr(torch, "accelerator", None)
    if acc is not None and acc.is_available():
        current = acc.current_accelerator()
        if current is not None:
            if current.type == "mps":
                return ["mps"]
            return [f"{current.type}:{i}" for i in range(acc.device_count())] or [
                "cpu"
            ]
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    if torch.backends.mps.is_available():
        return ["mps"]
    return ["cpu"]


def build_parser() -> argparse.ArgumentParser:
    """Build help and parse arguments without importing any compute modules."""
    ap = _Parser(
        prog="hi2",
        formatter_class=_HelpFormatter,
        description="Prepare calibration data, plan and quantize HF checkpoints to HI2 v6.2 (default) or v5.0, then verify or evaluate.",
        epilog=(
            "Start here:\n"
            "  hi2 calib calib.txt corpus.jsonl --holdout heldout.txt\n"
            "  hi2 quantize MODEL OUT --calib calib.txt --dry-run\n"
            "  hi2 quantize MODEL OUT --calib calib.txt --devices cuda:0\n"
            "  hi2 quantize MODEL OUT --allow-nonproduction --no-qad --devices cuda:0\n\n"
            "Production quantization uses HI2 v6.2, v6_profile=quality, 256x2048 =\n"
            "524,288 calibration tokens, and layer-wise QAD. PTQ-only (--no-qad),\n"
            "data-free runs, --allow-short-calib, and --v6-profile fast are non-production\n"
            "and require --allow-nonproduction. HI2 v6.0/v6.1 remain readable legacy\n"
            "profiles; 6.3 normalizes to 6.2. Auto devices means every visible GPU, else CPU.\n"
            "Recovery: rerun the same command with the same workdir; do not change the\n"
            "recipe when reusing resume state. See docs/usage.md and COMMAND --help.\n"
            "--json emits one versioned result/error object; logs always go to stderr.\n"
            "Help and version remain plain text, including with --json."
        ),
    )
    ap.add_argument("--version", action="version", version=_version())
    ap.add_argument(
        "--json", action="store_true", help="versioned JSON result or error"
    )
    ap.add_argument(
        "--quiet", action="store_true", help="suppress progress diagnostics"
    )
    ap.add_argument(
        "--debug", action="store_true", help="include failure tracebacks on stderr"
    )
    ap.add_argument("--log-format", choices=("text", "jsonl"), default="text")
    sub = ap.add_subparsers(dest="cmd", required=True, title="workflows")

    def command(name, help):
        parser = sub.add_parser(
            name,
            help=help,
            description=help,
            formatter_class=_HelpFormatter,
            epilog=f"Examples and input formats: docs/usage.md ({name}).",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="versioned JSON result or error; diagnostics go to stderr",
        )
        parser.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS)
        parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)
        parser.add_argument(
            "--log-format", choices=("text", "jsonl"), default=argparse.SUPPRESS
        )
        return parser

    q = command(
        "quantize",
        "HF checkpoint -> HI2 checkpoint (v6.2 default; --format-version 5.0 selects v5-A8; v6.0/v6.1 are read-only legacy)",
    )
    _add_quantize_args(q, is_alias=False)
    q.epilog = (
        f"Defaults: --format-version {q.get_default('format_version')}, "
        f"--v6-profile {q.get_default('v6_profile')}, --qad={q.get_default('qad')}, "
        f"--calib-seqs {q.get_default('calib_seqs')} x --seq-len "
        f"{q.get_default('seq_len')} = {DEFAULT_CALIB_TOKENS:,} tokens.\n"
        f"Default cost: --devices {q.get_default('devices')} selects the visible GPU,\n"
        "else CPU. Production requires calibration, QAD, quality profile, and the QAD\n"
        "calibration floors (262,144 dense / 524,288 MoE). PTQ-only (--no-qad),\n"
        "data-free runs, --allow-short-calib, and --v6-profile fast are non-production\n"
        "and require --allow-nonproduction (NOT recommended for production checkpoints).\n\n"
        "Plan:       hi2 quantize MODEL OUT --calib calib.txt --dry-run\n"
        "Production: hi2 quantize MODEL OUT --calib calib.txt --devices cuda:0\n"
        "PTQ only:   hi2 quantize MODEL OUT --calib calib.txt --no-qad --allow-nonproduction\n"
        "Apple Metal: hi2 quantize MODEL OUT --devices mps\n"
        "Data-free:  hi2 quantize MODEL OUT --allow-nonproduction --devices cpu\n"
        "Recovery: rerun the same command and workdir; cached/completed work is reused.\n"
        "Examples: docs/usage.md and docs/format-spec-v6.md."
    )

    h4 = command(
        "hi4", "HF checkpoint -> HI4 v0 checkpoint (int4 W4A4, v_dot8_i32_i4)"
    )
    h4.add_argument("src", type=Path)
    h4.add_argument("dst", type=Path)
    h4.add_argument("--include", default=None, help="regex: only these weights")
    h4.add_argument("--exclude", default=None, help="regex: keep dense")
    h4.add_argument("--calib", type=Path, default=None, help=".txt or text-field .jsonl")
    h4.add_argument("--calib-seqs", type=int, default=128)
    h4.add_argument("--seq-len", type=int, default=2048)
    h4.add_argument("--allow-short-calib", action="store_true")
    h4.add_argument("--device", default="cuda:0")
    h4.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto"
    )
    h4.add_argument("--trust-remote-code", action="store_true")
    h4.add_argument("--damp", type=float, default=0.01)
    h4.add_argument(
        "--group", type=int, choices=(16, 32), default=32,
        help="stage-2 / activation group size (16 costs +0.25 bpw)",
    )
    h4.add_argument("--no-gptq", dest="gptq", action="store_false")
    h4.add_argument("--no-qad", dest="qad", action="store_false")
    h4.add_argument("--no-act-order", dest="act_order", action="store_false")
    h4.add_argument(
        "--escape-rows-frac", type=float, default=0.0,
        help="fraction of output rows stored as A8 (int8) escapes",
    )
    h4.add_argument(
        "--escape-cols-frac", type=float, default=0.0,
        help="fraction of rotated input columns stored as A8 escapes",
    )
    h4.add_argument(
        "--no-act-qad", dest="activation_qad", action="store_false",
        help="disable the runtime per-group activation scale/zp QAD search",
    )
    h4.add_argument("--no-verify", dest="verify", action="store_false")
    v = command(
        "verify",
        "reload an HI2 checkpoint and compare (sampled numerical verification)",
    )
    v.add_argument("src", type=Path)
    v.add_argument("dst", type=Path)
    v.add_argument(
        "--max-tensors",
        type=int,
        default=8,
        help="maximum tensors to compare numerically",
    )
    x = command(
        "export-dense", "write the dequantised model as a plain fp16 HF directory"
    )
    x.add_argument("src", type=Path)
    x.add_argument("dst", type=Path)
    x.add_argument("out", type=Path)
    e = command(
        "eval",
        "perplexity / KLD vs the original (dense numerical check, not native kernels)",
    )
    e.add_argument("src", type=Path)
    e.add_argument("dst", type=Path)
    e.add_argument(
        "--text", type=Path, required=True, help="held-out .txt or text-field .jsonl"
    )
    e.add_argument("--samples", type=int, default=8, help="evaluation sequences")
    e.add_argument("--seq-len", type=int, default=2048, help="tokens per sequence")
    e.add_argument(
        "--skip-tokens",
        type=int,
        default=0,
        help="skip leading tokens (the calibration region)",
    )
    e.add_argument(
        "--device",
        default="cpu",
        help="device or comma-separated list to split the model layer-wise across GPUs",
    )
    e.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="math dtype of both models; float16 when an fp32 copy does not fit",
    )
    e.add_argument("--trust-remote-code", action="store_true")
    z = command(
        "size", "where checkpoint bytes go (headers only; human table unless --json)"
    )
    z.add_argument("dst", type=Path, help="HI2 checkpoint")
    z.add_argument("--src", type=Path, default=None, help="source model, for the ratio")
    z.add_argument("--by", choices=("kind", "layer", "tensor"), default="kind")
    z.add_argument(
        "--top", type=int, default=20, help="rows of the human breakdown table"
    )

    k = command("calib", "build mixed-domain calibration and optional held-out text")
    k.add_argument("out", type=Path, help="calibration text to write")
    k.add_argument(
        "sources",
        nargs="+",
        help="SRC or SRC:WEIGHT; .txt, or .json/.jsonl with text or chat records. "
        "Direct quantize accepts only text-field JSONL, not chat records",
    )
    k.add_argument(
        "--tokens",
        type=int,
        default=DEFAULT_CALIB_TOKENS,
        help=f"target calibration tokens (default {DEFAULT_CALIB_TOKENS:,} mixed-domain; "
        "<262,144 refused unless --allow-short-calib; production QAD floors are "
        "262,144 dense / 524,288 MoE)",
    )
    k.add_argument(
        "--allow-short-calib",
        action="store_true",
        default=False,
        help="allow --tokens below the 65,536-token floor (quick smoke tests / eval "
        "splits only; NOT recommended for production calibration; production QAD "
        "needs 262,144 dense / 524,288 MoE tokens)",
    )
    k.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="local model/tokenizer directory for actual token counts (omitted: characters/4 estimate)",
    )
    templates = k.add_mutually_exclusive_group()
    templates.add_argument(
        "--chat-template",
        action="store_true",
        help="explicitly render chat records with --tokenizer's template; plain text is unchanged",
    )
    templates.add_argument(
        "--chat-template-file",
        type=Path,
        default=None,
        help="explicit Jinja chat template override; requires --tokenizer",
    )
    k.add_argument(
        "--holdout", type=Path, default=None, help="distinct held-out text output"
    )
    k.add_argument(
        "--holdout-tokens", type=int, default=200_000, help="target held-out tokens"
    )
    k.add_argument(
        "--min-holdout-tokens",
        type=int,
        default=1,
        help="minimum held-out tokens; for eval use samples x seq-len + skip-tokens. "
        "Counts are estimates unless --tokenizer is supplied",
    )
    k.add_argument(
        "--holdout-share",
        type=float,
        default=0.2,
        help="share of each source's documents reserved for held-out text",
    )
    k.epilog = (
        "Plain mixer: hi2 calib calib.txt corpus.jsonl --holdout heldout.txt\n"
        "Chat template: hi2 calib calib.txt chats.jsonl --tokenizer MODEL --chat-template\n"
        "Rendering is opt-in, deterministic and recorded with tokenizer/template identity.\n"
        "Text records and .txt are not reformatted. Feed the prepared .txt to quantize.\n"
        "Examples and split/token budgets: docs/usage.md."
    )
    c = command("cache", "list, size or prune the persistent cache")
    c.add_argument("action", choices=("list", "size", "prune"))
    c.add_argument("--cache-dir", type=Path, default=None)
    c.add_argument("--older-than", type=float, default=None, help="days unused")
    c.add_argument("--keep-gb", type=float, default=None, help="prune LRU down to this")
    c.add_argument("--digest", action="append", default=None, help="remove this entry")
    c.add_argument(
        "--dry-run", action="store_true", help="describe pruning without deleting"
    )
    command("doctor", "inspect the installed backend without running a model")
    inspect = command(
        "inspect", "inspect model/artifact metadata and compatibility evidence"
    )
    inspect.add_argument("path", type=Path)
    status = command(
        "status", "read run ownership, phase outcomes and safe recovery guidance"
    )
    status.add_argument("workdir", type=Path)
    validate = command("validate", "fully validate every tensor in an HI2 artifact")
    validate.add_argument("path", type=Path)
    vspec = command(
        "verify-spec",
        "run normative HI2 v6.2 / v6.1 / v6.0 / v5.0 conformance vectors and optional checkpoint / --plant-fault check",
    )
    vspec.add_argument(
        "--format-version",
        choices=("5.0", "6.0", "6.1", "6.2", "6.3"),
        default=None,
        help="spec conformance version (defaults to checkpoint's format_version or 6.1)",
    )
    vspec.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="optional HI2 v5.0 / v6.0 / v6.1 / v6.2 / v6.3 checkpoint directory to validate against wire spec + SHA-256 manifest",
    )
    vspec.add_argument(
        "--plant-fault",
        choices=(
            "payload_bit",
            "scale_byte",
            "blk_scale_byte",
            "header_rot_in",
            "header_rot_out",
            "block_nbits",
            "row_table_bit",
            "fine_word",
            "tile_code_id",
            "cb3_byte",
            "plain6_bit",
        ),
        default=None,
        help="negative control: plant a single-bit corruption and verify detection (must exit non-zero)",
    )
    portable = command(
        "export-portable",
        "materialize a portable HI2 artifact without dense conversion",
    )
    portable.add_argument("src", type=Path)
    portable.add_argument("out", type=Path)
    portable.add_argument("--assets-from", type=Path)
    qe = command(
        "quantize-engram",
        "quantize 2-D Engram embedding tables in an exported checkpoint to per-row INT8 + FP16 scales",
    )
    qe.add_argument("dst", type=Path, help="exported HI2 checkpoint directory")
    qe.add_argument(
        "--devices",
        default="auto",
        help="auto uses every visible GPU, else CPU; cpu or cuda:0,cuda:1...",
    )
    qe.add_argument(
        "--chunk-rows",
        type=int,
        default=1_048_576,
        help="rows processed per streaming chunk",
    )
    quality = command(
        "quality", "measure final dense numerical quality and enforce acceptance gates"
    )
    quality.add_argument("src", type=Path)
    quality.add_argument("dst", type=Path)
    quality.add_argument("--text", type=Path, required=True)
    quality.add_argument("--exclude-data", type=Path, action="append", default=[])
    quality.add_argument("--max-kld", type=float)
    quality.add_argument("--max-ppl-ratio", type=float)
    quality.add_argument("--samples", type=int, default=8)
    quality.add_argument("--seq-len", type=int, default=2048)
    quality.add_argument("--device", default="cpu")
    quality.add_argument("--trust-remote-code", action="store_true")
    quality.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    recipe = command("recipe", "save or replay a versioned resolved run recipe")
    recipe.add_argument("action", choices=("save", "run"))
    recipe.add_argument("path", nargs="?", type=Path)
    recipe.add_argument("--from-plan", type=Path)
    recipe.add_argument("--out", type=Path)
    recipe.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="FIELD=JSON",
        help="explicit replay override; dotted fields such as target_bpw are supported",
    )
    recipe.add_argument("--dry-run", action="store_true")
    jobs = command("jobs", "submit, inspect or cancel a durable local job")
    jobs.add_argument("action", choices=("submit", "status", "cancel"))
    jobs.add_argument("target", help="request JSON file for submit, otherwise a job ID")
    jobs.add_argument("--state-root", type=Path, required=True)
    jobs.add_argument(
        "--operation",
        choices=("quantize", "validate", "quality", "portable"),
        default="quantize",
    )
    jobs.add_argument("--idempotency-key")
    jobs.add_argument("--cursor", type=int, default=0)
    jobs.add_argument("--limit", type=int, default=100)
    return ap


def dispatch_command(a) -> dict:
    """Run a parsed command; keep transport/output handling in main()."""
    from .service import Progress

    progress = Progress(
        quiet=getattr(a, "quiet", False),
        jsonl=getattr(a, "log_format", "text") == "jsonl",
    )
    if a.cmd == "doctor":
        from .service import doctor

        return doctor()
    if a.cmd == "inspect":
        from .service import inspect_artifact

        return inspect_artifact(a.path)
    if a.cmd == "status":
        from .service import status

        return status(a.workdir)
    if a.cmd == "validate":
        from .checkpoint import validate_checkpoint

        return validate_checkpoint(a.path, log=progress)
    if a.cmd == "verify-spec":
        spec_ver = a.format_version
        if spec_ver is None and a.checkpoint is not None:
            import json as _json

            cfg_p = Path(a.checkpoint) / "config.json"
            if cfg_p.is_file():
                qc = _json.loads(cfg_p.read_text()).get("quantization_config", {})
                if isinstance(qc, dict) and qc.get("format_version") in (
                    "5.0",
                    "6.0",
                    "6.1",
                    "6.2",
                    "6.3",
                ):
                    spec_ver = str(qc["format_version"])
        if spec_ver is None and a.plant_fault in {
            "fine_word",
            "tile_code_id",
            "cb3_byte",
            "plain6_bit",
            "blk_scale_byte",
        }:
            spec_ver = "6.1" if a.plant_fault == "blk_scale_byte" else "6.0"
        if spec_ver == "5.0":
            from .conformance_v5 import run_spec_conformance_v5

            return run_spec_conformance_v5(
                checkpoint=a.checkpoint,
                plant_fault=a.plant_fault,
            )
        from .conformance_v6 import run_spec_conformance_v6

        return run_spec_conformance_v6(
            checkpoint=a.checkpoint,
            plant_fault=a.plant_fault,
            format_version=spec_ver or "6.1",
        )
    if a.cmd == "export-portable":
        from .checkpoint import export_portable

        return export_portable(a.src, a.out, assets_from=a.assets_from)
    if a.cmd == "quantize-engram":
        from .streaming_common import quantize_checkpoint_engrams_int8

        return quantize_checkpoint_engrams_int8(
            a.dst,
            devices=resolve_devices(a.devices),
            chunk_rows=a.chunk_rows,
            log=progress,
        )
    if a.cmd == "quality":
        from .quality import evaluate_quality

        return evaluate_quality(
            a.src,
            a.dst,
            a.text,
            max_kld=a.max_kld,
            max_ppl_ratio=a.max_ppl_ratio,
            excluded=a.exclude_data,
            samples=a.samples,
            seq_len=a.seq_len,
            device=a.device,
            dtype=a.dtype,
            trust_remote_code=a.trust_remote_code,
            log=progress,
        )
    if a.cmd == "recipe":
        from .service import config_from_dict, execute_run, plan_run, save_recipe

        if a.action == "save":
            if a.from_plan is None or a.out is None or a.path is not None or a.set:
                raise ValueError(
                    "recipe save requires --from-plan PLAN --out RECIPE, without overrides"
                )
            document = json.loads(a.from_plan.read_text())
            rc = config_from_dict(
                {
                    "schema_version": document.get("schema_version"),
                    "config": document["config"],
                }
            )
            save_recipe(a.out, rc)
            return {"recipe": str(a.out.resolve())}
        if a.path is None or a.from_plan is not None or a.out is not None:
            raise ValueError(
                "recipe run requires a recipe path; use --set FIELD=JSON for overrides"
            )
        document = json.loads(a.path.read_text())
        for override in a.set:
            name, separator, value = override.partition("=")
            if not separator or not name or any(not part for part in name.split(".")):
                raise ValueError("recipe overrides use FIELD=JSON")
            target = document["config"]
            parts = name.split(".")
            for part in parts[:-1]:
                if part not in target or not isinstance(target[part], dict):
                    raise ValueError(f"unknown recipe object: {name}")
                target = target[part]
            target[parts[-1]] = json.loads(value)
        rc = config_from_dict(document)
        return plan_run(rc, progress) if a.dry_run else execute_run(rc, progress)
    if a.cmd == "jobs":
        from .jobs import JobStore

        store = JobStore(a.state_root)
        if a.action == "submit":
            if not a.idempotency_key:
                raise ValueError("jobs submit requires --idempotency-key")
            return store.submit(
                a.operation, json.loads(Path(a.target).read_text()), a.idempotency_key
            )
        if a.action == "cancel":
            return store.cancel(a.target)
        return store.status(a.target, cursor=a.cursor, limit=a.limit)
    if a.cmd == "calib":
        from .calib import build_mix, parse_source
        from .paths import check_output_paths

        sources = [parse_source(x) for x in a.sources]
        inputs = [path for path, _ in sources]
        inputs.extend(p for p in (a.tokenizer, a.chat_template_file) if p is not None)
        outputs = [a.out] + ([a.holdout] if a.holdout is not None else [])
        check_output_paths(inputs=inputs, outputs=outputs)
        if not a.allow_short_calib and a.tokens < MIN_QAD_CALIB_TOKENS_DENSE:
            validate_calib_budget(
                a.tokens, is_moe=False, allow_short_calib=False, qad=True
            )
        if len(sources) < 2:
            progress(
                "warning: single-source calibration input; mix at least 2 domains "
                "(e.g. docs, code, chat, reasoning) for production HI2 checkpoints"
            )
        template_requested = a.chat_template or a.chat_template_file is not None
        if template_requested and a.tokenizer is None:
            raise ValueError(
                "--chat-template / --chat-template-file requires --tokenizer"
            )
        if a.holdout is not None and a.holdout_share <= 0:
            raise ValueError("--holdout requires --holdout-share greater than zero")
        count = render_chat = tokenizer_id = template_id = None
        if a.tokenizer is not None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=False)
            tokenizer_id = (
                str(a.tokenizer.resolve()) if a.tokenizer.exists() else tok.name_or_path
            )

            def count(text):
                return len(tok(text, add_special_tokens=False)["input_ids"])

            if template_requested:
                import hashlib

                template = tok.get_chat_template(
                    a.chat_template_file.read_text(encoding="utf-8")
                    if a.chat_template_file is not None
                    else None
                )
                if not template:
                    raise ValueError("the selected chat template is empty")
                template_id = (
                    "sha256:" + hashlib.sha256(template.encode("utf-8")).hexdigest()
                )

                def render_chat(messages):
                    return tok.apply_chat_template(
                        messages,
                        chat_template=template,
                        tokenize=False,
                        add_generation_prompt=False,
                    )

        share = a.holdout_share if a.holdout is not None else 0.0
        text, held, rep = build_mix(
            sources,
            a.tokens,
            count,
            share,
            a.holdout_tokens,
            render_chat=render_chat,
            tokenizer_id=tokenizer_id,
            chat_template_id=template_id,
            min_holdout_tokens=a.min_holdout_tokens,
        )
        a.out.write_text(text, encoding="utf-8")
        if a.holdout is not None:
            a.holdout.write_text(held, encoding="utf-8")
        return rep
    if a.cmd == "size":
        from .size import size_report

        return size_report(a.dst, a.src, a.by)
    if a.cmd == "cache":
        out = cache_command(a)
    elif a.cmd == "export-dense":
        from .checkpoint import export_dense
        from .paths import check_output_paths

        check_output_paths(inputs=[a.src, a.dst], outputs=[a.out])
        export_dense(a.src, a.dst, a.out)
        out = {"exported": str(a.out)}
    elif a.cmd == "eval":
        from .evalq import evaluate

        out = evaluate(
            a.src,
            a.dst,
            a.text,
            a.samples,
            a.seq_len,
            a.device,
            a.skip_tokens,
            dtype=a.dtype,
            trust_remote_code=a.trust_remote_code,
        )
    elif a.cmd == "hi4":
        from .hi4_export import quantize_and_export_hi4

        out = quantize_and_export_hi4(
            a.src,
            a.dst,
            include=a.include,
            exclude=a.exclude,
            calib_path=a.calib,
            calib_seqs=a.calib_seqs,
            seq_len=a.seq_len,
            allow_short_calib=a.allow_short_calib,
            device=a.device,
            model_dtype=a.dtype,
            trust_remote_code=a.trust_remote_code,
            damp=a.damp,
            gptq=a.gptq,
            qad=a.qad,
            group=a.group,
            act_order=a.act_order,
            escape_rows_frac=a.escape_rows_frac,
            escape_cols_frac=a.escape_cols_frac,
            activation_qad=a.activation_qad,
            verify=a.verify,
        )
    elif a.cmd == "quantize":
        from .cache import default_root
        from .checkpoint import DEFAULT_EXCLUDE
        from .pipeline import RunConfig
        from .service import execute_run, plan_run

        devices_spec = a.device_alias if a.device_alias is not None else a.devices
        calib = [Path(p) for p in str(a.calib).split(",") if p] if a.calib else None
        cache_dir = None if a.no_cache else (a.cache_dir or default_root())
        codebook = a.codebook or (
            "u24_trellis"
            if a.format_version in ("6.0", "6.1", "6.2", "6.3")
            else "gauss_lm_i8"
        )
        rc = RunConfig(
            src=a.src,
            dst=a.dst,
            workdir=a.workdir or Path(f"{a.dst}.work"),
            cache_dir=cache_dir,
            format_version=a.format_version,
            mode=a.mode,
            model_dtype=a.model_dtype,
            trust_remote_code=a.trust_remote_code,
            dense_dtype=a.dense_dtype,
            hardlink_untouched=a.hardlink_untouched,
            engram_quant=a.engram_quant,
            moe_layout=a.moe_layout,
            expert_min_tokens=a.expert_min_tokens,
            max_shard_mb=a.max_shard_mb,
            target_bpw=a.target_bpw,
            bpw_map=a.bpw_map,
            codebook=codebook,
            bits=_parse_bits(a.bits),
            smooth=a.smooth,
            damp=a.damp,
            act_order=a.act_order,
            refine_passes=a.refine_passes,
            post_gptq_col_scale=a.post_gptq_col_scale,
            use_sensitivity=a.sensitivity,
            calib=calib,
            calib_seqs=a.calib_seqs,
            seq_len=a.seq_len,
            allow_short_calib=a.allow_short_calib,
            allow_nonproduction=a.allow_nonproduction,
            qad=a.qad,
            qad_mode=a.qad_mode,
            qad_layers=a.qad_layers,
            qad_cleanup_encoded=a.qad_cleanup_encoded,
            qad_steps=a.qad_steps,
            qad_batch=a.qad_batch,
            qad_val=a.qad_val,
            qad_lr_w=a.qad_lr_w,
            qad_lr_p=a.qad_lr_p,
            qad_lr_cb=a.qad_lr_cb,
            qad_seq_len=a.qad_seq_len,
            qad_train_norms=a.qad_train_norms,
            qad_kl_layers=a.qad_kl_layers,
            qad_surrogate=a.qad_surrogate,
            qad_rfs_amp=a.qad_rfs_amp,
            qad_rfs_norm=a.qad_rfs_norm,
            final_kl=a.final_kl,
            final_batch=a.final_batch,
            devices=resolve_devices(devices_spec),
            verify=a.verify,
            eval_path=a.eval,
            eval_seqs=a.eval_seqs,
            include=a.include,
            exclude=DEFAULT_EXCLUDE if a.exclude is None else a.exclude,
            rot_in=a.rot_in,
            rot_out=a.rot_out,
            v6_profile=a.v6_profile,
            v62_candidates=a.v62_candidates,
            encode_devices=a.encode_devices,
            plain6_include=a.plain6_include,
            tier6_include=a.tier6_include,
            plain8_include=a.plain8_include,
            row_table_quant=a.row_table_quant,
            row_table_include=a.row_table_include,
            row_table_bits=a.row_table_bits,
            qad_manifest=a.qad_manifest,
            blk_k=a.blk_k,
            moe_down_bpw=a.moe_down_bpw,
            expert_protect_frac=a.expert_protect_frac,
            expert_protect_bpw=a.expert_protect_bpw,
        )
        out = plan_run(rc, log=progress) if a.dry_run else execute_run(rc, log=progress)
    elif a.cmd == "verify":
        from .checkpoint import verify_checkpoint

        out = verify_checkpoint(a.src, a.dst, a.max_tensors)
    else:
        raise ValueError(f"unknown command: {a.cmd}")
    return out


def _artifacts(a, out=None) -> list[dict]:
    """Reference produced artifacts, never infer successful internal compute phases."""
    artifacts = []
    if out is not None:
        if a.cmd == "calib":
            artifacts.append({"kind": "calibration", "path": str(a.out)})
            if a.holdout is not None:
                artifacts.append({"kind": "holdout", "path": str(a.holdout)})
        elif a.cmd in ("export-dense", "export-portable"):
            artifacts.append({"kind": "checkpoint", "path": str(a.out)})
        elif a.cmd == "quantize" and not getattr(a, "dry_run", False):
            artifacts.append({"kind": "checkpoint", "path": str(a.dst)})
    return artifacts


def _success_result(a, out: dict) -> dict:
    """Schema 1 adds metadata without moving existing result fields."""
    return {
        **out,
        "schema_version": RESULT_SCHEMA_VERSION,
        "command": a.cmd,
        "status": out.get("status", "ok"),
        "phases": out.get("phases", [{"phase": a.cmd, "status": "completed"}]),
        "artifacts": out.get("artifacts", []) + _artifacts(a, out),
    }


def _report_error(command, exc, *, json_mode, args=None) -> int:
    message = str(exc)
    kind = "UsageError" if isinstance(exc, _UsageError) else type(exc).__name__
    from .errors import describe_error

    category, exit_code, remedy = describe_error(exc)
    if isinstance(exc, _UsageError):
        category, exit_code = "invalid_input", 2
    if isinstance(exc, ModuleNotFoundError):
        message = (
            f"{exc}. The {command or 'requested'} command needs dependency "
            f"{exc.name!r}. Install hi2 and its declared dependencies in the Python "
            f"environment {sys.executable}; see docs/usage.md. Help/version do not "
            "require compute dependencies."
        )
    elif isinstance(exc, KeyboardInterrupt):
        message = "interrupted by user"
    elif isinstance(exc, SystemExit) and not isinstance(exc.code, str):
        message = f"command exited with status {exc.code}"
    status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
    print(f"hi2: {message}", file=sys.stderr)
    print(f"Remedy: {remedy}", file=sys.stderr)
    if json_mode:
        print(
            json.dumps(
                {
                    "schema_version": RESULT_SCHEMA_VERSION,
                    "command": command,
                    "status": status,
                    "error": {
                        "type": kind,
                        "category": category,
                        "message": message,
                        "exit_code": exit_code,
                        "remedy": remedy,
                    },
                    **({"quality": exc.report} if hasattr(exc, "report") else {}),
                    "phases": [{"phase": command, "status": status}] if command else [],
                    "artifacts": _artifacts(args) if args is not None else [],
                    "workdir": str(args.workdir)
                    if args is not None and getattr(args, "workdir", None)
                    else None,
                },
                indent=2,
                allow_nan=False,
            )
        )
    return exit_code


def main(argv=None) -> int:
    """CLI transport: one JSON object with --json; all execution logs on stderr.

    Successful JSON results keep their original top-level fields and add schema 1
    metadata. Failures carry classified error metadata and exit codes:
    usage errors exit 2, missing dependencies 3, and interrupts 130.
    Human mode retains command summaries and the size table. Help/version are text.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    options = argv[: argv.index("--")] if "--" in argv else argv
    json_mode = "--json" in options
    ap = build_parser()
    try:
        a = ap.parse_args(argv)
    except _UsageError as exc:
        print(ap.format_usage(), file=sys.stderr, end="")
        return _report_error(exc.command, exc, json_mode=json_mode)
    json_mode = a.json
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    try:
        with _stderr_logs():
            out = dispatch_command(a)
            if a.cmd == "size" and not json_mode:
                from .size import format_report

                rendered = format_report(out, a.top)
            else:
                rendered = json.dumps(
                    _success_result(a, out) if json_mode else out,
                    indent=2,
                    allow_nan=False,
                )
    except KeyboardInterrupt as exc:
        return _report_error(a.cmd, exc, json_mode=json_mode, args=a)
    except SystemExit as exc:
        return _report_error(a.cmd, exc, json_mode=json_mode, args=a)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        if a.debug:
            import traceback

            traceback.print_exc(file=sys.stderr)
        return _report_error(a.cmd, exc, json_mode=json_mode, args=a)
    except Exception as exc:
        if a.debug:
            import traceback

            traceback.print_exc(file=sys.stderr)
        return _report_error(a.cmd, exc, json_mode=json_mode, args=a)
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
