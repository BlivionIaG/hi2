#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#
# Prepare and run the V620 (gfx1030) LFM3-1.7B quality-proof runtime.
#
# Modes:
#   prepare_runtime.sh --status
#       Print the resolved runtime paths and check the hix2 binary, HSACO
#       directory, base pack, tokenizer, and held-out corpus.  Never mutates.
#   prepare_runtime.sh --prepare
#       Same as --status, and build the base LFM3-1.7B hix2pack if missing.
#   prepare_runtime.sh <quantized-dequant-model-dir>
#       Ensure the base pack exists, pack <quantized-dequant-model-dir> into a
#       quant hix2pack, run `hix2 quality`, and write tools/quality/report.json.
#
# All runtime state lives in a persistent work directory (never /tmp-only):
#   HIX2_QUALITY_WORKDIR, default /home/chenco_adm/w4a8_runs/quality-proof on
#   par1-cs25 (or <repo>/zig-out/quality-proof when that path is absent).
#
# GPU selection:
#   HIX2_GPU (default 2) is an ordinal in hix2's gfx1030-only V620 enumeration
#   (0..7 -> rocm-smi GPU 1..8 on par1-cs25).  We refuse 0 and 5 per AGENTS.md
#   and export HIX2_GPUS + --gpus, plus HIP_VISIBLE_DEVICES for any HIP helper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
QUALITY_DIR="${REPO_ROOT}/tools/quality"
CORPUS="${HIX2_QUALITY_CORPUS:-${QUALITY_DIR}/heldout_corpus.txt}"
REPORT="${HIX2_QUALITY_REPORT:-${QUALITY_DIR}/report.json}"

DEFAULT_BOX_WORK_DIR="/home/chenco_adm/w4a8_runs/quality-proof"
if [ -n "${HIX2_QUALITY_WORKDIR:-}" ]; then
    WORK_DIR="${HIX2_QUALITY_WORKDIR}"
elif [ -d "/home/chenco_adm/w4a8_runs" ]; then
    WORK_DIR="${DEFAULT_BOX_WORK_DIR}"
else
    WORK_DIR="${REPO_ROOT}/zig-out/quality-proof"
fi

BASE_MODEL_DIR="${HIX2_BASE_MODEL_DIR:-/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751}"
BASE_PACK="${HIX2_BASE_PACK:-${WORK_DIR}/lfm3-1.7b-base.hix2pack}"
TOKENIZER="${HIX2_TOKENIZER:-${BASE_MODEL_DIR}/tokenizer.json}"
TOKENIZER_SHA256="${HIX2_TOKENIZER_SHA256:-7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701}"
HIX2_BIN="${HIX2_BIN:-${REPO_ROOT}/zig-out/bin/hix2}"
HSACO_DIR="${HIX2_HSACO_DIR:-${REPO_ROOT}/zig-out/hsaco}"
GPU="${HIX2_GPU:-2}"

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

sha256_file() {
    local path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$path" | awk '{print $1}'
    else
        printf ''
    fi
}

file_size() {
    local path="$1"
    if stat -c '%s' "$path" >/dev/null 2>&1; then
        stat -c '%s' "$path"
    else
        stat -f '%z' "$path"
    fi
}

run_logged() {
    local log="$1"
    shift
    mkdir -p "$(dirname "$log")"
    "$@" 2>&1 | tee "$log"
}

log() {
    printf '[quality] %s\n' "$*"
}

validate_gpu() {
    case "${GPU}" in
        ''|*[!0-9]*)
            die "HIX2_GPU must be a numeric V620 slot (got '${GPU}')"
            ;;
    esac
    if [ "${GPU}" -lt 1 ] || [ "${GPU}" -gt 7 ] || [ "${GPU}" -eq 5 ]; then
        die "HIX2_GPU=${GPU} is not an allowed V620 slot; use 1..4,6,7 (never 0 or 5 on par1-cs25)"
    fi
    export HIX2_GPUS="${GPU}"
    export HIP_VISIBLE_DEVICES="${GPU}"
}

validate_corpus() {
    [ -f "${CORPUS}" ] || die "held-out corpus missing: ${CORPUS}"
    local bytes
    bytes="$(file_size "${CORPUS}")"
    if [ "${bytes}" -lt 8192 ] || [ "${bytes}" -gt 16384 ]; then
        die "held-out corpus must be 8-16 KiB (${CORPUS} is ${bytes} bytes)"
    fi
}

validate_tokenizer() {
    [ -f "${TOKENIZER}" ] || die "tokenizer.json missing: ${TOKENIZER} (set HIX2_TOKENIZER)"
    local got
    got="$(sha256_file "${TOKENIZER}")"
    if [ -n "${got}" ] && [ "${got}" != "${TOKENIZER_SHA256}" ]; then
        if [ "${HIX2_ALLOW_TOKENIZER_MISMATCH:-0}" != "1" ]; then
            die "tokenizer sha256 mismatch for ${TOKENIZER}: got ${got}, expected ${TOKENIZER_SHA256} (LFM3-1.7B); set HIX2_ALLOW_TOKENIZER_MISMATCH=1 only for an intentional equivalent tokenizer"
        fi
        log "warning: tokenizer sha256 ${got} differs from expected ${TOKENIZER_SHA256} (allowed by env)"
    fi
}

check_binary_and_hsaco() {
    local ok=0
    if [ -x "${HIX2_BIN}" ]; then
        log "hix2_binary=${HIX2_BIN} size=$(file_size "${HIX2_BIN}") bytes sha256=$(sha256_file "${HIX2_BIN}") status=ok"
        local help_text
        help_text="$("${HIX2_BIN}" --help 2>&1 || true)"
        case "${help_text}" in
            *"hix2 quality"*) log "quality_cli=present" ;;
            *) log "quality_cli=absent_from_help" ;;
        esac
    else
        log "hix2_binary=${HIX2_BIN} status=MISSING"
        printf 'BLOCKER: build hix2 on par1-cs25:\n  cd %s && PATH=/opt/rocm-7.2.0/llvm/bin:/home/chenco_adm/Apps/zig/0.17.1:$PATH /home/chenco_adm/Apps/zig/0.17.1/zig build -Doptimize=ReleaseFast -Dgpu-arch=gfx1030 -Drocm-path=/opt/rocm-7.2.0 -Dllvm-bin=/opt/rocm-7.2.0/llvm/bin\n' "${REPO_ROOT}" >&2
        ok=1
    fi

    local kernel missing_kernels=""
    for kernel in lfm3_block.hsaco common_ops.hsaco dense_gemm.hsaco; do
        if [ ! -r "${HSACO_DIR}/${kernel}" ]; then
            missing_kernels="${missing_kernels} ${kernel}"
        fi
    done
    if [ -z "${missing_kernels}" ]; then
        log "hsaco_dir=${HSACO_DIR} status=ok required=lfm3_block,common_ops,dense_gemm"
    else
        log "hsaco_dir=${HSACO_DIR} status=MISSING_KERNELS:${missing_kernels}"
        printf 'BLOCKER: build HSACO kernels on par1-cs25 with the zig build command above (outputs %s)\n' "${HSACO_DIR}" >&2
        ok=1
    fi
    return "${ok}"
}

check_base_pack() {
    if [ -f "${BASE_PACK}" ] && [ "$(file_size "${BASE_PACK}")" -gt 0 ]; then
        log "base_pack=${BASE_PACK} size=$(file_size "${BASE_PACK}") bytes status=ok"
        return 0
    fi
    log "base_pack=${BASE_PACK} status=MISSING"
    return 1
}

ensure_base_pack() {
    if check_base_pack; then
        return 0
    fi
    [ -f "${BASE_MODEL_DIR}/config.json" ] || die "base HF model config missing: ${BASE_MODEL_DIR}/config.json (set HIX2_BASE_MODEL_DIR)"
    [ -f "${BASE_MODEL_DIR}/model.safetensors" ] || die "base HF model.safetensors missing: ${BASE_MODEL_DIR}/model.safetensors"
    log "building base pack: ${BASE_MODEL_DIR} -> ${BASE_PACK}"
    mkdir -p "$(dirname "${BASE_PACK}")" "${WORK_DIR}/logs"
    run_logged "${WORK_DIR}/logs/pack-base.log" \
        "${HIX2_BIN}" pack "${BASE_MODEL_DIR}" "${BASE_PACK}"
    [ -s "${BASE_PACK}" ] || die "base pack was not created: ${BASE_PACK}"
    log "base_pack=${BASE_PACK} size=$(file_size "${BASE_PACK}") bytes status=built"
}

status_all() {
    local rc=0
    validate_gpu
    log "repo_root=${REPO_ROOT}"
    log "work_dir=${WORK_DIR}"
    log "gpu_slot=${GPU} HIX2_GPUS=${GPU} HIP_VISIBLE_DEVICES=${GPU}"
    if [ -f "${TOKENIZER}" ]; then
        log "tokenizer=${TOKENIZER} sha256=$(sha256_file "${TOKENIZER}") status=ok"
    else
        log "tokenizer=${TOKENIZER} status=MISSING"
        rc=1
    fi
    log "corpus=${CORPUS} bytes=$(file_size "${CORPUS}" 2>/dev/null || echo 0)"
    check_binary_and_hsaco || rc=1
    check_base_pack || rc=1
    return "${rc}"
}

run_gate() {
    local dequant_dir="$1"
    [ -d "${dequant_dir}" ] || die "quantized dequant model dir not found: ${dequant_dir}"
    [ -f "${dequant_dir}/config.json" ] || die "dequant model dir lacks config.json: ${dequant_dir}"
    if [ ! -f "${dequant_dir}/model.safetensors" ] && \
       [ ! -f "${dequant_dir}/model.safetensors.index.json" ] && \
       [ -z "$(find "${dequant_dir}" -maxdepth 2 -name '*.safetensors' -print -quit 2>/dev/null)" ]; then
        die "dequant model dir has no safetensors weights: ${dequant_dir}"
    fi

    validate_gpu
    validate_corpus
    validate_tokenizer
    check_binary_and_hsaco || die "hix2 binary or HSACO kernels missing; run with --status for details"
    ensure_base_pack

    local name quant_pack
    name="$(basename "${dequant_dir}")"
    name="$(printf '%s' "${name}" | tr -c 'A-Za-z0-9._-' '_')"
    [ -n "${name}" ] || name="lfm3-1.7b-quant"
    quant_pack="${HIX2_QUANT_PACK:-${WORK_DIR}/quant/${name}.hix2pack}"
    mkdir -p "$(dirname "${quant_pack}")" "${WORK_DIR}/logs" "$(dirname "${REPORT}")"

    log "packing quant model: ${dequant_dir} -> ${quant_pack}"
    run_logged "${WORK_DIR}/logs/pack-quant.log" \
        "${HIX2_BIN}" pack "${dequant_dir}" "${quant_pack}"
    [ -s "${quant_pack}" ] || die "quant pack was not created: ${quant_pack}"

    rm -f "${REPORT}"
    log "running quality gate: gpu=${GPU} base=${BASE_PACK} quant=${quant_pack}"
    local qrc=0
    set +e
    (
        cd "${REPO_ROOT}"
        HIX2_HSACO_DIR="${HSACO_DIR}" HIX2_GPUS="${GPU}" HIP_VISIBLE_DEVICES="${GPU}" \
            "${HIX2_BIN}" quality \
            --base "${BASE_PACK}" \
            --quant "${quant_pack}" \
            --tokenizer "${TOKENIZER}" \
            --text "${CORPUS}" \
            --gpus "${GPU}" \
            --out "${REPORT}" 2>&1 | tee "${WORK_DIR}/logs/quality.log"
    )
    qrc=$?
    set -e
    if [ "${qrc}" -ne 0 ]; then
        if grep -q "Unknown command: 'quality'" "${WORK_DIR}/logs/quality.log" 2>/dev/null; then
            die "hix2 quality CLI is not wired in ${HIX2_BIN}; rebuild after the quality CLI lands (see ${WORK_DIR}/logs/quality.log)"
        fi
        die "hix2 quality failed with exit ${qrc}; see ${WORK_DIR}/logs/quality.log"
    fi
    [ -s "${REPORT}" ] || die "quality CLI succeeded but did not write ${REPORT}"
    log "report=${REPORT} size=$(file_size "${REPORT}") bytes"
}

case "${1:---status}" in
    --status)
        status_all
        ;;
    --prepare)
        validate_gpu
        validate_corpus
        validate_tokenizer
        check_binary_and_hsaco || die "hix2 binary or HSACO kernels missing; see blockers above"
        ensure_base_pack
        status_all
        ;;
    --help|-h)
        sed -n '2,28p' "${BASH_SOURCE[0]}"
        ;;
    -*)
        die "unknown option: $1 (use --status, --prepare, or <quantized-dequant-model-dir>)"
        ;;
    *)
        if [ "$#" -ne 1 ]; then
            die "usage: $0 [--status|--prepare|<quantized-dequant-model-dir>]"
        fi
        run_gate "$1"
        ;;
esac
