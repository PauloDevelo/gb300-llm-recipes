#!/usr/bin/env bash
# Create or start a TTGAI-pruned Mistral 5 Flash lane and validate its boot.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
NAME=${NAME:-mistral5-vllm-ttgai}
IMAGE=${IMAGE:-mistral5-vllm:ttgai-16916ca}
PORT=${PORT:-30006}
SERVED=${SERVED:-mistral-5-flash}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-0}
MAX_CAPTURE_SIZE=${MAX_CAPTURE_SIZE:-512}
ENABLE_PROMPT_TOKENS_DETAILS=${ENABLE_PROMPT_TOKENS_DETAILS:-1}
EAGER=${EAGER:-0}
MTP=${MTP:-1}
MTP_TOKENS=${MTP_TOKENS:-3}
SPEC_METRICS=${SPEC_METRICS:-none}
RECREATE=${RECREATE:-0}
ALLOW_EXISTING=${ALLOW_EXISTING:-0}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-900}
KV_TARGET=${KV_TARGET:-2500000}
KV_FLOOR=${KV_FLOOR:-1500000}
STOP_TIMEOUT=${STOP_TIMEOUT:-60}
DOCKER=${DOCKER:-docker}
PYTHON=${PYTHON:-python3}
AWK=${AWK:-awk}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/start.sh [additional vLLM arguments]

Required environment:
  MODEL             Verified checkpoint directory
  MISTRAL5_GPU_DEV  ATS GB300 GPU UUID selected by preflight
  CACHE_DIR         Writable persistent cache directory
  EXPECTED_IMAGE_DIGEST  Exact sha256 image ID approved for this lane

Safety and tuning overrides:
  NAME, IMAGE, PORT, SERVED, MAX_MODEL_LEN, MAX_NUM_SEQS
  MAX_NUM_BATCHED_TOKENS, CPU_OFFLOAD_GB, MAX_CAPTURE_SIZE
  ENABLE_PROMPT_TOKENS_DETAILS, EAGER, MTP, MTP_TOKENS
  SPEC_METRICS       none, summary, or detailed (default none)
  BOOT_TIMEOUT, KV_TARGET, KV_FLOOR, STOP_TIMEOUT
  RECREATE=1       Stop and remove the named existing container first
  ALLOW_EXISTING=1 Rerun preflight and verify full identity before starting
  SWAP_BASELINE_MIB Override the initial swap reading for testing
  DOCKER, PYTHON, AWK  Executable overrides
EOF
    exit 0
fi

missing=0
for variable in MODEL CACHE_DIR MISTRAL5_GPU_DEV EXPECTED_IMAGE_DIGEST; do
    if [[ -z ${!variable:-} ]]; then
        echo "ERROR: ${variable} must be set" >&2
        missing=1
    fi
done
if (( missing )); then
    exit 2
fi
if [[ ! ${EXPECTED_IMAGE_DIGEST} =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "ERROR: EXPECTED_IMAGE_DIGEST must be an exact sha256 image ID" >&2
    exit 2
fi
if [[ ! -d ${MODEL} ]]; then
    echo "ERROR: MODEL is not a directory" >&2
    exit 2
fi
if [[ ${MODEL} == *,* || ${CACHE_DIR} == *,* || ${MISTRAL5_GPU_DEV} =~ [[:space:]] ]]; then
    echo "ERROR: host values contain unsupported characters" >&2
    exit 2
fi
if [[ ${RECREATE} == 1 && ${ALLOW_EXISTING} == 1 ]]; then
    echo "ERROR: RECREATE and ALLOW_EXISTING are mutually exclusive" >&2
    exit 2
fi
if [[ ! ${SPEC_METRICS} =~ ^(none|summary|detailed)$ ]]; then
    echo "ERROR: SPEC_METRICS must be none, summary, or detailed" >&2
    exit 2
fi
if [[ ! ${MAX_CAPTURE_SIZE} =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MAX_CAPTURE_SIZE must be a positive integer" >&2
    exit 2
fi

swap_baseline() {
    if [[ -n ${SWAP_BASELINE_MIB:-} ]]; then
        echo "${SWAP_BASELINE_MIB}"
    else
        "${AWK}" '/^SwapTotal:/{total=$2} /^SwapFree:/{free=$2} END{print (total-free)/1024}' /proc/meminfo
    fi
}

verify_image_digest() {
    local actual
    if ! actual=$("${DOCKER}" image inspect --format '{{.Id}}' "${IMAGE}" 2>/dev/null); then
        echo "ERROR: unable to inspect the selected image identity" >&2
        return 1
    fi
    if [[ ${actual} != "${EXPECTED_IMAGE_DIGEST}" ]]; then
        echo "ERROR: selected image ID does not match EXPECTED_IMAGE_DIGEST" >&2
        return 1
    fi
}

monitor_boot() {
    local baseline=$1
    "${PYTHON}" "${RECIPE_DIR}/scripts/boot_monitor.py" \
        --container-name "${NAME}" \
        --port "${PORT}" \
        --baseline-swap-mib "${baseline}" \
        --timeout "${BOOT_TIMEOUT}" \
        --target "${KV_TARGET}" \
        --rollback-below "${KV_FLOOR}"
}

# Explicit arguments match launch.defaults. The pinned engine supplies launch.engine_defaults.
args=(
    serve /model
    --served-model-name "${SERVED}"
    --tokenizer-mode mistral
    --config-format mistral
    --load-format mistral
    --reasoning-parser mistral
    --tool-call-parser mistral
    --enable-auto-tool-choice
    --tensor-parallel-size 1
    --host 0.0.0.0
    --port "${PORT}"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
    --cpu-offload-gb "${CPU_OFFLOAD_GB}"
    --compilation-config "{\"max_cudagraph_capture_size\":${MAX_CAPTURE_SIZE}}"
)
if [[ ${ENABLE_PROMPT_TOKENS_DETAILS} == 1 ]]; then
    args+=(--enable-prompt-tokens-details)
elif [[ ${ENABLE_PROMPT_TOKENS_DETAILS} != 0 ]]; then
    echo "ERROR: ENABLE_PROMPT_TOKENS_DETAILS must be 0 or 1" >&2
    exit 2
fi
if [[ ${EAGER} == 1 ]]; then
    args+=(--enforce-eager)
fi
if [[ ${MTP} == 1 ]]; then
    args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi
if [[ ${SPEC_METRICS} != none ]]; then
    args+=(--per-request-spec-decode-metrics "${SPEC_METRICS}")
fi
args+=("$@")

verify_container_identity() {
    local -a command=(
        "${PYTHON}" "${RECIPE_DIR}/scripts/container_identity.py"
        --docker "${DOCKER}"
        --container-name "${NAME}"
        --model "${MODEL}"
        --cache-dir "${CACHE_DIR}"
        --gpu-uuid "${MISTRAL5_GPU_DEV}"
        --image-digest "${EXPECTED_IMAGE_DIGEST}"
        --port "${PORT}"
    )
    local argument
    for argument in "${args[@]}"; do
        command+=("--launch-arg=${argument}")
    done
    "${command[@]}"
}

baseline=$(swap_baseline)

if "${DOCKER}" inspect "${NAME}" >/dev/null 2>&1; then
    if [[ ${RECREATE} == 1 ]]; then
        if ! verify_image_digest; then
            exit 1
        fi
        echo "RECREATE=1: stopping and removing ${NAME}"
        "${DOCKER}" stop -t 120 "${NAME}" >/dev/null
        "${DOCKER}" rm "${NAME}" >/dev/null
    elif [[ ${ALLOW_EXISTING} == 1 ]]; then
        if ! "${PYTHON}" "${RECIPE_DIR}/scripts/preflight.py" \
            --checkpoint-root "${MODEL}" \
            --gpu-uuid "${MISTRAL5_GPU_DEV}" \
            --port "${PORT}" \
            --container-name "${NAME}" \
            --allow-existing; then
            echo "ERROR: existing container failed host preflight; it was not started" >&2
            exit 1
        fi
        if ! verify_container_identity; then
            echo "ERROR: existing container identity does not match the recipe; it was not started" >&2
            exit 1
        fi
        "${DOCKER}" start "${NAME}" >/dev/null
        if ! monitor_boot "${baseline}"; then
            echo "ERROR: existing container failed boot validation; it was not stopped" >&2
            exit 1
        fi
        echo "${NAME} is healthy"
        exit 0
    else
        echo "ERROR: ${NAME} already exists; set ALLOW_EXISTING=1 or RECREATE=1 explicitly" >&2
        exit 2
    fi
fi

if ! verify_image_digest; then
    exit 1
fi

mkdir -p "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/triton" "${CACHE_DIR}/torch" "${CACHE_DIR}/vllm"

"${DOCKER}" run -d \
    --name "${NAME}" \
    --network host \
    --gpus "device=${MISTRAL5_GPU_DEV}" \
    --ulimit memlock=-1:-1 \
    --stop-timeout 120 \
    --restart no \
    --mount "type=bind,src=${MODEL},dst=/model,readonly" \
    --mount "type=bind,src=${CACHE_DIR}/flashinfer,dst=/root/.cache/flashinfer" \
    --mount "type=bind,src=${CACHE_DIR}/triton,dst=/root/.triton" \
    --mount "type=bind,src=${CACHE_DIR}/torch,dst=/root/.cache/torch" \
    --mount "type=bind,src=${CACHE_DIR}/vllm,dst=/root/.cache/vllm" \
    -e "NVIDIA_VISIBLE_DEVICES=${MISTRAL5_GPU_DEV}" \
    -e "CUDA_VISIBLE_DEVICES=${MISTRAL5_GPU_DEV}" \
    -e VLLM_LOGGING_LEVEL=INFO \
    "${EXPECTED_IMAGE_DIGEST}" \
    "${args[@]}" >/dev/null

if ! verify_container_identity; then
    echo "ERROR: new container identity validation failed; stopping ${NAME}" >&2
    "${DOCKER}" stop -t "${STOP_TIMEOUT}" "${NAME}" >/dev/null 2>&1 || true
    exit 1
fi

if ! monitor_boot "${baseline}"; then
    echo "ERROR: boot validation failed; stopping new container ${NAME}" >&2
    "${DOCKER}" stop -t "${STOP_TIMEOUT}" "${NAME}" >/dev/null 2>&1 || true
    exit 1
fi

echo "${NAME} is healthy"
