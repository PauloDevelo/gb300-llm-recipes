#!/usr/bin/env bash
# Create and start a Mistral 5 Flash Flare container with explicit identity checks.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
NAME=${NAME:-mistral5-flare}
PORT=${PORT:-30006}
SERVED=${SERVED:-mistral-5-flash}
EXPECTED_IMAGE_DIGEST=${EXPECTED_IMAGE_DIGEST:-}
FLARE_CORE_CACHE=${FLARE_CORE_CACHE:-}
FLARE_CORE_REL=${FLARE_CORE_REL:-}
FLARE_TRUST_DIR=${FLARE_TRUST_DIR:-/var/lib/flare/trust}
FLARE_GPU_DEV=${FLARE_GPU_DEV:-}
MTP_DRAFT_TOKENS=${MTP_DRAFT_TOKENS:-7}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-64}
MEMORY_LIMIT=${MEMORY_LIMIT:--2G}
VERIFY_WEIGHTS=${VERIFY_WEIGHTS:-1}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-900}
STOP_TIMEOUT=${STOP_TIMEOUT:-120}
PUBLISHER=${FLARE_PUBLISHER:-local-inference-lab}
PUBLISHER_FP=${FLARE_PUBLISHER_FP:-937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1}
DOCKER=${DOCKER:-docker}
PYTHON=${PYTHON:-python3}
AWK=${AWK:-awk}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/start.sh

Required environment:
  EXPECTED_IMAGE_DIGEST  Exact sha256 image ID approved for the lane
  FLARE_CORE_CACHE       Host directory mounted read-only at /cores
  FLARE_CORE_REL         Relative path of the exact model.safetensors under the cache
  FLARE_GPU_DEV          GB300 GPU UUID selected by preflight

Optional environment:
  NAME, PORT, SERVED, FLARE_TRUST_DIR, MTP_DRAFT_TOKENS, MAX_CONCURRENCY
  FLARE_PUBLISHER      Publisher namespace (default local-inference-lab)
  FLARE_PUBLISHER_FP   Expected publisher signing-key fingerprint (default 937c0143...)
  MEMORY_LIMIT         Flare --memory-limit value (default -2G)
  VERIFY_WEIGHTS       1 to pass --verify-weights (default 1)
  BOOT_TIMEOUT         Seconds to wait for /health status ok (default 900)
  STOP_TIMEOUT         Graceful stop seconds used on failed boot (default 120)
  DOCKER, PYTHON, AWK  Executable overrides
EOF
    exit 0
fi

missing=0
for variable in EXPECTED_IMAGE_DIGEST FLARE_CORE_CACHE FLARE_CORE_REL FLARE_GPU_DEV; do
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
if [[ ${FLARE_CORE_CACHE} == *,* || ${FLARE_TRUST_DIR} == *,* || ${FLARE_GPU_DEV} =~ [[:space:]] ]]; then
    echo "ERROR: host values contain unsupported characters" >&2
    exit 2
fi
if [[ ! -f ${FLARE_CORE_CACHE}/${FLARE_CORE_REL} ]]; then
    echo "ERROR: core file not found under FLARE_CORE_CACHE" >&2
    exit 2
fi
if [[ ! -f ${FLARE_TRUST_DIR}/publisher.json || ! -f ${FLARE_TRUST_DIR}/trust.toml ]]; then
    echo "ERROR: Flare trust store files are missing" >&2
    exit 2
fi
if [[ ! ${MTP_DRAFT_TOKENS} =~ ^[0-9]+$ || ${MTP_DRAFT_TOKENS} -lt 0 ]]; then
    echo "ERROR: MTP_DRAFT_TOKENS must be a non-negative integer" >&2
    exit 2
fi
if [[ ! ${MAX_CONCURRENCY} =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MAX_CONCURRENCY must be a positive integer" >&2
    exit 2
fi
if [[ ${#MEMORY_LIMIT} -gt 24 || ! ${MEMORY_LIMIT} =~ ^-?[0-9]+([.][0-9]+)?([KMGT]i?B?)?$ ]]; then
    echo "ERROR: MEMORY_LIMIT must be a numeric Flare memory limit" >&2
    exit 2
fi
if [[ ${VERIFY_WEIGHTS} != 0 && ${VERIFY_WEIGHTS} != 1 ]]; then
    echo "ERROR: VERIFY_WEIGHTS must be 0 or 1" >&2
    exit 2
fi
if [[ ! ${PUBLISHER} =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    echo "ERROR: FLARE_PUBLISHER must be a lowercase publisher namespace" >&2
    exit 2
fi
if [[ ! ${PUBLISHER_FP} =~ ^[0-9a-f]{64}$ ]]; then
    echo "ERROR: FLARE_PUBLISHER_FP must be a 64-character lowercase hex fingerprint" >&2
    exit 2
fi

actual_image=$("${DOCKER}" image inspect --format '{{.Id}}' "${EXPECTED_IMAGE_DIGEST}" 2>/dev/null || true)
if [[ ${actual_image} != "${EXPECTED_IMAGE_DIGEST}" ]]; then
    echo "ERROR: selected image ID does not match EXPECTED_IMAGE_DIGEST" >&2
    exit 1
fi

if "${DOCKER}" inspect "${NAME}" >/dev/null 2>&1; then
    echo "ERROR: container ${NAME} already exists; use scripts/stop.sh or start it by existing id" >&2
    exit 2
fi

baseline_swap=$("${AWK}" '/^SwapTotal:/{total=$2} /^SwapFree:/{free=$2} END{printf "%.2f", (total-free)/1024}' /proc/meminfo)

args=(
    run "/cores/${FLARE_CORE_REL}"
    --publisher-keys /trust/publisher.json
    --dangerously-approve-key "${PUBLISHER_FP}"
    --dangerously-accept-publisher "${PUBLISHER}"
    --trust-store /trust/trust.toml
    --gpus 0
    --host 0.0.0.0
    --port "${PORT}"
    --served-model-name "${SERVED}"
    --mtp-draft-tokens "${MTP_DRAFT_TOKENS}"
    --max-concurrency "${MAX_CONCURRENCY}"
    "--memory-limit=${MEMORY_LIMIT}"
)
if [[ ${VERIFY_WEIGHTS} == 1 ]]; then
    args+=(--verify-weights)
fi

"${DOCKER}" run -d \
    --name "${NAME}" \
    --network host \
    --gpus "device=${FLARE_GPU_DEV}" \
    --ulimit memlock=-1:-1 \
    --stop-timeout 120 \
    --restart no \
    --mount "type=bind,src=${FLARE_CORE_CACHE},dst=/cores,readonly" \
    --mount "type=bind,src=${FLARE_TRUST_DIR},dst=/trust" \
    "${EXPECTED_IMAGE_DIGEST}" "${args[@]}" >/dev/null

if ! "${PYTHON}" "${RECIPE_DIR}/scripts/boot_monitor.py" \
    --container-name "${NAME}" \
    --port "${PORT}" \
    --timeout "${BOOT_TIMEOUT}" \
    --baseline-swap-mib "${baseline_swap}"; then
    echo "ERROR: boot validation failed; stopping ${NAME}" >&2
    "${DOCKER}" stop -t "${STOP_TIMEOUT}" "${NAME}" >/dev/null 2>&1 || true
    exit 1
fi

echo "${NAME} is healthy on :${PORT}"
