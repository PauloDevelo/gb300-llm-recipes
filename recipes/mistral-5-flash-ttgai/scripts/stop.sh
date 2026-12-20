#!/usr/bin/env bash
# Stop the TTGAI Mistral lane with a bounded graceful timeout.
set -euo pipefail

NAME=${NAME:-mistral5-vllm-ttgai}
STOP_TIMEOUT=${STOP_TIMEOUT:-120}
REMOVE=${REMOVE:-0}
DOCKER=${DOCKER:-docker}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/stop.sh

Environment:
  NAME         Container name (default mistral5-vllm-ttgai)
  STOP_TIMEOUT Graceful stop seconds (default 120)
  REMOVE=1     Remove the container after it stops
  DOCKER       Docker executable override
EOF
    exit 0
fi

"${DOCKER}" stop -t "${STOP_TIMEOUT}" "${NAME}"
"${DOCKER}" inspect --format '{{.State.Status}}' "${NAME}"
if [[ ${REMOVE} == 1 ]]; then
    "${DOCKER}" rm "${NAME}"
fi
