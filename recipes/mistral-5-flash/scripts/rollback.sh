#!/usr/bin/env bash
# Stop the recipe lane and verify GPU memory release before manual rollback.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MIN_FREE_MIB=${MIN_FREE_MIB:-250000}
RELEASE_TIMEOUT=${RELEASE_TIMEOUT:-90}
RELEASE_INTERVAL=${RELEASE_INTERVAL:-1}
PYTHON=${PYTHON:-python3}
BASH_BIN=${BASH_BIN:-bash}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/rollback.sh

Required environment:
  MISTRAL5_GPU_DEV  GB300 GPU UUID used for the release check

Environment:
  NAME, REMOVE, STOP_TIMEOUT  Passed to scripts/stop.sh
  MIN_FREE_MIB               Required free MiB (default 250000)
  RELEASE_TIMEOUT            Maximum wait seconds (default 90)
  RELEASE_INTERVAL           Poll interval seconds (default 1)
  PYTHON, BASH_BIN           Executable overrides

This script never starts another lane. Start the previous lane manually only
after the release check succeeds.
EOF
    exit 0
fi

if [[ -z ${MISTRAL5_GPU_DEV:-} ]]; then
    echo "ERROR: MISTRAL5_GPU_DEV must be set for the release check" >&2
    exit 2
fi

"${BASH_BIN}" "${RECIPE_DIR}/scripts/stop.sh"
"${PYTHON}" "${RECIPE_DIR}/scripts/wait_for_release.py" \
    --gpu-uuid "${MISTRAL5_GPU_DEV}" \
    --min-free-mib "${MIN_FREE_MIB}" \
    --timeout "${RELEASE_TIMEOUT}" \
    --interval "${RELEASE_INTERVAL}"

echo "Release confirmed. Start the previous lane manually."
