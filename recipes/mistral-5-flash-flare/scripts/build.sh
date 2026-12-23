#!/usr/bin/env bash
# Build the pinned ARM64 Flare runtime image from source for the Mistral 5 Flash Flare recipe.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${IMAGE:-localhost/flare-runtime:git22853e75-arm64}
BASE_IMAGE=${BASE_IMAGE:-ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5}
FLARE_COMMIT=${FLARE_COMMIT:-22853e7540442a10958619f8ce3394e18d464ea2}
RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-1.94.1}
EXPECTED_BASE_IMAGE=ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5
EXPECTED_FLARE_COMMIT=22853e7540442a10958619f8ce3394e18d464ea2
EXPECTED_RUST_TOOLCHAIN=1.94.1
DOCKER=${DOCKER:-docker}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/build.sh

Environment overrides:
  IMAGE          Output image name (default localhost/flare-runtime:git22853e75-arm64)
  BASE_IMAGE     Ubuntu 24.04 ARM64 base pinned by digest
  FLARE_COMMIT   NVIDIA/hyperflare-inference source commit (default 22853e7540442a10958619f8ce3394e18d464ea2)
  RUST_TOOLCHAIN Rust toolchain version (default 1.94.1)
  DOCKER         Docker executable (default docker)

The base image, Flare source commit, and Rust toolchain are pinned. The
command verifies the built image revision label and Flare CLI before printing
IMAGE_ID=<digest>.
EOF
    exit 0
fi

if [[ ${BASE_IMAGE} != "${EXPECTED_BASE_IMAGE}" ]]; then
    echo "ERROR: BASE_IMAGE must use the pinned Ubuntu 24.04 digest" >&2
    exit 2
fi
if [[ ${FLARE_COMMIT} != "${EXPECTED_FLARE_COMMIT}" ]]; then
    echo "ERROR: FLARE_COMMIT must match the recipe source pin" >&2
    exit 2
fi
if [[ ${RUST_TOOLCHAIN} != "${EXPECTED_RUST_TOOLCHAIN}" ]]; then
    echo "ERROR: RUST_TOOLCHAIN must match the recipe toolchain pin" >&2
    exit 2
fi

"${DOCKER}" build \
    --platform linux/arm64 \
    --provenance=false \
    --file "${RECIPE_DIR}/Dockerfile" \
    --tag "${IMAGE}" \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    --build-arg "FLARE_COMMIT=${FLARE_COMMIT}" \
    --build-arg "RUST_TOOLCHAIN=${RUST_TOOLCHAIN}" \
    "${RECIPE_DIR}"

image_id=$("${DOCKER}" image inspect --format '{{.Id}}' "${IMAGE}")
if [[ ! ${image_id} =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "ERROR: Docker returned an invalid image ID" >&2
    exit 1
fi

revision=$("${DOCKER}" image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "${image_id}")
if [[ ${revision} != "${FLARE_COMMIT}" ]]; then
    echo "ERROR: built image does not carry the pinned Flare source revision" >&2
    exit 1
fi

if ! "${DOCKER}" run --rm --network none --entrypoint /usr/bin/flare "${image_id}" --help >/dev/null; then
    echo "ERROR: built image Flare CLI did not run" >&2
    exit 1
fi

version=$("${DOCKER}" run --rm --network none --entrypoint /usr/bin/flare "${image_id}" --version)
if [[ ! ${version} =~ ^flare[[:space:]] ]]; then
    echo "ERROR: built image Flare CLI did not report a version" >&2
    exit 1
fi

printf 'IMAGE_ID=%s\n' "${image_id}"
