#!/usr/bin/env bash
# Build the pinned Mistral 5 Flash engine image from an isolated context.
set -euo pipefail

RECIPE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${IMAGE:-mistral5-vllm:16916ca}
ENGINE_REPOSITORY=${ENGINE_REPOSITORY:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}
EXPECTED_ENGINE_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ENGINE_COMMIT=${ENGINE_COMMIT:-${EXPECTED_ENGINE_COMMIT}}
EXPECTED_BASE_IMAGE_DIGEST=sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
BASE_IMAGE=${BASE_IMAGE:-nvidia/cuda@${EXPECTED_BASE_IMAGE_DIGEST}}
EXPECTED_UV_VERSION=0.14.0
UV_VERSION=${UV_VERSION:-${EXPECTED_UV_VERSION}}
PATCH_SHA256=bd39051f9cbbd4e3b4d0bbecbda808a343d4ad444cc2c93782690194c4a8311e
DOCKER=${DOCKER:-docker}
SHA256SUM=${SHA256SUM:-sha256sum}

if [[ ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/build.sh

Environment overrides:
  IMAGE              Output image name (default mistral5-vllm:16916ca)
  ENGINE_REPOSITORY  Engine git mirror; the pinned commit is unchanged
  DOCKER             Docker executable (default docker)
  SHA256SUM          SHA256 executable (default sha256sum)

ENGINE_COMMIT, the BASE_IMAGE digest, and UV_VERSION must match the recipe pins.
The command prints IMAGE_ID=<digest> after validating the built image identity.
EOF
    exit 0
fi

if [[ ${ENGINE_COMMIT} != "${EXPECTED_ENGINE_COMMIT}" ]]; then
    echo "ERROR: ENGINE_COMMIT does not match the recipe pin" >&2
    exit 2
fi
if [[ ${BASE_IMAGE} != *@${EXPECTED_BASE_IMAGE_DIGEST} ]]; then
    echo "ERROR: BASE_IMAGE must use the recipe digest" >&2
    exit 2
fi
if [[ ${UV_VERSION} != "${EXPECTED_UV_VERSION}" ]]; then
    echo "ERROR: UV_VERSION does not match the recipe pin" >&2
    exit 2
fi

printf '%s  %s\n' \
    "${PATCH_SHA256}" \
    "${RECIPE_DIR}/patches/0001-uva-offload-packed-experts.patch" \
    | "${SHA256SUM}" -c -

"${DOCKER}" build \
    --file "${RECIPE_DIR}/Dockerfile" \
    --tag "${IMAGE}" \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    --build-arg "ENGINE_REPOSITORY=${ENGINE_REPOSITORY}" \
    --build-arg "ENGINE_COMMIT=${ENGINE_COMMIT}" \
    --build-arg "UV_VERSION=${UV_VERSION}" \
    "${RECIPE_DIR}"

image_id=$("${DOCKER}" image inspect --format '{{.Id}}' "${IMAGE}")
if [[ ! ${image_id} =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "ERROR: Docker returned an invalid image ID" >&2
    exit 1
fi
printf 'IMAGE_ID=%s\n' "${image_id}"
