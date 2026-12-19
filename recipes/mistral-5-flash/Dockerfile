# syntax=docker/dockerfile:1
ARG BASE_IMAGE=nvidia/cuda@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
FROM ${BASE_IMAGE}

ARG ENGINE_REPOSITORY=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG ENGINE_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG UV_VERSION=0.14.0
ARG UV_INSTALLER_SHA256=1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3
ARG UV_BINARY_SHA256=1c81ecede7d5ccfe2fe9bb7d1b768582f25d02090fe56ac93e519828d1710c04
ARG PATCH_SHA256=bd39051f9cbbd4e3b4d0bbecbda808a343d4ad444cc2c93782690194c4a8311e
ARG PATCHED_SOURCE_SHA256=3db3489b78314e05b6ad0a1a72a3a82875dd44b4f43d8dd4d40e81e45ab14783
ARG EXPECTED_TORCH_VERSION=2.14.0+cu132
ARG EXPECTED_CUDA_VERSION=13.2
ARG EXPECTED_VLLM_VERSION=0.1.dev1+g16916ca8d
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    TORCH_CUDA_ARCH_LIST="10.0;10.3" \
    MAX_JOBS=${MAX_JOBS} \
    VLLM_TARGET_DEVICE=cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-venv git curl ca-certificates patch \
        build-essential cmake ninja-build pkg-config \
        libnuma-dev numactl procps \
        libdw-dev libelf-dev zlib1g-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN dpkg-query -W \
        python3 python3-dev python3-venv git curl ca-certificates patch \
        build-essential cmake ninja-build pkg-config \
        libnuma-dev numactl procps \
        libdw-dev libelf-dev zlib1g-dev libssl-dev

RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" -o /tmp/uv-install.sh \
    && echo "${UV_INSTALLER_SHA256}  /tmp/uv-install.sh" | sha256sum -c - \
    && env UV_INSTALL_DIR=/usr/local/bin sh /tmp/uv-install.sh \
    && echo "${UV_BINARY_SHA256}  /usr/local/bin/uv" | sha256sum -c - \
    && rm /tmp/uv-install.sh

WORKDIR /opt/nemochonk
RUN git clone --filter=blob:none "${ENGINE_REPOSITORY}" . \
    && git checkout "${ENGINE_COMMIT}" \
    && test "$(git rev-parse HEAD)" = "${ENGINE_COMMIT}"

COPY patches/0001-uva-offload-packed-experts.patch /tmp/uva-offload.patch
RUN echo "${PATCH_SHA256}  /tmp/uva-offload.patch" | sha256sum -c - \
    && patch -d /opt/nemochonk -p1 < /tmp/uva-offload.patch \
    && echo "${PATCHED_SOURCE_SHA256}  /opt/nemochonk/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py" | sha256sum -c - \
    && rm /tmp/uva-offload.patch

RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/bin/python3 /opt/venv \
 && uv pip install --python /opt/venv/bin/python \
        -r requirements/build/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-first-match

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python \
        -e '.[runai]' --no-build-isolation \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-first-match \
 && /opt/venv/bin/python -c "import sys, torch, vllm; actual=(torch.__version__, torch.version.cuda, vllm.__version__); expected=tuple(sys.argv[1:]); assert actual == expected, (actual, expected); print('torch', actual[0], 'cuda', actual[1], 'vllm', actual[2])" \
        "${EXPECTED_TORCH_VERSION}" "${EXPECTED_CUDA_VERSION}" "${EXPECTED_VLLM_VERSION}"

ENV PATH=/opt/venv/bin:$PATH
WORKDIR /workspace
EXPOSE 30006
ENTRYPOINT ["/opt/venv/bin/vllm"]
CMD ["serve", "--help"]
