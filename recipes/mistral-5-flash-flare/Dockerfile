ARG BASE_IMAGE=ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5
FROM ${BASE_IMAGE} AS build

ARG RUST_TOOLCHAIN=1.94.1
ARG FLARE_COMMIT=22853e7540442a10958619f8ce3394e18d464ea2

ENV DEBIAN_FRONTEND=noninteractive
ENV CARGO_TARGET_DIR=/out
ENV PATH="/root/.cargo/bin:${PATH}"

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libibverbs-dev \
        nasm \
        pkg-config \
        protobuf-compiler \
        python3; \
    rm -rf /var/lib/apt/lists/*; \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}"; \
    rustc --version; \
    cargo --version

WORKDIR /src

RUN set -eux; \
    git init -q; \
    git remote add origin https://github.com/NVIDIA/hyperflare-inference.git; \
    git fetch -q --depth 1 origin "${FLARE_COMMIT}"; \
    git checkout -q FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "${FLARE_COMMIT}"

RUN cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare

FROM ${BASE_IMAGE}

ARG FLARE_COMMIT=22853e7540442a10958619f8ce3394e18d464ea2

ENV DEBIAN_FRONTEND=noninteractive

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libgcc-s1 \
        libibverbs1 \
        ibverbs-providers; \
    rm -rf /var/lib/apt/lists/*

LABEL org.opencontainers.image.source="https://github.com/NVIDIA/hyperflare-inference" \
      org.opencontainers.image.revision="${FLARE_COMMIT}"

COPY --from=build /out/release/flare /usr/bin/flare
COPY --from=build /src/LICENSE /src/NOTICE /src/THIRD_PARTY_NOTICES.md /usr/share/doc/flare-inference/
COPY --from=build /src/helios/licenses /usr/share/doc/flare-inference/licenses
RUN chmod 0755 /usr/bin/flare

ENTRYPOINT ["/usr/bin/flare"]
CMD ["--help"]
