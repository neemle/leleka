# syntax=docker/dockerfile:1.7
# Self-hosted GitHub Actions runner with GPU access for .github/workflows/gpu-laptop.yml.
# Build from the repository root:
#   docker build -f ci/gpu-runner/Dockerfile -t leleka-gpu-runner:2.339.0 .
#
# Base image: CUDA "base", not "devel". The gates use PTX that is already in the tree and load libcuda, which the
# NVIDIA container runtime injects from the host driver, so nvcc and the CUDA libraries are not needed.

FROM nvidia/cuda:13.2.1-base-ubuntu24.04@sha256:7be56e69d8ae7c3648b8fca009fa35980ecd9c6eefaafbff3ee8c224e0043eb5 AS base

# The official actions/runner release; the checksum is the one published in the release notes.
FROM base AS runner-dist
ADD --checksum=sha256:f0838d46be1acab720e7d01fdb60ff7b3b5b6c763c3de9d045aadfcbbb4a1599 \
    https://github.com/actions/runner/releases/download/v2.339.0/actions-runner-linux-x64-2.339.0.tar.gz \
    /tmp/actions-runner.tar.gz
RUN mkdir -p /opt/actions-runner && tar -xzf /tmp/actions-runner.tar.gz -C /opt/actions-runner

FROM base
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config git curl ca-certificates python3 \
        libicu74 libssl3t64 libkrb5-3 liblttng-ust1t64 zlib1g \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1001 --shell /bin/bash runner \
    && install -d -o runner -g runner /work

COPY --from=runner-dist --chown=runner:runner /opt/actions-runner /home/runner/actions-runner
COPY --chmod=0755 ci/gpu-runner/entrypoint.sh /usr/local/bin/runner-entrypoint
COPY --chmod=0755 ci/gpu-runner/gpu-preflight.sh /usr/local/bin/gpu-preflight
COPY --chmod=0755 scripts/install-pinned-rustup.sh /usr/local/bin/install-pinned-rustup

USER runner
WORKDIR /home/runner
RUN install-pinned-rustup rustup toolchain install 1.99.0 --profile minimal --component rustfmt --component clippy \
    && /home/runner/.cargo/bin/rustup default 1.99.0
ENV PATH=/home/runner/.cargo/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

ENTRYPOINT ["/usr/local/bin/runner-entrypoint"]
