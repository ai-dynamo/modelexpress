# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
FROM rust:1.90 AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && \
    apt-get install -y protobuf-compiler && \
    rm -rf /var/lib/apt/lists/*

# Copy the entire source code
COPY . .

# Build all available binaries
RUN cargo build --release --bin modelexpress-server && \
    cargo build --release --bin modelexpress-cli && \
    cargo build --release --bin test_client && \
    cargo build --release --bin fallback_test

# Create a minimal runtime image
FROM nvcr.io/nvidia/base/ubuntu:noble-20250619 AS runtime

WORKDIR /app

# Install runtime dependencies. If UBUNTU_MIRROR is set, apt uses it instead of
# archive.ubuntu.com and security.ubuntu.com. Core CI sets it on GitHub-hosted
# runners. Empty keeps the base image's sources.
ARG UBUNTU_MIRROR=
RUN if [ -n "${UBUNTU_MIRROR}" ]; then \
        sources=/etc/apt/sources.list.d/ubuntu.sources; \
        grep -qE 'http://(archive|security)\.ubuntu\.com/ubuntu/' "${sources}" || \
            { echo "UBUNTU_MIRROR is set, but ${sources} has no Ubuntu archive URI to replace" >&2; exit 1; }; \
        mirror=$(printf '%s' "${UBUNTU_MIRROR%/}" | sed -e 's/[\\&#]/\\&/g'); \
        sed -i -E "s#http://(archive|security)\.ubuntu\.com/ubuntu/#${mirror}/#" "${sources}"; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates libssl-dev gpgv && \
    rm -rf /var/lib/apt/lists/*

# Run as the base image's unprivileged uid so the Helm chart's runAsNonRoot
# default admits the container; the cache directory has to belong to it.
RUN mkdir -p /app/cache && chown 1000:1000 /app/cache

# Copy all built binaries
COPY --from=builder /app/target/release/modelexpress-server .
COPY --from=builder /app/target/release/modelexpress-cli .
COPY --from=builder /app/target/release/test_client .
COPY --from=builder /app/target/release/fallback_test .

# Copy the NOTICES files
COPY NOTICES .

# Expose the default port
EXPOSE 8001

# Set default environment variables (can be overridden)
ENV MODEL_EXPRESS_SERVER_PORT=8001
ENV MODEL_EXPRESS_LOG_LEVEL=info
ENV MODEL_EXPRESS_CACHE_DIRECTORY=/app/cache
ENV HF_HUB_CACHE=/app/cache
# Distributed backend is required; operators must set MX_METADATA_BACKEND (drives both
# the P2P and registry backends) plus the relevant connection env vars (REDIS_URL for
# Redis, or POD_NAMESPACE for the Kubernetes backend).

# Numeric on purpose: the kubelet verifies runAsNonRoot against the image user
# and cannot resolve a name.
USER 1000:1000

# Run the server by default
CMD ["./modelexpress-server"]
