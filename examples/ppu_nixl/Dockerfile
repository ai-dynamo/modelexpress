# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# PPU-adapted NIXL/UCX on top of the SAIL runtime image.
# Build: docker build -t ppu-nixl:dev .
# Run:   docker run --rm --privileged --network host --ipc host ppu-nixl:dev \
#            bash -c "source /opt/ppu_nixl/env.sh && python3 /opt/ppu_nixl/smoke_test.py --vram"
ARG BASE=ppu-qwen35:01fc5e

FROM ${BASE} AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        git autoconf automake libtool make gcc g++ pkg-config \
        python3-dev python3-venv libnuma-dev libibverbs-dev librdmacm-dev \
    && rm -rf /var/lib/apt/lists/*
COPY build.sh ucx-ppu-support.patch ppu_anchor.c /build/
RUN PPU_SDK=/usr/local/PPU_SDK PREFIX=/opt/ppu_nixl WORKDIR=/build/work /build/build.sh

FROM ${BASE}
COPY --from=build /opt/ppu_nixl /opt/ppu_nixl
COPY env.sh smoke_test.py /opt/ppu_nixl/
RUN python3 -m pip install --no-cache-dir numpy
CMD ["/bin/bash"]
