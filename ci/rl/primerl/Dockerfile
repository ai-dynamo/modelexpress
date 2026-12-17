# syntax=docker/dockerfile:1.7
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG SERVER_IMAGE
FROM ${SERVER_IMAGE} AS server

# PrimeRL v0.12.1
FROM ghcr.io/primeintellect-ai/prime-rl@sha256:cdfb6c1dc3db15853087cbad8b79bdefe6a9409a0cbfc9570760fa9395ca402f
USER root
RUN apt-get update && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*
# Keep the qualified PrimeRL Torch/vLLM/NIXL dependency set; replace only the MX client.
RUN --mount=type=bind,source=modelexpress_client/python,target=/opt/mx-client,rw \
    uv pip install --python /app/.venv/bin/python --no-deps --reinstall /opt/mx-client
RUN uv pip install --python /app/.venv/bin/python 'pytest==8.4.1' 'toml==0.10.2'
# v0.12.1's bundled verifiers lacks episode_restore_point (PrimeRL #4979).
RUN uv pip install --python /app/.venv/bin/python --no-deps --reinstall 'verifiers==0.5.0' 'renderers==0.3.0'
COPY --from=server /app/modelexpress-server /app/.venv/bin/modelexpress-server
RUN test -x /app/.venv/bin/valkey-server && /app/.venv/bin/modelexpress-server --help >/dev/null
COPY --from=prime-rl /tests /app/tests
COPY ci/rl/primerl/run.sh ci/rl/primerl/prepare.py /opt/mx-ci/
ENV UV_NO_SYNC=1 WANDB_MODE=offline PRIME_RUNS_MODE=disabled
WORKDIR /app
RUN --mount=type=bind,source=ci/rl/primerl/metrics.patch,target=/tmp/metrics.patch \
    git apply /tmp/metrics.patch && python -c 'import prime_rl.components.env_worker_pool'
RUN python -c 'import modelexpress_rl; import prime_rl.transports.weights.modelexpress; import prime_rl.inference.vllm.worker.modelexpress'
RUN python -c 'import os, prime_runs; assert os.environ[prime_runs.MODE_ENV] == "disabled"'
ENTRYPOINT []
CMD ["bash", "/opt/mx-ci/run.sh"]
