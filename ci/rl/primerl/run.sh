#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /app
export PYTEST_OUTPUT_DIR="/models/mx-primerl-ci/${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}/outputs"
export USERNAME_CI=CI_RUNNER
mkdir -p "$PYTEST_OUTPUT_DIR"
test -d /sys/class/net || { echo "PrimeRL would skip MX/NIXL tests without /sys/class/net" >&2; exit 1; }
python /opt/mx-ci/prepare.py
evidence=$(dirname "$PYTEST_OUTPUT_DIR")
nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits --loop-ms=500 > "$evidence/gpu.csv" &
sampler=$!
finish() {
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
    for file in /tmp/mx-{publication,watcher,apply}.jsonl; do
        if [ -f "$file" ]; then cp "$file" "$evidence/"; fi
    done
}
trap finish EXIT
python -m pytest tests/integration/test_reverse_text_modelexpress.py -v \
    --junitxml="$evidence/junit.xml"
