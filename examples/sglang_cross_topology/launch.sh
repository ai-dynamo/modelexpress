#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run one task per node in a single TP group. Pass engine-specific flags after TP.
set -euo pipefail

: "${MX_SERVER_ADDRESS:?Set MX_SERVER_ADDRESS to the shared MX host:port}"
: "${MX_CROSSTOP_REVISION:?Pin the same immutable checkpoint revision in both jobs}"
: "${MODEL_PATH:?Set MODEL_PATH to the local snapshot directory}"
tp=${1:?Usage: launch.sh TP [SGLang flags...]}
shift
nodes=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
rank=${SLURM_PROCID:-0}
tasks=${SLURM_STEP_NUM_TASKS:-${SLURM_NTASKS:-1}}
for n in "$tp" "$nodes" "$tasks"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got $n" >&2; exit 2; }
done
if [[ ! $rank =~ ^(0|[1-9][0-9]*)$ ]] || (( tasks != nodes || rank >= nodes || tp % nodes != 0 )); then
    echo "Use one task per node and split TP evenly across nodes" >&2
    exit 2
fi
if [[ ! $MX_CROSSTOP_REVISION =~ ^([[:xdigit:]]{40}|[[:xdigit:]]{64})$ ]]; then
    echo "Expected a full revision, 40 or 64 hexadecimal digits" >&2
    exit 2
fi
if [[ ! -r $MODEL_PATH/config.json ]]; then
    echo "Cannot read $MODEL_PATH/config.json" >&2
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$root/modelexpress_client/python${PYTHONPATH:+:$PYTHONPATH}"
export MX_CROSSTOP=1
export MX_LOAD_STRATEGY_CHAIN=INFERENCE
export HF_HUB_OFFLINE=1
if [[ -z ${MX_P2P_CROSS_TOPOLOGY:-} ]]; then
    # 144 GiB per potential source rank for GLM-5.3 TP4 or TP8.
    export MX_P2P_CROSS_TOPOLOGY='{"max_staging_bytes":154618822656,"max_batch_bytes":268435456,"optimized_install":true,"prefetch":true,"batch_scales":true}'
fi
dist=()
if (( nodes > 1 )); then
    : "${DIST_INIT_ADDR:?Set DIST_INIT_ADDR to the first worker host:port of this TP group}"
    dist=(--nnodes "$nodes" --node-rank "$rank" --dist-init-addr "$DIST_INIT_ADDR")
fi
exec python -m sglang.launch_server --model-path "$MODEL_PATH" --tp "$tp" \
    "${dist[@]}" --load-format remote_instance --remote-instance-weight-loader-backend modelexpress \
    --modelexpress-config '{"transport":"nixl"}' "$@"
