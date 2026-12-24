#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One invocation per node. Pass the normal SGLang workload arguments after the mode.
set -euo pipefail

mode=${1:?usage: serve.sh disk|auto|manual [SGLang arguments...]}
shift
: "${MODEL:?set MODEL to the local checkpoint path}" "${TP:?set TP to the total tensor parallel width}"
nodes=${NNODES:-${SLURM_NNODES:-1}}
rank=${NODE_RANK:-${SLURM_PROCID:-0}}
if [[ ! $TP =~ ^[1-9][0-9]*$ || ! $nodes =~ ^[1-9][0-9]*$ || ! $rank =~ ^(0|[1-9][0-9]*)$ ]] ||
    (( rank >= nodes || TP % nodes != 0 )); then
    echo "Need one task per node, 0 <= node rank < nodes and TP divisible by nodes" >&2
    exit 2
fi
args=(--model-path "$MODEL" --tp "$TP" --host "${HTTP_HOST:-127.0.0.1}" --port "${HTTP_PORT:-30000}")
if (( nodes > 1 )); then
    args+=(--nnodes "$nodes" --node-rank "$rank"
        --dist-init-addr "${LEADER:?set LEADER to the first host of this replica}:${DIST_PORT:-50000}")
fi

unset MODEL_EXPRESS_URL MX_SGLANG_CROSS_TOPOLOGY MX_P2P_COLD_START MX_ARTIFACT_TRANSFER
launcher=(-m sglang.launch_server)
case "$mode" in
    disk)
        unset MX_SERVER_ADDRESS MX_CROSSTOP MX_CROSSTOP_REVISION MX_P2P_CROSS_TOPOLOGY
        ;;
    auto)
        : "${MX_SERVER_ADDRESS:?set MX_SERVER_ADDRESS}" "${MX_CROSSTOP_REVISION:?pin the checkpoint revision}"
        export MX_CROSSTOP=1
        ;;
    manual)
        : "${MX_P2P_CROSS_TOPOLOGY:?provide the source or target JSON}"
        unset MX_SERVER_ADDRESS MX_CROSSTOP_REVISION
        export MX_CROSSTOP=0
        launcher=(-m modelexpress.engines.sglang.startup)
        ;;
    *) echo "Use disk, auto or manual" >&2; exit 2 ;;
esac
if [[ $mode != disk ]]; then
    export MX_LOAD_STRATEGY_CHAIN=INFERENCE
    args+=(--load-format remote_instance --remote-instance-weight-loader-backend modelexpress
        --modelexpress-config '{"transport":"nixl"}')
fi
if [[ -n ${AUDIT_LAUNCHER:-} ]]; then
    [[ $mode != disk && -f $AUDIT_LAUNCHER ]] || { echo "Use the audit launcher with auto or manual" >&2; exit 2; }
    launcher=("$AUDIT_LAUNCHER")
fi
printf 'start=%s mode=%s tp=%s node=%s/%s host=%s\n' "$(date -u +%FT%TZ)" "$mode" "$TP" "$rank" "$nodes" "$(hostname)"
exec python "${launcher[@]}" "${args[@]}" "$@"
