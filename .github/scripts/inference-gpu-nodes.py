# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a Kubernetes NodeList and emit eligible AKS pools for node affinity."""

import argparse
import json
import sys
from collections import Counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", choices=["fleet", "rdma", "multi-node"])
    parser.add_argument("size", type=int, help="worker GPUs for fleet or hosts per RDMA domain")
    args = parser.parse_args()

    fleet = args.placement == "fleet"
    full_gpu = args.placement == "multi-node"
    devices_per_host = 2 if full_gpu else 1
    capacity_by_pool = Counter()
    for node in json.load(sys.stdin)["items"]:
        labels = node["metadata"].get("labels", {})
        pool = labels.get("agentpool")
        if not pool or "A100" not in labels.get("nvidia.com/gpu.product", ""):
            continue
        if node.get("spec", {}).get("unschedulable"):
            continue
        status = node.get("status", {})
        if not any(
            condition["type"] == "Ready" and condition["status"] == "True"
            for condition in status.get("conditions", [])
        ):
            continue
        capacity = status.get("allocatable", {})
        gpus = int(capacity.get("nvidia.com/gpu", "0"))
        if gpus < devices_per_host:
            continue
        if full_gpu and labels.get("nvidia.com/mig.config") != "all-disabled":
            continue
        if fleet:
            capacity_by_pool[pool] += gpus
        elif int(capacity.get("rdma/ib", "0")) >= devices_per_host:
            capacity_by_pool[pool] += 1

    if fleet:
        pools = sorted(capacity_by_pool) if sum(capacity_by_pool.values()) >= args.size else []
    else:
        pools = sorted(pool for pool, hosts in capacity_by_pool.items() if hosts >= args.size)
    if not pools:
        raise SystemExit(f"No eligible GPU pools for {args.placement} placement (required size {args.size})")
    print(json.dumps(pools))


if __name__ == "__main__":
    main()
