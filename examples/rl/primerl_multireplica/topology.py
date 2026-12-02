# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit physical placement for independent PrimeRL rollout replicas."""


def topology(
    replicas: int,
    trainers: int = 8,
    tp: int = 4,
    *,
    smoke=False,
    isolated=False,
    gpus_per_node: int = 8,
):
    if gpus_per_node not in (4, 8):
        raise ValueError("gpus_per_node must be 4 or 8")
    if replicas not in (1, 2, 4):
        raise ValueError("replicas must be 1, 2 or 4")
    if smoke:
        if trainers != 4 or replicas * tp > 4 or tp not in (1, 2, 4):
            raise ValueError("smoke uses four trainers and at most four rollout GPUs")
        trainer_nodes, nodes = 1, (2 if gpus_per_node == 4 else 1)
        rollout_node = nodes - 1
        rollout_start = 0 if gpus_per_node == 4 else 4
        assignments = [(0, list(range(4)))]
        placements = [
            (
                rollout_node,
                list(range(rollout_start + r * tp, rollout_start + (r + 1) * tp)),
            )
            for r in range(replicas)
        ]
    else:
        if trainers not in (8, 16) or tp != 4:
            raise ValueError("Qwen campaign supports 8/16 trainers and TP4")
        isolated = isolated or gpus_per_node == 4
        trainer_nodes = trainers // gpus_per_node
        nodes = trainer_nodes + (replicas if isolated else 2)
        assignments = [(n, list(range(gpus_per_node))) for n in range(trainer_nodes)]
        placements = []
        for r in range(replicas):
            node = trainer_nodes + (r if isolated else r % 2)
            start = 0 if isolated else (r // 2) * tp
            placements.append((node, list(range(start, start + tp))))
    trainer_rows = [
        dict(node=n, gpus=g, trainer_node_rank=i)
        for i, (n, g) in enumerate(assignments)
    ]
    replica_rows = [
        dict(replica=r, node=n, gpus=g, rank_offset=r * tp, tp=tp, internal_dp=1)
        for r, (n, g) in enumerate(placements)
    ]
    used = [
        (row["node"], gpu) for row in trainer_rows + replica_rows for gpu in row["gpus"]
    ]
    if len(used) != len(set(used)):
        raise ValueError("GPU assignments overlap")
    return dict(
        trainers=trainers,
        replicas=replicas,
        tp=tp,
        inference_world_size=replicas * tp,
        trainer_nodes=trainer_nodes,
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        allocated_gpus=nodes * gpus_per_node,
        active_gpus=len(used),
        placement="smoke" if smoke else ("isolated" if isolated else "packed"),
        trainer_processes=trainer_rows,
        replica_processes=replica_rows,
    )
