# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate checkpoint domains and plan NIXL reads using the RL reshard planner."""

import math

from modelexpress_rl.refit.reshard.slice_plan import plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.types import RecordedCopy


def validate_domains(shape, shards, element_size=2):
    """Disjoint, in-bounds boxes with exact total volume cover the full tensor."""
    volume = 0
    boxes = []
    for shard in shards:
        if len(shard.shape) != len(shape) or len(shard.shard_offset) != len(shape):
            raise ValueError("source domain rank mismatch")
        box = tuple(
            zip(
                shard.shard_offset,
                (o + n for o, n in zip(shard.shard_offset, shard.shape)),
            )
        )
        if any(
            n <= 0 or lo < 0 or hi > full
            for n, (lo, hi), full in zip(shard.shape, box, shape)
        ):
            raise ValueError("source domain out of bounds")
        if any(
            all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(box, old))
            for old in boxes
        ):
            raise ValueError("overlapping source domains")
        if shard.elsize != element_size or shard.addr <= 0:
            raise ValueError("invalid source registration")
        boxes.append(box)
        volume += math.prod(shard.shape)
    if volume != math.prod(shape):
        raise ValueError("incomplete source domains")


def plan_tensor(name, tensor, shards):
    validate_domains(tuple(tensor.shape), shards, tensor.element_size())
    copy = RecordedCopy(
        name, (), name, 0, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype
    )
    runs = plan_pull(
        copy,
        tensor.shape,
        tensor.dtype,
        tensor.element_size(),
        shards,
        buffer_indices=tuple(range(len(shards))),
    )
    return [
        ReadDescriptor(
            shards[r.source_buffer].session,
            shards[r.source_buffer].addr + r.src_byte,
            tensor.data_ptr() + r.dst_byte,
            r.nbytes,
        )
        for r in runs
    ]
