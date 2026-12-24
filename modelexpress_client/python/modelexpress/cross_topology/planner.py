# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate checkpoint domains and plan NIXL reads using the RL reshard planner."""

import math
from contextlib import nullcontext

import torch
from modelexpress_rl.refit.reshard.slice_plan import plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.types import RecordedCopy


def _live_layout(shards, element_size):
    # Registration identity and addresses are live even for repeated layouts.
    if any(s.elsize != element_size or s.addr <= 0 for s in shards):
        raise ValueError("invalid source registration")
    return tuple((s.shard_offset, s.shape) for s in shards)


def validate_domains(shape, shards, element_size=2, *, checked=None):
    layout = _live_layout(shards, element_size)
    key = (shape, layout)
    if checked is None or key not in checked:
        _validate_layout(shape, layout)
        if checked is not None and len(checked) < 256:
            checked.add(key)


def _validate_layout(shape, layout):
    """Disjoint, in-bounds boxes with exact total volume cover the full tensor."""
    volume = 0
    boxes = []
    for offset, local_shape in layout:
        if len(local_shape) != len(shape) or len(offset) != len(shape):
            raise ValueError("source domain rank mismatch")
        box = tuple(
            zip(
                offset,
                (o + n for o, n in zip(offset, local_shape)),
            )
        )
        if any(
            n <= 0 or lo < 0 or hi > full
            for n, (lo, hi), full in zip(local_shape, box, shape)
        ):
            raise ValueError("source domain out of bounds")
        if any(
            all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(box, old))
            for old in boxes
        ):
            raise ValueError("overlapping source domains")
        boxes.append(box)
        volume += math.prod(local_shape)
    if volume != math.prod(shape):
        raise ValueError("incomplete source domains")


def plan_tensor(name, tensor, shards, window=None, geometry=None):
    shape = tuple(tensor.shape) if window is None else window.shape
    ops = () if window is None else (("narrow", (0, window.start, window.count), ()),)
    layout = _live_layout(shards, tensor.element_size())
    runs = None
    if geometry is not None:
        # Equal layouts share relative offsets only. Bind current sessions and
        # addresses below, even on a hit. This cache lives for one installation.
        key = (
            shape,
            ops,
            tuple(tensor.shape),
            tensor.stride(),
            tensor.dtype,
            layout,
        )
        runs = geometry.get(key)
    if runs is None:
        _validate_layout(shape, layout)
        copy = RecordedCopy(
            name,
            ops,
            name,
            0,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )
        # Meta replay needs view tracking even when the server uses inference mode.
        with torch.inference_mode(False) if window is not None else nullcontext():
            runs = plan_pull(
                copy,
                shape,
                tensor.dtype,
                tensor.element_size(),
                shards,
                buffer_indices=tuple(range(len(shards))),
            )
        if geometry is not None and len(geometry) < 256:
            geometry[key] = runs
    return [
        ReadDescriptor(
            shards[r.source_buffer].session,
            shards[r.source_buffer].addr + r.src_byte,
            tensor.data_ptr() + r.dst_byte,
            r.nbytes,
        )
        for r in runs
    ]
