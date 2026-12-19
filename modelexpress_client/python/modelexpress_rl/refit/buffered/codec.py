# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode packed views and validate a complete bucket before issuing reads."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain

import torch

from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE

from ..reshard.rendezvous import (
    PublishedShard,
    PublishedTensor,
    decode_shard_table,
    encode_shard_table,
)
from ..reshard.transport.base import ReadDescriptor
from .layout import storage_span, strided_reads
from .protocol import PublishedSlot


def bucket_checksum(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return "sha256:" + hashlib.sha256(raw.cpu().numpy()).hexdigest()


def encode_bucket(
    views: Mapping[str, torch.Tensor],
    buffer: torch.Tensor,
    agent_name: str,
    *,
    checksum: bool,
) -> bytes:
    start = buffer.data_ptr()
    end = start + buffer.nbytes
    tensors = []
    for name, view in views.items():
        addr = view.data_ptr()
        if (
            view.device != buffer.device
            or not start <= addr <= end - storage_span(view).nbytes
        ):
            raise ValueError(f"{name}: expected a view in the current buffer")
        shape = tuple(view.shape)
        shard = PublishedShard(
            agent_name=agent_name,
            device_id=0,
            addr=addr,
            shard_offset=(0,) * view.ndim,
            shape=shape,
            memory_type=NIXL_DRAM_MEM_TYPE,
            stride=None if view.is_contiguous() else view.stride(),
            digest=bucket_checksum(view) if checksum else None,
        )
        tensors.append(
            PublishedTensor(name, str(view.dtype), view.element_size(), shape, [shard])
        )
    if not tensors:
        raise ValueError("cannot publish an empty bucket")
    return encode_shard_table(tensors)


@dataclass
class BucketReadPlan:
    descriptors: Iterator[ReadDescriptor]
    checks: list[tuple[str, str]]

    def verify(self, tensors: dict[str, torch.Tensor]) -> None:
        for name, expected in self.checks:
            if bucket_checksum(tensors[name]) != expected:
                raise ValueError(f"{name}: buffered transfer checksum mismatch")


def plan_bucket_reads(
    metadata: bytes,
    agent_name: str,
    slot: PublishedSlot,
    remaining: dict[str, torch.Tensor],
) -> BucketReadPlan:
    """Consume each name once and defer expanding strided views until transport."""
    checks = []
    groups = []
    for source in decode_shard_table(metadata):
        destination = remaining.pop(source.name, None)
        if destination is None:
            raise ValueError(f"unexpected or repeated rollout weight {source.name!r}")
        (shard,) = source.shards
        size = storage_span(destination).nbytes
        stride = None if destination.is_contiguous() else destination.stride()
        if (
            source.dtype != str(destination.dtype)
            or source.elsize != destination.element_size()
            or source.full_shape != tuple(destination.shape)
            or shard.stride != stride
            or shard.shape != source.full_shape
            or shard.shard_offset != (0,) * destination.ndim
            or shard.agent_name != agent_name
            or shard.device_id != 0
            or shard.memory_type != NIXL_DRAM_MEM_TYPE
            or not 0 <= shard.addr - slot.addr <= slot.capacity_bytes - size
        ):
            raise ValueError(
                f"invalid buffered metadata for rollout weight {source.name!r}"
            )
        if shard.digest is not None:
            checks.append((source.name, shard.digest))
        groups.append(strided_reads(agent_name, shard.addr, destination))
    if not groups:
        raise ValueError("trainer published an empty bucket")
    return BucketReadPlan(chain.from_iterable(groups), checks)
