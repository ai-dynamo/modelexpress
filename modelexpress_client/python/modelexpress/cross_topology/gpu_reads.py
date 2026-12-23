# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, synchronous NIXL reads from a frozen GPU publication."""

import base64
import uuid
from contextlib import contextmanager

from modelexpress.nixl_transfer import NixlTransferManager, ReadPreparationError


def register_gpu_source(device, tensors, cleanup):
    """Roll back the registration unless the caller commits the publication."""
    manager = NixlTransferManager(f"final-source-{uuid.uuid4().hex}", device)
    cleanup.callback(manager.shutdown)
    manager.initialize()
    metadata = manager.register_tensors(tensors, force_per_tensor=True)
    return manager, base64.b64encode(metadata).decode()


@contextmanager
def overlap_manager(device, stream):
    """Keep an independent reader alive if completion is still uncertain."""
    manager = NixlTransferManager(f"final-overlap-{uuid.uuid4().hex}", device)
    try:
        manager.initialize()
        yield manager
    finally:
        if stream.gpu_read_in_flight:
            stream.worker_manager = manager
        else:
            manager.shutdown()


def bind_gpu_peer(manager, metadata, expected):
    peer = manager.add_remote_agent(base64.b64decode(metadata, validate=True))
    if peer not in (expected, expected.encode()):
        raise ValueError("stale NIXL GPU registration")
    return peer


@contextmanager
def registered_destinations(manager, tensors):
    """On failure, leave teardown to the receive session that owns the buffers."""
    manager.register_additional_tensors(tensors)
    yield
    manager.deregister_tensors(list(tensors))


def _read_batches(ranges, limit=1 << 30, *, max_descriptors=4096):
    """Keep the total per NIXL operation bounded, even after range coalescing."""
    if limit <= 0 or max_descriptors <= 0:
        raise ValueError("read limit must be positive")
    batch = []
    used = 0
    for remote, local, size, device in ranges:
        if size <= 0:
            raise ValueError("invalid GPU read extent")
        while size:
            length = min(size, limit - used)
            batch.append((remote, local, length, device))
            used += length
            if used == limit or len(batch) == max_descriptors:
                yield batch
                batch = []
                used = 0
            remote += length
            local += length
            size -= length
    if batch:
        yield batch


def read_gpu_ranges(stream, manager, peer, ranges):
    """Only a submitted, unconfirmed operation must keep the source lease alive."""
    moved = 0
    for batch in _read_batches(ranges, max_descriptors=stream.max_batch_descriptors):
        stream.gpu_read_in_flight = True
        try:
            posted = manager.post_read_batch(
                peer, batch, mem_type="VRAM", local_mem_type="VRAM"
            )
        except ReadPreparationError:
            stream.gpu_read_in_flight = False
            raise
        nbytes, count, _ = manager.await_read_batches([posted], timeout_seconds=60)
        if count != len(batch) or nbytes != sum(r[2] for r in batch):
            raise RuntimeError("incomplete finalized GPU batch")
        stream.gpu_read_in_flight = False
        moved += nbytes
    return moved
