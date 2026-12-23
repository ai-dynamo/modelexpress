# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, synchronous NIXL reads from a frozen GPU publication."""

from contextlib import contextmanager

from modelexpress.nixl_transfer import ReadPreparationError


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
