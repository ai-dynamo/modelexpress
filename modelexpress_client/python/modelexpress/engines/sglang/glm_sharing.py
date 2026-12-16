# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read each replicated GLM checkpoint window once per four-GPU host."""

import hashlib
import logging
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor

logger = logging.getLogger(__name__)
_WIDTH = 4
_MIN_BYTES = 1 << 20
_TIMEOUT = timedelta(seconds=90)


def _membership(adapter, stream):
    # A pod name does not prove physical co-location. Compare both the Linux
    # boot ID and the ordered CUDA devices exposed to each process.
    device = torch.cuda.current_device()
    if (
        stream.finalized is None
        or not stream.placement
        or stream.placement.direct
        or stream.windows
        or stream.receive_mode != "batched"
        or stream.prefetch
        or stream.verify_checksums
        or stream.gpu_only
        or stream.overlap_reads
        or not stream.generation
        or adapter.get_device_id() != device
        or torch.cuda.device_count() != _WIDTH
        or not all(
            torch.cuda.can_device_access_peer(device, i)
            for i in range(_WIDTH)
            if i != device
        )
    ):
        raise ValueError(
            "node sharing requires hybrid GLM TP8 and local CUDA peer access"
        )
    host = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    devices = tuple(
        str(torch.cuda.get_device_properties(i).uuid) for i in range(_WIDTH)
    )
    policy = (
        stream.generation,
        stream.max_batch_bytes,
        stream.max_staging_bytes,
        stream.max_batch_descriptors,
    )
    return host, devices, device, policy


def _validate(states):
    if len(states) != 2 * _WIDTH or any(state is None for state in states):
        raise ValueError("missing or ineligible TP8 node sharing participant")
    hosts = set()
    seen = set()
    for start in (0, _WIDTH):
        node = states[start : start + _WIDTH]
        host, devices, _, _ = node[0]
        if (
            not host
            or host in hosts
            or len(set(devices)) != _WIDTH
            or seen.intersection(devices)
            or any(row[:2] != (host, devices) for row in node)
            or sorted(row[2] for row in node) != list(range(_WIDTH))
        ):
            raise ValueError("invalid host or GPU membership for node sharing")
        seen.update(devices)
        hosts.add(host)
    if any(row[3] != states[0][3] for row in states):
        raise ValueError("node sharing publication or policy mismatch")


def _owned_reads(batch, begin, end):
    for desc in batch:
        left = max(desc.dst_addr, begin)
        right = min(desc.dst_addr + desc.nbytes, end)
        if left < right:
            yield ReadDescriptor(
                desc.session, desc.src_addr + (left - desc.dst_addr), left, right - left
            )


@dataclass
class _Session:
    group: object
    owner: int
    device: object
    exchanges: int = 0
    local_bytes: int = 0
    exchange_seconds: float = 0
    vote_seconds: float = 0
    reusable: bool = True

    def agree(self, material=None):
        # A zero vote aborts the next collective. Never retry a failed collective.
        token = 0
        if material is not None:
            digest = hashlib.blake2b(repr(material).encode(), digest_size=8)
            token = 1 + int.from_bytes(digest.digest(), "little") % ((1 << 63) - 1)
        start = time.perf_counter()
        vote = torch.tensor([token, -token], device=self.device, dtype=torch.int64)
        self.reusable = False
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group)
        if vote.tolist() != [token, -token] or not token:
            raise RuntimeError("node peer failed or window plans disagree")
        self.reusable = True
        self.vote_seconds += time.perf_counter() - start

    def exchange(self, arena, size):
        start = time.perf_counter()
        width = size // _WIDTH
        shard = arena.narrow(0, self.owner * width, width)
        self.reusable = False
        # In-place NCCL AllGather. Each input aliases its output segment.
        dist.all_gather_into_tensor(arena[:size], shard, group=self.group)
        if arena.is_cuda:
            torch.cuda.synchronize(arena.device)
        self.reusable = True
        self.exchanges += 1
        self.local_bytes += size - width
        self.exchange_seconds += time.perf_counter() - start

    def batches(self, stream):
        arena = stream.arenas["receive"]
        capacity = min(stream.max_batch_bytes, arena.numel())
        for index, (entries, size) in enumerate(stream._layouts(capacity)):
            views = stream._batch_views(entries, 0)
            # A padded window could expose uninitialized storage to the peers.
            if (
                size < _MIN_BYTES
                or size % _WIDTH
                or sum(t.nbytes for t in views.values()) != size
            ):
                stream._read_views(views.items())
            else:
                width = size // _WIDTH
                base = arena.data_ptr() + self.owner * width
                covered = 0
                for batch in stream._descriptor_batches(views.items()):
                    reads = list(_owned_reads(batch, base, base + width))
                    if reads:
                        stream.transport.read(reads)
                        stream.read_batches += 1
                        covered += sum(d.nbytes for d in reads)
                if covered != width:
                    raise RuntimeError("incomplete node sharing interval")
                self.agree((index, size, entries))
                self.exchange(arena, size)
            yield views
            if arena.is_cuda:
                torch.cuda.synchronize(arena.device)


def shared_iterator(stream, adapter):
    try:
        state = _membership(adapter, stream)
    except (ValueError, RuntimeError, AttributeError, OSError) as exc:
        logger.warning("Ineligible node sharing participant: %s", exc)
        state = None
    _validate(adapter.all_gather_state(state))
    rank = dist.get_rank()
    # All TP ranks create groups in the same order, including nonmembers.
    for first in (0, _WIDTH):
        members = list(range(first, first + _WIDTH))
        group = dist.new_group(members, backend="nccl", timeout=_TIMEOUT)
        if rank in members:
            session = _Session(group, rank - first, stream.device)
    # Keep the group attached to the stream on any exceptional path.
    stream.share_session = session
    ok = False
    try:
        try:
            yield from stream._iterate(lambda: session.batches(stream))
            if not stream.complete or not session.exchanges:
                raise RuntimeError("empty or incomplete node sharing installation")
            session.agree(("finished", session.exchanges))
        except BaseException:
            if session.reusable:
                with suppress(Exception):
                    session.agree()
            raise
        dist.destroy_process_group(session.group)
        ok = True
    finally:
        stream.complete = False
        if not ok:
            with suppress(Exception):
                adapter.all_gather_state(False)
        elif not all(adapter.all_gather_state(True)):
            raise RuntimeError("another node failed installation")
    stream.complete = True
    del stream.share_session
    logger.info(
        "LOCAL_SHARE rank=%d bytes=%d seconds=%.6f calls=%d vote_seconds=%.6f remote_bytes=%d",
        rank,
        session.local_bytes,
        session.exchange_seconds,
        session.exchanges,
        session.vote_seconds,
        stream.transport.bytes_moved,
    )
