# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Consume one version of a trainer's buffered publication."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from itertools import islice

import torch

from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE, NIXL_VRAM_MEM_TYPE

from ...refit.buffered.codec import plan_bucket_reads
from ...refit.buffered.protocol import (
    BUFFERED_HEADER_BYTES,
    POLL_SECONDS,
    PublishedSlot,
    bucket_notification,
    decode_bucket_notification,
)
from ...refit.reshard.transport.nixl import NixlReshardTransport
from ...refit.timing import add_refit_bytes, refit_span

_READ_BATCH_SIZE = 4096


@dataclass
class BufferedRead:
    version_id: str
    endpoint: str
    agent_name: str
    agent_metadata: bytes
    slots: dict[int, PublishedSlot]
    metrics: dict[str, float] = field(default_factory=dict)
    started: bool = False


class PullSession:
    """Acknowledge a bucket only after its reads and checksum checks complete."""

    def __init__(
        self, manager, header: torch.Tensor, read: BufferedRead, timeout: float
    ):
        self._manager = manager
        self._header = header
        self._read = read
        self._timeout = timeout
        self._session_id = uuid.uuid4().hex
        self._reader_id = next(iter(read.slots.values())).reader_id
        self._transport = NixlReshardTransport(
            self._manager,
            {read.agent_name: read.agent_name},
            {read.agent_name: 0},
            session_to_memory={read.agent_name: NIXL_DRAM_MEM_TYPE},
            local_mem_type=NIXL_VRAM_MEM_TYPE,
            timeout_seconds=self._timeout,
        )

    def _notify(self, kind, *payload):
        self._manager.send_notification(
            self._read.agent_name,
            bucket_notification(
                self._read.version_id, self._session_id, kind, self._reader_id, *payload
            ),
        )

    def pull_into(self, tensors: dict[str, torch.Tensor], is_optional=None) -> None:
        read = self._read
        transport = self._transport
        remaining = dict(tensors)
        self._notify("open")
        for slot, sequence, metadata in self._buckets():
            plan = plan_bucket_reads(
                metadata, read.agent_name, read.slots[slot], remaining
            )
            with refit_span("wire_transfer"):
                while batch := list(islice(plan.descriptors, _READ_BATCH_SIZE)):
                    read.started = True
                    transport.read(batch)
            plan.verify(tensors)
            self._notify("ack", sequence)
        for name, param in remaining.items():
            if is_optional is None or not is_optional(name, param):
                raise ValueError(
                    f"trainer stream ended before all rollout weights arrived: missing {name!r}"
                )
        add_refit_bytes(transport.bytes_moved)
        read.metrics.update(
            bytes_received=transport.bytes_moved, segments=transport.reads_issued
        )

    def _buckets(self):
        read = self._read
        notifications = self._bucket_notifications()
        last_sequence = -1
        while True:
            with refit_span("control_discovery", duration_key="pull_bucket_metadata_s"):
                kind, *payload = next(notifications)
                if kind == "end" and not payload:
                    return
                if kind != "ready" or len(payload) != 3:
                    raise ValueError("invalid trainer bucket notification")
                slot, sequence, size = payload
                if (
                    any(type(value) is not int for value in payload)
                    or slot not in read.slots
                    or sequence <= last_sequence
                    or not 0 < size <= BUFFERED_HEADER_BYTES
                ):
                    raise ValueError(
                        "invalid trainer bucket slot, sequence, or header size"
                    )
                metadata = self._read_header(read.slots[slot], size)
            yield slot, sequence, metadata
            last_sequence = sequence

    def _bucket_notifications(self):
        read = self._read
        deadline = time.monotonic() + self._timeout
        while True:
            messages = self._manager.receive_notifications()
            received = False
            for raw in messages.get(read.agent_name, ()):
                message = decode_bucket_notification(raw)
                if message is not None and message[:2] == [
                    read.version_id,
                    self._session_id,
                ]:
                    yield message[2:]
                    deadline = time.monotonic() + self._timeout
                    received = True
            if received:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("trainer has not sent a bucket notification")
            time.sleep(POLL_SECONDS)

    def _read_header(self, slot: PublishedSlot, size: int) -> bytes:
        self._manager.receive_dram_into_buffer(
            self._read.agent_name,
            slot.header_addr,
            self._header,
            size,
            timeout_seconds=self._timeout,
        )
        return self._header[:size].numpy().tobytes()
