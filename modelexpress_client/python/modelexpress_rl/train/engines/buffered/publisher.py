# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate reuse of registered trainer buffers during a versioned pull."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Thread

import torch
from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE

from .... import envs
from ....refit.buffered_pull import (
    POLL_SECONDS,
    bucket_checksum,
    bucket_notification,
    decode_bucket_notification,
    storage_span,
)
from ....refit.reshard.rendezvous import (
    PublishedShard,
    PublishedTensor,
    encode_shard_table,
)


@dataclass
class _Bucket:
    sequence: int
    header_size: int
    pending_readers: set[str]


@dataclass
class _Reader:
    agent_name: str
    session_id: str
    in_flight: tuple[int, int] | None = None
    finished: bool = False


class BufferedPublication:
    """Serve one version and fence each slot until its intended readers drain.

    The producer writes a slot and its header before notifying the reader.
    Only an acknowledgement from that reader's session for that sequence
    releases the slot. A timeout leaves the slot reserved.
    """

    def __init__(
        self, *, version_id: str, slots: int, readers: frozenset[str],
        headers: dict[int, torch.Tensor],
    ) -> None:
        if not version_id or slots < 1 or not readers:
            raise ValueError("a version, at least one slot, and readers are required")
        self.version_id = version_id
        self._readers = frozenset(readers)
        self._slots: list[_Bucket | None] = [None] * slots
        self._sessions: dict[str, _Reader] = {}
        self._next_sequence = 0
        self._finished = False
        self._completed = False
        self._cancelled = False
        self._packing = False
        self._error: Exception | None = None
        self._condition = Condition()
        if set(headers) != set(range(slots)):
            raise ValueError("one registered header per trainer slot is required")
        self._headers = [memoryview(headers[slot].numpy()) for slot in range(slots)]

    def start(self, manager, *, timeout: float) -> None:
        Thread(target=self._serve, args=(manager, timeout), daemon=True).start()

    def wait_reusable(self, slot: int, *, timeout: float) -> None:
        self._validate_slot(slot)
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._cancelled or self._error is not None or self._slots[slot] is None,
                timeout=timeout,
            ):
                raise TimeoutError(f"trainer buffer slot {slot} still has readers")
            self._check_error()

    @contextmanager
    def _packing_slot(self, slot: int, timeout: float):
        with self._condition:
            self.wait_reusable(slot, timeout=timeout)
            self._packing = True
        try:
            yield
        finally:
            with self._condition:
                self._packing = False
                self._condition.notify_all()

    def _pack_bucket(
        self,
        readers: frozenset[str],
        pack: Callable[[torch.Tensor], Mapping[str, torch.Tensor]],
        buffers: tuple[torch.Tensor, ...],
        agent_name: str,
        *,
        checksum: bool = False,
        timeout: float,
    ) -> None:
        """The single producer fills a slot only after its last reader acknowledges."""
        if self._finished or not readers or not readers <= self._readers:
            raise ValueError("no open publication for this reader")
        slot = self._next_sequence % len(buffers)
        with self._packing_slot(slot, timeout):
            buffer = buffers[slot]
            start = buffer.data_ptr()
            end = start + buffer.nbytes
            tensors = []
            checksum = checksum or envs.MX_RESHARD_PUBLISH_DIGEST
            for name, view in pack(buffer).items():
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
                    PublishedTensor(
                        name, str(view.dtype), view.element_size(), shape, [shard]
                    )
                )
            if not tensors:
                raise ValueError("cannot publish an empty bucket")
            self.publish(slot, encode_shard_table(tensors), readers=readers)

    def publish(self, slot: int, manifest: bytes, *, readers: frozenset[str]) -> None:
        self._validate_slot(slot)
        if not readers or not readers <= self._readers:
            raise ValueError("bucket readers must belong to the version")
        with self._condition:
            self._check_error()
            if self._finished or self._slots[slot] is not None:
                raise RuntimeError("trainer buffer slot is unavailable for publication")
            header = self._headers[slot]
            if not isinstance(manifest, bytes) or not 0 < len(manifest) <= len(header):
                raise ValueError("bucket manifest must fit in the registered header")
            header[: len(manifest)] = manifest
            self._slots[slot] = _Bucket(
                self._next_sequence, len(manifest), set(readers)
            )
            self._next_sequence += 1
            self._condition.notify_all()

    def finish(self) -> None:
        """Signal that no further buckets will be published for this version."""
        with self._condition:
            self._finished = True
            self._condition.notify_all()

    def cancel_if_unopened(self, *, timeout: float) -> bool:
        """Fence late opens before releasing an unadvertised version's slots."""
        with self._condition:
            if self._sessions:
                return False
            self._cancelled = True
            self._condition.notify_all()
            # A synchronous pack may still be writing a slot outside the lock.
            if not self._condition.wait_for(lambda: not self._packing, timeout=timeout):
                raise TimeoutError("trainer pack still writing a cancelled publication")
            return True

    def wait_drained(self, *, timeout: float) -> None:
        with self._condition:
            if not self._finished:
                raise RuntimeError(
                    "finish publication before waiting for readers to drain"
                )
            if not self._condition.wait_for(
                lambda: self._error is not None or self._completed, timeout=timeout
            ):
                raise TimeoutError("trainer publication still has readers")
            self._check_error()

    def _check_error(self) -> None:
        if self._cancelled:
            raise RuntimeError("trainer publication cancelled")
        if self._error is not None:
            raise RuntimeError(
                "trainer bucket notification stream failed"
            ) from self._error

    def _validate_slot(self, slot: int) -> None:
        if not 0 <= slot < len(self._slots):
            raise ValueError("unknown trainer buffer slot")

    def _serve(self, manager, timeout: float) -> None:
        deadline = None
        try:
            while True:
                progressed = False
                with self._condition:
                    if self._cancelled:
                        return
                    for agent_name, messages in manager.receive_notifications().items():
                        for raw in messages:
                            message = decode_bucket_notification(raw)
                            if message is not None and message[0] == self.version_id:
                                progressed |= self._receive(agent_name, message)
                    for reader_id, reader in self._sessions.items():
                        if not reader.finished and reader.in_flight is None:
                            progressed |= self._offer(manager, reader_id, reader)
                    if len(self._sessions) == len(self._readers) and all(
                        reader.finished for reader in self._sessions.values()
                    ):
                        self._completed = True
                        self._condition.notify_all()
                        return
                    # Only a granted read needs an acknowledgement deadline.
                    # Slot acquisition and final drain have their own timeouts.
                    if not any(r.in_flight for r in self._sessions.values()):
                        deadline = None
                    elif progressed or deadline is None:
                        deadline = time.monotonic() + timeout
                    elif time.monotonic() >= deadline:
                        raise TimeoutError(
                            "no progress in trainer bucket notification stream"
                        )
                    self._condition.wait(timeout=POLL_SECONDS)
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def _receive(self, agent_name: str, message: list) -> bool:
        if len(message) < 4:
            return False
        _, session_id, kind, reader_id, *payload = message
        if not isinstance(reader_id, str) or reader_id not in self._readers:
            return False
        reader = self._sessions.get(reader_id)
        if kind == "open" and reader is None and not payload:
            self._sessions[reader_id] = _Reader(agent_name, session_id)
            return True
        if (
            kind != "ack"
            or reader is None
            or reader.session_id != session_id
            or reader.agent_name != agent_name
            or reader.in_flight is None
        ):
            return False
        slot, sequence = reader.in_flight
        if len(payload) != 1 or type(payload[0]) is not int or payload[0] != sequence:
            return False
        bucket = self._slots[slot]
        assert bucket is not None
        bucket.pending_readers.remove(reader_id)
        reader.in_flight = None
        if not bucket.pending_readers:
            self._slots[slot] = None
            self._condition.notify_all()
        return True

    def _offer(self, manager, reader_id: str, reader: _Reader) -> bool:
        pending = [
            (bucket.sequence, slot, bucket.header_size)
            for slot, bucket in enumerate(self._slots)
            if bucket is not None and reader_id in bucket.pending_readers
        ]
        if not (pending or self._finished) or not manager.has_remote_metadata(
            reader.agent_name
        ):
            return False
        if pending:
            sequence, slot, size = min(pending)
            manager.send_notification(
                reader.agent_name,
                bucket_notification(
                    self.version_id, reader.session_id, "ready", slot, sequence, size
                ),
            )
            reader.in_flight = (slot, sequence)
        else:
            manager.send_notification(
                reader.agent_name,
                bucket_notification(self.version_id, reader.session_id, "end"),
            )
            reader.finished = True
        return True
