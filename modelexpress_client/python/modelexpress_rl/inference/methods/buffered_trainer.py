# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pull trainer-packed buffers directly into paused rollout weights."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain, islice

import torch
from modelexpress.nixl_transfer import (
    NIXL_DRAM_MEM_TYPE,
    NIXL_VRAM_MEM_TYPE,
    NixlTransferManager,
)

from ...refit.buffered_pull import (
    BUFFERED_HEADER_BYTES,
    BUFFERED_HEADER_PREFIX,
    POLL_SECONDS,
    PublishedSlot,
    SlotManifest,
    bucket_checksum,
    bucket_notification,
    decode_bucket_notification,
    storage_span,
)
from ...refit.reshard.geometry import overlapping_destination_groups
from ...refit.reshard.rendezvous import (
    decode_shard_table,
    decode_stable_manifest,
)
from ...refit.reshard.transport.base import ReadDescriptor
from ...refit.reshard.transport.nixl import NixlReshardTransport
from ...refit.timing import add_refit_bytes, refit_span
from ...train.adapter import WeightPayloadFormat
from ..nixl_staged_transfer import _load_agent_metadata
from ..plan import (
    MethodCapabilities,
    PreparedRuntimeTensors,
    ResolvedTrainerSource,
    UpdateMethod,
    WeightSource,
)


_READ_BATCH_SIZE = 4096


def _nixl_peer_endpoint(endpoint: str, agent_name: str) -> tuple[str, int]:
    try:
        host, port_text = endpoint.rsplit(":", 1)
        port = int(port_text)
    except ValueError as error:
        raise RuntimeError(
            f"Trainer published an unusable metadata endpoint: {endpoint!r}"
        ) from error
    if not host or not 1 <= port <= 65535 or not agent_name:
        raise RuntimeError(
            "Trainer published unusable NIXL connection metadata: "
            f"endpoint={endpoint!r}, agent_name={agent_name!r}"
        )
    return host, port


@dataclass
class _BufferedRead:
    version_id: str
    endpoint: str
    agent_name: str
    agent_metadata: bytes
    slots: dict[int, PublishedSlot]
    metrics: dict[str, float] = field(default_factory=dict)
    started: bool = False


class BufferedTrainerNixlUpdateMethod(UpdateMethod):
    """Pull trainer-packed buckets into this rollout rank's live GPU weights.

    The version manifest identifies the trainer's reusable pinned DRAM slots
    and their headers. Each header describes the tensors currently in its slot,
    already packed for this rollout rank's layout.

    While generation is paused, open a session for the version. For each ready
    notification, read the header and then pull the tensor bytes directly into
    the registered GPU parameters. Acknowledge the bucket after the read
    completes so the trainer can reuse its slot during the same version.
    After the end notification, require coverage of every live parameter before
    handing off to the engine installer for post-load processing.
    """

    def __init__(
        self, *, reader_id, device_id, accelerator_backend, worker_id, tensors, timeout
    ):
        self._reader_id = reader_id
        self._tensors = tensors
        self._timeout = timeout
        self._worker_id = worker_id
        self._device_id = device_id
        self._backend = accelerator_backend
        self._manager = self._new_manager()
        self._registered: tuple | None = None
        self._source: tuple[str, bytes, str] | None = None
        self._header: torch.Tensor | None = None
        self._poisoned = False
        self._register_destination(self._tensors())

    def _new_manager(self):
        # A trainer may still cache the previous agent's registrations.
        return NixlTransferManager(
            agent_name=f"mx-buffered-generator-{self._worker_id}-{uuid.uuid4().hex}",
            device_id=self._device_id,
            listen_port=None,
            accelerator_backend=self._backend,
        )

    @property
    def capabilities(self) -> MethodCapabilities:
        return MethodCapabilities(
            payload_formats=frozenset({WeightPayloadFormat.FULL_TENSOR}),
            sources=frozenset({WeightSource.TRAINER}),
            artifact_type=PreparedRuntimeTensors,
        )

    def prepare(self, *, version, source) -> PreparedRuntimeTensors:
        if self._poisoned:
            raise RuntimeError("failed trainer pull requires restarting the generator")
        if not isinstance(source, ResolvedTrainerSource):
            raise TypeError("buffered NIXL pull requires a trainer publication")
        return PreparedRuntimeTensors(self._resolve_read(version.version_id, source))

    def _resolve_read(
        self, version_id: str, source: ResolvedTrainerSource
    ) -> _BufferedRead:
        manifests = []
        for worker in source.snapshot.shards:
            manifest = decode_stable_manifest(worker.metadata)
            if not isinstance(manifest, SlotManifest):
                raise ValueError("expected a buffered slot manifest")
            manifests.append(manifest)
        # Single-engine publications use rank IDs without a rendezvous address.
        reader = self._reader_id
        if not any(":" in slot.reader_id for m in manifests for slot in m.slots):
            reader = reader.split("/", 1)[-1] if ":" in reader else reader
        matches = []
        for manifest in manifests:
            slots = {
                slot.slot_id: slot
                for slot in manifest.slots
                if slot.reader_id == reader
            }
            if slots:
                matches.append((manifest, slots))
        if len(matches) != 1:
            raise ValueError(
                f"expected one buffered trainer source for rank {self._reader_id}"
            )
        manifest, slots = matches[0]
        return _BufferedRead(
            version_id,
            manifest.metadata_endpoint,
            manifest.agent_name,
            manifest.agent_metadata,
            slots,
        )

    def _register_destination(self, tensors) -> None:
        if not tensors or any(
            not self._backend.is_accel_tensor(param) for param in tensors.values()
        ):
            raise ValueError(
                f"buffered trainer pull requires {self._backend.name} weights"
            )
        overlaps = overlapping_destination_groups(tensors.items())
        if overlaps:
            raise ValueError(f"overlapping rollout weights: {', '.join(overlaps[0])}")
        layout = self._destination_layout(tensors)
        self._manager.initialize()
        try:
            self._manager.register_tensors(
                {name: storage_span(t) for name, t in tensors.items()}
            )
            # XPU pinned memory is SYCL host USM, which ibv_reg_mr rejects.
            header = torch.empty(
                BUFFERED_HEADER_BYTES,
                dtype=torch.uint8,
                pin_memory=self._backend.torch_device_type == "cuda",
            )
            self._manager.register_additional_tensors({BUFFERED_HEADER_PREFIX: header})
        except BaseException:
            self._manager.shutdown()
            raise
        self._header = header
        self._registered = layout

    @contextmanager
    def installation_context(self, prepared):
        if self._poisoned:
            raise RuntimeError("failed trainer pull requires restarting the generator")
        read = prepared.staged
        tensors = self._tensors()
        if self._destination_layout(tensors) != self._registered:
            self.close()
            self._manager = self._new_manager()
            self._register_destination(tensors)
        self._connect_source(read)
        self._pull_buckets(read, tensors)
        yield

    def _connect_source(self, read: _BufferedRead) -> None:
        source = (read.agent_name, read.agent_metadata, read.endpoint)
        if self._source == source:
            return
        if self._source is not None:
            self._manager.remove_remote_agent(self._source[0])
            self._source = None
        host, port = _nixl_peer_endpoint(read.endpoint, read.agent_name)
        _load_agent_metadata(self._manager, {read.agent_name: read.agent_metadata})
        self._manager.send_local_metadata(host, port)
        self._source = source

    def _pull_buckets(
        self, read: _BufferedRead, tensors: dict[str, torch.Tensor]
    ) -> None:
        session_id = uuid.uuid4().hex
        reader_id = next(iter(read.slots.values())).reader_id

        def notify(kind, *payload):
            self._manager.send_notification(
                read.agent_name,
                bucket_notification(
                    read.version_id, session_id, kind, reader_id, *payload
                ),
            )

        transport = NixlReshardTransport(
            self._manager,
            {read.agent_name: read.agent_name},
            {read.agent_name: 0},
            session_to_memory={read.agent_name: NIXL_DRAM_MEM_TYPE},
            local_mem_type=NIXL_VRAM_MEM_TYPE,
            timeout_seconds=self._timeout,
        )
        remaining = dict(tensors)
        try:
            notify("open")
            for slot, sequence, metadata in self._buckets(read, session_id):
                checks = []
                descriptors = self._descriptors(
                    metadata, read.agent_name, read.slots[slot], remaining, checks
                )
                with refit_span("wire_transfer"):
                    while batch := list(islice(descriptors, _READ_BATCH_SIZE)):
                        read.started = True
                        transport.read(batch)
                for name, expected in checks:
                    if bucket_checksum(tensors[name]) != expected:
                        raise ValueError(f"{name}: buffered transfer checksum mismatch")
                notify("ack", sequence)
            if remaining:
                raise ValueError(
                    "trainer stream ended before all rollout weights arrived"
                )
        except BaseException:
            # Even a timeout before the first weight read can leave a slot
            # assigned to this session. A new session cannot acknowledge it.
            self._poisoned = True
            raise
        add_refit_bytes(transport.bytes_moved)
        read.metrics.update(
            bytes_received=transport.bytes_moved, segments=transport.reads_issued
        )

    def _buckets(self, read, session_id):
        notifications = self._bucket_notifications(read, session_id)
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
                metadata = self._read_header(read, slot, size)
            yield slot, sequence, metadata
            last_sequence = sequence

    def _bucket_notifications(self, read, session_id):
        deadline = time.monotonic() + self._timeout
        while True:
            messages = self._manager.receive_notifications()
            received = False
            for raw in messages.get(read.agent_name, ()):
                message = decode_bucket_notification(raw)
                if message is not None and message[:2] == [read.version_id, session_id]:
                    yield message[2:]
                    deadline = time.monotonic() + self._timeout
                    received = True
            if received:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("trainer has not sent a bucket notification")
            time.sleep(POLL_SECONDS)

    def _read_header(self, read, slot, size):
        try:
            self._manager.receive_dram_into_buffer(
                read.agent_name,
                read.slots[slot].header_addr,
                self._header,
                size,
                timeout_seconds=self._timeout,
            )
        except BaseException:
            self._poisoned = True
            raise
        return self._header[:size].numpy().tobytes()

    @staticmethod
    def _destination_layout(tensors) -> tuple:
        return tuple(
            (
                name,
                parameter.data_ptr(),
                tuple(parameter.shape),
                parameter.stride(),
                parameter.dtype,
            )
            for name, parameter in tensors.items()
        )

    @staticmethod
    def _descriptors(metadata, agent_name, slot: PublishedSlot, remaining, checks=None):
        groups = []
        for source in decode_shard_table(metadata):
            destination = remaining.pop(source.name, None)
            if destination is None:
                raise ValueError(
                    f"unexpected or repeated rollout weight {source.name!r}"
                )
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
            if shard.digest is not None and checks is not None:
                checks.append((source.name, shard.digest))
            groups.append(_strided_reads(agent_name, shard.addr, destination))
        if not groups:
            raise ValueError("trainer published an empty bucket")
        return chain.from_iterable(groups)

    def mutated_during_installation_context(self, prepared) -> bool:
        return prepared.staged.started

    def installation_failed(self, prepared) -> None:
        if prepared.staged.started:
            self._poisoned = True

    def release(self, prepared) -> None:
        pass

    def validate_close(self) -> None:
        if self._poisoned:
            raise RuntimeError(
                "retain registered rollout weights until the process exits"
            )

    def close(self) -> None:
        self.validate_close()
        if self._registered is not None:
            self._manager.shutdown()
            self._registered = None
            self._source = None
            self._header = None


def _strided_reads(agent, address, tensor):
    """Coalesce dense dimensions and leave gaps in shared storage untouched."""
    target = tensor.data_ptr()
    if tensor.is_contiguous():
        yield ReadDescriptor(agent, address, target, tensor.nbytes)
        return

    width = 1
    gaps = []
    for stride, count in sorted(zip(tensor.stride(), tensor.shape)):
        if count <= 1 or stride == 0:
            continue
        if stride == width and not gaps:
            width *= count
        else:
            gaps.append((stride, count))

    def offsets(dim, base):
        if dim == len(gaps):
            yield base
            return
        stride, count = gaps[dim]
        for i in range(count):
            yield from offsets(dim + 1, base + i * stride)

    item = tensor.element_size()
    for offset in offsets(0, 0):
        yield ReadDescriptor(
            agent, address + offset * item, target + offset * item, width * item
        )
