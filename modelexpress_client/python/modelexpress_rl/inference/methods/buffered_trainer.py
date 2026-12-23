# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pull trainer-packed buffers directly into paused rollout weights."""

from __future__ import annotations

import uuid
from contextlib import contextmanager

import torch

from modelexpress.nixl_transfer import NixlTransferManager

from ...refit.buffered.layout import registration_layout, storage_span
from ...refit.buffered.protocol import (
    BUFFERED_HEADER_BYTES,
    BUFFERED_HEADER_PREFIX,
    SlotManifest,
)
from ...refit.reshard.geometry import overlapping_destination_groups
from ...refit.reshard.rendezvous import decode_stable_manifest
from ...train.adapter import WeightPayloadFormat
from ..nixl_peer import load_agent_metadata, peer_endpoint
from ..plan import (
    MethodCapabilities,
    PreparedRuntimeTensors,
    ResolvedTrainerSource,
    UpdateMethod,
    WeightSource,
)
from .buffered_session import BufferedRead, PullSession


class RegisteredDestination:
    """Keep the NIXL agent and its peer alive while rollout storage is stable."""

    def __init__(self, worker_id, device_id, accelerator_backend, tensors):
        self._worker_id = worker_id
        self._device_id = device_id
        self._backend = accelerator_backend
        self._source: tuple[str, bytes, str] | None = None
        self._registered: dict | None = None
        self._register(tensors)

    def _register(self, tensors) -> None:
        if not tensors or any(
            not self._backend.is_accel_tensor(param) for param in tensors.values()
        ):
            raise ValueError(
                f"buffered trainer pull requires {self._backend.name} weights"
            )
        overlaps = overlapping_destination_groups(tensors.items())
        if overlaps:
            raise ValueError(f"overlapping rollout weights: {', '.join(overlaps[0])}")
        layout = registration_layout(tensors)
        # A trainer may still cache the previous agent's registrations.
        self._manager = NixlTransferManager(
            agent_name=f"mx-buffered-generator-{self._worker_id}-{uuid.uuid4().hex}",
            device_id=self._device_id,
            listen_port=None,
            accelerator_backend=self._backend,
        )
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

    def session(self, read: BufferedRead, tensors, timeout: float) -> PullSession:
        if registration_layout(tensors) != self._registered:
            self.close()
            self._register(tensors)
        self._connect(read)
        return PullSession(self._manager, self._header, read, timeout)

    def _connect(self, read: BufferedRead) -> None:
        source = (read.agent_name, read.agent_metadata, read.endpoint)
        if self._source == source:
            return
        if self._source is not None:
            self._manager.remove_remote_agent(self._source[0])
            self._source = None
        host, port = peer_endpoint(read.endpoint, read.agent_name)
        load_agent_metadata(self._manager, {read.agent_name: read.agent_metadata})
        self._manager.send_local_metadata(host, port)
        self._source = source

    def close(self) -> None:
        if self._registered is not None:
            self._manager.shutdown()
            self._registered = None
            self._source = None
            self._header = None


class BufferedTrainerNixlUpdateMethod(UpdateMethod):
    """Resolve the trainer during prepare and pull into live weights while paused."""

    def __init__(
        self,
        *,
        reader_id,
        device_id,
        accelerator_backend,
        worker_id,
        tensors,
        timeout,
        is_optional=None,
    ):
        self._is_optional = is_optional
        self._reader_id = reader_id
        self._tensors = tensors
        self._timeout = timeout
        self._poisoned = False
        self._destination = RegisteredDestination(
            worker_id, device_id, accelerator_backend, tensors()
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
    ) -> BufferedRead:
        manifests = []
        for worker in source.snapshot.shards:
            manifest = decode_stable_manifest(worker.metadata)
            if not isinstance(manifest, SlotManifest):
                raise ValueError("expected a buffered slot manifest")  # noqa: TRY004 - malformed wire data.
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
        return BufferedRead(
            version_id,
            manifest.metadata_endpoint,
            manifest.agent_name,
            manifest.agent_metadata,
            slots,
        )

    @contextmanager
    def installation_context(self, prepared):
        if self._poisoned:
            raise RuntimeError("failed trainer pull requires restarting the generator")
        read = prepared.staged
        tensors = self._tensors()
        session = self._destination.session(read, tensors, self._timeout)
        try:
            session.pull_into(tensors, self._is_optional)
        except BaseException:
            # Even a failed open may have reserved a slot for this session.
            self._poisoned = True
            raise
        yield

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
        self._destination.close()
