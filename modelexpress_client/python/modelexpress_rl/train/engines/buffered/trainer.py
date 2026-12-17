# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-independent trainer runtime for streaming through pinned host slots."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import grpc
import torch

from ....refit.buffered_pull import (
    BUFFERED_HEADER_BYTES,
    BUFFERED_HEADER_PREFIX,
    buffered_reader_id,
    buffered_slot_name,
)
from ....version import TrainerTensorsMetadata, WeightVersionRef
from ...context import BufferedTensorSource
from ...runtime import TrainerRuntime
from .publisher import BufferedPublication

if TYPE_CHECKING:
    from ...methods import FullTensorNixlPublicationMethod
    from ...resources import _TrainerResources


class _BufferedTrainer(TrainerRuntime):
    """Bind a framework's source once and serve one weight version at a time.

    The source owns the slots and packs tensors on demand. BufferedSlotAdapter
    registers those slots and their headers. Each BufferedPublication controls
    when the producer can overwrite a slot and when the version can be released.
    """

    def __init__(
        self,
        *,
        resources: _TrainerResources,
        full_tensor_factory: Callable[[], FullTensorNixlPublicationMethod],
        timeout: float,
    ) -> None:
        super().__init__(
            method=None, resources=resources, full_tensor_factory=full_tensor_factory
        )
        self._manager = resources.manager
        self._timeout = timeout
        self._source: BufferedTensorSource | None = None
        self._slots: tuple[torch.Tensor, ...] = ()
        self._readers: frozenset[str] = frozenset()
        self._headers: dict[int, torch.Tensor] = {}
        self._publication: BufferedPublication | None = None
        self._publish_uncertain = False

    def bind_tensors(self, tensors: BufferedTensorSource) -> TrainerTensorsMetadata:
        """Register the source's slots and one reusable metadata header per slot."""
        if self._publication is not None:
            raise RuntimeError("release the active buffered version before rebinding")
        source = tensors
        slots = tuple(source.buffers)
        readers = frozenset(buffered_reader_id(*reader) for reader in source.readers)
        if not slots or not readers:
            raise ValueError("at least one buffer and reader are required")
        headers = self._headers
        if len(headers) != len(slots):
            headers = {i: _allocate_header() for i in range(len(slots))}
        buffers = {
            buffered_slot_name(reader, index): slot
            for index, slot in enumerate(slots)
            for reader in readers
        }
        buffers.update(
            (f"{BUFFERED_HEADER_PREFIX}{index}", header)
            for index, header in headers.items()
        )
        binding = self._bind(buffers)
        self._source = source
        self._slots = slots
        self._readers = readers
        self._headers = headers
        return binding

    def publish_bound(self, *, version: WeightVersionRef) -> None:
        """Subscribe before advertising so readers never see an unprepared source."""
        if self._source is None:
            raise RuntimeError("bind_tensors() must be called before publication")
        if self._publication is not None:
            raise RuntimeError("a buffered trainer version is already active")
        publication = BufferedPublication(
            version_id=version.version_id,
            slots=len(self._slots),
            readers=self._readers,
            headers=self._headers,
        )

        self._publish_uncertain = False
        try:
            self._stage_and_publish(
                version=version, before_advertise=lambda: self._subscribe(publication)
            )
        except grpc.RpcError as error:
            if self._publication is not publication:
                raise
            if error.code() in (
                grpc.StatusCode.INVALID_ARGUMENT,
                grpc.StatusCode.NOT_FOUND,
                grpc.StatusCode.FAILED_PRECONDITION,
                grpc.StatusCode.PERMISSION_DENIED,
                grpc.StatusCode.UNAUTHENTICATED,
            ):
                self._discard_unopened(version)
            else:
                self._publish_uncertain = True
            raise
        finally:
            # An ambiguous RPC outcome can still grant readers access.
            if self._publication is publication and not publication._cancelled:
                publication.start(self._manager, timeout=self._timeout)

    def _subscribe(self, publication: BufferedPublication) -> None:
        assert self._source is not None

        def on_bucket(readers, pack, *, checksum=False):
            if self._publication is not publication:
                raise RuntimeError("no active publication for this callback")
            publication._pack_bucket(
                frozenset(buffered_reader_id(*reader) for reader in readers),
                pack,
                self._slots,
                self._manager.agent_name,
                checksum=checksum,
                timeout=self._timeout,
            )

        self._publication = publication
        try:
            self._source.subscribe(on_bucket=on_bucket, on_finish=publication.finish)
        except BaseException:
            self._publication = None
            raise

    def _discard_unopened(self, version: WeightVersionRef) -> bool:
        assert self._publication is not None
        if not self._publication.cancel_if_unopened(timeout=self._timeout):
            return False
        self._full_tensor().discard_local_version(version)
        self._publication = None
        return True

    def release(self, *, version: WeightVersionRef) -> None:
        if self._publication is None:
            return
        if self._publication.version_id != version.version_id:
            raise ValueError("buffered trainer version is not active")
        # A timed-out cancellation already fenced readers. Retry the pack wait
        # before discarding the local version and allowing slot reuse.
        if self._publication._cancelled or (
            self._publish_uncertain and not self._full_tensor().has_remote_shard(version)
        ):
            if self._discard_unopened(version):
                return
        self._publication.wait_drained(timeout=self._timeout)
        super().release(version=version)
        self._publication = None

    def validate_close(self) -> None:
        if self._publication is not None:
            self._publication.wait_drained(timeout=0)

    def close(self) -> None:
        super().close()
        self._publication = None
        self._source = None
        self._slots = ()
        self._headers.clear()


def _allocate_header() -> torch.Tensor:
    return torch.empty(BUFFERED_HEADER_BYTES, dtype=torch.uint8, pin_memory=True)
