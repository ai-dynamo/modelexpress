# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-independent trainer runtime for streaming through pinned host slots."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import grpc
import torch

from .... import envs
from ....refit.buffered.codec import encode_bucket
from ....refit.buffered.protocol import (
    BUFFERED_HEADER_BYTES,
    buffered_reader_id,
)
from ....version import TrainerTensorsMetadata, WeightVersionRef
from ...context import BufferedTensorSource
from ...runtime import TrainerRuntime
from .adapter import SlotBinding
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
        self._bound_tensors: SlotBinding | None = None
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
        previous = self._bound_tensors
        if previous is not None and len(previous.headers) == len(slots):
            headers = previous.headers
        else:
            headers = {i: _allocate_header() for i in range(len(slots))}
        return self._bind(SlotBinding(source, slots, headers, readers))

    def publish_bound(self, *, version: WeightVersionRef) -> None:
        """Subscribe before advertising so readers never see an unprepared source."""
        binding = self._bound_tensors
        if binding is None:
            raise RuntimeError("bind_tensors() must be called before publication")
        if self._publication is not None:
            raise RuntimeError("a buffered trainer version is already active")
        publication = BufferedPublication(
            version_id=version.version_id,
            slots=len(binding.buffers),
            readers=binding.readers,
            headers=binding.headers,
        )

        self._publish_uncertain = False
        try:
            self._stage_and_publish(
                version=version,
                before_advertise=lambda: self._subscribe(publication, binding),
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
            if self._publication is publication and not publication.cancelled:
                publication.start(self._manager, timeout=self._timeout)

    def _subscribe(
        self, publication: BufferedPublication, binding: SlotBinding
    ) -> None:
        def on_bucket(readers, pack, *, checksum=False):
            current = self._bound_tensors
            if self._publication is not publication or current is None:
                raise RuntimeError("no active publication for this callback")
            targets = frozenset(buffered_reader_id(*reader) for reader in readers)
            with publication.acquire_slot(targets, timeout=self._timeout) as slot:
                buffer = current.buffers[slot]
                header = encode_bucket(
                    pack(buffer),
                    buffer,
                    self._manager.agent_name,
                    checksum=checksum or envs.MX_RESHARD_PUBLISH_DIGEST,
                )
                publication.publish(slot, header, readers=targets)

        self._publication = publication
        try:
            binding.source.subscribe(on_bucket=on_bucket, on_finish=publication.finish)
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
        should_cancel = self._publication.cancelled or (
            self._publish_uncertain
            and not self._full_tensor().has_remote_shard(version)
        )
        if should_cancel and self._discard_unopened(version):
            return
        self._publication.wait_drained(timeout=self._timeout)
        super().release(version=version)
        self._publication = None

    def validate_close(self) -> None:
        if self._publication is not None:
            self._publication.wait_drained(timeout=0)


def _allocate_header() -> torch.Tensor:
    return torch.empty(BUFFERED_HEADER_BYTES, dtype=torch.uint8, pin_memory=True)
