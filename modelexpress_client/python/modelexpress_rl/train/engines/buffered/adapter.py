# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish pre-exported tensors from caller-owned pinned host buffers."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from ....refit.buffered_pull import (
    BUFFERED_HEADER_PREFIX,
    PublishedSlot,
    SlotManifest,
    buffered_slot_owner,
)
from ...adapter import (
    CompletionFence,
    StagedWeightVersionShardData,
    TrainerEngineAdapter,
    TrainerShardMetadata,
    TrainerStagingMode,
    WeightPayloadFormat,
)
from ...manifest import bound_tensor_manifest

if TYPE_CHECKING:
    from modelexpress.nixl_transfer import NixlTransferManager


class BufferedSlotAdapter(TrainerEngineAdapter):
    """Bind stable host buffers once and reuse the same NIXL registrations."""

    def __init__(
        self, *, manager: NixlTransferManager, nixl_metadata_endpoint: str
    ) -> None:
        if ":" not in nixl_metadata_endpoint:
            raise ValueError("metadata_endpoint must be an explicit host:port")
        self._manager = manager
        self._endpoint = nixl_metadata_endpoint
        self._bound_manifest: bytes | None = None
        self._registered: tuple[str, ...] = ()
        self._buffers: dict[str, torch.Tensor] = {}
        self._metadata: TrainerShardMetadata | None = None

    @property
    def supported_staging_modes(self) -> frozenset[TrainerStagingMode]:
        return frozenset({TrainerStagingMode.IN_PLACE})

    @property
    def supported_payload_formats(self) -> frozenset[WeightPayloadFormat]:
        return frozenset({WeightPayloadFormat.FULL_TENSOR})

    @property
    def logical_shard_id(self) -> str:
        return hashlib.sha256(self.bound_manifest).hexdigest()

    @property
    def bound_manifest(self) -> bytes:
        if self._bound_manifest is None:
            raise RuntimeError("bind_tensors() must be called first")
        return self._bound_manifest

    @staticmethod
    def _describe(tensors: Any) -> bytes:
        if not isinstance(tensors, Mapping) or not tensors:
            raise ValueError("supply a non-empty mapping of host buffers")
        coverage = []
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("buffer names must be non-empty strings")
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.is_quantized
                or tensor.layout != torch.strided
                or not tensor.numel()
            ):
                raise ValueError(f"{name}: expected a non-empty unquantized buffer")
            shape = tuple(tensor.shape)
            coverage.append(
                {
                    "name": name,
                    "dtype": str(tensor.dtype),
                    "elsize": tensor.element_size(),
                    "full_shape": shape,
                    "shards": [{"shard_offset": (0,) * len(shape), "shape": shape}],
                }
            )
        return bound_tensor_manifest(coverage)

    def bind_tensors(self, tensors: Any) -> str:
        manifest = self._describe(tensors)
        for name, tensor in tensors.items():
            if tensor.device.type != "cpu" or not tensor.is_pinned():
                raise ValueError(f"{name}: expected a pinned CPU buffer")
            if not tensor.is_contiguous():
                raise ValueError(f"{name}: expected a contiguous CPU buffer")
        if self._metadata is not None and manifest == self._bound_manifest and all(
            tensor.data_ptr() == self._buffers[name].data_ptr()
            for name, tensor in tensors.items()
        ):
            return self.logical_shard_id

        buffers = {name: tensors[name].detach() for name in sorted(tensors)}
        slots = self._describe_slots(buffers)
        SlotManifest.validate_slots(slots)
        regions = _coalesce_registration_views(buffers)
        # Only appended registrations can be released without closing the agent.
        if self._registered:
            self._metadata = None
            self._manager.deregister_tensors(self._registered)
            self._registered = ()
        metadata = self._manager.register_additional_tensors(regions)
        self._registered = tuple(regions)
        self._metadata = TrainerShardMetadata(
            data=SlotManifest(
                metadata, self._manager.agent_name, self._endpoint, slots
            ).encode(),
            tensor_count=len(buffers),
            total_bytes=sum(tensor.nbytes for tensor in buffers.values()),
            transport="NIXL",
        )
        self._buffers = buffers
        self._bound_manifest = manifest
        return self.logical_shard_id

    def stage_shard(
        self,
        *,
        tensors: Any,
        staging_mode: TrainerStagingMode,
        payload_format: WeightPayloadFormat,
    ) -> StagedWeightVersionShardData:
        if self._metadata is None:
            raise RuntimeError("bind_tensors() must succeed before publication")
        if self.bound_manifest != self._describe(tensors):
            raise ValueError("host buffer coverage changed after binding")
        for name, tensor in tensors.items():
            if (
                tensor.data_ptr() != self._buffers[name].data_ptr()
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name}: registered buffer changed")

        return StagedWeightVersionShardData(
            metadata=self._metadata,
            publish_ready=CompletionFence(lambda: None),
            buffer_owner=self._buffers,
        )

    @staticmethod
    def _describe_slots(buffers: dict[str, torch.Tensor]) -> list[PublishedSlot]:
        slots = []
        for name, buffer in buffers.items():
            if name.startswith(BUFFERED_HEADER_PREFIX):
                continue
            reader, slot_id = buffered_slot_owner(name)
            header = buffers[f"{BUFFERED_HEADER_PREFIX}{slot_id}"]
            slots.append(
                PublishedSlot(
                    reader_id=reader,
                    slot_id=slot_id,
                    addr=buffer.data_ptr(),
                    capacity_bytes=buffer.nbytes,
                    header_addr=header.data_ptr(),
                )
            )
        return slots


def _coalesce_registration_views(
    buffers: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Register touching or overlapping views of one host allocation together.

    Use byte offsets for views with different element sizes. The manifest
    keeps each original tensor's shape and dtype.
    """
    views_by_storage = defaultdict(list)
    for name, tensor in buffers.items():
        raw = tensor.as_strided((tensor.numel(),), (1,)).view(torch.uint8)
        views_by_storage[tensor.untyped_storage().data_ptr()].append((name, raw))

    regions = {}
    for views in views_by_storage.values():
        if len(views) == 1:
            name, view = views[0]
            regions[name] = view
            continue

        views.sort(key=lambda item: item[1].storage_offset())
        region_name, first_view = views[0]
        start = first_view.storage_offset()
        stop = start + first_view.numel()
        for name, view in views[1:]:
            offset = view.storage_offset()
            if offset > stop:
                # A gap ends the current region.
                regions[region_name] = first_view.as_strided(
                    (stop - start,), (1,), start
                )
                region_name, first_view, start = name, view, offset
            stop = max(stop, offset + view.numel())
        regions[region_name] = first_view.as_strided((stop - start,), (1,), start)
    return regions
