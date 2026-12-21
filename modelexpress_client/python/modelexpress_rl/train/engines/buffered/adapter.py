# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish pre-exported tensors from caller-owned pinned host buffers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ....refit.buffered.layout import registration_layout
from ....refit.buffered.protocol import (
    BUFFERED_HEADER_PREFIX,
    PublishedSlot,
    SlotManifest,
    buffered_slot_name,
)
from ...adapter import (
    CompletionFence,
    StagedWeightVersionShardData,
    TrainerEngineAdapter,
    TrainerShardMetadata,
    TrainerStagingMode,
    WeightPayloadFormat,
)
from ...context import BufferedTensorSource
from ...manifest import bound_tensor_manifest

if TYPE_CHECKING:
    from modelexpress.nixl_transfer import NixlTransferManager


@dataclass(frozen=True)
class SlotBinding:
    """One physical buffer and header per slot, shared by all routed readers."""

    source: BufferedTensorSource
    buffers: tuple[torch.Tensor, ...]
    headers: dict[int, torch.Tensor]
    readers: frozenset[str]

    def regions(self) -> dict[str, torch.Tensor]:
        return {
            **{f"slot/{i}": buf for i, buf in enumerate(self.buffers)},
            **{f"{BUFFERED_HEADER_PREFIX}{i}": h for i, h in self.headers.items()},
        }

    def published_slots(self) -> list[PublishedSlot]:
        return [
            PublishedSlot(
                reader, i, buf.data_ptr(), buf.nbytes, self.headers[i].data_ptr()
            )
            for reader in sorted(self.readers)
            for i, buf in enumerate(self.buffers)
        ]

    def manifest(self) -> bytes:
        # Preserve reader-specific names in the logical mesh identity only.
        coverage = [
            _coverage(buffered_slot_name(reader, i), buf)
            for reader in self.readers
            for i, buf in enumerate(self.buffers)
        ]
        coverage.extend(
            _coverage(f"{BUFFERED_HEADER_PREFIX}{i}", h)
            for i, h in self.headers.items()
        )
        return bound_tensor_manifest(coverage)


def _coverage(name: str, tensor: torch.Tensor) -> dict:
    shape = tuple(tensor.shape)
    return {
        "name": name,
        "dtype": str(tensor.dtype),
        "elsize": tensor.element_size(),
        "full_shape": shape,
        "shards": [{"shard_offset": (0,) * tensor.ndim, "shape": shape}],
    }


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
        self._registered: dict[str, torch.Tensor] = {}
        self._layout: dict | None = None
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

    def bind_tensors(self, tensors: SlotBinding) -> str:
        regions = tensors.regions()
        for name, tensor in regions.items():
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.is_quantized
                or tensor.layout != torch.strided
                or not tensor.numel()
            ):
                raise ValueError(f"{name}: expected a non-empty unquantized buffer")
            if tensor.device.type != "cpu" or not tensor.is_pinned():
                raise ValueError(f"{name}: expected a pinned CPU buffer")
            if not tensor.is_contiguous():
                raise ValueError(f"{name}: expected a contiguous CPU buffer")

        slots = tensors.published_slots()
        SlotManifest.validate_slots(slots)
        layout = registration_layout(regions)
        if self._metadata is None or layout != self._layout:
            views = _registration_views(regions)
            self._metadata = None
            if self._registered:
                self._manager.deregister_tensors(tuple(self._registered))
                self._registered = {}
            self._manager.register_additional_tensors(views)
            self._registered = views
            self._layout = layout

        self._metadata = TrainerShardMetadata(
            data=SlotManifest(
                self._manager.nixl_metadata,
                self._manager.agent_name,
                self._endpoint,
                slots,
            ).encode(),
            tensor_count=len(regions),
            total_bytes=sum(t.nbytes for t in regions.values()),
            transport="NIXL",
        )
        self._bound_manifest = tensors.manifest()
        return self.logical_shard_id

    def stage_shard(
        self,
        *,
        tensors: SlotBinding,
        staging_mode: TrainerStagingMode,
        payload_format: WeightPayloadFormat,
    ) -> StagedWeightVersionShardData:
        if self._metadata is None:
            raise RuntimeError("bind_tensors() must succeed before publication")
        if registration_layout(tensors.regions()) != self._layout:
            raise ValueError("registered buffer changed after binding")
        return StagedWeightVersionShardData(
            metadata=self._metadata,
            publish_ready=CompletionFence(lambda: None),
            buffer_owner=self._registered,
        )


def _registration_views(regions: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Merge adjacent slots in the same allocation after overlap validation."""
    views = {}
    previous = None
    for name, tensor in sorted(regions.items(), key=lambda item: item[1].data_ptr()):
        raw = tensor.detach().reshape(-1).view(torch.uint8)
        if previous is not None:
            left = views[previous]
            if (
                left.data_ptr() + left.nbytes == raw.data_ptr()
                and left.untyped_storage().data_ptr()
                == raw.untyped_storage().data_ptr()
            ):
                views[previous] = left.as_strided((left.nbytes + raw.nbytes,), (1,))
                continue
        views[name] = raw
        previous = name
    return views
