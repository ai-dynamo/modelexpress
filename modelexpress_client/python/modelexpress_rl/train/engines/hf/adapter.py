# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish pre-exported tensors from caller-owned pinned host buffers."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import torch

from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE
from modelexpress_rl import envs as mx_envs
from modelexpress_rl.refit.reshard.rendezvous import (
    PublishedShard,
    PublishedTensor,
    wrap_rendezvous_blob,
)
from modelexpress_rl.refit.reshard.verify import tensor_digest

from ...adapter import (
    CompletionFence,
    NixlMetadataProvider,
    StagedWeightVersionShardData,
    TrainerEngineAdapter,
    TrainerShardMetadata,
    TrainerStagingMode,
    WeightPayloadFormat,
)
from ...manifest import bound_tensor_manifest


class HostHfTensorAdapter(TrainerEngineAdapter):
    """Publish pre-exported Hugging Face weights for NIXL pulls.

    The caller supplies a mapping from HF parameter names to complete
    tensors in contiguous, pinned CPU buffers. A rank can own a subset of the
    model's tensor names. Each tensor it publishes covers its full HF shape.

    Binding records the names, shapes, and dtypes. The first in-place stage
    registers the caller's buffers as NIXL host memory and builds the transfer
    manifest. Later versions reuse those registrations and must keep the same
    tensor coverage and buffer addresses. Receivers use the manifest to plan
    reads for their own layout.

    The caller must finish writing the buffers before publishing a version
    and keep their contents stable until that version is released. Staging
    takes references to the buffers without copying their contents.
    """

    def __init__(
        self, *, manager: NixlMetadataProvider, nixl_metadata_endpoint: str
    ) -> None:
        if ":" not in nixl_metadata_endpoint:
            raise ValueError("metadata_endpoint must be an explicit host:port")
        self._manager = manager
        self._endpoint = nixl_metadata_endpoint
        self._bound_manifest: bytes | None = None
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
            raise ValueError("supply a non-empty mapping of complete HF tensors")
        coverage = []
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("HF tensor names must be non-empty strings")
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.is_quantized
                or tensor.layout != torch.strided
                or not tensor.numel()
            ):
                raise ValueError(f"{name}: expected a non-empty unquantized HF tensor")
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
        if self._bound_manifest is not None and self._bound_manifest != manifest:
            raise ValueError("HF tensor coverage changed after binding")
        self._bound_manifest = manifest
        return self.logical_shard_id

    def stage_shard(
        self,
        *,
        tensors: Any,
        staging_mode: TrainerStagingMode,
        payload_format: WeightPayloadFormat,
    ) -> StagedWeightVersionShardData:
        """Stage the buffers using the publication method's validated configuration."""
        if self.bound_manifest != self._describe(tensors):
            raise ValueError("HF tensor coverage changed after binding")

        for name, tensor in tensors.items():
            if tensor.device.type != "cpu" or not tensor.is_pinned():
                raise ValueError(f"{name}: expected a pinned CPU buffer")
            if not tensor.is_contiguous():
                raise ValueError(f"{name}: expected a contiguous CPU buffer")
            if self._metadata is not None and (
                tensor.data_ptr() != self._buffers[name].data_ptr()
            ):
                raise ValueError(f"{name}: registered buffer address changed")

        metadata = self._metadata
        if metadata is None:
            metadata = self._register(tensors)

        return StagedWeightVersionShardData(
            metadata=metadata,
            publish_ready=CompletionFence(lambda: None),
            buffer_owner=self._buffers,
            checksums=(
                tuple(
                    (name, 0, tensor_digest(buffer))
                    for name, buffer in self._buffers.items()
                )
                if mx_envs.MX_RESHARD_PUBLISH_DIGEST
                else ()
            ),
        )

    def _register(
        self, tensors: Mapping[str, torch.Tensor]
    ) -> TrainerShardMetadata:
        buffers = {name: tensors[name].detach() for name in sorted(tensors)}
        self._manager.register_tensors(_coalesce_registration_views(buffers))
        agent_name = self._manager.agent_name
        published = []
        for name, tensor in buffers.items():
            shape = tuple(tensor.shape)
            published.append(
                PublishedTensor(
                    name=name,
                    dtype=str(tensor.dtype),
                    elsize=tensor.element_size(),
                    full_shape=shape,
                    shards=[
                        PublishedShard(
                            agent_name=agent_name,
                            device_id=0,
                            addr=tensor.data_ptr(),
                            shard_offset=(0,) * len(shape),
                            shape=shape,
                            memory_type=NIXL_DRAM_MEM_TYPE,
                        )
                    ],
                )
            )
        metadata = TrainerShardMetadata(
            data=wrap_rendezvous_blob(
                self._manager.nixl_metadata, agent_name, self._endpoint, published
            ),
            tensor_count=len(buffers),
            total_bytes=sum(tensor.nbytes for tensor in buffers.values()),
            transport="NIXL",
        )
        self._buffers = buffers
        self._metadata = metadata
        return metadata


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
                regions[region_name] = first_view.as_strided((stop - start,), (1,), start)
                region_name, first_view, start = name, view, offset
            stop = max(stop, offset + view.numel())
        regions[region_name] = first_view.as_strided((stop - start,), (1,), start)
    return regions
