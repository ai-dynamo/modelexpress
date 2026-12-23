# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract FSDP/DTensor local shards and describe them as MX reshard sources.

Extracts the rank-local shards from an FSDP ``state_dict`` and emits MX's
engine-neutral manifest (``PublishedTensor`` / ``PublishedShard`` +
``wrap_rendezvous_blob``). HF-name conversion is deliberately NOT done here: the
receiver maps these native trainer-format sources into the HF/vLLM param layout
(see the ``convert_native_to_hf=`` field on ``VllmGeneratorContext``).

Extraction rules (per state_dict tensor, every dtype):
- unsharded (not a DTensor): every rank holds + publishes the full tensor;
  the identical copies across ranks are deduped by box upstream of the
  transfer planner (merge_shard_tables)
- replicated DTensor: same as unsharded
- sharded DTensor: this rank serves its per-dim local box (general: FSDP dim 0,
  tensor-parallel dim 1, or 2-D meshes) via compute_local_shape_and_global_offset
- floating-point tensors are served in the selected per-tensor wire dtype, cast
  into the staging arena for COPY_TO_HOST or COPY_TO_DEVICE only when the source
  differs; other dtypes (integer lookup tables such as a hash-routing map) are
  served unchanged, so a full refit can write every engine parameter
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor, DeviceMesh, Placement
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE, NIXL_VRAM_MEM_TYPE
from modelexpress_rl.refit.reshard.rendezvous import (
    PublishedShard,
    PublishedTensor,
    wrap_rendezvous_blob,
)
from modelexpress_rl.train.adapter import NixlMetadataProvider


# Default transfer dtype; FSDPTrainerContext can override it per tensor.
WIRE_DTYPE = torch.bfloat16


@dataclass
class LocalTensorShard:
    """One rank-local source shard extracted from the FSDP state_dict.

    ``source_tensor`` is the live (or detached) rank-local view. ``shard_offset``
    is the per-dim offset of this shard's box inside the global tensor (all-zero
    for unsharded/replicated). ``staging_tensor`` is set for either COPY mode
    and uses the selected transfer dtype. Copying converts only when the source
    dtype differs.
    """

    name: str
    global_shape: tuple[int, ...]
    shard_offset: tuple[int, ...]
    local_shape: tuple[int, ...]
    source_tensor: torch.Tensor
    staging_tensor: torch.Tensor | None = None

    @property
    def served_tensor(self) -> torch.Tensor:
        """The tensor NIXL actually registers/serves (staging if copied, else source)."""
        return (
            self.staging_tensor
            if self.staging_tensor is not None
            else self.source_tensor
        )


_ShardGeometryCache = dict[
    tuple[torch.Size, DeviceMesh, tuple[Placement, ...]],
    tuple[tuple[int, ...], tuple[int, ...]],
]


def capture_local_shards(
    state_dict: dict[str, torch.Tensor],
) -> list[LocalTensorShard]:
    """Extract each rank's local source shards from an FSDP state_dict.

    Every rank publishes what it holds, including the tensors it holds in full
    (unsharded and replicated). Those redundant full copies are identical
    across ranks; deduping them to one shard per box is handled upstream of
    the transfer planner (merge_shard_tables), not here.
    """
    return _capture_local_shards(state_dict, {})


def _capture_local_shards(
    state_dict: dict[str, torch.Tensor], geometry: _ShardGeometryCache
) -> list[LocalTensorShard]:
    shards: list[LocalTensorShard] = []
    for name, value in state_dict.items():
        full_shape = tuple(value.shape)
        zero_offset = tuple(0 for _ in full_shape)

        # TODO(dedup-staging): for the full-copy tensors below (unsharded +
        # replicated), under either COPY mode every rank stages a redundant copy;
        # consider staging + publishing from rank 0 only in that mode.

        # Unsharded (not a DTensor): this rank holds the full tensor; publish it.
        if not isinstance(value, DTensor):
            shards.append(
                LocalTensorShard(
                    name=name,
                    global_shape=full_shape,
                    shard_offset=zero_offset,
                    local_shape=full_shape,
                    source_tensor=value.detach(),
                )
            )
            continue

        placements = value.placements
        # PyTorch may materialize every row index for strided placements.
        key = (value.shape, value.device_mesh, placements)
        if key not in geometry:
            geometry[key] = compute_local_shape_and_global_offset(*key)
        local_shape, global_offset = geometry[key]
        local = value.to_local().detach()
        if tuple(local.shape) != tuple(local_shape):
            local = local[tuple(slice(size) for size in local_shape)]

        # Replicated DTensor: this rank holds the full tensor; publish it.
        if all(placement.is_replicate() for placement in placements):
            shards.append(
                LocalTensorShard(
                    name=name,
                    global_shape=full_shape,
                    shard_offset=zero_offset,
                    local_shape=tuple(local_shape),
                    source_tensor=local,
                )
            )
            continue

        # Sharded DTensor: this rank's per-dim box (general — FSDP dim 0, TP dim 1,
        # or 2-D meshes). compute_local_shape_and_global_offset gives the full
        # per-dim offset directly, including uneven splits.
        if local.numel():
            shards.append(
                LocalTensorShard(
                    name=name,
                    global_shape=full_shape,
                    shard_offset=tuple(int(off) for off in global_offset),
                    local_shape=tuple(local_shape),
                    source_tensor=local,
                )
            )
    return shards


def build_fsdp_reshard_manifest(
    *,
    manager: NixlMetadataProvider,
    shards: list[LocalTensorShard],
    metadata_endpoint: str,
    metrics: dict[str, int | float] | None = None,
) -> bytes:
    """Describe already-registered FSDP source shards as an MX manifest blob.

    Assumes ``shards`` have their ``served_tensor`` registered with ``manager``
    (addr resolved via ``data_ptr``). Groups shards by name into one
    ``PublishedTensor`` each (one shard per rank; fan-in of multiple ranks'
    shards happens on the receive/plan side via the side table).
    """
    if not metadata_endpoint or ":" not in metadata_endpoint:
        raise ValueError("metadata_endpoint must be an explicit host:port")
    agent_name = str(manager.agent_name)
    if not shards:
        raise ValueError("no local shards to publish")

    generation_started = time.perf_counter()
    by_name: dict[str, PublishedTensor] = {}
    for shard in shards:
        served = shard.served_tensor
        if not served.is_contiguous():
            raise ValueError(f"{shard.name}: served tensor must be contiguous for RDMA")
        addr = served.data_ptr()
        if addr <= 0:
            raise ValueError(f"{shard.name}: shard has invalid address")
        published_shard = PublishedShard(
            agent_name=agent_name,
            device_id=int(served.device.index or 0),
            addr=addr,
            shard_offset=tuple(shard.shard_offset),
            shape=tuple(shard.local_shape),
            memory_type=(
                NIXL_DRAM_MEM_TYPE
                if served.device.type == "cpu"
                else NIXL_VRAM_MEM_TYPE
            ),
        )
        tensor = by_name.get(shard.name)
        if tensor is None:
            by_name[shard.name] = PublishedTensor(
                name=shard.name,
                dtype=str(served.dtype),
                elsize=served.element_size(),
                full_shape=tuple(shard.global_shape),
                shards=[published_shard],
            )
        else:
            tensor.shards.append(published_shard)

    published = list(by_name.values())
    generation_s = time.perf_counter() - generation_started
    serialization_started = time.perf_counter()
    blob = wrap_rendezvous_blob(
        manager.nixl_metadata,
        agent_name,
        metadata_endpoint,
        published,
    )
    serialization_s = time.perf_counter() - serialization_started
    if metrics is not None:
        metrics.update(
            {
                "manifest_generation_s": generation_s,
                "manifest_serialization_s": serialization_s,
                "manifest_bytes": len(blob),
                "manifest_tensor_count": len(published),
            }
        )
    return blob


__all__ = [
    "WIRE_DTYPE",
    "LocalTensorShard",
    "build_fsdp_reshard_manifest",
    "capture_local_shards",
]
