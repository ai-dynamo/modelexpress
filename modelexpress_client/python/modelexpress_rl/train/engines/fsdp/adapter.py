# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FSDP/DTensor implementation of the trainer-engine adapter contract.

Setup is one-time; the current local views are re-read from the state_dict
the client passes each stage, so a trainer that re-materializes its state_dict
(CPU offload, gathered state dict) still publishes the latest weights:

- IN_PLACE (recommended for synchronous updates): registers DTensor local storage
  directly (contiguous, so RDMA-registerable) and serves it with no copy. Its
  premise is stable storage: the registered address must not change, so each
  stage rejects address changes and recommends COPY_TO_HOST instead.
  Sources must remain immutable until version retirement
  and already match the wire dtype; trainer-side conversion is incompatible.
- COPY_TO_HOST (recommended when IN_PLACE is unavailable): allocates persistent
  pinned CPU buffers in the wire dtype and registers them once. Each stage copies
  the current shards into those buffers; publish_ready fences accelerator copies.
- COPY_TO_DEVICE: retains an additional wire-format copy on the source device.
  This can reduce latency compared with host staging, but its VRAM cost makes it
  an explicit choice for exceptional cases such as small models.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.distributed as dist

from modelexpress.accelerators import accelerator_backend_for
from modelexpress_rl import envs as mx_envs
from modelexpress_rl.refit.reshard.alloc_scope import registered_buffer_alloc_scope
from modelexpress_rl.refit.timing import (
    add_refit_duration,
    add_refit_metadata,
    refit_span,
)
from modelexpress_rl.train.adapter import (
    CompletionFence,
    NixlMetadataProvider,
    StagedWeightVersionShardData,
    TrainerEngineAdapter,
    TrainerStagingMode,
    WeightPayloadFormat,
    TrainerShardMetadata,
)
from modelexpress_rl.train.manifest import bound_tensor_manifest
from modelexpress_rl.refit.reshard.verify import tensor_digest

from .publisher import (
    WIRE_DTYPE,
    LocalTensorShard,
    _ShardGeometryCache,
    _capture_local_shards,
    build_fsdp_reshard_manifest,
)


class FSDPTrainerAdapter(TrainerEngineAdapter):
    """Expose FSDP/DTensor state-dict shards through the trainer contract.

    ``initialize`` fixes the shard layout and registers the source buffers once;
    ``stage_shard`` re-reads the rank-local views each step and either snapshots
    them into the persistent arenas (COPY) or serves them in place (IN_PLACE).
    """

    def __init__(
        self,
        *,
        manager: NixlMetadataProvider,
        nixl_metadata_endpoint: str,
        wire_dtype_overrides: Mapping[str, torch.dtype] | None = None,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("FSDP distributed process group is not initialized")
        self._manager = manager
        self._wire_dtype_overrides = dict(wire_dtype_overrides or {})
        for name, dtype in self._wire_dtype_overrides.items():
            if not isinstance(name, str) or not name:
                raise ValueError("wire dtype overrides require non-empty tensor names")
            if dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"unsupported wire dtype {dtype!r} for {name!r}")
        self._nixl_metadata_endpoint = nixl_metadata_endpoint
        self._logical_shard_id: str | None = None
        self._bound_manifest: bytes | None = None
        self._initialized = False
        self._staging_mode: TrainerStagingMode | None = None
        self._shard_geometry: _ShardGeometryCache = {}
        # name -> (global_shape, shard_offset, local_shape) fixed at initialize().
        self._expected_layout: dict[
            str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
        ] = {}
        self._expected_source_dtypes: dict[str, torch.dtype] = {}
        self._arenas: dict[str, torch.Tensor] = {}  # COPY: name -> registered arena
        # name -> the address we registered (the arena for COPY, the live source
        # for IN_PLACE). The served buffer must keep sitting here.
        self._registered_addrs: dict[str, int] = {}
        self._metadata: TrainerShardMetadata | None = None

    @property
    def logical_shard_id(self) -> str:
        if self._logical_shard_id is None:
            raise RuntimeError("bind_tensors() must be called before logical_shard_id")
        return self._logical_shard_id

    def bind_tensors(self, tensors: Any) -> str:
        """Bind address-independent wire coverage without staging source bytes."""
        shards = self._capture(tensors)
        coverage = [
            {
                "name": shard.name,
                "dtype": str(self._wire_dtype(shard)),
                "elsize": self._wire_dtype(shard).itemsize,
                "full_shape": shard.global_shape,
                "shards": [{"shard_offset": shard.shard_offset, "shape": shard.local_shape}],
            }
            for shard in shards
        ]
        manifest = bound_tensor_manifest(coverage)
        logical_shard_id = hashlib.sha256(manifest).hexdigest()
        if self._logical_shard_id is not None and self._logical_shard_id != logical_shard_id:
            raise RuntimeError("FSDP tensor coverage changed after binding")
        self._logical_shard_id = logical_shard_id
        self._bound_manifest = manifest
        return logical_shard_id

    @property
    def bound_manifest(self) -> bytes:
        if self._bound_manifest is None:
            raise RuntimeError("bind_tensors() must be called before bound_manifest")
        return self._bound_manifest

    @property
    def supported_staging_modes(self) -> frozenset[TrainerStagingMode]:
        return frozenset(
            {
                TrainerStagingMode.IN_PLACE,
                TrainerStagingMode.COPY_TO_HOST,
                TrainerStagingMode.COPY_TO_DEVICE,
            }
        )

    @property
    def supported_payload_formats(self) -> frozenset[WeightPayloadFormat]:
        # Sharding lives in the manifest; the payload is the (sharded) full tensor.
        return frozenset({WeightPayloadFormat.FULL_TENSOR})

    def initialize(
        self, *, shards: list[LocalTensorShard], staging_mode: TrainerStagingMode
    ) -> None:
        """Fix the shard layout and register the source buffers (idempotent)."""
        if self._initialized:
            return
        if staging_mode not in self.supported_staging_modes:
            raise NotImplementedError(
                f"FSDPTrainerAdapter does not support {staging_mode.value} staging"
            )
        names = frozenset(s.name for s in shards)
        if len(names) != len(shards):
            raise ValueError("FSDP shard names are not unique within this rank")
        self._expected_layout = {
            s.name: (s.global_shape, s.shard_offset, s.local_shape) for s in shards
        }
        self._expected_source_dtypes = {s.name: s.source_tensor.dtype for s in shards}

        if staging_mode is TrainerStagingMode.IN_PLACE:
            self._register_sources_in_place(shards)
        else:
            self._allocate_and_register_arenas(shards, staging_mode)

        self._staging_mode = staging_mode
        self._initialized = True

    def _allocate_and_register_arenas(
        self, shards: list[LocalTensorShard], staging_mode: TrainerStagingMode
    ) -> None:
        """Allocate one persistent arena per shard in its selected wire dtype.

        Each arena is allocated in the registered-buffer scope of its own device,
        selected by that device's backend, rather than by whichever device the
        process happens to have current.
        """
        host = staging_mode is TrainerStagingMode.COPY_TO_HOST
        if host and not torch.accelerator.is_available():
            # Arenas are allocated pinned so the non_blocking snapshot copy is an
            # asynchronous DMA the completion fence tracks; RDMA registration
            # pins the pages regardless. torch pins host memory through the
            # active accelerator, and a trainer without one has no device shards
            # to stage from.
            raise RuntimeError(
                "COPY_TO_HOST staging requires an accelerator for pinned memory"
            )
        arenas = {}
        for s in shards:
            device = "cpu" if host else s.source_tensor.device
            with self._registered_alloc_scope(device):
                arenas[s.name] = torch.empty(
                    s.local_shape,
                    dtype=self._wire_dtype(s),
                    device=device,
                    pin_memory=host,
                )
        self._arenas = arenas
        self._manager.register_tensors(
            {
                self._register_key(i, s.name): self._arenas[s.name]
                for i, s in enumerate(shards)
            }
        )
        self._registered_addrs = {
            name: arena.data_ptr() for name, arena in self._arenas.items()
        }

    @staticmethod
    def _registered_alloc_scope(
        device: torch.device | str,
    ) -> contextlib.AbstractContextManager[None]:
        """Return the allocation scope a registered arena on ``device`` needs."""
        device = torch.device(device)
        if device.type == "cpu":
            return contextlib.nullcontext()
        return registered_buffer_alloc_scope(
            accelerator_backend_for(device), device=device
        )

    def _register_sources_in_place(self, shards: list[LocalTensorShard]) -> None:
        """Register the live local storage as the served buffer (no copy)."""
        for shard in shards:
            self._require_in_place_servable(shard)
        self._manager.register_tensors(
            {
                self._register_key(i, s.name): s.source_tensor
                for i, s in enumerate(shards)
            }
        )
        self._registered_addrs = {s.name: s.source_tensor.data_ptr() for s in shards}

    def stage_shard(
        self,
        *,
        tensors: Any,
        staging_mode: TrainerStagingMode,
        payload_format: WeightPayloadFormat,
    ) -> StagedWeightVersionShardData:
        """Capture one immutable, rank-local FSDP version shard."""
        if staging_mode not in self.supported_staging_modes:
            raise NotImplementedError(
                f"FSDPTrainerAdapter does not support {staging_mode.value} staging"
            )
        if payload_format not in self.supported_payload_formats:
            raise NotImplementedError(
                f"FSDPTrainerAdapter does not support {payload_format.value} payloads"
            )

        # Re-read the rank-local views from THIS step's state_dict so a
        # re-materialized source still publishes the latest weights; these same
        # shards seed the one-time setup on the first stage (single capture).
        with refit_span(
            "source_preparation",
            metadata={"shard_captures": 1},
            accumulate_metadata=True,
            duration_key="shard_capture_s",
        ):
            shards = self._capture(tensors)
        # Charged only on the first stage. Later calls are a no-op, and a stage
        # reporting near-zero registration would read as though registering
        # were free rather than already done.
        registration = (
            contextlib.nullcontext()
            if self._initialized
            else refit_span(
                "setup_registration",
                metadata={"trainer_registrations": 1},
                accumulate_metadata=True,
                duration_key="trainer_registration_s",
            )
        )
        with registration:
            self.initialize(shards=shards, staging_mode=staging_mode)
        if staging_mode is not self._staging_mode:
            raise ValueError(
                f"FSDPTrainerAdapter initialized for {self._staging_mode.value} "
                f"staging; cannot stage {staging_mode.value}"
            )
        with refit_span(
            "source_preparation",
            metadata={"layout_validations": 1},
            accumulate_metadata=True,
            duration_key="layout_validation_s",
        ):
            self._require_same_layout(shards)

        if staging_mode is not TrainerStagingMode.IN_PLACE:
            with refit_span(
                "source_preparation",
                metadata={"staging_copy_enqueues": 1},
                accumulate_metadata=True,
                duration_key="staging_copy_enqueue_s",
            ):
                publish_ready = self._snapshot_into_arenas(shards)
        else:  # IN_PLACE serves live storage; nothing to copy.
            self._require_sources_pinned(shards)
            publish_ready = CompletionFence(lambda: None)

        if mx_envs.MX_RESHARD_PUBLISH_DIGEST:
            # Host digests must not read buffers before asynchronous copies finish.
            publish_ready.wait()
        return self._staged(shards, publish_ready)

    def _snapshot_into_arenas(self, shards: list[LocalTensorShard]) -> CompletionFence:
        """Copy each rank-local source into its persistent registered arena.

        ``copy_`` casts to the selected wire dtype when the source dtype differs. The arena is
        the served buffer, so point each shard at it.

        The fence covers every accelerator device an arena or source sits on, and
        records on that device's own current stream through its own device
        module. A cross-device copy can be enqueued on either side, while the
        process current device belongs to whichever library set it last, so
        fencing the process default can complete while the copy is still in
        flight.
        """
        devices = set()
        for shard in shards:
            arena = self._arenas[shard.name]
            arena.copy_(shard.source_tensor, non_blocking=True)
            shard.staging_tensor = arena
            devices.update(
                t.device for t in (arena, shard.source_tensor) if t.device.type != "cpu"
            )
        return self._device_fence(devices)

    @staticmethod
    def _device_fence(devices: Iterable[torch.device]) -> CompletionFence:
        """Record one event per accelerator device on its current stream."""
        events = []
        for device in sorted(set(devices), key=str):
            device_module = torch.get_device_module(device)
            done = device_module.Event()
            done.record(device_module.current_stream(device))
            events.append(done)

        def wait() -> None:
            for event in events:
                event.synchronize()

        return CompletionFence(wait)

    def _require_sources_pinned(self, shards: list[LocalTensorShard]) -> None:
        """Fail unless every source still sits where it was registered.

        IN_PLACE publishes the registered address, so a moved source would
        advertise stale (freed or reused) memory. Recommend COPY_TO_HOST.
        """
        for shard in shards:
            self._require_in_place_servable(shard)
            if shard.source_tensor.data_ptr() != self._registered_addrs[shard.name]:
                raise NotImplementedError(
                    f"{shard.name}: source storage moved since registration; "
                    "IN_PLACE requires stable storage; use COPY_TO_HOST"
                )

    def _capture(self, tensors: Any) -> list[LocalTensorShard]:
        if not isinstance(tensors, dict):
            raise TypeError("tensors must be an FSDP state_dict (dict[str, Tensor])")
        unknown = self._wire_dtype_overrides.keys() - tensors.keys()
        if unknown:
            raise ValueError(
                f"wire dtype override names absent from state_dict: {sorted(unknown)}"
            )
        for name in self._wire_dtype_overrides:
            if not tensors[name].is_floating_point():
                raise ValueError(
                    f"wire dtype override requires a floating state_dict tensor: {name}"
                )
        shards = _capture_local_shards(tensors, self._shard_geometry)
        if not shards:
            raise ValueError("no local FSDP shards to publish")
        return shards

    def _require_same_layout(self, shards: list[LocalTensorShard]) -> None:
        expected_names = frozenset(self._expected_layout)
        names = frozenset(s.name for s in shards)
        if names != expected_names:
            missing = sorted(expected_names - names)
            extra = sorted(names - expected_names)
            raise ValueError(
                "FSDP tensor set changed since initialize "
                f"(missing={missing[:5]} extra={extra[:5]})"
            )
        for shard in shards:
            if shard.source_tensor.dtype != self._expected_source_dtypes[shard.name]:
                raise ValueError(f"{shard.name}: source dtype changed since initialize")
            layout = (shard.global_shape, shard.shard_offset, shard.local_shape)
            if layout != self._expected_layout[shard.name]:
                raise ValueError(
                    f"{shard.name}: shard geometry changed since initialize "
                    f"(was {self._expected_layout[shard.name]}, now {layout}); "
                    "a trainer must keep a fixed shard layout across steps"
                )

    @staticmethod
    def _register_key(index: int, name: str) -> str:
        return f"__pub__{index}__{name}"

    def _wire_dtype(self, shard: LocalTensorShard) -> torch.dtype:
        # Only floating-point tensors change dtype on the wire; an integer table
        # travels as it is.
        if not shard.source_tensor.is_floating_point():
            return shard.source_tensor.dtype
        return self._wire_dtype_overrides.get(shard.name, WIRE_DTYPE)

    def _require_in_place_servable(self, shard: LocalTensorShard) -> None:
        dtype = self._wire_dtype(shard)
        if shard.source_tensor.dtype != dtype:
            raise NotImplementedError(
                f"{shard.name}: IN_PLACE serves the source dtype but wire is "
                f"{dtype}; use COPY_TO_HOST to cast"
            )
        if not shard.source_tensor.is_contiguous():
            raise NotImplementedError(
                f"{shard.name}: IN_PLACE requires a contiguous local shard; "
                "use COPY_TO_HOST for this tensor"
            )

    def _staged(
        self, shards: list[LocalTensorShard], publish_ready: CompletionFence
    ) -> StagedWeightVersionShardData:
        cache_hit = self._metadata is not None
        if not cache_hit:
            manifest_metrics: dict[str, int | float] = {}
            blob = build_fsdp_reshard_manifest(
                manager=self._manager,
                shards=shards,
                metadata_endpoint=self._nixl_metadata_endpoint,
                metrics=manifest_metrics,
            )
            # Per-shard element size, since wire dtype overrides mean shards no
            # longer share one wire width.
            total_bytes = sum(
                math.prod(s.local_shape) * s.served_tensor.element_size()
                for s in shards
            )
            tensor_count = len({shard.name for shard in shards})
            self._metadata = TrainerShardMetadata(
                data=blob,
                tensor_count=tensor_count,
                total_bytes=total_bytes,
                transport="NIXL",
            )
            # Measured by the publisher while it built the blob, which is the
            # only place the generation and serialization halves are separable.
            for name in ("manifest_generation_s", "manifest_serialization_s"):
                add_refit_duration(
                    "source_preparation",
                    float(manifest_metrics[name]),
                    metadata={name: float(manifest_metrics[name])},
                )
        assert self._metadata is not None
        add_refit_metadata(
            "source_preparation",
            {
                "manifest_bytes": len(self._metadata.data),
                "manifest_cache_hit": cache_hit,
                "manifest_tensor_count": self._metadata.tensor_count,
            },
        )
        return StagedWeightVersionShardData(
            metadata=self._metadata,
            publish_ready=publish_ready,
            # Keep the served buffers alive while the version can be selected.
            buffer_owner=tuple(s.served_tensor for s in shards),
            checksums=(
                tuple(
                    (shard.name, 0, tensor_digest(shard.served_tensor)) for shard in shards
                )
                if mx_envs.MX_RESHARD_PUBLISH_DIGEST else ()
            ),
        )


__all__ = ["FSDPTrainerAdapter"]
