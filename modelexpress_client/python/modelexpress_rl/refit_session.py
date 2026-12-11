# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public rank-local execution for NIXL and explicitly selected NCCL M2N.

The framework owns dispatch and fleet installation acknowledgements. A session
owns its selected client; it never changes the backend or retries data movement.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from .version import WeightVersionRef

if TYPE_CHECKING:
    from .collective.spi import Loader, Publisher
    from .inference import ModelExpressGeneratorConfig
    from .train import ModelExpressTrainerConfig

logger = logging.getLogger(__name__)


class RefitBackend(str, Enum):
    NIXL = "nixl"
    NCCL_M2N = "nccl_m2n"


class RefitParticipation(str, Enum):
    """Scheduling required of the framework, including session preparation."""

    PUBLISH_THEN_READ = "publish_then_read"
    CONCURRENT = "concurrent"


def _positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, kw_only=True)
class ModelExpressCollectiveConfig:
    """Explicit engine adapter and membership for a collective participant.

    ``engine`` must implement Publisher for a trainer or Loader for a generator.
    This does not convert a versioned engine context into a collective adapter.
    """

    server_url: str
    model_name: str
    trainer_slots: tuple[str, ...]
    generator_slots: tuple[str, ...]
    slot_id: str
    worker_id: str
    index_in_role: int
    engine: Publisher | Loader
    device: Any = None
    streams: tuple[Any, ...] | None = None
    source_partition_count: int = 1
    source_partition: int = 0
    layer_groups: tuple[tuple[str, ...], ...] | None = None
    rpc_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        for name in ("server_url", "model_name", "slot_id", "worker_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        for name in ("trainer_slots", "generator_slots"):
            slots = tuple(getattr(self, name))
            if not slots or any(not slot.strip() for slot in slots):
                raise ValueError(f"{name} requires nonempty slot identities")
            object.__setattr__(self, name, slots)
        slots = self.trainer_slots + self.generator_slots
        if len(set(slots)) != len(slots):
            raise ValueError("trainer and generator slots must be distinct")
        if type(self.index_in_role) is not int or self.index_in_role < 0:
            raise ValueError("index_in_role must be a nonnegative integer")
        if (
            type(self.source_partition_count) is not int
            or self.source_partition_count < 1
            or len(self.trainer_slots) % self.source_partition_count
        ):
            raise ValueError("source_partition_count must divide the trainer count")
        if (
            type(self.source_partition) is not int
            or not 0 <= self.source_partition < self.source_partition_count
        ):
            raise ValueError("source_partition is outside the source partition count")
        if self.layer_groups is not None:
            groups = tuple(tuple(group) for group in self.layer_groups)
            if not groups or any(not group for group in groups):
                raise ValueError("layer_groups must contain nonempty groups")
            object.__setattr__(self, "layer_groups", groups)
        if self.streams is not None:
            object.__setattr__(self, "streams", tuple(self.streams))
        _positive(self.rpc_timeout_seconds, "rpc_timeout_seconds")


@dataclass(frozen=True)
class RefitUpdate:
    """Serializable update identity; an M2N version need not be a catalog entry."""

    version_id: str
    backend: RefitBackend = RefitBackend.NIXL
    operation_id: str | None = None
    group_id: str | None = None
    epoch: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", RefitBackend(self.backend))
        if not self.version_id.strip():
            raise ValueError("version_id is required")
        if self.backend is RefitBackend.NCCL_M2N:
            if not self.operation_id or not self.operation_id.strip():
                raise ValueError("M2N requires operation_id")
            if not self.group_id or not self.group_id.strip():
                raise ValueError("M2N requires group_id")
            if type(self.epoch) is not int or self.epoch < 1:
                raise ValueError("M2N requires a positive epoch")
        elif any(
            value is not None
            for value in (self.operation_id, self.group_id, self.epoch)
        ):
            raise ValueError("NIXL updates cannot carry a collective operation")


class ModelExpressRefitSession:
    """Execute one role through a selected MX backend; NIXL is the default.

    Initialize and prepare every M2N participant concurrently. Create one update
    and distribute it before executing the participants concurrently. ``execute``
    returns after local work, not after every generator has installed the version.
    Existing versioned clients and their object-storage paths remain unchanged.
    """

    def __init__(self, *, backend: RefitBackend, trainer: bool) -> None:
        self._backend = backend
        self._trainer = trainer
        self._client: Any = None
        self._rendezvous: Any = None
        self._channel: Any = None
        self._config: ModelExpressCollectiveConfig | None = None
        self._closed = False
        self._completed: RefitUpdate | None = None
        self._attempt: RefitUpdate | None = None

    @property
    def backend(self) -> RefitBackend:
        return self._backend

    @property
    def participation(self) -> RefitParticipation:
        if self.backend is RefitBackend.NCCL_M2N:
            return RefitParticipation.CONCURRENT
        return RefitParticipation.PUBLISH_THEN_READ

    @property
    def worker_id(self) -> str:
        self._require_open()
        return self._config.worker_id if self._config else self._client.worker_id

    @property
    def collective_identity(self) -> tuple[str, int]:
        """Admitted group and epoch for validating an operation handoff."""
        self._require_open()
        if self.backend is not RefitBackend.NCCL_M2N:
            raise RuntimeError("only M2N sessions have a collective identity")
        membership = self._client.membership
        return membership.group_id, membership.epoch

    @classmethod
    def initialize_trainer(
        cls,
        config: ModelExpressTrainerConfig | ModelExpressCollectiveConfig,
        *,
        backend: RefitBackend = RefitBackend.NIXL,
    ) -> ModelExpressRefitSession:
        return cls._initialize(config, backend=RefitBackend(backend), trainer=True)

    @classmethod
    def initialize_generator(
        cls,
        config: ModelExpressGeneratorConfig | ModelExpressCollectiveConfig,
        *,
        backend: RefitBackend = RefitBackend.NIXL,
    ) -> ModelExpressRefitSession:
        return cls._initialize(config, backend=RefitBackend(backend), trainer=False)

    @classmethod
    def _initialize(
        cls, config: Any, *, backend: RefitBackend, trainer: bool
    ) -> ModelExpressRefitSession:
        session = cls(backend=backend, trainer=trainer)
        if backend is RefitBackend.NIXL:
            if isinstance(config, ModelExpressCollectiveConfig):
                raise ValueError(
                    "collective configuration requires explicit backend='nccl_m2n'"
                )
            if trainer:
                from .train import ModelExpressTrainerClient, ModelExpressTrainerConfig

                if not isinstance(config, ModelExpressTrainerConfig):
                    raise TypeError("NIXL trainer requires ModelExpressTrainerConfig")
                if config.object_storage is not None:
                    raise ValueError(
                        "use the versioned trainer client for object-storage publication"
                    )
                session._client = ModelExpressTrainerClient.initialize(config)
            else:
                from .inference import (
                    ModelExpressGeneratorClient,
                    ModelExpressGeneratorConfig,
                )

                if not isinstance(config, ModelExpressGeneratorConfig):
                    raise TypeError(
                        "NIXL generator requires ModelExpressGeneratorConfig"
                    )
                if config.object_storage is not None:
                    raise ValueError(
                        "use the versioned generator client for object-storage updates"
                    )
                session._client = ModelExpressGeneratorClient.initialize(config)
            return session
        if not isinstance(config, ModelExpressCollectiveConfig):
            raise TypeError(
                "M2N requires ModelExpressCollectiveConfig and a supported engine adapter"
            )
        from .collective.spi import Loader, Publisher

        if not isinstance(config.engine, Publisher if trainer else Loader):
            raise TypeError(
                "M2N engine must implement Publisher for trainers or Loader for generators"
            )
        slots = config.trainer_slots if trainer else config.generator_slots
        if (
            config.index_in_role >= len(slots)
            or slots[config.index_in_role] != config.slot_id
        ):
            raise ValueError(
                "slot_id and index_in_role must identify this participant's role"
            )
        from .collective.client import RefitClientGenerator, RefitClientTrainer
        from .collective.rendezvous import CollectiveRendezvous
        from modelexpress import auth
        import grpc

        session._config = config
        session._channel = auth.with_auth(grpc.insecure_channel(config.server_url))
        try:
            session._rendezvous = CollectiveRendezvous(
                session._channel, rpc_timeout_s=config.rpc_timeout_seconds
            )
            client_type = RefitClientTrainer if trainer else RefitClientGenerator
            session._client = client_type(
                rendezvous=session._rendezvous,
                model_name=config.model_name,
                trainer_slots=list(config.trainer_slots),
                generator_slots=list(config.generator_slots),
                source_partition_count=config.source_partition_count,
                slot_id=config.slot_id,
                worker_id=config.worker_id,
                index_in_role=config.index_in_role,
                device=config.device,
                streams=list(config.streams) if config.streams else None,
            )
            expected = config.engine.parameter_names()
            if trainer:
                session._client.initialize(
                    config.engine,
                    source_partition=config.source_partition,
                    expected_parameters=expected,
                )
            else:
                session._client.initialize(config.engine, expected_parameters=expected)
            if config.layer_groups is not None:
                session._client.setup_layer_groups(
                    [list(group) for group in config.layer_groups]
                )
        except BaseException:
            try:
                session.close()
            except Exception:
                logger.exception(
                    "cleanup after collective session initialization failed"
                )
            raise
        return session

    def _require_open(self) -> None:
        if self._closed or self._client is None:
            raise RuntimeError("refit session is not open")

    def prepare(self) -> None:
        """Prepare M2N communicators on all ranks concurrently; NIXL is already initialized."""
        self._require_open()
        if self.backend is RefitBackend.NCCL_M2N:
            self._client.compute_plan()
            self._completed = None
            self._attempt = None

    def bind_tensors(self, tensors: Any) -> Any:
        """Bind NIXL sources; framework callers gather the returned trainer metadata."""
        self._require_open()
        if not self._trainer or self.backend is not RefitBackend.NIXL:
            raise RuntimeError("bind_tensors is only available on a NIXL trainer")
        return self._client.bind_tensors(tensors)

    def create_update(
        self, version_id: str, *, key_prefix: str | None = None
    ) -> RefitUpdate:
        """Wrap a catalog version, or create an M2N operation for a logical version.

        For M2N, distribute the returned value before dispatching any executions.
        NIXL catalog creation and retirement remain on ModelExpressControlClient.
        """
        self._require_open()
        if not version_id.strip():
            raise ValueError("version_id is required")
        if self.backend is RefitBackend.NIXL:
            return RefitUpdate(version_id)
        if not key_prefix or not key_prefix.strip():
            raise ValueError("M2N create_update requires a nonempty key_prefix")
        operation_id = self._client.create_operation(version_id, key_prefix=key_prefix)
        membership = self._client.membership
        return RefitUpdate(
            version_id,
            self.backend,
            operation_id,
            membership.group_id,
            membership.epoch,
        )

    def _validate_update(self, update: RefitUpdate) -> None:
        self._require_open()
        if not isinstance(update, RefitUpdate) or update.backend is not self.backend:
            raise ValueError("update backend does not match this session")
        if self.backend is RefitBackend.NCCL_M2N:
            membership = self._client.membership
            if (update.group_id, update.epoch) != (
                membership.group_id,
                membership.epoch,
            ):
                raise ValueError(
                    "update does not belong to this collective group and epoch"
                )

    def execute(self, update: RefitUpdate) -> None:
        """Publish NIXL sources, install NIXL reads, or execute one local M2N round."""
        self._validate_update(update)
        if self.backend is RefitBackend.NIXL:
            self._attempt = update
            self._completed = None
            version = WeightVersionRef(update.version_id)
            if self._trainer:
                self._client.publish_version(version=version)
            else:
                staged = self._client.stage_weight(version=version)
                try:
                    self._client.apply_weight(staged)
                except BaseException:
                    try:
                        staged.release()
                    except Exception:
                        logger.exception(
                            "release after failed NIXL installation failed"
                        )
                    raise
                else:
                    staged.release()
        else:
            self._client.start_weight_update(update.version_id, update.operation_id)
            self._attempt = update
            self._completed = None
            groups = self._config.layer_groups
            transfer = (
                self._client.publish_weights
                if self._trainer
                else self._client.update_weights
            )
            for index in range(len(groups) if groups is not None else 1):
                transfer(update.version_id, index)
            self._client.finish_weight_update(
                update.version_id, operation_id=update.operation_id
            )
        self._completed = update

    def retry_report(self, update: RefitUpdate) -> None:
        """Retry an outstanding M2N success report, never the transfer or install."""
        self._validate_update(update)
        if self.backend is not RefitBackend.NCCL_M2N or update != self._attempt:
            raise RuntimeError(
                "retry_report requires this session's collective attempt"
            )
        self._client.retry_report()
        self._completed = update

    def wait_for_completion(
        self, update: RefitUpdate, *, timeout_seconds: float
    ) -> None:
        """Wait for every M2N participant; NIXL needs framework installation acknowledgements.

        Timeout bounds polling plus at most one configured RPC timeout. It cannot
        cancel native work; the framework must separately bound worker processes.
        """
        self._validate_update(update)
        _positive(timeout_seconds, "timeout_seconds")
        if self.backend is not RefitBackend.NCCL_M2N:
            raise RuntimeError(
                "NIXL fleet installation requires framework acknowledgements"
            )
        if self._completed != update:
            raise RuntimeError(
                "execute or retry_report must succeed locally before waiting for completion"
            )
        from . import refit_collective_pb2 as pb

        deadline = time.monotonic() + timeout_seconds
        while True:
            transfer = self._rendezvous.get_transfer(update.operation_id)
            expected = (
                update.operation_id,
                update.group_id,
                update.epoch,
                update.version_id,
                self._config.model_name,
            )
            actual = (
                transfer.operation_id,
                transfer.group_id,
                transfer.epoch,
                transfer.version_id,
                transfer.model_name,
            )
            if actual != expected:
                raise RuntimeError(
                    "MX returned a transfer with a different update identity"
                )
            if transfer.state == pb.COLLECTIVE_TRANSFER_STATE_COMPLETE:
                return
            if transfer.state in (
                pb.COLLECTIVE_TRANSFER_STATE_FAILED,
                pb.COLLECTIVE_TRANSFER_STATE_ABORTED,
            ):
                raise RuntimeError(
                    f"M2N update {update.version_id} failed: {transfer.failure_message}"
                )
            if transfer.state not in (
                pb.COLLECTIVE_TRANSFER_STATE_PENDING,
                pb.COLLECTIVE_TRANSFER_STATE_RUNNING,
            ):
                raise RuntimeError(
                    f"M2N update has unexpected transfer state {transfer.state}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"M2N update {update.version_id} did not complete on every participant"
                )
            time.sleep(min(0.1, remaining))

    def release_update(self, update: RefitUpdate) -> None:
        """Release NIXL trainer sources after catalog retirement and fleet installation."""
        self._validate_update(update)
        if not self._trainer or self.backend is not RefitBackend.NIXL:
            raise RuntimeError("release_update is only available on a NIXL trainer")
        self._client.release_version(version=WeightVersionRef(update.version_id))

    def close(self) -> None:
        """Close the owned client; collective cleanup retains any quarantined buffers."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._client is not None:
                if self.backend is RefitBackend.NCCL_M2N:
                    self._client.cleanup()
                else:
                    self._client.close()
        finally:
            try:
                if self._rendezvous is not None:
                    self._rendezvous.close()
            finally:
                if self._channel is not None:
                    self._channel.close()
