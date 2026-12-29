# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deep rank-local composition for one generator client."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from modelexpress import envs, p2p_pb2
from modelexpress.accelerators import accelerator_backend_for
from modelexpress.client import MxClient

from .. import envs as rl_envs
from ..control import WeightVersion
from .adapter import GeneratorEngineContext
from .methods import (
    CanonicalDeltaUpdateMethod,
    LoadTimeTensorNixlUpdateMethod,
    RuntimeTensorNixlUpdateMethod,
)
from .methods.buffered_trainer import BufferedTrainerNixlUpdateMethod
from .methods.installed_tensor import InstalledTensorNixlUpdateMethod
from .nixl_staged_transfer import _NixlStagedTransfer
from .plan import (
    EngineInstaller,
    PreparedRuntimeTensors,
    SourceResolver,
    StreamingSettings,
    UpdateMethod,
    WeightSource,
)
from .receiver import ObjectStorageGeneratorConfig
from .session import SessionUpdate, WeightUpdateSession
from .source import (
    GeneratorSourceResolver,
    ObjectStorageSourceResolver,
    TrainerSourceResolver,
)

logger = logging.getLogger("modelexpress_rl.inference.runtime")


@dataclass(frozen=True)
class FullTensorEngineCapability:
    """Engine facts required by load-time and runtime NIXL methods."""

    # Accelerator ordinal used for device access by NIXL.
    device_id: int
    device: Any
    # Rank in the engine's weight-transfer group; peer selection matches it.
    worker_rank: int
    # capture_layout transfers ownership of its returned capture and layout
    # to the update plan; it must not mutate them after returning.
    capture_layout: Callable
    generator_fingerprint: Callable[[], tuple]
    runtime_tensors: dict[str, Any] | None
    source_worker_id: str | None
    unpublish_runtime_tensors: Callable[[], None]
    publish_runtime_tensors: Callable[[str], None]
    build_identity: Callable[[str], p2p_pb2.SourceIdentity]
    nixl_manager: Any | None = None


@dataclass(frozen=True)
class BufferedTrainerCapability:
    """Live parameters addressed by the trainer using the rollout rank."""

    device_id: int
    reader_id: str
    parameters: Callable[[], dict[str, Any]]
    is_optional: Callable[[str, Any], bool] | None = None
    before_pull: Callable[[], None] | None = None


@dataclass(frozen=True)
class InstalledTensorCapability:
    """Live inference weights that MX can register and serve after installation."""

    device_id: int
    worker_rank: int
    parameters: Callable[[], dict[str, Any]]
    build_identity: Callable[[], p2p_pb2.SourceIdentity]


@dataclass(frozen=True)
class EngineRuntime:
    """Engine-specific installation and target geometry."""

    model_name: str
    installer: EngineInstaller
    full_tensor: FullTensorEngineCapability | None = None
    buffered_trainer: BufferedTrainerCapability | None = None
    installed_tensor: InstalledTensorCapability | None = None

    @property
    def has_loader_peer(self) -> bool:
        return (
            self.full_tensor is not None
            and bool(self.full_tensor.runtime_tensors)
            and self.full_tensor.nixl_manager is not None
        )


class GeneratorRuntime:
    """Own engine resources, update methods, transport, and update sessions."""

    def __init__(
        self,
        *,
        engine: EngineRuntime,
        methods: tuple[UpdateMethod, ...],
        session: WeightUpdateSession,
        p2p_client: MxClient | None,
        initial_version_id: str | None,
        peer: InstalledTensorNixlUpdateMethod | None = None,
    ) -> None:
        self._peer = peer
        self.engine = engine
        self.methods = methods
        self.session = session
        self.p2p_client = p2p_client
        self.initial_version_id = initial_version_id
        self._closed = False

    def stage(self, version: WeightVersion) -> SessionUpdate:
        update = self.session.stage(version)
        # Drain readers before installation can overwrite the advertised storage.
        if self._peer is not None:
            try:
                self._peer.withdraw()
            except BaseException:
                self.session.release(update)
                raise
        return update

    def publish_installed(self, version_id: str) -> None:
        if self._peer is not None:
            # Followers rely on this publication after the trainer releases.
            self._peer.publish(version_id)
            return
        # Loader-owned publications are a best-effort alternative to storage.
        try:
            self.publish_runtime_tensors(version_id)
        except Exception:
            logger.exception(
                "failed to publish installed runtime tensors for %s", version_id
            )

    def unpublish_runtime_tensors(self) -> None:
        capability = self.engine.full_tensor
        if capability is not None and capability.runtime_tensors is not None:
            capability.unpublish_runtime_tensors()

    def publish_runtime_tensors(self, version_id: str) -> None:
        capability = self.engine.full_tensor
        if capability is not None and capability.runtime_tensors is not None:
            capability.publish_runtime_tensors(version_id)

    def close(self) -> None:
        if self._closed:
            return
        for method in self.methods:
            method.validate_close()
        _close_resources(self.methods, self.p2p_client)
        self._closed = True


def _resolve_source_order(
    *,
    engine: EngineRuntime,
    object_storage: ObjectStorageGeneratorConfig | None,
    source_order: tuple[WeightSource, ...] | None,
) -> tuple[WeightSource, ...]:
    if source_order is not None:
        if (
            WeightSource.GENERATOR in source_order
            and not engine.has_loader_peer
            and WeightSource.OBJECT_STORAGE in source_order
        ):
            logger.warning(
                "inference P2P state is unavailable; using object storage only"
            )
            return tuple(
                source
                for source in source_order
                if source is not WeightSource.GENERATOR
            )
        return source_order
    if object_storage is not None:
        if engine.has_loader_peer:
            return (WeightSource.GENERATOR, WeightSource.OBJECT_STORAGE)
        return (WeightSource.OBJECT_STORAGE,)
    defaults = []
    if engine.has_loader_peer:
        defaults.append(WeightSource.GENERATOR)
    defaults.append(WeightSource.TRAINER)
    return tuple(defaults)


def _validate_source_order(
    *,
    engine_context: GeneratorEngineContext,
    engine: EngineRuntime,
    object_storage: ObjectStorageGeneratorConfig | None,
    source_order: tuple[WeightSource, ...],
) -> None:
    supported_sources = set()
    if object_storage is not None:
        supported_sources.add(WeightSource.OBJECT_STORAGE)
    if engine.buffered_trainer is not None or engine.full_tensor is not None:
        supported_sources.add(WeightSource.TRAINER)
    if engine.has_loader_peer or engine.installed_tensor is not None:
        supported_sources.add(WeightSource.GENERATOR)
    for source in source_order:
        if source not in supported_sources:
            raise ValueError(
                f"{type(engine_context).__name__} does not support {source.value} refit"
            )


def _trainer_method_factory(
    engine: EngineRuntime, worker_id: str, streaming: StreamingSettings | None
) -> Callable[[], UpdateMethod]:
    """Validate installation before allocating resources in the P2P fallback scope."""
    supported = engine.installer.capabilities.artifact_types
    buffered = engine.buffered_trainer
    if buffered is not None:
        if PreparedRuntimeTensors not in supported:
            raise ValueError("engine does not support trainer-packed installation")
        return lambda: BufferedTrainerNixlUpdateMethod(
            reader_id=buffered.reader_id,
            device_id=buffered.device_id,
            worker_id=worker_id,
            tensors=buffered.parameters,
            is_optional=buffered.is_optional,
            before_pull=buffered.before_pull,
            timeout=envs.MX_TRANSFER_TIMEOUT,
        )

    bounded = streaming is not None
    artifact = LoadTimeTensorNixlUpdateMethod.capabilities_for(bounded).artifact_type
    if artifact not in supported:
        mode = "bounded streaming" if bounded else "full-copy"
        raise ValueError(f"engine does not support {mode} installation")
    return lambda: _create_load_time_tensor_method(
        capability=engine.full_tensor,
        worker_id=worker_id,
        streaming=streaming,
    )


def _create_load_time_tensor_method(
    *,
    capability: FullTensorEngineCapability,
    worker_id: str,
    streaming: StreamingSettings | None = None,
) -> LoadTimeTensorNixlUpdateMethod:
    transfer = _NixlStagedTransfer(
        agent_name=f"mx-refit-load-time-{worker_id}",
        streaming=streaming,
        device_id=capability.device_id,
        device=capability.device,
        listen_port=None,
        capture_layout=capability.capture_layout,
        generator_fingerprint=capability.generator_fingerprint,
    )
    return LoadTimeTensorNixlUpdateMethod(
        transfer=transfer,
    )


def _create_installed_tensor_method(
    *,
    capability: InstalledTensorCapability,
    client: MxClient,
    worker_id: str,
    timeout: float,
) -> InstalledTensorNixlUpdateMethod:
    return InstalledTensorNixlUpdateMethod(
        device_id=capability.device_id,
        worker_rank=capability.worker_rank,
        parameters=capability.parameters,
        build_identity=capability.build_identity,
        client=client,
        worker_id=worker_id,
        timeout=timeout,
    )


def _create_runtime_tensor_method(
    *,
    capability: FullTensorEngineCapability,
) -> RuntimeTensorNixlUpdateMethod:
    runtime_tensors = capability.runtime_tensors
    if runtime_tensors is None:
        raise ValueError("generator P2P requires inference runtime tensors")
    if capability.nixl_manager is None:
        raise ValueError("generator P2P requires the inference NIXL manager")
    return RuntimeTensorNixlUpdateMethod(
        manager=capability.nixl_manager,
        device_id=capability.device_id,
        accelerator=accelerator_backend_for(capability.device).name,
        runtime_tensors=runtime_tensors,
    )


def _create_resolvers(
    *,
    engine: EngineRuntime,
    source_order: tuple[WeightSource, ...],
    p2p_client: MxClient | None,
    rpc_timeout_seconds: float,
    service: Callable,
    peer: InstalledTensorNixlUpdateMethod | None = None,
) -> tuple[SourceResolver, ...]:
    resolvers = []
    for source in source_order:
        if source is WeightSource.GENERATOR:
            if peer is not None:
                resolvers.append(peer.resolver())
                continue
            capability = engine.full_tensor
            if (
                capability is None
                or capability.source_worker_id is None
                or p2p_client is None
            ):
                raise ValueError("generator P2P source is not initialized")
            resolvers.append(
                GeneratorSourceResolver(
                    p2p_client=p2p_client,
                    worker_id=capability.source_worker_id,
                    worker_rank=capability.worker_rank,
                    build_identity=capability.build_identity,
                )
            )
        elif source is WeightSource.TRAINER:
            resolvers.append(
                TrainerSourceResolver(
                    service=service,
                    rpc_timeout_seconds=rpc_timeout_seconds,
                )
            )
        else:
            resolvers.append(ObjectStorageSourceResolver())
    return tuple(resolvers)


def _close_resources(
    methods: Iterable[UpdateMethod],
    p2p_client: MxClient | None,
) -> None:
    for method in methods:
        try:
            method.close()
        except Exception:
            logger.warning(
                "failed to close generator method",
                exc_info=True,
            )
    if p2p_client is not None:
        try:
            p2p_client.close()
        except Exception:
            logger.warning(
                "failed to close generator P2P client",
                exc_info=True,
            )


def initialize_generator_runtime(
    *,
    engine_context: GeneratorEngineContext,
    worker_id: str,
    server_url: str,
    object_storage: ObjectStorageGeneratorConfig | None,
    source_order: tuple[WeightSource, ...] | None,
    max_transfer_attempts: int,
    rpc_timeout_seconds: float,
    service: Callable,
    start_lease: Callable[[str], Any],
    streaming: StreamingSettings | None = None,
    resolve_replay_chain: Callable[[str, bool], tuple[WeightVersion, ...]]
    | None = None,
) -> GeneratorRuntime:
    """Resolve construction policy and build one rank-local runtime."""
    from .engines import _create_engine_runtime

    engine = _create_engine_runtime(engine_context)
    resolved_source_order = _resolve_source_order(
        engine=engine,
        object_storage=object_storage,
        source_order=source_order,
    )
    _validate_source_order(
        engine_context=engine_context,
        engine=engine,
        object_storage=object_storage,
        source_order=resolved_source_order,
    )
    trainer_factory = None
    if WeightSource.TRAINER in resolved_source_order:
        trainer_factory = _trainer_method_factory(engine, worker_id, streaming)
    methods: list[UpdateMethod] = []
    p2p_client = None
    peer = None
    canonical_method = None
    try:
        if WeightSource.OBJECT_STORAGE in resolved_source_order:
            if object_storage is None:
                raise ValueError("object storage source requires configuration")
            engine.installer.configure_checkpoint(object_storage.seed_checkpoint_path)
            canonical_method = CanonicalDeltaUpdateMethod(
                model_name=engine.model_name,
                config=object_storage,
                stage_deltas=(
                    rl_envs.MX_REFIT_INPLACE
                    and engine.installer.capabilities.staged_checkpoints
                ),
                stream_full_checkpoints=(
                    rl_envs.MX_REFIT_FULL_STREAMING
                    and engine.installer.capabilities.streamed_checkpoints
                ),
                # With generator P2P, object-storage updates replay from the full
                # root, so a working copy of the cache head is rarely used.
                background_seed_copy=(
                    WeightSource.GENERATOR not in resolved_source_order
                ),
            )
            methods.append(canonical_method)
        if (
            trainer_factory is not None
            or WeightSource.GENERATOR in resolved_source_order
        ):
            p2p_method_start = len(methods)
            try:
                if trainer_factory is not None:
                    methods.append(trainer_factory())
                if WeightSource.GENERATOR in resolved_source_order:
                    p2p_client = MxClient(server_url=server_url)
                    if engine.installed_tensor is not None:
                        peer = _create_installed_tensor_method(
                            capability=engine.installed_tensor,
                            client=p2p_client,
                            worker_id=worker_id,
                            timeout=rpc_timeout_seconds,
                        )
                        methods.append(peer)
                    else:
                        methods.append(
                            _create_runtime_tensor_method(capability=engine.full_tensor)
                        )
            except Exception as error:
                if WeightSource.OBJECT_STORAGE not in resolved_source_order:
                    raise
                logger.warning(
                    "P2P initialization failed; using object storage only: %s",
                    error,
                )
                _close_resources(methods[p2p_method_start:], p2p_client)
                del methods[p2p_method_start:]
                p2p_client = None
                resolved_source_order = (WeightSource.OBJECT_STORAGE,)
        method_tuple = tuple(methods)
        force_full_root = {
            WeightSource.GENERATOR,
            WeightSource.OBJECT_STORAGE,
        }.issubset(resolved_source_order)
        runtime = GeneratorRuntime(
            peer=peer,
            engine=engine,
            methods=method_tuple,
            session=WeightUpdateSession(
                resolvers=_create_resolvers(
                    peer=peer,
                    engine=engine,
                    source_order=resolved_source_order,
                    p2p_client=p2p_client,
                    rpc_timeout_seconds=rpc_timeout_seconds,
                    service=service,
                ),
                prefer_prepared=canonical_method.is_prepared
                if canonical_method is not None and rl_envs.MX_REFIT_PREFER_PREPARED
                else None,
                methods=method_tuple,
                installer=engine.installer,
                max_transfer_attempts=max_transfer_attempts,
                start_lease=start_lease,
                resolve_replay_chain=(
                    None
                    if resolve_replay_chain is None
                    else lambda version: resolve_replay_chain(
                        version.version_id,
                        force_full_root
                        or (
                            canonical_method is not None
                            and canonical_method.requires_full_root
                        ),
                    )
                ),
            ),
            p2p_client=p2p_client,
            initial_version_id=(
                object_storage.initial_base_version_id
                if WeightSource.OBJECT_STORAGE in resolved_source_order
                and object_storage is not None
                else None
            ),
        )
    except BaseException:
        _close_resources(methods, p2p_client)
        raise
    return runtime


__all__ = [
    "BufferedTrainerCapability",
    "EngineRuntime",
    "FullTensorEngineCapability",
    "GeneratorRuntime",
    "initialize_generator_runtime",
]
