# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM weight-transfer backend backed by ModelExpress WeightVersions."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, NoReturn

import torch
from vllm.distributed.weight_transfer import WeightTransferEngine
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)

from modelexpress import envs
from modelexpress_rl import envs as rl_envs
from modelexpress_rl.collective import CommunicatorWedgedError
from modelexpress_rl.inference.client import (
    ModelExpressGeneratorClient,
    ModelExpressGeneratorConfig,
    StagedWeightHandle,
)
from modelexpress_rl.inference.receiver import (
    ObjectStorageGeneratorConfig,
)
from modelexpress_rl.object_storage import ObjectStorageType
from modelexpress_rl.version import WeightVersionRef

from .collective import VllmCollectiveConfig, VllmCollectiveReceiver
from .context import VllmGeneratorContext

logger = logging.getLogger(__name__)

TRANSPORT_NIXL = "nixl"
TRANSPORT_NCCL_M2N = "nccl_m2n"


def _exit_wedged() -> NoReturn:
    """End this worker process after a ``CommunicatorWedgedError``.

    Raising is not enough here. vLLM frees cached GPU memory while the error
    propagates, and that call blocks behind the M2N kernel the abort could not
    stop, so the error never reaches the caller. When a worker process dies,
    vLLM fails the pending call and shuts the engine down.
    """
    logger.critical(
        "a collective refit communicator is wedged; exiting this vLLM worker",
        exc_info=True,
    )
    logging.shutdown()
    os._exit(1)


@dataclass
class ModelExpressWeightTransferInitInfo(WeightTransferInitInfo):
    """Optional ModelExpress connection and object-storage settings.

    ``transport`` selects how an update reaches this engine. ``nixl`` (the
    default) installs WeightVersions from ModelExpress sources, including object
    storage. ``nccl_m2n`` joins the collective refit group that ``collective``
    describes; see ``VllmCollectiveConfig``.
    """

    transport: str = TRANSPORT_NIXL
    collective: dict[str, Any] | None = None
    model_name: str | None = None
    initial_serving_version_id: str | None = None
    initial_base_version_id: str | None = None
    seed_checkpoint_path: str | None = None
    refit_checkpoint_dir: str | None = None
    refit_checkpoint_max_size_gb: int | None = field(
        default_factory=lambda: rl_envs.MX_REFIT_CHECKPOINT_MAX_SIZE_GB
    )
    server_url: str | None = None
    object_storage_type: str | None = None
    object_storage_endpoint_url: str | None = None
    object_storage_region_name: str | None = None
    registration_ttl_seconds: int | None = None
    lease_ttl_seconds: int | None = None
    max_transfer_attempts: int = 3
    max_replay_chain_length: int = 64
    rpc_timeout_seconds: float = 30.0
    # Prepare object-storage versions in a child process; None follows
    # MX_REFIT_STAGE_PROCESS.
    stage_process: bool | None = None

    def __post_init__(self) -> None:
        if self.transport not in (TRANSPORT_NIXL, TRANSPORT_NCCL_M2N):
            raise ValueError(f"unsupported transport={self.transport!r}")
        if self.transport == TRANSPORT_NIXL:
            if self.collective is not None:
                raise ValueError("collective requires transport='nccl_m2n'")
            return
        if self.collective is None:
            raise ValueError("transport='nccl_m2n' requires collective")
        conflicting = [
            name
            for name in (
                "initial_serving_version_id",
                "initial_base_version_id",
                "seed_checkpoint_path",
                "refit_checkpoint_dir",
                "object_storage_type",
                "object_storage_endpoint_url",
                "object_storage_region_name",
                "stage_process",
            )
            if getattr(self, name) is not None
        ]
        if conflicting:
            raise ValueError(
                f"transport='nccl_m2n' does not use {', '.join(conflicting)}"
            )


@dataclass
class ModelExpressWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """One update: a READY WeightVersion, or a collective round's version label."""

    version_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.version_id, str) or not self.version_id.strip():
            raise ValueError("version_id is required")


class ModelExpressWeightTransferEngine(WeightTransferEngine):
    """Install an exact ModelExpress WeightVersion at vLLM's safe point."""

    init_info_cls = ModelExpressWeightTransferInitInfo
    update_info_cls = ModelExpressWeightTransferUpdateInfo
    supports_draft_weight_update = False

    @staticmethod
    def trainer_send_weights(
        iterator: Iterator[Any],
        trainer_args: dict[str, Any] | Any,
    ) -> None:
        """Ignore vLLM's trainer transport; ModelExpress publishes versions."""
        logger.warning(
            "vLLM trainer transport is ignored; publish WeightVersions with "
            "ModelExpressTrainerClient instead"
        )

    def __init__(self, config, vllm_config, device, model) -> None:
        from .. import configure_engine_logging

        configure_engine_logging("vllm")
        super().__init__(config, vllm_config, device, model)
        self._engine_context = VllmGeneratorContext(
            model=model,
            vllm_config=vllm_config,
        )
        # Keep MX identity stable when vLLM rewrites S3 model URIs to cache paths.
        self._model_name = envs.MX_MODEL_NAME_OVERRIDE or getattr(
            vllm_config.model_config, "model", None
        )
        self._client: ModelExpressGeneratorClient | None = None
        self._collective: VllmCollectiveReceiver | None = None
        self._update_active = False
        self._active_version_id: str | None = None
        self._staged: StagedWeightHandle | None = None
        self._closed = False

    def init_transfer_engine(
        self, init_info: ModelExpressWeightTransferInitInfo
    ) -> None:
        """Initialize ModelExpress from the rank-local vLLM model context."""
        if self._closed:
            raise RuntimeError("weight transfer engine is shut down")
        if self._client is not None or self._update_active:
            raise RuntimeError("weight transfer engine is already initialized")
        if self._collective is not None:
            # A refit group re-forms when its peers change, and every member has
            # to join again, including the ones that never saw a failure.
            self._close_collective(self._collective.close)
        model_name = (
            init_info.model_name
            if init_info.model_name is not None
            else self._model_name
        )
        if init_info.transport == TRANSPORT_NCCL_M2N:
            try:
                self._collective = VllmCollectiveReceiver(
                    model=self.model,
                    vllm_config=self.vllm_config,
                    device=torch.device(self.device),
                    model_name=model_name,
                    config=VllmCollectiveConfig.from_dict(init_info.collective),
                    server_url=init_info.server_url,
                    rpc_timeout_seconds=init_info.rpc_timeout_seconds,
                    registration_ttl_seconds=init_info.registration_ttl_seconds,
                )
            except CommunicatorWedgedError:
                _exit_wedged()
            logger.info(
                "ModelExpress weight transfer initialized model=%s transport=%s",
                model_name,
                init_info.transport,
            )
            return

        object_storage_values = (
            init_info.object_storage_type,
            init_info.initial_base_version_id,
            init_info.seed_checkpoint_path,
            init_info.refit_checkpoint_dir,
            init_info.object_storage_endpoint_url,
            init_info.object_storage_region_name,
        )
        object_storage = None
        if any(value is not None for value in object_storage_values):
            if (
                init_info.object_storage_type is None
                or init_info.initial_base_version_id is None
                or init_info.refit_checkpoint_dir is None
            ):
                raise ValueError(
                    "object storage requires object_storage_type, "
                    "initial_base_version_id, and "
                    "refit_checkpoint_dir"
                )
            try:
                storage_type = ObjectStorageType(init_info.object_storage_type)
            except ValueError as error:
                raise ValueError(
                    f"unsupported object_storage_type="
                    f"{init_info.object_storage_type!r}"
                ) from error
            object_storage = ObjectStorageGeneratorConfig(
                storage_type=storage_type,
                initial_base_version_id=init_info.initial_base_version_id,
                seed_checkpoint_path=init_info.seed_checkpoint_path,
                refit_checkpoint_dir=init_info.refit_checkpoint_dir,
                refit_checkpoint_max_size_gb=(
                    init_info.refit_checkpoint_max_size_gb
                ),
                endpoint_url=init_info.object_storage_endpoint_url,
                region_name=init_info.object_storage_region_name,
            )

        self._client = ModelExpressGeneratorClient.initialize(
            ModelExpressGeneratorConfig(
                engine_context=self._engine_context,
                model_name=model_name,
                server_url=init_info.server_url,
                registration_ttl_seconds=init_info.registration_ttl_seconds,
                lease_ttl_seconds=init_info.lease_ttl_seconds,
                max_transfer_attempts=init_info.max_transfer_attempts,
                max_replay_chain_length=init_info.max_replay_chain_length,
                rpc_timeout_seconds=init_info.rpc_timeout_seconds,
                object_storage=object_storage,
                initial_serving_version_id=init_info.initial_serving_version_id,
                stage_process=init_info.stage_process,
            )
        )
        logger.info("ModelExpress weight transfer initialized model=%s", model_name)

    def start_weight_update(self) -> None:
        if self._closed or (self._client is None and self._collective is None):
            raise RuntimeError(
                "weight transfer engine is not initialized or is shut down"
            )
        if self._update_active:
            raise RuntimeError("weight update is already active")
        self._update_active = True
        self._active_version_id = None
        self._staged = None
        logger.info("ModelExpress weight update started")

    def receive_weights(
        self, update_info: ModelExpressWeightTransferUpdateInfo
    ) -> None:
        if not self._update_active or (
            self._client is None and self._collective is None
        ):
            raise RuntimeError("weight update has not been started")
        if self._active_version_id is not None:
            raise RuntimeError("weight update already received a version")
        if self._collective is not None:
            self._receive_collective(update_info.version_id)
            return

        client = self._client

        staged: StagedWeightHandle | None = None
        try:
            logger.info(
                "ModelExpress weight update receiving version=%s",
                update_info.version_id,
            )
            stage_started = perf_counter()
            staged = client.stage_weight(
                version=WeightVersionRef(update_info.version_id)
            )
            stage_weight_time = perf_counter() - stage_started
            metrics = staged.metrics
            apply_metrics = client.apply_weight(staged)
            if isinstance(apply_metrics, dict):
                metrics.update(apply_metrics)
            metrics["perf/mx_receive_stage_weight_time"] = stage_weight_time
            for key, value in sorted(metrics.items()):
                if key.startswith("perf/") and isinstance(value, (int, float)):
                    logger.info("ModelExpress receiver metric %s=%s", key, value)
            self._staged = staged
            self._active_version_id = update_info.version_id
            logger.info(
                "ModelExpress weight update applied version=%s",
                update_info.version_id,
            )
        except BaseException as error:
            if staged is not None:
                try:
                    staged.release()
                except BaseException:
                    logger.warning(
                        "failed to release version %s while handling %s",
                        staged.version_id,
                        type(error).__name__,
                        exc_info=True,
                    )
            self._update_active = False
            self._active_version_id = None
            self._staged = None
            raise

    def _receive_collective(self, version_id: str) -> None:
        started = perf_counter()
        try:
            self._collective.receive(version_id)
        except BaseException:
            # The round aborted this rank's communicators, so the group has to
            # form again: a later init_transfer_engine builds a new receiver.
            self._update_active = False
            self._close_collective(self._collective.close_after_failure)
            raise
        self._active_version_id = version_id
        logger.info(
            "ModelExpress receiver metric perf/mx_receive_collective_time=%s",
            perf_counter() - started,
        )
        logger.info("ModelExpress weight update applied version=%s", version_id)

    def _close_collective(self, close: Callable[[], None]) -> None:
        self._collective = None
        try:
            close()
        except CommunicatorWedgedError:
            _exit_wedged()

    def finish_weight_update(self) -> None:
        if not self._update_active:
            raise RuntimeError("weight update has not been started")
        if self._active_version_id is None:
            raise RuntimeError("weight update has not received a version")
        version_id = self._active_version_id
        if self._staged is not None:
            self._staged.release()
        self._staged = None
        self._active_version_id = None
        self._update_active = False
        logger.info(
            "ModelExpress weight update finished version=%s",
            version_id,
        )

    def reset_weight_update_target(self) -> None:
        """Release session state when vLLM aborts, including payload parse errors."""
        try:
            if self._staged is not None:
                self._staged.release()
        finally:
            self._staged = None
            self._active_version_id = None
            self._update_active = False
            super().reset_weight_update_target()

    def shutdown(self) -> None:
        if self._closed:
            return
        try:
            if self._staged is not None:
                self._staged.release()
        finally:
            self._staged = None
            self._active_version_id = None
            self._update_active = False
            if self._client is not None:
                self._client.close()
                self._client = None
            self._closed = True
            if self._collective is not None:
                self._close_collective(self._collective.close)


__all__ = [
    "ModelExpressWeightTransferEngine",
    "ModelExpressWeightTransferInitInfo",
    "ModelExpressWeightTransferUpdateInfo",
]
