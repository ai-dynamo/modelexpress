# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCCL M2N collective refit into a live vLLM model.

vLLM's own reload path folds a canonical checkpoint tensor into its fused,
tensor-parallel parameters and reruns its post-load processing, so the plan
delivers whole tensors to every worker and this module encodes no vLLM storage
layout.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import grpc
import torch

from modelexpress import auth
from modelexpress.client import _get_server_url
from modelexpress_rl.collective import (
    DEFAULT_LAYER_GROUP,
    CollectiveRendezvous,
    CommunicatorWedgedError,
    LocalParamSpec,
    PlacementKind,
    RefitClientGenerator,
    RefitCtx,
    ReshardPlan,
    plan_from_dict,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VllmCollectiveConfig:
    """What the trainer side declares about one collective refit group.

    Every field is plain JSON on the wire: vLLM hands the same initialization
    payload to every worker, and each worker derives its own slot from it.
    """

    plan: ReshardPlan
    trainer_slots: tuple[str, ...]
    generator_slots: tuple[str, ...]
    operation_key_prefix: str
    layer_groups: tuple[tuple[str, ...], ...] | None = None
    # First generator slot owned by this vLLM deployment.
    generator_slot_offset: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VllmCollectiveConfig:
        if not isinstance(payload, dict):
            raise ValueError("collective must be a mapping")
        required = {"plan", "trainer_slots", "generator_slots", "operation_key_prefix"}
        optional = {"layer_groups", "generator_slot_offset"}
        missing = sorted(required - payload.keys())
        if missing:
            raise ValueError(f"collective is missing {', '.join(missing)}")
        unknown = sorted(payload.keys() - required - optional)
        if unknown:
            raise ValueError(f"collective has unknown keys {', '.join(unknown)}")
        layer_groups = payload.get("layer_groups")
        return cls(
            plan=plan_from_dict(payload["plan"]),
            trainer_slots=_slots(payload["trainer_slots"], "trainer_slots"),
            generator_slots=_slots(payload["generator_slots"], "generator_slots"),
            operation_key_prefix=payload["operation_key_prefix"],
            layer_groups=(
                tuple(tuple(group) for group in layer_groups)
                if layer_groups is not None
                else None
            ),
            generator_slot_offset=payload.get("generator_slot_offset", 0),
        )

    def __post_init__(self) -> None:
        if (
            not isinstance(self.operation_key_prefix, str)
            or not self.operation_key_prefix.strip()
        ):
            raise ValueError("collective operation_key_prefix is required")
        if (
            isinstance(self.generator_slot_offset, bool)
            or not isinstance(self.generator_slot_offset, int)
            or self.generator_slot_offset < 0
        ):
            raise ValueError(
                "collective generator_slot_offset must be a non-negative integer"
            )
        sharded = [
            entry.name
            for entry in self.plan.bulk
            if any(p.kind is not PlacementKind.REPLICATE for p in entry.dst_placements)
        ]
        if sharded:
            raise ValueError(
                "the vLLM collective receiver takes whole tensors, so every "
                "destination placement must be REPLICATE; "
                f"{len(sharded)} are not: {', '.join(sharded[:5])}"
            )


def _slots(value: Any, name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or not all(isinstance(slot, str) and slot for slot in value)
    ):
        raise ValueError(f"collective {name} must be a non-empty list of strings")
    if len(set(value)) != len(value):
        raise ValueError(f"collective {name} must not repeat a slot")
    return tuple(value)


def _torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported plan dtype {name!r}")
    return dtype


def _reload_lifecycle():
    try:
        from vllm.model_executor.model_loader.reload import (
            finish_reload,
            start_reload,
        )
    except ImportError as error:
        raise RuntimeError(
            "transport='nccl_m2n' needs a vLLM that exposes start_reload and "
            "finish_reload (0.33 or newer)"
        ) from error
    return start_reload, finish_reload


def worker_index(parallel_config: Any) -> int:
    """This worker's position among every worker of its vLLM deployment."""
    replica = getattr(parallel_config, "data_parallel_index", None) or 0
    return replica * parallel_config.world_size + parallel_config.rank


class VllmCollectiveLoader:
    """``Loader`` that reloads the live model from received tensors.

    Each round is one vLLM reload: ``start_reload``, one ``load_weights`` call
    per layer group, ``finish_reload``. Receive buffers exist only from the
    moment a layer group is submitted until it is installed, so peak scratch
    follows the layer groups in flight.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_config: Any,
        config: VllmCollectiveConfig,
        device: torch.device,
    ) -> None:
        self._start_reload, self._finish_reload = _reload_lifecycle()
        self._model = model
        self._model_config = model_config
        self._plan = config.plan
        self._device = device
        self._received: dict[str, torch.Tensor] = {}
        self._groups = (
            [list(group) for group in config.layer_groups]
            if config.layer_groups is not None
            else [[entry.name for entry in config.plan.bulk]]
        )
        self._misc = [entry.name for entry in config.plan.misc]
        self._specs = {
            entry.name: LocalParamSpec(
                pre=self._allocator(
                    entry.name, entry.global_shape, _torch_dtype(entry.dtype)
                )
            )
            for entry in [*config.plan.bulk, *config.plan.misc]
        }

    def _allocator(self, name: str, shape: tuple[int, ...], dtype: torch.dtype):
        def allocate(_base: Any) -> RefitCtx:
            buffer = torch.empty(shape, dtype=dtype, device=self._device)
            self._received[name] = buffer
            return RefitCtx(buf=buffer)

        return allocate

    def capture(self) -> ReshardPlan:
        return self._plan

    def parameter_names(self) -> list[str]:
        return self._plan.parameter_names()

    def local_params(self) -> dict[str, LocalParamSpec]:
        return self._specs

    def start_new_round(self, version: str) -> None:
        self._received.clear()
        with torch.no_grad():
            self._start_reload(self._model)

    def install(self, layer_group_id: int) -> None:
        self._load(self._groups[layer_group_id], f"layer group {layer_group_id}")

    def finish(self) -> None:
        self._load(self._misc, "the broadcast parameters")
        with torch.no_grad():
            self._finish_reload(self._model, self._model_config, self._device)

    def cleanup(self) -> None:
        self._received.clear()
        self._specs = {}

    def _load(self, names: Iterable[str], what: str) -> None:
        names = list(names)
        if not names:
            return
        tensors = [(name, self._received.pop(name)) for name in names]
        if self._device.type == "cuda":
            # vLLM copies asynchronously and may hold a tensor until the rest of
            # its layer arrives. Without this the allocator could hand the memory
            # to the next receive, on another stream, before that copy has run.
            stream = torch.cuda.current_stream(self._device)
            for _, tensor in tensors:
                tensor.record_stream(stream)
        with torch.no_grad():
            loaded = self._model.load_weights(tensors)
        if loaded is not None and not loaded:
            raise RuntimeError(
                f"vLLM accepted none of the {len(names)} tensor(s) in {what}; the "
                "plan's parameter names do not match this model"
            )


class VllmCollectiveReceiver:
    """One vLLM worker's membership in a collective refit group."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        vllm_config: Any,
        device: torch.device,
        model_name: str,
        config: VllmCollectiveConfig,
        server_url: str | None = None,
        rpc_timeout_seconds: float = 30.0,
        registration_ttl_seconds: int | None = None,
    ) -> None:
        parallel = vllm_config.parallel_config
        if getattr(parallel, "pipeline_parallel_size", 1) > 1:
            raise ValueError(
                "transport='nccl_m2n' does not support vLLM pipeline parallelism"
            )
        if getattr(vllm_config.model_config, "quantization", None):
            raise ValueError(
                "transport='nccl_m2n' does not support quantized vLLM models"
            )
        slot_index = config.generator_slot_offset + worker_index(parallel)
        if slot_index >= len(config.generator_slots):
            raise ValueError(
                f"vLLM worker needs generator slot {slot_index}, but the "
                f"collective declares {len(config.generator_slots)}"
            )
        slot = config.generator_slots[slot_index]

        loader = VllmCollectiveLoader(model, vllm_config.model_config, config, device)

        self._config = config
        self._group_ids = (
            range(len(config.layer_groups))
            if config.layer_groups is not None
            else range(DEFAULT_LAYER_GROUP, DEFAULT_LAYER_GROUP + 1)
        )
        self._channel = auth.with_auth(
            grpc.insecure_channel(_get_server_url(server_url))
        )
        self._rendezvous = CollectiveRendezvous(
            self._channel,
            rpc_timeout_s=rpc_timeout_seconds,
            registration_ttl_s=registration_ttl_seconds,
        )
        self._client = RefitClientGenerator(
            rendezvous=self._rendezvous,
            model_name=model_name,
            trainer_slots=list(config.trainer_slots),
            generator_slots=list(config.generator_slots),
            source_partition_count=config.plan.source_partition_count,
            slot_id=slot,
            worker_id=f"{slot}-{uuid.uuid4().hex}",
            index_in_role=slot_index,
            device=device,
            streams=(
                [torch.cuda.Stream(device=device)] if device.type == "cuda" else None
            ),
        )
        try:
            if config.layer_groups is not None:
                self._client.setup_layer_groups(
                    [list(group) for group in config.layer_groups]
                )
            self._client.initialize(loader)
            membership = self._client.compute_plan()
        except BaseException:
            self.close_after_failure()
            raise
        logger.info(
            "ModelExpress collective refit joined group=%s epoch=%s slot=%s",
            membership.group_id,
            membership.epoch,
            slot,
        )

    def receive(self, version: str) -> None:
        """Run one collective round; the live model holds ``version`` on return."""
        operation_id = self._client.create_operation(
            version, key_prefix=self._config.operation_key_prefix
        )
        self._client.start_weight_update(version, operation_id)
        for layer_group_id in self._group_ids:
            self._client.update_weights(version, layer_group_id)
        self._client.finish_weight_update(version)

    def close(self) -> None:
        try:
            self._client.cleanup()
        finally:
            self._rendezvous.close()
            self._channel.close()

    def close_after_failure(self) -> None:
        """Close while another error propagates; only a wedged abort replaces it."""
        try:
            self.close()
        except CommunicatorWedgedError:
            raise
        except Exception:
            logger.warning("failed to close the collective receiver", exc_info=True)


__all__ = [
    "VllmCollectiveConfig",
    "VllmCollectiveLoader",
    "VllmCollectiveReceiver",
    "worker_index",
]
