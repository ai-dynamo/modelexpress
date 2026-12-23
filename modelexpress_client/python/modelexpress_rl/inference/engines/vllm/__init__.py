# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM generator integration."""

from __future__ import annotations

import logging

from modelexpress import envs
from modelexpress_rl import envs as rl_envs

from ...adapter import GeneratorEngineContext
from ...plan import WeightSource
from ...runtime import EngineRuntime, FullTensorEngineCapability
from .context import VllmGeneratorContext

logger = logging.getLogger(__name__)


def _create_installer(*, source_order: tuple[WeightSource, ...], **kwargs):
    if WeightSource.TRAINER in source_order and rl_envs.MX_REFIT_VLLM_ENABLE_LOAD_PLAN:
        from .load_plan import _LoadPlanDirectInstaller, _LoadPlanUnavailable

        try:
            installer = _LoadPlanDirectInstaller(**kwargs)
        except _LoadPlanUnavailable as error:
            logger.info("Using LazyWeight and layerwise reload: %s", error)
        else:
            logger.info("Using vLLM Load Plan and direct reload")
            return installer

    from .layerwise import _LazyWeightLayerwiseInstaller

    return _LazyWeightLayerwiseInstaller(**kwargs)


def _create_vllm_engine_runtime(
    engine_context: GeneratorEngineContext,
    *,
    source_order: tuple[WeightSource, ...],
) -> EngineRuntime:
    if not isinstance(engine_context, VllmGeneratorContext):
        raise TypeError("VLLM requires a VllmGeneratorContext")

    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig

    from modelexpress.engines.vllm.adapter import VllmAdapter
    from modelexpress.engines.vllm.loader import get_model_loader

    model = engine_context.model
    vllm_config = engine_context.vllm_config
    model_config = vllm_config.model_config
    if not isinstance(model, Module):
        raise TypeError("vLLM engine context model must be a torch Module")
    if not isinstance(vllm_config, VllmConfig):
        raise TypeError("vLLM engine context vllm_config must be a VllmConfig")
    if not isinstance(model_config, ModelConfig):
        raise TypeError("vLLM engine context model_config must be a ModelConfig")
    engine = VllmAdapter(vllm_config, model_config)
    loader = get_model_loader(engine.get_device_id())
    runtime_tensors = (
        loader.tensors
        if loader is not None and loader.tensors and loader.nixl_manager is not None
        else None
    )

    installer = _create_installer(
        source_order=source_order,
        model=model,
        vllm_config=vllm_config,
        model_config=model_config,
        device=engine.get_target_device(),
        convert_native_to_hf=engine_context.convert_native_to_hf,
        runtime_tensors=runtime_tensors,
    )

    def build_identity(version_id: str):
        identity = engine.build_identity()
        identity.revision = version_id
        return identity

    def unpublish_runtime_tensors() -> None:
        if loader is not None:
            loader.unpublish_runtime_tensors()

    def publish_runtime_tensors(version_id: str) -> None:
        if loader is not None:
            loader.publish_runtime_tensors(version_id)

    return EngineRuntime(
        model_name=envs.MX_MODEL_NAME_OVERRIDE or vllm_config.model_config.model,
        installer=installer,
        full_tensor=FullTensorEngineCapability(
            device_id=engine.get_device_id(),
            device=engine.get_target_device(),
            worker_rank=engine.get_worker_rank(),
            capture_layout=installer.capture,
            runtime_tensors=runtime_tensors,
            source_worker_id=(
                loader.worker_id if runtime_tensors is not None else None
            ),
            unpublish_runtime_tensors=unpublish_runtime_tensors,
            publish_runtime_tensors=publish_runtime_tensors,
            build_identity=build_identity,
            nixl_manager=loader.nixl_manager if loader is not None else None,
            generator_fingerprint=lambda: installer.capture_generator_fingerprint(),
            trainer_update_method=installer.trainer_update_method,
        ),
    )


__all__ = ["VllmGeneratorContext"]
