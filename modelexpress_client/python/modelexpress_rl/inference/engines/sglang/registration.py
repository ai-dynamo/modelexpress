# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed SGLang plugin for ModelExpress RL."""

from modelexpress import envs

from ...plan import WeightSource
from .. import configure_engine_logging
from . import _generator_config, get_modelexpress_generator

_registered = False


def _initialize_trainer_receiver(_result, runner) -> None:
    if _generator_config(runner).get("weight_source") != WeightSource.TRAINER.value:
        return
    # SGLang uses this slot for both the first update and scheduler shutdown.
    runner.weight_updater._modelexpress.generator = get_modelexpress_generator(runner)


def register() -> None:
    """Initialize trainer receivers independently of the initial weight loader."""
    global _registered
    configure_engine_logging("sglang")
    if _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.init_weight_updater",
        _initialize_trainer_receiver,
        hook_type=HookType.AFTER,
    )
    if envs.MX_LOAD_STRATEGY_CHAIN == "RL":
        from .loader import RLMxModelLoader

        HookRegistry.register(
            "modelexpress.engines.sglang.loader.MxModelLoader",
            RLMxModelLoader,
            hook_type=HookType.REPLACE,
        )
    _registered = True
