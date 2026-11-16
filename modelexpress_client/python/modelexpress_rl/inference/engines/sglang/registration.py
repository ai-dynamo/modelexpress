# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed SGLang plugin for ModelExpress RL."""

from importlib import import_module

from modelexpress import envs

from ...plan import WeightSource
from .. import configure_engine_logging
from . import _generator_config, get_modelexpress_generator

_registered = False


def _initialize_trainer_receiver(_result, runner) -> None:
    if _generator_config(runner).get("weight_source") != WeightSource.TRAINER.value:
        return
    # Only the target runner receives trainer updates.
    if getattr(runner, "is_draft_worker", False):
        return
    # SGLang uses this slot for both the first update and scheduler shutdown.
    state = runner.weight_updater._modelexpress
    if state.generator is None:
        state.generator = get_modelexpress_generator(runner)


def _hook_registry(*, required: bool):
    try:
        return import_module("sglang.srt.plugins.hook_registry")
    except ModuleNotFoundError:
        if required:
            raise
        return None


def _register_trainer_receiver(hooks) -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    if hasattr(ModelRunner, "init_weight_updater"):
        hooks.HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.init_weight_updater",
            _initialize_trainer_receiver,
            hook_type=hooks.HookType.AFTER,
        )


def _register_rl_loader(hooks) -> None:
    from .loader import RLMxModelLoader

    hooks.HookRegistry.register(
        "modelexpress.engines.sglang.loader.MxModelLoader",
        RLMxModelLoader,
        hook_type=hooks.HookType.REPLACE,
    )


def register() -> None:
    """Trainer refit works with any initial loader. Only RL replaces the loader."""
    global _registered
    configure_engine_logging("sglang")
    if _registered:
        return

    use_rl_loader = envs.MX_LOAD_STRATEGY_CHAIN == "RL"
    hooks = _hook_registry(required=use_rl_loader)
    if hooks is None:
        return

    _register_trainer_receiver(hooks)
    if use_rl_loader:
        _register_rl_loader(hooks)
    _registered = True
