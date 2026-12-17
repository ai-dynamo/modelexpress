# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang installs the RL loader through its replacement hook."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.nn as nn

from modelexpress_rl.inference.engines.sglang.loader import RLMxModelLoader
from tests.test_sglang_loader import (
    _device_config,
    _load_config,
    _model_config,
)


@pytest.mark.parametrize("chain", ["INFERENCE", "RL"])
def test_only_rl_loader_requires_hook_registry(monkeypatch, chain):
    from modelexpress_rl.inference.engines.sglang import registration

    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", None)
    monkeypatch.setattr(registration, "_registered", False)
    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", chain)
    if chain == "RL":
        with pytest.raises(ModuleNotFoundError):
            registration.register()
    else:
        registration.register()
    assert not registration._registered


@pytest.mark.parametrize("chain", ["INFERENCE", "RL"])
@pytest.mark.parametrize("has_updater", [True, False])
def test_register_replaces_base_loader_only_for_rl(monkeypatch, chain, has_updater):
    from modelexpress_rl.inference.engines.sglang import registration

    calls = []
    for name in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    runner = ModuleType("sglang.srt.model_executor.model_runner")
    runner.ModelRunner = SimpleNamespace()
    if has_updater:
        runner.ModelRunner.init_weight_updater = Mock()
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    hooks = ModuleType("sglang.srt.plugins.hook_registry")
    hooks.HookType = type("HookType", (), {"REPLACE": "replace", "AFTER": "after"})
    hooks.HookRegistry = type(
        "HookRegistry",
        (),
        {"register": staticmethod(lambda *args, **kwargs: calls.append((args, kwargs)))},
    )
    monkeypatch.setitem(sys.modules, hooks.__name__, hooks)
    monkeypatch.setattr(registration, "_registered", False)
    monkeypatch.setattr(registration, "configure_engine_logging", lambda engine: None)

    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", chain)
    registration.register()
    registration.register()
    if has_updater:
        assert calls.pop(0) == (
            (
                "sglang.srt.model_executor.model_runner.ModelRunner.init_weight_updater",
                registration._initialize_trainer_receiver,
            ),
            {"hook_type": hooks.HookType.AFTER},
        )
    if chain == "RL":
        assert calls.pop() == (
            ("modelexpress.engines.sglang.loader.MxModelLoader", RLMxModelLoader),
            {"hook_type": hooks.HookType.REPLACE},
        )
    assert not calls


@pytest.mark.parametrize("config", [None, {}, {"weight_source": "OBJECT_STORAGE"}])
def test_startup_skips_non_trainer_sources(monkeypatch, config):
    from modelexpress_rl.inference.engines.sglang import registration

    factory = Mock()
    monkeypatch.setattr(registration, "get_modelexpress_generator", factory)
    runner = SimpleNamespace(server_args=SimpleNamespace(modelexpress_config=config))
    registration._initialize_trainer_receiver(None, runner)
    factory.assert_not_called()


def test_startup_caches_trainer_client_for_update_and_shutdown(monkeypatch):
    from modelexpress_rl.inference.client import ModelExpressGeneratorClient
    from modelexpress_rl.inference.engines.sglang import registration

    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    state = SimpleNamespace(generator=None)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(modelexpress_config='{"weight_source":"TRAINER"}'),
        weight_updater=SimpleNamespace(_modelexpress=state),
    )
    registration._initialize_trainer_receiver(None, runner)
    assert state.generator is initialize.return_value
    assert registration.get_modelexpress_generator(runner) is state.generator
    initialize.assert_called_once()


def test_sglang_rl_chain_rejects_draft(monkeypatch):
    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", "RL")
    loader = RLMxModelLoader(_load_config(modelexpress_transport="nixl"))
    with pytest.raises(ValueError, match="speculative draft"):
        loader.load_model(
            model=nn.Linear(2, 2),
            model_config=_model_config(is_draft_model=True),
            device_config=_device_config(),
        )
