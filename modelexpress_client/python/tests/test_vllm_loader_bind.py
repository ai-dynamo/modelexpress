# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MxModelLoader binds itself to the model it loads.

A vLLM containing vllm-project/vllm#57011 finds a model's loader through
base_loader.bind_model_loader/get_bound_model_loader and calls on_sleep,
on_wake_up and reload_model on it. BaseModelLoader.load_model binds, but
MxModelLoader overrides load_model, so the "mx" load format must bind itself.
These tests stub vLLM's binding registry with the same shape as upstream's
(a WeakKeyDictionary keyed by model) and drive the hooks the way the worker does.
"""

import sys
import weakref
from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn

from modelexpress.engines.vllm import loader as loader_mod

BASE_LOADER = "vllm.model_executor.model_loader.base_loader"


@pytest.fixture
def binding_registry():
    """Install upstream-shaped bind/get helpers on vLLM's base_loader module."""
    registry: "weakref.WeakKeyDictionary[nn.Module, object]" = weakref.WeakKeyDictionary()
    module = sys.modules[BASE_LOADER]
    with patch.object(
        module, "bind_model_loader",
        lambda model, loader: registry.__setitem__(model, loader), create=True,
    ), patch.object(
        module, "get_bound_model_loader", lambda model: registry.get(model), create=True,
    ):
        yield registry


def _make_loader():
    with patch("modelexpress.engines.vllm.loader.DefaultModelLoader"):
        load_config = MagicMock()
        load_config.load_format = "mx"
        load_config.device = None
        return loader_mod.MxModelLoader(load_config)


def test_load_model_binds_loader_to_model(binding_registry):
    loader = _make_loader()
    model = nn.Linear(1, 1)
    with patch.object(loader, "_load_or_reload_model", return_value=model):
        assert loader.load_model(MagicMock(), MagicMock()) is model
    assert binding_registry.get(model) is loader


def test_bound_loader_receives_worker_sleep_wake_reload(binding_registry):
    """Drive the hooks as Worker.sleep/wake_up/reload_weights do."""
    loader = _make_loader()
    model = nn.Linear(1, 1)
    with patch.object(loader, "_load_or_reload_model", return_value=model):
        loader.load_model(MagicMock(), MagicMock())

    bound = binding_registry.get(model)
    assert bound is not None
    with patch.object(loader, "_stop_serving") as stop, patch.object(
        loader, "_load_or_reload_model", return_value=model
    ) as load:
        bound.on_sleep(1)
        assert stop.call_count == 1
        assert loader._last_sleep_level == 1
        bound.on_wake_up(["weights"])
        assert loader._last_sleep_level is None
        # vLLM's reload_weights() passes is_checkpoint_format by keyword.
        bound.reload_model(
            MagicMock(), MagicMock(), model, is_checkpoint_format=True
        )
        assert load.call_count == 1


def test_reload_model_accepts_is_checkpoint_format_false():
    loader = _make_loader()
    model = nn.Linear(1, 1)
    with patch.object(loader, "_stop_serving"), patch.object(
        loader, "_load_or_reload_model", return_value=model
    ):
        assert loader.reload_model(
            MagicMock(), MagicMock(), model, is_checkpoint_format=False
        ) is model


def test_bind_is_noop_when_vllm_has_no_binding_api():
    """Older vLLM has no bind_model_loader: load_model must still work."""
    loader = _make_loader()
    model = nn.Linear(1, 1)
    module = sys.modules[BASE_LOADER]
    saved = module.__dict__.pop("bind_model_loader", None)
    try:
        spec_module = type(sys)("base_loader_old")  # no bind_model_loader attribute
        with patch.dict(sys.modules, {BASE_LOADER: spec_module}), patch.object(
            loader, "_load_or_reload_model", return_value=model
        ):
            assert loader.load_model(MagicMock(), MagicMock()) is model
    finally:
        if saved is not None:
            module.bind_model_loader = saved
