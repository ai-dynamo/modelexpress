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


def test_reload_model_rejects_is_checkpoint_format_false():
    """MX reloads from its own sources in checkpoint format: a caller saying
    the weights are already in kernel format is refused before anything is
    touched."""
    loader = _make_loader()
    model = nn.Linear(1, 1)
    with patch.object(loader, "_stop_serving") as stop, patch.object(
        loader, "_load_or_reload_model", return_value=model
    ) as load, pytest.raises(ValueError, match="is_checkpoint_format=False"):
        loader.reload_model(
            MagicMock(), MagicMock(), model, is_checkpoint_format=False
        )
    stop.assert_not_called()
    load.assert_not_called()


@pytest.fixture
def mx_format_registered(monkeypatch):
    """Register `mx` straight to MxModelLoader, as the plugin does."""
    import vllm.model_executor.model_loader as model_loader

    monkeypatch.setitem(
        model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "mx", loader_mod.MxModelLoader
    )


def test_fresh_loader_reload_rebinds_model(binding_registry, mx_format_registered):
    """vLLM's reload_weights() builds a fresh loader when the bound one is not
    of the registered class. The fresh MxModelLoader publishes the reloaded
    source, so it must receive the next on_sleep."""
    model = nn.Linear(1, 1)
    previous = object()
    binding_registry[model] = previous
    fresh = _make_loader()
    with patch.object(fresh, "_stop_serving"), patch.object(
        fresh, "_load_or_reload_model", return_value=model
    ):
        fresh.reload_model(MagicMock(), MagicMock(), model, is_checkpoint_format=True)
    assert binding_registry.get(model) is fresh


def test_second_mx_loader_reload_replaces_first(binding_registry, mx_format_registered):
    first, second = _make_loader(), _make_loader()
    model = nn.Linear(1, 1)
    with patch.object(first, "_load_or_reload_model", return_value=model):
        first.load_model(MagicMock(), MagicMock())
    assert binding_registry.get(model) is first
    with patch.object(second, "_stop_serving"), patch.object(
        second, "_load_or_reload_model", return_value=model
    ):
        second.reload_model(MagicMock(), MagicMock(), model)
    assert binding_registry.get(model) is second


def test_reload_under_in_tree_wrapper_keeps_wrapper_bound(
    binding_registry, monkeypatch
):
    """With `modelexpress` registered to vLLM's in-tree wrapper, the wrapper
    forwards reload_model to MX and must stay the bound loader."""
    import vllm.model_executor.model_loader as model_loader

    class InTreeWrapper(loader_mod.BaseModelLoader):
        pass

    monkeypatch.setitem(
        model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "modelexpress", InTreeWrapper
    )
    model = nn.Linear(1, 1)
    wrapper = object()
    binding_registry[model] = wrapper
    inner = _make_loader()
    inner.load_config.load_format = "modelexpress"
    with patch.object(inner, "_stop_serving"), patch.object(
        inner, "_load_or_reload_model", return_value=model
    ):
        inner.reload_model(MagicMock(), MagicMock(), model)
    assert binding_registry.get(model) is wrapper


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
