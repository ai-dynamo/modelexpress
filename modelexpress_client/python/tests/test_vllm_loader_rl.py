# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RL policy selection for the shared vLLM loader."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from modelexpress_rl.inference.engines.vllm.loader import RLMxModelLoader
from modelexpress_rl.inference.load_strategy import RLLoadStrategyChain


def test_rl_loader_runs_rl_chain():
    loader = object.__new__(RLMxModelLoader)
    model, ctx = MagicMock(), MagicMock()

    with patch(
        "modelexpress_rl.inference.engines.vllm.loader.RLLoadStrategyChain.run",
        return_value=model,
    ) as run:
        assert loader._run_load_strategy_chain(model, ctx) is model

    run.assert_called_once_with(model, ctx)


def test_rl_loader_defers_download():
    loader = object.__new__(RLMxModelLoader)
    with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as default:
        assert loader.download_model(MagicMock()) is None
    default.assert_not_called()


def test_rl_drafter_loads_through_the_shared_draft_pass():
    loader = object.__new__(RLMxModelLoader)
    vllm_config = MagicMock()
    model_config = MagicMock(dtype=MagicMock(), runner_type="draft")

    class _Stop(Exception):
        pass

    with patch(
        "modelexpress.engines.vllm.loader.build_vllm_load_context",
        side_effect=_Stop,
    ) as build_context, pytest.raises(_Stop):
        loader.load_model(vllm_config, model_config)

    build_context.assert_called_once_with(vllm_config, model_config)


def _speculative_vllm_config(pp_size, draft_load_format=None):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(runner_type="draft"),
            draft_load_config=(
                None
                if draft_load_format is None
                else SimpleNamespace(load_format=draft_load_format)
            ),
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )


@pytest.mark.parametrize("runner_type", ["generate", "draft"])
@pytest.mark.parametrize("draft_load_format", [None, "mx"])
def test_rl_loader_rejects_mx_draft_with_pipeline_parallelism(
    runner_type, draft_load_format
):
    loader = object.__new__(RLMxModelLoader)
    vllm_config = _speculative_vllm_config(2, draft_load_format)
    model_config = MagicMock(runner_type=runner_type)

    with patch(
        "modelexpress.engines.vllm.loader.build_vllm_load_context"
    ) as build_context, pytest.raises(ValueError, match="pipeline_parallel_size=2"):
        loader.load_model(vllm_config, model_config)

    build_context.assert_not_called()


@pytest.mark.parametrize(
    ("pp_size", "draft_load_format"), [(1, None), (2, "dummy")]
)
def test_rl_loader_allows_draft_without_pipeline_parallel_mx_pass(
    pp_size, draft_load_format
):
    loader = object.__new__(RLMxModelLoader)
    vllm_config = _speculative_vllm_config(pp_size, draft_load_format)
    model_config = MagicMock(runner_type="generate")

    class _Stop(Exception):
        pass

    with patch(
        "modelexpress.engines.vllm.loader.build_vllm_load_context",
        side_effect=_Stop,
    ) as build_context, pytest.raises(_Stop):
        loader.load_model(vllm_config, model_config)

    build_context.assert_called_once_with(vllm_config, model_config)


@pytest.mark.parametrize("draft_model", ["test-model", "separate-draft"])
def test_rl_draft_keeps_its_own_p2p_session_after_desired_version_load(
    monkeypatch, mock_accelerator_backend_cls, draft_model,
):
    from modelexpress.engines.vllm import adapter, loader as loader_mod

    monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", "rl-target")
    monkeypatch.setattr(loader_mod, "_loader_registry", {})
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    monkeypatch.setattr(adapter, "accelerator_backend_for", lambda device: backend)
    monkeypatch.setattr(adapter, "create_metadata_client", MagicMock())
    target_config = SimpleNamespace(
        model="test-model",
        model_weights=None,
        dtype=torch.float32,
        quantization=None,
        revision="checkpoint-revision",
        runner_type="generate",
        enable_sleep_mode=False,
    )
    draft_config = SimpleNamespace(
        **{**vars(target_config), "runner_type": "draft", "model": draft_model}
    )
    vllm_config = SimpleNamespace(
        model_config=target_config,
        load_config=SimpleNamespace(load_format="modelexpress", device="cpu:0"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, rank=0),
        speculative_config=SimpleNamespace(
            target_model_config=target_config,
            draft_model_config=draft_config,
            draft_load_config=None,
        )
    )

    main_loader = RLMxModelLoader(vllm_config.load_config)
    draft_loader = RLMxModelLoader(vllm_config.load_config)

    def run_chain(model, ctx):
        ctx.identity.revision = "desired-version"
        ctx.nixl_manager = MagicMock()
        return model

    with (
        patch.object(loader_mod, "install_vllm_cache_artifacts"),
        patch.object(loader_mod, "initialize_model", return_value=MagicMock()),
        patch.object(RLLoadStrategyChain, "run", side_effect=run_chain),
        patch.object(loader_mod, "schedule_vllm_cache_artifact_publish"),
    ):
        main_loader.load_model(vllm_config, target_config)
        draft_loader.load_model(vllm_config, draft_config)

    main_ctx, draft_ctx = main_loader._ctx, draft_loader._ctx
    assert main_ctx.identity.revision == draft_ctx.identity.revision == "desired-version"
    assert main_ctx.checkpoint_identity.revision == "checkpoint-revision"
    assert draft_ctx.version_model_name == main_ctx.identity.model_name == "rl-target"
    assert draft_ctx.identity.model_name == (
        "rl-target" if draft_model == "test-model" else draft_model
    )
    assert draft_ctx.identity != main_ctx.identity
    assert draft_ctx.nixl_manager is not main_ctx.nixl_manager
    assert loader_mod.get_model_loader(0, "draft") is draft_loader

    with (
        patch.object(loader_mod, "drain_tensor_readers") as drain,
        patch.object(loader_mod, "unpublish_metadata") as withdraw,
        patch.object(loader_mod, "publish_metadata") as publish,
    ):
        drain.side_effect = [None, TimeoutError("draft readers")]
        with pytest.raises(TimeoutError, match="draft readers"):
            main_loader.unpublish_runtime_tensors()
        withdraw.assert_called_once_with(main_ctx)
        publish.assert_called_once_with(main_ctx)
        drain.side_effect = None
        withdraw.reset_mock()
        publish.reset_mock()
        main_loader.unpublish_runtime_tensors()
        main_loader.publish_runtime_tensors("next-version")
        assert withdraw.call_args_list == publish.call_args_list == [call(main_ctx), call(draft_ctx)]
        assert main_ctx.identity.revision == draft_ctx.identity.revision == "next-version"
        assert draft_ctx.identity.extra_parameters["draft_checkpoint_revision"] == "checkpoint-revision"


def test_rl_log_emits_once_when_vllm_handler_arrives_late(monkeypatch):
    from modelexpress_rl.inference.engines import configure_engine_logging

    vllm_logger = logging.getLogger("vllm")
    mx_logger = logging.getLogger("modelexpress")
    rl_logger = logging.getLogger("modelexpress_rl")
    handler = logging.Handler()
    handler.emit = MagicMock()
    old_vllm_handlers = list(vllm_logger.handlers)
    old_vllm_level = vllm_logger.level
    old_mx_handlers = list(mx_logger.handlers)
    old_mx_level = mx_logger.level
    old_mx_propagate = mx_logger.propagate
    old_rl_handlers = list(rl_logger.handlers)
    old_rl_level = rl_logger.level
    monkeypatch.delenv("MODEL_EXPRESS_LOG_LEVEL", raising=False)
    try:
        vllm_logger.handlers.clear()
        vllm_logger.setLevel(logging.DEBUG)
        mx_logger.handlers.clear()
        mx_logger.setLevel(logging.NOTSET)
        mx_logger.propagate = False
        rl_logger.handlers.clear()
        rl_logger.setLevel(logging.NOTSET)

        configure_engine_logging("vllm")
        vllm_logger.addHandler(handler)
        configure_engine_logging("vllm")
        configure_engine_logging("vllm")
        logging.getLogger("modelexpress_rl.inference.session").info("RL ready")

        handler.emit.assert_called_once()
        assert handler.emit.call_args.args[0].getMessage() == "RL ready"
    finally:
        vllm_logger.handlers[:] = old_vllm_handlers
        vllm_logger.setLevel(old_vllm_level)
        mx_logger.handlers[:] = old_mx_handlers
        mx_logger.setLevel(old_mx_level)
        mx_logger.propagate = old_mx_propagate
        rl_logger.handlers[:] = old_rl_handlers
        rl_logger.setLevel(old_rl_level)


@pytest.mark.parametrize("policy, uses_rl", [("INFERENCE", False), ("RL", True)])
def test_plugin_registers_rl_loader_only_for_rl_policy(monkeypatch, policy, uses_rl):
    from modelexpress.engines.vllm.loader import MxModelLoader
    from modelexpress_rl.inference.engines.vllm import registration
    from vllm.model_executor import model_loader

    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", policy)
    registry = {"modelexpress": MxModelLoader, "mx": MxModelLoader}
    monkeypatch.setattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", registry, raising=False)
    monkeypatch.setattr(registration, "register_modelexpress", lambda: None)
    monkeypatch.setattr(registration, "register_plugin_weight_transfer_engine", lambda: None)
    registration.register()

    expected = RLMxModelLoader if uses_rl else MxModelLoader
    assert registry == {"modelexpress": expected, "mx": expected}


@pytest.mark.parametrize(
    "old_entry",
    [
        ("modelexpress_rl.inference.engines.vllm.weight_transfer_engine", "OldEngine"),
        ("vllm.distributed.weight_transfer.native", "NativeEngine"),
    ],
)
def test_plugin_preserves_weight_transfer_entry_and_is_idempotent(monkeypatch, old_entry):
    from modelexpress_rl.inference.engines.vllm import registration
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    registry = {
        "modelexpress": old_entry,
        "other": ("other.engine", "OtherEngine"),
    }
    monkeypatch.setattr(WeightTransferEngineFactory, "_registry", registry)
    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", "INFERENCE")
    monkeypatch.setattr(registration, "register_modelexpress", lambda: None)
    monkeypatch.setattr(registration, "configure_engine_logging", lambda engine: None)

    registration.register()
    registration.register()

    assert registry["modelexpress"] is old_entry
    assert registry["other"] == ("other.engine", "OtherEngine")


def test_plugin_registers_missing_weight_transfer_entry_once(monkeypatch):
    from modelexpress_rl.inference.engines.vllm import registration
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    monkeypatch.setattr(WeightTransferEngineFactory, "_registry", {})
    registration.register_plugin_weight_transfer_engine()
    entry = WeightTransferEngineFactory._registry["modelexpress"]
    registration.register_plugin_weight_transfer_engine()
    assert WeightTransferEngineFactory._registry["modelexpress"] is entry
