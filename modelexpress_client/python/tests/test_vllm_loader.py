# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for tensor utilities, metadata publishing, and loading strategies."""

import logging
import logging.handlers
import os
import sys
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch, call

import grpc
import pytest
import torch
import torch.nn as nn

from modelexpress import p2p_pb2
from modelexpress.accelerators import CudaAcceleratorBackend
from modelexpress.adapter import EngineAdapter, StrategyFailed, StrategyRecoveryError
from modelexpress.load_strategy import _strategy_phases
from modelexpress.load_strategy.context import LoadResult
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress.types import TensorDescriptor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_loader():
    """Return an MxModelLoader with a fresh mock MxClient."""
    with patch("modelexpress.engines.vllm.loader.DefaultModelLoader"):
        load_config = MagicMock()
        load_config.load_format = "mx"
        load_config.device = None
        from modelexpress.engines.vllm.loader import MxModelLoader
        loader = MxModelLoader(load_config)
    loader._mx_client = MagicMock()
    return loader


def test_get_model_loader_returns_completed_inference_loader():
    from modelexpress.engines.vllm import loader as loader_mod

    loader = _make_loader()
    ctx = _make_load_context(device_id=3)
    loader._ctx = ctx
    loader_mod._loader_registry[3] = loader
    try:
        assert loader_mod.get_model_loader(3) is loader
    finally:
        loader_mod._loader_registry.pop(3, None)


def test_get_model_loader_returns_none_for_unknown_device():
    from modelexpress.engines.vllm import loader as loader_mod

    loader_mod._loader_registry.pop(99, None)
    assert loader_mod.get_model_loader(99) is None


def test_model_loader_owns_runtime_tensor_publication(monkeypatch):
    from modelexpress.engines.vllm import loader as loader_mod

    loader = _make_loader()
    ctx = _make_load_context(device_id=3)
    loader._ctx = ctx
    events = []
    monkeypatch.setattr(
        loader_mod,
        "drain_tensor_readers",
        lambda received, *, timeout: events.append(
            ("drain", received, timeout)
        ),
    )
    monkeypatch.setattr(
        loader_mod,
        "unpublish_metadata",
        lambda received: events.append(("unpublish", received)),
    )
    monkeypatch.setattr(
        loader_mod,
        "publish_metadata",
        lambda received: events.append(("publish", received)),
    )

    loader.unpublish_runtime_tensors()
    loader.publish_runtime_tensors("version-a")

    assert events == [
        ("drain", ctx, 900),
        ("unpublish", ctx),
        ("publish", ctx),
    ]
    assert ctx.identity.revision == "version-a"


def test_model_loader_keeps_source_published_when_reader_drain_times_out(
    monkeypatch,
):
    from modelexpress.engines.vllm import loader as loader_mod

    loader = _make_loader()
    loader._ctx = _make_load_context(device_id=3)
    unpublish = MagicMock()
    monkeypatch.setattr(loader_mod, "unpublish_metadata", unpublish)
    monkeypatch.setattr(
        loader_mod,
        "drain_tensor_readers",
        MagicMock(side_effect=TimeoutError("active readers")),
    )

    with pytest.raises(TimeoutError, match="active readers"):
        loader.unpublish_runtime_tensors()

    unpublish.assert_not_called()


def _make_identity(model_name="test-model"):
    # Realistic identity: unquantized weights with dtype set, matching every
    # production vLLM/SGLang/TRT-LLM publish path. The accelerator gate treats
    # an unset dtype as unknown and fails closed for cross-family weights.
    return p2p_pb2.SourceIdentity(
        model_name=model_name, quantization="", dtype="bfloat16"
    )


def _make_worker(rank=0, n_tensors=3):
    tensors = [
        p2p_pb2.TensorDescriptor(name=f"t{i}", addr=0x1000 + i, size=1024, device_id=rank, dtype="bfloat16")
        for i in range(n_tensors)
    ]
    return p2p_pb2.WorkerMetadata(
        worker_rank=rank, tensors=tensors, status=p2p_pb2.SOURCE_STATUS_READY
    )


def _make_instance_ref(mx_source_id="abc123def456abcd", worker_id="inst-1", model_name="test-model", worker_rank=0):
    return p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id,
        worker_id=worker_id,
        model_name=model_name,
        worker_rank=worker_rank,
    )


class _IdentitySelector:
    """Deterministic passthrough selector: preserves input candidate order.

    Replaces the old ``random.shuffle`` no-op patch so candidate ordering is
    stable for assertions that depend on attempt order.
    """

    name = "random"

    def order(self, candidates, context):
        return list(candidates)


class _FakeAdapter(EngineAdapter):
    def build_identity(self):
        return _make_identity()

    def get_worker_rank(self) -> int:
        return 0

    def get_device_id(self) -> int:
        return 0

    def discover_tensors(self, result: LoadResult):
        return {}

    def after_weight_iter_load(self, result: LoadResult):
        return result

    def after_native_load(self, result: LoadResult):
        return result

    def apply_weight_iter(self, result: LoadResult, weights_iter):
        if result.model is not None:
            result.model.load_weights(weights_iter)
        return result

    def load_via_native(self, result: LoadResult):
        if result.model is not None:
            result.model.load_weights([])
        return result

    def reinit_for_retry(self, result: LoadResult):
        return result


def _make_metadata_resp(found=True, rank=0, mx_source_id="abc123def456abcd", worker_id="inst-1"):
    worker = _make_worker(rank=rank) if found else None
    return p2p_pb2.GetMetadataResponse(
        found=found,
        worker=worker,
        mx_source_id=mx_source_id,
        worker_id=worker_id,
    )


def _model_config(**overrides):
    values = dict(
        model="test-model", model_weights=None, dtype=torch.float32,
        quantization=None, revision=None, runner_type="generate",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _make_load_context(**overrides):
    """Return a LoadContext with mocked dependencies."""
    from modelexpress.load_strategy import LoadContext
    defaults = dict(
        model_config=_model_config(),
        load_config=MagicMock(),
        target_device=torch.device("cpu"),
        global_rank=0,
        worker_rank=0,
        local_rank=0,
        device_id=0,
        identity=_make_identity(),
        mx_client=MagicMock(),
        worker_id="test-worker",
        adapter=_FakeAdapter(),
    )
    defaults.update(overrides)
    return LoadContext(**defaults)


def test_initial_load_uses_inference_chain_by_default(monkeypatch):
    from modelexpress.load_strategy import run_load_strategy_chain

    monkeypatch.delenv("MX_LOAD_STRATEGY_CHAIN", raising=False)
    model = MagicMock()
    ctx = _make_load_context()

    with patch(
        "modelexpress.load_strategy.LoadStrategyChain.run",
        return_value=model,
    ) as inference_run:
        assert run_load_strategy_chain(model, ctx) is model

    inference_run.assert_called_once_with(model, ctx)




def test_initial_load_rejects_unsupported_policy(monkeypatch):
    from modelexpress.load_strategy import run_load_strategy_chain

    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", "unknown")

    with pytest.raises(ValueError, match="requires its engine integration plugin"):
        run_load_strategy_chain(MagicMock(), _make_load_context())


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status_code: grpc.StatusCode, details: str):
        super().__init__()
        self._status_code = status_code
        self._details = details

    def code(self):
        return self._status_code

    def details(self):
        return self._details

    def __str__(self):
        return self._details


# ---------------------------------------------------------------------------
# collect_module_tensors (tensor_utils)
# ---------------------------------------------------------------------------


class TestCollectModuleTensors:
    """Tests for the collect_module_tensors helper."""

    def test_empty_model(self):
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Module()
        result = collect_module_tensors(model)
        assert result == {}

    def test_cpu_only_model(self):
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Linear(4, 2, bias=False)
        result = collect_module_tensors(model)
        assert result == {}

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_model(self):
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Linear(4, 2, bias=True).cuda()
        result = collect_module_tensors(model)
        assert len(result) == 2  # weight + bias
        assert "weight" in result
        assert "bias" in result
        for t in result.values():
            assert t.is_cuda

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_skips_non_contiguous(self):
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Module()
        model.weight = nn.Parameter(torch.randn(4, 3, device="cuda"))
        model.weight_t = model.weight.data.T
        assert not model.weight_t.is_contiguous()

        result = collect_module_tensors(model)
        assert "weight" in result
        assert "weight_t" not in result

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_deduplicate_tied_weights(self):
        """Tied weights (same data_ptr) should only be registered once."""
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Module()
        shared = nn.Parameter(torch.randn(4, 3, device="cuda"))
        embed = nn.Module()
        embed.weight = shared
        head = nn.Module()
        head.weight = shared
        model.embed_tokens = embed
        model.lm_head = head

        result = collect_module_tensors(model)
        ptrs = [t.data_ptr() for t in result.values()]
        assert len(ptrs) == len(set(ptrs)), "duplicate data_ptr found in result"
        assert len(result) == 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_deduplicate_bare_attr_alias(self):
        """A bare tensor attr sharing data_ptr with a parameter is skipped."""
        from modelexpress.tensor_utils import collect_module_tensors

        model = nn.Module()
        model.weight = nn.Parameter(torch.randn(4, 3, device="cuda"))
        model.__dict__["w_alias"] = model.weight.data

        result = collect_module_tensors(model)
        assert "weight" in result
        assert "w_alias" not in result
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Abstract method completeness
# ---------------------------------------------------------------------------


class TestAbstractMethodCompleteness:
    def test_instantiation_succeeds(self):
        assert _make_loader() is not None

    def test_no_remaining_abstract_methods(self):
        from modelexpress.engines.vllm.loader import MxModelLoader
        remaining = getattr(MxModelLoader, "__abstractmethods__", frozenset())
        assert remaining == frozenset()

    def test_download_model_delegates(self):
        loader = _make_loader()
        cfg = MagicMock()
        with patch.dict("os.environ", {}, clear=True):
            with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as mock_cls:
                loader.download_model(cfg)
                mock_cls.return_value.download_model.assert_called_once_with(cfg)

    def test_download_model_defers_without_shared_storage(self):
        """A full pre-download here would pull weights before P2P gets a turn."""
        loader = _make_loader()
        cfg = MagicMock()
        env = {
            "MODEL_EXPRESS_NO_SHARED_STORAGE": "1",
            "MODEL_EXPRESS_URL": "http://mx:8001",
        }
        with patch.dict("os.environ", env, clear=True):
            with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as mock_cls:
                loader.download_model(cfg)
                mock_cls.return_value.download_model.assert_not_called()


    @pytest.mark.parametrize(
        "env, expected",
        [({}, "auto"), ({"MX_COLD_START_FORMAT": " SafeTensors "}, "safetensors")],
    )
    def test_disk_paths_use_cold_start_format(self, env, expected):
        """download_model and load_weights build DefaultModelLoader with MX_COLD_START_FORMAT."""
        loader = _make_loader()
        original = loader.load_config.load_format
        with patch.dict("os.environ", env, clear=True):
            with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as mock_cls:
                loader.download_model(MagicMock())
                loader.load_weights(MagicMock(), MagicMock())
        assert [c.args[0].load_format for c in mock_cls.call_args_list] == [expected, expected]
        assert loader.load_config.load_format == original

    @pytest.mark.parametrize("fmt", ["safetensor", "runai_streamer", "dummy"])
    def test_unknown_cold_start_format_fails_up_front(self, fmt):
        """A format DefaultModelLoader can't use fails before any load, naming the variable."""
        loader = _make_loader()
        with patch.dict("os.environ", {"MX_COLD_START_FORMAT": fmt}, clear=True):
            with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as mock_cls:
                with pytest.raises(ValueError, match="MX_COLD_START_FORMAT"):
                    loader.download_model(MagicMock())
                with pytest.raises(ValueError, match="MX_COLD_START_FORMAT"):
                    loader._validate_load_policy()
                with pytest.raises(ValueError, match="MX_COLD_START_FORMAT"):
                    loader.load_weights(MagicMock(), MagicMock())
        mock_cls.assert_not_called()

    @pytest.mark.parametrize(
        "fmt",
        ["auto", "hf", "safetensors", "fastsafetensors", "instanttensor", "mistral", "pt", "npcache"],
    )
    def test_known_cold_start_formats_pass_validation(self, fmt):
        """Every format DefaultModelLoader accepts passes the startup check."""
        loader = _make_loader()
        with patch.dict("os.environ", {"MX_COLD_START_FORMAT": fmt}, clear=True):
            loader._validate_load_policy()

    def test_load_weights_delegates(self):
        loader = _make_loader()
        model, cfg = MagicMock(), MagicMock()
        with patch("modelexpress.engines.vllm.loader.DefaultModelLoader") as mock_cls:
            loader.load_weights(model, cfg)
            mock_cls.return_value.load_weights.assert_called_once_with(model, cfg)

    @pytest.mark.parametrize("prefix", ["", "draft"])
    def test_load_model_clears_stale_nixl_manager_when_none_registered(self, prefix):
        from modelexpress.engines.vllm import loader as loader_mod

        loader = _make_loader()
        stale_manager = MagicMock()
        model = MagicMock()
        ctx = _make_load_context(device_id=3)
        ctx.tensors = {"w": MagicMock()}
        ctx.nixl_manager = None
        loader_mod._nixl_managers[3] = stale_manager

        try:
            with patch(
                "modelexpress.engines.vllm.loader.build_vllm_load_context",
                return_value=ctx,
            ) as build_context, patch(
                "modelexpress.engines.vllm.loader.initialize_model",
                return_value=model,
            ), patch(
                "modelexpress.engines.vllm.loader.run_load_strategy_chain",
                return_value=model,
            ):
                vllm_config, model_config = MagicMock(), MagicMock(dtype=torch.float32)
                loaded = loader.load_model(vllm_config, model_config, prefix=prefix)

            build_context.assert_called_once_with(vllm_config, model_config, prefix)
            assert loaded is model.eval.return_value
            assert loader_mod._loader_registry[3] is loader
            assert loader_mod._tensor_registry[3] == ctx.tensors
            assert 3 not in loader_mod._nixl_managers
        finally:
            loader_mod._nixl_managers.pop(3, None)
            loader_mod._tensor_registry.pop(3, None)
            loader_mod._loader_registry.pop(3, None)

    @pytest.mark.parametrize(
        ("ready_url", "health_gated"),
        [("", False), ("http://127.0.0.1:8000/health", True)],
    )
    def test_load_model_installs_and_schedules_vllm_artifacts(
        self, ready_url, health_gated
    ):
        from modelexpress.engines.vllm import loader as loader_mod

        loader = _make_loader()
        model = MagicMock()
        ctx = _make_load_context(device_id=3)
        events = []

        def install(ctx_arg):
            assert ctx_arg is ctx
            events.append("install")

        def initialize_model(**_kwargs):
            events.append("initialize")
            return model

        def run(model_arg, ctx_arg):
            assert model_arg is model
            assert ctx_arg is ctx
            if health_gated:
                # Bound to ctx so the URL resolves against this worker's
                # node_rank and head address, so identity is not asserted.
                assert callable(ctx_arg.source_ready_fn)
            else:
                assert ctx_arg.source_ready_fn is None
            events.append("load")
            return model_arg

        def schedule(ctx_arg):
            assert ctx_arg is ctx
            events.append("schedule")

        with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ready_url}), patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=ctx,
        ), patch(
            "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
            side_effect=install,
        ), patch(
            "modelexpress.engines.vllm.loader.initialize_model",
            side_effect=initialize_model,
        ), patch(
            "modelexpress.engines.vllm.loader.run_load_strategy_chain",
            side_effect=run,
        ), patch(
            "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
            side_effect=schedule,
        ):
            loaded = loader.load_model(MagicMock(), MagicMock(dtype=torch.float32))

        assert loaded is model.eval.return_value
        assert events == ["install", "initialize", "load", "schedule"]

    def test_loader_import_does_not_register_mx(self, monkeypatch):
        import importlib
        import vllm.model_executor.model_loader as model_loader

        registry = dict(model_loader._LOAD_FORMAT_TO_MODEL_LOADER)
        registry.pop("mx", None)
        monkeypatch.setattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", registry)

        importlib.import_module("modelexpress.engines.vllm.loader")

        assert "mx" not in model_loader._LOAD_FORMAT_TO_MODEL_LOADER

    def test_plugin_registration_preserves_native_modelexpress(self, monkeypatch):
        import importlib
        import vllm.model_executor.model_loader as model_loader

        sentinel = object()
        registry = dict(model_loader._LOAD_FORMAT_TO_MODEL_LOADER)
        registry["modelexpress"] = sentinel
        registry.pop("mx", None)
        monkeypatch.setattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", registry)

        registration = importlib.import_module(
            "modelexpress.engines.vllm.registration"
        )
        registered = {}

        def fake_register_model_loader(load_format):
            def register(loader_cls):
                registered[load_format] = loader_cls
                return loader_cls

            return register

        monkeypatch.setattr(
            registration,
            "register_model_loader",
            fake_register_model_loader,
        )

        registration.register_plugin_model_loader()

        from modelexpress.engines.vllm.loader import MxModelLoader

        assert model_loader._LOAD_FORMAT_TO_MODEL_LOADER["modelexpress"] is sentinel
        assert registered["mx"] is MxModelLoader
        assert "modelexpress" not in registered

    def test_plugin_registration_registers_load_formats_without_native_vllm(
        self, monkeypatch
    ):
        import importlib
        import vllm.model_executor.model_loader as model_loader

        registry = dict(model_loader._LOAD_FORMAT_TO_MODEL_LOADER)
        registry.pop("mx", None)
        registry.pop("modelexpress", None)
        monkeypatch.setattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", registry)

        registration = importlib.import_module(
            "modelexpress.engines.vllm.registration"
        )
        registered = {}

        def fake_register_model_loader(load_format):
            def register(loader_cls):
                registered[load_format] = loader_cls
                return loader_cls

            return register

        monkeypatch.setattr(
            registration,
            "register_model_loader",
            fake_register_model_loader,
        )

        registration.register_plugin_model_loader()

        from modelexpress.engines.vllm.loader import MxModelLoader

        assert registered["modelexpress"] is MxModelLoader
        assert registered["mx"] is MxModelLoader


class TestSleepWakeReloadHooks:
    """Verify MxModelLoader.on_sleep/on_wake_up.

    These back vLLM's optional BaseModelLoader hooks, called from
    Worker.sleep/wake_up/reload_weights so a sleeping replica stops
    advertising itself as a P2P source before its GPU memory becomes
    invalid, and resumes once it's valid again.
    """

    def test_on_sleep_unpublishes_regardless_of_level(self):
        loader = _make_loader()
        loader._ctx = _make_load_context()
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as mock_unpub:
            loader.on_sleep(1)
            loader.on_sleep(2)
        assert mock_unpub.call_count == 2
        mock_unpub.assert_called_with(loader._ctx)

    def test_on_sleep_shuts_down_nixl_manager_when_present(self):
        """unpublish_metadata alone only stops new discovery -- it does
        nothing for a peer that already has a connection/manifest.
        nixl_manager.shutdown() additionally stops accepting new
        connections from such a peer."""
        loader = _make_loader()
        mock_manager = MagicMock()
        loader._ctx = _make_load_context(nixl_manager=mock_manager)
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata"):
            loader.on_sleep(1)
        mock_manager.shutdown.assert_called_once()
        assert loader._ctx.nixl_manager is None

    def test_on_sleep_records_level_for_on_wake_up(self):
        """wake_up(tags) doesn't carry the sleep level itself, so on_sleep
        must remember it for on_wake_up to read back later."""
        loader = _make_loader()
        loader._ctx = _make_load_context()
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata"):
            loader.on_sleep(2)
        assert loader._last_sleep_level == 2

    def test_on_sleep_noop_without_ctx(self):
        loader = _make_loader()
        assert loader._ctx is None
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as mock_unpub:
            loader.on_sleep(1)
        mock_unpub.assert_not_called()

    @pytest.mark.parametrize("tags", [None, ["weights"]])
    def test_on_wake_up_publishes_for_level_1_when_weights_woken(self, tags):
        """tags=None means every pool (including weights) was restored."""
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = 1
        with patch("modelexpress.engines.vllm.loader.publish_metadata") as mock_pub, \
             patch("modelexpress.engines.vllm.loader.register_tensors") as mock_reg:
            loader.on_wake_up(tags)
        mock_pub.assert_called_once_with(loader._ctx)
        mock_reg.assert_called_once()

    def test_on_wake_up_recreates_nixl_manager_when_torn_down(self):
        """on_sleep() tears the agent down, so nixl_manager is None here --
        must be recreated before republishing."""
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = 1
        assert loader._ctx.nixl_manager is None
        with patch("modelexpress.engines.vllm.loader.publish_metadata"), \
             patch("modelexpress.engines.vllm.loader.register_tensors") as mock_reg:
            loader.on_wake_up(None)
        mock_reg.assert_called_once_with(None, loader._ctx, reuse_discovered=True)

    def test_on_wake_up_skips_recreation_when_nixl_manager_present(self):
        loader = _make_loader()
        loader._ctx = _make_load_context(nixl_manager=MagicMock())
        loader._last_sleep_level = 1
        with patch("modelexpress.engines.vllm.loader.publish_metadata"), \
             patch("modelexpress.engines.vllm.loader.register_tensors") as mock_reg:
            loader.on_wake_up(None)
        mock_reg.assert_not_called()

    def test_on_wake_up_skips_when_weights_not_in_tags(self):
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = 1
        with patch("modelexpress.engines.vllm.loader.publish_metadata") as mock_pub, \
             patch("modelexpress.engines.vllm.loader.register_tensors") as mock_reg:
            loader.on_wake_up(["kv_cache"])
        mock_pub.assert_not_called()
        mock_reg.assert_not_called()

    @pytest.mark.parametrize("last_sleep_level", [None, 2])
    def test_on_wake_up_skips_for_non_level_1_sleep(self, last_sleep_level):
        """Level 2 discards weights with no CPU backup, so content isn't
        valid when wake_up() returns. None covers wake_up() called with no
        prior on_sleep() at all."""
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = last_sleep_level
        with patch("modelexpress.engines.vllm.loader.publish_metadata") as mock_pub, \
             patch("modelexpress.engines.vllm.loader.register_tensors") as mock_reg:
            loader.on_wake_up(None)
        mock_pub.assert_not_called()
        mock_reg.assert_not_called()

    def test_on_wake_up_noop_without_ctx(self):
        loader = _make_loader()
        with patch("modelexpress.engines.vllm.loader.publish_metadata") as mock_pub:
            loader.on_wake_up(None)
        mock_pub.assert_not_called()

    def test_reload_model_stops_serving_before_loading(self):
        """Without a prior sleep() the replica is still serving, so peers
        must be cut off before the weights are overwritten."""
        loader = _make_loader()
        mock_manager = MagicMock()
        loader._ctx = _make_load_context(nixl_manager=mock_manager)
        events = []
        mock_manager.shutdown.side_effect = lambda: events.append("shutdown")

        def fake_reload(vllm_config, model_config, prefix, model, *rest):
            events.append("reload")
            loader._ctx = _make_load_context(nixl_manager=MagicMock())
            return model

        model = MagicMock()
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as mock_unpub, \
             patch.object(loader, "_load_or_reload_model", side_effect=fake_reload):
            assert loader.reload_model(MagicMock(), MagicMock(), model) is model
        mock_unpub.assert_called_once()
        assert events == ["shutdown", "reload"]

    @pytest.mark.parametrize("last_sleep_level", [1, 2])
    def test_reload_model_does_not_stop_serving_again_after_sleep(
        self, last_sleep_level
    ):
        loader = _make_loader()
        loader._ctx = _make_load_context(nixl_manager=MagicMock())
        loader._last_sleep_level = last_sleep_level
        with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as mock_unpub, \
             patch.object(loader, "_load_or_reload_model", return_value=MagicMock()):
            loader.reload_model(MagicMock(), MagicMock(), MagicMock())
        mock_unpub.assert_not_called()

    @pytest.mark.parametrize("last_sleep_level", [None, 1, 2])
    def test_reload_model_leaves_sleep_level_untouched(self, last_sleep_level):
        loader = _make_loader()
        loader._last_sleep_level = last_sleep_level
        model = MagicMock()
        with patch.object(loader, "_load_or_reload_model", return_value=model):
            assert loader.reload_model(MagicMock(), MagicMock(), model) is model
        assert loader._last_sleep_level == last_sleep_level

    def test_reload_model_accepts_vllm_is_checkpoint_format_kwarg(self):
        loader = _make_loader()
        loader._last_sleep_level = 2
        model = MagicMock()
        with patch.object(loader, "_load_or_reload_model", return_value=model):
            assert (
                loader.reload_model(
                    MagicMock(), MagicMock(), model, is_checkpoint_format=True
                )
                is model
            )

    @pytest.mark.parametrize("last_sleep_level", [None, 1, 2])
    def test_reload_model_rejects_runtime_format_before_changing_state(
        self, last_sleep_level
    ):
        loader = _make_loader()
        loader._last_sleep_level = last_sleep_level
        with patch.object(loader, "_stop_serving") as stop, \
             patch.object(loader, "_load_or_reload_model") as load:
            with pytest.raises(ValueError, match="is_checkpoint_format=False"):
                loader.reload_model(
                    MagicMock(), MagicMock(), MagicMock(), is_checkpoint_format=False
                )
        stop.assert_not_called()
        load.assert_not_called()
        assert loader._last_sleep_level == last_sleep_level

    @pytest.mark.parametrize("last_sleep_level", [1, 2])
    def test_on_wake_up_clears_sleep_level_when_weights_woken(self, last_sleep_level):
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = last_sleep_level
        with patch("modelexpress.engines.vllm.loader.publish_metadata"), \
             patch("modelexpress.engines.vllm.loader.register_tensors"):
            loader.on_wake_up(None)
        assert loader._last_sleep_level is None

    def test_on_wake_up_keeps_sleep_level_when_weights_not_woken(self):
        loader = _make_loader()
        loader._ctx = _make_load_context()
        loader._last_sleep_level = 2
        loader.on_wake_up(["kv_cache"])
        assert loader._last_sleep_level == 2


class TestSleepHookGuard:
    """A sleep-mode source must not be published when vLLM
    won't call MxModelLoader.on_sleep(), or it stays READY while its GPU
    weights are unmapped and a peer reading it crashes."""

    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch):
        from modelexpress.engines.vllm import loader as loader_mod

        monkeypatch.setattr(loader_mod, "_sleep_hook_guard_warned", False)
        monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:8001")
        # Start from a vLLM without the hooks even if a real one is installed.
        monkeypatch.delattr(loader_mod.BaseModelLoader, "on_sleep", raising=False)
        monkeypatch.delattr(
            sys.modules["vllm.model_executor.model_loader.base_loader"],
            "bind_model_loader",
            raising=False,
        )
        yield
        for registry in (
            loader_mod._loader_registry,
            loader_mod._tensor_registry,
            loader_mod._nixl_managers,
            loader_mod._draft_publication_gates,
        ):
            registry.pop(0, None)

    @staticmethod
    def _vllm_with_hooks(monkeypatch, load_format="modelexpress", *, bind=False):
        """Make the stubbed vLLM look like one containing vllm#57011, serving
        `load_format` through a hook-forwarding in-tree wrapper. With `bind`,
        also expose base_loader.bind_model_loader and return its mock."""
        import vllm.model_executor.model_loader as model_loader
        from modelexpress.engines.vllm import loader as loader_mod

        monkeypatch.setattr(
            loader_mod.BaseModelLoader, "on_sleep", lambda self, level: None,
            raising=False,
        )
        bind_model_loader = None
        if bind:
            bind_model_loader = MagicMock()
            monkeypatch.setattr(
                sys.modules["vllm.model_executor.model_loader.base_loader"],
                "bind_model_loader",
                bind_model_loader,
                raising=False,
            )

        class InTreeWrapper(loader_mod.BaseModelLoader):
            def on_sleep(self, level):
                pass

        monkeypatch.setitem(
            model_loader._LOAD_FORMAT_TO_MODEL_LOADER, load_format, InTreeWrapper
        )
        return bind_model_loader

    @staticmethod
    def _load(load_format, enable_sleep_mode, *, draft=False, mocks=None):
        """Run a main (or draft) load whose strategy chain publishes like the
        real one, and return (loader, ctx, publish_metadata_and_ready mock).
        A `mocks` dict receives the artifact-publish and cold-start mocks."""
        from modelexpress.load_strategy.base import publish_metadata

        loader = _make_loader()
        loader.load_config.load_format = load_format
        ctx = _make_load_context(device_id=0)
        ctx.nixl_manager = MagicMock()
        model_config = _model_config(
            enable_sleep_mode=enable_sleep_mode,
            runner_type="draft" if draft else "generate",
        )
        vllm_config = MagicMock()
        vllm_config.speculative_config = MagicMock() if draft else None

        def chain(model, chain_ctx):
            publish_metadata(chain_ctx)
            return model

        with patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=ctx,
        ), patch(
            "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
        ), patch(
            "modelexpress.engines.vllm.loader.initialize_model",
            return_value=MagicMock(),
        ), patch(
            "modelexpress.engines.vllm.loader.run_load_strategy_chain",
            side_effect=chain,
        ) as run_chain, patch(
            "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
        ) as schedule_artifacts, patch(
            "modelexpress.vmm.hook.pool_release_safe_in_pool_scope",
            return_value=True,
        ), patch(
            "modelexpress.cold_start.coordinate",
        ) as coordinate, patch(
            "modelexpress.engines.vllm.loader.cold_start_expected_workers",
            return_value=1,
        ), patch(
            "modelexpress.load_strategy.base.publish_metadata_and_ready",
        ) as publish:
            loader.load_model(vllm_config, model_config)
        run_chain.assert_called_once()
        if mocks is not None:
            mocks["schedule_artifacts"] = schedule_artifacts
            mocks["coordinate"] = coordinate
        return loader, ctx, publish

    def test_sleep_mode_without_hooks_is_not_published(self, caplog):
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            loader, ctx, publish = self._load("modelexpress", True)

        publish.assert_not_called()
        assert ctx.serve_p2p_source is False
        # Receiving is untouched: the load still went through P2P.
        assert ctx.p2p_enabled is True
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "will NOT serve as a ModelExpress P2P source" in warnings[0]
        assert "vllm-project/vllm#57011" in warnings[0]
        assert "disable sleep mode" in warnings[0]

    def test_guard_survives_wake_and_runtime_publish(self):
        loader, ctx, _ = self._load("modelexpress", True)
        loader._last_sleep_level = 1
        with patch(
            "modelexpress.load_strategy.base.publish_metadata_and_ready",
        ) as publish:
            loader.on_wake_up(None)
            loader.publish_runtime_tensors("v2")
        publish.assert_not_called()

    def test_warns_once_per_process(self, caplog):
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            self._load("modelexpress", True)
            self._load("modelexpress", True)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

    def test_sleep_mode_with_hooks_is_published(self, monkeypatch, caplog):
        self._vllm_with_hooks(monkeypatch)
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            _, ctx, publish = self._load("modelexpress", True)

        publish.assert_called_once()
        assert ctx.serve_p2p_source is True
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_plugin_format_without_binding_api_is_not_published(
        self, monkeypatch, caplog
    ):
        """vLLM has the hooks but no bind_model_loader: `mx` maps straight to
        MxModelLoader, which then cannot bind itself to the model, so the
        worker still won't call it."""
        import vllm.model_executor.model_loader as model_loader
        from modelexpress.engines.vllm.loader import MxModelLoader

        self._vllm_with_hooks(monkeypatch)
        monkeypatch.setitem(model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "mx", MxModelLoader)
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            _, ctx, publish = self._load("mx", True)

        publish.assert_not_called()
        assert ctx.serve_p2p_source is False
        assert "bind_model_loader" in caplog.text
        # Without the in-tree loader, "modelexpress" maps to MxModelLoader too.
        assert "--load-format modelexpress" not in caplog.text

    def test_unhooked_format_message_names_both_hook_loaders(
        self, monkeypatch, caplog
    ):
        """A format served by neither the in-tree wrapper nor MxModelLoader:
        the message names both loaders that get the hooks, and does not point
        at --load-format modelexpress, which may be the format in use."""
        import vllm.model_executor.model_loader as model_loader

        self._vllm_with_hooks(monkeypatch, bind=True)
        monkeypatch.delitem(
            model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "other", raising=False
        )
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            _, ctx, publish = self._load("other", True)

        publish.assert_not_called()
        assert ctx.serve_p2p_source is False
        assert "in-tree ModelExpress loader or by MxModelLoader" in caplog.text
        assert "only path" not in caplog.text
        assert "--load-format modelexpress" not in caplog.text

    def test_plugin_format_with_binding_api_is_published(self, monkeypatch, caplog):
        """With bind_model_loader, MxModelLoader binds itself for `mx`, so the
        worker calls its hooks and the source may be published."""
        import vllm.model_executor.model_loader as model_loader
        from modelexpress.engines.vllm.loader import MxModelLoader

        bind_model_loader = self._vllm_with_hooks(monkeypatch, bind=True)
        monkeypatch.setitem(model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "mx", MxModelLoader)
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            loader, ctx, publish = self._load("mx", True)

        publish.assert_called_once()
        assert ctx.serve_p2p_source is True
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
        bind_model_loader.assert_called_once()
        assert bind_model_loader.call_args.args[1] is loader

    @pytest.mark.parametrize("hooks", [False, True])
    def test_sleep_mode_off_is_published(self, monkeypatch, caplog, hooks):
        if hooks:
            self._vllm_with_hooks(monkeypatch)
        with caplog.at_level(logging.WARNING, logger="modelexpress"):
            _, ctx, publish = self._load("modelexpress", False)

        publish.assert_called_once()
        assert ctx.serve_p2p_source is True
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    @pytest.mark.parametrize("hooks", [False, True])
    def test_cold_start_election_skipped_when_not_published(self, monkeypatch, hooks):
        """A replica that will never publish must not win the donor lease,
        or the replicas waiting on its source wait for nothing."""
        if hooks:
            self._vllm_with_hooks(monkeypatch)
        monkeypatch.setenv("MX_P2P_COLD_START", "1")
        mocks = {}
        _, ctx, _ = self._load("modelexpress", True, mocks=mocks)

        assert ctx.serve_p2p_source is hooks
        assert mocks["coordinate"].called is hooks

    @pytest.mark.parametrize(
        ("backend", "hooks", "scheduled"),
        [
            ("nixl", False, False),
            ("nixl", True, True),
            ("mooncake", False, True),
        ],
    )
    def test_nixl_artifacts_not_scheduled_when_not_published(
        self, monkeypatch, backend, hooks, scheduled
    ):
        """NIXL artifacts are served from the worker gRPC server, which a
        guarded replica never starts, so publishing them could only fail."""
        if hooks:
            self._vllm_with_hooks(monkeypatch)
        monkeypatch.setenv("MX_ARTIFACT_BACKEND", backend)
        mocks = {}
        _, ctx, _ = self._load("modelexpress", True, mocks=mocks)

        assert ctx.serve_p2p_source is hooks
        assert mocks["schedule_artifacts"].called is scheduled

    @pytest.mark.parametrize(
        ("main_format", "draft_format", "served"),
        [
            # The draft's own format would pass; the main model's does not.
            ("mx", "modelexpress", False),
            # The draft's own format would fail; the main model's passes.
            ("modelexpress", "mx", True),
        ],
    )
    def test_draft_follows_main_model_guard(
        self, monkeypatch, main_format, draft_format, served
    ):
        """The draft's tensors join the main model's source, so whether it
        serves is decided by the main model, not the draft's load format."""
        import vllm.model_executor.model_loader as model_loader
        from modelexpress.engines.vllm.loader import MxModelLoader

        self._vllm_with_hooks(monkeypatch)
        monkeypatch.setitem(model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "mx", MxModelLoader)
        _, main_ctx, _ = self._load(main_format, True)
        assert main_ctx.serve_p2p_source is served

        _, ctx, _ = self._load(draft_format, True, draft=True)

        assert ctx.p2p_role == "draft"
        assert ctx.p2p_enabled is True
        assert ctx.serve_p2p_source is served


class TestReloadOfAnotherCheckpoint:
    """vLLM's reload_weights(weights_path=B) points model_config.model at B,
    but with MX_MODEL_URI set the storage reload streams that URI."""

    @staticmethod
    def _load(loader, model_config, *, model=None):
        ctx = _make_load_context(device_id=0)
        with patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=ctx,
        ), patch(
            "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
        ), patch(
            "modelexpress.engines.vllm.loader.initialize_model",
            return_value=torch.nn.Linear(1, 1),
        ), patch(
            "modelexpress.engines.vllm.loader.run_load_strategy_chain",
            side_effect=lambda m, _ctx: m,
        ), patch(
            "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
        ):
            if model is None:
                return loader.load_model(MagicMock(), model_config)
            return loader.reload_model(MagicMock(), model_config, model)

    @pytest.fixture(autouse=True)
    def _clean(self):
        from modelexpress.engines.vllm import loader as loader_mod

        yield
        for registry in (
            loader_mod._loader_registry,
            loader_mod._tensor_registry,
            loader_mod._nixl_managers,
            loader_mod._draft_publication_gates,
        ):
            registry.pop(0, None)

    def test_reload_naming_another_checkpoint_raises(self, monkeypatch):
        monkeypatch.setenv("MX_MODEL_URI", "s3://bucket/a")
        loader = _make_loader()
        model_config = _model_config(model="org/a")
        model = self._load(loader, model_config)
        assert loader._loaded_model == "org/a"

        model_config.model = "org/b"  # what reload_weights(weights_path=) does
        with patch.object(loader, "_stop_serving") as stop, patch.object(
            loader, "_load_or_reload_model"
        ) as load, pytest.raises(ValueError, match="MX_MODEL_URI"):
            loader.reload_model(MagicMock(), model_config, model)
        stop.assert_not_called()
        load.assert_not_called()

    def test_reload_of_the_same_checkpoint_proceeds(self, monkeypatch):
        monkeypatch.setenv("MX_MODEL_URI", "s3://bucket/a")
        loader = _make_loader()
        model_config = _model_config(model="org/a")
        model = self._load(loader, model_config)
        assert self._load(loader, model_config, model=model) is model

    def test_reload_of_another_checkpoint_without_model_uri_proceeds(
        self, monkeypatch
    ):
        monkeypatch.delenv("MX_MODEL_URI", raising=False)
        loader = _make_loader()
        model_config = _model_config(model="org/a")
        model = self._load(loader, model_config)
        model_config.model = "org/b"
        assert self._load(loader, model_config, model=model) is model
        assert loader._loaded_model == "org/b"


class TestRdmaReloadIdentityGate:
    """An RDMA reload skips target-side post-processing, so it may only
    restore the weights the model already holds."""

    @staticmethod
    def _identity(revision):
        identity = _make_identity()
        identity.revision = revision
        return identity

    @staticmethod
    def _is_available(ctx):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx.accelerator_backend = MagicMock()
        ctx.accelerator_backend.supports_rdma_p2p.return_value = True
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "server:8001"}), patch(
            "modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.nixl_p2p_strategy.check_transfer_allowed",
            return_value=(True, ""),
        ):
            return RdmaStrategy().is_available(ctx)

    def test_reload_of_the_loaded_weights_may_use_rdma(self):
        ctx = _make_load_context(
            identity=self._identity("abc"),
            is_reload=True,
            loaded_identity=self._identity("abc"),
        )
        assert self._is_available(ctx) is True

    def test_reload_of_other_weights_skips_rdma(self):
        ctx = _make_load_context(
            identity=self._identity("new"),
            is_reload=True,
            loaded_identity=self._identity("old"),
        )
        assert self._is_available(ctx) is False

    @pytest.mark.parametrize(
        ("field", "first", "second"),
        [
            ("model_name", "s3://weights/ModelA", "s3://weights/modela"),
            ("revision", "Release-A", "release-a"),
        ],
    )
    def test_reload_of_case_distinct_weights_skips_rdma(self, field, first, second):
        loaded = self._identity("v1")
        requested = self._identity("v1")
        setattr(loaded, field, first)
        setattr(requested, field, second)
        ctx = _make_load_context(
            identity=requested,
            is_reload=True,
            loaded_identity=loaded,
        )
        assert self._is_available(ctx) is False

    def test_reload_with_unknown_loaded_weights_skips_rdma(self):
        ctx = _make_load_context(identity=self._identity("abc"), is_reload=True)
        assert self._is_available(ctx) is False

    def test_cold_load_is_not_gated(self):
        ctx = _make_load_context(identity=self._identity("abc"))
        assert self._is_available(ctx) is True

    def test_cold_start_fallback_skips_rdma(self):
        ctx = _make_load_context(identity=self._identity("abc"), skip_rdma=True)
        assert self._is_available(ctx) is False

    @pytest.mark.parametrize("reload", [False, True])
    def test_loader_snapshots_the_loaded_identity_on_reload(self, reload):
        """A refit rewrites the live identity's revision in place, so the
        reload must compare against a copy taken when it started."""
        loader = _make_loader()
        loaded_identity = self._identity("abc")
        loader._ctx = _make_load_context(identity=loaded_identity)
        new_ctx = _make_load_context(identity=self._identity("abc"))
        captured = []

        def fake_load_model(vllm_config, model_config, prefix, ctx, *rest):
            captured.append(ctx.loaded_identity)
            loaded_identity.revision = "refit"
            return MagicMock()

        with patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=new_ctx,
        ), patch(
            "modelexpress.engines.vllm.loader._is_speculative_draft",
            return_value=False,
        ), patch(
            "modelexpress.engines.vllm.loader.unpublish_metadata"
        ), patch.object(loader, "_load_model", side_effect=fake_load_model):
            if reload:
                loader.reload_model(MagicMock(), MagicMock(), MagicMock())
            else:
                loader.load_model(MagicMock(), MagicMock())

        if reload:
            assert captured[0] == self._identity("abc")
            assert captured[0] is not loaded_identity
        else:
            assert captured == [None]

    def _restore_reload(self, revision, restore, backend_cls):
        """Reload on a fresh loader; returns the loaded identity, context and model."""
        loader = _make_loader()
        new_ctx = _make_load_context(
            identity=self._identity(revision),
            accelerator_backend=backend_cls(torch_device_type="cpu"),
        )
        model = nn.Module()
        model.W_UV = torch.randn(4)
        captured = []

        def fake_load_model(vllm_config, model_config, prefix, ctx, *rest):
            captured.append(ctx.loaded_identity)
            return MagicMock()

        with patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=new_ctx,
        ), patch(
            "modelexpress.engines.vllm.loader._is_speculative_draft",
            return_value=False,
        ), patch(
            "modelexpress.engines.vllm.loader.unpublish_metadata"
        ), patch.object(loader, "_load_model", side_effect=fake_load_model):
            loader.reload_model(
                MagicMock(), MagicMock(revision=revision), model, restore=restore
            )
        return captured[0], new_ctx, model

    @pytest.mark.parametrize("restore", [False, True])
    def test_restore_reload_takes_the_requested_identity(
        self, restore, mock_accelerator_backend_cls
    ):
        loaded, new_ctx, model = self._restore_reload(
            "0" * 40, restore, mock_accelerator_backend_cls
        )
        assert loaded == (self._identity("0" * 40) if restore else None)
        assert ("W_UV" in dict(model.named_buffers())) is restore
        assert new_ctx.require_exact_tensor_catalog is restore
        if restore:
            assert self._is_available(new_ctx) is True

    @pytest.mark.parametrize(
        ("revision", "override", "pinned"),
        [
            ("", {}, False),
            ("main", {}, False),
            ("main", {"MX_MODEL_REVISION": "main-0d6a01a9"}, True),
        ],
    )
    def test_restore_reload_needs_a_pinned_revision(
        self, revision, override, pinned, mock_accelerator_backend_cls, caplog
    ):
        """A branch or empty revision does not identify the captured checkpoint,
        so the reload comes from storage; a deployer override is taken as pinned."""
        with patch.dict(os.environ, override), caplog.at_level(
            logging.INFO, logger="modelexpress.engines.vllm.loader"
        ):
            loaded, new_ctx, model = self._restore_reload(
                revision, True, mock_accelerator_backend_cls
            )
        assert (loaded is not None) is pinned
        assert new_ctx.require_exact_tensor_catalog is pinned
        assert ("W_UV" in dict(model.named_buffers())) is pinned
        assert ("Restore needs a revision that pins" in caplog.text) is not pinned


class TestMtpDrafterSecondLoad:
    """vLLM loads MTP in two passes on one worker: the target, then the drafter
    via a second load_model whose draft ModelConfig has runner_type="draft" and
    reuses the target's device and model name. The test drives both on device 0."""

    def _load(self, loader, vllm_config, model_config, ctx):
        with patch(
            "modelexpress.engines.vllm.loader.build_vllm_load_context",
            return_value=ctx,
        ), patch(
            "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
        ), patch(
            "modelexpress.engines.vllm.loader.initialize_model",
            return_value=MagicMock(),
        ), patch(
            "modelexpress.engines.vllm.loader.run_load_strategy_chain",
            side_effect=lambda model, _ctx: model,
        ), patch(
            "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
        ) as schedule:
            loader.load_model(vllm_config, model_config)
        return schedule

    def test_legacy_mtp_cache_path_is_same_checkpoint(self):
        from types import SimpleNamespace
        from modelexpress.engines.vllm.loader import _same_checkpoint

        target = SimpleNamespace(
            model="/cache/model",
            model_weights="s3://bucket/model",
        )
        draft = SimpleNamespace(model="/cache/model", model_weights="")

        assert _same_checkpoint(target, draft)

    @pytest.mark.parametrize("different_checkpoint", [False, True])
    def test_cold_start_elects_main_not_draft(self, monkeypatch, different_checkpoint):
        from types import SimpleNamespace
        from modelexpress.engines.vllm import loader as loader_mod

        monkeypatch.setenv("MX_P2P_COLD_START", "1")
        target = _make_load_context(device_id=0)
        draft = _make_load_context(device_id=0)
        target.model_config = SimpleNamespace(
            model="s3://bucket/model", model_weights=""
        )
        draft.model_config = SimpleNamespace(
            model="s3://bucket/model", model_weights=""
        )
        if different_checkpoint:
            draft.identity.model_name = "other-checkpoint"
        config = self._spec_vllm_config()
        try:
            with patch("modelexpress.cold_start.coordinate") as coordinate:
                self._load(_make_loader(), config, _model_config(), target)
                self._load(_make_loader(), config, _model_config(runner_type="draft"), draft)
            coordinate.assert_called_once_with(target, 1)
            assert draft.p2p_enabled is not different_checkpoint
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    def test_draft_failure_stops_main_lease(self, monkeypatch):
        from modelexpress.engines.vllm import loader as loader_mod

        monkeypatch.setenv("MX_P2P_COLD_START", "1")
        target = _make_load_context(device_id=0)
        target.donor_lease = MagicMock()
        draft = _make_load_context(device_id=0)
        config = self._spec_vllm_config()
        try:
            with patch("modelexpress.cold_start.coordinate"):
                self._load(_make_loader(), config,
                           MagicMock(dtype=torch.float32, runner_type="generate"), target)
                with patch.object(_make_loader().__class__, "_load_model",
                                  side_effect=RuntimeError("draft failed")):
                    with pytest.raises(RuntimeError, match="draft failed"):
                        self._load(_make_loader(), config,
                                   MagicMock(dtype=torch.float32, runner_type="draft"), draft)
            target.donor_lease.stop.assert_called_once()
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @pytest.mark.parametrize("disable_draft_p2p", [None, "0", "1"])
    def test_drafter_extends_target_without_clobbering(
        self, monkeypatch, disable_draft_p2p
    ):
        """The drafter's second load joins the target's publication: the
        device registry becomes the union, while the loader, NIXL manager and
        loader context keep pointing at the main load."""
        from types import SimpleNamespace
        from modelexpress.engines.vllm import loader as loader_mod

        if disable_draft_p2p is None:
            monkeypatch.delenv("MX_DISABLE_DRAFT_P2P", raising=False)
        else:
            monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", disable_draft_p2p)
        enabled = disable_draft_p2p != "1"
        monkeypatch.setenv("MX_MODEL_URI", "s3://shared/weights")
        loader = _make_loader()
        target_ctx = _make_load_context(device_id=0)
        target_ctx.model_config = SimpleNamespace(
            model="s3://bucket/model", model_weights=""
        )
        target_weight = MagicMock()
        target_ctx.tensors = {"target.weight": target_weight}
        target_manager = MagicMock()
        target_ctx.nixl_manager = target_manager
        target_config = _model_config()
        self._load(loader, MagicMock(), target_config, target_ctx)

        draft_loader = _make_loader()
        draft_config = _model_config(runner_type="draft")
        draft_ctx = _make_load_context(device_id=0)
        draft_ctx.model_config = SimpleNamespace(
            model="s3://bucket/model", model_weights=""
        )
        draft_weight = MagicMock()
        draft_ctx.tensors = {"mx_draft::mtp.0.weight": draft_weight}
        draft_ctx.nixl_manager = target_manager
        try:
            schedule = self._load(draft_loader, MagicMock(), draft_config, draft_ctx)
            from modelexpress.load_strategy.model_streamer_strategy import _resolve_model_uri
            assert _resolve_model_uri(draft_ctx) == "s3://shared/weights"
            assert draft_ctx.p2p_role == "draft"
            assert target_ctx.p2p_enabled is True
            assert draft_ctx.p2p_enabled is enabled
            assert draft_ctx.shared_nixl_manager is (target_manager if enabled else None)
            assert loader_mod._loader_registry[0] is loader
            assert loader.tensors is target_ctx.tensors
            assert loader_mod._tensor_registry[0] is target_ctx.tensors
            expected = {"target.weight": target_weight}
            if enabled:
                expected["mx_draft::mtp.0.weight"] = draft_weight
            assert loader_mod._tensor_registry[0] == expected
            assert loader_mod._nixl_managers[0] is target_manager
            assert draft_loader._ctx is None
            schedule.assert_not_called()
        finally:
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @pytest.mark.parametrize(
        ("enable", "disable", "expected"),
        [(None, None, False), ("0", None, False), ("1", None, True), ("1", "1", False)],
    )
    def test_separate_draft_joins_main_publication(
        self, monkeypatch, enable, disable, expected
    ):
        from types import SimpleNamespace
        from modelexpress.engines.vllm import loader as loader_mod

        for name, value in (
            ("MX_ENABLE_SEPARATE_DRAFT_P2P", enable),
            ("MX_DISABLE_DRAFT_P2P", disable),
        ):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        main = _make_load_context(device_id=0)
        main.model_config = SimpleNamespace(model="s3://bucket/main", model_weights=None)
        main.nixl_manager = MagicMock()
        main.tensors = {"main.weight": MagicMock()}
        draft = _make_load_context(device_id=0, identity=_make_identity("draft"))
        draft.model_config = SimpleNamespace(
            model="s3://bucket/draft", model_weights=None, revision="rev-1"
        )
        draft.nixl_manager = main.nixl_manager
        draft.tensors = {"mx_draft::weight": MagicMock()}
        config = self._spec_vllm_config()
        config.speculative_config.method = "eagle"
        try:
            self._load(_make_loader(), config,
                       MagicMock(dtype=torch.float32, runner_type="generate"), main)
            with patch.object(loader_mod, "_vllm_version", return_value="test-version"):
                self._load(_make_loader(), config,
                           MagicMock(dtype=torch.float32, runner_type="draft"), draft)
            assert draft.p2p_enabled is expected
            assert draft.shared_nixl_manager is (main.nixl_manager if expected else None)
            assert draft.p2p_source_identity == (main.identity if expected else None)
            if expected:
                assert draft.draft_tensor_namespace.startswith("mx_draft::")
                assert draft.draft_tensor_namespace != "mx_draft::"
            assert loader_mod._tensor_registry[0] == (
                {**main.tensors, **draft.tensors} if expected else main.tensors
            )
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @pytest.mark.parametrize("missing", ["model", "revision", "version", "method"])
    def test_separate_draft_requires_compatibility_fields(self, missing):
        from types import SimpleNamespace
        from modelexpress.engines.vllm import loader as loader_mod

        config = SimpleNamespace(speculative_config=SimpleNamespace(method="eagle"))
        ctx = _make_load_context()
        ctx.model_config = SimpleNamespace(model="s3://draft", model_weights=None, revision="rev")
        version = "1.0"
        if missing == "version":
            version = ""
        elif missing == "method":
            config.speculative_config.method = None
        else:
            setattr(ctx.model_config, missing, None)
        with patch.object(loader_mod, "_vllm_version", return_value=version):
            assert loader_mod._draft_namespace(ctx, config) is None

    def test_draft_namespace_changes_with_checkpoint_revision(self):
        from types import SimpleNamespace
        from modelexpress.engines.vllm import loader as loader_mod

        config = SimpleNamespace(speculative_config=SimpleNamespace(method="eagle"))
        ctx = _make_load_context()
        ctx.model_config = SimpleNamespace(model="s3://draft", model_weights=None, revision="rev-1")
        with patch.object(loader_mod, "_vllm_version", return_value="1.0"):
            first = loader_mod._draft_namespace(ctx, config)
            ctx.model_config.revision = "rev-2"
            second = loader_mod._draft_namespace(ctx, config)
        assert first != second

    @pytest.mark.parametrize("model_weights", [None, "s3://draft/weights"])
    def test_drafter_with_another_identity_stays_out_of_p2p(
        self, monkeypatch, model_weights
    ):
        """A draft from a different checkpoint (e.g. EAGLE) has its own
        SourceIdentity; peers could never find it in the target's
        publication, so it keeps the pre-#498 storage-only behavior."""
        from modelexpress.engines.vllm import loader as loader_mod

        monkeypatch.setenv("MX_MODEL_URI", "s3://main/weights")
        loader = _make_loader()
        target_ctx = _make_load_context(device_id=0)
        target_ctx.tensors = {"target.weight": MagicMock()}
        target_ctx.nixl_manager = MagicMock()
        self._load(
            loader,
            MagicMock(),
            _model_config(),
            target_ctx,
        )

        draft_config = _model_config(
            model="eagle-head", model_weights=model_weights, runner_type="draft"
        )
        draft_ctx = _make_load_context(
            device_id=0, identity=_make_identity("eagle-head"), model_config=draft_config
        )
        draft_ctx.tensors = {"mx_draft::fc.weight": MagicMock()}
        try:
            self._load(_make_loader(), MagicMock(), draft_config, draft_ctx)
            from modelexpress.load_strategy.model_streamer_strategy import _resolve_model_uri
            assert _resolve_model_uri(draft_ctx) == (model_weights or "eagle-head")
            assert draft_ctx.p2p_enabled is False
            assert draft_ctx.shared_nixl_manager is None
            assert loader_mod._tensor_registry[0] == {
                "target.weight": target_ctx.tensors["target.weight"]
            }
        finally:
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @staticmethod
    def _spec_vllm_config():
        return SimpleNamespace(
            speculative_config=SimpleNamespace(
                draft_model_config=_model_config(runner_type="draft"),
                target_model_config=_model_config(),
                draft_load_config=None,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_elastic_ep=False,
            ),
        )

    @pytest.mark.parametrize(
        ("draft_load_format", "model_name_override"),
        [(None, ""), ("mx", "served-model"), ("modelexpress", "")],
    )
    def test_main_publication_waits_for_the_draft_pass(
        self, monkeypatch, draft_load_format, model_name_override
    ):
        """Without MX_ARTIFACT_READY_URL, a main load that expects a draft
        keeps its metadata undiscoverable until the draft's tensors have been
        registered and added to the manifest."""
        from modelexpress.engines.vllm import loader as loader_mod
        from modelexpress.engines.vllm.source_identity import build_source_identity

        monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", model_name_override)
        events = []
        target_ctx = _make_load_context(device_id=0)
        target_ctx.nixl_manager = MagicMock()
        draft_ctx = _make_load_context(device_id=0)
        config = self._spec_vllm_config()
        config.speculative_config.draft_load_config = (
            SimpleNamespace(load_format=draft_load_format) if draft_load_format else None
        )
        target_ctx.identity = build_source_identity(config, target_ctx.model_config)
        target_ctx.identity.model_name = model_name_override or target_ctx.model_config.model
        draft_ctx.identity.CopyFrom(target_ctx.identity)

        def run(model, ctx):
            if ctx is draft_ctx:
                # Registration and manifest extension happen inside the
                # chain; the main publication must still be gated here.
                assert target_ctx.source_ready_fn() is False
                events.append("draft-registered")
            return model

        try:
            with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ""}), patch(
                "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
            ), patch(
                "modelexpress.engines.vllm.loader.initialize_model",
                return_value=MagicMock(),
            ), patch(
                "modelexpress.engines.vllm.loader.run_load_strategy_chain",
                side_effect=run,
            ), patch(
                "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
            ):
                with patch(
                    "modelexpress.engines.vllm.loader.build_vllm_load_context",
                    return_value=target_ctx,
                ):
                    _make_loader().load_model(
                        config,
                        _model_config(),
                    )
                assert callable(target_ctx.source_ready_fn)
                assert target_ctx.source_ready_fn() is False

                with patch(
                    "modelexpress.engines.vllm.loader.build_vllm_load_context",
                    return_value=draft_ctx,
                ):
                    _make_loader().load_model(
                        config,
                        _model_config(runner_type="draft"),
                    )

            assert events == ["draft-registered"]
            assert target_ctx.source_ready_fn() is True
            assert 0 not in loader_mod._draft_publication_gates
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @pytest.mark.parametrize(
        ("target", "draft", "same"),
        [
            # Local checkpoint shared by target and MTP draft.
            (("/models/m", None), ("/models/m", None), True),
            # vLLM >= 0.29: the draft inherits the target's object-store URI.
            (("/cache/m", "s3://bucket/m"), ("/cache/m", "s3://bucket/m"), True),
            # vLLM < 0.29: the draft copies the rewritten local cache dir only.
            (("/cache/m", "s3://bucket/m"), ("/cache/m", ""), True),
            (("/cache/m", "s3://bucket/m"), ("eagle-head", None), False),
            (("/models/m", None), ("/models/m", "/draft/weights"), False),
        ],
    )
    def test_same_checkpoint_accepts_rewritten_object_store_target(
        self, target, draft, same
    ):
        from modelexpress.engines.vllm.loader import _same_checkpoint

        target_config = _model_config(model=target[0], model_weights=target[1])
        draft_config = _model_config(
            model=draft[0], model_weights=draft[1], runner_type="draft"
        )
        assert _same_checkpoint(target_config, draft_config) is same

    def test_mtp_draft_matches_rewritten_object_store_target(self, monkeypatch):
        """vLLM < 0.29 gives the draft only the target's rewritten cache dir."""
        from modelexpress.engines.vllm import loader as loader_mod
        from modelexpress.engines.vllm.source_identity import build_source_identity
        from modelexpress.load_strategy.model_streamer_strategy import _resolve_model_uri

        monkeypatch.setenv("MX_MODEL_URI", "s3://bucket/m")
        monkeypatch.setenv("MX_ARTIFACT_READY_URL", "")
        config = self._spec_vllm_config()
        target = config.speculative_config.target_model_config
        draft = config.speculative_config.draft_model_config
        target.model, target.model_weights = "/cache/m", "s3://bucket/m"
        draft.model, draft.model_weights = "/cache/m", ""

        target_ctx = _make_load_context(model_config=target, nixl_manager=MagicMock())
        target_ctx.identity = build_source_identity(config, target)
        target_ctx.identity.model_name = target.model
        draft_ctx = _make_load_context(model_config=draft)
        draft_ctx.identity.CopyFrom(target_ctx.identity)
        try:
            self._load(_make_loader(), config, target, target_ctx)
            assert target_ctx.source_ready_fn() is False
            self._load(_make_loader(), config, draft, draft_ctx)
            assert draft_ctx.shared_nixl_manager is target_ctx.nixl_manager
            assert _resolve_model_uri(draft_ctx) == "s3://bucket/m"
            assert target_ctx.source_ready_fn() is True
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)

    @pytest.mark.parametrize(
        "case", ["independent", "weights_override", "native", "disabled", "main_disabled", "revision"]
    )
    def test_main_does_not_wait_for_non_p2p_draft(self, monkeypatch, case):
        from modelexpress.engines.vllm import loader as loader_mod
        from modelexpress.engines.vllm.source_identity import build_source_identity

        config = self._spec_vllm_config()
        draft = config.speculative_config.draft_model_config
        ctx = _make_load_context()
        ctx.identity = build_source_identity(config, ctx.model_config)
        if case == "independent":
            draft.model = "draft-model"
        elif case == "weights_override":
            draft.model_weights = "/draft/weights"
        elif case == "native":
            config.speculative_config.draft_load_config = SimpleNamespace(
                load_format="auto"
            )
        elif case == "disabled":
            monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "1")
        elif case == "main_disabled":
            ctx.p2p_enabled = False
        elif case == "revision":
            draft.revision = "other"
        monkeypatch.setenv("MX_ARTIFACT_READY_URL", "")
        try:
            self._load(_make_loader(), config, ctx.model_config, ctx)
            assert ctx.source_ready_fn is None
            assert 0 not in loader_mod._draft_publication_gates
        finally:
            loader_mod._loader_registry.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)

    @pytest.mark.parametrize(("revision", "expected"), [("rev-1", True), (None, False)])
    def test_main_waits_for_separate_draft_p2p(self, monkeypatch, revision, expected):
        """With separate-draft P2P on, the main publication waits for a draft
        that can join it, and only for one."""
        from modelexpress.engines.vllm import loader as loader_mod
        from modelexpress.engines.vllm.source_identity import build_source_identity

        monkeypatch.setenv("MX_ENABLE_SEPARATE_DRAFT_P2P", "1")
        monkeypatch.setenv("MX_ARTIFACT_READY_URL", "")
        config = self._spec_vllm_config()
        config.speculative_config.method = "eagle"
        draft = config.speculative_config.draft_model_config
        draft.model, draft.revision = "draft-model", revision
        ctx = _make_load_context()
        ctx.identity = build_source_identity(config, ctx.model_config)
        try:
            with patch.object(loader_mod, "_vllm_version", return_value="1.0"):
                self._load(_make_loader(), config, ctx.model_config, ctx)
            assert (0 in loader_mod._draft_publication_gates) is expected
            assert (ctx.source_ready_fn is not None) is expected
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._loader_registry.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)

    def test_main_publication_opens_when_no_draft_arrives(self):
        """A target whose expected draft never reaches this loader still
        publishes once the grace period after its own load expires."""
        from modelexpress.load_strategy.draft_gate import DraftPublicationGate

        gate = DraftPublicationGate(grace_secs=0.0)
        assert gate.is_open() is False  # not armed until the main pass ends
        gate.arm()
        assert gate.is_open() is True

    def test_reload_does_not_wait_for_a_draft_pass(self):
        """vLLM's reload_weights() reloads only the target, so a reload that
        would otherwise expect a draft publishes without a draft gate."""
        from modelexpress.engines.vllm import loader as loader_mod
        from modelexpress.engines.vllm.source_identity import build_source_identity

        config = self._spec_vllm_config()
        target_ctx = _make_load_context(device_id=0)
        target_ctx.identity = build_source_identity(config, target_ctx.model_config)
        assert loader_mod._expects_draft_pass(config, target_ctx)
        try:
            with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ""}), patch(
                "modelexpress.engines.vllm.loader.build_vllm_load_context",
                return_value=target_ctx,
            ), patch(
                "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
            ), patch(
                "modelexpress.engines.vllm.loader.run_load_strategy_chain",
                side_effect=lambda model, _ctx: model,
            ), patch(
                "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
            ):
                _make_loader().reload_model(config, _model_config(), MagicMock())
            assert target_ctx.is_reload is True
            assert target_ctx.source_ready_fn is None
            assert 0 not in loader_mod._draft_publication_gates
        finally:
            loader_mod._draft_publication_gates.pop(0, None)
            loader_mod._loader_registry.pop(0, None)
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)

    def test_health_url_gates_main_publication_instead_of_draft_gate(self):
        """With MX_ARTIFACT_READY_URL set, engine health (reached only after
        the draft loads) is the gate, so no draft gate is installed."""
        from modelexpress.engines.vllm import loader as loader_mod

        target_ctx = _make_load_context(device_id=0)
        try:
            with patch.dict(
                os.environ, {"MX_ARTIFACT_READY_URL": "http://127.0.0.1:8000/health"}
            ), patch(
                "modelexpress.engines.vllm.loader.build_vllm_load_context",
                return_value=target_ctx,
            ), patch(
                "modelexpress.engines.vllm.loader.install_vllm_cache_artifacts",
            ), patch(
                "modelexpress.engines.vllm.loader.initialize_model",
                return_value=MagicMock(),
            ), patch(
                "modelexpress.engines.vllm.loader.run_load_strategy_chain",
                side_effect=lambda model, _ctx: model,
            ), patch(
                "modelexpress.engines.vllm.loader.schedule_vllm_cache_artifact_publish",
            ), patch(
                "modelexpress.engines.vllm.loader._vllm_health_ready",
                return_value=False,
            ) as health:
                _make_loader().load_model(
                    self._spec_vllm_config(),
                    _model_config(),
                )
                assert target_ctx.source_ready_fn() is False
                health.assert_called_once_with(target_ctx)
            assert 0 not in loader_mod._draft_publication_gates
        finally:
            loader_mod._tensor_registry.pop(0, None)
            loader_mod._nixl_managers.pop(0, None)
            loader_mod._loader_registry.pop(0, None)


    def test_is_speculative_draft(self):
        from modelexpress.engines.vllm.loader import _is_speculative_draft

        # No speculative decoding: never a draft.
        no_spec = MagicMock(speculative_config=None)
        assert _is_speculative_draft(no_spec, MagicMock(runner_type="generate")) is False

        # Draft model load under speculative decoding.
        spec = MagicMock()
        assert _is_speculative_draft(spec, MagicMock(runner_type="draft")) is True

        # Target load with spec on (e.g. ngram aliases draft to the target):
        # runner_type stays "generate", so the target keeps P2P.
        assert _is_speculative_draft(spec, MagicMock(runner_type="generate")) is False

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_register_tensors_skips_when_p2p_disabled(self, mock_init, _avail):
        from modelexpress.load_strategy.base import register_tensors

        ctx = _make_load_context()
        ctx.p2p_enabled = False
        ctx.adapter.discover_tensors = MagicMock(return_value={"w": torch.zeros(4)})
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx)

        mock_init.assert_not_called()
        ctx.adapter.discover_tensors.assert_not_called()
        assert ctx.nixl_manager is None

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_rdma_unavailable_when_p2p_disabled(self, _mock):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = _make_load_context()
        ctx.p2p_enabled = False
        with patch.dict("os.environ", {"MX_SERVER_ADDRESS": "server:8001"}):
            assert RdmaStrategy().is_available(ctx) is False

    @staticmethod
    def _draft_ctx(shared_manager=None, **overrides):
        ctx = _make_load_context(**overrides)
        ctx.p2p_role = "draft"
        ctx.shared_nixl_manager = shared_manager
        return ctx

    @staticmethod
    def _populated_manager():
        manager = MagicMock()
        manager.tensor_descriptors = [MagicMock(name="target.weight")]
        return manager

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_draft_register_adopts_shared_manager(self, mock_init, _avail):
        """The draft registers into the target's agent: no second
        _init_nixl_manager (no second MX_METADATA_PORT bind), an append even
        though tensor_descriptors is populated, and never register_arena."""
        from modelexpress.load_strategy.base import register_tensors

        shared = self._populated_manager()
        ctx = self._draft_ctx(shared)
        ctx.vmm_arena = MagicMock()  # must not steer the draft to the arena
        draft_weight = torch.zeros(4)
        ctx.adapter.discover_tensors = MagicMock(
            return_value={"model.layers.0.w": draft_weight}
        )
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx)

        mock_init.assert_not_called()
        assert ctx.nixl_manager is shared
        assert ctx.tensors == {"mx_draft::model.layers.0.w": draft_weight}
        shared.register_additional_tensors.assert_called_once_with(ctx.tensors)
        shared.register_tensors.assert_not_called()
        shared.register_arena.assert_not_called()

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_draft_register_without_main_agent_skips(self, mock_init, _avail):
        from modelexpress.load_strategy.base import register_tensors

        ctx = self._draft_ctx(None)
        ctx.adapter.discover_tensors = MagicMock(return_value={"w": torch.zeros(4)})
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx)

        mock_init.assert_not_called()
        assert ctx.nixl_manager is None

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    def test_draft_register_failure_does_not_keep_shared_manager(self, _avail):
        from modelexpress.load_strategy.base import register_tensors

        shared = self._populated_manager()
        shared.register_additional_tensors.side_effect = RuntimeError("reg failed")
        ctx = self._draft_ctx(shared)
        ctx.adapter.discover_tensors = MagicMock(return_value={"w": torch.zeros(4)})
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx)

        assert ctx.nixl_manager is None
        shared.shutdown.assert_not_called()

    def test_draft_publish_extends_main_publication(self):
        from modelexpress.load_strategy.base import publish_metadata

        ctx = self._draft_ctx(self._populated_manager(), device_id=2, worker_rank=5)
        ctx.nixl_manager = ctx.shared_nixl_manager
        ctx.tensors = {"mx_draft::w": MagicMock()}
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}), patch(
            "modelexpress.load_strategy.base.extend_published_tensors",
            return_value=True,
        ) as extend, patch(
            "modelexpress.load_strategy.base.publish_metadata_and_ready"
        ) as publish:
            publish_metadata(ctx)

        extend.assert_called_once_with(
            ctx.tensors,
            device_id=2,
            worker_rank=5,
            accelerator_backend=ctx.accelerator_backend,
        )
        publish.assert_not_called()
        assert ctx.draft_published is True

    def test_draft_publication_flag_stays_false_without_main_publication(self):
        from modelexpress.load_strategy.base import publish_metadata

        ctx = self._draft_ctx(self._populated_manager(), device_id=2, worker_rank=5)
        ctx.nixl_manager = ctx.shared_nixl_manager
        ctx.tensors = {"mx_draft::w": MagicMock()}
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}), patch(
            "modelexpress.load_strategy.base.extend_published_tensors",
            return_value=False,
        ):
            publish_metadata(ctx)

        assert ctx.draft_published is False

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_rdma_available_for_draft(self, _mock):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = self._draft_ctx(self._populated_manager())
        ctx.accelerator_backend = MagicMock()
        ctx.accelerator_backend.supports_rdma_p2p.return_value = True
        with patch.dict("os.environ", {"MX_SERVER_ADDRESS": "server:8001"}), patch(
            "modelexpress.load_strategy.nixl_p2p_strategy.check_transfer_allowed",
            return_value=(True, ""),
        ):
            assert RdmaStrategy().is_available(ctx) is True

    def test_draft_rollback_keeps_the_shared_agent(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        shared = self._populated_manager()
        ctx = self._draft_ctx(shared)
        ctx.nixl_manager = shared
        ctx.tensors = {"mx_draft::w": MagicMock()}

        RdmaStrategy().rollback(ctx)

        shared.shutdown.assert_not_called()
        shared.deregister_tensors.assert_called_once_with({"mx_draft::w": ANY})
        assert ctx.nixl_manager is None
        assert ctx.tensors == {}

    def test_manifest_is_scoped_per_role(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        manifest = [
            TensorDescriptor("model.layers.0.w", 1, 4, 0, "torch.float32"),
            TensorDescriptor("mx_draft::model.layers.0.w", 2, 4, 0, "torch.float32"),
            TensorDescriptor(
                "mx_draft::eagle-hash::model.layers.0.w",
                3,
                4,
                0,
                "torch.float32",
            ),
        ]
        main_ctx = _make_load_context()
        assert [t.name for t in RdmaStrategy._scope_source_tensors(main_ctx, manifest)] == [
            "model.layers.0.w"
        ]

        draft_ctx = self._draft_ctx(self._populated_manager())
        draft_ctx.tensors = {"mx_draft::model.layers.0.w": MagicMock()}
        assert [t.name for t in RdmaStrategy._scope_source_tensors(draft_ctx, manifest)] == [
            "mx_draft::model.layers.0.w"
        ]

        eagle_ctx = self._draft_ctx(self._populated_manager())
        eagle_ctx.draft_tensor_namespace = "mx_draft::eagle-hash::"
        eagle_ctx.tensors = {
            "mx_draft::eagle-hash::model.layers.0.w": MagicMock()
        }
        assert [
            t.name for t in RdmaStrategy._scope_source_tensors(eagle_ctx, manifest)
        ] == ["mx_draft::eagle-hash::model.layers.0.w"]

        draft_ctx.tensors["mx_draft::model.layers.1.w"] = MagicMock()
        with pytest.raises(RuntimeError, match="lacks 1 of 2 draft tensors"):
            RdmaStrategy._scope_source_tensors(draft_ctx, manifest)

    def test_mtp_draft_rejects_separate_draft_manifest(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = self._draft_ctx(self._populated_manager())
        source = p2p_pb2.WorkerMetadata(
            tensors=[
                p2p_pb2.TensorDescriptor(
                    name="mx_draft::eagle-hash::model.layers.0.w",
                    addr=0x1000,
                    size=1024,
                    device_id=0,
                    dtype="bfloat16",
                )
            ]
        )

        assert RdmaStrategy._may_serve_draft(ctx, source) is False

    def test_draft_rdma_miss_falls_back_to_model_streamer(self):
        """A draft whose RDMA attempt finds no source carrying draft tensors
        falls through cleanly to the ModelStreamer draft-shard path."""
        from modelexpress.load_strategy import execute_load_strategies
        from modelexpress.load_strategy.model_streamer_strategy import (
            ModelStreamerStrategy,
        )
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        class _StreamingAdapter(_FakeAdapter):
            def __init__(self):
                self.streamed = []

            def build_model_streamer_weight_iter(self, model_uri, model=None):
                self.streamed.append(model_uri)
                return iter([])

            def apply_weight_iter(self, result, weights_iter):
                list(weights_iter)
                return result

        adapter = _StreamingAdapter()
        ctx = self._draft_ctx(self._populated_manager(), adapter=adapter)
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(
            instances=[_make_instance_ref(worker_id="w-1")]
        )
        # The source serves the target only: no mx_draft:: tensors.
        ctx.mx_client.get_metadata.return_value = _make_metadata_resp(worker_id="w-1")
        rdma = RdmaStrategy()
        rdma._load_as_target = MagicMock()
        streamer = ModelStreamerStrategy()
        model = MagicMock()

        with patch.dict(os.environ, {"MX_MODEL_URI": "s3://bucket/model"}), patch(
            "modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector",
            return_value=_IdentitySelector(),
        ), patch.object(RdmaStrategy, "is_available", return_value=True), patch.object(
            ModelStreamerStrategy, "is_available", return_value=True
        ), patch(
            "modelexpress.load_strategy.base.register_tensors"
        ):
            loaded = execute_load_strategies(model, ctx, [rdma, streamer])

        assert loaded is model
        rdma._load_as_target.assert_not_called()
        assert adapter.streamed == ["s3://bucket/model"]
        ctx.shared_nixl_manager.shutdown.assert_not_called()

    def test_draft_without_main_agent_skips_rdma(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = self._draft_ctx(None)
        with pytest.raises(StrategyFailed) as exc:
            RdmaStrategy().load(MagicMock(), ctx)
        assert exc.value.mutated is False
        ctx.mx_client.list_sources.assert_not_called()


# ---------------------------------------------------------------------------
# register_tensors (load_strategy.base)
# ---------------------------------------------------------------------------


class TestInitNixlManager:
    """Verify _init_nixl_manager passes listen_port to NixlTransferManager."""

    def test_default_listen_port_is_zero(self):
        from modelexpress.load_strategy.base import _init_nixl_manager

        with patch.object(NixlTransferManager, "initialize"):
            mgr = _init_nixl_manager(global_rank=0, device_id=0, role="auto")

        assert mgr._listen_port == 0

    def test_explicit_listen_port(self):
        from modelexpress.load_strategy.base import _init_nixl_manager

        with patch.object(NixlTransferManager, "initialize"):
            mgr = _init_nixl_manager(global_rank=0, device_id=2, role="auto", listen_port=6002)

        assert mgr._listen_port == 6002


class TestRegisterTensorsErrorHandling:
    """Verify register_tensors never raises — failures are logged as warnings."""

    @patch("modelexpress.load_strategy.base.is_nixl_available")
    def test_skips_when_no_metadata_path_configured(self, mock_available):
        from modelexpress.load_strategy.base import register_tensors
        ctx = _make_load_context()
        model = MagicMock()
        register_tensors(model, ctx)
        mock_available.assert_not_called()
        assert ctx.nixl_manager is None

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=False)
    def test_skips_when_nixl_unavailable(self, _mock):
        from modelexpress.load_strategy.base import register_tensors
        ctx = _make_load_context()
        model = MagicMock()
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(model, ctx)
        assert ctx.nixl_manager is None

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    def test_requires_adapter_when_nixl_available(self, _mock):
        from modelexpress.load_strategy.base import register_tensors
        ctx = _make_load_context(adapter=None)
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            with pytest.raises(RuntimeError, match="engine adapter"):
                register_tensors(MagicMock(), ctx)

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch(
        "modelexpress.load_strategy.base._init_nixl_manager",
        side_effect=RuntimeError("NIXL_ERR_BACKEND"),
    )
    def test_nixl_init_failure_does_not_raise(self, _init, _avail):
        from modelexpress.load_strategy.base import register_tensors
        ctx = _make_load_context()
        model = MagicMock()
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(model, ctx)
        assert ctx.nixl_manager is None

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_tensor_registration_failure_does_not_raise(self, mock_init, _avail):
        from modelexpress.load_strategy.base import register_tensors
        mock_mgr = MagicMock()
        mock_mgr.tensor_descriptors = []
        mock_mgr.register_tensors.side_effect = RuntimeError("memory registration failed")
        mock_init.return_value = mock_mgr
        ctx = _make_load_context()
        ctx.adapter.discover_tensors = MagicMock(return_value={"t": MagicMock()})
        model = MagicMock()
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(model, ctx)


class TestRegisterTensorsReuseDiscovered:
    """Verify the reuse_discovered flag skips adapter discovery.

    Used on wake / CRIU-restore paths where the weight set is unchanged
    since initial load. Skipping discovery avoids tripping on
    post-warmup artifacts (e.g. torch._dynamo AOT compiled functions).
    """

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_reuse_skips_discovery_when_ctx_has_tensors(self, mock_init, _avail):
        from modelexpress.load_strategy.base import register_tensors
        mock_mgr = MagicMock()
        mock_mgr.tensor_descriptors = []
        mock_init.return_value = mock_mgr

        ctx = _make_load_context()
        ctx.adapter.discover_tensors = MagicMock()
        cached = {"weight_0": MagicMock(), "weight_1": MagicMock()}
        ctx.tensors = cached

        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx, reuse_discovered=True)

        ctx.adapter.discover_tensors.assert_not_called()
        assert ctx.tensors is cached
        mock_mgr.register_tensors.assert_called_once_with(cached)

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_reuse_falls_back_to_discovery_when_ctx_tensors_empty(
        self, mock_init, _avail,
    ):
        """If reuse requested but no cache, fall through to discovery."""
        from modelexpress.load_strategy.base import register_tensors
        mock_mgr = MagicMock()
        mock_mgr.tensor_descriptors = []
        mock_init.return_value = mock_mgr

        ctx = _make_load_context()
        fresh = {"fresh_w": MagicMock()}
        ctx.adapter.discover_tensors = MagicMock(return_value=fresh)
        # ctx.tensors defaults to {} in LoadContext.

        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx, reuse_discovered=True)

        ctx.adapter.discover_tensors.assert_called_once()
        assert ctx.tensors == fresh

    @patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True)
    @patch("modelexpress.load_strategy.base._init_nixl_manager")
    def test_default_behavior_unchanged(self, mock_init, _avail):
        """Default (reuse_discovered=False) must still run discovery."""
        from modelexpress.load_strategy.base import register_tensors
        mock_mgr = MagicMock()
        mock_mgr.tensor_descriptors = []
        mock_init.return_value = mock_mgr

        ctx = _make_load_context()
        fresh = {"w": MagicMock()}
        ctx.adapter.discover_tensors = MagicMock(return_value=fresh)
        # Pre-populate ctx.tensors so we can prove discovery still runs.
        ctx.tensors = {"stale": MagicMock()}

        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            register_tensors(MagicMock(), ctx)

        ctx.adapter.discover_tensors.assert_called_once()
        assert ctx.tensors == fresh


class TestNixlTransferManagerDictOwnership:
    """Verify shutdown does not mutate the caller's tensor dict.

    The reuse_discovered=True path on wake relies on the caller's
    ``ctx.tensors`` surviving across ``shutdown()`` so the next
    ``register_tensors`` can re-register them. Earlier code aliased
    the caller's dict (``self._tensors = tensors``) and then called
    ``self._tensors.clear()`` in shutdown, silently wiping the
    caller's dict.
    """

    @pytest.fixture(autouse=True)
    def _per_tensor_registration(self, monkeypatch):
        monkeypatch.setenv("MX_POOL_REG", "0")

    def _make_manager(self):
        mgr = NixlTransferManager(agent_name="test", device_id=0)
        mgr._agent = MagicMock()
        return mgr

    def test_register_takes_shallow_copy_of_caller_dict(self):
        mgr = self._make_manager()
        t = MagicMock()
        t.is_contiguous.return_value = True
        t.data_ptr.return_value = 0x1000
        t.numel.return_value = 1
        t.element_size.return_value = 1
        t.dtype = torch.float32
        caller = {"w": t}

        mgr._agent.get_local_md.return_value = b"meta"
        mgr.register_tensors(caller)

        assert mgr._tensors is not caller
        assert mgr._tensors == caller  # same tensor values

    def test_shutdown_does_not_clear_caller_dict(self):
        mgr = self._make_manager()
        t = MagicMock()
        t.is_contiguous.return_value = True
        t.data_ptr.return_value = 0x1000
        t.numel.return_value = 1
        t.element_size.return_value = 1
        t.dtype = torch.float32
        caller = {"w": t}

        mgr._agent.get_local_md.return_value = b"meta"
        mgr.register_tensors(caller)
        mgr.shutdown()

        assert caller == {"w": t}, "caller dict was mutated by shutdown"

    def test_shutdown_rebinds_internal_containers(self):
        """Defense in depth: even if a future caller aliases _tensors
        directly, shutdown should rebind rather than mutate."""
        mgr = self._make_manager()
        aliased = {"w": MagicMock()}
        mgr._tensors = aliased  # simulate hostile / future caller alias
        mgr._tensor_descriptors = [MagicMock()]

        mgr.shutdown()

        assert aliased == {"w": aliased["w"]}, (
            "shutdown mutated the externally-held dict via shared reference"
        )
        assert mgr._tensors == {}
        assert mgr._tensor_descriptors == []


class TestNixlTransferManagerAppend:
    """register_additional_tensors / deregister_tensors on a shared agent."""

    def _make_manager(self):
        mgr = NixlTransferManager(agent_name="test", device_id=0)
        mgr._agent = MagicMock()
        mgr._agent.get_agent_metadata.side_effect = [b"md-1", b"md-2", b"md-3"]
        return mgr

    @staticmethod
    def _tensor(ptr, numel=4):
        t = MagicMock()
        t.is_contiguous.return_value = True
        t.data_ptr.return_value = ptr
        t.numel.return_value = numel
        t.element_size.return_value = 2
        t.dtype = torch.bfloat16
        return t

    def test_append_keeps_existing_catalog(self):
        mgr = self._make_manager()
        target = self._tensor(0x1000)
        mgr._tensors = {"target.w": target}
        mgr._tensor_descriptors = [
            TensorDescriptor("target.w", 0x1000, 8, 0, "torch.bfloat16")
        ]

        draft = self._tensor(0x9000)
        metadata = mgr.register_additional_tensors({"mx_draft::w": draft})

        assert metadata == b"md-1"
        assert mgr.nixl_metadata == b"md-1"
        assert set(mgr._tensors) == {"target.w", "mx_draft::w"}
        assert [d.name for d in mgr.tensor_descriptors] == ["target.w", "mx_draft::w"]
        mgr._agent.register_memory.assert_called_once_with([draft], backends=ANY)

    def test_append_rejects_name_at_different_address(self):
        mgr = self._make_manager()
        mgr._tensors = {"w": self._tensor(0x1000)}
        with pytest.raises(ValueError, match="different address"):
            mgr.register_additional_tensors({"w": self._tensor(0x2000)})
        mgr._agent.register_memory.assert_not_called()

    def test_append_skips_already_registered_tensor(self):
        mgr = self._make_manager()
        same = self._tensor(0x1000)
        mgr._tensors = {"w": same}
        mgr.register_additional_tensors({"w": same})
        mgr._agent.register_memory.assert_not_called()

    def test_append_alias_keeps_both_names_without_reregistering_memory(self):
        mgr = self._make_manager()
        main = self._tensor(0x1000)
        alias = self._tensor(0x1000)
        draft = self._tensor(0x9000)
        mgr.register_tensors(
            {"_mx_pp_group_active_ranks_t": main}, force_per_tensor=True
        )
        mgr._agent.register_memory.reset_mock(return_value=True)

        mgr.register_additional_tensors(
            {
                "mx_draft::_mx_pp_group_active_ranks_t": alias,
                "mx_draft::weight": draft,
            }
        )

        assert [d.name for d in mgr.tensor_descriptors] == [
            "_mx_pp_group_active_ranks_t",
            "mx_draft::_mx_pp_group_active_ranks_t",
            "mx_draft::weight",
        ]
        mgr._agent.register_memory.assert_called_once_with([draft], backends=ANY)

        handle = mgr._agent.register_memory.return_value
        mgr.deregister_tensors(["mx_draft::weight"])
        mgr._agent.deregister_memory.assert_called_once_with(handle)
        assert "mx_draft::_mx_pp_group_active_ranks_t" in mgr._tensors

    def test_later_alias_keeps_registration_until_last_name_is_removed(self):
        mgr = self._make_manager()
        mgr._agent.get_agent_metadata.side_effect = None
        mgr._agent.get_agent_metadata.return_value = b"metadata"
        tensor = self._tensor(0x9000)
        alias = self._tensor(0x9000)

        mgr.register_additional_tensors({"draft.weight": tensor})
        mgr.register_additional_tensors({"draft.alias": alias})
        mgr._agent.register_memory.assert_called_once_with([tensor], backends=ANY)

        mgr.deregister_tensors(["draft.weight"])
        mgr._agent.deregister_memory.assert_not_called()
        assert "draft.alias" in mgr._tensors

        mgr.deregister_tensors(["draft.alias"])
        mgr._agent.deregister_memory.assert_called_once_with(
            mgr._agent.register_memory.return_value
        )

    def test_failed_metadata_refresh_rolls_back_draft_registration(self):
        mgr = self._make_manager()
        target = self._tensor(0x1000)
        mgr._tensors = {"target.w": target}
        mgr._tensor_descriptors = [
            TensorDescriptor("target.w", 0x1000, 8, 0, "torch.bfloat16")
        ]
        mgr._metadata = b"main-metadata"
        handle = MagicMock()
        mgr._agent.register_memory.return_value = handle
        mgr._agent.get_agent_metadata.side_effect = RuntimeError("metadata failed")

        with pytest.raises(RuntimeError, match="metadata failed"):
            mgr.register_additional_tensors({"mx_draft::w": self._tensor(0x9000)})

        assert list(mgr._tensors) == ["target.w"]
        assert [d.name for d in mgr.tensor_descriptors] == ["target.w"]
        assert mgr.nixl_metadata == b"main-metadata"
        assert mgr._appended_registrations == {}
        assert mgr._registered_memory == []
        mgr._agent.deregister_memory.assert_called_once_with(handle)

    def test_deregister_releases_only_appended_tensors(self):
        mgr = self._make_manager()
        target = self._tensor(0x1000)
        mgr._tensors = {"target.w": target}
        mgr._tensor_descriptors = [
            TensorDescriptor("target.w", 0x1000, 8, 0, "torch.bfloat16")
        ]
        handle = MagicMock()
        mgr._agent.register_memory.return_value = handle
        mgr.register_additional_tensors(
            {"mx_draft::a": self._tensor(0x9000), "mx_draft::b": self._tensor(0xA000)}
        )
        assert handle in mgr._registered_memory

        mgr.deregister_tensors(["target.w", "mx_draft::a"])
        mgr._agent.deregister_memory.assert_not_called()  # b still uses it
        assert set(mgr._tensors) == {"target.w", "mx_draft::b"}

        mgr.deregister_tensors(["mx_draft::b"])
        mgr._agent.deregister_memory.assert_called_once_with(handle)
        assert handle not in mgr._registered_memory
        assert set(mgr._tensors) == {"target.w"}
        assert [d.name for d in mgr.tensor_descriptors] == ["target.w"]


class TestExtendPublishedTensors:
    @staticmethod
    def _tensors(prefix):
        t = MagicMock(spec=torch.Tensor)
        t.data_ptr.return_value = 0x5000
        t.numel.return_value = 8
        t.element_size.return_value = 2
        t.dtype = torch.bfloat16
        return {f"{prefix}.weight": t}

    def test_protos_carry_tensor_memory_type(self):
        from modelexpress.metadata.publish import build_tensor_protos

        protos = build_tensor_protos(
            {"host.weight": torch.zeros(4)},
            device_id=3,
            global_rank=3,
            accelerator_backend=CudaAcceleratorBackend(),
        )
        assert protos[0].mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        assert protos[0].device_id == 0

    def test_returns_false_without_publication(self):
        from modelexpress.metadata.publish import extend_published_tensors

        assert extend_published_tensors(
            self._tensors("x"),
            device_id=7,
            worker_rank=7,
            accelerator_backend=CudaAcceleratorBackend(),
        ) is False

    def test_p2p_mode_extends_running_worker_server(self):
        from modelexpress.metadata import publish as publish_mod

        server = MagicMock()
        publish_mod._worker_servers[3] = server
        try:
            assert publish_mod.extend_published_tensors(
                self._tensors("mx_draft::mtp"),
                device_id=3,
                worker_rank=3,
                accelerator_backend=CudaAcceleratorBackend(),
            ) is True
        finally:
            publish_mod._worker_servers.pop(3, None)

        (protos,), _ = server.extend_tensors.call_args
        assert [p.name for p in protos] == ["mx_draft::mtp.weight"]

    def test_worker_server_serves_extended_manifest(self):
        from modelexpress.metadata.worker_server import WorkerGrpcServer

        server = WorkerGrpcServer(
            tensor_protos=[p2p_pb2.TensorDescriptor(name="target.w")],
            mx_source_id="src",
        )
        servicer = MagicMock()
        server._servicer = servicer
        extra = [p2p_pb2.TensorDescriptor(name="mx_draft::w")]
        server.extend_tensors(extra)

        assert [p.name for p in server._tensor_protos] == ["target.w", "mx_draft::w"]
        servicer.extend_tensors.assert_called_once_with(extra)

    def test_servicer_manifest_includes_extended_tensors(self):
        from modelexpress.metadata.worker_server import WorkerServiceServicer

        original = [p2p_pb2.TensorDescriptor(name="target.w")]
        servicer = WorkerServiceServicer(tensor_protos=original, mx_source_id="src")
        servicer.extend_tensors([p2p_pb2.TensorDescriptor(name="mx_draft::w")])

        response = servicer._tensor_manifest_response()
        assert [t.name for t in response.tensors] == ["target.w", "mx_draft::w"]
        assert [p.name for p in original] == ["target.w"]

    def test_central_mode_republishes_with_fresh_manifest_and_metadata(self):
        from modelexpress.metadata import publish as publish_mod

        mx_client = MagicMock()
        mx_client.publish_metadata.return_value = "src-id"
        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"target-only"
        publisher = MagicMock()
        publisher.mx_source_id = "src-id"
        try:
            with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), patch(
                "modelexpress.metadata.publish.PublisherThread", return_value=publisher
            ) as publisher_cls:
                publish_mod.publish_metadata_and_ready(
                    mx_client,
                    nixl_manager,
                    self._tensors("target"),
                    worker_rank=4,
                    device_id=4,
                    identity=_make_identity("my-model"),
                    worker_id="inst",
                    accelerator_backend=CudaAcceleratorBackend(),
                )
                publish_fn = publisher_cls.call_args.kwargs["publish_fn"]

                nixl_manager.nixl_metadata = b"target-and-draft"
                assert publish_mod.extend_published_tensors(
                    self._tensors("mx_draft::mtp"),
                    device_id=4,
                    worker_rank=4,
                    accelerator_backend=CudaAcceleratorBackend(),
                ) is True
                publisher.republish.assert_called_once()

                publish_fn()
        finally:
            publish_mod._central_manifests.pop(4, None)
            publish_mod._heartbeat_threads.pop(4, None)

        worker = mx_client.publish_metadata.call_args.args[1]
        assert [t.name for t in worker.tensors] == ["target.weight", "mx_draft::mtp.weight"]
        assert worker.nixl_metadata == b"target-and-draft"


class TestPublishMetadataErrorHandling:
    """Verify publish_metadata never raises."""

    def test_skips_when_no_nixl_manager(self):
        from modelexpress.load_strategy.base import publish_metadata
        ctx = _make_load_context()
        ctx.nixl_manager = None
        publish_metadata(ctx)

    @patch("modelexpress.load_strategy.base.publish_metadata_and_ready", side_effect=RuntimeError("gRPC fail"))
    def test_publish_failure_does_not_raise(self, _mock):
        from modelexpress.load_strategy.base import publish_metadata
        ctx = _make_load_context()
        ctx.nixl_manager = MagicMock()
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            publish_metadata(ctx)

    @patch("modelexpress.load_strategy.base.publish_metadata_and_ready")
    def test_publish_uses_accelerator_backend_name(
        self,
        mock_publish,
        mock_accelerator_backend_cls,
    ):
        from modelexpress.load_strategy.base import publish_metadata

        ctx = _make_load_context(
            accelerator_backend=mock_accelerator_backend_cls(name="xpu"),
        )
        ctx.nixl_manager = MagicMock()
        with patch.dict(os.environ, {"MX_SERVER_ADDRESS": "localhost:8001"}):
            publish_metadata(ctx)

        assert mock_publish.call_args.kwargs["accelerator"] == "xpu"

    def test_unpublish_uses_worker_rank_for_heartbeat_lifecycle(self):
        from modelexpress.load_strategy.base import unpublish_metadata
        from modelexpress.metadata.publish import _heartbeat_threads, _worker_servers

        ctx = _make_load_context(global_rank=4, worker_rank=0)
        heartbeat = MagicMock()
        _heartbeat_threads[ctx.worker_rank] = heartbeat
        try:
            unpublish_metadata(ctx)
        finally:
            _heartbeat_threads.pop(ctx.worker_rank, None)
            _worker_servers.pop(ctx.device_id, None)

        heartbeat.stop.assert_called_once()


class TestLoadStrategyChainRunErrorHandling:
    """Verify LoadStrategyChain.run catches exceptions from strategy.load()."""

    def test_unexpected_strategy_exception_rolls_back_before_next(self):
        from modelexpress.load_strategy import LoadStrategyChain

        call_order = []

        def exploding_load(self_or_model, *args, **kwargs):
            call_order.append("exploding")
            raise RuntimeError("unexpected crash")

        def rollback(self_or_ctx, *args, **kwargs):
            call_order.append("rollback")

        def fallback_load(self_or_model, *args, **kwargs):
            call_order.append("fallback")
            return args[0]

        ctx = _make_load_context()
        model = MagicMock()

        with patch(
            "modelexpress.load_strategy.rdma_strategy.RdmaStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.load",
            exploding_load,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.rollback",
            rollback,
        ), patch(
            "modelexpress.load_strategy.gds_strategy.GdsStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.load",
            fallback_load,
        ):
            LoadStrategyChain.run(model, ctx)

        assert call_order == ["exploding", "rollback", "fallback"]

    def test_strategy_failed_runs_rollback_before_next(self):
        from modelexpress.load_strategy import LoadStrategyChain

        call_order = []

        def failed_load(self_or_model, *args, **kwargs):
            call_order.append("failed")
            raise StrategyFailed("expected miss")

        def rollback(self_or_ctx, *args, **kwargs):
            call_order.append("rollback")

        def fallback_load(self_or_model, *args, **kwargs):
            call_order.append("fallback")
            return args[0]

        ctx = _make_load_context()
        ctx.adapter.reinit_for_retry = MagicMock(side_effect=lambda result: result)
        model = MagicMock()

        with patch(
            "modelexpress.load_strategy.rdma_strategy.RdmaStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.load",
            failed_load,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.rollback",
            rollback,
        ), patch(
            "modelexpress.load_strategy.gds_strategy.GdsStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.load",
            fallback_load,
        ):
            LoadStrategyChain.run(model, ctx)

        assert call_order == ["failed", "rollback", "fallback"]
        ctx.adapter.reinit_for_retry.assert_not_called()

    def test_strategy_recovery_error_aborts_without_fallback(self):
        from modelexpress.load_strategy import LoadStrategyChain

        call_order = []

        def failed_recovery(self_or_result, *_args, **_kwargs):
            call_order.append("failed")
            raise StrategyRecoveryError("model recovery failed")

        def rollback(self_or_ctx, *_args, **_kwargs):
            call_order.append("rollback")

        def fallback_load(self_or_result, *_args, **_kwargs):
            call_order.append("fallback")
            return self_or_result

        ctx = _make_load_context()
        with patch(
            "modelexpress.load_strategy.rdma_strategy.RdmaStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.load",
            failed_recovery,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.rollback",
            rollback,
        ), patch(
            "modelexpress.load_strategy.gds_strategy.GdsStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.load",
            fallback_load,
        ):
            with pytest.raises(StrategyRecoveryError, match="model recovery failed"):
                LoadStrategyChain.run(MagicMock(), ctx)

        assert call_order == ["failed", "rollback"]

    def test_strategy_failed_runs_rollback_and_reinit_when_mutated(self):
        from modelexpress.load_strategy import LoadStrategyChain

        call_order = []

        def failed_load(self_or_model, *args, **kwargs):
            call_order.append("failed")
            raise StrategyFailed("mutated failure", mutated=True)

        def rollback(self_or_ctx, *args, **kwargs):
            call_order.append("rollback")

        def reinit(result):
            call_order.append("reinit")
            return result

        def fallback_load(self_or_model, *args, **kwargs):
            call_order.append("fallback")
            return args[0]

        ctx = _make_load_context()
        ctx.adapter.reinit_for_retry = MagicMock(side_effect=reinit)
        model = MagicMock()

        with patch(
            "modelexpress.load_strategy.rdma_strategy.RdmaStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.load",
            failed_load,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.rollback",
            rollback,
        ), patch(
            "modelexpress.load_strategy.gds_strategy.GdsStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.load",
            fallback_load,
        ):
            LoadStrategyChain.run(model, ctx)

        assert call_order == ["failed", "rollback", "reinit", "fallback"]

    def test_strategy_failed_runs_rollback_without_reinit_when_clean(self):
        from modelexpress.load_strategy import LoadStrategyChain

        call_order = []

        def failed_load(self_or_model, *args, **kwargs):
            call_order.append("failed")
            raise StrategyFailed("clean failure", mutated=False)

        def rollback(self_or_ctx, *args, **kwargs):
            call_order.append("rollback")

        def fallback_load(self_or_model, *args, **kwargs):
            call_order.append("fallback")
            return args[0]

        ctx = _make_load_context()
        ctx.adapter.reinit_for_retry = MagicMock(side_effect=lambda result: result)
        model = MagicMock()

        with patch(
            "modelexpress.load_strategy.rdma_strategy.RdmaStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.load",
            failed_load,
        ), patch(
            "modelexpress.load_strategy.model_streamer_strategy."
            "ModelStreamerStrategy.rollback",
            rollback,
        ), patch(
            "modelexpress.load_strategy.gds_strategy.GdsStrategy.is_available",
            return_value=False,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.is_available",
            return_value=True,
        ), patch(
            "modelexpress.load_strategy.default_strategy.DefaultStrategy.load",
            fallback_load,
        ):
            LoadStrategyChain.run(model, ctx)

        assert call_order == ["failed", "rollback", "fallback"]
        ctx.adapter.reinit_for_retry.assert_not_called()


class TestDefaultStrategy:
    def test_after_native_load_failure_is_mutated(self):
        from modelexpress.load_strategy.default_strategy import DefaultStrategy

        ctx = _make_load_context()
        ctx.adapter.after_native_load = MagicMock(side_effect=RuntimeError("post load"))

        model = MagicMock()
        strategy = DefaultStrategy()
        result = LoadResult(value=model, model=model)
        with pytest.raises(StrategyFailed, match="post load") as exc:
            with _strategy_phases(strategy, result, ctx):
                strategy.load(result, ctx)

        assert exc.value.mutated is True


class TestRdmaStrategyAvailability:
    """Verify RdmaStrategy.is_available checks for MX server config."""

    def _make_strategy(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
        return RdmaStrategy()

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_unavailable_when_no_server_address(self, _mock):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        with patch.dict("os.environ", {}, clear=True):
            assert strategy.is_available(ctx) is False

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_available_when_mx_server_address_set(self, _mock):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        with patch.dict("os.environ", {"MX_SERVER_ADDRESS": "server:8001"}):
            assert strategy.is_available(ctx) is True

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_available_when_model_express_url_set(self, _mock):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        with patch.dict("os.environ", {"MODEL_EXPRESS_URL": "server:8001"}):
            assert strategy.is_available(ctx) is True

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=False)
    def test_unavailable_when_nixl_not_available(self, _mock):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        assert strategy.is_available(ctx) is False

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_unavailable_when_backend_lacks_rdma_p2p(
        self, _mock, mock_accelerator_backend_cls
    ):
        strategy = self._make_strategy()
        ctx = _make_load_context(
            accelerator_backend=mock_accelerator_backend_cls(rdma_p2p=False)
        )
        with patch.dict("os.environ", {"MX_SERVER_ADDRESS": "server:8001"}):
            assert strategy.is_available(ctx) is False

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_available_when_backend_supports_rdma_p2p(
        self, _mock, mock_accelerator_backend_cls
    ):
        strategy = self._make_strategy()
        ctx = _make_load_context(
            accelerator_backend=mock_accelerator_backend_cls(rdma_p2p=True)
        )
        with patch.dict("os.environ", {"MX_SERVER_ADDRESS": "server:8001"}):
            assert strategy.is_available(ctx) is True

    @patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True)
    def test_available_when_decentralized_backend_and_no_server_address(self, _mock):
        # Decentralized backends (REQUIRES_P2P_METADATA=True) don't need
        # a central server, so the "no server configured" gate shouldn't
        # trip. Strict `is True` check means MagicMock's auto-attribute
        # in _make_load_context's default ctx does NOT accidentally
        # trigger this path - this test has to override explicitly.
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.REQUIRES_P2P_METADATA = True
        with patch.dict("os.environ", {}, clear=True):
            assert strategy.is_available(ctx) is True


# ---------------------------------------------------------------------------
# RdmaStrategy._find_source_instances
# ---------------------------------------------------------------------------


class TestFindSourceInstances:
    def _make_strategy(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
        return RdmaStrategy()

    def test_returns_empty_when_nixl_unavailable(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=False):
            assert strategy.is_available(ctx) is False

    def test_returns_empty_when_no_instances(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=[])
        result = strategy._find_source_instances(ctx)
        assert result == []

    def test_returns_empty_when_list_sources_raises(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.list_sources.side_effect = RuntimeError("server unreachable")
        result = strategy._find_source_instances(ctx)
        assert result == []

    def test_calls_list_sources_with_ready_filter(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=[])
        strategy._find_source_instances(ctx)
        ctx.mx_client.list_sources.assert_called_once_with(
            identity=ctx.identity,
            status_filter=p2p_pb2.SOURCE_STATUS_READY,
        )

    def test_separate_draft_lists_main_identity(self):
        strategy = self._make_strategy()
        ctx = _make_load_context(p2p_source_identity=_make_identity("main"))
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=[])
        strategy._find_source_instances(ctx)
        ctx.mx_client.list_sources.assert_called_once_with(
            identity=ctx.p2p_source_identity,
            status_filter=p2p_pb2.SOURCE_STATUS_READY,
        )

    def test_filters_by_worker_rank(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        insts = [
            _make_instance_ref(worker_id="w-0", worker_rank=0),
            _make_instance_ref(worker_id="w-1", worker_rank=1),
            _make_instance_ref(worker_id="w-2", worker_rank=0),
        ]
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=insts)
        with patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            result = strategy._find_source_instances(ctx)
        assert len(result) == 2
        assert all(r.worker_rank == 0 for r in result)

    def test_returns_source_instance_refs(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        inst = _make_instance_ref()
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=[inst])
        with patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            result = strategy._find_source_instances(ctx)
        assert len(result) == 1
        assert result[0].mx_source_id == inst.mx_source_id
        assert result[0].worker_id == inst.worker_id


# ---------------------------------------------------------------------------
# RdmaStrategy._fetch_worker_metadata
# ---------------------------------------------------------------------------


class TestFetchWorkerMetadata:
    def _make_strategy(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
        return RdmaStrategy()

    def test_returns_worker_when_found(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.get_metadata.return_value = _make_metadata_resp(rank=0)
        result = strategy._fetch_worker_metadata(ctx, "src", "w-1")
        assert result is not None
        assert result.worker_rank == 0

    def test_returns_none_when_not_found(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        ctx.mx_client.get_metadata.return_value = _make_metadata_resp(found=False)
        result = strategy._fetch_worker_metadata(ctx, "src", "w-1")
        assert result is None

    def test_returns_none_when_worker_has_no_tensors(self):
        strategy = self._make_strategy()
        ctx = _make_load_context()
        empty_worker = p2p_pb2.WorkerMetadata(
            worker_rank=0, tensors=[], status=p2p_pb2.SOURCE_STATUS_READY
        )
        ctx.mx_client.get_metadata.return_value = p2p_pb2.GetMetadataResponse(
            found=True, worker=empty_worker,
        )
        result = strategy._fetch_worker_metadata(ctx, "src", "w-1")
        assert result is None


# ---------------------------------------------------------------------------
# RdmaStrategy.load (candidate iteration)
# ---------------------------------------------------------------------------


class TestRdmaStrategyLoad:
    def _setup(self, ctx, candidates, metadata_side_effects, load_raises_for=None):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        strategy = RdmaStrategy()
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(
            instances=candidates
        )
        ctx.mx_client.get_metadata.side_effect = metadata_side_effects
        attempts = []

        def fake_load_as_target(_result, _ctx, _worker, _mx_id, worker_id):
            attempts.append(worker_id)
            if load_raises_for and worker_id in load_raises_for:
                raise StrategyFailed(f"transfer failed: {worker_id}", mutated=True)
            return _result

        strategy._load_as_target = fake_load_as_target
        return strategy, attempts

    def test_returns_result_on_first_success(self):
        ctx = _make_load_context()
        candidates = [_make_instance_ref(worker_id="w-1")]
        strategy, attempts = self._setup(ctx, candidates, [_make_metadata_resp(rank=0, worker_id="w-1")])

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True), \
             patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            result = strategy.load(MagicMock(), ctx)

        assert isinstance(result, LoadResult)
        assert attempts == ["w-1"]

    def test_transfer_failure_reinitializes_and_tries_next_source(self):
        ctx = _make_load_context()
        ctx.adapter.reinit_for_retry = MagicMock(side_effect=lambda result: result)
        candidates = [
            _make_instance_ref(worker_id="w-1"),
            _make_instance_ref(worker_id="w-2"),
        ]
        strategy, attempts = self._setup(
            ctx, candidates,
            [_make_metadata_resp(rank=0, worker_id="w-1"),
             _make_metadata_resp(rank=0, worker_id="w-2")],
            load_raises_for={"w-1"},
        )

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True), \
             patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            result = strategy.load(MagicMock(), ctx)

        assert isinstance(result, LoadResult)
        assert attempts == ["w-1", "w-2"]
        ctx.adapter.reinit_for_retry.assert_called_once()

    def test_raises_strategy_failed_when_no_candidates(self):
        ctx = _make_load_context()
        ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(instances=[])
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
        strategy = RdmaStrategy()

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True):
            with pytest.raises(StrategyFailed, match="No RDMA source available") as exc:
                strategy.load(MagicMock(), ctx)
        assert exc.value.mutated is False

    def test_raises_strategy_failed_when_all_sources_fail(self):
        ctx = _make_load_context()
        candidates = [_make_instance_ref(worker_id=f"w-{i}") for i in range(3)]
        strategy, _ = self._setup(
            ctx, candidates,
            [
                p2p_pb2.GetMetadataResponse(found=False)
                for _ in range(3)
            ],
        )

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True), \
             patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            with pytest.raises(StrategyFailed, match="No RDMA source succeeded") as exc:
                strategy.load(MagicMock(), ctx)

        assert exc.value.mutated is False

    def test_skips_mismatched_accelerator_before_target(
        self,
        mock_accelerator_backend_cls,
    ):
        # An unproven cross-family pair (xpu target, rocm source) is skipped
        # even for weights; only cuda<->xpu is enabled for heterogeneous
        # weight transfer.
        ctx = _make_load_context(
            accelerator_backend=mock_accelerator_backend_cls(name="xpu"),
        )
        source_resp = _make_metadata_resp(rank=0, worker_id="w-1")
        source_resp.worker.accelerator = "rocm"
        candidates = [_make_instance_ref(worker_id="w-1")]
        strategy, attempts = self._setup(ctx, candidates, [source_resp])

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True), \
             patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            with pytest.raises(StrategyFailed, match="No RDMA source succeeded") as exc:
                strategy.load(MagicMock(), ctx)

        assert exc.value.mutated is False
        assert attempts == []

    def test_accepts_matching_xpu_accelerator(
        self,
        mock_accelerator_backend_cls,
    ):
        ctx = _make_load_context(
            accelerator_backend=mock_accelerator_backend_cls(name="xpu"),
        )
        source_resp = _make_metadata_resp(rank=0, worker_id="w-1")
        source_resp.worker.accelerator = "xpu"
        candidates = [_make_instance_ref(worker_id="w-1")]
        strategy, attempts = self._setup(ctx, candidates, [source_resp])

        with patch("modelexpress.load_strategy.nixl_p2p_strategy.is_nixl_available", return_value=True), \
             patch("modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector", return_value=_IdentitySelector()):
            result = strategy.load(MagicMock(), ctx)

        assert isinstance(result, LoadResult)
        assert attempts == ["w-1"]

    def test_prepare_phase_failure_is_mutated(self):
        """Preparing the target dummy-allocates and reshapes, so a failure
        leaves a dirty model -- and nothing is received into it."""
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = _make_load_context()
        ctx.is_reload = False
        result = LoadResult(value=MagicMock(), model=MagicMock())
        strategy = RdmaStrategy()
        strategy._receive_from_peer = MagicMock()

        ctx.adapter.prepare_rdma_target = MagicMock(side_effect=lambda result: result)
        ctx.adapter.before_rdma_receive = MagicMock(
            side_effect=RuntimeError("post-prepare failure")
        )

        with pytest.raises(StrategyFailed, match="post-prepare failure") as exc:
            strategy._load_as_target(result, ctx, MagicMock(), "mx-source", "w-1")

        assert exc.value.mutated is True
        strategy._receive_from_peer.assert_not_called()

    def test_no_source_leaves_the_model_untouched(self):
        """Without a source, the next strategy must get the model as it was.

        Preparing the target rewrites it into the source's processed layout,
        which a strategy streaming raw checkpoint weights cannot load into --
        and a miss reports itself as not mutated, so nothing would rebuild it.
        """
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = _make_load_context()
        ctx.is_reload = False
        result = LoadResult(value=MagicMock(), model=MagicMock())
        strategy = RdmaStrategy()
        strategy._find_source_instances = MagicMock(return_value=[])
        ctx.adapter.prepare_rdma_target = MagicMock()
        ctx.adapter.before_rdma_receive = MagicMock()

        with pytest.raises(StrategyFailed, match="No RDMA source") as exc:
            with _strategy_phases(strategy, result, ctx):
                strategy.load(result, ctx)

        assert exc.value.mutated is False
        ctx.adapter.prepare_rdma_target.assert_not_called()
        ctx.adapter.before_rdma_receive.assert_not_called()

    def test_each_candidate_prepares_the_target_it_receives_into(self):
        """A failed candidate leaves a reinitialized model, so the next one
        has to prepare it again."""
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = _make_load_context()
        ctx.is_reload = False
        strategy = RdmaStrategy()
        strategy._find_source_instances = MagicMock(
            return_value=[
                _make_instance_ref(worker_id="w-1"),
                _make_instance_ref(worker_id="w-2"),
            ]
        )
        strategy._fetch_worker_metadata = MagicMock(return_value=MagicMock())
        strategy._accelerator_compatible = MagicMock(return_value=True)
        strategy._receive_from_peer = MagicMock(
            side_effect=[RuntimeError("READ timed out"), None]
        )
        ctx.adapter.prepare_rdma_target = MagicMock(side_effect=lambda r: r)
        ctx.adapter.before_rdma_receive = MagicMock(side_effect=lambda r: r)
        model = MagicMock()
        ctx.adapter.reinit_for_retry = MagicMock(
            return_value=LoadResult(value=model, model=model)
        )

        with patch(
            "modelexpress.load_strategy.nixl_p2p_strategy.get_configured_selector",
            return_value=_IdentitySelector(),
        ):
            strategy.load(LoadResult(value=MagicMock(), model=MagicMock()), ctx)

        assert ctx.adapter.prepare_rdma_target.call_count == 2
        assert ctx.adapter.before_rdma_receive.call_count == 2
        ctx.adapter.reinit_for_retry.assert_called_once()

    def test_rollback_shuts_down_nixl_manager(self):
        from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

        ctx = _make_load_context()
        ctx.tensors = {"w": MagicMock()}
        manager = MagicMock()
        ctx.nixl_manager = manager

        RdmaStrategy().rollback(ctx)

        manager.shutdown.assert_called_once()
        assert ctx.nixl_manager is None
        assert ctx.tensors == {}


# ---------------------------------------------------------------------------
# publish_metadata_and_ready (metadata)
# ---------------------------------------------------------------------------


class TestPublishMetadataAndReady:
    def test_starts_publisher_with_publish_fn(self):
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        mx_client.publish_metadata.return_value = "abc123def456abcd"

        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"nixl-data"

        tensors = {}
        for i in range(3):
            t = MagicMock(spec=torch.Tensor)
            t.data_ptr.return_value = 0x1000 + i * 1024
            t.numel.return_value = 256
            t.element_size.return_value = 2
            t.dtype = torch.bfloat16
            tensors[f"layer.{i}.weight"] = t

        identity = _make_identity("my-model")
        ready_fn = MagicMock(return_value=False)
        mock_publisher = MagicMock()
        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                tensors,
                worker_rank=2,
                device_id=0,
                identity=identity,
                worker_id="inst-uuid",
                ready_fn=ready_fn,
                accelerator_backend=CudaAcceleratorBackend(),
            )

        mx_client.publish_metadata.assert_not_called()
        publisher_cls.assert_called_once()
        publisher_kwargs = publisher_cls.call_args.kwargs
        assert publisher_kwargs["mx_client"] is mx_client
        assert publisher_kwargs["worker_id"] == "inst-uuid"
        assert publisher_kwargs["worker_rank"] == 2
        assert publisher_kwargs["nixl_manager"] is nixl_manager
        assert callable(publisher_kwargs["publish_fn"])
        assert publisher_kwargs["ready_fn"] is ready_fn
        mock_publisher.start.assert_called_once()

        result = publisher_kwargs["publish_fn"]()
        assert result == "abc123def456abcd"
        mx_client.publish_metadata.assert_called_once()
        call_args = mx_client.publish_metadata.call_args
        assert call_args.args[0] is identity
        assert call_args.args[1].accelerator == "cuda"
        assert call_args.args[2] == "inst-uuid"

    def test_full_manifest_publish_dual_writes_tensor_fields(self):
        """On the full tensor-manifest publish path (MX_P2P_METADATA=0, source
        embeds the full manifest in the published WorkerMetadata), both the
        legacy `tensors` field and the newer `tensor_source` must be populated.
        Servers predating the tensor_source oneof read only `tensors`; dropping
        it leaves them with 0 tensors and targets fall back to disk load."""
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"nixl-data"

        tensors = {}
        for i in range(3):
            t = MagicMock(spec=torch.Tensor)
            t.data_ptr.return_value = 0x1000 + i * 1024
            t.numel.return_value = 256
            t.element_size.return_value = 2
            t.dtype = torch.bfloat16
            tensors[f"layer.{i}.weight"] = t

        identity = _make_identity("my-model")
        mock_publisher = MagicMock()
        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                tensors,
                worker_rank=0,
                device_id=0,
                identity=identity,
                worker_id="inst-uuid",
                accelerator_backend=CudaAcceleratorBackend(),
            )
            publisher_cls.call_args.kwargs["publish_fn"]()

        worker = mx_client.publish_metadata.call_args.args[1]
        # Legacy field — servers predating tensor_source read only from here.
        assert len(worker.tensors) == 3
        # New field — current servers read from here.
        assert len(worker.tensor_source.tensors) == 3
        assert {t.name for t in worker.tensors} == {
            "layer.0.weight", "layer.1.weight", "layer.2.weight",
        }
        assert {t.name for t in worker.tensor_source.tensors} == {
            "layer.0.weight", "layer.1.weight", "layer.2.weight",
        }

    def test_publish_without_backend_classifies_with_manager_backend(self):
        """Callers outside MX (Dynamo's GPU memory service) omit the backend."""
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"nixl-data"
        nixl_manager.accelerator_backend = CudaAcceleratorBackend()

        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.PublisherThread") as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                {"engram.weight": torch.zeros(4)},
                worker_rank=2,
                device_id=2,
                identity=_make_identity("my-model"),
                worker_id="inst-uuid",
            )
            publisher_cls.call_args.kwargs["publish_fn"]()

        (tensor,) = mx_client.publish_metadata.call_args.args[1].tensor_source.tensors
        assert tensor.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        assert tensor.device_id == 0

    def test_publish_fn_retries_publish(self):
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        mx_client.publish_metadata.side_effect = [
            _FakeRpcError(grpc.StatusCode.UNAVAILABLE, "grpc error 1"),
            _FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "grpc error 2"),
            "abc123def456abcd",
        ]

        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"data"

        identity = _make_identity()
        mock_publisher = MagicMock()
        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.time.sleep") as sleep_mock, \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                {},
                worker_rank=0,
                device_id=0,
                identity=identity,
                worker_id="w-1",
                accelerator_backend=CudaAcceleratorBackend(),
            )
            publish_fn = publisher_cls.call_args.kwargs["publish_fn"]
            result = publish_fn()

        assert result == "abc123def456abcd"
        assert mx_client.publish_metadata.call_count == 3
        assert sleep_mock.call_args_list == [call(1.0), call(2.0)]
        mock_publisher.start.assert_called_once()

    def test_publish_fn_failure_after_retries_raises_runtime_error(self):
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        mx_client.publish_metadata.side_effect = [
            _FakeRpcError(grpc.StatusCode.UNAVAILABLE, "grpc error 1"),
            _FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "grpc error 2"),
            _FakeRpcError(grpc.StatusCode.UNAVAILABLE, "grpc error 3"),
        ]

        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"data"

        identity = _make_identity()
        mock_publisher = MagicMock()
        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.time.sleep") as sleep_mock, \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                {},
                worker_rank=0,
                device_id=0,
                identity=identity,
                worker_id="w-1",
                accelerator_backend=CudaAcceleratorBackend(),
            )
            publish_fn = publisher_cls.call_args.kwargs["publish_fn"]
            with pytest.raises(RuntimeError, match="Failed to publish metadata after 3 attempts"):
                publish_fn()

        assert mx_client.publish_metadata.call_count == 3
        assert sleep_mock.call_args_list == [call(1.0), call(2.0)]
        mock_publisher.start.assert_called_once()

    def test_publish_fn_non_retryable_grpc_failure_fails_immediately(self):
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        mx_client.publish_metadata.side_effect = _FakeRpcError(
            grpc.StatusCode.PERMISSION_DENIED,
            "permission denied",
        )

        nixl_manager = MagicMock()
        nixl_manager.nixl_metadata = b"data"

        identity = _make_identity()
        mock_publisher = MagicMock()
        with patch.dict(os.environ, {"MX_P2P_METADATA": "0"}), \
             patch("modelexpress.metadata.publish.time.sleep") as sleep_mock, \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                {},
                worker_rank=0,
                device_id=0,
                identity=identity,
                worker_id="w-1",
                accelerator_backend=CudaAcceleratorBackend(),
            )
            publish_fn = publisher_cls.call_args.kwargs["publish_fn"]
            with pytest.raises(_FakeRpcError, match="permission denied"):
                publish_fn()

        assert mx_client.publish_metadata.call_count == 1
        assert sleep_mock.call_args_list == []
        mock_publisher.start.assert_called_once()

    def test_p2p_mode_starts_grpc_server_before_publish(self):
        from modelexpress.metadata.publish import publish_metadata_and_ready

        mx_client = MagicMock()
        mx_client.publish_metadata.return_value = "abc123def456abcd"

        nixl_manager = MagicMock()
        nixl_manager._listen_port = 5555
        nixl_manager.agent_name = "test-agent"

        mock_grpc_server = MagicMock()
        mock_grpc_server.start.return_value = 6555
        mock_publisher = MagicMock()

        with patch.dict(os.environ, {"MX_P2P_METADATA": "1", "MX_WORKER_HOST": "10.0.0.1"}), \
             patch("modelexpress.metadata.worker_server.WorkerGrpcServer", return_value=mock_grpc_server) as grpc_cls, \
             patch("modelexpress.metadata.publish.PublisherThread", return_value=mock_publisher) as publisher_cls:
            publish_metadata_and_ready(
                mx_client,
                nixl_manager,
                {},
                worker_rank=0,
                device_id=0,
                identity=_make_identity(),
                worker_id="w-1",
                accelerator_backend=CudaAcceleratorBackend(),
            )

            mx_client.publish_metadata.assert_not_called()
            grpc_cls.assert_called_once()
            mock_grpc_server.start.assert_called_once()

            publish_fn = publisher_cls.call_args.kwargs["publish_fn"]
            publish_fn()

        mx_client.publish_metadata.assert_called_once()
        mock_grpc_server.set_mx_source_id.assert_called_once_with("abc123def456abcd")


# ---------------------------------------------------------------------------
# storage_view / collect_module_tensors storage view tests
# ---------------------------------------------------------------------------

_skip_no_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for storage view tests"
)


class TestStorageView:
    """Verify that storage_view creates usable flat byte views (CPU tensors OK)."""

    def test_contiguous_tensor(self):
        from modelexpress.tensor_utils import storage_view
        t = torch.randn(4, 8)
        view = storage_view(t)
        assert view.data_ptr() == t.data_ptr()
        assert view.numel() == t.numel() * t.element_size()

    def test_dense_noncontiguous(self):
        """A transposed tensor that densely covers its storage."""
        from modelexpress.tensor_utils import storage_view
        t = torch.randn(4, 8).t()
        assert not t.is_contiguous()
        view = storage_view(t)
        assert view.data_ptr() == t.data_ptr()

    def test_partial_view_gets_full_storage(self):
        """A partial view (like MLA's W_UV) gets the full storage block."""
        from modelexpress.tensor_utils import storage_view
        full = torch.randn(8, 8)
        partial = full[:4]
        view = storage_view(partial)
        assert view.data_ptr() == full.data_ptr()
        assert view.numel() == full.numel() * full.element_size()

    def test_shared_storage_same_data_ptr(self):
        """Two views into the same storage produce views with the same data_ptr."""
        from modelexpress.tensor_utils import storage_view
        full = torch.randn(8, 8)
        view_a = storage_view(full[:4])
        view_b = storage_view(full[4:])
        assert view_a.data_ptr() == view_b.data_ptr()


@_skip_no_cuda
class TestCollectModuleTensorsStorageViews:
    """Verify that collect_module_tensors handles non-contiguous tensors
    via storage views instead of silently dropping them."""

    def test_noncontiguous_tensor_included(self):
        from modelexpress.tensor_utils import collect_module_tensors

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                raw = torch.randn(4, 8, device="cuda")
                self.scale = nn.Parameter(raw.t())
        m = M()
        assert not m.scale.is_contiguous()
        result = collect_module_tensors(m)
        assert "scale.__storage" in result
        assert result["scale.__storage"].data_ptr() == m.scale.data_ptr()

    def test_contiguous_tensor_registered_directly(self):
        from modelexpress.tensor_utils import collect_module_tensors

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 8, device="cuda"))
        m = M()
        result = collect_module_tensors(m)
        assert "weight" in result
        assert "weight.__storage" not in result

    def test_shared_storage_deduped(self):
        """Two views into the same storage are registered once."""
        from modelexpress.tensor_utils import collect_module_tensors

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                full = torch.randn(8, 8, device="cuda")
                self.w_uv = nn.Parameter(full[:4].t())
                self.w_uk_t = nn.Parameter(full[4:].permute(1, 0))
        m = M()
        result = collect_module_tensors(m)
        storage_keys = [k for k in result if ".__storage" in k]
        assert len(storage_keys) == 1

    def test_source_target_name_symmetry(self):
        """Both source and target produce the same tensor names."""
        from modelexpress.tensor_utils import collect_module_tensors

        def make_model():
            class M(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = nn.Parameter(torch.randn(4, 8, device="cuda"))
                    self.scale = nn.Parameter(torch.randn(4, 8, device="cuda").t())
            return M()

        source = collect_module_tensors(make_model())
        target = collect_module_tensors(make_model())
        assert set(source.keys()) == set(target.keys())


# ---------------------------------------------------------------------------
# configure_vllm_logging
# ---------------------------------------------------------------------------


class TestConfigureVllmLogging:
    """Verify modelexpress loggers inherit vLLM handlers in EngineCore subprocess."""

    @pytest.fixture(autouse=True)
    def _isolate_log_level_env(self, monkeypatch):
        """Clear MODEL_EXPRESS_LOG_LEVEL so the logging tests stay hermetic."""
        # configure_vllm_logging() reads the var at call time, so an ambient
        # value (e.g. exported on a dev box) would take the explicit-level
        # branch instead of inheriting vLLM's level. Clear it so each test
        # controls the var explicitly; tests that set it do so in their block.
        monkeypatch.delenv("MODEL_EXPRESS_LOG_LEVEL", raising=False)

    def _reset_mx_logger(self):
        """Clear any handlers/level from the modelexpress root logger."""
        mx_root = logging.getLogger("modelexpress")
        mx_root.handlers.clear()
        mx_root.setLevel(logging.NOTSET)

    def _simulate_vllm_enginecore_logging(self):
        """Reproduce vLLM 0.19.0 EngineCore: only "vllm" gets a handler."""
        self._reset_mx_logger()

        vllm_logger = logging.getLogger("vllm")
        self._saved_vllm_handlers = list(vllm_logger.handlers)
        self._saved_vllm_level = vllm_logger.level
        self._saved_vllm_propagate = vllm_logger.propagate

        vllm_logger.handlers.clear()
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
        vllm_logger.addHandler(handler)
        vllm_logger.setLevel(logging.DEBUG)
        vllm_logger.propagate = False
        return vllm_logger, handler

    def _cleanup(self, vllm_logger):
        self._reset_mx_logger()
        vllm_logger.handlers.clear()
        for h in self._saved_vllm_handlers:
            vllm_logger.addHandler(h)
        vllm_logger.setLevel(self._saved_vllm_level)
        vllm_logger.propagate = self._saved_vllm_propagate

    def test_child_loggers_visible_after_configure(self):
        from modelexpress import configure_vllm_logging

        vllm_logger, handler = self._simulate_vllm_enginecore_logging()
        try:
            configure_vllm_logging()

            mx_root = logging.getLogger("modelexpress")
            assert len(mx_root.handlers) == 1
            assert mx_root.handlers[0] is handler

            child = logging.getLogger("modelexpress.metadata")
            assert child.getEffectiveLevel() == logging.DEBUG
        finally:
            self._cleanup(vllm_logger)


    def test_no_duplicate_handlers_on_repeated_calls(self):
        from modelexpress import configure_vllm_logging

        vllm_logger, _handler = self._simulate_vllm_enginecore_logging()
        try:
            configure_vllm_logging()
            configure_vllm_logging()

            mx_root = logging.getLogger("modelexpress")
            assert len(mx_root.handlers) == 1
        finally:
            self._cleanup(vllm_logger)

    def test_log_output_actually_captured(self):
        from modelexpress import configure_vllm_logging

        vllm_logger, _ = self._simulate_vllm_enginecore_logging()
        try:
            buf = logging.handlers.MemoryHandler(capacity=100)
            vllm_logger.handlers.clear()
            vllm_logger.addHandler(buf)

            self._reset_mx_logger()
            configure_vllm_logging()

            child = logging.getLogger("modelexpress.metadata.publisher")
            child.info("Heartbeat started")

            assert len(buf.buffer) == 1
            assert "Heartbeat started" in buf.buffer[0].getMessage()
            assert buf.buffer[0].name == "modelexpress.metadata.publisher"
        finally:
            vllm_logger.removeHandler(buf)
            self._cleanup(vllm_logger)

    def test_model_express_log_level_overrides_vllm(self):
        from modelexpress import configure_vllm_logging

        vllm_logger, _handler = self._simulate_vllm_enginecore_logging()
        try:
            assert vllm_logger.level == logging.DEBUG
            with patch.dict("os.environ", {"MODEL_EXPRESS_LOG_LEVEL": "WARNING"}):
                configure_vllm_logging()
            mx_root = logging.getLogger("modelexpress")
            assert mx_root.level == logging.WARNING
        finally:
            self._cleanup(vllm_logger)

    def test_falls_back_to_vllm_level_when_env_unset(self):
        from modelexpress import configure_vllm_logging

        vllm_logger, _handler = self._simulate_vllm_enginecore_logging()
        try:
            with patch.dict("os.environ", {}, clear=False):
                os.environ.pop("MODEL_EXPRESS_LOG_LEVEL", None)
                configure_vllm_logging()
            mx_root = logging.getLogger("modelexpress")
            assert mx_root.level == logging.DEBUG
        finally:
            self._cleanup(vllm_logger)


# ---------------------------------------------------------------------------
# Compilation-state coherence across re-init (MTP target/drafter co-ownership)
# ---------------------------------------------------------------------------


class _RegisteredLayer(nn.Module):
    """Stand-in for a vLLM layer that records the prefix it registered under."""

    def __init__(self, layer_name):
        super().__init__()
        self.layer_name = layer_name


def _make_compilation_config():
    from collections import Counter
    from types import SimpleNamespace

    return SimpleNamespace(
        static_forward_context={},
        static_all_moe_layers=[],
        enabled_custom_ops=Counter(),
        compilation_time=0.0,
    )


def _initialize_model(cc, prefix):
    """Build a model under `prefix`, registering its layers the way vLLM does."""
    from types import SimpleNamespace
    from modelexpress.engines.vllm.adapter import VllmAdapter

    model = nn.Module()
    model.add_module("self_attn", _RegisteredLayer(f"{prefix}.layers.0.self_attn"))
    model.add_module("mlp", _RegisteredLayer(f"{prefix}.layers.0.mlp"))
    assert model.self_attn.layer_name not in cc.static_forward_context  # vLLM's check
    cc.static_forward_context[model.self_attn.layer_name] = model.self_attn
    cc.static_all_moe_layers.append(model.mlp.layer_name)
    cc.enabled_custom_ops["rms_norm"] += 1

    adapter = object.__new__(VllmAdapter)  # __init__ touches devices
    adapter.vllm_config = SimpleNamespace(compilation_config=cc)
    adapter.prefix = prefix
    return model, adapter


def test_unregister_leaves_co_owned_target_registrations():
    """MTP: unregistering the drafter must not drop the live target's layers."""
    cc = _make_compilation_config()
    target, _ = _initialize_model(cc, "language_model.model")
    drafter, adapter = _initialize_model(cc, "mtp")

    adapter._unregister_model_layers(drafter)

    assert cc.static_forward_context == {
        "language_model.model.layers.0.self_attn": target.self_attn
    }
    assert cc.static_all_moe_layers == ["language_model.model.layers.0.mlp"]
    assert cc.enabled_custom_ops["rms_norm"] == 2  # accumulating field untouched
    _initialize_model(cc, "mtp")  # the drafter's rebuild re-registers cleanly


def test_unregister_releases_the_discarded_model():
    """The registries must not pin the stale model across the rebuild."""
    import gc
    import weakref

    cc = _make_compilation_config()
    stale, adapter = _initialize_model(cc, "language_model.model")
    layer_ref = weakref.ref(stale.self_attn)

    adapter._unregister_model_layers(stale)
    del stale
    gc.collect()

    assert layer_ref() is None


def test_draft_retry_preserves_initialization_prefix(
    monkeypatch, mock_accelerator_backend_cls,
):
    import sys

    cc = _make_compilation_config()
    main, _ = _initialize_model(cc, "")
    draft, adapter = _initialize_model(cc, "draft")
    adapter.target_device = torch.device("cpu")
    adapter.model_config = object()
    adapter.accelerator_backend = mock_accelerator_backend_cls()

    def initialize_model(*, prefix="", **kwargs):
        return _initialize_model(cc, prefix)[0]

    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.utils"],
        "initialize_model", initialize_model,
    )
    rebuilt = adapter.reinit_for_retry(LoadResult(value=draft, model=draft))

    assert rebuilt.model.self_attn.layer_name == "draft.layers.0.self_attn"
    assert cc.static_forward_context[".layers.0.self_attn"] is main.self_attn


@pytest.mark.parametrize("native_scale_alias", [False, True])
@pytest.mark.parametrize("rebuild_fails", [False, True])
def test_retry_releases_tensors_while_caller_retains_model(
    monkeypatch, mock_accelerator_backend_cls, rebuild_fails, native_scale_alias,
):
    """Retry must free old tensors before allocating a replacement model."""
    import sys
    import weakref

    cc = _make_compilation_config()
    target, _ = _initialize_model(cc, "target")
    retained_model, adapter = _initialize_model(cc, "retry")
    retained_model.weight = nn.Parameter(torch.ones(1))
    retained_model.register_buffer("scale", torch.ones(1))
    retained_model.scratch = torch.ones(1)
    retained_model.self_attn.weight = nn.Parameter(torch.ones(1))
    retained_model.self_attn.cycle = [retained_model.self_attn]
    if native_scale_alias:
        # A native alias can retain a replaced scale parameter and its loader
        # callback outside Python's GC traversal, pinning the expert weights.
        original_scale = nn.Parameter(torch.ones(1), requires_grad=False)
        original_scale.weight_loader = retained_model.self_attn.forward
        retained_model.self_attn.weight_scale = nn.Parameter(
            torch.from_dlpack(original_scale), requires_grad=False,
        )
        del original_scale
    cached_rotary = nn.Module()
    cached_rotary.register_buffer("cos_sin_cache", torch.ones(1))
    retained_model.rotary = cached_rotary
    rotary_cache = cached_rotary.cos_sin_cache
    tensor_refs = [
        weakref.ref(tensor) for tensor in (
            retained_model.weight,
            retained_model.scale,
            retained_model.scratch,
            retained_model.self_attn.weight,
        )
    ]
    adapter.target_device = torch.device("cpu")
    adapter.model_config = object()
    adapter.accelerator_backend = mock_accelerator_backend_cls()
    result = LoadResult(value=retained_model, model=retained_model, publishable=False)

    def initialize_model(**kwargs):
        assert all(ref() is None for ref in tensor_refs)
        assert cached_rotary.cos_sin_cache is rotary_cache
        assert cc.static_forward_context == {
            "target.layers.0.self_attn": target.self_attn,
        }
        if rebuild_fails:
            raise RuntimeError("rebuild failed")
        return _initialize_model(cc, "retry")[0]

    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.utils"],
        "initialize_model",
        initialize_model,
    )
    if rebuild_fails:
        with pytest.raises(RuntimeError, match="rebuild failed"):
            adapter.reinit_for_retry(result)
        assert result.model is None and result.value is None
    else:
        rebuilt = adapter.reinit_for_retry(result)
        assert rebuilt.model is not retained_model
        assert rebuilt.value is rebuilt.model
        assert rebuilt.publishable is False
    assert adapter.accelerator_backend.empty_cache_calls == 1


def test_standalone_native_loader_does_not_receive_mx_readiness_options(monkeypatch):
    from types import SimpleNamespace
    from modelexpress.engines.vllm import loader as module

    config = SimpleNamespace(load_format="mx", model_loader_extra_config={
        "modelexpress_artifact_ready_url": "http://127.0.0.1:9007/health",
        "num_threads": 4,
    })
    loader = module.MxModelLoader(config)
    received = []

    class NativeLoader:
        def __init__(self, load_config):
            assert load_config.model_loader_extra_config == {"num_threads": 4}
        def download_model(self, model_config):
            received.append(model_config)
        def load_weights(self, model, model_config):
            received.append(model)

    monkeypatch.setattr(module, "DefaultModelLoader", NativeLoader)
    monkeypatch.setattr(module.model_prefetch, "is_enabled", lambda: False)
    loader.download_model("model-config")
    loader.load_weights("model", "model-config")
    assert received == ["model-config", "model"]
    assert config.model_loader_extra_config["modelexpress_artifact_ready_url"] == "http://127.0.0.1:9007/health"


@pytest.mark.parametrize("fmt", ["auto", "safetensors"])
def test_native_fallback_drops_streamer_options_without_mutating_config(monkeypatch, fmt):
    from modelexpress.engines.vllm.adapter import cold_start_load_config

    monkeypatch.setenv("MX_COLD_START_FORMAT", fmt)
    options = {
        "memory_limit": 8589934592,
        "concurrency": 8,
        "distributed": True,
        "cpu_weight_files": ["model-00002-of-00002.safetensors"],
        "cpu_memory_limit": 107374182400,
        "enable_multithread_load": True,
        "num_threads": 4,
    }
    config = SimpleNamespace(load_format="modelexpress", model_loader_extra_config=options)
    fallback = cold_start_load_config(config)

    assert fallback.load_format == fmt
    assert fallback.model_loader_extra_config == {"enable_multithread_load": True, "num_threads": 4}
    assert config.load_format == "modelexpress"
    assert config.model_loader_extra_config is options
    assert options["memory_limit"] == 8589934592
    assert options["concurrency"] == 8
    assert options["distributed"] is True
    assert options["cpu_weight_files"] == ["model-00002-of-00002.safetensors"]
    assert options["cpu_memory_limit"] == 107374182400
