# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from modelexpress_rl import ModelExpressGeneratorClient, ObjectStorageType
from modelexpress_rl.inference.engines.sglang import (
    SglangGeneratorContext,
    _create_sglang_engine_runtime,
    get_modelexpress_generator,
)
from modelexpress_rl.inference.engines.sglang.installer import _SglangInstaller
from modelexpress_rl.inference.engines.sglang import runtime as sglang_runtime
from modelexpress_rl.inference.plan import (
    PreparedCheckpointArtifact,
    WeightSource,
)
from modelexpress_rl.inference.receiver import (
    PreparedCheckpoint,
    ReceiverInstallError,
)


def _runner(tmp_path):
    checkpoint = tmp_path / "launch"
    return SimpleNamespace(
        model=object(),
        weight_updater=Mock(),
        device="cpu",
        model_config=SimpleNamespace(
            model_path=str(checkpoint),
            revision=None,
            dtype=torch.float32,
        ),
        server_args=SimpleNamespace(
            download_dir=None,
            model_loader_extra_config=None,
            modelexpress_config={
                "model_name": "model",
                "initial_base_version_id": "base-a",
                "refit_checkpoint_dir": str(tmp_path / "refit"),
            },
        ),
        loader=SimpleNamespace(
            _prepare_weights=Mock(return_value=(str(checkpoint), None, None)),
        ),
    )


def _install_sglang_modules(monkeypatch, loader=None, setup_error=None):
    @dataclass
    class Source:
        model_or_path: str
        revision: str | None
        prefix: str = ""
        fall_back_to_pt: bool = True
        allow_patterns_overrides: list[str] | None = None
        model_config: object | None = None

    class DefaultModelLoader:
        pass

    if loader is None:
        loader = DefaultModelLoader()
        loader._get_weights_iterator = Mock(return_value=iter([]))
        loader.load_weights_and_postprocess = Mock()
    else:
        DefaultModelLoader = type(loader)
    DefaultModelLoader.Source = Source

    modules = {
        name: ModuleType(name)
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.configs",
            "sglang.srt.configs.load_config",
            "sglang.srt.model_loader",
            "sglang.srt.model_loader.loader",
            "sglang.srt.model_loader.utils",
        )
    }
    modules["sglang.srt.configs.load_config"].LoadConfig = lambda **values: (
        SimpleNamespace(**values)
    )
    modules["sglang.srt.configs.load_config"].LoadFormat = SimpleNamespace(
        SAFETENSORS="safetensors"
    )
    loader_module = modules["sglang.srt.model_loader.loader"]
    loader_module.DefaultModelLoader = DefaultModelLoader
    loader_module.get_model_loader = (
        Mock(side_effect=setup_error)
        if setup_error is not None
        else lambda *_args: loader
    )
    modules["sglang.srt.model_loader.utils"].set_default_torch_dtype = lambda _dtype: (
        nullcontext()
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return loader


def _prepared(tmp_path):
    checkpoint = PreparedCheckpoint("target-a", tmp_path / "prepared", {})
    return PreparedCheckpointArtifact(checkpoint)


def test_sglang_engine_runtime_exposes_checkpoint_installer(tmp_path):
    runner = _runner(tmp_path)

    runtime = _create_sglang_engine_runtime(SglangGeneratorContext(runner))

    assert runtime.model_name == runner.model_config.model_path
    assert isinstance(runtime.installer, _SglangInstaller)
    assert runtime.full_tensor is None


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("seed_checkpoint", [None, "/models/seed"])
@pytest.mark.parametrize(
    "server_config",
    [{"url": "mx:8001"}, {"server_url": "mx:8001", "url": "unused:8001"}],
)
def test_generator_factory_uses_shared_config(
    tmp_path, monkeypatch, as_json, seed_checkpoint, server_config
):
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config.update(
        **server_config,
        seed_checkpoint_path=seed_checkpoint,
        object_storage_endpoint_url="http://minio:9000",
        object_storage_region_name="us-west-2",
        registration_ttl_seconds=60,
        lease_ttl_seconds=90,
        max_transfer_attempts=4,
        max_replay_chain_length=32,
        rpc_timeout_seconds=15.0,
        full_hf_checkpoint_interval=5,
        refit_checkpoint_max_size_gb=200,
    )
    if as_json:
        runner.server_args.modelexpress_config = json.dumps(
            runner.server_args.modelexpress_config
        )
    generator = object()
    initialize = Mock(return_value=generator)
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)

    assert get_modelexpress_generator(runner) is generator

    initialize.assert_called_once()
    config = initialize.call_args.args[0]
    assert config.engine_context.model_runner is runner
    assert config.model_name == "model"
    assert config.server_url == "mx:8001"
    assert config.registration_ttl_seconds == 60
    assert config.lease_ttl_seconds == 90
    assert config.max_transfer_attempts == 4
    assert config.max_replay_chain_length == 32
    assert config.rpc_timeout_seconds == 15.0
    assert not hasattr(config, "full_hf_checkpoint_interval")
    assert vars(config.object_storage) == {
        "endpoint_url": "http://minio:9000",
        "initial_base_version_id": "base-a",
        "seed_checkpoint_path": seed_checkpoint or str(tmp_path / "launch"),
        "region_name": "us-west-2",
        "refit_checkpoint_dir": str(tmp_path / "refit"),
        "refit_checkpoint_max_size_gb": 200,
        "storage_type": ObjectStorageType.S3,
    }
    if seed_checkpoint is None:
        runner.loader._prepare_weights.assert_called_once_with(
            runner.model_config.model_path, runner.model_config.revision, False
        )
    else:
        runner.loader._prepare_weights.assert_not_called()


@pytest.mark.parametrize(
    ("as_json", "storage_type"),
    [(False, None), (True, None), (False, "S3"), (False, "AZURE"), (True, "AZURE")],
)
def test_generator_factory_selects_provider_and_uses_shared_defaults(
    tmp_path, monkeypatch, as_json, storage_type
):
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    runner = _runner(tmp_path)
    if storage_type is not None:
        runner.server_args.modelexpress_config["object_storage_type"] = storage_type
    if as_json:
        runner.server_args.modelexpress_config = json.dumps(
            runner.server_args.modelexpress_config
        )

    get_modelexpress_generator(runner)

    config = initialize.call_args.args[0]
    assert config.object_storage.storage_type is ObjectStorageType(storage_type or "S3")
    assert config.object_storage.endpoint_url is None
    assert config.object_storage.region_name is None
    assert (
        config.max_transfer_attempts,
        config.max_replay_chain_length,
        config.rpc_timeout_seconds,
        config.object_storage.refit_checkpoint_max_size_gb,
    ) == (3, 64, 30.0, 2000)


def test_generator_factory_rejects_unknown_provider_before_loading_seed(
    tmp_path, monkeypatch
):
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config["object_storage_type"] = "unknown"

    with pytest.raises(ValueError, match="ObjectStorageType"):
        get_modelexpress_generator(runner)

    runner.loader._prepare_weights.assert_not_called()
    initialize.assert_not_called()


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("quota", [200, None])
def test_generator_factory_preserves_explicit_cache_quota(
    tmp_path, monkeypatch, as_json, quota
):
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config["refit_checkpoint_max_size_gb"] = quota
    if as_json:
        runner.server_args.modelexpress_config = json.dumps(
            runner.server_args.modelexpress_config
        )

    get_modelexpress_generator(runner)

    config = initialize.call_args.args[0]
    assert config.object_storage.refit_checkpoint_max_size_gb == quota


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize(
    "stage_process_config",
    [{}, {"stage_process": None}, {"stage_process": True}, {"stage_process": False}],
)
def test_generator_factory_passes_the_stage_process_switch(
    tmp_path, monkeypatch, as_json, stage_process_config
):
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config.update(stage_process_config)
    if as_json:
        runner.server_args.modelexpress_config = json.dumps(
            runner.server_args.modelexpress_config
        )

    get_modelexpress_generator(runner)

    # Left out or null, the client follows MX_REFIT_STAGE_PROCESS.
    config = initialize.call_args.args[0]
    assert config.stage_process is stage_process_config.get("stage_process")


def test_generator_factory_rejects_a_non_boolean_stage_process_switch(
    tmp_path, monkeypatch
):
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config["stage_process"] = "true"

    with pytest.raises(TypeError, match="stage_process must be a bool or None"):
        get_modelexpress_generator(runner)

    initialize.assert_not_called()


def test_generator_factory_can_retry_initialization(tmp_path, monkeypatch):
    runner = _runner(tmp_path)
    generator = object()
    initialize = Mock(side_effect=[RuntimeError("initialization failed"), generator])
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)

    with pytest.raises(RuntimeError, match="initialization failed"):
        get_modelexpress_generator(runner)

    assert get_modelexpress_generator(runner) is generator
    assert initialize.call_count == 2


@pytest.mark.parametrize("source", ["OBJECT_STORAGE", "TRAINER"])
def test_generator_factory_does_not_cache_on_the_runner(tmp_path, monkeypatch, source):
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config["weight_source"] = source
    first, second = Mock(), Mock()
    initialize = Mock(side_effect=[first, second])
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)

    client = get_modelexpress_generator(runner)
    assert client is first
    client.close()
    assert get_modelexpress_generator(runner) is second
    assert not hasattr(runner, "modelexpress_generator")


def test_trainer_nixl_factory_creates_client_without_staging(tmp_path, monkeypatch):
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config = {
        "model_name": "model",
        "weight_source": "TRAINER",
        "registration_ttl_seconds": 90,
        "max_transfer_attempts": 5,
    }
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)

    assert get_modelexpress_generator(runner) is initialize.return_value

    initialize.assert_called_once()
    config = initialize.call_args.args[0]
    assert config.engine_context.weight_source is WeightSource.TRAINER
    assert config.registration_ttl_seconds == 90
    assert config.max_transfer_attempts == 5
    assert config.staging_buffer_bytes is None
    create_runtime = Mock()
    monkeypatch.setattr(sglang_runtime, "create_trainer_engine_runtime", create_runtime)
    assert (
        _create_sglang_engine_runtime(config.engine_context)
        is create_runtime.return_value
    )
    create_runtime.assert_called_once_with(runner)


def test_sglang_install_uses_the_prepared_checkpoint(tmp_path, monkeypatch):
    runner = _runner(tmp_path)
    installer = _SglangInstaller(runner)
    loader = _install_sglang_modules(monkeypatch)

    installer.install(_prepared(tmp_path))

    source = loader._get_weights_iterator.call_args.args[0]
    assert Path(source.model_or_path) == tmp_path / "prepared"
    assert isinstance(source, type(loader).Source)
    assert source.allow_patterns_overrides is None
    assert source.model_config is runner.model_config
    runner.weight_updater.begin_weight_update.assert_called_once_with()
    loader.load_weights_and_postprocess.assert_called_once()


def test_sglang_install_rejects_unsupported_prepared_artifact(tmp_path):
    installer = _SglangInstaller(_runner(tmp_path))

    with pytest.raises(TypeError, match="PreparedCheckpointArtifact"):
        installer.install(object())


@pytest.mark.parametrize(
    ("setup_error", "load_error", "message"),
    [
        (RuntimeError("setup failed"), None, "setup failed"),
        (None, RuntimeError("load failed"), "load failed"),
    ],
)
def test_sglang_install_wraps_errors(
    tmp_path,
    monkeypatch,
    setup_error,
    load_error,
    message,
):
    runner = _runner(tmp_path)
    installer = _SglangInstaller(runner)

    class Loader:
        def _get_weights_iterator(self, _source):
            return iter([])

        def load_weights_and_postprocess(self, *_args):
            if load_error is not None:
                raise load_error

    _install_sglang_modules(monkeypatch, Loader(), setup_error)

    with pytest.raises(ReceiverInstallError, match=message):
        installer.install(_prepared(tmp_path))


@pytest.mark.parametrize(
    "dp_size, pp_size, quantization",
    [(1, 1, None), (1, 1, "fp8"), (2, 1, None), (1, 2, None)],
)
def test_packed_refit_uses_engine_and_rank_for_routing(
    monkeypatch, tmp_path, dp_size, pp_size, quantization
):
    parallel = SimpleNamespace(dp_size=dp_size, pp_size=pp_size, tp_rank=0)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: parallel),
    )
    runner = _runner(tmp_path)
    runner.gpu_id = 0
    runner.model_config.quantization = quantization
    runner.model_config.dtype = torch.float16
    runner.server_args.moe_runner_backend = "deep_gemm"
    runner.server_args.dist_init_addr = "engine:1234"
    if dp_size != 1 or pp_size != 1:
        with pytest.raises(ValueError, match="one rollout replica"):
            sglang_runtime.create_trainer_engine_runtime(runner)
        return
    runtime = sglang_runtime.create_trainer_engine_runtime(runner)
    assert runtime.buffered_trainer.reader_id == "engine:1234/0"
    assert runtime.buffered_trainer.is_optional is sglang_runtime._is_optional_kv_scale
    runner.weight_updater.begin_weight_update.assert_not_called()
    runtime.buffered_trainer.before_pull()
    runner.weight_updater.begin_weight_update.assert_called_once_with()


def test_only_marked_scalar_fp32_kv_scales_are_optional():
    optional = sglang_runtime._is_optional_kv_scale
    scale = torch.tensor(1.0, dtype=torch.float32)
    assert not optional("layer.attn.k_scale", scale)
    scale._skip_weight_check = True
    assert optional("layer.attn.k_scale", scale)
    assert optional("layer.attn.v_scale", scale)
    assert not optional("layer.proj.weight_scale_inv", scale)
    assert not optional("layer.attn.weight", scale)
    for other in (torch.ones(2), torch.ones(1, dtype=torch.bfloat16)):
        other._skip_weight_check = True
        assert not optional("layer.attn.k_scale", other)


@pytest.mark.parametrize("local", [False, True])
def test_attention_dp_keeps_global_tp_reader_ids(monkeypatch, tmp_path, local):
    parallel = SimpleNamespace(
        dp_size=1, pp_size=1, tp_rank=3, attn_dp_size=2,
        enable_dp_attention_local_control_broadcast=local,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: parallel),
    )
    runner = _runner(tmp_path)
    runner.gpu_id = 3
    runner.server_args.dist_init_addr = "host:1234"
    runtime = sglang_runtime.create_trainer_engine_runtime(runner)
    assert runtime.buffered_trainer.reader_id == "host:1234/3"


def test_packed_nixl_install_propagates_sglang_finalization_error():
    from modelexpress_rl.inference.plan import PreparedRuntimeTensors

    finalize = Mock(side_effect=[None, "incomplete weight update"])
    runner = SimpleNamespace(weight_updater=SimpleNamespace(end_weight_update=finalize))
    installer = _SglangInstaller(
        runner, artifact_types=frozenset({PreparedRuntimeTensors})
    )
    prepared = PreparedRuntimeTensors(staged=SimpleNamespace(tensors={}))

    assert installer.install(prepared) == {}
    finalize.assert_called_once_with(run_post_load=True)
    with pytest.raises(ReceiverInstallError, match="incomplete weight update"):
        installer.install(prepared)
