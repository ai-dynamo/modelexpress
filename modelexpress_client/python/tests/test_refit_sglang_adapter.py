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
    PreparedEngineTensors,
    PreparedStreamingTensors,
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_hf_refit_accepts_unquantized_model_dtypes(monkeypatch, tmp_path, dtype):
    monkeypatch.setitem(
        sys.modules, "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_rank=0)),
    )
    runner = _runner(tmp_path)
    runner.gpu_id = 0
    runner.model = SimpleNamespace(load_weights=lambda weights, weight_loader_override: None)
    runner.model_config.dtype = dtype
    runner.model_config.quantization = None
    runner.server_args.moe_runner_backend = "triton"
    context = SglangGeneratorContext(runner, WeightSource.TRAINER)
    assert _create_sglang_engine_runtime(context).full_tensor.worker_rank == 0

    runner.model_config.quantization = "fp8"
    with pytest.raises(ValueError, match="unquantized"):
        _create_sglang_engine_runtime(context)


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
def test_generator_factory_reuses_client_and_shared_config(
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
    assert runner.modelexpress_generator is generator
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


def test_trainer_nixl_factory_reuses_client_with_two_bounded_arenas(tmp_path, monkeypatch):
    runner = _runner(tmp_path)
    runner.server_args.modelexpress_config.update(
        weight_source="TRAINER",
        staging_buffer_bytes=512 * 1024**2,
        staging_buffers_count=2,
    )
    initialize = Mock()
    monkeypatch.setattr(ModelExpressGeneratorClient, "initialize", initialize)

    assert get_modelexpress_generator(runner) is get_modelexpress_generator(runner)

    initialize.assert_called_once()
    config = initialize.call_args.args[0]
    assert config.engine_context.weight_source is WeightSource.TRAINER
    assert config.staging_buffer_bytes * config.staging_buffers_count == 1024**3
    create_runtime = Mock()
    monkeypatch.setattr(sglang_runtime, "create_trainer_engine_runtime", create_runtime)
    assert _create_sglang_engine_runtime(config.engine_context) is create_runtime.return_value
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


def test_nixl_tensor_refit_uses_native_loader_dispatch_and_preserves_storage():
    from modelexpress_rl.inference.plan import PreparedEngineTensors

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros((2, 4), dtype=torch.bfloat16)
            )

        def load_weights(self, weights, *, weight_loader_override=None):
            for _, tensor in weights:
                weight_loader_override("weight", self.load_local, self.weight, tensor)

        @staticmethod
        def load_local(destination, source):
            destination.copy_(source.narrow(0, 2, 2))

    model = Model()
    installer = _SglangInstaller(
        SimpleNamespace(model=model, device="cpu", gpu_id=None),
        artifact_types=frozenset({PreparedEngineTensors, PreparedStreamingTensors}),
    )
    original = installer.fingerprint()
    capture, layout = installer.capture([("hf.weight", torch.bfloat16, (4, 4))])
    assert layout == {"weight": ((2, 4), torch.bfloat16)}
    assert not capture.unsupported and not capture.unattributed
    (recorded,) = capture.copies
    assert recorded.src_name == "hf.weight"
    assert recorded.op_chain[0][:2] == ("narrow", (0, 2, 2))
    assert model.weight.count_nonzero() == 0
    assert not hasattr(model.weight, "weight_loader")

    from modelexpress_rl.inference.plan import SourceReplayBatch
    from modelexpress_rl.refit.reshard.types import IncompleteRefit

    incomplete = PreparedEngineTensors(
        staged=SimpleNamespace(tensors=SourceReplayBatch((), capture.replay_id))
    )
    with pytest.raises(IncompleteRefit, match="all writes"):
        installer.install(incomplete)
    assert model.weight.count_nonzero() == 0

    prepared = PreparedEngineTensors(
        staged=SimpleNamespace(
            tensors=SourceReplayBatch(
                ((0, recorded, torch.ones((4, 4), dtype=torch.bfloat16)),),
                capture.replay_id,
            )
        ),
    )
    installer.install(prepared)
    assert torch.equal(model.weight, torch.ones_like(model.weight))
    assert installer.fingerprint() == original


def _capture_linear(installer, model):
    def load_weights(weights, *, weight_loader_override):
        for name, source in weights:
            weight_loader_override(name, torch.Tensor.copy_, getattr(model, name), source)

    model.load_weights = load_weights
    capture, _ = installer.capture(
        [(name, param.dtype, tuple(param.shape)) for name, param in model.named_parameters()]
    )
    return capture


def test_nixl_streaming_installs_batches_without_replacing_storage():
    from modelexpress_rl.inference.plan import PreparedStreamingTensors, SourceReplayBatch

    model = torch.nn.Linear(4, 2, dtype=torch.bfloat16)
    installer = _SglangInstaller(
        SimpleNamespace(model=model, device="cpu", gpu_id=None),
        artifact_types=frozenset({PreparedEngineTensors, PreparedStreamingTensors}),
    )
    fingerprint = installer.fingerprint()
    capture = _capture_linear(installer, model)

    def batches():
        for index, write in enumerate(capture.copies):
            parameter = getattr(model, write.param_name)
            value = torch.ones_like(parameter) if write.param_name == "weight" else torch.zeros_like(parameter)
            yield SourceReplayBatch(((index, write, value),), capture.replay_id)
            assert torch.equal(parameter, value)

    prepared = PreparedStreamingTensors(
        _batch_factory=batches,
        replay_id=capture.replay_id,
        transfer_metrics={},
    )
    installer.install(prepared)
    assert torch.equal(model.bias, torch.zeros_like(model.bias))
    assert installer.fingerprint() == fingerprint
    assert not prepared.release_blocked


def test_nixl_streaming_retains_ownership_after_a_failed_read():
    from modelexpress_rl.inference.plan import PreparedStreamingTensors, SourceReplayBatch

    model = torch.nn.Linear(4, 2, dtype=torch.bfloat16)
    installer = _SglangInstaller(
        SimpleNamespace(model=model, device="cpu", gpu_id=None),
        artifact_types=frozenset({PreparedEngineTensors, PreparedStreamingTensors}),
    )

    capture = _capture_linear(installer, model)

    def batches():
        write = capture.copies[0]
        value = torch.ones_like(getattr(model, write.param_name))
        yield SourceReplayBatch(((0, write, value),), capture.replay_id)
        raise RuntimeError("read did not finish")

    prepared = PreparedStreamingTensors(
        _batch_factory=batches,
        replay_id=capture.replay_id,
        transfer_metrics={},
    )
    with pytest.raises(RuntimeError, match="read did not finish"):
        installer.install(prepared)
    assert prepared.release_blocked


@pytest.mark.parametrize("drain_fails", [False, True])
def test_streaming_copy_failure_drains_before_releasing_buffers(monkeypatch, drain_fails):
    from modelexpress_rl.inference.plan import PreparedStreamingTensors, SourceReplayBatch

    model = torch.nn.Linear(2, 2, bias=False)
    installer = _SglangInstaller(
        SimpleNamespace(model=model, device="cpu", gpu_id=None),
        artifact_types=frozenset({PreparedEngineTensors, PreparedStreamingTensors}),
    )
    events = []
    capture = _capture_linear(installer, model)

    def batches():
        try:
            yield SourceReplayBatch(((0, capture.copies[0], torch.zeros(1)),), capture.replay_id)
        finally:
            events.append("close")

    def synchronize():
        events.append("drain")
        if drain_fails:
            raise RuntimeError("GPU drain failed")

    monkeypatch.setattr(installer, "_synchronize", synchronize)
    from modelexpress_rl.refit.reshard.types import IncompleteRefit

    prepared = PreparedStreamingTensors(batches, capture.replay_id, {})
    with pytest.raises(IncompleteRefit, match="replay shape or dtype") as error:
        installer.install(prepared)
    assert events == (["drain"] if drain_fails else ["drain", "close"])
    assert prepared.release_blocked is drain_fails
    if drain_fails:
        assert str(error.value.__cause__) == "GPU drain failed"
