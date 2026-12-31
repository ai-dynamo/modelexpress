# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from modelexpress_rl import ObjectStorageType
from modelexpress_rl.inference.plan import WeightSource
from modelexpress_rl.inference.engines.vllm import weight_transfer_engine
from modelexpress_rl.inference.engines.vllm.weight_transfer_engine import (
    ModelExpressWeightTransferEngine,
)


def _engine(monkeypatch, client=None, *, initialize=True):
    client = client or MagicMock()
    monkeypatch.setattr(
        "modelexpress_rl.inference.engines.vllm.weight_transfer_engine."
        "ModelExpressGeneratorClient.initialize",
        lambda config: client,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(model="test/model"),
    )
    engine = ModelExpressWeightTransferEngine(
        SimpleNamespace(),
        vllm_config,
        torch.device("cpu"),
        torch.nn.Linear(2, 2),
    )
    if initialize:
        engine.init_transfer_engine(engine.init_info_cls())
    return engine, client


@pytest.mark.parametrize(
    "model_name, init_model_name, expected_model_name",
    [
        (None, None, "test/model"),
        ("", None, "test/model"),
        ("mx_model_abc", None, "mx_model_abc"),
        ("mx_model_abc", "explicit-model", "explicit-model"),
    ],
)
def test_weight_transfer_engine_initializes_client_in_init_hook(
    monkeypatch, model_name, init_model_name, expected_model_name
):
    if model_name is None:
        monkeypatch.delenv("MX_MODEL_NAME_OVERRIDE", raising=False)
    else:
        monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", model_name)
    client = MagicMock()
    initialize = MagicMock(return_value=client)
    monkeypatch.setattr(
        "modelexpress_rl.inference.engines.vllm.weight_transfer_engine."
        "ModelExpressGeneratorClient.initialize",
        initialize,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(model="test/model"),
    )
    model = torch.nn.Linear(2, 2)
    engine = ModelExpressWeightTransferEngine(
        SimpleNamespace(), vllm_config, torch.device("cpu"), model
    )

    initialize.assert_not_called()
    engine.init_transfer_engine(engine.init_info_cls(model_name=init_model_name))

    config = initialize.call_args.args[0]
    assert config.model_name == expected_model_name
    assert vllm_config.model_config.model == "test/model"
    assert config.engine_context.model is model
    assert config.object_storage is None


@pytest.mark.parametrize(
    "seed_info",
    [{}, {"seed_checkpoint_path": None}, {"seed_checkpoint_path": "/models/launch"}],
)
def test_weight_transfer_engine_parses_vime_object_storage_init_info(
    monkeypatch, seed_info
):
    """Parse VIME object-storage metadata into generator initialization."""
    monkeypatch.delenv("MX_REFIT_CHECKPOINT_MAX_SIZE_GB", raising=False)
    client = MagicMock()
    initialize = MagicMock(return_value=client)
    monkeypatch.setattr(
        weight_transfer_engine.ModelExpressGeneratorClient,
        "initialize",
        initialize,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(model="test/model"),
    )
    model = torch.nn.Linear(2, 2)
    engine = ModelExpressWeightTransferEngine(
        SimpleNamespace(), vllm_config, torch.device("cpu"), model
    )

    init_info = {
        "model_name": "policy",
        "initial_serving_version_id": "version-c",
        "initial_base_version_id": "base-a",
        "refit_checkpoint_dir": "/cache/modelexpress",
        "server_url": "mx:8001",
        "object_storage_type": "S3",
        "object_storage_endpoint_url": "http://minio:9000",
        "object_storage_region_name": "us-west-2",
        "registration_ttl_seconds": 90,
        "lease_ttl_seconds": 60,
        "max_transfer_attempts": 4,
        "max_replay_chain_length": 17,
        "rpc_timeout_seconds": 12.5,
        **seed_info,
    }
    engine.init_transfer_engine(engine.init_info_cls(**init_info))

    config = initialize.call_args.args[0]
    assert config.model_name == "policy"
    assert config.initial_serving_version_id == "version-c"
    assert config.engine_context.model is model
    assert config.server_url == "mx:8001"
    assert config.registration_ttl_seconds == 90
    assert config.lease_ttl_seconds == 60
    assert config.max_transfer_attempts == 4
    assert config.max_replay_chain_length == 17
    assert config.rpc_timeout_seconds == 12.5
    assert config.object_storage.storage_type is ObjectStorageType.S3
    assert config.object_storage.initial_base_version_id == "base-a"
    assert config.object_storage.seed_checkpoint_path == seed_info.get(
        "seed_checkpoint_path"
    )
    assert config.object_storage.refit_checkpoint_dir == "/cache/modelexpress"
    assert config.object_storage.refit_checkpoint_max_size_gb == 2000
    assert config.object_storage.endpoint_url == "http://minio:9000"
    assert config.object_storage.region_name == "us-west-2"


@pytest.mark.parametrize(
    ("configured", "resolved_order"),
    [
        (
            "GENERATOR,OBJECT_STORAGE",
            (WeightSource.GENERATOR, WeightSource.OBJECT_STORAGE),
        ),
        (
            "OBJECT_STORAGE,GENERATOR",
            (WeightSource.OBJECT_STORAGE, WeightSource.GENERATOR),
        ),
        ("GENERATOR,OBJECT_STORAGE", (WeightSource.OBJECT_STORAGE,)),
    ],
)
def test_weight_transfer_engine_uses_resolved_source_order(
    monkeypatch, configured, resolved_order
):
    monkeypatch.setenv("MX_GENERATOR_SOURCE_ORDER", configured)
    initialize = MagicMock(return_value=MagicMock(source_order=resolved_order))
    monkeypatch.setattr(
        weight_transfer_engine.ModelExpressGeneratorClient,
        "initialize",
        initialize,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(model="test/model"),
    )
    engine = ModelExpressWeightTransferEngine(
        SimpleNamespace(),
        vllm_config,
        torch.device("cpu"),
        torch.nn.Linear(2, 2),
    )

    engine.init_transfer_engine(
        engine.init_info_cls(
            initial_base_version_id="base-a",
            seed_checkpoint_path="/models/launch",
            refit_checkpoint_dir="/cache/modelexpress",
            object_storage_type="S3",
        )
    )

    config = initialize.call_args.args[0]
    assert config.source_order == tuple(
        WeightSource[name] for name in configured.split(",")
    )
    assert engine.supports_staging
    info = engine.update_info_cls(version_id="version-a")
    client = initialize.return_value
    staged = client.stage_weight.return_value
    staged.version_id = info.version_id
    engine.stage_weights(info)
    client.apply_weight.assert_not_called()
    engine.start_weight_update()
    engine.receive_weights(info)
    engine.finish_weight_update()
    client.stage_weight.assert_called_once()
    client.apply_weight.assert_called_once_with(staged)
    staged.release.assert_called_once_with()
    engine.shutdown()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"object_storage_type": "S3"},
        {"initial_base_version_id": "base-a"},
        {"seed_checkpoint_path": "/models/launch"},
        {"refit_checkpoint_dir": "/cache/modelexpress"},
        {"object_storage_endpoint_url": "http://minio:9000"},
        {"object_storage_region_name": "us-west-2"},
    ],
)
def test_weight_transfer_engine_requires_complete_object_storage_init(
    monkeypatch,
    kwargs,
):
    engine, _client = _engine(monkeypatch, initialize=False)

    with pytest.raises(ValueError, match="object storage requires"):
        engine.init_transfer_engine(engine.init_info_cls(**kwargs))


def test_weight_transfer_engine_rejects_unknown_object_storage_type(monkeypatch):
    engine, _client = _engine(monkeypatch, initialize=False)

    with pytest.raises(ValueError, match="unsupported object_storage_type"):
        engine.init_transfer_engine(
            engine.init_info_cls(
                object_storage_type="UNKNOWN",
                initial_base_version_id="base-a",
                seed_checkpoint_path="/models/launch",
                refit_checkpoint_dir="/cache/modelexpress",
            )
        )


def test_weight_transfer_engine_applies_one_exact_version(monkeypatch):
    engine, client = _engine(monkeypatch)
    staged = client.stage_weight.return_value

    engine.start_weight_update()
    engine.update_weights({"version_id": "version-a"})
    engine.finish_weight_update()

    version = client.stage_weight.call_args.kwargs["version"]
    assert version.version_id == "version-a"
    client.apply_weight.assert_called_once_with(staged)
    staged.release.assert_called_once_with()


@pytest.fixture
def storage_engine(monkeypatch):
    engine, client = _engine(monkeypatch, initialize=False)
    client.source_order = (WeightSource.OBJECT_STORAGE,)
    engine.init_transfer_engine(
        engine.init_info_cls(
            object_storage_type="S3",
            initial_base_version_id="base-a",
            refit_checkpoint_dir="/cache/modelexpress",
        )
    )
    client.stage_weight.return_value = SimpleNamespace(
        version_id="version-a", metrics={}, release=MagicMock()
    )
    return engine, client


def test_stage_weights_prepares_once_and_applies_only_inside_pause(
    storage_engine, monkeypatch, caplog
):
    engine, client = storage_engine
    staged = client.stage_weight.return_value
    info = engine.update_info_cls(version_id="version-a")
    clock = iter([10.0, 14.5])
    monkeypatch.setattr(weight_transfer_engine, "perf_counter", lambda: next(clock))

    assert engine.supports_staging
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(engine.stage_weights, info).result()
        worker.submit(engine.stage_weights, info).result()
    client.apply_weight.assert_not_called()
    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="has not received a version"):
        engine.finish_weight_update()
    with pytest.raises(RuntimeError, match="during a weight update"):
        engine.stage_weights(info)
    with caplog.at_level(logging.INFO, logger=weight_transfer_engine.__name__):
        engine.update_weights({"version_id": "version-a"})

    client.stage_weight.assert_called_once()
    assert client.stage_weight.call_args.kwargs["version"].version_id == "version-a"
    client.apply_weight.assert_called_once_with(staged)
    assert "perf/mx_receive_stage_weight_time=4.5" in caplog.text
    assert "perf/mx_receive_prestaged=1" in caplog.text
    staged.release.assert_not_called()
    engine.finish_weight_update()
    staged.release.assert_called_once_with()


def test_stage_weights_replaces_pending_version(storage_engine):
    engine, client = storage_engine
    first = client.stage_weight.return_value
    second = SimpleNamespace(version_id="version-b", metrics={}, release=MagicMock())
    client.stage_weight.side_effect = [first, second]

    engine.stage_weights(engine.update_info_cls(version_id="version-a"))
    engine.stage_weights(engine.update_info_cls(version_id="version-b"))
    first.release.assert_called_once_with()
    engine.start_weight_update()
    engine.update_weights({"version_id": "version-b"})
    engine.finish_weight_update()
    client.apply_weight.assert_called_once_with(second)
    second.release.assert_called_once_with()


def test_failed_release_does_not_reuse_stale_handle(storage_engine):
    engine, client = storage_engine
    first = client.stage_weight.return_value
    first.release.side_effect = RuntimeError("lease expired")
    retry = SimpleNamespace(version_id="version-a", metrics={}, release=MagicMock())
    client.stage_weight.side_effect = [first, retry]
    info = engine.update_info_cls(version_id="version-a")
    engine.stage_weights(info)
    with pytest.raises(RuntimeError, match="lease expired"):
        engine.stage_weights(engine.update_info_cls(version_id="version-b"))
    engine.stage_weights(info)
    engine.start_weight_update()
    engine.receive_weights(info)
    engine.finish_weight_update()
    client.apply_weight.assert_called_once_with(retry)


def test_stage_weights_rejects_mismatched_apply(storage_engine):
    engine, client = storage_engine
    engine.stage_weights(engine.update_info_cls(version_id="version-a"))
    engine.start_weight_update()
    with pytest.raises(ValueError, match="version-a does not match.*version-b"):
        engine.update_weights({"version_id": "version-b"})
    client.apply_weight.assert_not_called()
    client.stage_weight.return_value.release.assert_called_once_with()
    engine.start_weight_update()


def test_failed_restage_drops_old_version_and_allows_retry(storage_engine):
    engine, client = storage_engine
    first = client.stage_weight.return_value
    second = SimpleNamespace(version_id="version-b", metrics={}, release=MagicMock())
    client.stage_weight.side_effect = [first, RuntimeError("fetch failed"), second]
    engine.stage_weights(engine.update_info_cls(version_id="version-a"))
    info = engine.update_info_cls(version_id="version-b")
    with pytest.raises(RuntimeError, match="fetch failed"):
        engine.stage_weights(info)
    first.release.assert_called_once_with()
    engine.stage_weights(info)
    engine.start_weight_update()
    engine.receive_weights(info)
    engine.finish_weight_update()
    client.apply_weight.assert_called_once_with(second)


@pytest.mark.parametrize("cleanup", ["reset_weight_update_target", "shutdown"])
def test_stage_weights_cleanup_before_apply(storage_engine, cleanup):
    engine, client = storage_engine
    engine.stage_weights(engine.update_info_cls(version_id="version-a"))
    getattr(engine, cleanup)()
    engine.shutdown()
    client.apply_weight.assert_not_called()
    client.stage_weight.return_value.release.assert_called_once_with()


def test_stage_weights_reserves_peer_until_reset(monkeypatch):
    engine, client = _engine(monkeypatch, initialize=False)
    client.source_order = (WeightSource.GENERATOR,)
    engine.init_transfer_engine(engine.init_info_cls())
    engine.stage_weights(engine.update_info_cls(version_id="version-a"))
    staged = client.stage_weight.return_value
    staged.release.assert_not_called()
    engine.reset_weight_update_target()
    staged.release.assert_called_once_with()
    client.apply_weight.assert_not_called()


@pytest.mark.parametrize(
    "sources",
    [
        (WeightSource.TRAINER,),
        (WeightSource.GENERATOR, WeightSource.TRAINER),
        (WeightSource.TRAINER, WeightSource.GENERATOR),
    ],
)
def test_stage_weights_rejects_trainer_in_any_position(monkeypatch, sources):
    engine, client = _engine(monkeypatch, initialize=False)
    info = engine.update_info_cls(version_id="version-a")
    with pytest.raises(RuntimeError, match="not initialized"):
        engine.stage_weights(info)
    client.source_order = sources
    engine.init_transfer_engine(engine.init_info_cls())
    assert engine.supports_staging
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(engine.stage_weights, info)
        order = ",".join(source.value for source in sources)
        with pytest.raises(RuntimeError, match=f"source order {order}") as error:
            future.result()
    assert "Omit stage_weights" in str(error.value)
    client.stage_weight.assert_not_called()
    client.apply_weight.assert_not_called()


def test_weight_transfer_engine_logs_lifecycle(monkeypatch, caplog):
    engine, client = _engine(monkeypatch, initialize=False)
    staged = SimpleNamespace(
        version_id="version-a",
        metrics={},
        release=MagicMock(),
    )
    client.stage_weight.return_value = staged
    client.apply_weight.return_value = {}

    with caplog.at_level(logging.INFO, logger=weight_transfer_engine.__name__):
        engine.init_transfer_engine(engine.init_info_cls())
        engine.start_weight_update()
        engine.update_weights({"version_id": "version-a"})
        engine.finish_weight_update()

    messages = [record.getMessage() for record in caplog.records]
    assert "ModelExpress weight transfer initialized model=test/model" in messages
    assert "ModelExpress weight update started" in messages
    assert "ModelExpress weight update receiving version=version-a" in messages
    assert "ModelExpress weight update applied version=version-a" in messages
    assert "ModelExpress weight update finished version=version-a" in messages


def test_weight_transfer_engine_logs_receiver_metrics(monkeypatch, caplog):
    engine, client = _engine(monkeypatch)
    staged = SimpleNamespace(
        metrics={
            "perf/mx_receive_prepare_time": 2.0,
            "perf/not_numeric": "ignored",
            "receiver/detail": 7.0,
        },
        release=MagicMock(),
    )
    client.stage_weight.return_value = staged
    client.apply_weight.return_value = {
        "perf/mx_receive_install_time": 3.0,
        "receiver/attempts": 1,
    }
    clock = iter([10.0, 14.5])
    monkeypatch.setattr(weight_transfer_engine, "perf_counter", lambda: next(clock))

    with caplog.at_level(logging.INFO, logger=weight_transfer_engine.__name__):
        engine.start_weight_update()
        engine.update_weights({"version_id": "version-a"})

    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("ModelExpress receiver metric")
    ] == [
        "ModelExpress receiver metric perf/mx_receive_install_time=3.0",
        "ModelExpress receiver metric perf/mx_receive_prepare_time=2.0",
        "ModelExpress receiver metric perf/mx_receive_stage_weight_time=4.5",
    ]
    staged.release.assert_not_called()

    engine.finish_weight_update()
    staged.release.assert_called_once_with()


def test_weight_transfer_engine_rejects_out_of_order_updates(monkeypatch):
    engine, client = _engine(monkeypatch)

    with pytest.raises(RuntimeError, match="has not been started"):
        engine.update_weights({"version_id": "version-a"})

    engine.start_weight_update()
    engine.update_weights({"version_id": "version-a"})
    with pytest.raises(RuntimeError, match="already received a version"):
        engine.update_weights({"version_id": "version-b"})
    client.stage_weight.assert_called_once()
    engine.finish_weight_update()


def test_weight_transfer_engine_rejects_duplicate_lifecycle_calls(monkeypatch):
    engine, client = _engine(monkeypatch)

    with pytest.raises(RuntimeError, match="already initialized"):
        engine.init_transfer_engine(engine.init_info_cls())
    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="already active"):
        engine.start_weight_update()
    with pytest.raises(RuntimeError, match="has not received a version"):
        engine.finish_weight_update()
    engine.update_weights({"version_id": "version-a"})
    engine.finish_weight_update()
    with pytest.raises(RuntimeError, match="has not been started"):
        engine.finish_weight_update()

    client.stage_weight.assert_called_once()


def test_weight_transfer_engine_rejects_start_before_initialization(monkeypatch):
    engine, client = _engine(monkeypatch, initialize=False)

    with pytest.raises(RuntimeError, match="not initialized"):
        engine.start_weight_update()

    client.stage_weight.assert_not_called()


def test_weight_transfer_engine_reset_releases_staged_version(monkeypatch):
    engine, client = _engine(monkeypatch)
    staged = client.stage_weight.return_value
    engine.start_weight_update()
    engine.update_weights({"version_id": "version-a"})

    engine.reset_weight_update_target()
    engine.reset_weight_update_target()

    staged.release.assert_called_once_with()
    engine.start_weight_update()
    engine.update_weights({"version_id": "version-b"})
    assert client.stage_weight.call_args.kwargs["version"].version_id == "version-b"


def test_weight_transfer_engine_releases_failed_update(monkeypatch):
    client = MagicMock()
    client.apply_weight.side_effect = RuntimeError("apply failed")
    engine, client = _engine(monkeypatch, client)
    staged = client.stage_weight.return_value

    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="apply failed"):
        engine.update_weights({"version_id": "version-a"})

    staged.release.assert_called_once_with()
    engine.start_weight_update()


def test_weight_transfer_engine_preserves_apply_error_when_release_fails(monkeypatch):
    client = MagicMock()
    client.apply_weight.side_effect = RuntimeError("apply failed")
    client.stage_weight.return_value.release.side_effect = RuntimeError(
        "release failed"
    )
    engine, _client = _engine(monkeypatch, client)

    engine.start_weight_update()
    with pytest.raises(RuntimeError, match="apply failed"):
        engine.update_weights({"version_id": "version-a"})

    engine.start_weight_update()


def test_weight_transfer_engine_shutdown_is_idempotent(monkeypatch):
    engine, client = _engine(monkeypatch)
    staged = client.stage_weight.return_value
    engine.start_weight_update()
    engine.update_weights({"version_id": "version-a"})

    engine.shutdown()
    engine.shutdown()

    staged.release.assert_called_once_with()
    client.close.assert_called_once_with()


def test_weight_transfer_engine_shutdown_before_initialization(monkeypatch):
    engine, client = _engine(monkeypatch, initialize=False)

    engine.shutdown()
    with pytest.raises(RuntimeError, match="shut down"):
        engine.start_weight_update()
    with pytest.raises(RuntimeError, match="shut down"):
        engine.init_transfer_engine(engine.init_info_cls())

    client.close.assert_not_called()


def test_weight_transfer_engine_ignores_vllm_trainer_transport(caplog):
    ModelExpressWeightTransferEngine.trainer_send_weights(iter(()), {})

    assert "ModelExpressTrainerClient" in caplog.text


@pytest.mark.parametrize("version_id", ["", "   ", None, 1])
def test_weight_transfer_engine_rejects_invalid_version_id(version_id):
    with pytest.raises(ValueError, match="version_id is required"):
        ModelExpressWeightTransferEngine.update_info_cls(version_id=version_id)


def test_vllm_plugin_registers_weight_transfer_engine(monkeypatch):
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    from modelexpress_rl.inference.engines.vllm import registration

    calls = []
    monkeypatch.setattr(WeightTransferEngineFactory, "_registry", {})
    monkeypatch.setattr(
        WeightTransferEngineFactory,
        "register_engine",
        lambda name, module_path, class_name: calls.append(
            (name, module_path, class_name)
        ),
    )

    registration.register_plugin_weight_transfer_engine()

    assert calls == [
        (
            "modelexpress",
            "modelexpress_rl.inference.engines.vllm.weight_transfer_engine",
            "ModelExpressWeightTransferEngine",
        )
    ]


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_checkpoint_quota_env_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_MAX_SIZE_GB", value)
    with pytest.raises(ValueError, match="MX_REFIT_CHECKPOINT_MAX_SIZE_GB"):
        ModelExpressWeightTransferEngine.init_info_cls()


def test_checkpoint_quota_env_default_and_explicit_override(monkeypatch):
    info = ModelExpressWeightTransferEngine.init_info_cls
    monkeypatch.delenv("MX_REFIT_CHECKPOINT_MAX_SIZE_GB", raising=False)
    assert info().refit_checkpoint_max_size_gb == 2000
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_MAX_SIZE_GB", "3000")
    assert info().refit_checkpoint_max_size_gb == 3000
    assert info(refit_checkpoint_max_size_gb=1000).refit_checkpoint_max_size_gb == 1000
    assert info(refit_checkpoint_max_size_gb=None).refit_checkpoint_max_size_gb is None
