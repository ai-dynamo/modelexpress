# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import modelexpress_rl.inference.engines as engines_module
import modelexpress_rl.inference.runtime as runtime_module
from uuid import uuid4

import pytest
import torch
from modelexpress import p2p_pb2
from modelexpress_rl import ObjectStorageType, WeightPayloadFormat, WeightSource
from modelexpress_rl.inference.adapter import GeneratorEngineContext
from modelexpress_rl.inference.methods.load_time_tensor import (
    InstallTimeTensorNixlUpdateMethod,
    LoadTimeTensorNixlUpdateMethod,
)
from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    EngineInstaller,
    MethodCapabilities,
    PreparedEngineTensors,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
    StreamingSettings,
    UpdateMethod,
)
from modelexpress_rl.inference.receiver import ObjectStorageGeneratorConfig
from modelexpress_rl.inference.runtime import (
    EngineRuntime,
    FullTensorEngineCapability,
    initialize_generator_runtime,
)
from modelexpress_rl.inference.version_chain import resolve_replay_chain
from modelexpress_rl.inference.session import SessionUpdate, WeightUpdateSession


class _Installer(EngineInstaller):
    @property
    def capabilities(self):
        return EngineCapabilities(artifact_types=frozenset({PreparedEngineTensors}))

    def install(self, prepared):
        return prepared


class _Method(UpdateMethod):
    def __init__(self, sources):
        self._sources = frozenset(sources)
        self.closed = False
        self.requires_full_root = False

    @property
    def capabilities(self):
        return MethodCapabilities(
            payload_formats=frozenset(
                {WeightPayloadFormat.FULL_TENSOR, WeightPayloadFormat.XOR_DELTA}
            ),
            sources=self._sources,
            artifact_type=PreparedEngineTensors,
        )

    def prepare(self, *, version, source):
        raise AssertionError("composition test does not stage weights")

    def release(self, prepared):
        pass

    def close(self):
        self.closed = True


@pytest.mark.parametrize("installation_fails", [False, True])
def test_session_uses_method_policy_for_opaque_payload(installation_fails):
    payload = object()
    method = Mock(spec=UpdateMethod)
    method.installation_context.return_value = nullcontext()
    method.can_release.return_value = False
    method.validate_release.side_effect = lambda value: UpdateMethod.validate_release(
        method, value
    )
    method.prepared_metrics.return_value = {"bytes_received": 16}
    installer = Mock(spec=EngineInstaller)
    primary = RuntimeError("installation failed")
    if installation_fails:
        installer.install.side_effect = primary
    plan = SimpleNamespace(
        version=SimpleNamespace(version_id="v1"),
        source=SimpleNamespace(kind=WeightSource.TRAINER),
        method=method,
        installer=installer,
    )
    lease = Mock()
    update = SessionUpdate(plan=plan, prepared=payload, lease=lease)
    session = WeightUpdateSession(
        resolvers=(),
        methods=(method,),
        installer=installer,
        max_transfer_attempts=1,
        start_lease=Mock(),
    )

    assert update.metrics == {"bytes_received": 16}
    method.prepared_metrics.assert_called_once_with(payload)
    if installation_fails:
        with pytest.raises(RuntimeError) as caught:
            session.apply(update)
        assert caught.value is primary
    else:
        assert session.apply(update) is installer.install.return_value
    installer.install.assert_called_once_with(payload)
    method.can_release.assert_called_once_with(payload)
    lease.close.assert_not_called()

    with pytest.raises(RuntimeError, match="cleanup is unproven"):
        session.release(update)
    assert not update.released
    method.release.assert_not_called()
    lease.close.assert_not_called()

    method.can_release.return_value = True
    session.release(update)
    method.release.assert_called_once_with(payload)
    lease.close.assert_called_once()
    assert update.released


class _P2P:
    def __init__(self, *, server_url):
        self.server_url = server_url
        self.closed = False

    def close(self):
        self.closed = True


_DEFAULT_RUNTIME_TENSORS = object()
_DEFAULT_NIXL_MANAGER = object()


def _full_tensor_engine(
    *,
    runtime_tensors=_DEFAULT_RUNTIME_TENSORS,
    nixl_manager=_DEFAULT_NIXL_MANAGER,
    trainer_update_method=LoadTimeTensorNixlUpdateMethod,
):
    if runtime_tensors is _DEFAULT_RUNTIME_TENSORS:
        runtime_tensors = {"weight": torch.ones(1)}
    if nixl_manager is _DEFAULT_NIXL_MANAGER:
        nixl_manager = object()
    return EngineRuntime(
        model_name="test/model",
        installer=_Installer(),
        full_tensor=FullTensorEngineCapability(
            generator_fingerprint=lambda: (),
            device_id=2,
            device="cuda:2",
            worker_rank=3,
            capture_layout=lambda manifest: manifest,
            runtime_tensors=runtime_tensors,
            source_worker_id=(
                "inference-worker-3" if runtime_tensors is not None else None
            ),
            unpublish_runtime_tensors=lambda: None,
            publish_runtime_tensors=lambda _version_id: None,
            build_identity=lambda version_id: p2p_pb2.SourceIdentity(
                model_name="test/model",
                revision=version_id,
            ),
            nixl_manager=nixl_manager,
            trainer_update_method=trainer_update_method,
        ),
    )


@pytest.mark.parametrize(
    ("configured_source_order", "expected_source_order"),
    [
        (
            None,
            (WeightSource.GENERATOR, WeightSource.OBJECT_STORAGE),
        ),
        (
            (WeightSource.OBJECT_STORAGE, WeightSource.GENERATOR),
            (WeightSource.OBJECT_STORAGE, WeightSource.GENERATOR),
        ),
    ],
)
def test_object_storage_runtime_preserves_source_order(
    monkeypatch,
    tmp_path,
    configured_source_order,
    expected_source_order,
):
    context = GeneratorEngineContext()
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda received, *, source_order: _full_tensor_engine(),
    )
    p2p = _P2P(server_url="mx:8000")
    monkeypatch.setattr(runtime_module, "MxClient", lambda **_kwargs: p2p)
    monkeypatch.setattr(
        runtime_module, "_NixlStagedTransfer", lambda **_kwargs: object()
    )
    full_tensor = _Method({WeightSource.GENERATOR, WeightSource.TRAINER})
    canonical = _Method({WeightSource.OBJECT_STORAGE})
    canonical.requires_full_root = True
    resolve_chain = Mock(return_value=())
    seed_copies = []
    monkeypatch.setattr(
        runtime_module,
        "RuntimeTensorNixlUpdateMethod",
        lambda **_kwargs: full_tensor,
    )
    monkeypatch.setattr(
        runtime_module,
        "CanonicalDeltaUpdateMethod",
        lambda **kwargs: seed_copies.append(kwargs["background_seed_copy"])
        or canonical,
    )
    storage = ObjectStorageGeneratorConfig(
        storage_type=ObjectStorageType.S3,
        initial_base_version_id="base-a",
        seed_checkpoint_path=Path(tmp_path / "launch"),
        refit_checkpoint_dir=Path(tmp_path / "cache"),
    )

    runtime = initialize_generator_runtime(
        engine_context=context,
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=storage,
        source_order=configured_source_order,
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=lambda: object(),
        start_lease=lambda _version_id: object(),
        resolve_replay_chain=resolve_chain,
    )

    for needs_bootstrap in (True, False):
        canonical.requires_full_root = needs_bootstrap
        resolve_chain.reset_mock()
        runtime.session._resolve_replay_chain(SimpleNamespace(version_id="target"))
        resolve_chain.assert_called_once_with("target", True)

    assert runtime.methods == (canonical, full_tensor)
    # Object-storage updates replay from the full root, not the cache head.
    assert seed_copies == [False]
    assert runtime.session.source_order == expected_source_order
    assert runtime.initial_version_id == "base-a"
    assert [resolver.kind for resolver in runtime.session._resolvers] == list(
        expected_source_order
    )
    generator_resolvers = [
        resolver
        for resolver in runtime.session._resolvers
        if resolver.kind is WeightSource.GENERATOR
    ]
    if generator_resolvers:
        assert generator_resolvers[0]._worker_id == "inference-worker-3"
    runtime.close()
    runtime.close()
    assert canonical.closed
    assert full_tensor.closed
    assert p2p.closed


@pytest.mark.parametrize("requires_full_root", [False, True])
@pytest.mark.parametrize(
    "source_order",
    [None, (WeightSource.GENERATOR, WeightSource.OBJECT_STORAGE)],
)
@pytest.mark.parametrize(
    ("runtime_tensors", "nixl_manager"),
    [
        (None, object()),
        ({"weight": torch.ones(1)}, None),
    ],
)
def test_missing_inference_context_uses_object_storage_without_p2p(
    monkeypatch,
    tmp_path,
    source_order,
    runtime_tensors,
    nixl_manager,
    requires_full_root,
):
    context = GeneratorEngineContext()
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda received, *, source_order: _full_tensor_engine(
            runtime_tensors=runtime_tensors,
            nixl_manager=nixl_manager,
        ),
    )
    monkeypatch.setattr(
        runtime_module,
        "MxClient",
        lambda **_kwargs: pytest.fail("P2P client must not be created"),
    )
    canonical = _Method({WeightSource.OBJECT_STORAGE})
    canonical.requires_full_root = requires_full_root
    resolve_chain = Mock(return_value=())
    seed_copies = []
    monkeypatch.setattr(
        runtime_module,
        "CanonicalDeltaUpdateMethod",
        lambda **kwargs: seed_copies.append(kwargs["background_seed_copy"])
        or canonical,
    )
    storage = ObjectStorageGeneratorConfig(
        storage_type=ObjectStorageType.S3,
        initial_base_version_id="base-a",
        seed_checkpoint_path=Path(tmp_path / "launch"),
        refit_checkpoint_dir=Path(tmp_path / "cache"),
    )

    runtime = initialize_generator_runtime(
        engine_context=context,
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=storage,
        source_order=source_order,
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=lambda: object(),
        start_lease=lambda _version_id: object(),
        resolve_replay_chain=resolve_chain,
    )

    assert runtime.session.source_order == (WeightSource.OBJECT_STORAGE,)
    assert runtime.methods == (canonical,)
    assert seed_copies == [True]
    runtime.session._resolve_replay_chain(SimpleNamespace(version_id="target"))
    resolve_chain.assert_called_once_with("target", requires_full_root)

    canonical.requires_full_root = False
    versions = {
        f"v{index}": SimpleNamespace(
            version_id=f"v{index}",
            base_version_id=f"v{index - 1}" if index else None,
            payload_format=(
                WeightPayloadFormat.XOR_DELTA
                if index else WeightPayloadFormat.FULL_HF_CHECKPOINT
            ),
            object_storage=object(),
            layout_signature="",
        )
        for index in range(65)
    }
    fetched = Mock(side_effect=versions.__getitem__)
    resolve_chain.side_effect = lambda target, from_full_root: resolve_replay_chain(
        target_version_id=target,
        fetch_ready_version=fetched,
        max_chain_length=64,
        stop_before_version_id=None if from_full_root else "v63",
    )
    chain = runtime.session._resolve_replay_chain(versions["v64"])
    assert chain == (versions["v64"],)
    fetched.assert_called_once_with("v64")
    runtime.close()


@pytest.mark.parametrize(
    "trainer_update_method",
    [LoadTimeTensorNixlUpdateMethod, InstallTimeTensorNixlUpdateMethod],
)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize(
    "artifacts",
    [
        frozenset(),
        frozenset({PreparedEngineTensors}),
        frozenset({PreparedStreamingTensors}),
        frozenset({PreparedEngineTensors, PreparedStreamingTensors}),
    ],
)
@pytest.mark.parametrize("source_kind", [WeightSource.TRAINER, WeightSource.GENERATOR])
def test_runtime_validates_streaming_support_before_allocating_transfers(
    monkeypatch, bounded, artifacts, source_kind, trainer_update_method
) -> None:
    installer = Mock(capabilities=EngineCapabilities(frozenset(artifacts)))
    engine = _full_tensor_engine(trainer_update_method=trainer_update_method)
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda _context, *, source_order: EngineRuntime(
            model_name=engine.model_name,
            installer=installer,
            full_tensor=engine.full_tensor,
        ),
    )
    create_transfer = Mock(return_value=Mock(bounded_staging=bounded))
    monkeypatch.setattr(runtime_module, "_NixlStagedTransfer", create_transfer)
    monkeypatch.setattr(runtime_module, "MxClient", _P2P)
    kwargs = dict(
        engine_context=GeneratorEngineContext(),
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=None,
        source_order=(source_kind,),
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=lambda: pytest.fail("initialization must not perform source discovery"),
        start_lease=lambda _version_id: pytest.fail("initialization must not acquire leases"),
        streaming=StreamingSettings(512) if bounded else None,
    )
    expected = (
        PreparedStreamingTensors
        if bounded or trainer_update_method is InstallTimeTensorNixlUpdateMethod
        else PreparedEngineTensors
    )
    if source_kind is WeightSource.TRAINER and expected not in artifacts:
        mode = "bounded streaming" if bounded else "full-copy"
        with pytest.raises(ValueError, match=f"does not support {mode}"):
            initialize_generator_runtime(**kwargs)
        create_transfer.assert_not_called()
    else:
        runtime = initialize_generator_runtime(**kwargs)
        runtime.close()
        if source_kind is WeightSource.TRAINER:
            assert type(runtime.methods[0]) is trainer_update_method
            assert runtime.methods[0].capabilities.artifact_type is expected
            create_transfer.return_value.close.assert_called_once_with()
        else:
            create_transfer.assert_not_called()


def test_packed_trainer_runtime_accepts_direct_installation(monkeypatch):
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "123")
    register = Mock()
    monkeypatch.setattr(
        "modelexpress_rl.inference.methods.buffered_trainer.RegisteredDestination._register",
        register,
    )
    engine = _full_tensor_engine()
    installer = Mock(
        capabilities=EngineCapabilities(frozenset({PreparedRuntimeTensors}))
    )
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda _context, *, source_order: EngineRuntime(
            model_name=engine.model_name,
            installer=installer,
            buffered_trainer=runtime_module.BufferedTrainerCapability(
                0, torch.device("cuda", 0), "3", dict
            ),
        ),
    )
    create_transfer = Mock()
    monkeypatch.setattr(runtime_module, "_NixlStagedTransfer", create_transfer)
    runtime = initialize_generator_runtime(
        engine_context=GeneratorEngineContext(),
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=None,
        source_order=(WeightSource.TRAINER,),
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=Mock(),
        start_lease=Mock(),
    )
    try:
        assert runtime.methods[0].capabilities.artifact_type is PreparedRuntimeTensors
        assert runtime.methods[0]._timeout == 123
        register.assert_called_once_with({})
        create_transfer.assert_not_called()
    finally:
        runtime.close()


@pytest.mark.parametrize("source_order", [None, (WeightSource.TRAINER,)])
def test_trainer_runtime_without_peers_does_not_open_listener(monkeypatch, source_order):
    context = GeneratorEngineContext()
    create_engine = Mock(
        return_value=_full_tensor_engine(runtime_tensors=None)
        if source_order is None
        else _full_tensor_engine()
    )
    monkeypatch.setattr(engines_module, "_create_engine_runtime", create_engine)
    transfer_kwargs = {}

    def create_transfer(**kwargs):
        transfer_kwargs.update(kwargs)
        return Mock(bounded_staging=False)

    monkeypatch.setattr(runtime_module, "_NixlStagedTransfer", create_transfer)

    runtime = initialize_generator_runtime(
        engine_context=context,
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=None,
        source_order=source_order,
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=lambda: object(),
        start_lease=lambda _version_id: object(),
    )

    assert WeightSource.TRAINER in create_engine.call_args.kwargs["source_order"]
    assert runtime.session.source_order == (WeightSource.TRAINER,)
    assert transfer_kwargs["listen_port"] is None
    assert callable(transfer_kwargs["capture_layout"])
    assert callable(transfer_kwargs["generator_fingerprint"])
    assert runtime.p2p_client is None
    runtime.close()


def test_object_storage_runtime_survives_p2p_initialization_failure(
    monkeypatch,
    tmp_path,
):
    context = GeneratorEngineContext()
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda received, *, source_order: _full_tensor_engine(),
    )
    p2p = _P2P(server_url="mx:8000")
    monkeypatch.setattr(runtime_module, "MxClient", lambda **_kwargs: p2p)
    monkeypatch.setattr(
        runtime_module,
        "RuntimeTensorNixlUpdateMethod",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("NIXL unavailable")),
    )
    canonical = _Method({WeightSource.OBJECT_STORAGE})
    monkeypatch.setattr(
        runtime_module,
        "CanonicalDeltaUpdateMethod",
        lambda **_kwargs: canonical,
    )
    storage = ObjectStorageGeneratorConfig(
        storage_type=ObjectStorageType.S3,
        initial_base_version_id="base-a",
        seed_checkpoint_path=Path(tmp_path / "launch"),
        refit_checkpoint_dir=Path(tmp_path / "cache"),
    )

    runtime = initialize_generator_runtime(
        engine_context=context,
        worker_id="generator-3",
        server_url="mx:8000",
        object_storage=storage,
        source_order=None,
        max_transfer_attempts=3,
        rpc_timeout_seconds=30,
        service=lambda: object(),
        start_lease=lambda _version_id: object(),
    )

    assert runtime.methods == (canonical,)
    assert runtime.session.source_order == (WeightSource.OBJECT_STORAGE,)
    assert [resolver.kind for resolver in runtime.session._resolvers] == [
        WeightSource.OBJECT_STORAGE
    ]
    assert p2p.closed
    runtime.close()
    assert canonical.closed


def test_generator_runtime_closes_resources_when_resolver_creation_fails(
    monkeypatch,
):
    context = GeneratorEngineContext()
    monkeypatch.setattr(
        engines_module, "_create_engine_runtime", lambda received, *, source_order: _full_tensor_engine()
    )
    p2p = _P2P(server_url="mx:8000")
    monkeypatch.setattr(runtime_module, "MxClient", lambda **_kwargs: p2p)
    monkeypatch.setattr(
        runtime_module, "_NixlStagedTransfer", lambda **_kwargs: object()
    )
    full_tensor = _Method({WeightSource.GENERATOR, WeightSource.TRAINER})
    monkeypatch.setattr(
        runtime_module,
        "RuntimeTensorNixlUpdateMethod",
        lambda **_kwargs: full_tensor,
    )
    monkeypatch.setattr(
        runtime_module,
        "GeneratorSourceResolver",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("resolver failed")),
    )

    with pytest.raises(RuntimeError, match="resolver failed"):
        initialize_generator_runtime(
            engine_context=context,
            worker_id="generator-3",
            server_url="mx:8000",
            object_storage=None,
            source_order=(WeightSource.GENERATOR,),
            max_transfer_attempts=3,
            rpc_timeout_seconds=30,
            service=lambda: object(),
            start_lease=lambda _version_id: object(),
        )

    assert full_tensor.closed
    assert p2p.closed


@pytest.mark.parametrize("blocked_first", [False, True])
def test_runtime_close_keeps_all_resources_when_streaming_cleanup_is_unproven(
    blocked_first
):
    from types import SimpleNamespace

    from modelexpress_rl.inference.methods import LoadTimeTensorNixlUpdateMethod
    from modelexpress_rl.inference.plan import PreparedStreamingTensors
    from modelexpress_rl.inference.runtime import GeneratorRuntime

    arena = torch.ones(2)
    closed = []
    transfer = SimpleNamespace(arena=arena, close=lambda: closed.append("transfer"))
    method = LoadTimeTensorNixlUpdateMethod(transfer=transfer)
    prepared = PreparedStreamingTensors(lambda: iter(({"weight": arena},)), uuid4(), {})
    consumption = prepared.consume(lambda: None)
    consumption.__enter__()
    prepared.apply(lambda batch: None)
    method._active = prepared
    other = _Method({WeightSource.GENERATOR})
    p2p = _P2P(server_url="mx:8000")
    runtime = GeneratorRuntime(
        engine=_full_tensor_engine(),
        methods=(method, other) if blocked_first else (other, method),
        session=object(),
        p2p_client=p2p,
        initial_version_id=None,
    )

    for _ in range(2):
        with pytest.raises(RuntimeError, match="reset the process"):
            runtime.close()
        assert not runtime._closed
        assert not p2p.closed
        assert not other.closed
        assert closed == []
        assert method._active is prepared
        assert prepared._iterator is not None
        assert transfer.arena is arena

    consumption.__exit__(None, None, None)


@pytest.mark.parametrize(
    "enabled,supported,expected",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_streaming_requires_opt_in_and_engine_capability(
    monkeypatch, tmp_path, enabled, supported, expected
):
    from dataclasses import replace
    from unittest.mock import Mock
    from modelexpress_rl.inference.plan import PreparedCheckpointArtifact

    monkeypatch.setenv("MX_REFIT_FULL_STREAMING", str(enabled))
    engine = _full_tensor_engine()
    installer = Mock(
        capabilities=EngineCapabilities(
            artifact_types=frozenset({PreparedCheckpointArtifact}),
            streamed_checkpoints=supported,
        )
    )
    monkeypatch.setattr(
        engines_module,
        "_create_engine_runtime",
        lambda context, *, source_order: replace(engine, installer=installer),
    )
    canonical = _Method({WeightSource.OBJECT_STORAGE})
    constructor = Mock(return_value=canonical)
    monkeypatch.setattr(runtime_module, "CanonicalDeltaUpdateMethod", constructor)
    runtime = initialize_generator_runtime(
        engine_context=GeneratorEngineContext(),
        worker_id="generator-0",
        server_url="mx:8000",
        object_storage=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="v0",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        source_order=(WeightSource.OBJECT_STORAGE,),
        max_transfer_attempts=1,
        rpc_timeout_seconds=30,
        service=lambda: object(),
        start_lease=lambda version: object(),
    )
    assert constructor.call_args.kwargs["stream_full_checkpoints"] is expected
    runtime.close()
