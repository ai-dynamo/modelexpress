# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from modelexpress_rl import (
    ModelExpressCollectiveConfig,
    ModelExpressRefitSession,
    RefitBackend,
    RefitParticipation,
    RefitUpdate,
)
from modelexpress_rl import refit_collective_pb2 as pb
from tests.test_collective_client import FakeEngine, FakeRendezvous, fake_nccl  # noqa: F401


def collective_config(*, trainer=True, **changes):
    config = ModelExpressCollectiveConfig(
        server_url="localhost:8001",
        model_name="m",
        trainer_slots=("t0", "t1"),
        generator_slots=("g0", "g1"),
        slot_id="t0" if trainer else "g0",
        worker_id="worker",
        index_in_role=0,
        engine=FakeEngine(),
    )
    return replace(config, **changes)


def test_public_session_import_does_not_load_either_transport():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from modelexpress_rl import ModelExpressRefitSession, ModelExpressCollectiveConfig, RefitBackend, RefitUpdate
assert RefitUpdate('v').backend == RefitBackend.NIXL
assert not any(name.split('.')[0] in {'torch', 'nixl', 'nccl', 'grpc'} for name in sys.modules)
assert 'modelexpress_rl.collective' not in sys.modules
assert 'modelexpress_rl.train' not in sys.modules
assert 'modelexpress_rl.inference' not in sys.modules
""",
        ],
        check=True,
        env=os.environ.copy(),
    )


@pytest.mark.parametrize(
    "initialize",
    [
        ModelExpressRefitSession.initialize_trainer,
        ModelExpressRefitSession.initialize_generator,
    ],
)
def test_m2n_requires_explicit_selection_and_supported_config(initialize):
    with pytest.raises(ValueError, match="explicit backend"):
        initialize(collective_config())
    with pytest.raises(TypeError, match="supported engine adapter"):
        initialize(object(), backend="nccl_m2n")
    with pytest.raises(ValueError):
        initialize(object(), backend="automatic")


@pytest.mark.parametrize(
    "changes",
    [
        {"trainer_slots": ("t0", "t0")},
        {"generator_slots": ("t0",)},
        {"source_partition_count": 3},
        {"source_partition": 1},
        {"layer_groups": ()},
        {"rpc_timeout_seconds": float("nan")},
        {"rpc_timeout_seconds": 0},
    ],
)
def test_invalid_collective_configuration_fails_before_connection(changes):
    with pytest.raises(ValueError):
        collective_config(**changes)


def test_nixl_default_delegates_publication_and_release(monkeypatch):
    from modelexpress_rl import ModelExpressTrainerClient, ModelExpressTrainerConfig

    calls = []
    client = SimpleNamespace(
        worker_id="trainer",
        bind_tensors=lambda tensors: ("metadata", tensors),
        publish_version=lambda **kw: calls.append(
            ("publish", kw["version"].version_id)
        ),
        release_version=lambda **kw: calls.append(
            ("release", kw["version"].version_id)
        ),
        close=lambda: calls.append(("close",)),
    )
    monkeypatch.setattr(ModelExpressTrainerClient, "initialize", lambda config: client)
    session = ModelExpressRefitSession.initialize_trainer(ModelExpressTrainerConfig())
    assert session.backend is RefitBackend.NIXL
    assert session.participation is RefitParticipation.PUBLISH_THEN_READ
    assert session.bind_tensors({"a": 1}) == ("metadata", {"a": 1})
    update = session.create_update("catalog-version")
    session.execute(update)
    assert calls == [("publish", "catalog-version")]
    with pytest.raises(RuntimeError, match="framework acknowledgements"):
        session.wait_for_completion(update, timeout_seconds=1)
    session.release_update(update)
    session.close()
    session.close()
    assert calls == [
        ("publish", "catalog-version"),
        ("release", "catalog-version"),
        ("close",),
    ]
    with pytest.raises(RuntimeError, match="not open"):
        session.execute(update)


@pytest.mark.parametrize("fail_install", [False, True])
@pytest.mark.parametrize("fail_release", [False, True])
def test_nixl_install_releases_staged_handle(monkeypatch, fail_install, fail_release):
    from modelexpress_rl import ModelExpressGeneratorClient, ModelExpressGeneratorConfig

    calls = []

    def release():
        calls.append("release")
        if fail_release:
            raise RuntimeError("release failed")

    handle = SimpleNamespace(release=release)

    def stage_weight(*, version):
        calls.append(("stage", version.version_id))
        return handle

    def apply_weight(staged):
        assert staged is handle
        calls.append("install")
        if fail_install:
            raise RuntimeError("install failed")

    client = SimpleNamespace(
        stage_weight=stage_weight, apply_weight=apply_weight, close=lambda: None
    )
    monkeypatch.setattr(
        ModelExpressGeneratorClient, "initialize", lambda config: client
    )
    session = ModelExpressRefitSession.initialize_generator(
        ModelExpressGeneratorConfig(engine_context=object())
    )
    update = RefitUpdate("v")
    if fail_install or fail_release:
        with pytest.raises(
            RuntimeError, match="install failed" if fail_install else "release failed"
        ):
            session.execute(update)
    else:
        session.execute(update)
    assert calls == [("stage", "v"), "install", "release"]
    session.close()


@pytest.fixture
def collective_session(monkeypatch, request):
    request.getfixturevalue("fake_nccl")
    from modelexpress_rl.collective.rendezvous import CollectiveRendezvous

    class Rendezvous(FakeRendezvous):
        closed = False
        state = pb.COLLECTIVE_TRANSFER_STATE_RUNNING

        def close(self):
            self.closed = True

        def create_transfer(self, membership, version, *, key_prefix):
            self.version = version
            return SimpleNamespace(operation_id="op")

        def get_transfer(self, operation):
            return SimpleNamespace(
                operation_id=operation,
                group_id="g",
                epoch=1,
                version_id=self.version,
                model_name="m",
                state=self.state,
                failure_message="peer failed",
            )

    rz = Rendezvous()
    monkeypatch.setattr(CollectiveRendezvous, "__new__", lambda *args, **kwargs: rz)
    sessions = []

    def make(*, trainer=True, **kwargs):
        config = collective_config(trainer=trainer, **kwargs)
        factory = (
            ModelExpressRefitSession.initialize_trainer
            if trainer
            else ModelExpressRefitSession.initialize_generator
        )
        session = factory(config, backend=RefitBackend.NCCL_M2N)
        sessions.append(session)
        return session, config.engine, rz

    yield make
    for session in sessions:
        session.close()


@pytest.mark.parametrize("trainer", [True, False])
def test_real_collective_client_drives_round_and_distinguishes_fleet_completion(
    collective_session, trainer
):
    session, engine, rz = collective_session(trainer=trainer)
    assert session.participation is RefitParticipation.CONCURRENT
    with pytest.raises(RuntimeError, match="compute_plan"):
        session.create_update("v", key_prefix="test")
    session.prepare()
    update = session.create_update("v", key_prefix="test")
    with pytest.raises(ValueError, match="group and epoch"):
        session.execute(replace(update, epoch=2))
    with pytest.raises(ValueError, match="backend"):
        session.execute(RefitUpdate("v"))
    with pytest.raises(RuntimeError, match="succeed locally"):
        session.wait_for_completion(update, timeout_seconds=1)
    session.execute(update)
    assert rz.binds == [("g", 1, "op", "v")]
    assert rz.reports[-1]["succeeded"] is True
    if not trainer:
        assert engine.calls[-1] == ("finish",)
        assert ("install", 0) in engine.calls
    with pytest.raises(TimeoutError, match="every participant"):
        session.wait_for_completion(update, timeout_seconds=0.001)
    rz.state = pb.COLLECTIVE_TRANSFER_STATE_COMPLETE
    session.wait_for_completion(update, timeout_seconds=1)
    rz.state = pb.COLLECTIVE_TRANSFER_STATE_FAILED
    with pytest.raises(RuntimeError, match="peer failed"):
        session.wait_for_completion(update, timeout_seconds=1)
    rz.version = "wrong-version"
    with pytest.raises(RuntimeError, match="different update identity"):
        session.wait_for_completion(update, timeout_seconds=1)
    session.close()
    assert rz.closed
    assert engine.calls[-1] == ("cleanup",)


def test_generator_install_failure_is_reported_and_never_completed(collective_session):
    session, engine, rz = collective_session(trainer=False)

    def fail():
        raise RuntimeError("finish failed")

    engine.finish = fail
    session.prepare()
    update = session.create_update("v", key_prefix="test")
    with pytest.raises(RuntimeError, match="finish failed"):
        session.execute(update)
    assert rz.reports[-1]["succeeded"] is False
    with pytest.raises(RuntimeError, match="succeed locally"):
        session.wait_for_completion(update, timeout_seconds=1)


def test_report_retry_does_not_replay_transfer(collective_session, monkeypatch):
    import grpc
    import modelexpress_rl.collective.client as client_module

    session, engine, rz = collective_session(trainer=False)
    session.prepare()
    update = session.create_update("v", key_prefix="test")

    class Unavailable(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

    report = rz.report

    def unavailable(**kw):
        raise Unavailable()

    monkeypatch.setattr(rz, "report", unavailable)
    monkeypatch.setattr(client_module, "_SUCCESS_REPORT_ATTEMPTS", 1)
    with pytest.raises(Unavailable):
        session.execute(update)
    installed = list(engine.calls)
    with pytest.raises(RuntimeError, match="success report"):
        session.execute(replace(update, version_id="v2", operation_id="other"))
    monkeypatch.setattr(rz, "report", report)
    session.retry_report(update)
    assert engine.calls == installed
    rz.state = pb.COLLECTIVE_TRANSFER_STATE_COMPLETE
    session.wait_for_completion(update, timeout_seconds=1)


@pytest.mark.parametrize("backend", ["nixl", "nccl_m2n"])
def test_initializing_selected_backend_does_not_import_other_backend(backend):
    code = """
import sys
from types import SimpleNamespace
from modelexpress_rl import ModelExpressCollectiveConfig, ModelExpressRefitSession
if sys.argv[1] == 'nixl':
    from modelexpress_rl import ModelExpressTrainerClient, ModelExpressTrainerConfig
    ModelExpressTrainerClient.initialize = lambda config: SimpleNamespace(close=lambda: None)
    session = ModelExpressRefitSession.initialize_trainer(ModelExpressTrainerConfig())
    assert 'modelexpress_rl.collective' not in sys.modules
    assert not any(name.split('.')[0] == 'nccl' for name in sys.modules)
else:
    from tests.test_collective_client import FakeEngine
    config = ModelExpressCollectiveConfig(
        server_url='localhost:8001', model_name='m', trainer_slots=('t0', 't1'),
        generator_slots=('g0', 'g1'), slot_id='t0', worker_id='w', index_in_role=0,
        engine=FakeEngine())
    session = ModelExpressRefitSession.initialize_trainer(config, backend='nccl_m2n')
    assert 'modelexpress_rl.train' not in sys.modules
    assert 'modelexpress_rl.inference' not in sys.modules
    assert not any(name.split('.')[0] == 'nixl' for name in sys.modules)
session.close()
"""
    subprocess.run(
        [sys.executable, "-c", code, backend], check=True, env=os.environ.copy()
    )
