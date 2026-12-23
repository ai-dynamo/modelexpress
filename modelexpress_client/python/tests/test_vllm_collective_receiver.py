# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM weight-transfer engine over the NCCL M2N collective path.

``FakeClient`` stands in for ``RefitClientGenerator``: it runs the loader's
hooks in the client's order and writes known bytes where the wire op would.
"""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from modelexpress_rl.collective import (
    CommunicatorWedgedError,
    MeshSpec,
    MiscParam,
    ParamPlan,
    Placement,
    ReshardPlan,
    plan_digest,
    plan_from_dict,
    plan_to_dict,
)
from modelexpress_rl.inference.engines.vllm import collective, weight_transfer_engine
from modelexpress_rl.inference.engines.vllm.collective import VllmCollectiveConfig
from modelexpress_rl.inference.engines.vllm.weight_transfer_engine import (
    ModelExpressWeightTransferEngine,
)


def _entry(name, *, dst=None):
    return ParamPlan(
        name=name,
        global_shape=(4, 2),
        dtype="float32",
        partition_id=0,
        src_mesh=MeshSpec(shape=(2,)),
        src_placements=(Placement.shard(0),),
        dst_mesh=MeshSpec(shape=(2,), rank_offset=2),
        dst_placements=(dst or Placement.replicate(),),
    )


PLAN = ReshardPlan(
    bulk=[_entry("layers.0.w"), _entry("layers.1.w")],
    misc=[MiscParam("norm", (3,), "float32")],
)


def _payload(**overrides):
    payload = {
        "plan": plan_to_dict(PLAN),
        "trainer_slots": ["t0", "t1"],
        "generator_slots": ["g0", "g1"],
        "operation_key_prefix": "run",
        "layer_groups": [["layers.0.w"], ["layers.1.w"]],
        **overrides,
    }
    return json.loads(json.dumps(payload))


class Model(torch.nn.Module):
    """Holds the plan's parameters and loads them as vLLM would."""

    def __init__(self):
        super().__init__()
        self.live = {
            entry.name: torch.zeros(entry.global_shape)
            for entry in [*PLAN.bulk, *PLAN.misc]
        }
        self.batches = []
        self.reloading = False

    def load_weights(self, weights):
        assert self.reloading
        loaded = set()
        for name, tensor in weights:
            if name in self.live:
                self.live[name].copy_(tensor)
                loaded.add(name)
        self.batches.append(sorted(loaded))
        return loaded


class FakeClient:
    instances = []
    join_error = None
    round_error = None
    cleanup_error = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.groups = None
        self.calls = []
        self.peak_buffers = 0
        FakeClient.instances.append(self)

    def setup_layer_groups(self, groups):
        self.groups = groups

    def initialize(self, loader):
        self.loader = loader

    def compute_plan(self):
        if self.join_error is not None:
            raise self.join_error
        self.specs = self.loader.local_params()
        return SimpleNamespace(group_id="g", epoch=1)

    def create_operation(self, version, *, key_prefix):
        self.calls.append(("create", version, key_prefix))
        return f"op-{version}"

    def start_weight_update(self, version, operation_id):
        self.calls.append(("start", version, operation_id))
        self.loader.start_new_round(version)
        self.value = float(version)

    def _receive(self, name):
        self.specs[name].enter().buf.fill_(self.value)
        self.peak_buffers = max(self.peak_buffers, len(self.loader._received))

    def update_weights(self, version, layer_group_id):
        self.calls.append(("update", version, layer_group_id))
        if self.round_error is not None:
            raise self.round_error
        names = (
            self.groups[layer_group_id]
            if self.groups is not None
            else [entry.name for entry in PLAN.bulk]
        )
        for name in names:
            self._receive(name)
        self.loader.install(layer_group_id)

    def finish_weight_update(self, version):
        self.calls.append(("finish", version))
        for entry in PLAN.misc:
            self._receive(entry.name)
        self.loader.finish()

    def cleanup(self):
        self.calls.append(("cleanup",))
        if self.cleanup_error is not None:
            raise self.cleanup_error


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(FakeClient, "instances", [])
    monkeypatch.setattr(collective, "RefitClientGenerator", FakeClient)

    def start_reload(model):
        model.reloading = True

    def finish_reload(model, model_config, device):
        assert model.reloading and model_config.model == "test/model"
        model.reloading = False

    reload = ModuleType("vllm.model_executor.model_loader.reload")
    reload.start_reload = start_reload
    reload.finish_reload = finish_reload
    monkeypatch.setitem(sys.modules, reload.__name__, reload)
    return FakeClient


def _engine(model=None, *, rank=0, world_size=2, dp_index=0, pp=1, quantization=None):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            rank=rank,
            world_size=world_size,
            data_parallel_index=dp_index,
            pipeline_parallel_size=pp,
        ),
        model_config=SimpleNamespace(model="test/model", quantization=quantization),
    )
    return ModelExpressWeightTransferEngine(
        SimpleNamespace(), vllm_config, torch.device("cpu"), model or Model()
    )


def _init(engine, **overrides):
    engine.init_transfer_engine(
        engine.init_info_cls(transport="nccl_m2n", collective=_payload(**overrides))
    )


def _update(engine, version):
    engine.start_weight_update()
    engine.receive_weights(engine.update_info_cls(version_id=version))
    engine.finish_weight_update()


def test_plan_round_trips_through_json_with_the_same_digest():
    plan = ReshardPlan(
        bulk=[
            ParamPlan(
                name="grouped",
                global_shape=(4, 8),
                dtype="bfloat16",
                partition_id=1,
                src_mesh=MeshSpec(shape=(2, 2)),
                src_placements=(Placement.replicate(), Placement.shard(1)),
                dst_mesh=MeshSpec(shape=(2,), rank_offset=4),
                dst_placements=(Placement.shard(0),),
                group_key="experts",
            ),
            _entry("b"),
            _entry("a"),
        ],
        misc=[MiscParam("n", (3,), "float32")],
        source_partition_count=2,
    )

    decoded = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))))

    assert decoded == plan
    digest = dict(receiver_protocol="p", m2n_abi_version="v")
    assert plan_digest(decoded, **digest) == plan_digest(plan, **digest)


@pytest.mark.parametrize("missing", ["bulk", "source_partition_count"])
def test_plan_from_dict_rejects_a_malformed_plan(missing):
    payload = plan_to_dict(PLAN)
    del payload[missing]
    with pytest.raises(ValueError, match="malformed reshard plan"):
        plan_from_dict(payload)


def test_update_installs_every_parameter_of_each_version(client):
    model = Model()
    engine = _engine(model)
    _init(engine)

    for version in ("1", "2"):
        _update(engine, version)
        assert not model.reloading
        for tensor in model.live.values():
            assert torch.equal(tensor, torch.full_like(tensor, float(version)))

    joined = client.instances[0]
    assert model.batches == [["layers.0.w"], ["layers.1.w"], ["norm"]] * 2
    assert joined.calls[:5] == [
        ("create", "1", "run"),
        ("start", "1", "op-1"),
        ("update", "1", 0),
        ("update", "1", 1),
        ("finish", "1"),
    ]
    assert joined.peak_buffers == 1
    assert joined.loader._received == {}


def test_without_layer_groups_bulk_is_one_group(client):
    model = Model()
    engine = _engine(model)
    _init(engine, layer_groups=None)

    _update(engine, "3")

    assert client.instances[0].groups is None
    assert model.batches == [["layers.0.w", "layers.1.w"], ["norm"]]


@pytest.mark.parametrize(
    "rank, dp_index, offset, expected",
    [(0, 0, 0, 0), (1, 0, 0, 1), (1, 1, 0, 3), (1, 1, 4, 7)],
)
def test_each_worker_takes_its_own_slot(client, rank, dp_index, offset, expected):
    slots = [f"g{i}" for i in range(8)]
    engine = _engine(rank=rank, dp_index=dp_index)
    _init(engine, generator_slots=slots, generator_slot_offset=offset)

    kwargs = client.instances[0].kwargs
    assert kwargs["slot_id"] == f"g{expected}"
    assert kwargs["index_in_role"] == expected
    assert kwargs["worker_id"].startswith(f"g{expected}-")
    assert kwargs["model_name"] == "test/model"


def test_a_worker_without_a_declared_slot_is_refused(client):
    with pytest.raises(ValueError, match="needs generator slot 2"):
        _init(_engine(dp_index=1))
    assert client.instances == []


@pytest.mark.parametrize(
    "engine_kwargs, message",
    [({"pp": 2}, "pipeline parallelism"), ({"quantization": "fp8"}, "quantized")],
)
def test_unsupported_engines_are_refused_before_joining(client, engine_kwargs, message):
    with pytest.raises(ValueError, match=message):
        _init(_engine(**engine_kwargs))
    assert client.instances == []


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"plan": None}, "malformed reshard plan"),
        ({"trainer_slots": []}, "trainer_slots"),
        ({"generator_slots": ["g0", "g0"]}, "must not repeat"),
        ({"operation_key_prefix": " "}, "operation_key_prefix"),
        ({"generator_slot_offset": -1}, "generator_slot_offset"),
        ({"surprise": 1}, "unknown keys surprise"),
    ],
)
def test_invalid_collective_settings_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        VllmCollectiveConfig.from_dict(_payload(**overrides))


def test_sharded_destinations_are_rejected():
    plan = ReshardPlan(bulk=[_entry("w", dst=Placement.shard(0))])
    with pytest.raises(ValueError, match="must be REPLICATE"):
        VllmCollectiveConfig.from_dict(_payload(plan=plan_to_dict(plan)))


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"transport": "smoke"}, "unsupported transport"),
        ({"transport": "nccl_m2n"}, "requires collective"),
        ({"collective": {}}, "requires transport='nccl_m2n'"),
        (
            {
                "transport": "nccl_m2n",
                "collective": {},
                "refit_checkpoint_dir": "/refit",
            },
            "does not use refit_checkpoint_dir",
        ),
    ],
)
def test_init_info_rejects_mixed_transports(settings, message):
    with pytest.raises(ValueError, match=message):
        ModelExpressWeightTransferEngine.init_info_cls(**settings)


def test_names_the_model_does_not_know_fail_the_update(client):
    model = Model()
    del model.live["layers.0.w"]
    engine = _engine(model)
    _init(engine)
    engine.start_weight_update()

    with pytest.raises(RuntimeError, match="accepted none of the 1 tensor"):
        engine.receive_weights(engine.update_info_cls(version_id="1"))


def test_failed_round_leaves_the_group_and_allows_a_new_init(client, monkeypatch):
    engine = _engine()
    _init(engine)
    monkeypatch.setattr(client, "round_error", TimeoutError("peer gone"))
    engine.start_weight_update()

    with pytest.raises(TimeoutError, match="peer gone"):
        engine.receive_weights(engine.update_info_cls(version_id="1"))

    assert client.instances[0].calls[-1] == ("cleanup",)
    with pytest.raises(RuntimeError, match="weight update has not been started"):
        engine.finish_weight_update()
    with pytest.raises(RuntimeError, match="not initialized"):
        engine.start_weight_update()

    monkeypatch.setattr(client, "round_error", None)
    _init(engine)
    _update(engine, "2")


class _Exited(BaseException):
    pass


@pytest.fixture
def exits(monkeypatch):
    """Record the exit code instead of ending the test process."""
    codes = []

    def _exit(code):
        codes.append(code)
        raise _Exited

    monkeypatch.setattr(weight_transfer_engine.os, "_exit", _exit)
    monkeypatch.setattr(weight_transfer_engine.logging, "shutdown", lambda: None)
    return codes


def test_wedged_abort_ends_the_worker(client, exits, monkeypatch):
    engine = _engine()
    _init(engine)
    monkeypatch.setattr(client, "round_error", TimeoutError("peer gone"))
    monkeypatch.setattr(client, "cleanup_error", CommunicatorWedgedError("wedged"))
    engine.start_weight_update()

    with pytest.raises(_Exited):
        engine.receive_weights(engine.update_info_cls(version_id="1"))
    assert exits == [1]


def test_wedged_join_ends_the_worker(client, exits, monkeypatch):
    monkeypatch.setattr(client, "join_error", TimeoutError("peer gone"))
    monkeypatch.setattr(client, "cleanup_error", CommunicatorWedgedError("wedged"))

    with pytest.raises(_Exited):
        _init(_engine())
    assert exits == [1]


def test_ordinary_round_failure_does_not_end_the_worker(client, exits, monkeypatch):
    engine = _engine()
    _init(engine)
    monkeypatch.setattr(client, "round_error", TimeoutError("peer gone"))
    engine.start_weight_update()

    with pytest.raises(TimeoutError, match="peer gone"):
        engine.receive_weights(engine.update_info_cls(version_id="1"))
    assert exits == []


def test_failed_join_cleans_up_and_leaves_the_engine_uninitialized(client, monkeypatch):
    engine = _engine()
    monkeypatch.setattr(client, "join_error", RuntimeError("no peers"))

    with pytest.raises(RuntimeError, match="no peers"):
        _init(engine)

    assert client.instances[0].calls == [("cleanup",)]
    with pytest.raises(RuntimeError, match="not initialized"):
        engine.start_weight_update()


def test_init_again_leaves_the_old_group_and_joins_a_new_one(client):
    engine = _engine()
    _init(engine)
    _update(engine, "1")

    _init(engine)

    old, new = client.instances
    assert old.calls[-1] == ("cleanup",)
    assert old.kwargs["worker_id"] != new.kwargs["worker_id"]
    _update(engine, "2")
    assert new.calls[-1] == ("finish", "2")


def test_vllm_without_the_reload_lifecycle_is_refused(client, monkeypatch):
    name = "vllm.model_executor.model_loader.reload"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    with pytest.raises(RuntimeError, match="0.33 or newer"):
        _init(_engine())
    assert client.instances == []


def test_an_update_takes_one_version(client):
    engine = _engine()
    _init(engine)
    engine.start_weight_update()
    engine.receive_weights(engine.update_info_cls(version_id="1"))
    with pytest.raises(RuntimeError, match="already received"):
        engine.receive_weights(engine.update_info_cls(version_id="2"))


def test_shutdown_leaves_the_group_once(client):
    engine = _engine()
    _init(engine)
    engine.shutdown()
    engine.shutdown()
    assert client.instances[0].calls == [("cleanup",)]
