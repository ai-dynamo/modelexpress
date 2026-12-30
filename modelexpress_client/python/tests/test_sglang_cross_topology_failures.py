# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise phase agreement with a blocking two-rank CPU collective."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.cross_topology import transfer as cross
from modelexpress.engines.sglang import cross_topology as sg
from modelexpress.engines.sglang.loader import MxModelLoader


@pytest.fixture
def pair(monkeypatch):
    local = threading.local()
    barrier = threading.Barrier(2, timeout=5)
    states = [None, None]

    def gather(state):
        states[local.rank] = state
        barrier.wait()
        result = tuple(states)
        barrier.wait()
        return result

    adapters = [Mock(target_device="cpu") for _ in states]
    for rank, adapter in enumerate(adapters):
        adapter.get_worker_rank.return_value = rank
        adapter.get_target_device.return_value = "cpu"
        adapter.get_device_id.return_value = rank
        adapter.build_identity.return_value = SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=2
        )
        adapter.all_gather_state.side_effect = gather
    monkeypatch.setattr(cross, "_failed_reads", [])
    monkeypatch.setattr(sg, "SglangAdapter", lambda *_: adapters[local.rank])
    monkeypatch.setattr(sg, "_get_sglang_parallel_context", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    monkeypatch.setitem(
        sg.envs.environment_variables, "MX_P2P_CROSS_TOPOLOGY", lambda: local.options
    )

    def run(role, error=None, options=None, policies=None):
        if policies:
            monkeypatch.setitem(
                sg.envs.environment_variables,
                "MX_LOAD_STRATEGY_CHAIN",
                lambda: policies[local.rank],
            )

        def worker(rank):
            local.rank = rank
            config = SimpleNamespace(
                hf_config=SimpleNamespace(to_dict=dict), dtype=torch.float32
            )
            args = {"role": role, "checkpoint_revision": "abc", "group_id": "test"}
            if options and isinstance(options[rank], dict):
                args.update(options[rank])
            model = torch.nn.Module()

            local.options = (
                options[rank]
                if options and isinstance(options[rank], str)
                else json.dumps(args)
            )

            def load():
                return MxModelLoader(None).load_model(
                    model=model, model_config=config, device_config=None
                )

            if error:
                with pytest.raises(ValueError, match=error):
                    load()
            else:
                assert load() is model

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, range(2)))

    return adapters, run


def _check_rank_enablement(rank, rendezvous):
    from modelexpress.engines.sglang import adapter

    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD)
            patch.setattr(
                adapter,
                "_get_sglang_parallel_context",
                lambda: SimpleNamespace(world_group=group),
            )
            patch.setattr(adapter, "accelerator_backend_for", Mock())
            patch.setattr(
                MxModelLoader,
                "_load_model_via_nixl",
                Mock(side_effect=AssertionError("entered regular loader")),
            )
            for key, value, missing in (
                ("MX_P2P_CROSS_TOPOLOGY", '{"role":"source"}', None),
                ("MX_P2P_CROSS_TOPOLOGY", '{"role":"source"}', ""),
                ("MX_CROSSTOP", "1", None),
                ("MX_CROSSTOP", "1", "0"),
                ("MX_CROSSTOP", "1", "invalid"),
            ):
                patch.delenv("MX_CROSSTOP", raising=False)
                patch.delenv("MX_P2P_CROSS_TOPOLOGY", raising=False)
                if rank == 0:
                    patch.setenv(key, value)
                elif missing is not None:
                    patch.setenv(key, missing)
                with pytest.raises(ValueError, match=rf"{key}.*ranks"):
                    MxModelLoader(None).load_model(
                        model=torch.nn.Module(),
                        model_config=SimpleNamespace(),
                        device_config=SimpleNamespace(device="cpu"),
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_main_ranks_must_agree_on_cross_topology_enablement(tmp_path):
    torch.multiprocessing.spawn(
        _check_rank_enablement, args=((tmp_path / "init").as_uri(),), nprocs=2
    )


def test_load_model_votes_on_mixed_policies(pair):
    adapters, run = pair
    run(
        "source",
        "checkpoint configuration failed: rank 1: .*requires NIXL and INFERENCE",
        policies=["INFERENCE", "RL"],
    )
    for adapter in adapters:
        adapter.load_with_checkpoint_capture.assert_not_called()


@pytest.mark.parametrize("field", ["num_dp_ranks", "dp_size"])
def test_dp_replicas_with_separate_tp_worlds(pair, monkeypatch, field):
    adapters, run = pair
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(
        sg, "_get_sglang_parallel_context", lambda: SimpleNamespace(**{field: 2})
    )
    for adapter in adapters:
        adapter.build_identity.return_value.tensor_parallel_size = 4
    run("source", "requires TP with PP=DP=1")
    for adapter in adapters:
        adapter.load_with_checkpoint_capture.assert_not_called()


def test_uneven_capture_budget(pair, monkeypatch):
    adapters, run = pair
    monkeypatch.setattr(cross, "_publish", Mock())
    original = cross.CheckpointCapture._allocate

    def allocate(self, *args):
        self.pin_memory = False
        return original(self, *args)

    monkeypatch.setattr(cross.CheckpointCapture, "_allocate", allocate)

    def native(result, weight_iter_transform):
        assert len(list(weight_iter_transform([("w", torch.ones(3))]))) == 1
        return result

    for adapter in adapters:
        adapter.load_with_checkpoint_capture.side_effect = native
    run(
        "source",
        "source capture failed: rank 1: .*staging budget",
        [{"max_staging_bytes": 4}] * 2,
    )
    cross._publish.assert_not_called()


def test_invalid_peer_settings(pair, monkeypatch):
    _, run = pair
    monkeypatch.setattr(cross, "_receive", Mock())
    run(
        "target",
        "verify_checksums must be a JSON boolean",
        [{}, {"verify_checksums": "true"}],
    )
    cross._receive.assert_not_called()


@pytest.mark.parametrize("failure", ["fence", "manager", "bind"])
def test_publication_cleanup(pair, monkeypatch, failure):
    adapters, run = pair
    managers = [Mock(agent_name=f"rank-{i}") for i in range(2)]
    servers = [Mock(), Mock()]
    for manager in managers:
        manager.register_tensors.return_value = b"metadata"
    local = threading.local()

    def native(result, weight_iter_transform):
        capture = weight_iter_transform.__self__
        local.rank = capture.rank
        capture.complete = True
        capture.catalog = {"w": {}}
        return result

    for adapter in adapters:
        adapter.load_with_checkpoint_capture.side_effect = native

    def step(stage):
        if local.rank == 1 and stage == failure:
            raise OSError("injected " + stage)

    def create(*_):
        step("manager")
        return managers[local.rank]

    def bind(*_, **kwargs):
        step("bind")
        return servers[local.rank]

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: step("fence"))
    monkeypatch.setattr(cross, "NixlTransferManager", create)
    monkeypatch.setattr(cross, "WorkerGrpcServer", bind)
    run("source", "injected " + failure)
    if failure == "bind":
        servers[0].stop.assert_called_once()
    servers[0].serve.assert_not_called()
    managers[0].shutdown.assert_called_once()
    assert managers[1].shutdown.call_count == int(failure == "bind")
    if failure == "bind":
        managers[1].register_tensors.assert_called_once()
    assert not cross._failed_reads


@pytest.mark.parametrize("failure", ["receive", "postprocess", None])
def test_install_votes(pair, monkeypatch, failure):
    adapters, run = pair
    streams = {}
    finished = []

    def receive(adapter, *_):
        rank = adapter.get_worker_rank()

        def weights():
            yield "w", torch.ones(1)
            if rank == 1 and failure == "receive":
                raise TimeoutError("unfinished read")

        interrupted = rank == 1 and failure == "receive"
        stream = Mock(complete=not interrupted, read_in_flight=interrupted)
        stream.__iter__ = Mock(return_value=weights())
        stream.release.side_effect = stream.manager.shutdown
        streams[rank] = stream
        return stream

    def apply(result, inputs):
        assert next(inputs)[0] == "w"
        assert not list(inputs)
        return result

    def post(result, rank):
        if rank == 1 and failure == "postprocess":
            raise RuntimeError("failed postprocess")
        streams[rank].release.assert_called_once()
        finished.append(rank)
        return result

    for rank, adapter in enumerate(adapters):
        adapter.apply_weight_iter.side_effect = apply
        adapter.after_weight_iter_load.side_effect = lambda result, rank=rank: post(
            result, rank
        )
    monkeypatch.setattr(cross, "_receive", receive)
    run(
        "target",
        {"receive": "unfinished read", "postprocess": "failed postprocess", None: None}[
            failure
        ],
    )
    if failure == "receive":
        assert not finished
        assert cross._failed_reads == [streams[1]]
        streams[1].manager.shutdown.assert_not_called()
    else:
        assert sorted(finished) == ([0] if failure else [0, 1])
        assert not cross._failed_reads


def test_target_constructor_failure_releases_peer(pair, monkeypatch):
    _, run = pair
    manager = Mock()
    manager.add_remote_agent.return_value = "peer"

    def create(name, device):
        if device == 1:
            raise RuntimeError("manager unavailable")
        return manager

    manifest = {
        "agent": "peer",
        "device": 0,
        "memory_type": "DRAM",
        "metadata": "",
        "publication_id": "group",
    }
    monkeypatch.setattr(cross, "_native_metadata", lambda *_: ([manifest], {}, {}, {}))
    monkeypatch.setattr(cross, "NixlTransferManager", create)
    monkeypatch.setattr(cross, "NixlReshardTransport", Mock())
    run("target", "source binding failed: rank 1: .*manager unavailable")
    manager.shutdown.assert_called_once()
    assert not cross._failed_reads


@pytest.mark.parametrize(
    "bad, match",
    [
        ("{", "checkpoint configuration failed: rank 1"),
        ({"role": "target"}, "identity, role or policy"),
        ({"group_id": "other"}, "identity, role or policy"),
        ({"optimized_install": True}, "identity, role or policy"),
        ({"node_sharing": True}, "identity, role or policy"),
        ({"checkpoint_revision": "other"}, "identity, role or policy"),
        ({"max_staging_bytes": -1}, "checkpoint configuration failed: rank 1"),
    ],
)
def test_disagreeing_config_fails_before_loading(pair, monkeypatch, bad, match):
    adapters, run = pair
    monkeypatch.setattr(cross, "_receive", Mock())
    run("source", match, [{}, bad])
    cross._receive.assert_not_called()
    for adapter in adapters:
        adapter.load_with_checkpoint_capture.assert_not_called()


def test_completed_read_releases_lease_on_late_install_failure(monkeypatch):
    stream = Mock(complete=True, read_in_flight=False)
    monkeypatch.setattr(cross, "_receive", lambda *_: stream)
    monkeypatch.setattr(cross, "_failed_reads", [])
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    with (
        pytest.raises(RuntimeError, match="after last input"),
        cross.receiving(Mock(), {}, {}),
    ):
        raise RuntimeError("after last input")
    stream.release.assert_called_once()
    assert not cross._failed_reads


def test_finalized_failure_aborts_all_ranks_before_node_sharing(pair, monkeypatch):
    from modelexpress.engines.sglang import expert_rows, mxfp4_finalized

    adapters, run = pair
    managers = [Mock(), Mock()]

    def receive(adapter, *_):
        rank = adapter.get_worker_rank()
        stream = cross.ReceivedWeights(managers[rank], {}, {}, {})
        stream.gpu_parts = {0: {}}
        stream.share_adapter = adapter
        return stream

    def experts(model, stream, rank, tp):
        plan = Mock(agents=("donor",))
        if rank == 1:
            plan.install.side_effect = cross.ReadPreparationError("expert prep failed")
        return plan

    for rank, adapter in enumerate(adapters):
        adapter.get_global_rank.return_value = rank
    monkeypatch.setattr(
        sg, "checkpoint_quantization", lambda *a, **kw: "compressed-tensors"
    )
    monkeypatch.setattr(cross, "_receive", receive)
    monkeypatch.setattr(expert_rows, "plan_expert_rows", lambda *a: {"weight": None})
    monkeypatch.setattr(mxfp4_finalized, "Mxfp4Experts", experts)
    options = {
        "optimized_install": True,
        "optimized_metadata": True,
        "finalized_experts": True,
        "node_sharing": True,
    }
    run(
        "target",
        "finalized expert installation failed.*expert prep failed",
        [options] * 2,
    )
    for adapter, manager in zip(adapters, managers, strict=True):
        adapter.apply_weight_iter.assert_not_called()
        manager.shutdown.assert_called_once()
    assert not cross._failed_reads
