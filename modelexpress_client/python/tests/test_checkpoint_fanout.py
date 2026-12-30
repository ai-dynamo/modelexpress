# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests plus opt-in tests against a disposable MX server with Redis."""

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
import torch

from modelexpress import checkpoint_fanout as fan
from modelexpress import envs
from modelexpress import fanout_pb2 as pb
from modelexpress.engines.sglang import cross_topology as cross
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport


@pytest.fixture
def server(monkeypatch):
    addr = os.getenv("MX_TEST_FANOUT_ADDRESS")
    if not addr:
        pytest.skip("set MX_TEST_FANOUT_ADDRESS to a disposable Redis-backed MX server")
    monkeypatch.setenv("MX_SERVER_ADDRESS", addr)
    monkeypatch.setenv("MX_CROSSTOP", "1")
    monkeypatch.delenv("MX_CROSSTOP_REVISION", raising=False)
    monkeypatch.setenv("MX_WORKER_HOST", "127.0.0.1")
    monkeypatch.delenv("MX_P2P_COLD_START", raising=False)
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    with grpc.insecure_channel(addr) as channel:
        yield fan.fanout_pb2_grpc.FanoutServiceStub(channel)


def test_flag(monkeypatch):
    monkeypatch.delenv("MX_CROSSTOP", raising=False)
    assert not envs.MX_CROSSTOP
    monkeypatch.setenv("MX_CROSSTOP", "0")
    assert not envs.MX_CROSSTOP
    monkeypatch.setenv("MX_CROSSTOP", "yes")
    with pytest.raises(ValueError):
        _ = envs.MX_CROSSTOP


@pytest.mark.parametrize(
    "options",
    [
        {"source_endpoints": []},
        {"receive_mode": "per_tensor"},
        {"role": "target"},
        {"group_id": "legacy"},
        {"finalized_experts": True},
        {"optimized_install": "1"},
    ],
)
def test_reject_manual_and_gpu_options(options):
    native = SimpleNamespace(
        model_name="demo", revision="a" * 40, expert_parallel_size=1
    )
    with pytest.raises((ValueError, TypeError)):
        cross._auto_options(options, native, SimpleNamespace())


def test_pin_revision_and_layout(monkeypatch):
    monkeypatch.delenv("MX_CROSSTOP_REVISION", raising=False)
    native = SimpleNamespace(model_name="demo", revision="main", expert_parallel_size=1)
    with pytest.raises(ValueError, match="pinned"):
        cross._auto_options({}, native, SimpleNamespace())
    cfg = SimpleNamespace(_commit_hash="a" * 40)
    assert (
        cross._auto_options({}, native, cfg)["checkpoint_revision"] == cfg._commit_hash
    )
    monkeypatch.setenv("MX_CROSSTOP_REVISION", "b" * 40)
    with pytest.raises(ValueError, match="pinned"):
        cross._auto_options({}, native, cfg)
    native.expert_parallel_size = 2
    with pytest.raises(ValueError, match="EP1"):
        cross._auto_options({}, native, cfg)


def test_no_server_or_second_election(monkeypatch):
    monkeypatch.delenv("MX_SERVER_ADDRESS", raising=False)
    with pytest.raises(ValueError):
        fan._group("x", 2, "")
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:1")
    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    with pytest.raises(ValueError):
        fan._group("x", 2, "")


def test_mixed_wait_round_and_divergent_leases(monkeypatch, caplog):
    caplog.set_level("INFO", logger=fan.__name__)
    stub, adapter = Mock(), Mock()
    monkeypatch.setattr(fan.time, "sleep", lambda *_: None)
    cold = pb.AcquireSlotResponse(
        checkpoint_version=1,
        cold_start=pb.ColdStart(pool=1),
        assignment_id="test",
        ttl_ms=1000,
    )
    stub.AcquireSlot.return_value = cold
    wire = cold.SerializeToString()
    adapter.all_gather_state.side_effect = [
        [(None, None), (None, None)],
        [(None, wire), (None, None)],
        [(None, wire), (None, wire)],
    ]
    assert fan._acquire(adapter, stub, {}, 2) == cold
    assert stub.AcquireSlot.call_count == 3
    assert caplog.text.count("decision=wait") == 1
    cold.assignment_id = "other"
    adapter.all_gather_state.side_effect = [
        [(None, wire), (None, cold.SerializeToString())]
    ]
    with pytest.raises(RuntimeError, match="assignments differ"):
        fan._acquire(adapter, stub, {}, 2)


def test_cold_race_and_domains(server):
    key = pb.CheckpointKey(version=1, digest=uuid.uuid4().hex * 2)

    def acquire(member):
        return server.AcquireSlot(
            pb.AcquireSlotRequest(**member, replica_world_size=1, cold_pools=[1]),
            timeout=5,
        )

    group = [{"checkpoint": key, "replica_key": uuid.uuid4().hex} for _ in range(6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        slots = list(pool.map(acquire, group))
    assert sum(s.HasField("cold_start") for s in slots) == 1
    assert sum(s.HasField("wait") for s in slots) == 5
    idx = next(i for i, s in enumerate(slots) if s.HasField("cold_start"))
    for other in [
        pb.CheckpointKey(version=1, digest=key.digest, domain="zone=a"),
        pb.CheckpointKey(version=1, digest=uuid.uuid4().hex * 2),
    ]:
        member = {"checkpoint": other, "replica_key": uuid.uuid4().hex}
        slot = acquire(member)
        assert slot.HasField("cold_start")
        server.ReleaseSlot(
            pb.ReleaseSlotRequest(
                **member, assignment_id=slot.assignment_id, outcome=3
            ),
            timeout=5,
        )
    stale = pb.ReleaseSlotRequest(
        **group[idx], assignment_id=slots[idx].assignment_id, outcome=3
    )
    server.ReleaseSlot(stale, timeout=5)
    with pytest.raises(grpc.RpcError) as exc:
        server.ReleaseSlot(stale, timeout=5)
    assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.parametrize("overlap", [False, True])
def test_cross_topology_loader(server, monkeypatch, overlap):
    """Exercise real admission and leased gRPC metadata with CPU tensor reads."""
    tls = threading.local()
    revision = uuid.uuid4().hex * 2
    weights = {"weight": torch.arange(128).reshape(16, 8), "scale": torch.tensor(3.0)}
    sources = []
    capturing = threading.Event()
    waiting = threading.Event()
    injected_error = threading.Event()
    original_gather = fan.gather_results

    def observe(adapter, stage, operation):
        states = original_gather(adapter, stage, operation)
        if stage == "acquire" and None in states:
            waiting.set()
        return states

    monkeypatch.setattr(fan, "gather_results", observe)
    donors = []
    renewals = []
    original_heartbeat = fan._Heartbeat

    def track_renewals(stub, request, ttl_ms):
        heartbeat = original_heartbeat(stub, request, ttl_ms)
        if request.generation:
            renewals.append(heartbeat)
        return heartbeat

    monkeypatch.setattr(fan, "_Heartbeat", track_renewals)
    # SGLang copies each server's context limit into the HF configuration.
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            to_dict=lambda: {"context_len": 131072 if tls.size == 4 else 1048576}
        ),
        dtype=torch.float32,
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: tls.size)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    # Keep the real capture iterator but use pageable arenas on CPU-only hosts.
    allocate = cross.transfer.CheckpointCapture._allocate

    def cpu_allocate(self, *args):
        self.pin_memory = False
        return allocate(self, *args)

    monkeypatch.setattr(cross.transfer.CheckpointCapture, "_allocate", cpu_allocate)
    monkeypatch.setattr(cross, "SglangAdapter", lambda *_: tls.adapter)
    monkeypatch.setattr(cross, "_get_sglang_parallel_context", lambda: None)
    monkeypatch.setattr(
        cross.transfer,
        "NixlReshardTransport",
        lambda *args, **kwargs: InMemoryReferenceTransport(),
    )

    def manager(name, device):
        obj = Mock(agent_name=name)
        obj.register_tensors.return_value = name.encode()
        obj.add_remote_agent.side_effect = lambda data: data.decode()
        return obj

    monkeypatch.setattr(cross.transfer, "NixlTransferManager", manager)

    def run(size, fail=False):
        states = [None] * size
        barrier = threading.Barrier(size, timeout=10)

        def worker(rank):
            def gather(state):
                states[rank] = state
                barrier.wait()
                out = tuple(states)
                barrier.wait()
                return out

            def native(result, weight_iter_transform):
                sources.append((size, rank))
                capturing.set()
                if overlap:
                    assert waiting.wait(10)
                list(weight_iter_transform(weights.items()))
                return result

            def install(result, inputs):
                received = dict(inputs)
                if fail and rank == 1:
                    injected_error.set()
                    raise ValueError("injected install failure")
                assert received.keys() == weights.keys()
                for name, v in weights.items():
                    assert torch.equal(received[name], v)
                return result

            tls.size = size
            tls.adapter = SimpleNamespace(
                get_worker_rank=lambda: rank,
                get_device_id=lambda: rank,
                build_identity=lambda: SimpleNamespace(
                    model_name="example",
                    revision=revision,
                    tensor_parallel_size=size,
                    expert_parallel_size=1,
                    pipeline_parallel_size=1,
                ),
                all_gather_state=gather,
                get_target_device=lambda: "cpu",
                load_with_checkpoint_capture=native,
                apply_weight_iter=install,
                after_weight_iter_load=lambda result: result,
            )
            model = Mock(spec=["eval"])
            result = cross.load_cross_topology(
                model,
                None,
                cfg,
                None,
                '{"max_staging_bytes":4096,"verify_checksums":true}',
            )
            assert result is model.eval.return_value
            if size == 4:
                donors.append(model)

        with ThreadPoolExecutor(max_workers=size) as pool:
            list(pool.map(worker, range(size)))

    try:
        if overlap:
            with ThreadPoolExecutor(max_workers=2) as jobs:
                donor = jobs.submit(run, 4)
                assert capturing.wait(10)
                target = jobs.submit(run, 8)
                donor.result(timeout=20)
                target.result(timeout=20)
            assert waiting.is_set()
        else:
            run(4)
            with pytest.raises(RuntimeError, match="injected install failure"):
                run(8, fail=True)
            assert injected_error.is_set()
            run(8)
        assert sorted(sources) == [(4, r) for r in range(4)]
        assert len(renewals) == 4
        assert all(h.thread.is_alive() for h in renewals)
    finally:
        for model in donors:
            cross.close_source(model)
    assert all(not h.thread.is_alive() for h in renewals)


def test_lease_loss_prevents_commit():
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda s: [s]
    stub = Mock()
    slot = pb.AcquireSlotResponse(assignment_id="a", ttl_ms=60_000)
    assignment = fan.Assignment(adapter, stub, {}, slot)
    assignment.heartbeat.failed = RuntimeError("expired")
    try:
        with pytest.raises(RuntimeError, match="lost checkpoint lease"):
            assignment.commit()
        stub.ReleaseSlot.assert_not_called()
    finally:
        assignment.abort()
    assert (
        stub.ReleaseSlot.call_args.args[0].outcome == pb.TRANSFER_OUTCOME_FAILED_LOCAL
    )


def test_deadline_and_unsupported_server(monkeypatch):
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda s: [s]
    stub = Mock()
    stub.AcquireSlot.return_value = pb.AcquireSlotResponse(wait=pb.Wait())
    with pytest.raises(RuntimeError, match="incompatible fan-out"):
        fan._acquire(adapter, stub, {}, 1)
    monkeypatch.setattr(fan, "_WAIT_TIMEOUT", 0)
    with pytest.raises(RuntimeError, match="timed out"):
        fan._acquire(adapter, stub, {}, 1)


def test_publication_generation_and_policy_checks(monkeypatch):
    adapter = Mock()
    adapter.get_worker_rank.return_value = 0
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:1")
    adapter.all_gather_state.side_effect = lambda s: [s, (None, "different")]
    with (
        pytest.raises(ValueError, match="inconsistent checkpoint"),
        fan.admission(adapter, "a" * 64, 2, "{}"),
    ):
        pytest.fail("must not enter loader")


@pytest.mark.parametrize("last_rank_fails", [False, True])
def test_wait_for_complete_publication_and_transfer_capacity(server, last_rank_fails):
    key = pb.CheckpointKey(version=1, digest=uuid.uuid4().hex * 2)
    source, target, third = [
        {"checkpoint": key, "replica_key": uuid.uuid4().hex} for _ in range(3)
    ]

    def acquire(group, rank=0):
        return server.AcquireSlot(
            pb.AcquireSlotRequest(
                **group, worker_rank=rank, replica_world_size=2, cold_pools=[1]
            ),
            timeout=5,
        )

    def finish(group, rank, slot, pub=None):
        server.ReleaseSlot(
            pb.ReleaseSlotRequest(
                **group,
                worker_rank=rank,
                assignment_id=slot.assignment_id,
                outcome=1,
                publication=pub,
            ),
            timeout=5,
        )

    cold = acquire(source)
    assert acquire(source, 1).assignment_id == cold.assignment_id
    pub = pb.CheckpointPublication(
        generation="b" * 64, endpoints=["127.0.0.1:1", "127.0.0.1:2"]
    )
    finish(source, 0, cold, pub)
    assert acquire(target).HasField("wait")
    if last_rank_fails:
        # Even a complete list of endpoints from rank 0 cannot authorize reads.
        server.ReleaseSlot(
            pb.ReleaseSlotRequest(
                **source,
                worker_rank=1,
                assignment_id=cold.assignment_id,
                outcome=pb.TRANSFER_OUTCOME_FAILED_LOCAL,
            ),
            timeout=5,
        )
        replacement = acquire(target)
        assert replacement.HasField("cold_start")
        assert replacement.assignment_id != cold.assignment_id
        assert acquire(third).HasField("wait")
        server.ReleaseSlot(
            pb.ReleaseSlotRequest(
                **target,
                assignment_id=replacement.assignment_id,
                outcome=pb.TRANSFER_OUTCOME_FAILED_LOCAL,
            ),
            timeout=5,
        )
        return
    finish(source, 1, cold, pub)
    first = acquire(target)
    assert first.pull_from_peer.publication == pub
    assert acquire(target, 1).assignment_id == first.assignment_id
    finish(target, 0, first)
    assert acquire(third).HasField("wait")
    finish(target, 1, first)
    second = acquire(third)
    assert second.pull_from_peer.publication == pub
    for rank in range(2):
        finish(third, rank, second)
