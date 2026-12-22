# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint lease lifetime across RPC failures, reader errors and model unload."""

import gc
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
import torch

from modelexpress import p2p_pb2, p2p_pb2_grpc
from modelexpress.cross_topology import transfer
from modelexpress.cross_topology.session import (
    CHECKPOINT_FORMAT,
    CheckpointReads,
    SourceSession,
)
from modelexpress.metadata import worker_server


@pytest.fixture
def source():
    server = worker_server.WorkerGrpcServer(
        [],
        "group",
        checkpoint_manifests={CHECKPOINT_FORMAT: b"{}"},
        bind_host="127.0.0.1",
    )
    endpoint = f"127.0.0.1:{server.start()}"
    try:
        yield server, endpoint
    finally:
        server.stop()


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(worker_server, "time", SimpleNamespace(monotonic=clock))
    return clock


@pytest.mark.parametrize("rpc", ["PrepareTensorRead", "ActivateTensorRead"])
def test_lost_response_does_not_block_drain(monkeypatch, clock, rpc, request):
    service = worker_server.WorkerServiceServicer
    original = getattr(service, rpc)

    def lose_response(self, request, context):
        original(self, request, context)
        context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "lost reply")

    monkeypatch.setattr(service, rpc, lose_response)
    # gRPC binds the servicer methods at server startup.
    server, endpoint = request.getfixturevalue("source")
    with pytest.raises(grpc.RpcError) as error:
        CheckpointReads().read(endpoint, "group", 2)
    assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    if rpc == "PrepareTensorRead":
        with pytest.raises(TimeoutError):
            server.drain_tensor_reads(0)
        clock.return_value = 60
    server.drain_tensor_reads(0)


def test_reader_without_activation_protocol_is_rejected(source):
    server, endpoint = source
    with pytest.raises(grpc.RpcError) as error:
        CheckpointReads().read(endpoint, "group", 2, representation="hf-v4")
    assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    server.drain_tensor_reads(0)


@pytest.mark.parametrize("draining", [False, True])
def test_expired_or_draining_checkpoint_cannot_be_activated(source, clock, draining):
    server, endpoint = source
    with grpc.insecure_channel(endpoint) as channel:
        stub = p2p_pb2_grpc.WorkerServiceStub(channel)
        request = p2p_pb2.PrepareTensorReadRequest(
            mx_source_id="group",
            checkpoint_format=CHECKPOINT_FORMAT,
            max_checkpoint_bytes=2,
        )
        response = stub.PrepareTensorRead(request, timeout=2)
        if draining:
            with pytest.raises(TimeoutError):
                server.drain_tensor_reads(0, final=True)
        else:
            clock.return_value = 60
        with pytest.raises(grpc.RpcError) as error:
            stub.ActivateTensorRead(
                p2p_pb2.ActivateTensorReadRequest(
                    mx_source_id="group", lease_id=response.lease_id
                ),
                timeout=2,
            )
        assert error.value.code() == (
            grpc.StatusCode.UNAVAILABLE if draining else grpc.StatusCode.NOT_FOUND
        )
        clock.return_value = 60
        server.drain_tensor_reads(0)


def test_unload_refuses_new_reads_and_cleans_up_after_last_release(source, clock):
    server, endpoint = source
    model = torch.nn.Module()
    shutdown = Event()
    manager = Mock()
    manager.shutdown.side_effect = shutdown.set
    session = SourceSession(server, manager, {"w": torch.ones(1)}, "generation")
    session.attach(model)
    reads = CheckpointReads()
    try:
        assert reads.read(endpoint, "group", 2) == b"{}"
        assert reads.read(endpoint, "group", 2) == b"{}"
        clock.return_value = 10**6
        del model
        gc.collect()
        with pytest.raises(grpc.RpcError) as error:
            reads.read(endpoint, "group", 2)
        assert error.value.code() == grpc.StatusCode.UNAVAILABLE
        assert session.registrations
        manager.shutdown.assert_not_called()
    finally:
        reads.close()
    assert shutdown.wait(timeout=3)
    session.close(timeout=0)
    manager.shutdown.assert_called_once()
    assert not session.registrations and server.port is None


@pytest.mark.parametrize("probe", [True, False])
@pytest.mark.parametrize("failure", ["allocation", "registration", "planning", "read"])
def test_only_uncertain_reads_hold_source_lease(monkeypatch, source, failure, probe):
    server, endpoint = source
    stream = transfer.ReceivedWeights(
        Mock(), {"w": (1,)}, {"w": torch.float32}, {"w": []}
    )
    stream.reads = CheckpointReads()
    stream.reads.read(endpoint, "group", 2)
    stream.transport = Mock()
    monkeypatch.setattr(transfer, "_failed_reads", [])
    monkeypatch.setattr(transfer, "_receive", lambda *_: stream)
    monkeypatch.setattr(transfer, "plan_tensor", lambda *_: [object()])
    if failure == "allocation":
        monkeypatch.setattr(transfer, "_receive_buffer", Mock(side_effect=MemoryError))
    elif failure == "registration":
        stream.manager.register_additional_tensors.side_effect = MemoryError
    elif failure == "planning":
        monkeypatch.setattr(transfer, "plan_tensor", Mock(side_effect=ValueError))
    else:
        stream.transport.read.side_effect = TimeoutError

    expected = {"read": TimeoutError, "planning": ValueError}.get(failure, MemoryError)
    with pytest.raises(expected):
        if probe:
            from benchmarks.sglang_cross_topology import bulk_probe

            bulk_probe.probe(Mock(), {}, {}, rank=0, repeats=1)
        else:
            with transfer.receiving(Mock(), {}, {}) as weights:
                list(weights)
    if failure == "read":
        stream.manager.shutdown.assert_not_called()
        assert transfer._failed_reads == [stream]
        assert stream.arenas
        with pytest.raises(TimeoutError):
            server.drain_tensor_reads(0)
        stream.reads.close()
    else:
        stream.transport.read.assert_not_called()
        stream.manager.shutdown.assert_called_once()
        assert not transfer._failed_reads
    server.drain_tensor_reads(0)


@pytest.mark.parametrize("lost_reply", [False, True])
def test_checkpoint_release_retries_same_id(monkeypatch, request, lost_reply):
    service = worker_server.WorkerServiceServicer
    original = service.ReleaseTensorRead
    calls = []

    def flaky(self, req, context):
        calls.append(req.lease_id)
        if len(calls) == 1:
            if lost_reply:
                original(self, req, context)
                context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "lost reply")
            context.abort(grpc.StatusCode.UNAVAILABLE, "try again")
        return original(self, req, context)

    monkeypatch.setattr(service, "ReleaseTensorRead", flaky)
    server, endpoint = request.getfixturevalue("source")
    reads = CheckpointReads()
    reads.read(endpoint, "group", 2)
    reads.close()
    assert len(calls) == 2 and calls[0] == calls[1]
    server.drain_tensor_reads(0)


def test_failed_release_retains_only_unreleased_lease(monkeypatch, request):
    service = worker_server.WorkerServiceServicer
    original = service.ReleaseTensorRead
    calls = []

    def unavailable(self, req, context):
        calls.append(req.lease_id)
        if req.lease_id == calls[0] and calls.count(req.lease_id) <= 3:
            context.abort(grpc.StatusCode.UNAVAILABLE, "offline")
        return original(self, req, context)

    monkeypatch.setattr(service, "ReleaseTensorRead", unavailable)
    server, endpoint = request.getfixturevalue("source")
    reads = CheckpointReads()
    for _ in range(2):
        reads.read(endpoint, "group", 2)
    reads.close()
    server.drain_tensor_reads(5)
    assert len(calls) == 5 and calls.count(calls[0]) == 4 and calls[-1] == calls[0]


@pytest.mark.parametrize(
    "failure", ["first", "serial", "drained", "uncertain", "submit"]
)
def test_read_preparation_failure_checks_previous_submissions(
    monkeypatch, source, failure
):
    from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor

    server, endpoint = source
    monkeypatch.setenv("MX_RESHARD_SERIAL_READS", "1" if failure == "serial" else "0")
    manager = transfer.NixlTransferManager("test", 0)
    manager._agent = agent = Mock()
    manager.shutdown = Mock()
    manager.register_additional_tensors = Mock()
    manager.await_read_batches = Mock(return_value=(4, 1, 0))
    if failure == "submit":
        agent.transfer.side_effect = RuntimeError("submit failed")
    else:
        prep = RuntimeError("prep failed")
        if failure in ("drained", "uncertain"):
            agent.prep_xfer_dlist.side_effect = ["src", "dst", prep]
            if failure == "uncertain":
                manager.await_read_batches.side_effect = TimeoutError
        else:
            agent.prep_xfer_dlist.side_effect = prep
    stream = transfer.ReceivedWeights(
        manager, {"w": (2,)}, {"w": torch.float32}, {"w": []}
    )
    stream.transport = transfer.NixlReshardTransport(
        manager, {"a": "peer1", "b": "peer2"}, {"a": 0, "b": 1}
    )
    stream.reads = CheckpointReads()
    stream.reads.read(endpoint, "group", 2)
    descriptors = [
        ReadDescriptor(session=peer, src_addr=100, dst_addr=200 + 4 * i, nbytes=4)
        for i, peer in enumerate(("a", "b"))
    ]
    monkeypatch.setattr(transfer, "plan_tensor", lambda *_: descriptors)
    monkeypatch.setattr(transfer, "_failed_reads", [])
    monkeypatch.setattr(transfer, "_receive", lambda *_: stream)
    with (
        pytest.raises(RuntimeError, match="(prep|submit) failed"),
        transfer.receiving(Mock(), {}, {}) as weights,
    ):
        list(weights)
    assert agent.transfer.call_count == int(failure not in ("first", "serial"))
    if failure in ("uncertain", "submit"):
        assert transfer._failed_reads == [stream]
        manager.shutdown.assert_not_called()
        with pytest.raises(TimeoutError):
            server.drain_tensor_reads(0)
        stream.reads.close()
    else:
        assert not transfer._failed_reads
        manager.shutdown.assert_called_once()
    server.drain_tensor_reads(0)


@pytest.mark.parametrize("stage", ["activation", "binding", "completed"])
def test_loader_retries_outstanding_release_after_outage(monkeypatch, request, stage):
    from modelexpress.engines.sglang import cross_topology as sg
    from modelexpress.engines.sglang.loader import MxModelLoader

    service = worker_server.WorkerServiceServicer
    release = service.ReleaseTensorRead
    activate = service.ActivateTensorRead
    calls = []
    recovered = Event()
    deferred = Event()

    def offline(self, req, context):
        calls.append(req.lease_id)
        if not recovered.is_set():
            if len(calls) == 4:
                deferred.set()
            context.abort(grpc.StatusCode.UNAVAILABLE, "offline")
        return release(self, req, context)

    def lost_activation(self, req, context):
        activate(self, req, context)
        context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "lost activation reply")

    monkeypatch.setattr(service, "ReleaseTensorRead", offline)
    if stage == "activation":
        monkeypatch.setattr(service, "ActivateTensorRead", lost_activation)
    server, endpoint = request.getfixturevalue("source")

    def metadata(options, identity, settings, reads):
        reads.read(endpoint, "group", 2)
        manifest = {
            "agent": "peer",
            "device": 0,
            "memory_type": "DRAM",
            "metadata": "",
            "publication_id": "group",
        }
        return [manifest], {"w": (1,)}, {"w": torch.float32}, {"w": []}

    def consume(result, inputs):
        list(inputs)
        return result

    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda state: (state,)
    adapter.build_identity.return_value = SimpleNamespace(
        pipeline_parallel_size=1, tensor_parallel_size=1
    )
    adapter.get_target_device.return_value = "cpu"
    adapter.apply_weight_iter.side_effect = consume
    adapter.after_weight_iter_load.side_effect = lambda result: result
    manager = Mock()
    manager.add_remote_agent.return_value = "peer"
    if stage == "binding":
        manager.initialize.side_effect = RuntimeError("failed binding")
    transport = Mock(bytes_moved=4)
    monkeypatch.setattr(sg, "SglangAdapter", lambda *_: adapter)
    monkeypatch.setattr(sg, "_get_sglang_parallel_context", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(transfer, "_native_metadata", metadata)
    monkeypatch.setattr(transfer, "NixlTransferManager", lambda *_: manager)
    monkeypatch.setattr(transfer, "NixlReshardTransport", lambda *a, **kw: transport)
    monkeypatch.setattr(transfer, "plan_tensor", lambda *_: [object()])
    monkeypatch.setattr(transfer, "_failed_reads", [])
    monkeypatch.setenv(
        "MX_P2P_CROSS_TOPOLOGY",
        '{"role":"target","checkpoint_revision":"abc","group_id":"group"}',
    )
    model = torch.nn.Module()
    config = SimpleNamespace(
        hf_config=SimpleNamespace(to_dict=dict), dtype=torch.float32
    )
    loader = MxModelLoader(None)
    try:
        if stage == "completed":
            assert (
                loader.load_model(model=model, model_config=config, device_config=None)
                is model
            )
            transport.read.assert_called_once()
        else:
            message = (
                "failed binding" if stage == "binding" else "lost activation reply"
            )
            with pytest.raises(ValueError, match=message):
                loader.load_model(model=model, model_config=config, device_config=None)
            transport.read.assert_not_called()
        assert not transfer._failed_reads
        assert len(calls) >= 3
        if stage == "binding":
            assert deferred.wait(timeout=5)
        with pytest.raises(TimeoutError):
            server.drain_tensor_reads(0)
    finally:
        recovered.set()
    server.drain_tensor_reads(5)
    assert len(calls) >= 4 and len(set(calls)) == 1
