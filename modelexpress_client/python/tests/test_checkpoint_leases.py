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


@pytest.mark.parametrize("failure", ["allocation", "registration", "read"])
def test_only_uncertain_reads_hold_source_lease(monkeypatch, source, failure):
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
    else:
        stream.transport.read.side_effect = TimeoutError

    with (
        pytest.raises(TimeoutError if failure == "read" else MemoryError),
        transfer.receiving(Mock(), {}, {}) as weights,
    ):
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
