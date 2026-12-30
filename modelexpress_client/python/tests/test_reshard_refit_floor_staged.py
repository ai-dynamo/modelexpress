# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Throughput-floor diagnostics for staged RL weight transfers."""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext

import pytest
import torch

import modelexpress_rl.inference.nixl_staged_transfer as transfer_module
from modelexpress import p2p_pb2
from modelexpress_rl.refit.reshard import throughput
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transfer_plan import SourceInfo, plan_transfer
from modelexpress_rl.inference.methods import runtime_tensor as runtime_module
from modelexpress_rl.inference.methods.runtime_tensor import RuntimeTensorNixlUpdateMethod
from modelexpress_rl.inference.plan import GeneratorPeerUpdateSource
from modelexpress_rl.refit.reshard.types import CaptureResult, RecordedCopy
from modelexpress_rl.refit.reshard.verify import tensor_digest
from modelexpress_rl.inference.nixl_staged_transfer import (
    _NixlStagedTransfer,
    _PreparedNixlTransfer,
    _ResolvedSources,
    _SourceBinding,
)

# The measured incident and the measured healthy run on the same node: 16.64 GB
# moved at ~1.5 GB/s per reader when four converged on one rail, against ~26 GB/s
# when they were spread. A floor between them separates the two.
SLOW_BYTES = 16_640_000_000
SLOW_WIRE_S = 10.741
FAST_WIRE_S = 0.632
FLOOR_GBPS = 50.0
DEVICE_ID = 3


class _Clock:
    """A perf_counter that hands out a scripted sequence.

    The rate under test is bytes over a measured span, so a real clock would make
    the assertion depend on how fast the stub transport happens to return.
    """

    def __init__(self, *stamps: float) -> None:
        self._stamps = iter(stamps)

    def perf_counter(self) -> float:
        return next(self._stamps)


class _Transport:
    def __init__(self) -> None:
        self.reads: list = []

    def read(self, descriptors) -> None:
        self.reads.append(descriptors)

    def post_reads(self, descriptors) -> list:
        self.read(descriptors)
        return []

    def await_reads(self, posted) -> None:
        assert posted == []


class _Descriptor:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes


def _floor(monkeypatch, value) -> None:
    if value is None:
        monkeypatch.delenv("MX_RESHARD_MIN_GBPS", raising=False)
    else:
        monkeypatch.setenv("MX_RESHARD_MIN_GBPS", str(value))


def _prepared(tensor: torch.Tensor, nbytes: int) -> _PreparedNixlTransfer:
    copy = RecordedCopy(
        src_name="weight",
        op_chain=(),
        param_name="weight",
        dest_offset=0,
        dest_shape=tuple(tensor.shape),
        dest_stride=tuple(tensor.stride()),
        dest_dtype=tensor.dtype,
    )
    source = SourceInfo(
        global_shape=tuple(tensor.shape),
        dtype=tensor.dtype,
        elsize=tensor.element_size(),
        shards=[
            Shard(
                shard_offset=(0,),
                shape=tuple(tensor.shape),
                session="trainer",
                addr=0,
                elsize=tensor.element_size(),
                digest=tensor_digest(tensor),
            )
        ],
    )
    resolved = _ResolvedSources(
        {"weight": source},
        {"trainer": "trainer"},
        {"trainer": 0},
        {"trainer": b"metadata"},
    )
    source_binding = _SourceBinding(
        resolved,
        {"slot-trainer": "trainer"},
        (("slot-trainer", "trainer", source.shards[0].addr),),
    )
    return _PreparedNixlTransfer(
        transfer_plan=plan_transfer(CaptureResult(copies=[copy], source_replay=True), {"weight": source}),
        sources={"weight": source},
        descriptors=(_Descriptor(nbytes),),
        transport=_Transport(),
        source_binding=source_binding,
    )


def _stage(monkeypatch, *, nbytes: int, wire_s: float):
    """Run stage() to completion on CPU with a scripted wire duration."""
    monkeypatch.setattr(
        transfer_module,
        "time",
        # started, wait_started, wait end, wire end, reconstruct start, reconstruct end
        _Clock(0.0, 0.0, wire_s, wire_s, wire_s, wire_s),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    tensor = torch.arange(64, dtype=torch.int32)
    prepared = _prepared(tensor, nbytes)

    transfer = object.__new__(_NixlStagedTransfer)
    transfer._closed = False
    transfer._device = torch.device("cpu")
    transfer._device_id = DEVICE_ID
    transfer._full_buffers = {prepared.transfer_plan.full_pulls[0].src_name: tensor}
    transfer._active = prepared
    return transfer.stage(prepared)


def _peer_receive(monkeypatch, *, nbytes: int, wire_s: float):
    """Run receive_peer() with the manager reporting a scripted transfer."""

    class _Manager:
        receive_cleanup_pending = False

        def add_remote_agent(self, metadata) -> str:
            return "peer-agent"

        def fetch_remote_and_wait(self, **kwargs) -> None:
            pass

        def receive_from_source(self, **kwargs):
            return nbytes, 1, wire_s

        def remove_remote_agent(self, agent_name) -> None:
            pass

    manifest = p2p_pb2.GetTensorManifestResponse(
        mx_source_id="source-1",
        worker_id="worker-1",
        metadata_endpoint="127.0.0.1:17000",
        agent_name="peer-agent",
        accelerator="cuda",
        tensors=[
            p2p_pb2.TensorDescriptor(
                name="weight",
                addr=1234,
                size=16,
                device_id=0,
                dtype="torch.float32",
            )
        ],
    )

    class _Lease:
        def __init__(self):
            self.manifest = manifest

        def activate(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(
        runtime_module,
        "prepare_tensor_read",
        lambda *_args, **_kwargs: (_Lease(), 0),
    )
    method = RuntimeTensorNixlUpdateMethod(
        manager=_Manager(), device_id=DEVICE_ID, accelerator="cuda",
        runtime_tensors={"weight": torch.empty(4, dtype=torch.float32)},
    )
    prepared = method.prepare(version=None, source=GeneratorPeerUpdateSource(
        worker=p2p_pb2.WorkerMetadata(worker_grpc_endpoint="127.0.0.1:18000"),
        mx_source_id="source-1", worker_id="worker-1",
        identity=p2p_pb2.SourceIdentity(model_name="model"),
    ))
    with method.installation_context(prepared):
        pass
    return prepared.metrics


def _record(caplog) -> dict:
    line = next(m for m in caplog.messages if "MX_REFIT_SLOW_THROUGHPUT" in m)
    return json.loads(line.split("MX_REFIT_SLOW_THROUGHPUT ", 1)[1])


def _records(caplog) -> list:
    return [m for m in caplog.messages if "MX_REFIT_SLOW_THROUGHPUT" in m]


def test_the_fsdp_pull_reports_a_slow_refit(monkeypatch, caplog):
    """The test that would have caught the gap.

    This is the call path an FSDP generator takes every refit. Before the floor
    reached it, this exact scenario -- 12.4 Gbps against a 50 Gbps floor -- logged
    nothing at all.
    """
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        staged = _stage(monkeypatch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)

    payload = _record(caplog)
    assert payload["schema"] == throughput.SLOW_THROUGHPUT_SCHEMA
    assert payload["wire_bytes"] == SLOW_BYTES
    assert payload["implied_gbps"] == pytest.approx(12.4, abs=0.2)
    assert payload["floor_gbps"] == FLOOR_GBPS
    # A slow refit is still a correct refit, so the weights must still come back.
    assert staged.metrics["bytes_received"] == SLOW_BYTES


def test_the_report_names_the_device_that_saw_it(monkeypatch, caplog):
    """The collapse hit some readers on a node and not others, because it was
    decided per GPU by which rail that GPU's process picked. A record that cannot
    be attributed to a device cannot describe the incident it exists to report."""
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        _stage(monkeypatch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)

    payload = _record(caplog)
    assert payload["device_id"] == DEVICE_ID
    assert payload["phase"] == "stage"


def test_the_healthy_fsdp_pull_is_silent(monkeypatch, caplog):
    """The other half of the guard: 16.64 GB in 0.632 s is 210 Gbps, and a floor
    that fires on the spread case is a floor someone turns off."""
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        _stage(monkeypatch, nbytes=SLOW_BYTES, wire_s=FAST_WIRE_S)

    assert not _records(caplog)


def test_the_floor_is_off_unless_configured(monkeypatch, caplog):
    """Leave the throughput floor disabled unless the operator configures it."""
    _floor(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        _stage(monkeypatch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)

    assert not _records(caplog)


def test_the_peer_pull_is_covered_too(monkeypatch, caplog):
    """A generator can refit from a peer instead of the trainer. Those bytes cross
    the same rails, so covering only the trainer pull would leave a whole refit
    path silent on the failure the floor is for."""
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        _peer_receive(monkeypatch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)

    payload = _record(caplog)
    assert payload["phase"] == "receive_peer"
    assert payload["implied_gbps"] == pytest.approx(12.4, abs=0.2)


def test_a_healthy_peer_pull_is_silent(monkeypatch, caplog):
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        _peer_receive(monkeypatch, nbytes=SLOW_BYTES, wire_s=FAST_WIRE_S)

    assert not _records(caplog)


def test_trainer_and_peer_pulls_report_the_same_marker_and_schema(monkeypatch, caplog):
    """Keep trainer and peer throughput records compatible with the CI gate."""
    _floor(monkeypatch, FLOOR_GBPS)
    with caplog.at_level(logging.WARNING):
        with monkeypatch.context() as stage_patch:
            _stage(stage_patch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)
        staged_payload = _record(caplog)
        caplog.clear()
        _peer_receive(monkeypatch, nbytes=SLOW_BYTES, wire_s=SLOW_WIRE_S)
        peer_payload = _record(caplog)

    assert staged_payload["schema"] == peer_payload["schema"]
    # The quantitative fields a gate would threshold on must be named identically
    # on both paths, or a gate written against one silently ignores the other.
    shared = {
        "schema",
        "wire_bytes",
        "wire_s",
        "implied_gbps",
        "floor_gbps",
        "shortfall_x",
    }
    assert shared <= set(staged_payload)
    assert shared <= set(peer_payload)
    for key in shared:
        assert staged_payload[key] == peer_payload[key]
