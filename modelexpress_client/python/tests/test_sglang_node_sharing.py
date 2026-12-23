# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for node-local sharing of the hybrid GLM stream."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from modelexpress.cross_topology import node_sharing as sharing
from modelexpress.cross_topology import transfer as ct
from modelexpress_rl.refit.reshard.transport.base import (
    InMemoryReferenceTransport,
    ReadDescriptor,
)


def test_sharing_requires_serial_optimized_hybrid():
    options = {
        "optimized_install": True,
        "node_sharing": True,
        "optimized_metadata": True,
        "finalized_experts": True,
    }
    assert ct._features(options)["node_sharing"]
    assert not ct._features({"node_sharing": True})["node_sharing"]
    for bad in (
        {"prefetch": True},
        {"overlap_reads": True},
        {"gpu_only": True},
        {"optimized_metadata": False},
    ):
        with pytest.raises(ValueError):
            ct._features(options | bad)
    with pytest.raises(TypeError):
        ct._features(options | {"node_sharing": 1})


def _node(rank):
    first = rank // 4 * 4
    return (
        f"host{first}",
        tuple(f"cuda-{i}" for i in range(first, first + 4)),
        rank % 4,
        "generation",
    )


@pytest.mark.parametrize(
    "case", ["incomplete", "host", "order", "overlap", "rank", "epoch"]
)
def test_reject_inconsistent_node_membership(case):
    states = [_node(i) for i in range(8)]
    sharing._validate(states)
    host, ids, device, generation = states[-1]
    if case == "incomplete":
        states[5] = None
    elif case == "host":
        states[4:] = [(states[0][0], ids, i, generation) for i in range(4)]
    elif case == "order":
        states[7] = (host, ids[::-1], device, generation)
    elif case == "overlap":
        states[4:] = [(host, states[0][1], i, generation) for i in range(4)]
    elif case == "rank":
        states[7] = (host, ids, 1, generation)
    else:
        states[7] = (host, ids, device, "old")
    with pytest.raises(ValueError):
        sharing._validate(states)


def test_clip_to_single_owner():
    reads = [
        ReadDescriptor("a", 200, 1000, 17),
        ReadDescriptor("b", 400, 1017, 47),
    ]
    assert list(sharing._owned_reads(reads, 1016, 1032)) == [
        ReadDescriptor("a", 216, 1016, 1),
        ReadDescriptor("b", 400, 1017, 15),
    ]
    assert list(sharing._owned_reads(reads, 1032, 1048)) == [
        ReadDescriptor("b", 415, 1032, 16)
    ]


def test_failed_vote_marks_group_unusable():
    session = sharing._Session(None, 0, "cpu", 4)
    with (
        patch.object(dist, "all_reduce", side_effect=TimeoutError) as vote,
        pytest.raises(TimeoutError),
    ):
        session.agree(("ready", 0))
    assert not session.reusable
    vote.assert_called_once()


def _stream(adapter):
    tensors = {
        k: torch.arange(n, dtype=torch.uint8) + i
        for i, (k, n) in enumerate((("a", 20), ("b", 44), ("large", 128), ("tail", 15)))
    }
    domains = {}
    for name, x in tensors.items():
        # Split source ownership across a target quarter boundary.
        split = len(x) // 2 - 1
        domains[name] = [
            ct.Shard((offset,), tuple(t.shape), str(offset), t.data_ptr(), 1)
            for offset, t in ((0, x[:split]), (split, x[split:]))
        ]
    stream = ct.ReceivedWeights(
        Mock(),
        {k: tuple(t.shape) for k, t in tensors.items()},
        {k: t.dtype for k, t in tensors.items()},
        domains,
        max_batch_bytes=80,
        max_batch_descriptors=1,
        max_staging_bytes=128,
    )
    stream.transport = InMemoryReferenceTransport()
    stream.share_adapter = adapter
    stream.generation = "fresh"
    return stream, tensors


def test_missing_owner_read(monkeypatch):
    monkeypatch.setattr(sharing, "_MIN_BYTES", 4)
    stream, inputs = _stream(None)
    stream.arenas["receive"] = torch.empty(128, dtype=torch.uint8)
    first = inputs["a"]
    stream._descriptor_batches = Mock(
        return_value=[
            [
                ReadDescriptor(
                    "a", first.data_ptr(), stream.arenas["receive"].data_ptr(), 4
                )
            ]
        ]
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        next(sharing._Session(None, 0, "cpu", 4).batches(stream))


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=30),
    )
    original = dist.new_group

    def new_group(members, backend, timeout):
        assert backend == "nccl" and timeout == sharing._TIMEOUT
        return original(members, backend="gloo", timeout=timedelta(seconds=12))

    class Adapter:
        def get_device_id(self):
            return rank % 4

        def all_gather_state(self, value):
            with torch.inference_mode(False):
                states = [None] * 8
                dist.all_gather_object(states, value)
            return states

    try:
        host, devices, local, _ = _node(rank)
        with (
            torch.inference_mode(),
            patch.object(sharing.Path, "read_text", return_value=host),
            patch.object(torch.cuda, "current_device", return_value=local),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(torch.cuda, "can_device_access_peer", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=lambda i: SimpleNamespace(uuid=devices[i]),
            ),
            patch.object(torch.cuda, "synchronize", return_value=None),
            patch.object(dist, "new_group", side_effect=new_group),
        ):
            # Every window is below the production sharing threshold.
            stream, tensors = _stream(Adapter())
            actual = dict(stream)
            assert stream.complete
            assert stream.transport.bytes_moved == sum(
                t.nbytes for t in tensors.values()
            )
            for name, tensor in tensors.items():
                assert torch.equal(actual[name], tensor)
            with patch.object(sharing, "_MIN_BYTES", 4):
                _exercise_shared_windows(rank, Adapter())
    finally:
        dist.destroy_process_group()


def _exercise_shared_windows(rank, adapter):
    for case in ("ok", "epoch", "owner", "early", "ok"):
        stream, tensors = _stream(adapter)
        if case == "epoch" and rank == 3:
            stream.generation = "changed"
        if case == "owner" and rank == 1:
            stream.transport.read = Mock(side_effect=RuntimeError("lost peer"))
        if case == "ok":
            actual = dict(stream)
            assert stream.complete
            assert stream.transport.bytes_moved == 16 + 32 + 15
            assert actual.keys() == tensors.keys()
            for k, v in actual.items():
                assert torch.equal(v, tensors[k])
        elif case == "epoch":
            with pytest.raises(ValueError, match="publication"):
                dict(stream)
            assert not stream.started
        elif case == "early" and rank == 0:
            it = iter(stream)
            assert next(it)[0] == "a"
            it.close()
            assert not stream.complete
            stream.manager.deregister_tensors.assert_not_called()
        else:
            with pytest.raises(RuntimeError, match="lost peer|another node|node peer"):
                dict(stream)
            assert not stream.complete
            if rank < 4:
                stream.manager.deregister_tensors.assert_not_called()
        dist.barrier()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_nodes_share_and_abort(tmp_path):
    torch.multiprocessing.spawn(
        _worker, args=(str(tmp_path / "rendezvous"),), nprocs=8, join=True
    )


@pytest.mark.parametrize("width,hosts", [(2, 1), (2, 3), (8, 2)])
def test_node_membership_uses_reported_devices(width, hosts):
    states = [
        (str(host), tuple(f"{host}-{j}" for j in range(width)), device, "fresh")
        for host in range(hosts)
        for device in range(width)
    ]
    sharing._validate(states)
    with pytest.raises(ValueError):
        sharing._validate(states[:-1])
