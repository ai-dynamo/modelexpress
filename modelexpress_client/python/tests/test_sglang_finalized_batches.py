# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the serialized GPU reads used by finalized experts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.cross_topology import gpu_reads
from modelexpress.engines.sglang.mxfp4_finalized import Mxfp4Experts


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    plan = object.__new__(Mxfp4Experts)
    plan.device, plan.half = 0, 1
    plan.layers = ("layer",)
    plan.agents = ("donor",)
    plan.replaced = {"expert"}
    plan.part = {"metadata": "YQ==", "regions": {}}
    manager = Mock()
    manager.add_remote_agent.return_value = "donor"
    stream = SimpleNamespace(
        manager=manager,
        device="cpu",
        max_batch_descriptors=4096,
        shapes={"expert": (1,)},
    )
    return plan, stream


def test_packed_w2_requires_separate_completed_operations(transfer):
    # Model a TP1 -> TP2 MXFP4 layer with 896 experts, without allocating its HBM.
    plan, stream = transfer
    gib = 1 << 30
    size = 896 * 3584 * 768
    src, dst = 8 * gib, 16 * gib
    plan.shapes = {"w2_weight": (896, 3584, 1536)}
    plan.params = {"layer.w2_weight": Mock()}
    plan.part["regions"]["layer.w2_weight"] = (src, size * 2)
    plan.down = Mock()
    plan.down.read.return_value = (src, dst, size, 0)

    completed = 0

    def post(peer, ranges, **kwargs):
        assert peer == "donor"
        length = min(gib, size - completed)
        assert ranges == [(src + completed, dst + completed, length, 0)]
        return length

    def wait(handles, **kwargs):
        nonlocal completed
        (length,) = handles
        completed += length
        return length, 1, 0

    stream.manager.post_read_batch.side_effect = post
    stream.manager.await_read_batches.side_effect = wait
    plan.install(stream, None)
    assert completed == size
    assert stream.manager.post_read_batch.call_count == 3
    assert not stream.shapes


@pytest.mark.parametrize("failure", [None, "short", "count", "timeout"])
def test_unpacked_w2_consumes_scratch_only_after_all_reads(
    transfer, monkeypatch, failure
):
    plan, stream = transfer
    split = gpu_reads._read_batches
    monkeypatch.setattr(
        gpu_reads, "_read_batches", lambda ranges, **kw: split(ranges, 13, **kw)
    )
    src = torch.arange(32, dtype=torch.uint8)
    dst = torch.full((2, 4, 2), 99, dtype=torch.uint8)
    plan.shapes = {"w2_weight": (2, 4, 4)}
    plan.params = {"layer.w2_weight": dst}
    plan.part["regions"]["layer.w2_weight"] = (src.data_ptr(), src.nbytes)
    stream.manager.post_read_batch.side_effect = lambda peer, ranges, **kw: ranges

    def wait(handles, **kwargs):
        ((remote, local, length, device),) = handles[0]
        offset = remote - src.data_ptr()
        scratch = plan.scratch["w2_weight"].flatten()
        assert device == 0 and local == scratch.data_ptr() + offset
        assert torch.all(dst == 99)
        if offset == 13 and failure:
            if failure == "timeout":
                raise TimeoutError
            return (length - 1, 1, 0) if failure == "short" else (length, 0, 0)
        scratch[offset : offset + length].copy_(src[offset : offset + length])
        return length, 1, 0

    stream.manager.await_read_batches.side_effect = wait
    if failure:
        with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError):
            plan.install(stream, None)
        assert stream.manager.post_read_batch.call_count == 2
        stream.manager.deregister_tensors.assert_not_called()
        assert plan.scratch and "expert" in stream.shapes
        assert torch.all(dst == 99)
    else:
        plan.install(stream, None)
        assert torch.equal(dst, src.view(2, 4, 4)[:, :, 2:])
        stream.manager.deregister_tensors.assert_called_once()
        assert not plan.scratch and not stream.shapes


def test_descriptor_limit_even_when_ranges_can_coalesce():
    ranges = [(i, i + 64, 1, 0) for i in range(7)]
    batches = list(gpu_reads._read_batches(ranges, max_descriptors=3))
    assert [len(batch) for batch in batches] == [3, 3, 1]
    assert [item for batch in batches for item in batch] == ranges


@pytest.mark.parametrize(
    "failure", ["allocation", "registration", "prepare", "submit", "wait", None]
)
def test_gpu_lease_lifetime(monkeypatch, failure):
    from modelexpress.cross_topology import transfer

    manager = Mock()
    stream = transfer.ReceivedWeights(manager, {}, {}, {})
    stream.reads = Mock()
    stream.max_batch_descriptors = 1
    monkeypatch.setattr(transfer, "_receive", lambda *_: stream)
    monkeypatch.setattr(transfer, "_failed_reads", [])
    manager.await_read_batches.return_value = (4, 1, 0)
    if failure == "registration":
        manager.register_additional_tensors.side_effect = RuntimeError("registration")
    elif failure == "prepare":
        # The first batch completed before the next descriptor prep failed.
        manager.post_read_batch.side_effect = [
            object(),
            gpu_reads.ReadPreparationError("prepare"),
        ]
    elif failure == "submit":
        manager.post_read_batch.side_effect = RuntimeError("submit")
    elif failure == "wait":
        manager.await_read_batches.side_effect = TimeoutError("wait")

    def run():
        with transfer.receive_session(None, {}, {}) as receive:
            if failure == "allocation":
                raise MemoryError("allocation")
            with gpu_reads.registered_destinations(manager, {"dst": object()}):
                moved = gpu_reads.read_gpu_ranges(
                    receive, manager, "peer", [(100, 200, 4, 0), (104, 204, 4, 0)]
                )
                assert moved == 8

    if failure:
        with pytest.raises((RuntimeError, MemoryError, TimeoutError), match=failure):
            run()
    else:
        run()
        manager.deregister_tensors.assert_called_once_with(["dst"])
    if failure in ("submit", "wait"):
        assert transfer._failed_reads == [stream]
        manager.shutdown.assert_not_called()
        stream.reads.close.assert_not_called()
    else:
        assert not transfer._failed_reads
        manager.shutdown.assert_called_once()
        stream.reads.close.assert_called_once()
