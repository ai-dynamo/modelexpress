# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from loading_profile import LoadingProfile, size_bucket


def test_nested_spans_partition_wall_even_on_exception():
    times = iter([0, 1, 4, 6])
    p = LoadingProfile(clock=lambda: next(times))
    with pytest.raises(ValueError), p.span("outer"), p.span("inner"):
        raise ValueError("failure")
    rows = {x["stage"]: x for x in p.payload()["stages"]}
    assert rows["outer"]["inclusive_seconds"] == 6
    assert rows["outer"]["exclusive_seconds"] == 3
    assert rows["inner"]["exclusive_seconds"] == 3
    assert not p.stack


def test_iterator_attributes_consumer_and_resume_separately():
    now = [0]
    p = LoadingProfile(clock=lambda: now[0])

    def inputs():
        now[0] += 2
        yield "tensor", torch.ones(1)
        now[0] += 3

    with p.span("total"):
        for item in p.iterate(inputs()):
            assert item[0] == "tensor"
            now[0] += 7
    rows = {x["stage"]: x for x in p.payload()["stages"]}
    assert rows["stream_next"]["exclusive_seconds"] == 5
    assert rows["native_install"]["exclusive_seconds"] == 7
    assert rows["total"]["exclusive_seconds"] == 0


def test_iterator_close_restores_state_and_closes_underlying_generator():
    closed = []
    p = LoadingProfile()

    def inputs():
        try:
            yield "tensor", torch.ones(1)
        finally:
            closed.append(True)

    iterator = p.iterate(inputs())
    next(iterator)
    iterator.close()
    assert closed == [True]
    assert not p.stack
    assert p.bucket == "setup"


@pytest.mark.parametrize(
    "size,bucket",
    [(0, "<=8B"), (8, "<=8B"), (9, "<=4KiB"), (4097, "<=1MiB"), (2**26 + 1, ">64MiB")],
)
def test_size_buckets(size, bucket):
    assert size_bucket(size) == bucket


def test_instrument_restores_expert_planner():
    from modelexpress.engines.sglang import nvfp4_placement

    planner = nvfp4_placement.plan_nvfp4_placement
    with LoadingProfile().instrument():
        assert nvfp4_placement.plan_nvfp4_placement is not planner
    assert nvfp4_placement.plan_nvfp4_placement is planner


def test_profile_preserves_rank_agreement_binding(monkeypatch):
    from modelexpress.engines.sglang.adapter import SglangAdapter

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    adapter = object.__new__(SglangAdapter)
    adapter.model_config = None
    profile = LoadingProfile()
    with profile.instrument():
        assert SglangAdapter.gather_load_state(True) == (True,)
        assert adapter.all_gather_state(False) == (False,)
    assert adapter.all_gather_state(None) == (None,)
    assert profile.stats[("setup", "group_agreement")][0] == 2


def test_profile_restores_bucket_after_allocation_and_verification():
    from modelexpress.cross_topology import transfer

    profile = LoadingProfile()
    profile.bucket = "stream"
    with profile.instrument():
        value = transfer._receive_buffer((16,), torch.uint8, "cpu")
        assert profile.bucket == "stream"
        stream = object.__new__(transfer.ReceivedWeights)
        stream.verify_checksums = False
        stream._verify("weight", value)
        assert profile.bucket == "stream"
        with pytest.raises(RuntimeError):
            transfer._receive_buffer((-1,), torch.uint8, "cpu")
        assert profile.bucket == "stream"
    assert profile.stats[("<=4KiB", "allocate")][0] == 1
    assert profile.inputs["<=4KiB"] == [1, 16]
