# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch
from modelexpress.engines.sglang import cross_topology as cross
from modelexpress.engines.sglang import glm_placement as glm
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


class Experts:
    def __init__(self, rank, flip=False):
        self.rank = rank
        self.flip = flip
        for prefix in ("w13", "w2"):
            for suffix, width, dtype in (
                ("weight", 8, torch.uint8),
                ("weight_scale", 4, torch.float8_e4m3fn),
                ("weight_scale_2", 0, torch.float32),
                ("input_scale", 0, torch.float32),
            ):
                if not width:
                    shape = (2, 2) if prefix == "w13" else (2,)
                elif prefix == "w13":
                    shape = (2, 12, width)
                else:
                    shape = (2, 12, width // 2)
                p = torch.zeros(shape, dtype=dtype)
                p.weight_loader = self.weight_loader
                setattr(self, f"{prefix}_{suffix}", p)

    def weight_loader(self, param, tensor, key, *, expert_id, shard_id):
        out = param[expert_id]
        if shard_id != "w2":
            index = int((shard_id == "w1") != self.flip)
            out = out.chunk(2)[index]
        if tensor.ndim:
            tensor = tensor.chunk(2, dim=int(shard_id == "w2"))[self.rank]
        out.copy_(tensor)


def fixture(monkeypatch, rank=0, flip=False):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    layer = Experts(rank, flip)
    oracle = Experts(rank)
    mapping = []
    inputs = {}
    for i in range(2):
        for proj, shard in (
            ("gate_proj", "w1"),
            ("up_proj", "w3"),
            ("down_proj", "w2"),
        ):
            src = f"experts.{i}.{proj}."
            dst = "experts.w2_" if shard == "w2" else "experts.w13_"
            mapping.append((dst, src, i, shard))
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                key = dst.split(".")[1] + suffix
                param = getattr(oracle, key)
                if param.ndim == 3:
                    width = 8 if suffix == "weight" else 4
                    tensor = (
                        (torch.arange(12 * width, dtype=torch.uint8) + len(inputs))
                        .view(12, width)
                        .view(param.dtype)
                    )
                else:
                    tensor = torch.tensor(float(len(inputs)))
                inputs["mlp." + src + suffix] = tensor
                oracle.weight_loader(param, tensor, key, expert_id=i, shard_id=shard)
    inputs["other"] = torch.arange(11)
    domains = {}
    for name, tensor in inputs.items():
        domains[name] = [
            Shard(
                (0,) * tensor.ndim,
                tuple(tensor.shape),
                "s",
                tensor.data_ptr(),
                tensor.element_size(),
            )
        ]
    stream = cross.ReceivedWeights(
        Mock(),
        {k: tuple(t.shape) for k, t in inputs.items()},
        {k: t.dtype for k, t in inputs.items()},
        domains,
        receive_mode="batched",
        max_batch_bytes=96,
        max_staging_bytes=512,
    )
    stream.transport = InMemoryReferenceTransport()

    def prepare():
        plan = glm._plan(
            {"mlp.experts": layer}, ["mlp"], mapping, stream, {}, rank, 2, 2
        )
        stream.placement = plan
        stream.windows = plan.windows

    return inputs, layer, oracle, stream, prepare


@pytest.mark.parametrize("rank", [0, 1])
def test_exact_expert_buffers_and_passthrough(monkeypatch, rank):
    inputs, layer, oracle, stream, prepare = fixture(monkeypatch, rank)
    prepare()
    assert len(stream.placement.direct) == 8
    assert len(stream.placement.parents) == 2
    assert len(stream.placement.staged) == 16
    assert not torch.count_nonzero(layer.w13_weight)
    remaining = dict(stream)
    assert list(remaining) == ["other"]
    assert torch.equal(remaining["other"], inputs["other"])
    for key, param in vars(oracle).items():
        if isinstance(param, torch.Tensor):
            assert torch.equal(
                getattr(layer, key).view(torch.uint8), param.view(torch.uint8)
            )
    assert stream.complete and stream.placement is None
    assert stream.manager.deregister_tensors.call_count == 2


def test_scratch_preflight_rejects_swapped_order(monkeypatch):
    inputs, layer, _, stream, prepare = fixture(monkeypatch, flip=True)
    with pytest.raises(UnsupportedReshard, match="layout"):
        prepare()
    assert not torch.count_nonzero(layer.w13_weight)
    assert not stream.started
    assert inputs


def test_partial_read_does_not_release_or_retry(monkeypatch):
    inputs, _, _, stream, prepare = fixture(monkeypatch)
    prepare()
    stream.transport.read = Mock(side_effect=RuntimeError("failed"))
    with pytest.raises(RuntimeError, match="failed"):
        list(stream)
    assert not stream.complete
    assert stream.placement.parents and stream.arenas and inputs
    stream.manager.deregister_tensors.assert_not_called()


def test_geometry_rebinds_session_and_addresses():
    cache = {}
    src = torch.arange(48, dtype=torch.uint8).reshape(12, 4)
    dest = torch.empty(6, 4, dtype=src.dtype)
    window = glm.RowWindow((12, 4), 6, 6)
    shards = [Shard((0, 0), (12, 4), "first", src.data_ptr(), 1)]
    cross.plan_tensor("first", dest, shards, window, cache)
    other = src + 1
    target = torch.empty_like(dest)
    shards = [Shard((0, 0), (12, 4), "second", other.data_ptr(), 1)]
    reads = cross.plan_tensor("second", target, shards, window, cache)
    assert len(cache) == 1 and reads[0].session == "second"
    InMemoryReferenceTransport().read(reads)
    assert torch.equal(target, other[6:])
    shards = [Shard((0, 0), (11, 4), "second", other.data_ptr(), 1)]
    with pytest.raises(ValueError, match="incomplete"):
        cross.plan_tensor("second", target, shards, window, cache)


def test_missing_block_scale_prevents_live_writes(monkeypatch):
    inputs, layer, _, stream, prepare = fixture(monkeypatch)
    del stream.shapes["mlp.experts.1.gate_proj.weight_scale"]
    with pytest.raises(UnsupportedReshard, match="unsupported expert input"):
        prepare()
    assert not torch.count_nonzero(layer.w13_weight)
    assert not stream.started and inputs
