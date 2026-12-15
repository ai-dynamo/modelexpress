# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from modelexpress.engines.sglang import glm_placement as glm
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


def _native(param, value, key, *, expert_id, shard_id):
    if key.endswith("input_scale") or shard_id == "w2":
        param[expert_id] = value
    else:
        param[expert_id, {"w3": 0, "w1": 1}[shard_id]] = value


def _fixture(reverse=False, shape=()):
    plan = glm.ExpertPlacement()
    params = {}
    for expert in range(2):
        for shard in ("w1", "w2", "w3"):
            for suffix in ("input_scale", "weight_scale_2"):
                name = f"experts.{expert}.{shard}.{suffix}"
                down = shard == "w2"
                key = ("w2_" if down else "w13_") + suffix
                if key not in params:
                    param = torch.zeros(2) if down else torch.zeros(2, 2)
                    param.weight_loader = _native
                    params[key] = param
                plan.staged[name] = (params[key], key, expert, shard)
    # Tiny arena includes padding and unrelated entries. Each projection
    # has a different value, so reversing the catalog changes the expected result.
    arena = torch.zeros(8 * len(plan.staged) + 1, dtype=torch.uint8)
    views = {}
    for index, name in enumerate(plan.staged):
        start = index * 8
        views[name] = arena[start : start + 4].view(torch.float32).view(shape)
        views[name].fill_(index + 1)
    order = reversed(views) if reverse else iter(views)
    stream = SimpleNamespace(
        shapes=dict.fromkeys(order, shape),
        dtypes=dict.fromkeys(views, torch.float32),
    )
    return plan, params, stream, arena, views


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shape", [(), (1,)])
def test_scale_gathers_follow_native_checkpoint_order(reverse, shape):
    plan, params, stream, arena, views = _fixture(reverse, shape)
    expected = {key: torch.zeros_like(p) for key, p in params.items()}
    for name in stream.shapes:
        _, key, expert, shard = plan.staged[name]
        _native(expected[key], views[name], key, expert_id=expert, shard_id=shard)
    glm._plan_scales(plan, stream, 2)
    assert all(not torch.count_nonzero(p) for p in params.values())
    assert plan.install_scales(arena, views) == 12
    assert len(plan.scale_batches) == 4
    assert plan.scales == views.keys()
    for key, param in params.items():
        assert torch.equal(param, expected[key])


def test_tiny_miss_retains_every_callback():
    plan, params, stream, arena, views = _fixture()
    glm._plan_scales(plan, stream, 2)
    # Even a slot whose value would be overwritten disables the entire group.
    del views["experts.0.w1.input_scale"]
    assert plan.install_scales(arena, views) == 0
    assert not plan.scales
    assert all(not torch.count_nonzero(p) for p in params.values())


@pytest.mark.parametrize("fault", ["changed_loader", "dtype", "incomplete"])
def test_scale_preflight_never_mutates_live_parameters(fault):
    plan, params, stream, _, _ = _fixture()
    if fault == "changed_loader":
        params["w13_input_scale"].weight_loader = lambda *args, **kwargs: None
    elif fault == "dtype":
        stream.dtypes["experts.0.w1.input_scale"] = torch.float16
    else:
        del stream.shapes["experts.0.w1.weight_scale_2"]
    with pytest.raises(UnsupportedReshard, match="scalar"):
        glm._plan_scales(plan, stream, 2)
    assert all(not torch.count_nonzero(p) for p in params.values())


@pytest.mark.parametrize("budget, callbacks", [(256, 0), (32, 12)])
def test_stream_gathers_all_scales_or_keeps_all_callbacks(
    monkeypatch, budget, callbacks
):
    from unittest.mock import Mock

    from modelexpress.engines.sglang.cross_topology import ReceivedWeights
    from modelexpress_rl.refit.reshard.slice_plan import Shard
    from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    plan, params, catalog, _arena, views = _fixture(reverse=True)
    expected = {key: torch.zeros_like(p) for key, p in params.items()}
    for name in catalog.shapes:
        _, key, expert, shard = plan.staged[name]
        _native(expected[key], views[name], key, expert_id=expert, shard_id=shard)
    glm._plan_scales(plan, catalog, 2)
    plan.load_staged = Mock(wraps=plan.load_staged)
    stream = ReceivedWeights(
        Mock(),
        catalog.shapes,
        catalog.dtypes,
        {k: [Shard((), (), "s", v.data_ptr(), 4)] for k, v in views.items()},
        receive_mode="batched",
        max_staging_bytes=budget,
        batch_scales=True,
        prefetch=True,
    )
    stream.placement = plan
    stream.transport = InMemoryReferenceTransport()
    assert list(stream) == []
    assert stream.complete and plan.load_staged.call_count == callbacks
    for key, param in params.items():
        assert torch.equal(param, expected[key])
