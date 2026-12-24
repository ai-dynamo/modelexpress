# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the frozen TP4 -> TP8 expert path."""

import ctypes
import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.cross_topology import gpu_reads
from modelexpress.cross_topology import transfer as ct
from modelexpress.engines.sglang import finalized
from modelexpress.engines.sglang import nvfp4_finalized as gpu
from modelexpress.engines.sglang.nvfp4_placement import ExpertPlacement


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("finalized", [False, True])
def test_opt_in(optimized, finalized):
    opts = {"optimized_install": optimized, "finalized_experts": finalized}
    assert ct._finalized_enabled(opts) is (optimized and finalized)
    assert not ct._finalized_enabled({})
    with pytest.raises(TypeError):
        ct._finalized_enabled({"finalized_experts": "true"})


def test_rank_disagreement():
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda p: [
        p,
        dict(p, finalized_experts=False),
    ]
    with pytest.raises(ValueError, match="receive settings"):
        from modelexpress.engines.sglang.cross_topology import _target_policy

        _target_policy(adapter, {"optimized_install": True, "finalized_experts": True})


PREFIXES = ("backbone.layers.1.ffn.experts", "backbone.layers.9.ffn.experts")
SHAPES = gpu._shapes(5, 512, 256)


def publications():
    regions = {}
    addr = 4096
    for prefix in PREFIXES:
        for key, shape in SHAPES.items():
            regions[f"{prefix}.{key}"] = [addr, math.prod(shape)]
            addr += math.prod(shape)
    return {
        i: {
            "layout": gpu._layout(4),
            "device": i,
            "agents": list("abcd"),
            "regions": dict(regions),
        }
        for i in range(4)
    }


@pytest.mark.parametrize(
    "case", ["agent", "layout", "extent", "missing", "overlap", "rank"]
)
def test_mixed_or_incomplete_group(case):
    parts = publications()
    assert gpu._validate_group(parts, 4, PREFIXES, SHAPES) == tuple("abcd")
    part = parts[3]
    key = next(iter(part["regions"]))
    if case == "agent":
        part["agents"][2] = "other"
    elif case == "layout":
        part["layout"] = "bad"
    elif case == "extent":
        part["regions"][key] = [10, 1]
    elif case == "missing":
        del part["regions"][key]
    elif case == "rank":
        del parts[3]
    else:
        part["regions"][key] = [4097, part["regions"][key][1]]
    with pytest.raises(ValueError):
        gpu._validate_group(parts, 4, PREFIXES, SHAPES)


@pytest.mark.parametrize("half", [0, 1])
def test_tiled_scales(half):
    source = (
        torch.arange(8, dtype=torch.uint8)
        .view(1, 1, 8, 1)
        .expand(256, 48, 8, 512)
        .contiguous()
    )
    dest = torch.empty((256, 6144, 16), dtype=torch.uint8)
    finalized._split_down(source.view(256, 6144, 32), dest, half, scale=True)
    assert torch.equal(
        dest.view(256, 48, 4, 512), source[:, :, half * 4 : half * 4 + 4, :]
    )


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    plan = object.__new__(gpu.FinalizedExperts)
    plan.layers = ("layer",)
    plan.shapes = {"w13_weight": (2, 4, 4), "w2_weight": (2, 4, 4)}
    plan.params = {
        "layer.w13_weight": torch.empty((2, 2, 4), dtype=torch.uint8),
        "layer.w2_weight": torch.empty((2, 4, 2), dtype=torch.uint8),
    }
    raw = torch.arange(32, dtype=torch.uint8).view(2, 4, 4)
    plan.part = {
        "metadata": "YQ==",
        "regions": {k: [raw.data_ptr(), 32] for k in plan.params},
    }
    plan.device = 1
    plan.agents = ["a", "b"]
    plan.replaced = {"weight"}
    manager = Mock()
    manager.add_remote_agent.return_value = b"b"

    def read(agent, ranges, **kwargs):
        for src, dst, size, device in ranges:
            assert device == 1
            ctypes.memmove(dst, src, size)
        return object()

    manager.post_read_batch.side_effect = read
    manager.await_read_batches.return_value = (48, 3, 0.01)
    stream = SimpleNamespace(
        manager=manager,
        device="cpu",
        max_batch_descriptors=4096,
        shapes={"weight": (4,), "scale": ()},
    )
    return plan, raw, stream


@pytest.mark.parametrize("half", [0, 1])
def test_install_preserves_scalars(fixture, half):
    plan, raw, stream = fixture
    plan.half = half
    plan.install(stream, ExpertPlacement())
    assert torch.equal(plan.params["layer.w13_weight"], raw.chunk(2, 1)[half])
    assert torch.equal(plan.params["layer.w2_weight"], raw.chunk(2, 2)[half])
    assert stream.shapes == {"scale": ()}
    stream.manager.await_read_batches.assert_called_once()
    stream.manager.deregister_tensors.assert_called_once()


@pytest.mark.parametrize("failure", ["short", "timeout", "stale"])
def test_failed_read_preserves_storage(fixture, failure):
    plan, _raw, stream = fixture
    plan.half = 0
    manager = stream.manager
    if failure == "timeout":
        manager.await_read_batches.side_effect = TimeoutError
    elif failure == "short":
        manager.await_read_batches.return_value = (47, 3, 0)
    else:
        manager.add_remote_agent.return_value = "stale"
    with pytest.raises((RuntimeError, TimeoutError, ValueError)):
        plan.install(stream, ExpertPlacement())
    manager.deregister_tensors.assert_not_called()
    assert "weight" in stream.shapes
    if failure == "stale":
        manager.post_read_batch.assert_not_called()
    else:
        assert plan.scratch
        manager.await_read_batches.assert_called_once()


@pytest.mark.parametrize("case", ["valid", "duplicate", "missing", "rebind"])
def test_native_postprocess_restored(monkeypatch, case):
    plan = object.__new__(gpu.FinalizedExperts)
    plan.layers = ("layer",)
    plan.shapes = SHAPES
    plan.params = {f"layer.{k}": torch.ones(2) for k in SHAPES}
    native = Mock()
    utils = SimpleNamespace(prepare_static_weights_for_trtllm_fp4_moe=native)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.layers.quantization", SimpleNamespace(utils=utils)
    )
    w13, s13, w2, s2 = plan.params.values()

    def post(result):
        prepare = utils.prepare_static_weights_for_trtllm_fp4_moe
        prepare(w13.clone(), w2, s13, s2)
        if case != "missing":
            actual = prepare(w13, w2.clone() if case == "rebind" else w2, s13, s2)
            assert actual == (w13, s13, w2, s2)
        if case == "duplicate":
            prepare(w13, w2, s13, s2)
        return result

    adapter = SimpleNamespace(after_weight_iter_load=post)
    if case == "valid":
        assert plan.postprocess(adapter, 42) == 42
    else:
        with pytest.raises(RuntimeError):
            plan.postprocess(adapter, 42)
    native.assert_called_once()
    assert utils.prepare_static_weights_for_trtllm_fp4_moe is native


@pytest.mark.parametrize(
    "feature",
    ["optimized_metadata", "overlap_reads", "packed_down", "node_sharing", "gpu_only"],
)
def test_suboptions_never_enable_installation(feature):
    assert not any(ct._features({feature: True}).values())
    with pytest.raises(TypeError):
        ct._features({feature: 1})


@pytest.mark.parametrize(
    "opts",
    [
        {"gpu_only": True},
        {"gpu_only": True, "finalized_experts": True},
        {"gpu_only": True, "optimized_metadata": True, "verify_checksums": True},
        {
            "node_sharing": True,
            "optimized_metadata": True,
            "finalized_experts": True,
            "prefetch": True,
        },
        {
            "overlap_reads": True,
            "gpu_only": True,
            "finalized_experts": True,
            "optimized_metadata": True,
        },
    ],
)
def test_conflicting_features(opts):
    with pytest.raises(ValueError):
        ct._features(dict(opts, optimized_install=True))


@pytest.mark.parametrize("failure", ["worker", "loader", None])
def test_overlap_joins_before_return(monkeypatch, failure):
    import threading

    plan = object.__new__(gpu.FinalizedExperts)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    entered = threading.Event()
    installed = threading.Event()
    done = threading.Event()

    def worker(device, stream):
        assert device == 0
        entered.set()
        assert installed.wait(timeout=3)
        done.set()
        if failure == "worker":
            raise RuntimeError("worker")

    plan._read_worker = worker

    def run():
        with plan.overlap(SimpleNamespace()):
            assert entered.wait(timeout=3)
            installed.set()
            if failure == "loader":
                raise RuntimeError("loader")

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
    assert done.is_set()


def test_compact_fetch_failure_is_voted(monkeypatch):
    from modelexpress.cross_topology import optimized_metadata

    monkeypatch.setattr(
        optimized_metadata, "fetch", Mock(side_effect=TimeoutError("peer timeout"))
    )
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda value: [value, (None, "valid")]
    with pytest.raises(ValueError, match="peer timeout"):
        ct._receive(
            adapter,
            {
                "source_endpoints": ["fake"],
                "optimized_install": True,
                "optimized_metadata": True,
            },
            {},
        )
    adapter.all_gather_state.assert_called_once()


@pytest.mark.parametrize("failure", ["peer", "listener", None])
def test_frozen_registration_lifetime(monkeypatch, failure):
    manager = Mock(agent_name="agent-0")
    manager.register_tensors.return_value = b"metadata"
    adapter = Mock()
    adapter.get_worker_rank.return_value = 0
    error = "peer failed" if failure == "peer" else None
    adapter.all_gather_state.side_effect = [
        (None, error, None, None),
        tuple(f"agent-{rank}" for rank in range(4)),
        (None,) * 4,
    ]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(gpu_reads, "NixlTransferManager", lambda *_: manager)
    monkeypatch.setattr(gpu, "capture", lambda *args: (gpu._layout(4), {}))
    identity = {
        "checkpoint_revision": "arbitrary-revision",
        "quantization": "modelopt_fp4",
    }
    sessions = []

    def publish():
        with finalized.publish(Mock(), adapter, identity, sessions) as part:
            assert part["device"] == 0
            assert part["metadata"] == "bWV0YWRhdGE="
            assert not sessions
            if failure == "listener":
                raise OSError("listener failed")

    if failure:
        with pytest.raises(
            ValueError if failure == "peer" else OSError, match=failure + " failed"
        ):
            publish()
        manager.shutdown.assert_called_once()
        assert not sessions
    else:
        publish()
        manager.shutdown.assert_not_called()
        assert sessions == [(manager, {})]


@pytest.mark.parametrize(
    "tp,experts,hidden,width", [(1, 7, 512, 256), (3, 12, 1024, 512)]
)
def test_layout_from_runtime_without_model_config(
    monkeypatch, tp, experts, hidden, width
):
    class Method:
        enable_flashinfer_trtllm_moe = True
        use_flashinfer_trtllm_weight_layout = True
        load_up_proj_weight_first = False
        quant_config = SimpleNamespace(group_size=16)

    for module, symbols in (
        ("sglang.version", SimpleNamespace(__version__="0.5.22")),
        (
            "sglang.srt.eplb.expert_location",
            SimpleNamespace(get_global_expert_location_metadata=lambda: None),
        ),
        (
            "sglang.srt.layers.quantization.modelopt_quant",
            SimpleNamespace(ModelOptNvFp4FusedMoEMethod=Method),
        ),
    ):
        monkeypatch.setitem(sys.modules, module, symbols)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    layer = SimpleNamespace(
        w13_weight=torch.empty(experts, 2 * width, hidden // 2, device="meta"),
        quant_method=Method(),
        moe_runner_config=SimpleNamespace(is_gated=True),
        moe_tp_size=tp,
        moe_tp_rank=0,
        moe_ep_size=1,
        use_presharded_weights=False,
        num_local_experts=experts,
        intermediate_size_per_partition=width,
        _expert_storage_rank=0,
        _num_local_routed=experts,
    )
    modules = {"encoder.blocks.42.router.experts": layer}
    model = SimpleNamespace(named_modules=modules.items)
    assert gpu._layers(model, tp) == (modules, experts, hidden, width)
    layer.intermediate_size_per_partition -= 1
    with pytest.raises(ValueError, match="unqualified"):
        gpu._layers(model, tp)


def test_frozen_donor_accepts_only_exact_swizzled_scale_aliases(monkeypatch):
    model = torch.nn.Module()
    layer = model.experts = torch.nn.Module()
    params = {}
    for proj in ("w13", "w2"):
        scale = torch.nn.Parameter(torch.ones(4), requires_grad=False)
        setattr(layer, f"{proj}_weight_scale", scale)
        setattr(layer, f"{proj}_blockscale_swizzled", scale)
        params[f"experts.{proj}_weight_scale"] = scale
    monkeypatch.setattr(gpu, "_layers", lambda *_: ({"experts": layer}, 5, 512, 256))
    monkeypatch.setattr(gpu, "_parameters", lambda *_: params)
    assert gpu.capture(model, 4)[1] == params
    with pytest.raises(ValueError, match="aliased"):
        finalized.check_storage(model, params)
    layer.w2_blockscale_swizzled = layer.w13_weight_scale
    with pytest.raises(ValueError, match="aliased"):
        gpu.capture(model, 4)
    layer.w2_blockscale_swizzled = torch.nn.Parameter(layer.w2_weight_scale.view(-1))
    with pytest.raises(ValueError, match="aliased"):
        gpu.capture(model, 4)


def test_read_batches_preserve_source_and_destination_offsets():
    ranges = [(100, 20, 3, 1), (103, 23, 15, 1), (300, 500, 6, 2)]
    assert list(gpu_reads._read_batches(ranges, limit=8)) == [
        [(100, 20, 3, 1), (103, 23, 5, 1)],
        [(108, 28, 8, 1)],
        [(116, 36, 2, 1), (300, 500, 6, 2)],
    ]


def test_large_expert_read_uses_separate_operations():
    gib = 1 << 30
    ranges = [(100, 200, 2 * gib + 1, 0)]
    batches = list(gpu_reads._read_batches(ranges))
    assert [sum(r[2] for r in batch) for batch in batches] == [gib, gib, 1]
    assert batches[-1] == [(100 + 2 * gib, 200 + 2 * gib, 1, 0)]


def test_gpu_coverage_excludes_only_declared_nextn_suffix():
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=2, num_nextn_predict_layers=1),
        model=SimpleNamespace(start_layer=0, end_layer=2, layers=[None, None]),
    )
    names = {f"model.layers.{i}.mlp.experts.0.up_proj.weight" for i in range(4)}
    names.update({"model.layers.2", "other.layers.2.input", "model.layers.foo.input"})
    assert gpu._unused_prediction_inputs(model, names) == {
        "model.layers.2.mlp.experts.0.up_proj.weight"
    }
    model.model.layers.append(None)
    assert not gpu._unused_prediction_inputs(model, names)
    model.model.layers.pop()
    model.model.end_layer = 1
    assert not gpu._unused_prediction_inputs(model, names)
    model.model.end_layer = 2
    model.config.num_nextn_predict_layers = 0
    assert not gpu._unused_prediction_inputs(model, names)


@pytest.mark.parametrize("failure", ["peer", "dense", "expert", None])
def test_full_inventory_voted_before_writes_and_retained_on_failure(
    monkeypatch, failure
):
    from modelexpress.engines.sglang import dense_snapshot

    expert = Mock()
    dense = Mock()
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda x: [
        x,
        "remote planning error" if failure == "peer" else None,
    ]
    stream = SimpleNamespace(
        manager=Mock(),
        device="cpu",
        packed_down=True,
        gpu_parts={},
        gpu_read_in_flight=False,
        complete=False,
        finalized=None,
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(gpu, "FinalizedExperts", lambda *a, **k: expert)
    monkeypatch.setattr(dense_snapshot, "DenseWeights", lambda *a: dense)
    if failure == "peer":
        with pytest.raises(ValueError, match="remote planning error"):
            gpu.install_snapshot(adapter, Mock(), stream)
        expert.transfer.assert_not_called()
        dense.install.assert_not_called()
        assert not stream.gpu_read_in_flight and not stream.complete
    elif failure:

        def timeout(*args, **kwargs):
            stream.gpu_read_in_flight = True
            raise TimeoutError

        if failure == "expert":
            expert.transfer.side_effect = timeout
        else:
            dense.install.side_effect = timeout
        with pytest.raises(TimeoutError):
            gpu.install_snapshot(adapter, Mock(), stream)
        assert stream.finalized is expert and expert.dense is dense
        assert stream.gpu_read_in_flight and not stream.complete
    else:
        gpu.install_snapshot(adapter, Mock(), stream)
        expert.transfer.assert_called_once_with(
            stream.manager, stream, peer=expert.bind_peer.return_value
        )
        dense.install.assert_called_once_with(stream)
        assert stream.complete and not stream.gpu_read_in_flight


@pytest.mark.parametrize("pending", [True, False])
def test_overlap_manager_retains_only_unconfirmed_reads(monkeypatch, pending):
    manager = Mock()
    monkeypatch.setattr(gpu_reads, "NixlTransferManager", lambda *_: manager)
    stream = SimpleNamespace(gpu_read_in_flight=False)
    with (
        pytest.raises(RuntimeError, match="read failed"),
        gpu_reads.overlap_manager(0, stream) as reader,
    ):
        assert reader is manager
        stream.gpu_read_in_flight = pending
        raise RuntimeError("read failed")
    if pending:
        manager.shutdown.assert_not_called()
        assert stream.worker_manager is manager
    else:
        manager.shutdown.assert_called_once()
