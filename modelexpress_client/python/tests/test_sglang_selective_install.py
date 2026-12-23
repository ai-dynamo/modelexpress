# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.engines.sglang import cross_topology as cross
from modelexpress.engines.sglang import selective_install as selective
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


@pytest.mark.parametrize("value", [1, None, "true", "false"])
@pytest.mark.parametrize("flag", ["optimized_install", "prefetch", "batch_scales"])
def test_invalid_policy_reaches_group(value, flag):
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda state: (state, state)
    with pytest.raises(ValueError, match="boolean"):
        cross._target_policy(adapter, {flag: value})
    adapter.all_gather_state.assert_called_once()


@pytest.mark.parametrize("flag", ["optimized_install", "prefetch", "batch_scales"])
def test_policy_must_agree_before_transfer(flag):
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda state: (
        state,
        {**state, flag: False},
    )
    assert not cross._target_policy(adapter, {})
    with pytest.raises(ValueError, match="differ"):
        cross._target_policy(adapter, {flag: True})


class Rank(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fused = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
        self.fused.weight_loader = self.load_slice

    def load_slice(self, param, weight, offset):
        assert param is self.fused
        param[offset : offset + 2].copy_(weight[1:3, 2:])

    def load_weights(self, weights):
        for name, weight in weights:
            self.fused.weight_loader(self.fused, weight, 0 if name == "a" else 2)


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    src = {
        name: torch.arange(16, dtype=torch.float32).reshape(4, 4) + i * 16
        for i, name in enumerate("ab")
    }
    domains = {
        n: [
            Shard((row, 0), (2, 4), str(row), t[row].data_ptr(), 4, "")
            for row in (0, 2)
        ]
        for n, t in src.items()
    }
    stream = cross.transfer.ReceivedWeights(
        Mock(),
        {n: t.shape for n, t in src.items()},
        {n: t.dtype for n, t in src.items()},
        domains,
        max_batch_descriptors=2,
    )
    stream.transport = InMemoryReferenceTransport()
    return src, stream


def test_selective_fused_shards(inputs):
    src, stream = inputs
    model = Rank()
    plan = selective.plan_install(model, stream, None)
    assert not model.fused.count_nonzero()
    stream.install_direct(*plan)
    expected = Rank()
    expected.load_weights(src.items())
    torch.testing.assert_close(model.fused, expected.fused)
    assert stream.transport.bytes_moved == 32
    assert stream.complete
    stream.manager.deregister_tensors.assert_called_once()


@pytest.mark.parametrize("stage", ["sync", "deregister"])
def test_direct_install_must_finish_before_completion(inputs, monkeypatch, stage):
    _, stream = inputs
    model = Rank()
    plan = selective.plan_install(model, stream, None)
    if stage == "sync":
        monkeypatch.setattr(
            torch.cuda, "synchronize", Mock(side_effect=[None, RuntimeError(stage)])
        )
    else:
        stream.manager.deregister_tensors.side_effect = RuntimeError(stage)
    with pytest.raises(RuntimeError, match=stage):
        stream.install_direct(*plan)
    assert not stream.complete
    assert stream.pending["fused"] is model.fused
    with pytest.raises(RuntimeError, match="only be consumed once"):
        stream.install_direct(*plan)


def test_incomplete_destination_rejected(inputs):
    _src, stream = inputs
    model = Rank()
    del stream.shapes["b"]
    with pytest.raises(UnsupportedReshard, match="coverage"):
        selective.plan_install(model, stream, None)
    assert not model.fused.count_nonzero()
    stream.manager.register_additional_tensors.assert_not_called()


def test_uncertain_read_retains_model(inputs):
    _src, stream = inputs
    model = Rank()
    plan = selective.plan_install(model, stream, None)
    stream.transport.read = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        stream.install_direct(*plan)
    assert stream.pending["fused"] is model.fused
    assert not stream.complete
    stream.manager.deregister_tensors.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"optimized_install": False},
        {"optimized_install": True, "verify_checksums": True},
        {"optimized_install": True},
    ],
)
def test_native_route_for_default_and_fallback(monkeypatch, options):
    monkeypatch.setattr(cross, "_get_sglang_parallel_context", lambda: None)
    adapter = Mock()
    adapter.build_identity.return_value = SimpleNamespace(
        pipeline_parallel_size=1, tensor_parallel_size=1
    )
    adapter.all_gather_state.side_effect = lambda state: (state,)
    adapter.apply_weight_iter.side_effect = lambda result, weights: result
    adapter.after_weight_iter_load.side_effect = lambda result: result
    monkeypatch.setattr(cross, "SglangAdapter", lambda *args: adapter)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cross, "checkpoint_quantization", lambda config, **kwargs: None)
    model = Rank()
    config = SimpleNamespace(
        hf_config=SimpleNamespace(to_dict=dict), dtype=torch.bfloat16
    )
    stream = Mock(
        complete=True,
        read_in_flight=False,
        gpu_read_in_flight=False,
        shapes={"a": (2,)},
        dtypes={"a": torch.int64},
        verify_checksums=options.get("verify_checksums", False),
    )
    stream.__iter__ = Mock(return_value=(item for item in ()))
    monkeypatch.setattr(cross.transfer, "_receive", lambda *args: stream)
    if not options.get("optimized_install"):
        monkeypatch.setattr(
            cross,
            "_try_selective_install",
            lambda *args: pytest.fail("unexpected selective install"),
        )
    monkeypatch.setattr(
        selective, "plan_install", lambda *args: pytest.fail("unexpected trace")
    )
    settings = dict(options, role="target", checkpoint_revision="abc", group_id="run")
    stream.release.side_effect = stream.manager.shutdown
    assert (
        cross.load_cross_topology(model, None, config, None, json.dumps(settings))
        is model
    )
    adapter.apply_weight_iter.assert_called_once()
    adapter.after_weight_iter_load.assert_called_once()
    stream.manager.shutdown.assert_called_once()


def test_shadow_keeps_tied_head_without_aliasing_live_weights():
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(8, 2)
    model.head = model.embed
    shadow = selective._shadow(model, {})
    assert shadow.head is shadow.embed
    assert shadow.head.weight.is_meta
    assert not model.embed.weight.is_meta
    assert list(dict(shadow.named_parameters())) == ["embed.weight"]


@pytest.mark.parametrize("error", [None, "peer trace failed"])
def test_peer_preflight_blocks_writes(inputs, dense_adapter, error):
    _, stream = inputs
    adapter = dense_adapter
    adapter.all_gather_state.side_effect = lambda local: [
        local,
        (error, "unsupported", ("direct", 0)),
    ]
    if error:
        with pytest.raises(RuntimeError, match=error):
            cross._try_selective_install(adapter, Rank(), stream, None)
    else:
        assert not cross._try_selective_install(adapter, Rank(), stream, None)
    stream.manager.register_additional_tensors.assert_not_called()
    assert not stream.started


def test_only_tied_checkpoint_alias_can_be_ignored():
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.lookup = torch.nn.Embedding(2, 2)
            self.readout = self.model.lookup

        def load_weights(self, weights):
            for name, value in weights:
                if name == "model.lookup.weight":
                    param = self.model.lookup.weight
                    param.weight_loader(param, value)

    model = Tied()
    src = torch.ones(2, 2)
    stream = SimpleNamespace(
        shapes={"model.lookup.weight": (2, 2), "readout.weight": (2, 2)},
        dtypes={"model.lookup.weight": src.dtype, "readout.weight": src.dtype},
        domains={
            "model.lookup.weight": [Shard((0, 0), (2, 2), "p", src.data_ptr(), 4, "")]
        },
    )

    def loader(param, weight):
        param.data.copy_(weight)

    _, reads, _ = selective.plan_install(model, stream, loader)
    assert sum(d.nbytes for d in reads) == 16
    model.readout = torch.nn.Embedding(2, 2)
    with pytest.raises(UnsupportedReshard, match="incomplete source"):
        selective.plan_install(model, stream, loader)


def _packed_expert(monkeypatch, kimi=False, rank=0):
    if kimi:
        module, cls, quant = (
            "kimi_k3",
            "KimiK31ForConditionalGeneration",
            "compressed-tensors",
        )
        name = (
            "language_model.model.layers.1.block_sparse_moe.experts.0.w3.weight_packed"
        )
    else:
        module, cls, quant = "glm4_moe", "GlmMoeDsaForCausalLM", "modelopt_fp4"
        name = "model.layers.1.mlp.experts.0.gate_proj.weight"
    model = type(cls, (), {"__module__": "sglang.srt.models." + module})()
    experts = SimpleNamespace(
        moe_tp_size=2,
        moe_tp_rank=rank,
        moe_ep_size=1,
        use_presharded_weights=False,
        use_triton_kernels=False,
        num_local_experts=4,
        w13_weight=torch.zeros(4, 12, 4, dtype=torch.uint8),
    )

    def weight_loader(self, param, tensor, key, *, expert_id, shard_id):
        part = tensor.narrow(0, 6 * self.moe_tp_rank, 6)
        param[expert_id].chunk(2)[int(shard_id == "w3")].copy_(part)

    experts.w13_weight.weight_loader = weight_loader.__get__(experts)
    path = name.split(".0.")[0].replace("block_sparse_moe", "mlp")
    model.named_modules = lambda: [(path, experts)]
    src = torch.arange(48, dtype=torch.uint8).reshape(12, 4)
    # Source TP3 -> target TP2. Each window crosses a source boundary.
    domains = {
        name: [Shard((i, 0), (4, 4), str(i), src[i].data_ptr(), 1) for i in (0, 4, 8)]
    }
    stream = cross.transfer.ReceivedWeights(
        Mock(),
        {name: tuple(src.shape)},
        {name: src.dtype},
        domains,
        max_staging_bytes=64,
    )
    stream.transport = InMemoryReferenceTransport()
    adapter = Mock()
    adapter.get_global_rank.return_value = rank
    adapter.all_gather_state.side_effect = lambda state: [state, state]
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def prepare():
        # Packed experts always use the native iterator for final placement.
        assert not cross._try_selective_install(adapter, model, stream, quant)

    return stream, prepare, adapter, experts, src, name


@pytest.mark.parametrize("kimi", [True, False])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("inference", [False, True])
def test_packed_expert_selective_read(monkeypatch, kimi, rank, inference):
    stream, prepare, _, _, src, name = _packed_expert(monkeypatch, kimi, rank)
    with torch.inference_mode(inference):
        prepare()
        iterator = iter(stream)
        key, weight = next(iterator)
        assert key == name and weight.shape == src.shape
        assert stream.transport.bytes_moved == 24
        with pytest.raises(RuntimeError, match="unexpected packed expert"):
            weight.narrow(0, (1 - rank) * 6, 6)
        with pytest.raises(RuntimeError, match="unexpected packed expert"):
            weight.clone()
        assert torch.equal(weight.narrow(0, rank * 6, 6), src.chunk(2)[rank])
        assert not list(iterator)
        assert stream.complete


@pytest.mark.parametrize(
    "reason", ["ep", "checksums", "presharded", "peer", "dtype", "uneven"]
)
def test_expert_fallback_preserves_full_inputs(monkeypatch, reason):
    stream, prepare, adapter, experts, _, name = _packed_expert(monkeypatch)
    if reason == "ep":
        experts.moe_ep_size = 2
    elif reason == "checksums":
        stream.verify_checksums = True
    elif reason == "presharded":
        experts.use_presharded_weights = True
    elif reason == "peer":
        adapter.all_gather_state.side_effect = lambda state: [
            state,
            (None, None, ("expert_rows", "different")),
        ]
    elif reason == "dtype":
        stream.dtypes[name] = torch.float32
    elif reason == "uneven":
        stream.shapes[name] = (11, 4)
    before = stream.shapes.copy()
    prepare()
    assert not stream.windows
    assert stream.shapes == before
    assert not stream.started


def test_loader_must_consume_selected_rows(monkeypatch):
    stream, prepare, *_ = _packed_expert(monkeypatch)
    prepare()
    with pytest.raises(RuntimeError, match="skipped selected rows"):
        list(stream)
    assert not stream.complete


@pytest.mark.parametrize("rank", [0, 1])
def test_kimi_prefetch_reuses_geometry_across_experts(monkeypatch, rank):
    stream, prepare, _, _, src, name = _packed_expert(monkeypatch, kimi=True, rank=rank)
    matrices = {name: src}
    for expert in range(1, 4):
        key = name.replace("experts.0.", f"experts.{expert}.")
        matrix = matrices[key] = src + expert
        stream.shapes[key] = tuple(matrix.shape)
        stream.dtypes[key] = matrix.dtype
        stream.domains[key] = [
            Shard((i, 0), (4, 4), f"{expert}-{i}", matrix[i].data_ptr(), 1)
            for i in (0, 4, 8)
        ]
    stream.prefetch = True
    stream.max_batch_bytes = 64
    transport = stream.transport
    transport.post_reads = Mock(side_effect=lambda batch: batch)
    transport.await_reads = Mock(
        side_effect=lambda batch, **kwargs: transport.read(batch)
    )
    prepare()
    assert stream.placement is None
    for key, weight in stream:
        local = weight.narrow(0, rank * 6, 6)
        assert torch.equal(local, matrices[key].chunk(2)[rank])
    assert stream.complete and stream.prefetched_batches == 3
    assert len(stream.geometry) == 1
    assert transport.bytes_moved == 4 * 24


@pytest.fixture
def dense_adapter(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_loader.weight_utils",
        SimpleNamespace(default_weight_loader=None),
    )
    adapter = Mock()
    adapter.all_gather_state.side_effect = lambda state: [state, state]
    return adapter


def test_unknown_dense_model_uses_actual_loader_order(dense_adapter, inputs):
    class Ordered(Rank):
        def load_weights(self, weights):
            for i, (_, value) in enumerate(weights):
                self.fused.weight_loader(self.fused, value, 2 * i)

    src, stream = inputs
    stream.shapes = dict(reversed(stream.shapes.items()))
    model, native = Ordered(), Ordered()
    native.load_weights(reversed(src.items()))
    assert cross._try_selective_install(dense_adapter, model, stream, None)
    torch.testing.assert_close(model.fused, native.fused)
    assert stream.transport.bytes_moved == 32


@pytest.mark.parametrize(
    "case",
    [
        "rebind",
        "derived",
        "dtype",
        "peer",
        "unsupported",
        "alias",
        "buffer_alias",
        "mutate",
        "opaque",
        "zero",
        "meta",
        "offload",
    ],
)
def test_unknown_dense_preflight_keeps_live_model_untouched(
    dense_adapter, inputs, case
):
    class Dynamic(Rank):
        def load_weights(self, weights):
            if case == "zero":
                weights = [(name, value.zero_()) for name, value in weights]
            if case == "meta":
                self.fused[0, 0].item()
            if case == "unsupported":
                rows = list(weights)
                if len(rows) > 1:
                    raise UnsupportedReshard("bulk-only operation")
                weights = rows
            super().load_weights(weights)
            if case == "mutate":
                self.cache.append(self.fused)
            if case == "derived":
                self.register_buffer("derived", self.fused.clone())
            if case == "rebind":
                self.fused = torch.nn.Parameter(self.fused.clone())

    _, stream = inputs
    model = Dynamic()
    model.cache = []
    if case == "dtype":
        stream.dtypes["a"] = torch.bfloat16
    if case == "alias":
        model.alias = torch.nn.Parameter(model.fused.detach())
    if case == "buffer_alias":
        model.register_buffer("other", model.fused.detach())
    if case == "opaque":
        model.lock = threading.Lock()
    if case == "offload":
        stream.device = "cuda:0"
    if case == "peer":
        dense_adapter.all_gather_state.side_effect = lambda state: [
            state,
            (None, "unsupported", ("direct", 0)),
        ]
    assert not cross._try_selective_install(dense_adapter, model, stream, None)
    assert not model.cache
    assert not model.fused.count_nonzero() and not hasattr(model, "derived")
    assert not stream.started and not stream.transport.bytes_moved
    stream.manager.register_additional_tensors.assert_not_called()


@pytest.mark.parametrize("quant", [None, "compressed-tensors", "modelopt_fp4"])
@pytest.mark.parametrize("wrong_slice", [True, False])
def test_runtime_expert_probe_ignores_model_class(monkeypatch, quant, wrong_slice):
    from modelexpress.engines.sglang.expert_rows import plan_expert_rows

    stream, _, _, layer, _, name = _packed_expert(monkeypatch)
    dtype = torch.bfloat16 if quant is None else torch.uint8
    key = "decoder.blocks.17.experts.0.w1.weight"
    if quant == "compressed-tensors":
        key += "_packed"
    stream.shapes = {key: stream.shapes[name]}
    stream.dtypes = {key: dtype}
    model = SimpleNamespace(
        named_modules=lambda: [("decoder.blocks.17.experts", layer)]
    )
    if wrong_slice:

        def incompatible(self, param, sample, *args, **kwargs):
            sample.narrow(0, 6, 6)

        layer.w13_weight.weight_loader = incompatible.__get__(layer)
        with pytest.raises(UnsupportedReshard, match="expert loader"):
            plan_expert_rows(model, stream, quant, 0, 2)
    else:
        windows = plan_expert_rows(model, stream, quant, 0, 2)
        assert windows[key].count == 6 and windows[key].start == 0
    assert not layer.w13_weight.count_nonzero()
    assert not stream.started


def test_shadow_uses_partition_without_a_live_process_group():
    group = type(
        "GroupCoordinator",
        (),
        {"__module__": "sglang.srt.distributed.parallel_state"},
    )()
    group.rank_in_group = 1
    group.world_size = 2
    group.is_first_rank = False
    group.is_last_rank = True
    group.process_group = threading.Lock()
    model = Rank()
    model.tp_group = group
    model.alt_stream = torch.Stream(device="cpu")
    twin = selective._shadow(model, {})
    assert twin.tp_group.rank_in_group == 1 and twin.tp_group.world_size == 2
    assert not hasattr(twin.tp_group, "process_group")
    assert not isinstance(twin.alt_stream, torch.Stream)
    assert twin.fused.weight_loader.__self__ is twin


def test_dense_transpose_skips_elementwise_reads(dense_adapter, inputs):
    class Transposed(Rank):
        def load_weights(self, weights):
            for name, value in weights:
                self.fused.weight_loader(self.fused, value.t(), 0 if name == "a" else 2)

    _, stream = inputs
    assert not cross._try_selective_install(dense_adapter, Transposed(), stream, None)
    stream.manager.register_additional_tensors.assert_not_called()


@pytest.mark.parametrize(
    "mode", ["zero", "fill", "hole", "nonzero", "overlap", "partial", "negative_zero"]
)
def test_observed_padding_only(inputs, mode):
    src, stream = inputs
    del stream.shapes["b"]

    class Padded(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(
                torch.full((6, 4), 123.0), requires_grad=False
            )

        def load_weights(self, weights):
            for _, value in weights:
                self.table.weight_loader(self.table, value)

    def load(param, value):
        param[:4].data.copy_(value)
        if mode == "fill":
            param[4:].data.fill_(0)
        elif mode == "zero":
            param[4:].zero_()
        elif mode == "nonzero":
            param[4:].fill_(1)
        elif mode == "overlap":
            param[3:].data.fill_(0)
        elif mode == "partial":
            param[4:, 1:].zero_()
        elif mode == "negative_zero":
            param[4:].fill_(-0.0)

    model = Padded()
    if mode in ("fill", "zero"):
        plan = selective.plan_install(model, stream, load)
        assert torch.all(model.table == 123)
        stream.install_direct(*plan)
        assert torch.equal(model.table[:4], src["a"])
        assert not model.table[4:].count_nonzero()
    else:
        with pytest.raises(UnsupportedReshard):
            selective.plan_install(model, stream, load)
        assert torch.all(model.table == 123)


def test_nested_loader_state_requires_native_replay(inputs, dense_adapter):
    class Stateful(Rank):
        def load_weights(self, weights):
            super().load_weights(weights)
            self.cache["state"][0]["ready"] = True

    model = Stateful()
    model.cache = {"state": ({"ready": False},)}
    model.cache["cycle"] = model.cache
    _, stream = inputs
    assert not cross._try_selective_install(dense_adapter, model, stream, None)
    assert not model.cache["state"][0]["ready"]
    assert not stream.started and not stream.transport.bytes_moved


def test_padded_experts_keep_full_checkpoint(monkeypatch):
    stream, prepare, _, experts, _, _ = _packed_expert(monkeypatch, rank=1)
    loader = experts.w13_weight.weight_loader
    experts.w13_weight = torch.zeros(4, 16, 4, dtype=torch.uint8)
    experts.w13_weight.weight_loader = loader
    prepare()
    assert not stream.windows and not stream.started
