# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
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
    stream = cross.ReceivedWeights(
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
    selective.install(stream, *plan)
    expected = Rank()
    expected.load_weights(src.items())
    torch.testing.assert_close(model.fused, expected.fused)
    assert stream.transport.bytes_moved == 32
    assert stream.complete
    stream.manager.deregister_tensors.assert_called_once()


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
        selective.install(stream, *plan)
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
    monkeypatch.setattr(cross, "checkpoint_quantization", lambda config: None)
    model = Rank()
    config = SimpleNamespace(
        hf_config=SimpleNamespace(to_dict=dict), dtype=torch.bfloat16
    )
    stream = Mock(
        complete=True, verify_checksums=options.get("verify_checksums", False)
    )
    stream.__iter__ = Mock(return_value=(item for item in ()))
    monkeypatch.setattr(cross, "_receive", lambda *args: stream)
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
    cross._sessions.append(stream)
    try:
        assert (
            cross.load_cross_topology(model, None, config, None, json.dumps(settings))
            is model
        )
    finally:
        if stream in cross._sessions:
            cross._sessions.remove(stream)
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
def test_peer_preflight_blocks_writes(monkeypatch, error):
    adapter = Mock()
    adapter.all_gather_state.return_value = [
        (None, None, ("direct", 0)),
        (error, "unsupported", ("direct", 0)),
    ]
    stream = Mock(verify_checksums=False)
    monkeypatch.setattr(
        selective, "install", lambda *args: pytest.fail("unexpected write")
    )
    if error:
        with pytest.raises(RuntimeError, match=error):
            cross._try_selective_install(adapter, Rank(), stream, None)
    else:
        assert not cross._try_selective_install(adapter, Rank(), stream, None)


def test_only_tied_checkpoint_head_can_be_ignored():
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(2, 2)
            self.lm_head = self.model.embed_tokens

        def load_weights(self, weights):
            for name, value in weights:
                if name == "model.embed_tokens.weight":
                    param = self.model.embed_tokens.weight
                    param.weight_loader(param, value)

    model = Tied()
    src = torch.ones(2, 2)
    stream = SimpleNamespace(
        shapes={"model.embed_tokens.weight": (2, 2), "lm_head.weight": (2, 2)},
        dtypes={"model.embed_tokens.weight": src.dtype, "lm_head.weight": src.dtype},
        domains={
            "model.embed_tokens.weight": [
                Shard((0, 0), (2, 2), "p", src.data_ptr(), 4, "")
            ]
        },
    )

    def loader(param, weight):
        param.data.copy_(weight)

    _, reads = selective.plan_install(model, stream, loader)
    assert sum(d.nbytes for d in reads) == 16
    model.lm_head = torch.nn.Embedding(2, 2)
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
    )
    path = name.split(".0.")[0].replace("block_sparse_moe", "mlp")
    model.named_modules = lambda: [(path, experts)]
    src = torch.arange(48, dtype=torch.uint8).reshape(12, 4)
    # Source TP3 -> target TP2. Each window crosses a source boundary.
    domains = {
        name: [Shard((i, 0), (4, 4), str(i), src[i].data_ptr(), 1) for i in (0, 4, 8)]
    }
    stream = cross.ReceivedWeights(
        Mock(),
        {name: tuple(src.shape)},
        {name: src.dtype},
        domains,
        receive_mode="batched",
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
    "reason", ["ep", "checksums", "presharded", "mode", "peer", "dtype", "uneven"]
)
def test_expert_fallback_preserves_full_inputs(monkeypatch, reason):
    stream, prepare, adapter, experts, _, name = _packed_expert(monkeypatch)
    if reason == "ep":
        experts.moe_ep_size = 2
    elif reason == "checksums":
        stream.verify_checksums = True
    elif reason == "presharded":
        experts.use_presharded_weights = True
    elif reason == "mode":
        stream.receive_mode = "per_tensor"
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
