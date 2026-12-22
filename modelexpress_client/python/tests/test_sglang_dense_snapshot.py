# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU replay of a frozen dense GPU inventory and its doubled-TP reads."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.engines.sglang import dense_snapshot as dense
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


class Rows(torch.nn.Module):
    pass


class Merged(torch.nn.Module):
    pass


class Columns(torch.nn.Module):
    pass


class Replica(torch.nn.Module):
    pass


class Vocab(torch.nn.Module):
    pass


class Attention(torch.nn.Module):
    pass


KINDS = {
    Rows: "rows",
    Columns: "columns",
    Replica: "replica",
    Merged: "merged",
    Vocab: "vocab",
    Attention: "attention",
    torch.nn.LayerNorm: "norm",
}


def param(*shape):
    n = torch.Size(shape).numel()
    return torch.nn.Parameter(
        torch.arange(n, dtype=torch.float32).reshape(shape), requires_grad=False
    )


def fixture(tp, rank):
    model = torch.nn.Module()
    group = SimpleNamespace(world_size=tp, rank_in_group=rank)
    for name, cls in (
        ("a", Rows),
        ("b", Columns),
        ("joined", Merged),
        ("shared", Replica),
    ):
        module = cls()
        setattr(model, name, module)
        module.tp_group = group
        module.input_size = module.output_size = 16
        module.weight = param(
            16 // tp if cls in (Rows, Merged) else 16,
            16 // tp if cls is Columns else 16,
        )
    model.joined.output_sizes = [8, 8]
    model.v = Vocab()
    model.v.tp_size = tp
    model.v.tp_group = group
    model.v.num_embeddings_padded = 16
    model.v.org_vocab_size = model.v.num_embeddings = 13
    model.v.weight = param(16 // tp, 16)
    model.attention = Attention()
    model.attention.k_scale = param()
    model.norm = torch.nn.LayerNorm(16)
    model.ff = torch.nn.Module()
    model.ff.experts = torch.nn.Module()
    model.ff.experts.w2_weight = param(4, 16, 8 // tp)
    model.ff.experts.g1_alphas = param(4)
    model.ff.experts.w13_input_scale = param(4, 2)
    model.ff.gate = torch.nn.Module()
    model.ff.gate.weight = param(4, 16)
    model.ff.gate.e_score_correction_bias = param(4)
    return model


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(rank=0)
    monkeypatch.setattr(dense, "_kinds", lambda: KINDS)
    monkeypatch.setattr(dense, "_check_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: state.rank)
    return state


def source(runtime, tp):
    parts, models, refs = {}, [], []
    agents = [f"rank{i}" for i in range(tp)]
    for i in range(tp):
        runtime.rank = i
        model = fixture(tp, i)
        for t in model.parameters():
            t.detach().add_(i * 1000)
        packed, header = dense.pack_source(model, tp)
        refs.append(packed)
        parts[i] = {"dense": header, "agents": agents, "regions": {"expert": [16, 32]}}
        models.append(model)
    return parts, models, refs


def receiver():
    manager = Mock()

    def read(*, ranges, remote_agent_name, **kwargs):
        for src, dst, n, dev in ranges:
            assert remote_agent_name == f"rank{dev}"
            ctypes.memmove(dst, src, n)
        return ranges

    manager.post_read_batch.side_effect = read
    manager.await_read_batches.side_effect = lambda handles, **kw: (
        sum(span[2] for span in handles[0]),
        len(handles[0]),
        0.001,
    )
    return SimpleNamespace(
        manager=manager,
        device="cpu",
        max_staging_bytes=1024,
        max_batch_bytes=512,
        max_batch_descriptors=2,
    )


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_complete_dense_roundtrip(runtime, tp):
    parts, models, refs = source(runtime, tp)
    assert len(refs) == tp
    for rank in range(tp * 2):
        runtime.rank = rank
        index, half = divmod(rank, 2)
        target = fixture(tp * 2, rank)
        for t in target.parameters():
            t.detach().fill_(-1)
        plan = dense.DenseWeights(target, parts, rank, tp * 2)
        stream = receiver()
        plan.prepare(stream, f"rank{index}")
        total = plan.install(stream)
        assert total == sum(item[-1] for item in plan.entries.values())
        assert stream.manager.post_read_batch.call_count > 1
        for name, value in target.named_parameters():
            if name in {"ff.experts.w2_weight", "ff.experts.g1_alphas"}:
                assert torch.all(value == -1)
                continue
            raw = models[index].get_parameter(name)
            if name in ("a.weight", "v.weight"):
                raw = raw.chunk(2, 0)[half]
            elif name == "b.weight":
                raw = raw.chunk(2, 1)[half]
            elif name == "joined.weight":
                raw = torch.cat([part.chunk(2)[half] for part in raw.chunk(2)])
            assert torch.equal(value, raw), name
        stream.manager.deregister_tensors.assert_called_once()


@pytest.mark.parametrize(
    "case", ["unknown", "router", "vocab", "merged", "expert", "rank", "rebound", "tp"]
)
def test_no_layout_guess(runtime, case):
    model = fixture(2, 0)
    if case == "unknown":
        model.extra = torch.nn.Linear(16, 16)
    if case == "router":
        model.ff.gate.weight = param(3, 16)
    if case == "vocab":
        model.v.num_embeddings += 1
    if case == "merged":
        model.joined.output_sizes = [4, 12]
    if case == "expert":
        model.ff.experts.w13_input_scale = param(4)
    if case == "rank":
        runtime.rank = 1
    if case == "rebound":
        model.a.weight = param(1, 16)
    if case == "tp":
        model.b.input_size *= 2
    with pytest.raises(UnsupportedReshard):
        dense.pack_source(model, 2)


def test_aliased_storage(runtime):
    model = fixture(2, 0)
    model.register_buffer("view", model.shared.weight[0])
    with pytest.raises(ValueError, match="aliased"):
        dense.pack_source(model, 2)


@pytest.mark.parametrize(
    "case", ["addr", "digest", "shape", "overlap", "down", "missing", "group"]
)
def test_dense_publication_validation(runtime, case):
    parts, _, refs = source(runtime, 2)
    runtime.rank = 0
    model = fixture(4, 0)
    hdr = parts[1]["dense"]
    if case == "addr":
        hdr["addr"] = 2**64 - 1
    if case == "digest":
        hdr["digest"] = "bad"
    if case == "shape":
        model.norm = torch.nn.LayerNorm(4)
    if case == "overlap":
        hdr["addr"] = 17
    if case == "down":
        parts[1]["packed_down"] = {"addr": refs[1].data_ptr() + 24, "bytes": 16}
    if case == "missing":
        del parts[1]["dense"]
    if case == "group":
        del parts[1]
    with pytest.raises((ValueError, TypeError)):
        dense.DenseWeights(model, parts, 0, 4)


@pytest.mark.parametrize("case", ["peer", "budget", "short", "timeout"])
def test_reject_bad_peer_or_transfer(runtime, case):
    parts, _, refs = source(runtime, 1)
    assert len(refs) == 1
    target = fixture(2, 0)
    plan = dense.DenseWeights(target, parts, 0, 2)
    stream = receiver()
    with pytest.raises((RuntimeError, ValueError, TimeoutError)):
        if case == "budget":
            stream.max_staging_bytes = 1
        plan.prepare(stream, "stale" if case == "peer" else "rank0")
        if case == "short":
            stream.manager.await_read_batches.side_effect = None
            stream.manager.await_read_batches.return_value = (0, 0, 0.1)
        if case == "timeout":
            stream.manager.await_read_batches.side_effect = TimeoutError
        plan.install(stream)
    if case in ("short", "timeout"):
        assert plan.scratch is not None
        stream.manager.deregister_tensors.assert_not_called()
    else:
        stream.manager.post_read_batch.assert_not_called()


def test_snapshot_rebuilds_and_captures_derived_buffers_before_quantization(
    monkeypatch,
):
    from contextlib import nullcontext

    from modelexpress.engines.sglang import cross_topology as cross
    from modelexpress.engines.sglang import nvfp4_finalized
    from modelexpress.engines.sglang.adapter import SglangAdapter

    class Model(torch.nn.Module):
        derived = None

        def post_load_weights(self):
            assert self.derived is None
            self.derived = self.weight.detach() * 2

    def postprocess(adapter, result):
        assert dict(result.model.named_buffers())["derived"].item() == 6
        return result

    def install(adapter, model, stream):
        model.weight = torch.nn.Parameter(torch.tensor(3.0))
        stream.finalized = SimpleNamespace(postprocess=postprocess)

    adapter = SglangAdapter.__new__(SglangAdapter)
    adapter.accelerator_backend = SimpleNamespace(is_accel_tensor=lambda t: True)
    adapter.all_gather_state = lambda value: [value]
    adapter.get_worker_rank = lambda: 0
    monkeypatch.setattr(
        cross.transfer, "receiving", lambda *args: nullcontext(SimpleNamespace())
    )
    monkeypatch.setattr(nvfp4_finalized, "install_snapshot", install)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    opts = {
        "role": "target",
        "optimized_install": True,
        "optimized_metadata": True,
        "gpu_only": True,
        "finalized_experts": True,
        "finalized_parameters": True,
    }
    model = Model()
    assert (
        cross._install(
            model, adapter, SimpleNamespace(tensor_parallel_size=2), opts, {}
        )
        is model
    )
