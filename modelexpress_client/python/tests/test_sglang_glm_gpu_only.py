# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU proof of the GLM non-expert TP4 to TP8 packed snapshot."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from modelexpress.engines.sglang import glm_gpu_only as gpu


def _model(weights):
    return SimpleNamespace(named_parameters=weights.items)


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.delenv("MX_RESHARD_SERIAL_READS", raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    original = torch.empty

    def allocate(*args, device=None, **kwargs):
        return original(*args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    matrix = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    source = {
        "model.embed_tokens.weight": matrix,
        "model.layers.0.self_attn.o_proj.weight": matrix,
        "model.layers.0.mlp.gate_up_proj.weight": matrix,
        "model.layers.0.self_attn.indexer.wq_b.weight": matrix,
        "model.layers.0.self_attn.attn_mha.k_scale": torch.tensor(0.125),
        "model.layers.3.mlp.experts.w13_input_scale": torch.ones(2, 2),
        "model.layers.3.mlp.experts.g1_alphas": torch.ones(2),
        "model.layers.3.mlp.experts.w2_weight": matrix,
    }
    arena, header = gpu.pack_source(_model(source))
    target = {name: torch.empty_like(t) for name, t in source.items()}
    target["model.embed_tokens.weight"] = torch.empty_like(matrix[:4])
    target["model.layers.0.mlp.gate_up_proj.weight"] = torch.empty_like(matrix[:4])
    target["model.layers.0.self_attn.o_proj.weight"] = torch.empty(
        (8, 2), dtype=matrix.dtype
    )
    entries, expected = gpu._layout(_model(target), source=False)
    assert expected["count"] == 6
    headers = {i: header.copy() for i in range(4)}
    gpu._validate(headers, expected)

    manager = Mock()

    def post(remote_agent_name, ranges, mem_type, local_mem_type):
        assert remote_agent_name == "agent"
        assert mem_type == local_mem_type == "VRAM"
        assert len(ranges) <= 2
        for src, dst, n, device in ranges:
            assert device == 2
            assert (
                arena.data_ptr() <= src and src + n <= arena.data_ptr() + arena.numel()
            )
            ctypes.memmove(dst, src, n)
        return ranges

    manager.post_read_batch.side_effect = post
    manager.await_read_batches.side_effect = lambda batches, **kwargs: (
        sum(r[2] for r in batches[0]),
        len(batches[0]),
        0.0,
    )
    stream = SimpleNamespace(
        manager=manager,
        device="cpu",
        max_batch_bytes=64,
        max_staging_bytes=128,
        max_batch_descriptors=2,
    )
    plan = object.__new__(gpu.DenseWeights)
    plan.entries = entries
    plan.device = 2
    plan.agent = "agent"
    plan.addr = header["addr"]
    plan.half = 0
    return plan, stream, target, matrix, headers, expected


@pytest.mark.parametrize("half", [0, 1])
def test_gpu_slices(snapshot, half):
    plan, stream, target, x, *_ = snapshot
    plan.half = half
    plan.prepare(stream, "agent")
    moved = plan.install(stream)
    assert moved == 32 + 32 + 32 + 64 + 4 + 16
    assert torch.equal(target["model.embed_tokens.weight"], x[4 * half : 4 * half + 4])
    assert torch.equal(
        target["model.layers.0.self_attn.o_proj.weight"], x[:, 2 * half : 2 * half + 2]
    )
    gate_up = x[[0, 1, 4, 5] if half == 0 else [2, 3, 6, 7]]
    assert torch.equal(target["model.layers.0.mlp.gate_up_proj.weight"], gate_up)
    assert torch.equal(target["model.layers.0.self_attn.indexer.wq_b.weight"], x)
    assert target["model.layers.0.self_attn.attn_mha.k_scale"].item() == 0.125
    assert target["model.layers.3.mlp.experts.w13_input_scale"].sum() == 4
    stream.manager.deregister_tensors.assert_called_once()
    assert plan.scratch is None


@pytest.mark.parametrize("case", ["partial", "timeout", "stale", "budget"])
def test_failed_transfer(snapshot, case):
    plan, stream, *_ = snapshot
    if case == "partial":
        stream.manager.await_read_batches.side_effect = lambda *args, **kwargs: (
            1,
            1,
            0.0,
        )
    if case == "timeout":
        stream.manager.await_read_batches.side_effect = TimeoutError
    if case == "budget":
        stream.max_staging_bytes = 32
    with pytest.raises((ValueError, TimeoutError, RuntimeError)):
        plan.prepare(stream, "wrong" if case == "stale" else "agent")
        plan.install(stream)
    stream.manager.deregister_tensors.assert_not_called()
    if case in ("partial", "timeout"):
        assert plan.scratch is not None
        stream.manager.await_read_batches.assert_called_once()
    else:
        stream.manager.register_additional_tensors.assert_not_called()


@pytest.mark.parametrize(
    "field", ["addr", "digest", "bytes", "count", "layout", "rank"]
)
def test_bad_catalog(snapshot, field):
    *_, headers, expected = snapshot
    if field == "rank":
        del headers[3]
    else:
        headers[3][field] = 2**64
    with pytest.raises(ValueError):
        gpu._validate(headers, expected)


def test_unqualified_group():
    with pytest.raises(ValueError, match="unqualified"):
        gpu._route("model.layers.1.mlp.experts.new_weight")
    gate = "model.layers.2.mlp.gate_up_proj.weight"
    with pytest.raises(ValueError, match="invalid fused"):
        gpu._layout(_model({gate: torch.zeros(6, 2)}), source=True)


def test_metadata_rejects_same_size_wrong_split():
    source = _model({"model.layers.0.self_attn.o_proj.weight": torch.ones(8, 4)})
    wrong = _model({"model.layers.0.self_attn.o_proj.weight": torch.ones(4, 4)})
    _, source_header = gpu._layout(source, source=True)
    _, target_header = gpu._layout(wrong, source=False)
    assert source_header["bytes"] == target_header["bytes"]
    with pytest.raises(ValueError, match="inventory mismatch"):
        gpu._validate(
            {i: dict(source_header, addr=4096) for i in range(4)}, target_header
        )


def test_empty_parameter():
    with pytest.raises(ValueError, match="empty GLM parameter"):
        gpu._layout(_model({"model.norm.weight": torch.empty(0)}), source=True)


@pytest.mark.parametrize("failure", ["local_budget", "local_binding", "peer", None])
def test_gpu_only_vote_precedes_any_weight_writes(snapshot, monkeypatch, failure):
    from modelexpress.engines.sglang import glm_finalized as finalized

    dense, stream, *_ = snapshot
    stream.verify_checksums = False
    stream.receive_mode = "batched"
    stream.gpu_parts = {}
    stream.revision = "unit"
    stream.packed_down = True
    if failure == "local_budget":
        stream.max_staging_bytes = 32
    experts = Mock()
    experts.bind_peer.return_value = "stale" if failure == "local_binding" else "agent"
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(finalized, "FinalizedExperts", Mock(return_value=experts))
    monkeypatch.setattr(gpu, "DenseWeights", Mock(return_value=dense))
    adapter = Mock()

    def gather(local):
        experts.transfer.assert_not_called()
        stream.manager.post_read_batch.assert_not_called()
        assert (local is not None) == (failure in ("local_budget", "local_binding"))
        return (local, "peer failure" if failure == "peer" else None)

    adapter.all_gather_state.side_effect = gather
    if failure:
        with pytest.raises(RuntimeError, match="GPU-only planning failed"):
            finalized.install_gpu_only(adapter, None, stream, "modelopt_fp4")
        experts.transfer.assert_not_called()
        stream.manager.post_read_batch.assert_not_called()
    else:
        finalized.install_gpu_only(adapter, None, stream, "modelopt_fp4")
        experts.transfer.assert_called_once_with(stream.manager, "cpu", peer="agent")
        assert stream.complete
    adapter.all_gather_state.assert_called_once()
