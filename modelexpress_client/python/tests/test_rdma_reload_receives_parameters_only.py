# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reload receives the model's parameters and nothing else.

A reload target is a model that has already been loaded, post-processed and,
after a process checkpoint or a level-2 sleep, warmed up and served. Only its
parameter storage is released; its buffers and the engine's runtime state are
live. Discovery registers all of it, because a cold target needs the derived
tensors, and the receive used to write all of it.

Observed on vLLM with tensor parallelism: a fused GEMM + all-reduce workspace
held as a plain attribute of each attention module keeps its barrier counters
in an int32 tensor. They are non-zero only while a launch is in flight. A
restored worker that received them from a serving peer waited forever in its
first launch that used a counter the peer had been in the middle of.

Run: pytest tests/test_rdma_reload_receives_parameters_only.py
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from modelexpress import p2p_pb2
from modelexpress.load_strategy.context import LoadResult
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
from modelexpress.tensor_utils import adopt_hidden_tensors, collect_module_tensors

AGENT = "mx-auto-worker0-0d6a01a9"
NUM_RANKS = 8


def _model(flag: int) -> nn.Module:
    """An attention layer with a weight, a derived buffer and a kernel workspace."""
    model = nn.Module()
    model.o_proj = nn.Linear(4, 4, bias=False)
    model.register_buffer("scale", torch.ones(4), persistent=False)
    flags = torch.zeros(8, dtype=torch.int32)
    flags[5] = flag
    model.gemm_rs_ar = SimpleNamespace(flags=flags)
    return model


def _catalog(model: nn.Module, backend) -> dict[str, torch.Tensor]:
    adopt_hidden_tensors(model, backend)
    return collect_module_tensors(model, backend)


def _descriptors(catalog: dict[str, torch.Tensor]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            name=name,
            addr=tensor.data_ptr(),
            size=tensor.numel() * tensor.element_size(),
            device_id=0,
            dtype=str(tensor.dtype),
            mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_VRAM,
        )
        for name, tensor in catalog.items()
    ]


def _receive(target: nn.Module, peer: nn.Module, backend, *, is_reload: bool):
    """Drive one receive whose transfer copies the peer's bytes by name."""
    peer_catalog = _catalog(peer, backend)
    target_catalog = _catalog(target, backend)

    def copy(*, source_tensors, destination_tensors, **_kwargs):
        local = target_catalog if destination_tensors is None else destination_tensors
        with torch.no_grad():
            for descriptor in source_tensors:
                if descriptor.name in local:
                    local[descriptor.name].copy_(peer_catalog[descriptor.name])
        return 0, len(source_tensors), 0.01

    manager = MagicMock()
    manager.receive_from_source.side_effect = copy
    adapter = MagicMock()
    adapter.requires_exact_tensor_catalog.return_value = False
    ctx = SimpleNamespace(
        global_rank=0,
        worker_rank=0,
        worker_id="target-0",
        is_reload=is_reload,
        require_exact_tensor_catalog=is_reload,
        nixl_manager=manager,
        tensors=target_catalog,
        accelerator_backend=SimpleNamespace(name="cuda", synchronize=MagicMock()),
        adapter=adapter,
        identity=SimpleNamespace(model_name="m"),
        mx_client=SimpleNamespace(worker_rpc_retry_policy=lambda: (0, 0.0)),
    )
    source = SimpleNamespace(
        agent_name=AGENT,
        worker_grpc_endpoint="",
        metadata_endpoint="10.0.18.37:5555",
        nixl_metadata=b"blob",
        accelerator="cuda",
    )
    with (
        patch("modelexpress.load_strategy.rdma_strategy.register_tensors"),
        patch(
            "modelexpress.load_strategy.rdma_strategy.worker_tensor_descriptors",
            return_value=_descriptors(peer_catalog),
        ),
    ):
        RdmaStrategy()._receive_from_peer(
            LoadResult(value=target, model=target), ctx, source, "src-1", "worker-1"
        )
    return manager.receive_from_source.call_args.kwargs


@pytest.fixture
def backend(mock_accelerator_backend_cls):
    return mock_accelerator_backend_cls(torch_device_type="cpu")


def test_reload_keeps_a_serving_peers_barrier_counter_out(backend):
    """The peer is mid-launch: three of eight ranks have arrived at one barrier."""
    peer, target = _model(flag=3), _model(flag=0)
    with torch.no_grad():
        peer.o_proj.weight.fill_(7.0)
        peer.scale.fill_(2.0)

    received = _receive(target, peer, backend, is_reload=True)

    assert torch.equal(target.o_proj.weight, peer.o_proj.weight)
    # The last rank to arrive would read 3 + NUM_RANKS and never NUM_RANKS.
    assert int(target.gemm_rs_ar.flags[5]) == 0
    assert torch.equal(target.scale, torch.ones(4))
    assert set(received["destination_tensors"]) == {"o_proj.weight"}
    assert [t.name for t in received["source_tensors"]] == ["o_proj.weight"]
    assert received["require_exact_match"] is True


def test_cold_load_still_receives_derived_tensors(backend):
    """A cold target holds dummy values in every registered tensor."""
    peer, target = _model(flag=0), _model(flag=0)
    with torch.no_grad():
        peer.scale.fill_(2.0)

    received = _receive(target, peer, backend, is_reload=False)

    assert torch.equal(target.scale, peer.scale)
    assert received["destination_tensors"] is None
    assert len(received["source_tensors"]) == 3


def test_reload_receives_a_non_contiguous_parameters_storage(backend):
    """A parameter registered as its storage view is still a parameter."""
    peer, target = _model(flag=0), _model(flag=0)
    for model, value in ((peer, 5.0), (target, 0.0)):
        model.w = nn.Parameter(torch.full((4, 4), value).t()[:, :2])

    received = _receive(target, peer, backend, is_reload=True)

    assert set(received["destination_tensors"]) == {"o_proj.weight", "w.__storage"}
    assert torch.equal(target.w, peer.w)
