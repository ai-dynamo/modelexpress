# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model with undiscoverable parameters must not serve P2P.

Tensor discovery only collects accelerator tensors, so host-resident
parameters (DeepSeek V4.1 Engram tables in pinned host memory) were never
transferred. The target reported a complete transfer and then served its
dummy values.

Run: pytest tests/test_host_resident_parameters_guard.py
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from modelexpress import p2p_pb2
from modelexpress.adapter import StrategyFailed
from modelexpress.load_strategy import base, nixl_p2p_strategy as rdma_strategy
from modelexpress.load_strategy.context import LoadContext, LoadResult
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy


def _ctx(backend, *, draft=False, discovers_host_parameters=False):
    adapter = MagicMock()
    adapter.discovers_host_parameters.return_value = discovers_host_parameters
    return LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("meta"),
        identity=p2p_pb2.SourceIdentity(model_name="test/model"),
        worker_id="test-worker",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="draft" if draft else "main",
        publication_namespace="draft-0" if draft else "",
        port_offset=10000 if draft else 0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=None,
        vmm_arena=None,
        adapter=adapter,
        accelerator_backend=backend,
        mx_client=MagicMock(),
    )


def _model(*, host_table: bool):
    model = nn.Module()
    model.attn = nn.Parameter(torch.empty(4, device="meta"))
    if host_table:
        model.engram = nn.Parameter(torch.empty(4))
    return model


@pytest.fixture
def backend(mock_accelerator_backend_cls):
    return mock_accelerator_backend_cls(torch_device_type="meta")


@pytest.fixture
def patched(monkeypatch):
    """Take the environment checks out of the picture; they are not under test."""
    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda ctx: True)


@pytest.mark.parametrize("draft", [False, True])
def test_source_with_host_parameters_does_not_register_or_publish(patched, backend, draft):
    ctx = _ctx(backend, draft=draft)
    model = _model(host_table=True)

    with patch.object(base, "_init_nixl_manager") as init:
        base.register_tensors(LoadResult(value=model, model=model), ctx)
    with patch.object(base, "publish_metadata_and_ready") as publish:
        base.publish_metadata(ctx)

    ctx.adapter.discover_tensors.assert_not_called()
    init.assert_not_called()
    assert ctx.nixl_manager is None
    publish.assert_not_called()


def test_source_releases_a_manager_created_before_registration(patched, backend):
    """Artifact install can create the manager before the strategy chain runs.

    Left in place, publish_metadata() would advertise a source with no weights.
    """
    ctx = _ctx(backend)
    artifact_manager = MagicMock()
    ctx.nixl_manager = artifact_manager
    model = _model(host_table=True)

    base.register_tensors(LoadResult(value=model, model=model), ctx)
    with patch.object(base, "publish_metadata_and_ready") as publish:
        base.publish_metadata(ctx)

    artifact_manager.shutdown.assert_called_once()
    artifact_manager.register_tensors.assert_not_called()
    assert ctx.nixl_manager is None
    publish.assert_not_called()


def test_draft_with_host_parameters_keeps_the_shared_manager(patched, backend):
    """The main load still serves from the agent a draft pass shares."""
    ctx = _ctx(backend)
    ctx.p2p_role = "draft"
    shared = MagicMock()
    ctx.shared_nixl_manager = shared
    model = _model(host_table=True)

    base.register_tensors(LoadResult(value=model, model=model), ctx)

    shared.shutdown.assert_not_called()
    shared.register_additional_tensors.assert_not_called()
    assert ctx.nixl_manager is None


def test_source_with_accelerator_parameters_registers(patched, backend):
    ctx = _ctx(backend)
    model = _model(host_table=False)
    ctx.adapter.discover_tensors.return_value = {"attn": model.attn}
    manager = MagicMock()
    manager.tensor_descriptors = []

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(LoadResult(value=model, model=model), ctx)

    assert ctx.nixl_manager is manager
    manager.register_tensors.assert_called_once_with({"attn": model.attn})


def test_source_registers_host_parameters_when_discovery_includes_them(
    patched, backend
):
    ctx = _ctx(backend, discovers_host_parameters=True)
    model = _model(host_table=True)
    discovered = {"attn": model.attn, "engram": model.engram}
    ctx.adapter.discover_tensors.return_value = discovered
    manager = MagicMock()
    manager.tensor_descriptors = []

    with patch.object(base, "_init_nixl_manager", return_value=manager):
        base.register_tensors(LoadResult(value=model, model=model), ctx)

    assert ctx.nixl_manager is manager
    manager.register_tensors.assert_called_once_with(discovered)


def test_source_with_undiscovered_device_parameter_does_not_register(
    patched, mock_accelerator_backend_cls
):
    # The meta parameter is on neither this accelerator nor the host, so
    # discovery would skip it even with host parameters included.
    ctx = _ctx(mock_accelerator_backend_cls(), discovers_host_parameters=True)
    model = _model(host_table=True)

    with patch.object(base, "_init_nixl_manager") as init:
        base.register_tensors(LoadResult(value=model, model=model), ctx)

    ctx.adapter.discover_tensors.assert_not_called()
    init.assert_not_called()
    assert ctx.nixl_manager is None


@pytest.mark.parametrize("draft", [False, True])
def test_target_with_host_parameters_falls_back_before_receiving(
    patched, backend, monkeypatch, draft
):
    """A source that still advertises such a model must not be received from."""
    ctx = _ctx(backend, draft=draft)
    ctx.is_reload = False
    model = _model(host_table=True)
    monkeypatch.setattr(rdma_strategy, "worker_tensor_descriptors", lambda _w: [])

    with patch.object(base, "_init_nixl_manager") as init:
        with pytest.raises(StrategyFailed, match="NIXL registration failed") as excinfo:
            RdmaStrategy()._receive_from_peer(
                LoadResult(value=model, model=model),
                ctx,
                SimpleNamespace(worker_grpc_endpoint="", nixl_metadata=b""),
                "mx-source",
                "worker",
            )

    assert excinfo.value.mutated is True
    ctx.adapter.discover_tensors.assert_not_called()
    init.assert_not_called()


def test_target_with_artifact_manager_falls_back_before_receiving(
    patched, backend, monkeypatch
):
    """An existing manager must not let an empty registration pass as ready.

    A same-family receive that matches no tensors returns success, so the
    target would finalize and serve its dummy weights.
    """
    ctx = _ctx(backend)
    ctx.is_reload = False
    artifact_manager = MagicMock()
    ctx.nixl_manager = artifact_manager
    model = _model(host_table=True)
    monkeypatch.setattr(rdma_strategy, "worker_tensor_descriptors", lambda _w: [])

    with pytest.raises(StrategyFailed, match="NIXL registration failed"):
        RdmaStrategy()._receive_from_peer(
            LoadResult(value=model, model=model),
            ctx,
            SimpleNamespace(worker_grpc_endpoint="", nixl_metadata=b""),
            "mx-source",
            "worker",
        )

    artifact_manager.shutdown.assert_not_called()
    artifact_manager.receive_from_source.assert_not_called()
    RdmaStrategy().rollback(ctx)
    artifact_manager.shutdown.assert_called_once()
