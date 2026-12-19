# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for post-cold-start sleep/reload lifecycle unlock and stubbed stage meta guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from modelexpress import p2p_pb2


def test_post_cold_start_sleep_and_reload_unlocked(monkeypatch):
    pytest.importorskip("vllm")
    from modelexpress.engines.vllm.loader import MxModelLoader
    from modelexpress.metadata import publish as publication

    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    load_cfg = SimpleNamespace(load_format="modelexpress", model_loader_extra_config={})
    loader = MxModelLoader(load_cfg)  # type: ignore[arg-type]

    # While initial cold start is in progress, sleep & reload remain blocked.
    loader._cold_start_in_progress = True
    with pytest.raises(RuntimeError, match="in progress"):
        loader.on_sleep(2)
    with pytest.raises(RuntimeError, match="in progress"):
        loader.reload_model(MagicMock(), MagicMock(), torch.nn.Linear(2, 2))

    # Once initial cold start completes, active P2P reader drain timeouts propagate
    # before sleep state or unpublish mutates.
    loader._cold_start_in_progress = False
    fake_lease = MagicMock()
    fake_nixl = MagicMock()
    loader._ctx = SimpleNamespace(
        global_rank=0,
        worker_rank=0,
        device_id=0,
        publication_namespace="",
        donor_lease=fake_lease,
        nixl_manager=fake_nixl,
    )  # type: ignore[assignment]
    with patch("modelexpress.engines.vllm.loader.drain_tensor_readers") as drain_mock:
        drain_mock.side_effect = TimeoutError("active reader")
        with pytest.raises(TimeoutError, match="active reader"):
            loader.on_sleep(2)
    assert loader._last_sleep_level is None

    # Clean drain releases donor_lease + NIXL manager, removes the active entry
    # from _nixl_managers, and records sleep level.
    from modelexpress.engines.vllm import loader as loader_mod

    monkeypatch.setitem(loader_mod._nixl_managers, 0, fake_nixl)
    with (
        patch("modelexpress.engines.vllm.loader.drain_tensor_readers"),
        patch("modelexpress.engines.vllm.loader.unpublish_metadata") as unpub,
    ):
        loader.on_sleep(2)
    unpub.assert_called_once()
    fake_lease.stop.assert_called_once()
    fake_nixl.shutdown.assert_called_once()
    assert 0 not in loader_mod._nixl_managers
    assert loader._ctx.donor_lease is None
    assert loader._last_sleep_level == 2

    # Under MX_P2P_COLD_START=1, centralized publication (_heartbeat_threads
    # without _worker_servers) fails closed so a cold-start source cannot tear
    # down NIXL memory under an unfenced reader; with MX_P2P_COLD_START=0,
    # standard centralized sleep unpublishes cleanly.
    monkeypatch.setitem(publication._heartbeat_threads, 0, MagicMock())
    monkeypatch.delitem(publication._worker_servers, 0, raising=False)
    with pytest.raises(RuntimeError, match="enable MX_P2P_METADATA"):
        loader.on_sleep(1)

    monkeypatch.setenv("MX_P2P_COLD_START", "0")
    with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as unpub_central:
        loader.on_sleep(1)
    unpub_central.assert_called_once()
    assert loader._last_sleep_level == 1

    # Waking level-1 sleep re-registers the recreated NIXL manager in _nixl_managers.
    woken_mgr = MagicMock()
    monkeypatch.setattr(
        loader_mod,
        "register_tensors",
        lambda _res, ctx, reuse_discovered=False: setattr(ctx, "nixl_manager", woken_mgr),
    )
    with patch("modelexpress.engines.vllm.loader.publish_metadata") as pub_wake:
        loader.on_wake_up(["weights"])
    pub_wake.assert_called_once()
    assert loader_mod._nixl_managers.get(0) is woken_mgr
    loader_mod._nixl_managers.pop(0, None)


def test_vllm_adapter_ignores_stage_missing_layer_meta_params():
    pytest.importorskip("vllm")
    from modelexpress.engines.vllm.adapter import VllmAdapter

    class StageMissingLayer(torch.nn.Module):
        pass

    root = torch.nn.Module()
    root.vision = StageMissingLayer()
    root.image_newline = torch.nn.Parameter(torch.empty(4, device="meta"))
    root.text_weight = torch.nn.Parameter(torch.ones(4))

    sub = torch.nn.Module()
    sub.unmaterialized = torch.nn.Parameter(torch.empty(4, device="meta"))
    root.decoder = sub

    adapter = object.__new__(VllmAdapter)
    ignored = adapter.ignored_undiscovered_parameters(root)
    assert ignored == frozenset({"image_newline"})


def test_stubbed_stage_meta_parameters_ignored_and_failed_donor_releases_lease(
    monkeypatch,
):
    """Direct meta parameters on StageMissingLayer-stubbed modules (e.g. VLM
    delimiters under --language-model-only) are ignored during registration,
    while genuine registration failures immediately release donor_lease."""
    from modelexpress.load_strategy import base
    from modelexpress.load_strategy.context import LoadContext, LoadResult

    class StageMissingLayer(torch.nn.Module):
        pass

    root = torch.nn.Module()
    root.vision = StageMissingLayer()
    root.image_start = torch.nn.Parameter(torch.empty(8, device="meta"))
    root.active_weight = torch.nn.Parameter(torch.ones(8))

    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda _ctx: True)
    accel = SimpleNamespace(
        name="cuda",
        is_accel_tensor=lambda t: t.device.type == "cpu",
        tensor_mem_type=lambda _t: p2p_pb2.TENSOR_MEMORY_TYPE_VRAM,
    )
    adapter = MagicMock()
    adapter.discovers_host_parameters.return_value = False
    adapter.ignored_undiscovered_parameters.return_value = frozenset({"image_start"})
    adapter.discover_tensors.return_value = {"active_weight": root.active_weight}
    fake_mgr = MagicMock()
    fake_mgr.tensor_descriptors = []

    ctx = LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        identity=p2p_pb2.SourceIdentity(model_name="test/vlm"),
        worker_id="w0",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        publication_namespace="",
        port_offset=0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=None,
        vmm_arena=None,
        adapter=adapter,
        accelerator_backend=accel,  # type: ignore[arg-type]
        mx_client=MagicMock(),
    )
    with patch.object(base, "_init_nixl_manager", return_value=fake_mgr):
        base.register_tensors(LoadResult(value=root, model=root), ctx)
    assert ctx.nixl_manager is fake_mgr

    # Genuine registration failure on a donor holding donor_lease must stop it.
    bad_root = torch.nn.Module()
    bad_root.unmaterialized = torch.nn.Parameter(torch.empty(4, device="meta"))
    ctx_fail = LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        identity=p2p_pb2.SourceIdentity(model_name="test/vlm"),
        worker_id="w0",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        publication_namespace="",
        port_offset=0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=None,
        vmm_arena=None,
        adapter=MagicMock(
            discovers_host_parameters=MagicMock(return_value=False),
            ignored_undiscovered_parameters=MagicMock(return_value=frozenset()),
        ),
        accelerator_backend=accel,  # type: ignore[arg-type]
        mx_client=MagicMock(),
        donor_lease=MagicMock(),
    )
    base.register_tensors(LoadResult(value=bad_root, model=bad_root), ctx_fail)
    assert ctx_fail.nixl_manager is None
    ctx_fail.donor_lease.stop.assert_called_once()
