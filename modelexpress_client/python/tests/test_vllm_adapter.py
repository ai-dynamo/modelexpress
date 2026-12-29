# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the vLLM engine adapter."""

import contextlib
import datetime
import importlib
import json
import multiprocessing
import os
import re
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase

from modelexpress.engines.vllm.adapter import (
    VllmAdapter,
    _SAFETENSORS_INDEX_NAME,
    _converge_streamer_files,
    _get_vllm_device_id,
    _get_vllm_worker_rank,
    _read_safetensors_index,
    _select_remote_weight_files,
    build_vllm_load_context,
)
from modelexpress.engines.vllm.host_quantization import refresh_host_quantization_state
from modelexpress.load_strategy.context import LoadResult


def _vllm_config(*, rank: int, tp_size: int, pp_size: int):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            rank=rank,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
        )
    )


@pytest.fixture(autouse=True)
def _stub_accelerator_backend_selection(monkeypatch, mock_accelerator_backend_cls):
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.accelerator_backend_for",
        lambda device: mock_accelerator_backend_cls(),
    )


@pytest.mark.parametrize("layout", ["bf16", "bf16_bias", "prefused", "non_dsa", "bf16_scale"])
def test_apply_weight_iter_leaves_non_fp8_indexer_weights_untouched(layout):
    """Ordinary indexer layouts retain their original tensors without replay."""
    prefix = "model.layers.0.self_attn.indexer"
    weights = [(f"{prefix}.wk.weight", torch.ones(2, dtype=torch.bfloat16))]
    if layout == "bf16_bias":
        weights.append((f"{prefix}.wk.bias", torch.ones(2, dtype=torch.bfloat16)))
    elif layout == "prefused":
        weights = [(f"{prefix}.wk_weights_proj", torch.ones(2, dtype=torch.bfloat16))]
    elif layout == "non_dsa":
        weights = [("model.layers.0.self_attn.q_proj.weight", torch.ones(2))]
    elif layout == "bf16_scale":
        weights.append((f"{prefix}.wk.weight_scale_inv", torch.ones(1)))
    loads = []
    model = SimpleNamespace(load_weights=lambda items: loads.append(list(items)))
    result = LoadResult(value=model, model=model)
    adapter = object.__new__(VllmAdapter)

    assert adapter.apply_weight_iter(result, iter(weights)) is result

    assert len(loads) == 1
    assert [name for name, _ in loads[0]] == [name for name, _ in weights]
    assert loads[0][0][1] is weights[0][1]
    if layout == "bf16_bias":
        assert loads[0][1][1] is weights[1][1]


@pytest.mark.parametrize("scale_name", ["weight_scale", "weight_scale_inv"])
@pytest.mark.parametrize("scale_first", [False, True])
def test_apply_weight_iter_replays_owned_fp8_indexer_pair(scale_name, scale_first):
    """Replay owns both tensors even when the stream reuses its read buffers."""
    prefix = "model.layers.0.self_attn.indexer"
    weight = torch.ones(2).to(torch.float8_e4m3fn)
    scale = torch.full((1,), 2.0)
    weights = [(f"{prefix}.wk.weight", weight), (f"{prefix}.wk.{scale_name}", scale)]
    if scale_first:
        weights.reverse()
    weights.insert(1, ("lm_head.weight", torch.ones(2)))
    bf16_name = "model.layers.1.self_attn.indexer.wk.weight"
    bf16_weight = torch.ones(2, dtype=torch.bfloat16)
    loads = []
    pending = {prefix: object()}

    def stream():
        """Reuse each source buffer immediately after the consumer advances."""
        for name, tensor in weights:
            yield name, tensor
            tensor.zero_()
        yield bf16_name, bf16_weight

    class WrappedIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model._pending_indexer_wk_fp8 = pending

        def load_weights(self, items):
            """The inner buffer must be clean before the first load and replay."""
            assert not pending
            loads.append(list(items))
            if len(loads) == 1:
                pending[prefix] = object()

    model = WrappedIndexer()
    result = LoadResult(value=model, model=model)
    adapter = object.__new__(VllmAdapter)

    assert adapter.apply_weight_iter(result, stream()) is result

    assert len(loads) == 2
    replay = dict(loads[1])
    assert set(replay) == {name for name, _ in weights if name != "lm_head.weight"}
    torch.testing.assert_close(replay[f"{prefix}.wk.weight"].float(), torch.ones(2))
    torch.testing.assert_close(replay[f"{prefix}.wk.{scale_name}"], torch.full((1,), 2.0))
    assert loads[0][-1][1] is bf16_weight
    for name, original in weights:
        if name == "lm_head.weight":
            continue
        assert replay[name] is not original
        assert replay[name] is dict(loads[0])[name]


def test_apply_weight_iter_rejects_fp8_indexer_weight_without_scale():
    """An incomplete pair fails before a second loader call."""
    name = "model.layers.0.self_attn.indexer.wk.weight"
    weight = torch.ones(2).to(torch.float8_e4m3fn)
    loads = []
    model = SimpleNamespace(load_weights=lambda items: loads.append(list(items)))
    adapter = object.__new__(VllmAdapter)

    with pytest.raises(RuntimeError, match="stream lacks an FP8 indexer wk weight or scale"):
        adapter.apply_weight_iter(LoadResult(value=model, model=model), iter([(name, weight)]))

    assert len(loads) == 1


def test_worker_rank_uses_torch_distributed_global_rank():
    config = _vllm_config(rank=2, tp_size=4, pp_size=2)
    device = torch.device("cuda", 0)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=6,
    ):
        assert _get_vllm_worker_rank(config, device) == 6


def test_worker_rank_distinguishes_dp_replicas():
    config = _vllm_config(rank=0, tp_size=4, pp_size=2)
    device = torch.device("cuda", 0)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=5,
    ):
        dp0_rank = _get_vllm_worker_rank(config, device)

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=13,
    ):
        dp1_rank = _get_vllm_worker_rank(config, device)

    assert dp0_rank == 5
    assert dp1_rank == 13


def test_worker_rank_falls_back_to_parallel_config_rank_pre_init():
    # Pre-init / bare-cuda path: torch.distributed not initialised AND device
    # has no index. Falls back to parallel_config.rank so workers in the same
    # DP still get distinct keys.
    config = _vllm_config(rank=3, tp_size=4, pp_size=2)
    bare_device = torch.device("cuda")

    with patch("torch.distributed.is_initialized", return_value=False):
        assert _get_vllm_worker_rank(config, bare_device) == 3


def test_vllm_device_id_uses_current_platform_device(monkeypatch):
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            current_device=lambda: 2,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)

    assert _get_vllm_device_id(torch.device("cuda")) == 2


def test_vllm_is_cuda_alike_uses_current_platform(
    monkeypatch,
    mock_accelerator_backend_cls,
):
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            is_cuda_alike=lambda: True,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.accelerator_backend_for",
        lambda device: mock_accelerator_backend_cls(),
    )
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())

    assert adapter.is_cuda_alike() is True


def test_vllm_all_gathers_state_on_cpu_group(monkeypatch):
    """Use vLLM's CPU group for state collectives."""
    cpu_group = object()
    broadcasts = []

    def broadcast(state, *, src):
        """Record a broadcast and return the simulated rank-zero value."""
        broadcasts.append((state, src))
        return "rank-zero"

    world_group = SimpleNamespace(
        world_size=2,
        cpu_group=cpu_group,
        local_rank=0,
        broadcast_object=broadcast,
    )
    distributed = ModuleType("vllm.distributed")
    distributed.get_world_group = lambda: world_group
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def all_gather(states, state, *, group):
        """Populate the gather destination with local and peer state."""
        assert group is cpu_group
        states[:] = [state, ("peer",)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather)
    adapter = object.__new__(VllmAdapter)

    assert adapter.all_gather_state(("local",)) == (
        ("local",),
        ("peer",),
    )
    assert adapter.broadcast_state("local") == "rank-zero"
    assert broadcasts == [("local", 0)]


def test_vllm_adapter_discovery_uses_backend_predicate(
    monkeypatch,
    mock_accelerator_backend_cls,
):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.accelerator_backend_for",
        lambda device: backend,
    )
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(4, 3))

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert list(tensors) == ["weight"]


@pytest.mark.parametrize("model_name", [None, "", "mx_model_abc"])
def test_identity_name_is_resolved_once_without_changing_loader_config(
    monkeypatch, model_name
):
    """Freeze the MX name while native loading retains the original config."""
    monkeypatch.setenv("MODEL_NAME", "unrelated-launch-script-variable")
    if model_name is None:
        monkeypatch.delenv("MX_MODEL_NAME_OVERRIDE", raising=False)
    else:
        monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", model_name)
    model_path = "/root/.cache/vllm/assets/model_streamer/0088a9aa"
    model_config = _model_config()
    model_config.model = model_path
    vllm_config = _context_config(load_device="cpu")
    vllm_config.model_config = model_config
    adapter = VllmAdapter(vllm_config, model_config)
    identity = adapter.build_identity()

    monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", "changed-after-initialization")
    assert adapter.build_identity() == identity
    assert identity.model_name == (model_name or model_path)

    model = nn.Linear(2, 2)
    loader = MagicMock()
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.default_loader"],
        "DefaultModelLoader",
        loader,
    )
    adapter.load_via_native(LoadResult(value=model, model=model))

    loader.return_value.load_weights.assert_called_once_with(model, model_config)
    assert adapter.model_config is vllm_config.model_config is model_config
    assert model_config.model == model_path


def test_build_vllm_load_context_uses_current_platform_for_bare_cuda(monkeypatch):
    """Resolve a bare CUDA device through vLLM's current platform."""
    _stub_vllm_current_device(monkeypatch, current_device=2)
    _stub_metadata_client(monkeypatch)
    _stub_vllm_world_group(monkeypatch, local_rank=2)
    vllm_config = _context_config(load_device=None)

    ctx = build_vllm_load_context(vllm_config, _model_config())

    assert ctx.target_device == torch.device("cuda")
    assert ctx.target_device.index is None
    assert ctx.device_id == 2
    assert ctx.local_rank == 2
    assert ctx.checkpoint_identity == ctx.identity
    assert ctx.checkpoint_identity is not ctx.identity
    ctx.identity.revision = "loaded-version"
    assert ctx.checkpoint_identity.revision != ctx.identity.revision


def test_build_vllm_load_context_keeps_explicit_cuda_index(monkeypatch):
    """Preserve an explicitly configured CUDA device index."""
    _stub_vllm_current_device(monkeypatch, current_device=2)
    _stub_metadata_client(monkeypatch)
    _stub_vllm_world_group(monkeypatch, local_rank=3)
    vllm_config = _context_config(load_device="cuda:3")

    ctx = build_vllm_load_context(vllm_config, _model_config())

    assert ctx.target_device == torch.device("cuda:3")
    assert ctx.target_device.index == 3
    assert ctx.device_id == ctx.target_device.index
    assert ctx.local_rank == 3


def test_build_vllm_load_context_uses_node_rank_as_node_rank(monkeypatch):
    """Populate node rank from vLLM's parallel configuration."""
    _stub_metadata_client(monkeypatch)
    _stub_vllm_world_group(monkeypatch, local_rank=0)
    vllm_config = _context_config(load_device="cuda:0")
    vllm_config.parallel_config.node_rank = 1

    ctx = build_vllm_load_context(vllm_config, _model_config())

    assert ctx.node_rank == 1


def _build_ray_load_context(
    monkeypatch,
    *,
    global_rank: int,
    local_rank: int,
    device_count: int = 4,
    backend: object = "ray",
    **parallel_overrides,
):
    _stub_metadata_client(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(device_count=lambda: device_count)),
    )
    _stub_vllm_world_group(monkeypatch, local_rank=local_rank)
    vllm_config = _context_config(load_device=f"cuda:{local_rank}")
    pc = vllm_config.parallel_config
    pc.distributed_executor_backend = backend
    pc.node_rank = 0
    pc.master_addr = "127.0.0.1"
    pc.data_parallel_master_ip = "127.0.0.1"
    for key, value in parallel_overrides.items():
        setattr(pc, key, value)
    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.get_rank", return_value=global_rank
    ):
        return build_vllm_load_context(vllm_config, _model_config())


@pytest.mark.parametrize(
    ("global_rank", "local_rank", "expected_node_rank", "expected_head_addr"),
    [
        (0, 0, 0, "127.0.0.1"),
        (3, 3, 0, "127.0.0.1"),
        (4, 0, 1, None),
        (7, 3, 1, None),
        (8, 0, 2, None),
        (15, 3, 3, None),
    ],
)
def test_build_vllm_load_context_ray_multinode_derives_node_rank_and_head_addr(
    monkeypatch,
    global_rank,
    local_rank,
    expected_node_rank,
    expected_head_addr,
):
    """Multi-node Ray derives node_rank from rank placement and drops loopback master_addr on non-head nodes."""
    from modelexpress.engines.vllm.artifacts import _vllm_health_url

    monkeypatch.setenv("LWS_LEADER_ADDRESS", "leader-pod.svc.ns")
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    ctx = _build_ray_load_context(
        monkeypatch,
        global_rank=global_rank,
        local_rank=local_rank,
        tensor_parallel_size=8,
        pipeline_parallel_size=2,
        world_size=16,
    )

    assert ctx.node_rank == expected_node_rank
    assert ctx.head_addr == expected_head_addr
    expected_url = (
        "http://127.0.0.1:8000/health"
        if expected_node_rank == 0
        else "http://leader-pod.svc.ns:8000/health"
    )
    assert _vllm_health_url(ctx) == expected_url


@pytest.mark.parametrize(
    ("world_size", "dp_rank", "global_rank", "local_rank", "expected_node_rank", "expected_head_addr"),
    [
        pytest.param(8, 0, 0, 0, 0, "127.0.0.1", id="dp0-node0-rank0"),
        pytest.param(8, 0, 5, 1, 1, "10.0.0.10", id="dp0-node1-cross-node-tp"),
        pytest.param(8, 1, 8, 0, 2, "10.0.0.10", id="dp1-node2-rank0"),
        pytest.param(8, 1, 15, 3, 3, "10.0.0.10", id="dp1-node3-cross-node-tp"),
        pytest.param(4, 0, 2, 2, 0, "127.0.0.1", id="elastic-ep-dp0-node0"),
        pytest.param(4, 1, 0, 0, 1, "10.0.0.10", id="elastic-ep-dp1-node1-rank0"),
        pytest.param(4, 1, 3, 3, 1, "10.0.0.10", id="elastic-ep-dp1-node1-rank3"),
    ],
)
def test_build_vllm_load_context_ray_dp_multinode_uses_flat_rank_and_dp_master_ip(
    monkeypatch,
    world_size,
    dp_rank,
    global_rank,
    local_rank,
    expected_node_rank,
    expected_head_addr,
):
    """Multi-node Ray with DP (global-offset or per-DP ranks) gives each (dp_rank, node) slice a unique node_rank."""
    from modelexpress.engines.vllm.artifacts import _vllm_health_url

    monkeypatch.delenv("LWS_LEADER_ADDRESS", raising=False)
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    ctx = _build_ray_load_context(
        monkeypatch,
        global_rank=global_rank,
        local_rank=local_rank,
        data_parallel_size=2,
        data_parallel_rank=dp_rank,
        data_parallel_master_ip="10.0.0.10",
        tensor_parallel_size=world_size,
        pipeline_parallel_size=1,
        world_size=world_size,
    )

    assert ctx.node_rank == expected_node_rank
    assert ctx.head_addr == expected_head_addr
    expected_url = (
        "http://127.0.0.1:8000/health"
        if expected_node_rank == 0
        else "http://10.0.0.10:8000/health"
    )
    assert _vllm_health_url(ctx) == expected_url


@pytest.mark.parametrize(
    ("dp_size", "dp_rank", "world_size", "global_rank", "local_rank"),
    [
        pytest.param(1, 0, 4, 2, 2, id="single-node-tp4"),
        pytest.param(2, 1, 2, 1, 1, id="single-node-dp2-tp2-per-dp-rank"),
        pytest.param(2, 1, 2, 3, 1, id="single-node-dp2-tp2-global-rank"),
    ],
)
def test_build_vllm_load_context_single_node_ray_keeps_loopback_head_addr(
    monkeypatch,
    dp_size,
    dp_rank,
    world_size,
    global_rank,
    local_rank,
):
    """Single-node Ray (including multi-DP on one node) keeps node_rank=0 and loopback head_addr."""
    from modelexpress.engines.vllm.artifacts import _vllm_health_url

    monkeypatch.setenv("LWS_LEADER_ADDRESS", "other-pod.svc.ns")
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    ctx = _build_ray_load_context(
        monkeypatch,
        global_rank=global_rank,
        local_rank=local_rank,
        data_parallel_size=dp_size,
        data_parallel_rank=dp_rank,
        world_size=world_size,
    )

    assert ctx.node_rank == 0
    assert ctx.head_addr == "127.0.0.1"
    assert _vllm_health_url(ctx) == "http://127.0.0.1:8000/health"


def test_build_vllm_load_context_ray_preserves_explicit_master_addr(monkeypatch):
    """An explicit non-loopback master_addr takes precedence over data_parallel_master_ip."""

    class _CustomRayExecutor:
        uses_ray = True

    ctx = _build_ray_load_context(
        monkeypatch,
        global_rank=4,
        local_rank=0,
        backend=_CustomRayExecutor,
        master_addr="head.internal",
        data_parallel_master_ip="10.0.0.10",
        world_size=8,
    )

    assert ctx.node_rank == 1
    assert ctx.head_addr == "head.internal"


def test_before_rdma_receive_runs_layout_finalizers(monkeypatch):
    events = []

    def process_weights_after_loading(model, model_config, target_device):
        events.append(("process", target_device))

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = _TopLevelModel(events)

    result = adapter.before_rdma_receive(LoadResult(value=model, model=model))

    assert result.model is model
    assert events == [
        ("finalize", "model", "finalize_mega_moe_weights"),
        ("finalize", "model", "finalize_mega_attn_weights"),
        ("process", torch.device("cpu")),
    ]


def test_before_rdma_receive_permutes_mega_attn_before_quant_processing(monkeypatch):
    """Mirrors vLLM: the model-level hook re-runs mega attn after quant processing."""

    def process_weights_after_loading(model, model_config, target_device):
        model.model.attn.quant_processed = True
        model.process_weights_after_loading()

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = _MegaAttnTopLevelModel()

    adapter.before_rdma_receive(LoadResult(value=model, model=model))

    assert model.model.attn.permutes == 1
    assert model.model.attn._fused_layouts_ready


def test_after_rdma_receive_runs_derived_weight_finalizers(monkeypatch):
    events = []
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = _TopLevelModel(events)

    result = adapter.after_rdma_receive(LoadResult(value=model, model=model))

    assert result.model is model
    assert events == [
        ("finalize", "model", "finalize_mhc_broadcast_weights"),
    ]


def test_after_rdma_receive_releases_idle_cache_after_finalization(monkeypatch):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = nn.Linear(4, 4)
    model.register_buffer("scale", torch.ones(4))
    result = LoadResult(value=model, model=model)
    original = {
        name: (tensor, tensor.data_ptr(), tensor.detach().clone())
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
    }
    events = []

    def finalize(value, names, capture_tensors=True):
        events.append("finalize")
        return value

    def refresh(value):
        events.append("refresh")
        return value

    monkeypatch.setattr(adapter, "_finalize_model_specific_weights", finalize)
    monkeypatch.setattr(adapter, "_refresh_host_quantization_state", refresh)
    monkeypatch.setattr(adapter.accelerator_backend, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(adapter.accelerator_backend, "empty_cache", lambda: events.append("empty_cache"))
    assert adapter.after_rdma_receive(result) is result
    assert events == ["finalize", "refresh", "synchronize", "empty_cache"]
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        previous, pointer, value = original[name]
        assert tensor is previous
        assert tensor.data_ptr() == pointer
        torch.testing.assert_close(tensor, value)


def test_before_rdma_receive_leaves_allocator_cache_untouched(monkeypatch):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    monkeypatch.setattr(adapter, "_finalize_model_specific_weights", lambda value, names: value)
    monkeypatch.setattr(adapter, "_process_weights_after_loading", lambda value: value)
    empty_cache = MagicMock()
    monkeypatch.setattr(adapter.accelerator_backend, "empty_cache", empty_cache)
    model = nn.Linear(1, 1)
    adapter.before_rdma_receive(LoadResult(value=model, model=model))
    empty_cache.assert_not_called()


def test_after_rdma_receive_does_not_release_cache_after_failed_finalization(monkeypatch):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    monkeypatch.setattr(
        adapter,
        "_finalize_model_specific_weights",
        lambda value, names, capture_tensors=True: value,
    )
    monkeypatch.setattr(adapter, "_refresh_host_quantization_state", MagicMock(side_effect=RuntimeError("refresh failed")))
    empty_cache = MagicMock()
    monkeypatch.setattr(adapter.accelerator_backend, "empty_cache", empty_cache)
    with pytest.raises(RuntimeError, match="refresh failed"):
        model = nn.Linear(1, 1)
        adapter.after_rdma_receive(LoadResult(value=model, model=model))
    empty_cache.assert_not_called()


def test_after_rdma_receive_refreshes_host_attention_scale_mirrors(
    mock_accelerator_backend_cls,
):
    """RDMA accelerator scales replace every stale host mirror in place."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    pointers = {
        name: tensor.data_ptr()
        for name, tensor in model.attn.named_buffers(recurse=False)
    }

    result = adapter.after_rdma_receive(LoadResult(value=model, model=model))

    assert result.model is model
    assert model.attn._q_scale_float == pytest.approx(0.25)
    # Match compressed-tensors' host conversion for per-head scales.
    assert model.attn._k_scale_float == pytest.approx(0.5)
    assert model.attn._v_scale_float == pytest.approx(0.75)
    # vLLM does not derive a host mirror from _prob_scale.
    assert model.attn._prob_scale_float == pytest.approx(1.0)
    assert model.attn._k_scale_cpu.item() == pytest.approx(0.5)
    assert model.attn._v_scale_cpu.item() == pytest.approx(0.75)
    assert model.attn.impl.bmm1_scale is None
    assert model.attn.impl.bmm2_scale is None
    assert model.attn.impl.o_sf_scale is None
    assert {
        name: tensor.data_ptr()
        for name, tensor in model.attn.named_buffers(recurse=False)
    } == pointers



@pytest.mark.parametrize("cache_dtype", ["fp8", "bfloat16"])
@pytest.mark.parametrize("allow_warm", [False, True])
def test_refreshes_minimax_m3_scales_without_output_quantization(
    mock_accelerator_backend_cls, cache_dtype, allow_warm,
):
    """The sparse Q/K/V contract does not require an output-quantization field."""
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    model.attn.kv_cache_dtype = cache_dtype
    model.attn.impl = SimpleNamespace()
    del model.attn._o_scale_float
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(enforce_eager=True),
    )

    refresh_host_quantization_state(
        model, config,
        mock_accelerator_backend_cls(torch_device_type="cpu"),
        allow_warm=allow_warm,
    )

    assert model.attn._q_scale_float == pytest.approx(0.25)
    assert model.attn._k_scale_float == model.attn._k_scale_cpu.item() == 0.5
    assert model.attn._v_scale_float == model.attn._v_scale_cpu.item() == 0.75
    assert not hasattr(model.attn, "_o_scale_float")


@pytest.mark.parametrize("allow_warm", [False, True])
@pytest.mark.parametrize("q_scale,kv_scale", [(1.0, 1.0), (0.25, 0.5)])
def test_refreshes_deepseek_flashinfer_scales_from_received_tensors(
    mock_accelerator_backend_cls, allow_warm, q_scale, kv_scale,
):
    """V4/V4.1 BMM scalars are initialized eagerly and use custom names."""
    model = nn.Module()
    model.attn = _DeepseekFlashInferScales(q_scale, kv_scale)
    buffers = dict(model.attn.named_buffers())
    pointers = {name: tensor.data_ptr() for name, tensor in buffers.items()}
    values = {name: tensor.clone() for name, tensor in buffers.items()}
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        model_config=SimpleNamespace(enforce_eager=True),
    )

    refresh_host_quantization_state(
        model, config,
        mock_accelerator_backend_cls(torch_device_type="cpu"),
        allow_warm=allow_warm,
    )

    assert model.attn._flashinfer_fp8_bmm1_scale == pytest.approx(
        model.attn.scale * q_scale * kv_scale
    )
    assert model.attn._flashinfer_fp8_bmm2_scale == pytest.approx(kv_scale)
    for name, tensor in model.attn.named_buffers():
        assert tensor.data_ptr() == pointers[name]
        assert torch.equal(tensor, values[name])


@pytest.mark.parametrize("invalid_scale", [
    torch.tensor(0.0), torch.tensor(float("nan")), torch.ones(2),
])
def test_deepseek_flashinfer_rejects_invalid_received_scale(
    mock_accelerator_backend_cls, invalid_scale,
):
    model = nn.Module()
    model.attn = _DeepseekFlashInferScales(1.0, 1.0)
    model.attn._flashinfer_fp8_kv_scale = invalid_scale
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))

    with pytest.raises(RuntimeError, match="Invalid vLLM accelerator attention scale"):
        refresh_host_quantization_state(
            model, config,
            mock_accelerator_backend_cls(torch_device_type="cpu"),
        )
    assert model.attn._flashinfer_fp8_bmm1_scale == 99.0
    assert model.attn._flashinfer_fp8_bmm2_scale == 99.0


def test_deepseek_flashinfer_rejects_missing_host_contract(
    mock_accelerator_backend_cls,
):
    model = nn.Module()
    model.attn = _DeepseekFlashInferScales(1.0, 1.0)
    del model.attn._flashinfer_fp8_bmm2_scale
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))

    with pytest.raises(RuntimeError, match="Incomplete.*_flashinfer_fp8_bmm2_scale"):
        refresh_host_quantization_state(
            model, config,
            mock_accelerator_backend_cls(torch_device_type="cpu"),
        )


@pytest.mark.parametrize("namespace,cache_dtype", [
    ("vllm.models.deepseek_v4.attention", "fp8_ds_mla"),
    ("vllm.models.deepseek_v41.attention", "fp8_ds_mla"),
    ("vllm.models.deepseek_v41.attention", "nvfp4_ds_mla"),
])
def test_deepseek_packed_cache_needs_no_standard_host_scales(
    mock_accelerator_backend_cls, namespace, cache_dtype,
):
    """Packed DeepSeek records carry their scales inside the cache format."""
    base = type("DeepseekV4Attention", (nn.Module,), {"__module__": namespace})
    backend_class = type("DeepseekV4FlashMLAAttention", (base,), {})
    model = nn.Module()
    model.attn = backend_class()
    model.attn.kv_cache_dtype = cache_dtype
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))

    refresh_host_quantization_state(
        model, config,
        mock_accelerator_backend_cls(torch_device_type="cpu"),
    )

    assert not hasattr(model.attn, "_q_scale_float")


@pytest.mark.parametrize("recognized_type", [False, True])
def test_no_host_scale_bypass_for_unknown_or_incomplete_attention(
    mock_accelerator_backend_cls, recognized_type,
):
    model = nn.Module()
    if recognized_type:
        layer_type = type("DeepseekV4Attention", (nn.Module,), {
            "__module__": "vllm.models.deepseek_v4.attention",
        })
        model.attn = layer_type()
        # Plain FP8 needs the custom FlashInfer fields; only packed KV is exempt.
        model.attn.kv_cache_dtype = "fp8"
    else:
        model.attn = nn.Module()
        model.attn.kv_cache_dtype = "fp8_ds_mla"
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))

    with pytest.raises(RuntimeError, match="no attention module was refreshed"):
        refresh_host_quantization_state(
            model, config,
            mock_accelerator_backend_cls(torch_device_type="cpu"),
        )


@pytest.mark.parametrize("known_kind", ["standard", "deepseek_flashinfer", "packed"])
@pytest.mark.parametrize("unknown_first", [False, True])
@pytest.mark.parametrize("allow_warm", [False, True])
def test_known_attention_does_not_mask_unknown_fp8_owner(
    mock_accelerator_backend_cls, known_kind, unknown_first, allow_warm,
):
    """Every FP8 owner needs a scale contract, regardless of other layers."""
    if known_kind == "standard":
        known = _AttentionWithStaleHostScales()
    elif known_kind == "deepseek_flashinfer":
        known = _DeepseekFlashInferScales(0.25, 0.5)
    else:
        layer_type = type("DeepseekV4Attention", (nn.Module,), {
            "__module__": "vllm.models.deepseek_v4.attention",
        })
        known = layer_type()
        known.kv_cache_dtype = "fp8_ds_mla"
    unknown = _AttentionWithoutHostScales()
    unknown.kv_cache_dtype = "fp8"
    layers = [("known", known), ("unknown", unknown)]
    model = nn.Module()
    for name, layer in reversed(layers) if unknown_first else layers:
        model.add_module(name, layer)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        model_config=SimpleNamespace(enforce_eager=True),
    )

    with pytest.raises(RuntimeError, match="Unrecognized FP8.*unknown"):
        refresh_host_quantization_state(
            model, config,
            mock_accelerator_backend_cls(torch_device_type="cpu"),
            allow_warm=allow_warm,
        )


@pytest.mark.parametrize("extra_kind", ["container", "state_space", "bf16_attention"])
def test_host_scale_guard_ignores_non_fp8_attention_owners(
    mock_accelerator_backend_cls, extra_kind,
):
    """A global FP8 setting does not make every module an FP8 attention owner."""
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    if extra_kind == "container":
        model.extra = nn.Module()
        model.extra.attn = _DeepseekFlashInferScales(0.25, 0.5)
    elif extra_kind == "state_space":
        layer_type = type("StateSpaceLayer", (nn.Module, MambaBase), {
            "get_state_shape": lambda self: (),
            "get_state_dtype": lambda self: (),
            "mamba_type": None,
        })
        model.extra = layer_type()
    else:
        model.extra = _AttentionWithoutHostScales()
    model.extra.kv_cache_dtype = "bfloat16" if extra_kind == "bf16_attention" else "fp8"
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))

    refresh_host_quantization_state(
        model, config,
        mock_accelerator_backend_cls(torch_device_type="cpu"),
    )

    assert model.attn._k_scale_float == pytest.approx(0.5)


def test_after_rdma_receive_refreshes_scales_after_model_finalizer(
    mock_accelerator_backend_cls,
):
    """The mirror refresh observes scale changes made by the finalizer."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = _AttentionScaleFinalizerModel()

    adapter.after_rdma_receive(LoadResult(value=model, model=model))

    assert model.finalized is True
    assert model.attn._q_scale.item() == pytest.approx(0.625)
    assert model.attn._q_scale_float == pytest.approx(0.625)


def test_after_rdma_receive_fails_when_fp8_scales_are_unrecognized(
    mock_accelerator_backend_cls,
):
    """An FP8 target cannot silently complete without refreshing any scales."""
    config = _context_config(load_device="cpu")
    config.cache_config.cache_dtype = "fp8"
    adapter = VllmAdapter(config, _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()

    with pytest.raises(RuntimeError, match="no attention module was refreshed"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


def test_after_rdma_receive_fails_on_incomplete_scale_contract(
    mock_accelerator_backend_cls,
):
    """A partial private q/k/v scale contract fails closed."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    del model.attn._v_scale_float

    with pytest.raises(RuntimeError, match="Incomplete.*_v_scale_float"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


def test_after_rdma_receive_rejects_invalid_python_host_scalar(
    mock_accelerator_backend_cls,
):
    """A renamed or type-changed Python scale fails the private contract."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    model.attn._q_scale_float = torch.tensor(1.0)

    with pytest.raises(RuntimeError, match="_q_scale_float must be a float"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


def test_after_rdma_receive_rejects_invalid_cpu_scale(
    mock_accelerator_backend_cls,
):
    """Host tensor mirrors must preserve vLLM's singleton CPU contract."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    model.attn._k_scale_cpu = torch.ones(2)

    with pytest.raises(RuntimeError, match="_k_scale_cpu must be"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


def test_after_rdma_receive_allows_missing_backend_specific_cpu_scales(
    mock_accelerator_backend_cls,
):
    """Backends without CPU scale mirrors still refresh Python host state."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    del model.attn._k_scale_cpu
    del model.attn._v_scale_cpu

    adapter.after_rdma_receive(LoadResult(value=model, model=model))

    assert model.attn._q_scale_float == pytest.approx(0.25)
    assert model.attn._k_scale_float == pytest.approx(0.5)
    assert model.attn._v_scale_float == pytest.approx(0.75)


def test_after_rdma_receive_allows_mla_flashinfer_cache_contract(
    mock_accelerator_backend_cls,
):
    """FlashInfer MLA legitimately has bmm caches without an output cache."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    del model.attn.impl.o_sf_scale

    adapter.after_rdma_receive(LoadResult(value=model, model=model))

    assert model.attn._q_scale_float == pytest.approx(0.25)
    assert model.attn._k_scale_float == pytest.approx(0.5)
    assert model.attn._v_scale_float == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("scale_name", "invalid_value"),
    (
        ("_q_scale", torch.tensor([])),
        ("_k_scale", torch.tensor([float("nan")])),
        ("_v_scale", torch.tensor(0.0)),
    ),
)
def test_after_rdma_receive_rejects_invalid_accelerator_scales(
    mock_accelerator_backend_cls,
    scale_name,
    invalid_value,
):
    """Accelerator scales must be nonempty, finite, and positive."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    setattr(model.attn, scale_name, invalid_value)

    with pytest.raises(RuntimeError, match="Invalid vLLM accelerator attention scale"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


@pytest.mark.parametrize(
    ("owner_name", "cache_name"),
    (
        ("module", "_o_scale_float"),
        ("impl", "bmm1_scale"),
        ("impl", "bmm2_scale"),
        ("impl", "o_sf_scale"),
    ),
)
def test_after_rdma_receive_rejects_prewarmed_attention_scale_cache(
    mock_accelerator_backend_cls,
    owner_name,
    cache_name,
):
    """The compatibility shim only supports vLLM's cold-load lifecycle."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(
        torch_device_type="cpu"
    )
    model = nn.Module()
    model.attn = _AttentionWithStaleHostScales()
    owner = model.attn if owner_name == "module" else model.attn.impl
    setattr(owner, cache_name, 99.0)

    with pytest.raises(RuntimeError, match="requires a cold-load state"):
        adapter.after_rdma_receive(LoadResult(value=model, model=model))


def test_rdma_lifecycle_discovers_prepared_tensors_and_finalizes_received_weights(
    monkeypatch,
    mock_accelerator_backend_cls,
):
    """RDMA discovers the pre-finalized layout before applying source weights."""
    events = []

    def process_weights_after_loading(model, model_config, target_device):
        events.append(("process", target_device))

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = _RdmaLifecycleTopLevelModel(events)
    result = LoadResult(value=model, model=model)

    result = adapter.before_rdma_receive(result)
    tensors = adapter.discover_tensors(result)
    events.append(("discover", sorted(tensors)))

    # Simulate RDMA applying the source tensor into the region registered above.
    tensors["model.hc_attn_fn"].fill_(7)
    events.append(("rdma_receive", 7))
    result = adapter.after_rdma_receive(result)

    assert result.model is model
    assert events == [
        ("finalize", "model", "finalize_mega_moe_weights"),
        ("process", torch.device("cpu")),
        ("discover", ["model.hc_attn_fn"]),
        ("rdma_receive", 7),
        ("finalize", "model", "finalize_mhc_broadcast_weights", 7),
    ]


def test_before_rdma_receive_defers_target_local_finalizers(
    monkeypatch,
    mock_accelerator_backend_cls,
):
    """vLLM's model hook must not build target-local tensors before the receive."""

    def process_weights_after_loading(model, model_config, target_device):
        model.process_weights_after_loading()

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = _MhcBroadcastTopLevelModel()
    result = LoadResult(value=model, model=model)

    result = adapter.before_rdma_receive(result)

    assert model.model.hc_attn_fn_broadcast is None
    assert "finalize_mhc_broadcast_weights" not in vars(model.model)
    transferred = ["model.hc_attn_fn", "model.hc_attn_scale"]
    tensors = adapter.discover_tensors(result)
    assert sorted(tensors) == transferred

    tensors["model.hc_attn_fn"].fill_(7)
    adapter.after_rdma_receive(result)

    assert model.model.hc_attn_fn_broadcast.tolist() == [14.0]
    assert sorted(adapter.discover_tensors(result)) == transferred


def test_before_rdma_receive_restores_deferred_finalizers_on_failure(monkeypatch):
    def process_weights_after_loading(model, model_config, target_device):
        model.process_weights_after_loading()
        raise RuntimeError("post-load processing failed")

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = _MhcBroadcastTopLevelModel()

    with pytest.raises(RuntimeError, match="post-load processing failed"):
        adapter.before_rdma_receive(LoadResult(value=model, model=model))

    assert model.model.hc_attn_fn_broadcast is None
    assert "finalize_mhc_broadcast_weights" not in vars(model.model)


def test_finalize_model_specific_weights_requires_explicit_names_and_model():
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())

    with pytest.raises(TypeError, match="finalizer_names"):
        adapter._finalize_model_specific_weights(LoadResult(value=object()))

    with pytest.raises(RuntimeError, match="RDMA post-load processing"):
        adapter._finalize_model_specific_weights(LoadResult(value=object()), ())


def test_after_weight_iter_load_does_not_rerun_model_specific_finalizers(monkeypatch):
    events = []

    def process_weights_after_loading(model, model_config, target_device):
        events.append(("process", target_device))

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = _TopLevelModel(events)

    result = adapter.after_weight_iter_load(LoadResult(value=model, model=model))

    assert result.model is model
    assert events == [("process", torch.device("cpu"))]


@pytest.mark.parametrize("online_quant", (True, False))
@pytest.mark.parametrize(
    "hook_name",
    ("after_native_load", "after_weight_iter_load", "before_rdma_receive"),
)
def test_load_hooks_finalize_online_quant_before_postprocessing(
    monkeypatch, hook_name, online_quant
):
    """Check that load hooks finalize layerwise loading only for online quant.

    Online-quantized checkpoint hooks release the allocator cache before
    finalization; other loads and RDMA target preparation leave it untouched.
    """
    events = []

    def process_weights_after_loading(model, model_config, target_device):
        if online_quant:
            assert not model.weight.is_meta
            torch.testing.assert_close(model.weight, torch.ones(2, 2))
        events.append(("process", model, model_config, target_device))

    _stub_vllm_process_weights_after_loading(monkeypatch, process_weights_after_loading)

    def has_online_quant(model):
        return online_quant

    def finalize(model, config):
        assert model.weight.is_meta
        model.weight = nn.Parameter(torch.ones(2, 2))
        events.append(("layerwise", model, config))

    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.base_loader"],
        "_has_online_quant",
        has_online_quant,
    )
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.reload"],
        "finalize_layerwise_processing",
        finalize,
    )

    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.gc.collect",
        lambda: events.append("gc"),
    )
    monkeypatch.setattr(
        adapter.accelerator_backend,
        "empty_cache",
        lambda: events.append("empty_cache"),
    )
    model = nn.Module()
    model.weight = nn.Parameter(torch.empty(2, 2, device="meta"))
    result = LoadResult(value=model, model=model)
    if hook_name == "before_rdma_receive":
        monkeypatch.setattr(
            adapter,
            "_finalize_model_specific_weights",
            lambda value, _names: events.append("model_specific") or value,
        )

    assert getattr(adapter, hook_name)(result) is result

    expected = ["model_specific"] if hook_name == "before_rdma_receive" else []
    if online_quant:
        if hook_name != "before_rdma_receive":
            expected.extend(("gc", "empty_cache"))
        expected.append(("layerwise", model, adapter.model_config))
    expected.append(("process", model, adapter.model_config, torch.device("cpu")))
    assert events == expected


def _stub_vllm_current_device(monkeypatch, *, current_device: int) -> None:
    fake_platforms = SimpleNamespace(
        current_platform=SimpleNamespace(
            current_device=lambda: current_device,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)


def _stub_vllm_process_weights_after_loading(monkeypatch, process_fn) -> None:
    """Install isolated vLLM loader stubs with a custom post-processing hook."""
    packages = [
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
    ]
    for name in packages:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    utils = ModuleType("vllm.model_executor.model_loader.utils")
    utils.process_weights_after_loading = process_fn
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    base_loader = ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader._has_online_quant = lambda _model: False
    monkeypatch.setitem(sys.modules, base_loader.__name__, base_loader)

    reload_module = ModuleType("vllm.model_executor.model_loader.reload")
    reload_module.finalize_layerwise_processing = lambda *_args: None
    monkeypatch.setitem(sys.modules, reload_module.__name__, reload_module)


def _stub_vllm_world_group(monkeypatch, *, local_rank: int) -> None:
    """Stub vLLM's world group on the loaded module, real or mocked."""
    distributed = importlib.import_module("vllm.distributed")
    monkeypatch.setattr(
        distributed,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=local_rank),
    )


def _stub_metadata_client(monkeypatch) -> None:
    monkeypatch.setattr(
        "modelexpress.engines.vllm.adapter.create_metadata_client",
        lambda worker_rank: object(),
    )


def _context_config(*, load_device):
    return SimpleNamespace(
        device_config=SimpleNamespace(device="cuda"),
        load_config=SimpleNamespace(device=load_device),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            rank=0,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
        ),
    )


def _model_config():
    return SimpleNamespace(
        dtype=torch.bfloat16,
        model="test-model",
        quantization=None,
        revision=None,
    )


class _TopLevelModel(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.model = _MegaMoeModel(events)
        self.standalone = _StandaloneFinalizer(events)


class _MegaMoeModel(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.layer = _MegaMoeLayer(events)

    def finalize_mega_moe_weights(self) -> None:
        self.events.append(("finalize", "model", "finalize_mega_moe_weights"))

    def finalize_mega_attn_weights(self) -> None:
        self.events.append(("finalize", "model", "finalize_mega_attn_weights"))

    def finalize_mhc_broadcast_weights(self) -> None:
        self.events.append(
            ("finalize", "model", "finalize_mhc_broadcast_weights")
        )


class _MegaAttnTopLevelModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _MegaAttnModel()

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mega_attn_weights()


class _MegaAttnModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _MegaAttnAttention()

    def finalize_mega_attn_weights(self) -> None:
        self.attn.finalize_loaded_weights()


class _MegaAttnAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._fused_layouts_ready = False
        self.quant_processed = False
        self.permutes = 0

    def finalize_loaded_weights(self) -> None:
        if self._fused_layouts_ready:
            return
        if self.quant_processed:
            raise RuntimeError("permutation ran after quant post-processing")
        self.permutes += 1
        self._fused_layouts_ready = True


class _MegaMoeLayer(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def finalize_mega_moe_weights(self) -> None:
        self.events.append(("finalize", "layer", "finalize_mega_moe_weights"))


class _RdmaLifecycleTopLevelModel(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.model = _RdmaLifecycleModel(events)


class _RdmaLifecycleModel(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.register_buffer("hc_attn_fn", torch.zeros(1))

    def finalize_mega_moe_weights(self) -> None:
        self.events.append(("finalize", "model", "finalize_mega_moe_weights"))

    def finalize_mhc_broadcast_weights(self) -> None:
        self.events.append(
            (
                "finalize",
                "model",
                "finalize_mhc_broadcast_weights",
                int(self.hc_attn_fn.item()),
            )
        )


class _MhcBroadcastTopLevelModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _MhcBroadcastModel()

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()
        self.model.hc_attn_scale = self.model.hc_attn_fn.detach().abs().amax().reshape(1)


class _MhcBroadcastModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("hc_attn_fn", torch.zeros(2))
        self.hc_attn_fn_broadcast = None

    def finalize_mhc_broadcast_weights(self) -> None:
        broadcast = self.hc_attn_fn.detach().view(-1, 2).sum(dim=1)
        if self.hc_attn_fn_broadcast is None:
            self.hc_attn_fn_broadcast = broadcast
        else:
            self.hc_attn_fn_broadcast.copy_(broadcast)


class _AttentionWithStaleHostScales(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_q_scale", torch.tensor(0.25))
        self.register_buffer("_k_scale", torch.tensor([0.1, 0.5]))
        self.register_buffer("_v_scale", torch.tensor(0.75))
        self.register_buffer("_prob_scale", torch.tensor(0.125))
        self._q_scale_float = 1.0
        self._k_scale_float = 1.0
        self._v_scale_float = 1.0
        self._prob_scale_float = 1.0
        self._k_scale_cpu = torch.tensor(1.0)
        self._v_scale_cpu = torch.tensor(1.0)
        self._o_scale_float = None
        self.kv_cache_dtype = "fp8"
        self.impl = SimpleNamespace(
            bmm1_scale=None,
            bmm2_scale=None,
            o_sf_scale=None,
        )



class _AttentionWithoutHostScales(nn.Module, AttentionLayerBase):
    def get_attn_backend(self):
        return None

    def get_kv_cache_spec(self, vllm_config):
        raise AssertionError("KV cache sizing is not initialized during model loading")


class _DeepseekFlashInferScales(torch.nn.Module):
    def __init__(self, q_scale, kv_scale):
        super().__init__()
        self.kv_cache_dtype = "fp8"
        self.scale = 0.125
        self.register_buffer("_flashinfer_fp8_q_scale", torch.tensor([q_scale]))
        self.register_buffer("_flashinfer_fp8_kv_scale", torch.tensor([kv_scale]))
        self.register_buffer(
            "_flashinfer_fp8_q_scale_inv", torch.tensor([1.0 / q_scale]),
        )
        self._flashinfer_fp8_bmm1_scale = 99.0
        self._flashinfer_fp8_bmm2_scale = 99.0


class _AttentionScaleFinalizerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.finalized = False
        self.attn = _AttentionWithStaleHostScales()

    def finalize_mhc_broadcast_weights(self) -> None:
        self.attn._q_scale.fill_(0.625)
        self.finalized = True


class _StandaloneFinalizer(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def finalize_weights(self) -> None:
        self.events.append(("finalize", "standalone", "finalize_weights"))

    def finalize_weight(self) -> None:
        self.events.append(("finalize", "standalone", "finalize_weight"))

    def post_load_weights(self) -> None:
        self.events.append(("finalize", "standalone", "post_load_weights"))

    def finalize_cache(self) -> None:
        self.events.append(("finalize", "standalone", "finalize_cache"))

    def finalize_cache_weights(self) -> None:
        self.events.append(("finalize", "standalone", "finalize_cache_weights"))

    def finalize_requires_arg_weights(self, context) -> None:
        self.events.append(
            ("finalize", "standalone", "finalize_requires_arg_weights", context)
        )


class TestModelOwnedShardSelection:
    def _write_index(self, tmp_path, weight_map):
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )

    def test_remote_uses_model_rule_and_keeps_mixed_and_unknown_files(self, tmp_path):
        self._write_index(
            tmp_path,
            {
                "main.weight": "main.safetensors",
                "draft.weight": "draft.safetensors",
                "main.bias": "mixed.safetensors",
                "draft.bias": "mixed.safetensors",
            },
        )
        files = [
            str(tmp_path / name)
            for name in (
                "main.safetensors", "draft.safetensors",
                "mixed.safetensors", "unknown.safetensors",
            )
        ]
        assert _select_remote_weight_files(
            str(tmp_path), files, lambda name: name.startswith("main.")
        ) == files[1:]

    def test_remote_missing_index_keeps_full_list(self, tmp_path):
        files = [str(tmp_path / "main.safetensors")]
        assert _select_remote_weight_files(
            str(tmp_path), files, lambda _name: True
        ) == files

    def test_remote_broken_model_rule_propagates(self, tmp_path):
        self._write_index(tmp_path, {"draft.weight": "draft.safetensors"})
        files = [str(tmp_path / "draft.safetensors")]

        def broken_rule(_name):
            raise ValueError("broken model rule")

        with pytest.raises(ValueError, match="broken model rule"):
            _select_remote_weight_files(str(tmp_path), files, broken_rule)

    def test_distributed_selection_uses_union_and_rejects_mismatched_paths(
        self, monkeypatch
    ):
        files = ["main.safetensors", "draft.safetensors"]
        peer_files = files
        peer_selected = files[1:]
        group = SimpleNamespace(world_size=2, cpu_group=object())
        distributed = ModuleType("vllm.distributed")
        distributed.get_world_group = lambda: group
        monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

        def gather(states, own, group):
            states[:] = [own, (peer_files, peer_selected)]

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        assert _converge_streamer_files(files, files[:1], True) == files
        peer_files = ["other-node/main.safetensors", "other-node/draft.safetensors"]
        assert _converge_streamer_files(files, files[:1], True) == files
        peer_files = peer_selected = None
        with pytest.raises(RuntimeError, match="failed to list or select"):
            _converge_streamer_files(files, files[:1], True)

    def test_rank_that_fails_listing_joins_the_file_gather(
        self, tmp_path, monkeypatch
    ):
        group = SimpleNamespace(world_size=2, cpu_group=object())
        distributed = ModuleType("vllm.distributed")
        distributed.get_world_group = lambda: group
        monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        gathered = []

        def gather(states, own, group):
            gathered.append(own)
            states[:] = [own, (["main.safetensors"], ["main.safetensors"])]

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        streamer_module = MagicMock()
        streamer = streamer_module.RunaiModelStreamerLoader.return_value
        streamer._prepare_weights.side_effect = OSError("listing failed")
        streamer._is_distributed = True
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.model_loader.runai_streamer_loader",
            streamer_module,
        )
        monkeypatch.setitem(
            sys.modules, "vllm.model_executor.model_loader.weight_utils", MagicMock()
        )
        monkeypatch.setitem(
            sys.modules, "vllm.transformers_utils.runai_utils", MagicMock()
        )
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: True
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(
            model_loader_extra_config={}, use_tqdm_on_load=False
        )
        adapter.model_config = SimpleNamespace(revision=None)
        adapter.vllm_config = SimpleNamespace()
        model = SimpleNamespace(is_unused_checkpoint_weight=lambda name: False)

        with pytest.raises(OSError, match="listing failed"):
            adapter.build_model_streamer_weight_iter(str(tmp_path), model=model)
        assert gathered == [(None, None)]

    def test_native_loader_falls_back_on_every_rank_when_one_cannot_list(
        self, tmp_path, monkeypatch
    ):
        """Two Gloo ranks at TP1/PCP2: rank 1 cannot list the checkpoint."""
        from modelexpress.load_strategy import _load_all_ranks

        monkeypatch.setenv("MX_MS_DISTRIBUTED", "1")
        context = multiprocessing.get_context("fork")
        results = context.Queue()

        def run_rank(rank):
            torch.distributed.init_process_group(
                "gloo",
                init_method=f"file://{tmp_path}/rendezvous",
                rank=rank,
                world_size=2,
                timeout=datetime.timedelta(seconds=20),
            )
            group = SimpleNamespace(world_size=2, cpu_group=torch.distributed.group.WORLD)
            vllm_distributed = ModuleType("vllm.distributed")
            vllm_distributed.get_world_group = lambda: group
            vllm_distributed.in_single_pp_stage = lambda: False
            sys.modules["vllm.distributed"] = vllm_distributed

            class NativeLoader:
                """Lists the checkpoint, then gathers file lists, as vLLM's does."""

                def __init__(self, load_config):
                    extra_config = load_config.model_loader_extra_config
                    self._is_distributed = extra_config.get("distributed", False)

                def _prepare_weights(self, model_uri, revision):
                    if rank == 1:
                        raise OSError("listing failed")
                    return ["model.safetensors"]

                def _get_weights_iterator(
                    self, model_uri, revision, is_unused_weight=None
                ):
                    files = self._prepare_weights(model_uri, revision)
                    selections = [None] * group.world_size
                    torch.distributed.all_gather_object(
                        selections, (files, files), group=group.cpu_group
                    )
                    return iter(())

            streamer_module = ModuleType(
                "vllm.model_executor.model_loader.runai_streamer_loader"
            )
            streamer_module.RunaiModelStreamerLoader = NativeLoader
            sys.modules[streamer_module.__name__] = streamer_module

            adapter = VllmAdapter.__new__(VllmAdapter)
            adapter.load_config = SimpleNamespace(model_loader_extra_config={})
            adapter.model_config = SimpleNamespace(revision=None)
            adapter.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1, prefill_context_parallel_size=2
                )
            )
            model = SimpleNamespace(is_unused_checkpoint_weight=lambda _name: False)
            strategy = SimpleNamespace(
                name="model_streamer",
                load=lambda result, ctx: adapter.build_model_streamer_weight_iter(
                    "s3://bucket/model", model
                ),
            )
            try:
                _load_all_ranks(
                    strategy, None, SimpleNamespace(adapter=adapter, global_rank=rank)
                )
                results.put((rank, "loaded"))
            except Exception as error:
                results.put((rank, type(error).__name__))
            finally:
                torch.distributed.destroy_process_group()

        processes = [context.Process(target=run_rank, args=(rank,)) for rank in (0, 1)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
        hung = [process for process in processes if process.is_alive()]
        for process in hung:
            process.terminate()
        assert not hung
        # Each rank raises its own failure and falls back; none is unrecoverable.
        assert dict(results.get(timeout=5) for _ in processes) == {
            0: "RuntimeError",
            1: "OSError",
        }

    def test_model_hook_selects_local_shards_before_streaming(
        self, tmp_path, monkeypatch
    ):
        files = [
            str(tmp_path / "main.safetensors"),
            str(tmp_path / "draft.safetensors"),
        ]
        streamer_module = MagicMock()
        streamer = streamer_module.RunaiModelStreamerLoader.return_value
        streamer._prepare_weights.return_value = files
        streamer._is_distributed = False
        weight_utils = MagicMock()
        weight_utils.filter_safetensors_files_by_weight_name.return_value = files[1:]
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.model_loader.runai_streamer_loader",
            streamer_module,
        )
        monkeypatch.setitem(
            sys.modules, "vllm.model_executor.model_loader.weight_utils", weight_utils
        )
        runai_utils = MagicMock()
        runai_utils.is_runai_obj_uri.return_value = False
        monkeypatch.setitem(
            sys.modules, "vllm.transformers_utils.runai_utils", runai_utils
        )
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: False
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(
            model_loader_extra_config={}, use_tqdm_on_load=False
        )
        adapter.model_config = SimpleNamespace(revision="test-revision")
        adapter.vllm_config = SimpleNamespace()
        model = SimpleNamespace(
            is_unused_checkpoint_weight=lambda name: name.startswith("main.")
        )

        adapter.build_model_streamer_weight_iter(str(tmp_path), model=model)

        weight_utils.filter_safetensors_files_by_weight_name.assert_called_once_with(
            files, model.is_unused_checkpoint_weight
        )
        weight_utils.runai_safetensors_weights_iterator.assert_called_once_with(
            files[1:], False, False
        )

    def test_missing_model_hook_uses_native_full_stream(self, tmp_path, monkeypatch):
        streamer_module = MagicMock()
        streamer = streamer_module.RunaiModelStreamerLoader.return_value
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.model_loader.runai_streamer_loader",
            streamer_module,
        )
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: False
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(model_loader_extra_config={})
        adapter.model_config = SimpleNamespace(revision=None)
        adapter.vllm_config = SimpleNamespace()

        adapter.build_model_streamer_weight_iter(str(tmp_path), model=SimpleNamespace())

        streamer._get_weights_iterator.assert_called_once_with(str(tmp_path), None)
        streamer._prepare_weights.assert_not_called()

    def test_new_runai_loader_receives_model_rule_directly(self, tmp_path, monkeypatch):
        calls = []

        class NativeLoader:
            def __init__(self, _load_config):
                pass

            def _get_weights_iterator(
                self, model_uri, revision, is_unused_weight=None
            ):
                calls.append((model_uri, revision, is_unused_weight))
                return iter(())

        streamer_module = ModuleType("vllm.model_executor.model_loader.runai_streamer_loader")
        streamer_module.RunaiModelStreamerLoader = NativeLoader
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.model_loader.runai_streamer_loader",
            streamer_module,
        )
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: False
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(model_loader_extra_config={})
        adapter.model_config = SimpleNamespace(revision="pinned")
        adapter.vllm_config = SimpleNamespace()
        rule = lambda _name: False

        adapter.build_model_streamer_weight_iter(
            str(tmp_path), model=SimpleNamespace(is_unused_checkpoint_weight=rule)
        )

        assert calls == [(str(tmp_path), "pinned", rule)]

    @pytest.mark.parametrize("has_unused_rule", [True, False])
    @pytest.mark.parametrize("loader_takes_borrow", [True, False])
    def test_model_borrow_rule_reaches_a_loader_that_accepts_it(
        self, tmp_path, monkeypatch, has_unused_rule, loader_takes_borrow
    ):
        calls = []

        class BorrowLoader:
            def __init__(self, _load_config):
                pass

            def _get_weights_iterator(
                self, model_uri, revision, is_unused_weight=None,
                can_borrow_weight=None,
            ):
                calls.append((is_unused_weight, can_borrow_weight))
                return iter(())

        class OwnedLoader(BorrowLoader):
            def _get_weights_iterator(
                self, model_uri, revision, is_unused_weight=None
            ):
                calls.append((is_unused_weight, None))
                return iter(())

        streamer_module = ModuleType("vllm.model_executor.model_loader.runai_streamer_loader")
        streamer_module.RunaiModelStreamerLoader = (
            BorrowLoader if loader_takes_borrow else OwnedLoader
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.model_loader.runai_streamer_loader",
            streamer_module,
        )
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: False
        )
        monkeypatch.setattr(
            "modelexpress.engines.vllm.adapter._is_speculative_draft",
            lambda *_args: False,
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(model_loader_extra_config={})
        adapter.model_config = SimpleNamespace(revision="pinned")
        adapter.vllm_config = SimpleNamespace()
        rule = lambda _name: False
        borrow = lambda _name: True
        model = SimpleNamespace(can_borrow_checkpoint_weight=borrow)
        if has_unused_rule:
            model.is_unused_checkpoint_weight = rule

        adapter.build_model_streamer_weight_iter(str(tmp_path), model=model)

        assert calls == [
            (rule if has_unused_rule else None, borrow if loader_takes_borrow else None)
        ]


@pytest.mark.parametrize(
    "parallel,env,expected",
    [
        ({"tensor_parallel_size": 1}, "1", False),
        ({"tensor_parallel_size": 2}, "1", True),
        ({"tensor_parallel_size": 1, "prefill_context_parallel_size": 8}, "1", True),
        ({"tensor_parallel_size": 1, "prefill_context_parallel_size": None}, "1", False),
        ({"tensor_parallel_size": 1, "prefill_context_parallel_size": 8}, "0", False),
    ],
)
def test_model_streamer_distributes_across_tp_and_pcp_ranks(
    monkeypatch, parallel, env, expected
):
    """TP1 with PCP still splits the checkpoint reads across the ranks."""
    monkeypatch.setenv("MX_MS_DISTRIBUTED", env)
    adapter = VllmAdapter.__new__(VllmAdapter)
    adapter.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(**parallel))
    assert adapter._model_streamer_distributed_enabled() is expected


class TestLegacyMtpShardSelection:
    def _adapter_and_model(self, tmp_path, monkeypatch, module_name, class_name):
        files = [str(tmp_path / name) for name in (
            "main.safetensors", "draft.safetensors", "shared.safetensors",
            "mixed.safetensors", "extra.safetensors",
        )]
        model_module = ModuleType("vllm.model_executor.models." + module_name)
        model_module.get_spec_layer_idx_from_weight_name = (
            lambda config, name: 61 if name.startswith("model.layers.61.") else None
        )
        monkeypatch.setitem(sys.modules, model_module.__name__, model_module)
        model = type(class_name, (), {"__module__": model_module.__name__})()
        model.config = SimpleNamespace(num_hidden_layers=61, num_nextn_predict_layers=1)

        class LegacyLoader:
            def __init__(self, _config):
                self._is_distributed = False

            def _prepare_weights(self, _uri, _revision):
                return files

            def _get_weights_iterator(self, _uri, _revision):
                return iter(files)

        streamer_module = ModuleType("vllm.model_executor.model_loader.runai_streamer_loader")
        streamer_module.RunaiModelStreamerLoader = LegacyLoader
        monkeypatch.setitem(sys.modules, streamer_module.__name__, streamer_module)
        # Old releases have the streamer iterator but no model-owned file filter.
        weight_utils = ModuleType("vllm.model_executor.model_loader.weight_utils")
        weight_utils.runai_safetensors_weights_iterator = (
            lambda selected, _progress, _distributed: iter(selected)
        )
        monkeypatch.setitem(sys.modules, weight_utils.__name__, weight_utils)
        runai_utils = ModuleType("vllm.transformers_utils.runai_utils")
        runai_utils.is_runai_obj_uri = lambda uri: uri.startswith("s3://")
        monkeypatch.setitem(sys.modules, runai_utils.__name__, runai_utils)
        monkeypatch.setattr(
            VllmAdapter, "_model_streamer_distributed_enabled", lambda self: False
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(
            model_loader_extra_config={}, use_tqdm_on_load=False
        )
        adapter.model_config = SimpleNamespace(revision="pinned", runner_type="draft")
        adapter.vllm_config = SimpleNamespace(speculative_config=object())
        return adapter, model, files

    @pytest.mark.parametrize("module_name,class_name,draft_name,shared_name", [
        ("qwen3_5_mtp", "Qwen3_5MTP", "mtp.layers.0.weight", "model.language_model.embed_tokens.weight"),
        ("qwen3_5_mtp", "Qwen3_5MoeMTP", "mtp.layers.0.weight", "lm_head.weight"),
        ("qwen3_next_mtp", "Qwen3NextMTP", "mtp.layers.0.weight", "model.embed_tokens.weight"),
        ("deepseek_mtp", "DeepSeekMTP", "model.layers.61.weight", "model.layers.61.shared_head.head.weight"),
        ("glm4_moe_mtp", "Glm4MoeMTP", "model.layers.61.weight", "lm_head.weight"),
        ("glm4_moe_lite_mtp", "Glm4MoeLiteMTP", "model.layers.61.weight", "model.layers.61.embed_tokens.weight"),
    ])
    def test_old_engine_selects_draft_shared_mixed_and_unindexed_files(
        self, tmp_path, monkeypatch, module_name, class_name, draft_name, shared_name
    ):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, module_name, class_name
        )
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": {
            "model.layers.0.weight": "main.safetensors",
            draft_name: "draft.safetensors",
            shared_name: "shared.safetensors",
            draft_name + ".scale": "mixed.safetensors",
            "model.layers.1.weight": "mixed.safetensors",
        }}))

        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == files[1:]

    def test_model_owned_rule_takes_precedence_over_legacy_names(self, tmp_path, monkeypatch):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "qwen3_5_mtp", "Qwen3_5MTP"
        )
        model.is_unused_checkpoint_weight = lambda name: name != "custom.draft.weight"
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": {
            "custom.draft.weight": "main.safetensors",
            "mtp.weight": "draft.safetensors",
            "lm_head.weight": "shared.safetensors",
            "model.weight": "mixed.safetensors",
        }}))

        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == [files[0], files[4]]

    @pytest.mark.parametrize("draft_pass", [False, True])
    def test_unknown_or_main_model_preserves_full_stream(self, tmp_path, monkeypatch, draft_pass):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "unknown_mtp" if draft_pass else "qwen3_5_mtp",
            "UnknownMTP" if draft_pass else "Qwen3_5MTP",
        )
        adapter.model_config.runner_type = "draft" if draft_pass else "generate"
        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == files

    @pytest.mark.parametrize("config_content", [b"{invalid JSON", b"\xff"])
    @pytest.mark.parametrize("has_model_rule", [False, True])
    def test_main_streaming_does_not_parse_checkpoint_config(
        self, tmp_path, monkeypatch, config_content, has_model_rule
    ):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "qwen3_5", "Qwen3_5ForCausalLM"
        )
        adapter.model_config.runner_type = "generate"
        (tmp_path / "config.json").write_bytes(config_content)
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": {
            "model.layers.0.weight": "main.safetensors",
            "mtp.layers.0.weight": "draft.safetensors",
            "model.embed_tokens.weight": "shared.safetensors",
            "model.layers.1.weight": "mixed.safetensors",
            "mtp.layers.1.weight": "mixed.safetensors",
        }}))
        if has_model_rule:
            model.is_unused_checkpoint_weight = lambda name: name.startswith("mtp.")

        streamed = list(adapter.build_model_streamer_weight_iter(str(tmp_path), model))

        if has_model_rule:
            assert streamed == [files[0], files[2], files[3], files[4]]
        else:
            assert streamed == files

    @pytest.mark.parametrize("config", [None, SimpleNamespace(),
        SimpleNamespace(num_hidden_layers=61, num_nextn_predict_layers=0),
        SimpleNamespace(num_hidden_layers=-1, num_nextn_predict_layers=1)])
    def test_legacy_nextn_without_usable_config_preserves_full_stream(
        self, tmp_path, monkeypatch, config
    ):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "deepseek_mtp", "DeepSeekMTP"
        )
        model.config = config
        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == files

    def test_legacy_nextn_uses_installed_helper_with_runtime_draft_config(self, tmp_path, monkeypatch):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "glm4_moe_lite_mtp", "Glm4MoeLiteMTP"
        )
        model.config.num_hidden_layers = 0

        def select_layer(config, name):
            assert config is model.config
            return 0 if name.startswith("layers.0.") else None

        sys.modules[type(model).__module__].get_spec_layer_idx_from_weight_name = select_layer
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": {
            "model.layers.61.weight": "main.safetensors",
            "layers.0.weight": "draft.safetensors",
            "model.norm.weight": "shared.safetensors",
            "layers.0.bias": "mixed.safetensors",
        }}))
        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == [files[1], files[3], files[4]]

    @pytest.mark.parametrize("weight_map", [None, {"mtp.weight": "missing.safetensors"},
        {"model.weight": "main.safetensors"}])
    def test_legacy_unusable_or_unrecognized_index_keeps_weights(self, tmp_path, monkeypatch, weight_map):
        adapter, model, files = self._adapter_and_model(
            tmp_path, monkeypatch, "qwen3_5_mtp", "Qwen3_5MTP"
        )
        if weight_map == {"model.weight": "main.safetensors"}:
            weight_map = {"model.weight." + str(i): os.path.basename(path)
                          for i, path in enumerate(files)}
        (tmp_path / _SAFETENSORS_INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}))
        assert list(adapter.build_model_streamer_weight_iter(str(tmp_path), model)) == files


def _stub_runai(monkeypatch, available: dict[str, str]) -> list:
    """Install a fake runai_model_streamer whose pull_files mirrors runai's
    real semantics: allow_pattern is fnmatched against the full object key, so
    an unanchored bare filename matches nothing. Returns the list of
    allow_pattern values it was called with.

    ``available`` maps object basenames (relative to model_uri) to file content.
    """
    import fnmatch

    calls: list = []

    def pull_files(model_uri, dest, allow_pattern=None):
        calls.append(allow_pattern)
        for key, content in available.items():
            full_key = f"{model_uri.rstrip('/')}/{key}"
            if any(fnmatch.fnmatch(full_key, pat) for pat in (allow_pattern or ["*"])):
                with open(os.path.join(dest, key), "w", encoding="utf-8") as handle:
                    handle.write(content)

    module = ModuleType("runai_model_streamer")
    module.pull_files = pull_files
    monkeypatch.setitem(sys.modules, "runai_model_streamer", module)
    return calls


class TestReadSafetensorsIndexObjectStore:
    """Reading the index from an object store depends on runai's glob matching
    the full object key; the bare filename this once used matched nothing."""

    def test_reads_index_via_anchored_glob(self, monkeypatch):
        index = {"weight_map": {"model.layers.92.self_attn.qkv_proj.weight": "model-mtp.safetensors"}}
        calls = _stub_runai(
            monkeypatch,
            {
                _SAFETENSORS_INDEX_NAME: json.dumps(index),
                "model-00001-of-00001.safetensors": "weights",
            },
        )
        # Reverting to a bare, unanchored pattern makes the fake fnmatch miss,
        # so this returns None and the assertion fails, as it should.
        assert _read_safetensors_index("s3://bucket/model") == index
        assert calls == [[f"*{_SAFETENSORS_INDEX_NAME}"]]

    def test_returns_none_and_warns_when_index_absent(self, monkeypatch, caplog):
        _stub_runai(monkeypatch, {"model-00001-of-00001.safetensors": "weights"})
        with caplog.at_level("WARNING", logger="modelexpress.engines.vllm.adapter"):
            assert _read_safetensors_index("s3://bucket/model") is None
        assert any("not found under" in rec.message for rec in caplog.records)

    def test_selects_draft_shard_from_object_store(self, monkeypatch):
        """Object-store selection follows the model rule, not MX prefixes."""
        index = {
            "weight_map": {
                "model.layers.0.self_attn.qkv_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.91.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
                "model.layers.92.self_attn.qkv_proj.weight": "model-mtp.safetensors",
                "model.layers.92.input_layernorm.weight": "model-mtp.safetensors",
            }
        }
        _stub_runai(monkeypatch, {_SAFETENSORS_INDEX_NAME: json.dumps(index)})
        files = [
            f"s3://bucket/model/{name}"
            for name in (
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model-mtp.safetensors",
            )
        ]
        assert _select_remote_weight_files(
            "s3://bucket/model", files,
            lambda name: not name.startswith("model.layers.92."),
        ) == ["s3://bucket/model/model-mtp.safetensors"]


class TestTargetSharedDraftPrefixes:
    def _mtp_model(self):
        class _SharedHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(2, 2)

        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared_head = _SharedHead()

        class _Mtp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_Layer()])

        return _Mtp()

    def test_mtp_draft_drops_embed_lm_head_and_shared_heads(self):
        from types import SimpleNamespace

        from modelexpress.engines.vllm.adapter import _target_shared_draft_prefixes

        config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
        assert _target_shared_draft_prefixes(self._mtp_model(), config) == (
            "model.embed_tokens.",
            "lm_head.",
            "layers.0.shared_head.head.",
        )

    def test_draft_owning_its_heads_keeps_everything(self):
        from types import SimpleNamespace

        from modelexpress.engines.vllm.adapter import _target_shared_draft_prefixes

        model = self._mtp_model()
        model.has_own_embed_tokens = True
        model.has_own_lm_head = True
        config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
        assert _target_shared_draft_prefixes(model, config) == ()

    def test_pipeline_parallel_keeps_draft_embedding(self):
        from types import SimpleNamespace

        from modelexpress.engines.vllm.adapter import _target_shared_draft_prefixes

        config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
        assert "model.embed_tokens." not in _target_shared_draft_prefixes(
            self._mtp_model(), config
        )

    def test_step3p5_keeps_its_layer_heads_without_ownership_marker(self, monkeypatch):
        from types import SimpleNamespace

        from modelexpress.engines.vllm.adapter import _target_shared_draft_prefixes

        class Step3p5MTP(type(self._mtp_model())):
            pass

        config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
        model = Step3p5MTP()
        assert "layers.0.shared_head.head." not in _target_shared_draft_prefixes(
            model, config
        )
        monkeypatch.setattr(
            "modelexpress.engines.vllm.adapter.adopt_hidden_tensors",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(
            "modelexpress.engines.vllm.adapter.collect_module_tensors",
            lambda *_args, **_kwargs: {
                "layers.0.shared_head.head.weight": model.layers[0].shared_head.head.weight
            },
        )
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.vllm_config = SimpleNamespace(
            speculative_config=object(), parallel_config=config.parallel_config
        )
        adapter.model_config = SimpleNamespace(runner_type="draft")
        adapter.accelerator_backend = object()
        assert "layers.0.shared_head.head.weight" in adapter.discover_tensors(
            LoadResult(value=model, model=model)
        )


def test_discovery_includes_host_parameters(mock_accelerator_backend_cls):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="meta")
    model = nn.Module()
    model.attn = nn.Parameter(torch.empty(4, device="meta"))
    model.engram = nn.Parameter(torch.zeros(4))

    registered = adapter.discover_tensors(LoadResult(value=model, model=model))

    assert adapter.discovers_host_parameters() is True
    assert set(registered) == {"attn", "engram"}
    assert registered["engram"].data_ptr() == model.engram.data_ptr()


@pytest.mark.parametrize(
    "class_module,class_name,excluded",
    [
        ("vllm.models.kimi_k3.nvidia.ops.latent_moe_tail", "KimiK3LatentMoETailOp", True),
        ("other_engine", "KimiK3LatentMoETailOp", False),
        ("vllm.models.kimi_k3.nvidia.ops.latent_moe_tail", "OtherOp", False),
        ("vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar", "GemmRsAr", True),
        ("vllm.models.common.ops.gemm_rs_ar", "GemmRsAr", True),
        ("other_engine", "GemmRsAr", False),
        ("vllm.v1.attention.ops.dcp", "MLADCPManager", True),
        ("vllm.v1.attention.ops.cp_common", "DirectCPWorkspace", True),
        ("other_engine", "DirectCPWorkspace", False),
    ],
)
def test_discovery_keeps_exact_k3_collective_state_local(
    mock_accelerator_backend_cls, class_module, class_name, excluded,
):
    """Only the exact K3 operator is excluded; hidden quant tensors still transfer."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    model.quant = SimpleNamespace(scale=torch.ones(4))
    op_cls = type(class_name, (), {"__module__": class_module})
    op = op_cls()
    pointers = torch.tensor([1234, 5678], dtype=torch.int64)
    flags = torch.zeros(8)
    workspace = torch.zeros(16)
    op.collective = SimpleNamespace(peer_ptrs=pointers, flags=flags, workspace=workspace)
    model.tail = {"nested": [op]}
    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}
    assert model.quant.scale.data_ptr() in registered_ptrs
    for tensor in (pointers, flags, workspace):
        assert (tensor.data_ptr() in registered_ptrs) is not excluded
    assert op.collective.peer_ptrs is pointers
    assert op.collective.flags is flags
    assert op.collective.workspace is workspace


@pytest.mark.parametrize(
    "class_module,subclass,excluded",
    [
        ("vllm.distributed.parallel_state", False, True),
        ("vllm.distributed.device_communicators.cuda_communicator", False, True),
        ("vllm.distributed.device_communicators.custom_all_reduce", False, True),
        ("torch.distributed.distributed_c10d", False, True),
        ("torch.distributed", False, False),
        ("torch._C._distributed_c10d", False, True),
        ("torch.distributed._symmetric_memory", False, True),
        ("torch.distributed.checkpoint.stateful", False, False),
        ("vllm.distributed.parallel_state", True, True),
        ("vllm.distributed_extra", False, False),
        ("vllm.model_executor.layers.quantization.fp8", False, False),
    ],
)
def test_discovery_keeps_distributed_state_local(
    mock_accelerator_backend_cls, class_module, subclass, excluded,
):
    """TP all-reduce state behind GroupCoordinator stays local; quant tensors transfer."""
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    model.quant = SimpleNamespace(scale=torch.ones(4))
    group_cls = type("GroupCoordinator", (), {"__module__": class_module})
    if subclass:
        group_cls = type("CustomGroup", (group_cls,), {"__module__": "my_plugin"})
    group = group_cls()
    buffer_t = torch.zeros(8)
    epochs = torch.zeros(4, dtype=torch.int32)
    rank_data = torch.zeros(16)
    group.device_communicator = SimpleNamespace(
        ca_comm=SimpleNamespace(mnnvl_buffer_t=buffer_t, epochs=epochs),
        symm_mem=[rank_data],
    )
    model.tp_group = group
    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}
    assert model.quant.scale.data_ptr() in registered_ptrs
    for tensor in (buffer_t, epochs, rank_data):
        assert (tensor.data_ptr() in registered_ptrs) is not excluded
    assert group.device_communicator.ca_comm.mnnvl_buffer_t is buffer_t


def test_discovery_keeps_shared_gemm_rs_ar_local_on_every_holder(
    mock_accelerator_backend_cls,
):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    op_cls = type(
        "GemmRsAr", (), {"__module__": "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar"}
    )
    shared = op_cls()
    shared.flags = torch.zeros(16, dtype=torch.int32)
    shared.partial = torch.zeros(8, 4)
    model = nn.Module()
    for name in ("mlp", "self_attn", "kda"):
        child = nn.Module()
        child.gemm_rs_ar = shared
        model.add_module(name, child)
    model.mlp.quant = SimpleNamespace(scale=torch.ones(4))
    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}
    assert model.mlp.quant.scale.data_ptr() in registered_ptrs
    assert shared.flags.data_ptr() not in registered_ptrs
    assert shared.partial.data_ptr() not in registered_ptrs
    assert not any("gemm_rs_ar" in name for name in registered)


def test_discovery_keeps_direct_dcp_workspaces_local(mock_accelerator_backend_cls):
    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    base = type("DirectCPWorkspace", (), {"__module__": "vllm.v1.attention.ops.cp_common"})
    a2a_cls = type("DirectDCPA2AWorkspace", (base,), {"__module__": "vllm.v1.attention.ops.dcp"})
    a2a = a2a_cls()
    a2a.received_output = torch.zeros(8, 4)
    a2a.peer_output_ptrs = torch.tensor([1234, 5678], dtype=torch.int64)
    a2a.epoch = torch.zeros(1, dtype=torch.int64)
    manager_cls = type("MLADCPManager", (), {"__module__": "vllm.v1.attention.ops.dcp"})
    manager = manager_cls()
    manager.direct_a2a = a2a
    manager.lse_scratch = torch.zeros(4)
    attn = nn.Module()
    attn.dcp_manager = manager
    attn.quant = SimpleNamespace(scale=torch.ones(4))
    other = nn.Module()
    other.workspace = SimpleNamespace(ws=a2a)
    model = nn.Module()
    model.add_module("attn", attn)
    model.add_module("other", other)
    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}
    assert attn.quant.scale.data_ptr() in registered_ptrs
    for tensor in (a2a.received_output, a2a.peer_output_ptrs, a2a.epoch, manager.lse_scratch):
        assert tensor.data_ptr() not in registered_ptrs


def test_apply_weight_iter_rejects_pairs_left_pending_after_replay():
    """A loader that strands a complete pair after replay must fail explicitly."""
    prefix = "model.layers.0.self_attn.indexer"
    weights = [(f"{prefix}.wk.weight", torch.ones(2).to(torch.float8_e4m3fn)), (f"{prefix}.wk.weight_scale_inv", torch.ones(1))]
    loads = []
    def load(items):
        """Strand a pair specifically during the second loader call."""
        loads.append(list(items))
        if len(loads) == 2:
            model.model._pending_indexer_wk_fp8[prefix] = {"weight": object()}
    model = nn.Module()
    model.model = nn.Module()
    model.model._pending_indexer_wk_fp8 = {}
    model.load_weights = load
    adapter = object.__new__(VllmAdapter)
    with pytest.raises(RuntimeError, match="pairs remain pending after the rewrite"):
        adapter.apply_weight_iter(LoadResult(value=model, model=model), iter(weights))
    assert len(loads) == 2


@pytest.mark.parametrize("has_draft", [True, False])
def test_indexer_replay_scopes_mtp_completeness_validation(monkeypatch, has_draft):
    """Only the partial replay may bypass draft-layer completeness validation."""
    from contextlib import contextmanager
    enabled = [True]
    module = ModuleType("vllm.model_executor.model_loader.mtp_validation")
    @contextmanager
    def partial():
        """Restore completeness validation after the partial replay exits."""
        enabled[0] = False
        try:
            yield
        finally:
            enabled[0] = True
    module.disable_mtp_completeness_check = partial
    monkeypatch.setitem(sys.modules, module.__name__, module)
    calls = []
    def load(items):
        """Reject missing draft layers whenever completeness validation is enabled."""
        items = list(items)
        calls.append(enabled[0])
        if enabled[0] and not any(name.startswith("model.layers.1.") for name, _ in items):
            raise ValueError("missing draft layers")
    model = SimpleNamespace(load_weights=load)
    prefix = "model.layers.0.self_attn.indexer.wk"
    weights = [(prefix + ".weight", torch.ones(2).to(torch.float8_e4m3fn)), (prefix + ".weight_scale_inv", torch.ones(1))]
    if has_draft:
        weights.append(("model.layers.1.self_attn.indexer.wk.weight", torch.ones(2, dtype=torch.bfloat16)))
    adapter = object.__new__(VllmAdapter)
    if has_draft:
        adapter.apply_weight_iter(LoadResult(value=model, model=model), iter(weights))
        assert calls == [True, False]
    else:
        with pytest.raises(ValueError, match="missing draft layers"):
            adapter.apply_weight_iter(LoadResult(value=model, model=model), iter(weights))
        assert calls == [True]
    assert enabled == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real vLLM and CUDA")
@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("scale_layout", ["per_channel", "block"])
def test_fp8_indexer_replay_preserves_vllm_fused_projection(monkeypatch, scale_first, scale_layout):
    """Replay through vLLM's loader must preserve both shards of its fused projection."""
    deepseek = pytest.importorskip("vllm.model_executor.models.deepseek_v2")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(deepseek, "get_pp_missing_layer_names", lambda model: [])
    monkeypatch.setattr(deepseek, "fused_moe_make_expert_params_mapping", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek, "get_spec_layer_idx_from_weight_name", lambda config, name: None)
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        projection = MergedColumnParallelLinear(
            128, [128, 4], bias=False, params_dtype=torch.bfloat16, disable_tp=True,
        )
        projection.weight.data.fill_(-3)
        prefix = "layers.0.self_attn.indexer"
        fused_name = f"{prefix}.wk_weights_proj.weight"
        snapshots = []
        model = SimpleNamespace(
            use_mha=False,
            config=SimpleNamespace(n_routed_experts=1, n_shared_experts=0),
            is_fused_shared_expert_enabled=False,
            num_redundant_experts=0,
            named_parameters=lambda: [(fused_name, projection.weight)],
        )

        def load_weights(items):
            """Exercise vLLM's model loader and capture each resulting fused tensor."""
            loaded = deepseek.DeepseekV2Model.load_weights(model, items)
            assert fused_name in loaded
            snapshots.append(projection.weight.detach().clone())

        model.load_weights = load_weights
        weight = (torch.arange(128 * 128).reshape(128, 128) % 8).to(torch.float8_e4m3fn)
        scale = torch.full((128,) if scale_layout == "per_channel" else (1, 1), 2.0)
        expected = (weight.float() * 2).to(torch.bfloat16)
        weights = [(f"{prefix}.wk.weight", weight), (f"{prefix}.wk.weight_scale_inv", scale)]
        if scale_first:
            weights.reverse()
        adapter = object.__new__(VllmAdapter)
        adapter.apply_weight_iter(LoadResult(value=model, model=model), iter(weights))

        assert len(snapshots) == 2
        torch.testing.assert_close(snapshots[0][:128], expected)
        torch.testing.assert_close(snapshots[0][128:], torch.full((4, 128), -3, dtype=torch.bfloat16))
        torch.testing.assert_close(snapshots[1], snapshots[0])
        assert not model._pending_indexer_wk_fp8


def test_vllm_context_supplies_artifact_readiness_callback(monkeypatch):
    from modelexpress.engines.vllm import artifacts

    _stub_metadata_client(monkeypatch)
    _stub_vllm_world_group(monkeypatch, local_rank=0)
    config = _context_config(load_device="cuda:0")
    config.load_config.model_loader_extra_config = {"modelexpress_artifact_ready_url": "http://127.0.0.1:9007/health"}
    config.parallel_config.master_addr = "head.internal"
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    monkeypatch.delenv("LWS_LEADER_ADDRESS", raising=False)
    urls = []
    monkeypatch.setattr(
        artifacts._artifact_lifecycle,
        "artifact_health_ready",
        lambda url: urls.append(url) or True,
    )

    ctx = build_vllm_load_context(config, _model_config())
    assert ctx.artifact_ready_fn()
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "https://custom.internal:9443/ready")
    assert ctx.artifact_ready_fn()
    assert urls == [
        "http://head.internal:9007/health",
        "https://custom.internal:9443/ready",
    ]


def test_adapter_native_loaders_do_not_receive_mx_readiness_options():
    config = _context_config(load_device="cpu")
    config.load_config.model_loader_extra_config = {
        "modelexpress_artifact_ready_url": "http://127.0.0.1:9007/health",
        "num_threads": 4,
    }
    adapter = VllmAdapter(config, _model_config())
    assert adapter.load_config.model_loader_extra_config == {"num_threads": 4}
    assert config.load_config.model_loader_extra_config == {
        "modelexpress_artifact_ready_url": "http://127.0.0.1:9007/health",
        "num_threads": 4,
    }


@pytest.mark.parametrize("fmt, expected", [(None, "auto"), ("safetensors", "safetensors")])
def test_load_via_native_uses_cold_start_format(monkeypatch, fmt, expected):
    """The disk fallback builds DefaultModelLoader with MX_COLD_START_FORMAT, not a fixed auto."""
    if fmt is None:
        monkeypatch.delenv("MX_COLD_START_FORMAT", raising=False)
    else:
        monkeypatch.setenv("MX_COLD_START_FORMAT", fmt)
    model_config = _model_config()
    vllm_config = _context_config(load_device="cpu")
    vllm_config.model_config = model_config
    adapter = VllmAdapter(vllm_config, model_config)
    original = getattr(adapter.load_config, "load_format", None)
    loader = MagicMock()
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.default_loader"],
        "DefaultModelLoader",
        loader,
    )
    model = nn.Linear(2, 2)
    adapter.load_via_native(LoadResult(value=model, model=model))

    assert loader.call_args.args[0].load_format == expected
    assert loader.call_args.args[0] is not adapter.load_config
    assert getattr(adapter.load_config, "load_format", None) == original


def test_exclude_predicate_tolerates_non_string_module():
    """A class exposing __module__ as a property (e.g. wrapt 1.x ObjectProxy) must not raise."""

    class Proxy:
        @property
        def __module__(self):  # noqa: PLW3201
            return "proxied"

    assert VllmAdapter._exclude_hidden_tensor_object(Proxy()) is False


def test_streaming_reload_prefers_start_and_finish_reload(monkeypatch):
    model_config = _model_config()
    vllm_config = _context_config(load_device="cpu")
    adapter = VllmAdapter(vllm_config, model_config)
    model = nn.Linear(2, 2)
    result = LoadResult(value=model, model=model)

    reload_mod = ModuleType("vllm.model_executor.model_loader.reload")
    start_mock = MagicMock()
    finish_mock = MagicMock()
    reload_mod.start_reload = start_mock
    reload_mod.finish_reload = finish_mock
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload_mod)

    adapter.begin_streaming_reload(result)
    adapter.end_streaming_reload(result)

    start_mock.assert_called_once_with(model)
    finish_mock.assert_called_once_with(model, model_config, adapter.target_device)


def test_streaming_reload_falls_back_to_layerwise_when_start_reload_absent(monkeypatch):
    model_config = _model_config()
    vllm_config = _context_config(load_device="cpu")
    adapter = VllmAdapter(vllm_config, model_config)
    model = nn.Linear(2, 2)
    result = LoadResult(value=model, model=model)

    reload_mod = ModuleType("vllm.model_executor.model_loader.reload")
    init_lw = MagicMock()
    fin_lw = MagicMock()
    reload_mod.initialize_layerwise_reload = init_lw
    reload_mod.finalize_layerwise_reload = fin_lw
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload_mod)

    adapter.begin_streaming_reload(result)
    adapter.end_streaming_reload(result)

    init_lw.assert_called_once_with(model)
    fin_lw.assert_called_once_with(model, model_config)


def test_abort_streaming_reload_resets_direct_reload_without_finishing(monkeypatch):
    model_config = _model_config()
    vllm_config = _context_config(load_device="cpu")
    adapter = VllmAdapter(vllm_config, model_config)
    model = nn.Linear(2, 2)
    model._direct_reload_begun = True
    model._loaded_params = {"weight"}
    result = LoadResult(value=model, model=model)

    reload_mod = ModuleType("vllm.model_executor.model_loader.reload")
    finish_mock = MagicMock()
    lifecycle_mod = SimpleNamespace(_weight_update_active=True)
    direct_mod = ModuleType("vllm.model_executor.model_loader.reload.direct")
    direct_mod.direct_reload_active = lambda m: getattr(m, "_direct_reload_begun", False)
    reload_mod.finish_reload = finish_mock
    reload_mod.lifecycle = lifecycle_mod
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload_mod)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.model_loader.reload.direct", direct_mod
    )

    adapter.abort_streaming_reload(result)

    finish_mock.assert_not_called()
    assert "_direct_reload_begun" not in model.__dict__
    assert "_loaded_params" not in model.__dict__
    assert lifecycle_mod._weight_update_active is False


@pytest.mark.parametrize("fail_retry", [False, True])
def test_direct_reload_partial_failure_retries_without_publishing(monkeypatch, fail_retry):
    """A failed stream is aborted, never finalized or published as ready."""
    from modelexpress.adapter import StrategyFailed
    from modelexpress.load_strategy import execute_load_strategies
    from modelexpress.load_strategy.base import LoadStrategy

    adapter = VllmAdapter(_context_config(load_device="cpu"), _model_config())
    model = nn.Linear(2, 2)
    pointers = [p.data_ptr() for p in model.parameters()]
    events = []
    lifecycle = SimpleNamespace(_weight_update_active=False)
    reload_mod = ModuleType("vllm.model_executor.model_loader.reload")
    direct_mod = ModuleType("vllm.model_executor.model_loader.reload.direct")
    direct_mod.direct_reload_active = lambda m: getattr(m, "_direct_reload_begun", False)
    reload_mod.lifecycle = lifecycle

    def start(m):
        assert m is model
        assert not lifecycle._weight_update_active
        assert not direct_mod.direct_reload_active(m)
        m._direct_reload_begun = True
        m._loaded_params = set()
        lifecycle._weight_update_active = True
        events.append("start")

    def finish(m, config, device):
        assert m._loaded_params == {"weight", "bias"}
        assert all(torch.all(p == 4) for p in m.parameters())
        del m._direct_reload_begun, m._loaded_params
        lifecycle._weight_update_active = False
        events.append("finish")

    reload_mod.start_reload = start
    reload_mod.finish_reload = finish
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", reload_mod)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.model_loader.reload.direct", direct_mod
    )
    monkeypatch.setattr(adapter, "all_gather_state", lambda state: (state,))
    reinit = MagicMock(side_effect=AssertionError("reload must retain the live model"))
    monkeypatch.setattr(adapter, "reinit_for_retry", reinit)
    register = MagicMock(side_effect=lambda *args: events.append("register"))
    publish = MagicMock(side_effect=lambda *args: events.append("publish"))
    monkeypatch.setattr("modelexpress.load_strategy.base.register_tensors", register)
    monkeypatch.setattr("modelexpress.load_strategy.publish_source_if_supported", publish)

    class Stream(LoadStrategy):
        def __init__(self, name, fail):
            self.name = name
            self.fail = fail

        def load(self, result, ctx):
            assert result.model is model
            assert direct_mod.direct_reload_active(model)
            assert model._loaded_params == set()
            events.append(self.name)
            with torch.no_grad():
                model.weight.fill_(float("nan") if self.fail else 4)
                model._loaded_params.add("weight")
                if self.fail:
                    raise StrategyFailed("interrupted stream", mutated=True)
                model.bias.fill_(4)
                model._loaded_params.add("bias")
            return result

    ctx = SimpleNamespace(
        adapter=adapter,
        is_reload=True,
        global_rank=0,
        identity=SimpleNamespace(model_name="m"),
    )
    strategies = [Stream("first", True), Stream("retry", fail_retry)]
    if fail_retry:
        with pytest.raises(RuntimeError, match="No loading strategy succeeded"):
            execute_load_strategies(model, ctx, strategies)
        assert events == ["start", "first", "start", "retry"]
        register.assert_not_called()
        publish.assert_not_called()
    else:
        assert execute_load_strategies(model, ctx, strategies) is model
        assert events == ["start", "first", "start", "retry", "finish", "register", "publish"]
        register.assert_called_once()
        publish.assert_called_once()
    reinit.assert_not_called()
    assert [p.data_ptr() for p in model.parameters()] == pointers
    assert "_direct_reload_begun" not in model.__dict__
    assert "_loaded_params" not in model.__dict__
    assert not lifecycle._weight_update_active


class TestSelectCheckpointTensors:
    NAMES = [
        "lm.layers.0.experts.0.w1.weight_packed",
        "lm.layers.0.experts.0.w1.weight_scale",
        "lm.layers.0.experts.1.w1.weight_packed",
        "lm.layers.0.experts.1.w1.weight_scale",
        "lm.layers.0.attn.weight",
        "vision.patch.weight",
    ]

    @staticmethod
    def _install(monkeypatch, local_expert_ids):
        class Loader:
            def __init__(self, load_config):
                self.local_expert_ids = None

            def _init_ep_weight_filter(self, model, model_config):
                self.local_expert_ids = local_expert_ids

        def should_skip_weight(name, ids):
            m = re.search(r"\.experts\.(\d+)\.", name)
            return bool(m) and name.endswith(".weight_packed") and int(m.group(1)) not in ids

        default_loader = ModuleType("vllm.model_executor.model_loader.default_loader")
        default_loader.DefaultModelLoader = Loader
        ep_filter = ModuleType("vllm.model_executor.model_loader.ep_weight_filter")
        ep_filter.should_skip_weight = should_skip_weight
        config = ModuleType("vllm.config")
        config.set_current_vllm_config = lambda vllm_config: contextlib.nullcontext()
        for module in (default_loader, ep_filter, config):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    @staticmethod
    def _adapter():
        adapter = VllmAdapter.__new__(VllmAdapter)
        adapter.load_config = SimpleNamespace(model_loader_extra_config={}, load_format="modelexpress")
        adapter.model_config = SimpleNamespace()
        adapter.vllm_config = SimpleNamespace()
        return adapter

    def test_skips_unowned_experts_and_unused_weights(self, monkeypatch):
        self._install(monkeypatch, {1})
        model = SimpleNamespace(is_unused_checkpoint_weight=lambda name: name.startswith("vision."))
        keep = self._adapter().select_checkpoint_tensors(LoadResult(value=model, model=model), self.NAMES)
        assert keep == {
            "lm.layers.0.experts.0.w1.weight_scale",
            "lm.layers.0.experts.1.w1.weight_packed",
            "lm.layers.0.experts.1.w1.weight_scale",
            "lm.layers.0.attn.weight",
        }

    def test_an_empty_selection_loads_nothing(self, monkeypatch):
        self._install(monkeypatch, None)
        model = SimpleNamespace(is_unused_checkpoint_weight=lambda name: True)
        assert self._adapter().select_checkpoint_tensors(LoadResult(value=model, model=model), self.NAMES) == set()

    def test_loads_everything_without_ep_filter_or_model_rule(self, monkeypatch):
        self._install(monkeypatch, None)
        model = SimpleNamespace()
        assert self._adapter().select_checkpoint_tensors(LoadResult(value=model, model=model), self.NAMES) is None


class TestDraftCheckpointSeedSelection:
    """What a speculative draft takes from checkpoint seeds of the main checkpoint."""

    def _adapter(self, draft_path="/ckpt", draft_revision="r1", target_path="/ckpt", expert_ids=None, target_weights=""):
        adapter = VllmAdapter.__new__(VllmAdapter)
        target = SimpleNamespace(model=target_path, model_weights=target_weights, revision="r1", runner_type="generate")
        adapter.model_config = SimpleNamespace(
            model=draft_path, model_weights="", revision=draft_revision, runner_type="draft"
        )
        adapter.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(target_model_config=target))
        adapter._local_expert_ids = lambda model: expert_ids
        return adapter

    def _legacy_mtp(self, monkeypatch):
        module = ModuleType("vllm.model_executor.models.deepseek_mtp")
        module.get_spec_layer_idx_from_weight_name = (
            lambda config, name: 61 if name.startswith("model.layers.61.") else None
        )
        monkeypatch.setitem(sys.modules, module.__name__, module)
        model = type("DeepSeekMTP", (), {"__module__": module.__name__})()
        model.config = SimpleNamespace(num_hidden_layers=61, num_nextn_predict_layers=1)
        return model

    def test_a_legacy_mtp_draft_takes_only_its_layers(self, monkeypatch):
        names = ["model.layers.0.self_attn.w", "model.layers.61.eh_proj.weight", "model.embed_tokens.weight"]
        chosen = self._adapter().select_checkpoint_tensors(LoadResult(value=None, model=self._legacy_mtp(monkeypatch)), names)
        assert chosen == {"model.layers.61.eh_proj.weight"}

    def test_the_model_hook_wins_over_the_legacy_rule(self, monkeypatch):
        model = self._legacy_mtp(monkeypatch)
        model.is_unused_checkpoint_weight = lambda name: name != "model.embed_tokens.weight"
        chosen = self._adapter().select_checkpoint_tensors(
            LoadResult(value=None, model=model), ["model.layers.61.eh_proj.weight", "model.embed_tokens.weight"]
        )
        assert chosen == {"model.embed_tokens.weight"}

    def test_a_draft_without_a_rule_selects_nothing_even_with_the_ep_filter(self):
        adapter = self._adapter(expert_ids={0})
        assert adapter.select_checkpoint_tensors(LoadResult(value=None, model=object()), ["a", "b"]) is None

    @pytest.mark.parametrize("kw, shared", [
        ({}, True),
        ({"draft_path": "/draft"}, False),
        ({"draft_revision": "r2"}, False),
        ({"target_weights": "/finetune"}, False),  # the target loads other weights than its model path
    ])
    def test_a_draft_shares_the_main_checkpoint_only_at_its_path_and_revision(self, kw, shared):
        assert self._adapter(**kw).uses_main_checkpoint() is shared
