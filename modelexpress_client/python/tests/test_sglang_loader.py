# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the SGLang ModelExpress adapter and loader entrypoint."""

import ctypes
import os
import sys
import weakref
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from modelexpress import p2p_pb2
from modelexpress.engines.sglang.adapter import (
    SglangAdapter,
    build_sglang_load_context,
)
from modelexpress.engines.sglang import loader as sglang_loader
from modelexpress.engines.sglang.loader import MxModelLoader
from modelexpress.load_strategy.context import LoadResult


def _load_config(**overrides):
    defaults = dict(
        tp_rank=3,
        modelexpress_url="modelexpress-server:8001",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _model_config(**overrides):
    defaults = dict(
        model_path="deepseek-ai/DeepSeek-V3",
        dtype=torch.bfloat16,
        quantization="fp8",
        revision="abc123",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _device_config(**overrides):
    defaults = dict(device="cpu", gpu_id=0)
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture(autouse=True)
def _stub_accelerator_backend_selection(monkeypatch, mock_accelerator_backend_cls):
    monkeypatch.setattr(
        "modelexpress.engines.sglang.adapter.accelerator_backend_for",
        lambda device: mock_accelerator_backend_cls(),
    )


def test_sglang_adapter_builds_identity_from_sglang_configs():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    with patch(
        "modelexpress.engines.sglang.adapter._get_parallel_size",
        side_effect=lambda name: {
            "get_tensor_model_parallel_world_size": 8,
            "get_pipeline_model_parallel_world_size": 2,
            "get_moe_expert_parallel_world_size": 4,
        }[name],
    ):
        identity = adapter.build_identity()

    assert identity.model_name == "deepseek-ai/DeepSeek-V3"
    assert identity.backend_framework == p2p_pb2.BACKEND_FRAMEWORK_SGLANG
    assert identity.tensor_parallel_size == 8
    assert identity.pipeline_parallel_size == 2
    assert identity.expert_parallel_size == 4
    assert identity.dtype == "bfloat16"
    assert identity.quantization == "fp8"
    assert identity.revision == "abc123"


def test_sglang_context_uses_tp_rank_for_matching_and_url_override():
    ctx = build_sglang_load_context(
        _load_config(tp_rank=5, modelexpress_url="mx.example:9000"),
        _model_config(),
        _device_config(),
    )

    assert ctx.worker_rank == 5
    assert ctx.global_rank == 5
    assert ctx.local_rank == 0
    assert ctx.identity.tensor_parallel_size == 1
    assert ctx.identity.pipeline_parallel_size == 1
    assert ctx.identity.expert_parallel_size == 1
    assert ctx.mx_client.server_url == "mx.example:9000"


@pytest.fixture(params=["legacy", "runtime_context"])
def sglang_parallel(request, monkeypatch):
    """Represent the two SGLang parallel-state API surfaces."""
    parallel = SimpleNamespace(
        tp_rank=3,
        pp_rank=1,
        tp_size=8,
        pp_size=2,
        moe_ep_size=4,
        world_group=SimpleNamespace(local_rank=3),
    )
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    distributed_mod = ModuleType("sglang.srt.distributed")
    parallel_state_mod = ModuleType("sglang.srt.distributed.parallel_state")
    parallel_state_mod.get_tensor_model_parallel_rank = lambda: parallel.tp_rank
    parallel_state_mod.get_pipeline_model_parallel_rank = lambda: parallel.pp_rank
    parallel_state_mod.get_tensor_model_parallel_world_size = lambda: parallel.tp_size
    parallel_state_mod.get_pipeline_model_parallel_world_size = lambda: parallel.pp_size
    parallel_state_mod.get_moe_expert_parallel_world_size = lambda: parallel.moe_ep_size
    parallel_state_mod.get_world_group = lambda: parallel.world_group
    distributed_mod.parallel_state = parallel_state_mod
    srt_mod.distributed = distributed_mod

    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed", distributed_mod)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.distributed.parallel_state", parallel_state_mod
    )
    if request.param == "legacy":
        for name in (
            "get_tensor_model_parallel_rank",
            "get_pipeline_model_parallel_rank",
            "get_tensor_model_parallel_world_size",
            "get_pipeline_model_parallel_world_size",
            "get_moe_expert_parallel_world_size",
            "get_world_group",
        ):
            setattr(distributed_mod, name, getattr(parallel_state_mod, name))
        monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", None)
    else:
        context_mod = ModuleType("sglang.srt.runtime_context")
        context_mod.get_parallel = lambda: parallel
        monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context_mod)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 17)
    return parallel


def test_sglang_context_separates_worker_rank_from_global_rank(sglang_parallel):
    """Keep shard identity correct when package-level getters are absent."""
    ctx = build_sglang_load_context(
        _load_config(tp_rank=5, modelexpress_url="mx.example:9000"),
        _model_config(),
        _device_config(),
    )

    assert ctx.worker_rank == 11
    assert ctx.global_rank == 17
    assert ctx.local_rank == 3
    assert ctx.identity.tensor_parallel_size == 8
    assert ctx.identity.pipeline_parallel_size == 2
    assert ctx.identity.expert_parallel_size == 4
    assert ctx.mx_client.server_url == "mx.example:9000"


def test_sglang_all_gather_state_uses_the_world_cpu_group(sglang_parallel, monkeypatch):
    """The chain's rank agreement must span every SGLang engine rank."""
    sglang_parallel.world_group.world_size = 2
    sglang_parallel.world_group.cpu_group = "world-cpu-group"
    calls = []

    def all_gather_object(output, state, group=None):
        calls.append(group)
        output[:] = [state, ("rdma", "failed")]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    assert adapter.all_gather_state(("rdma", "loaded")) == (
        ("rdma", "loaded"),
        ("rdma", "failed"),
    )
    assert calls == ["world-cpu-group"]


def test_sglang_all_gather_state_is_local_without_torch_distributed(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    assert adapter.all_gather_state("state") == ("state",)


def test_sglang_parallel_state_is_read_for_each_load(sglang_parallel):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    assert adapter.get_worker_rank() == 11
    assert adapter.build_identity().tensor_parallel_size == 8

    sglang_parallel.tp_rank = 1
    sglang_parallel.tp_size = 2

    assert adapter.get_worker_rank() == 3
    assert adapter.build_identity().tensor_parallel_size == 2


def test_sglang_initialized_worker_does_not_default_its_rank(sglang_parallel):
    del sglang_parallel.tp_rank
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    with pytest.raises(AttributeError, match="tp_rank"):
        adapter.get_worker_rank()


def test_sglang_initialized_worker_does_not_default_its_size(sglang_parallel):
    del sglang_parallel.tp_size
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    with pytest.raises(AttributeError, match="tp_size"):
        adapter.build_identity()


def test_sglang_is_cuda_alike_uses_sglang_platform_helper(monkeypatch):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    utils_mod = ModuleType("sglang.srt.utils")
    utils_mod.is_cuda_alike = lambda: True

    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", utils_mod)

    assert adapter.is_cuda_alike() is True


def test_collect_sglang_tensors_preserves_non_contiguous_storage_names(
    mock_accelerator_backend_cls,
):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = backend
    model = nn.Module()
    model.weight_t = nn.Parameter(torch.randn(4, 3).T)

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert "weight_t.__storage" in tensors
    assert tensors["weight_t.__storage"].dtype == torch.uint8


def test_collect_sglang_tensors_includes_host_parameters(mock_accelerator_backend_cls):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="meta")
    model = nn.Module()
    model.attn = nn.Parameter(torch.empty(4, device="meta"))
    model.engram = nn.Parameter(torch.zeros(4))

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert adapter.discovers_host_parameters() is True
    assert set(tensors) == {"attn", "engram"}


def test_collect_sglang_tensors_deduplicates_tied_parameters(
    mock_accelerator_backend_cls,
):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = backend
    model = nn.Module()
    shared = nn.Parameter(torch.randn(4, 3))
    model.first = shared
    model.second = shared

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert list(tensors) == ["first"]


def test_collect_sglang_tensors_includes_named_buffers(
    mock_accelerator_backend_cls,
):
    # capture_tensor_attrs promotes bare tensor assigns (e.g. the DeepSeek MLA
    # w_kc/w_vc) to non-persistent buffers; discovery must include
    # named_buffers so they register on both roles and transfer via RDMA.
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = backend
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(4, 3))
    model.register_buffer("w_kc", torch.randn(3, 2), persistent=False)

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert "weight" in tensors
    assert "w_kc" in tensors


def test_capture_then_collect_registers_bare_tensor_assign(
    mock_accelerator_backend_cls,
):
    # End-to-end of the Class H-direct fix: a bare tensor assign made under
    # capture_tensor_attrs (as the DeepSeek MLA mixin does self_attn.w_kc = t)
    # is promoted to a non-persistent buffer and then discovered by
    # discover_tensors' named_buffers() pass.
    from modelexpress.tensor_utils import capture_tensor_attrs

    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = backend
    model = nn.Module()
    model.self_attn = nn.Module()

    with capture_tensor_attrs(backend):
        model.self_attn.w_kc = torch.randn(3, 2)

    assert "w_kc" in dict(model.self_attn.named_buffers())
    assert "self_attn.w_kc" in adapter.discover_tensors(SimpleNamespace(model=model))


def test_sglang_adapter_discovery_uses_backend_predicate(
    monkeypatch,
    mock_accelerator_backend_cls,
):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    monkeypatch.setattr(
        "modelexpress.engines.sglang.adapter.accelerator_backend_for",
        lambda device: backend,
    )
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(4, 3))

    tensors = adapter.discover_tensors(SimpleNamespace(model=model))

    assert list(tensors) == ["weight"]



@pytest.mark.parametrize(
    "class_module,excluded",
    [
        ("sglang.srt.distributed.parallel_state", True),
        ("sglang.srt.distributed.device_communicators.custom_all_reduce", True),
        ("torch.distributed.distributed_c10d", True),
        ("torch.distributed", True),
        ("sglang.srt.layers.communication.muse_spark_finalize_workspace", True),
        ("sglang.srt.distributed_extra", False),
        ("sglang.srt.layers.quantization.fp8", False),
    ],
)
def test_sglang_discovery_keeps_distributed_state_local(
    mock_accelerator_backend_cls, class_module, excluded
):
    """Communicator state stays local; hidden quant tensors still transfer."""
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    model.quant = SimpleNamespace(scale=torch.ones(4))
    coordinator = type("GroupCoordinator", (), {"__module__": class_module})()
    epochs = torch.zeros(8, dtype=torch.int32)
    slab = torch.zeros(16)
    coordinator.ca_comm = SimpleNamespace(epochs=epochs, slab=slab)
    model.tp_group = coordinator

    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}

    assert model.quant.scale.data_ptr() in registered_ptrs
    for tensor in (epochs, slab):
        assert (tensor.data_ptr() in registered_ptrs) is not excluded
    assert coordinator.ca_comm.epochs is epochs
    assert coordinator.ca_comm.slab is slab


@pytest.mark.parametrize(
    "workspace_module,excluded",
    [
        ("sglang.srt.layers.communication.muse_spark_finalize_workspace", True),
        ("sglang.srt.layers.moe.fused_moe", False),
    ],
)
def test_sglang_discovery_keeps_aliased_communicator_state_local(
    mock_accelerator_backend_cls, workspace_module, excluded
):
    """A workspace holding views of ca_comm's tensors must not leak them."""
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    model.mlp = nn.Module()
    coordinator = type(
        "GroupCoordinator", (), {"__module__": "sglang.srt.distributed.parallel_state"}
    )()
    counter = torch.zeros(8, dtype=torch.int32)
    slab = torch.zeros(16)
    coordinator.ca_comm = SimpleNamespace(
        _push_counter=counter, _push_workspaces=[slab[:8], slab[8:]]
    )
    model.tp_group = coordinator
    workspace_cls = type(
        "FinalizePushWorkspace", (), {"__module__": workspace_module}
    )
    workspace = workspace_cls()
    workspace.communicator = coordinator.ca_comm
    workspace.counter = coordinator.ca_comm._push_counter
    workspace.peers = coordinator.ca_comm._push_workspaces
    model.mlp.finalize_ar_workspace = workspace

    registered = adapter.discover_tensors(LoadResult(value=model, model=model))
    registered_ptrs = {t.data_ptr() for t in registered.values()}

    for tensor in (counter, *workspace.peers):
        assert (tensor.data_ptr() in registered_ptrs) is not excluded
    assert workspace.counter is counter


@pytest.mark.parametrize(
    "workspace_module,workspace_name,derived",
    [
        ("sglang.kernels.jit.hc_comm_utils", "HcIpcWorkspace", False),
        ("sglang.kernels.jit.hc_comm_utils", "HcIpcWorkspace", True),
        ("sglang.kernels.jit.hc_collectives", "_NvlinkCollective", False),
        ("sglang.srt.layers.hc_combine_tp2", "Sm90HcAllReduceCombine", False),
    ],
)
@pytest.mark.parametrize("previously_adopted", [False, True])
def test_sglang_discovery_preserves_hc_runtime_state_during_transfer(
    mock_accelerator_backend_cls,
    workspace_module,
    workspace_name,
    derived,
    previously_adopted,
):
    from modelexpress.tensor_utils import adopt_hidden_tensors

    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    workspace_type = type(workspace_name, (), {"__module__": workspace_module})
    if derived:
        workspace_type = type(
            "CustomWorkspace", (workspace_type,), {"__module__": "custom_hc_backend"}
        )

    def make_model(pointer, epoch, weight):
        model = nn.Module()
        model.weight = nn.Parameter(torch.tensor([weight], dtype=torch.float32))
        model.register_buffer(
            "derived_indices",
            torch.tensor([weight], dtype=torch.int64),
            persistent=False,
        )
        workspace = workspace_type()
        workspace.ptrs = torch.tensor([pointer, pointer + 1], dtype=torch.int64)
        workspace.epochs = torch.tensor([epoch], dtype=torch.int64)
        # Expose an alias before the workspace to exercise discovery order.
        model.other_cache = SimpleNamespace(peer_addresses=workspace.ptrs[1:])
        model.hc_communication = (workspace,)
        if previously_adopted:
            adopt_hidden_tensors(model, backend)
        return model, workspace

    source, source_workspace = make_model(1000, 11, 7)
    target, target_workspace = make_model(2000, 22, 0)
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = backend
    source_tensors = adapter.discover_tensors(LoadResult(value=source, model=source))
    target_tensors = adapter.discover_tensors(LoadResult(value=target, model=target))

    assert set(source_tensors) == {"weight", "derived_indices"}
    assert set(target_tensors) == {"weight", "derived_indices"}
    with torch.no_grad():
        for name, tensor in source_tensors.items():
            target_tensors[name].copy_(tensor)

    assert target.weight.tolist() == [7.0]
    assert target.derived_indices.tolist() == [7]
    assert target_workspace.ptrs.tolist() == [2000, 2001]
    assert target_workspace.epochs.tolist() == [22]
    assert source_workspace.ptrs.tolist() == [1000, 1001]


def test_sglang_discovery_rejects_weight_overlapping_hc_runtime_state(
    mock_accelerator_backend_cls,
):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    workspace = type(
        "HcIpcWorkspace", (), {"__module__": "sglang.kernels.jit.hc_comm_utils"}
    )()
    workspace.ptrs = torch.tensor([2000, 2001])
    model = nn.Module()
    model.weight = nn.Parameter(workspace.ptrs, requires_grad=False)
    model.hc_communication = (workspace,)

    with pytest.raises(ValueError, match="overlaps local runtime state"):
        adapter.discover_tensors(LoadResult(value=model, model=model))


def test_sglang_discovery_preserves_hc_state_owned_only_by_tp_group(
    mock_accelerator_backend_cls,
):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    adapter.accelerator_backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    workspace = type(
        "HcIpcWorkspace", (), {"__module__": "sglang.kernels.jit.hc_comm_utils"}
    )()
    workspace.ptrs = torch.tensor([2000, 2001])
    workspace.epochs = torch.tensor([22])
    resources = type(
        "HcGroupResources", (), {"__module__": "sglang.srt.layers.hc_communication"}
    )()
    resources.backends = {("bf16", "ag"): workspace}
    group = type(
        "GroupCoordinator", (), {"__module__": "sglang.srt.distributed.parallel_state"}
    )()
    group._hc_resources = resources
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(4))
    model.tp_group = group
    model.register_buffer("_mx_previous_hc_ptrs", workspace.ptrs, persistent=False)
    model.other_cache = SimpleNamespace(addresses=workspace.ptrs[1:])

    tensors = adapter.discover_tensors(LoadResult(value=model, model=model))

    assert set(tensors) == {"weight"}
    assert workspace.ptrs.tolist() == [2000, 2001]
    assert workspace.epochs.tolist() == [22]


def test_sglang_adapter_post_load_delegates_to_child_module():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    class ChildModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_load_called = False

        def post_load_weights(self):
            self.post_load_called = True

    model = nn.Module()
    model.child = ChildModel()

    adapter._post_load_weights(SimpleNamespace(model=model))

    assert model.child.post_load_called


def test_sglang_adapter_post_load_prefers_top_level_hook():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    class TopLevelModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Module()
            self.child.post_load_called = False
            self.post_load_called = False

        def post_load_weights(self):
            self.post_load_called = True

    def child_post_load_weights():
        model.child.post_load_called = True

    model = TopLevelModel()
    model.child.post_load_weights = child_post_load_weights

    adapter._post_load_weights(SimpleNamespace(model=model))

    assert model.post_load_called
    assert not model.child.post_load_called


def _install_sglang_runai_loader_modules(monkeypatch, loader_cls, load_format):
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    configs_mod = ModuleType("sglang.srt.configs")
    load_config_mod = ModuleType("sglang.srt.configs.load_config")
    model_loader_mod = ModuleType("sglang.srt.model_loader")
    loader_mod = ModuleType("sglang.srt.model_loader.loader")

    load_config_mod.LoadFormat = load_format
    loader_mod.RunaiModelStreamerLoader = loader_cls

    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.configs", configs_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.configs.load_config",
        load_config_mod,
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader", model_loader_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader.loader", loader_mod)
    # The role-aware subclass binds this test's fake SGLang base at import time.
    monkeypatch.delitem(
        sys.modules,
        "modelexpress.engines.sglang.role_aware_streamer",
        raising=False,
    )


def test_sglang_adapter_uses_native_model_streamer_loader(monkeypatch):
    tensor = torch.randn(2, 2)
    loader_instance = MagicMock()
    loader_instance._get_all_weights.return_value = iter([("w", tensor)])
    loader_cls = MagicMock(return_value=loader_instance)
    load_format = SimpleNamespace(RUNAI_STREAMER="runai_streamer")
    _install_sglang_runai_loader_modules(monkeypatch, loader_cls, load_format)

    load_config = _load_config(model_loader_extra_config={"concurrency": 4})
    model_config = _model_config()
    adapter = SglangAdapter(
        load_config,
        model_config,
        _device_config(device="cuda:2", gpu_id=2),
    )
    model = nn.Linear(2, 2)

    weights = list(
        adapter.build_model_streamer_weight_iter(
            "az://models/deepseek-ai/DeepSeek-V3",
            model=model,
        )
    )

    stream_config = loader_cls.call_args.args[0]
    assert stream_config is not load_config
    assert stream_config.load_format == "runai_streamer"
    assert stream_config.model_loader_extra_config == {"concurrency": 4}
    stream_model_config = loader_instance._get_all_weights.call_args.args[0]
    assert stream_model_config is not model_config
    assert stream_model_config.model_weights == "az://models/deepseek-ai/DeepSeek-V3"
    assert loader_instance._get_all_weights.call_args.args[1] is model
    assert loader_instance.target_device_str == "cuda:2"
    assert weights == [("w", tensor)]


def test_qwen35_cold_load_selects_role_shards_before_streaming(monkeypatch, tmp_path):
    import json

    class Qwen3_5MoeForCausalLM(nn.Module):
        pass

    class Qwen3_5ForCausalLMMTP(nn.Module):
        pass

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {
            "model.layers.0.weight": "main.safetensors",
            "model.layers.1.weight": "mixed.safetensors",
            "mtp.fc.weight": "mixed.safetensors",
            "mtp.layers.0.weight": "draft.safetensors",
        }}),
        encoding="utf-8",
    )

    class FakeSglangStreamer:
        target_device_str = "cpu"

        def __init__(self, load_config):
            self.load_config = load_config

        def _prepare_weights(self, model_uri, revision):
            return model_uri, [
                str(tmp_path / name)
                for name in (
                    "main.safetensors", "mixed.safetensors", "draft.safetensors"
                )
            ]

        def _get_all_weights(self, model_config, model):
            _, files = self._prepare_weights(model_config.model_weights, None)
            return iter((os.path.basename(path), torch.tensor([1])) for path in files)

    _install_sglang_runai_loader_modules(
        monkeypatch, FakeSglangStreamer, SimpleNamespace(RUNAI_STREAMER="runai_streamer")
    )
    main = SglangAdapter(_load_config(), _model_config(), _device_config())
    draft = SglangAdapter(
        _load_config(), _model_config(is_draft_model=True), _device_config()
    )

    assert [name for name, _ in main.build_model_streamer_weight_iter(
        str(tmp_path), Qwen3_5MoeForCausalLM()
    )] == ["main.safetensors", "mixed.safetensors"]
    assert [name for name, _ in draft.build_model_streamer_weight_iter(
        str(tmp_path), Qwen3_5ForCausalLMMTP()
    )] == ["mixed.safetensors", "draft.safetensors"]


def test_qwen35_does_not_filter_unrelated_secondary_source(monkeypatch, tmp_path):
    import json

    class Qwen3_5MoeForCausalLM(nn.Module):
        pass

    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    primary.mkdir()
    secondary.mkdir()
    (primary / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {
                "model.layers.0.weight": "main.safetensors",
                "mtp.fc.weight": "draft.safetensors",
            }}
        ),
        encoding="utf-8",
    )
    (secondary / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {
                "model.layers.0.weight": "extra-main.safetensors",
                "mtp.fc.weight": "extra-draft.safetensors",
            }}
        ),
        encoding="utf-8",
    )

    class FakeSglangStreamer:
        target_device_str = "cpu"

        def __init__(self, load_config):
            self.load_config = load_config

        def _prepare_weights(self, uri, revision):
            names = (
                ("main.safetensors", "draft.safetensors")
                if uri == str(primary)
                else ("extra-main.safetensors", "extra-draft.safetensors")
            )
            return uri, [os.path.join(uri, name) for name in names]

        def _get_all_weights(self, model_config, model):
            for uri in (model_config.model_weights, str(secondary)):
                _, files = self._prepare_weights(uri, None)
                for file in files:
                    yield os.path.basename(file), torch.tensor([1])

    _install_sglang_runai_loader_modules(
        monkeypatch,
        FakeSglangStreamer,
        SimpleNamespace(RUNAI_STREAMER="runai_streamer"),
    )
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    assert [name for name, _ in adapter.build_model_streamer_weight_iter(
        str(primary), Qwen3_5MoeForCausalLM()
    )] == [
        "main.safetensors",
        "extra-main.safetensors",
        "extra-draft.safetensors",
    ]


def test_sglang_adapter_enables_distributed_model_streamer(monkeypatch):
    loader_instance = MagicMock()
    loader_instance._get_all_weights.return_value = iter([])
    loader_cls = MagicMock(return_value=loader_instance)
    load_format = SimpleNamespace(RUNAI_STREAMER="runai_streamer")
    _install_sglang_runai_loader_modules(monkeypatch, loader_cls, load_format)

    adapter = SglangAdapter(
        _load_config(model_loader_extra_config={"concurrency": 4}),
        _model_config(),
        _device_config(device="cuda:0", gpu_id=0),
    )

    with patch(
        "modelexpress.engines.sglang.adapter._get_parallel_size",
        return_value=8,
    ), patch.object(adapter, "is_cuda_alike", return_value=True), patch.dict(
        "os.environ", {"MX_MS_DISTRIBUTED": "1"}
    ):
        list(
            adapter.build_model_streamer_weight_iter(
                "s3://bucket/deepseek-ai/DeepSeek-V3",
                model=nn.Linear(2, 2),
            )
        )

    stream_config = loader_cls.call_args.args[0]
    assert stream_config.model_loader_extra_config == {
        "concurrency": 4,
        "distributed": True,
    }


def test_sglang_model_streamer_requires_initialized_model(monkeypatch):
    loader_cls = MagicMock()
    load_format = SimpleNamespace(RUNAI_STREAMER="runai_streamer")
    _install_sglang_runai_loader_modules(monkeypatch, loader_cls, load_format)

    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())

    try:
        list(adapter.build_model_streamer_weight_iter("s3://bucket/model"))
    except RuntimeError as exc:
        assert "requires result.model" in str(exc)
    else:
        raise AssertionError("Expected missing model to fail")


def test_sglang_retry_initializes_model_with_configured_dtype(monkeypatch):
    original_dtype = torch.get_default_dtype()
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    model_loader_mod = ModuleType("sglang.srt.model_loader")
    loader_mod = ModuleType("sglang.srt.model_loader.loader")
    model_loader_utils_mod = ModuleType("sglang.srt.model_loader.utils")
    observed_dtypes = []
    initial_model = nn.Linear(2, 2)
    initial_weight_ref = weakref.ref(initial_model.weight)

    @contextmanager
    def set_default_torch_dtype(dtype):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            yield
        finally:
            torch.set_default_dtype(previous_dtype)

    loader_mod._get_quantization_config = lambda *_: None

    def initialize_model(*_):
        assert initial_weight_ref() is None
        observed_dtypes.append(torch.get_default_dtype())
        return nn.Linear(2, 2)

    loader_mod._initialize_model = initialize_model
    model_loader_utils_mod.set_default_torch_dtype = set_default_torch_dtype
    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader", model_loader_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader.loader", loader_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_loader.utils",
        model_loader_utils_mod,
    )

    model_config = _model_config(dtype=torch.bfloat16)
    adapter = SglangAdapter(_load_config(), model_config, _device_config())
    result = LoadResult(
        value=initial_model,
        model=initial_model,
        publishable=True,
    )

    retried = adapter.reinit_for_retry(result)

    assert observed_dtypes == [torch.bfloat16]
    assert torch.get_default_dtype() == original_dtype
    assert retried.value is initial_model
    assert retried.model is initial_model
    assert list(initial_model.parameters())


def test_sglang_retry_failure_restores_envelope_and_original_error(monkeypatch):
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    model_loader_mod = ModuleType("sglang.srt.model_loader")
    loader_mod = ModuleType("sglang.srt.model_loader.loader")
    model_loader_utils_mod = ModuleType("sglang.srt.model_loader.utils")

    @contextmanager
    def set_default_torch_dtype(_dtype):
        yield

    failure = RuntimeError("fresh initialization failed")
    loader_mod._get_quantization_config = lambda *_: None
    loader_mod._initialize_model = MagicMock(side_effect=failure)
    model_loader_utils_mod.set_default_torch_dtype = set_default_torch_dtype
    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader", model_loader_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader.loader", loader_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_loader.utils",
        model_loader_utils_mod,
    )

    model = nn.Linear(2, 2)
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    result = LoadResult(value=model, model=model, metadata={"attempt": 1})

    with pytest.raises(RuntimeError) as exc:
        adapter.reinit_for_retry(result)

    assert exc.value is failure
    assert result.value is model
    assert result.model is model
    assert result.metadata == {"attempt": 1}
    assert model.__dict__ == {}


def test_sglang_retry_reuses_root_for_native_fallback(monkeypatch):
    sglang_mod = ModuleType("sglang")
    srt_mod = ModuleType("sglang.srt")
    model_loader_mod = ModuleType("sglang.srt.model_loader")
    loader_mod = ModuleType("sglang.srt.model_loader.loader")
    model_loader_utils_mod = ModuleType("sglang.srt.model_loader.utils")
    configs_mod = ModuleType("sglang.srt.configs")
    load_config_mod = ModuleType("sglang.srt.configs.load_config")

    @contextmanager
    def set_default_torch_dtype(_dtype):
        yield

    initial_model = nn.Linear(2, 2)
    initial_weight_ref = weakref.ref(initial_model.weight)
    native_roots = []

    loader_mod._get_quantization_config = lambda *_: None

    def initialize_model(*_):
        assert initial_weight_ref() is None
        return nn.Linear(2, 2)

    class DefaultModelLoader:
        def __init__(self, _load_config):
            pass

        def _get_all_weights(self, _model_config, model):
            native_roots.append(model)
            return iter([])

        @staticmethod
        def load_weights_and_postprocess(model, _weights, _target_device):
            model.weight.data.fill_(7)

    loader_mod._initialize_model = initialize_model
    loader_mod.DefaultModelLoader = DefaultModelLoader
    model_loader_utils_mod.set_default_torch_dtype = set_default_torch_dtype
    load_config_mod.LoadFormat = SimpleNamespace(AUTO="auto")
    monkeypatch.setitem(sys.modules, "sglang", sglang_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader", model_loader_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader.loader", loader_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_loader.utils",
        model_loader_utils_mod,
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.configs", configs_mod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.configs.load_config",
        load_config_mod,
    )

    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    result = LoadResult(value=initial_model, model=initial_model)

    retried = adapter.reinit_for_retry(result)
    loaded = adapter.load_via_native(retried)

    assert loaded.model is initial_model
    assert native_roots == [initial_model]
    assert torch.all(initial_model.weight == 7)


def test_mx_model_loader_delegates_to_shared_strategy_chain():
    model = nn.Linear(2, 2)
    loader = MxModelLoader(_load_config(modelexpress_transport="nixl"))

    with patch.object(
        MxModelLoader,
        "_load_model_via_nixl",
        return_value=model,
    ) as load_via_nixl:
        loaded = loader.load_model(
            model=model,
            model_config=_model_config(),
            device_config=_device_config(),
        )

    assert loaded is model
    load_via_nixl.assert_called_once_with(
        model=model,
        model_config=_model_config(),
        device_config=_device_config(),
    )


@pytest.mark.parametrize(
    ("ready_url", "health_gated"),
    [("", False), ("http://127.0.0.1:30000/health", True)],
)
def test_mx_model_loader_nixl_path_delegates_to_shared_strategy_chain(
    ready_url, health_gated
):
    model = nn.Linear(2, 2)
    loader = MxModelLoader(_load_config(modelexpress_transport="nixl"))

    with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ready_url}), patch(
        "modelexpress.engines.sglang.loader.run_load_strategy_chain",
        return_value=model,
    ) as run, patch(
        "modelexpress.engines.sglang.loader.install_sglang_cache_artifacts",
    ) as install_artifacts, patch(
        "modelexpress.engines.sglang.loader.schedule_sglang_cache_artifact_publish",
    ) as schedule_artifacts:
        loaded = loader._load_model_via_nixl(
            model=model,
            model_config=_model_config(),
            device_config=_device_config(),
        )

    assert loaded is model
    run.assert_called_once()
    assert run.call_args.args[0] is model
    ctx = run.call_args.args[1]
    assert ctx.adapter.__class__ is SglangAdapter
    assert ctx.identity.backend_framework == p2p_pb2.BACKEND_FRAMEWORK_SGLANG
    if health_gated:
        # Bound to ctx so the URL resolves against this worker's node_rank
        # and head address, so identity is not asserted.
        assert callable(ctx.source_ready_fn)
    else:
        assert ctx.source_ready_fn is None
    install_artifacts.assert_called_once_with(ctx)
    schedule_artifacts.assert_called_once_with(ctx)


def test_mx_model_loader_delegates_transfer_engine_transport_in_mx_package():
    model = nn.Linear(2, 2)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))

    with patch.object(
        MxModelLoader,
        "_load_model_via_transfer_engine",
        return_value=model,
    ) as load_via_transfer_engine:
        loaded = loader.load_model(
            model=model,
            model_config=_model_config(),
            device_config=_device_config(),
        )

    assert loaded is model
    load_via_transfer_engine.assert_called_once_with(
        model=model,
        model_config=_model_config(),
        device_config=_device_config(),
    )


def _transfer_ticket(*states):
    ticket = MagicMock()
    ticket.status = SimpleNamespace(name="COMPLETION_UNKNOWN")
    ticket.drained = False
    pending = iter(states)

    def drain(timeout_ms):
        assert timeout_ms == 1000
        state = next(pending)
        if isinstance(state, BaseException):
            raise state
        ticket.status = SimpleNamespace(name=state)
        ticket.drained = state != "COMPLETION_UNKNOWN"
        return ticket.status

    ticket.drain.side_effect = drain
    return ticket


@pytest.mark.parametrize("has_source", [True, False])
def test_transfer_engine_ticket_runtime_requirement_is_receive_only(has_source):
    engine = SimpleNamespace(register_memory=MagicMock(return_value=0))
    loader = MxModelLoader(_load_config(
        modelexpress_transport="transfer_engine",
        remote_instance_weight_loader_transfer_engine=engine,
        remote_instance_weight_loader_transfer_engine_session_id="target-session",
    ))
    model = nn.Linear(2, 2)
    adapter = MagicMock()
    adapter.load_via_native.return_value = LoadResult(value=model, model=model)
    adapter.discover_tensors.return_value = {"weight": model.weight}
    ctx = SimpleNamespace(
        global_rank=0,
        identity=SimpleNamespace(model_name="model"),
        adapter=adapter,
    )
    with patch(
        "modelexpress.engines.sglang.loader.build_sglang_load_context", return_value=ctx
    ), patch.object(
        loader, "_find_transfer_engine_source",
        return_value=SimpleNamespace() if has_source else None,
    ) as find_source, patch.object(
        loader, "_publish_transfer_engine_source", return_value=True
    ) as publish:
        if has_source:
            with pytest.raises(RuntimeError, match="0.3.14"):
                loader._load_model_via_transfer_engine(
                    model=model, model_config=_model_config(), device_config=_device_config()
                )
            engine.register_memory.assert_not_called()
            adapter.load_via_native.assert_not_called()
            adapter.discover_tensors.assert_not_called()
            publish.assert_not_called()
        else:
            loaded = loader._load_model_via_transfer_engine(
                model=model, model_config=_model_config(), device_config=_device_config()
            )
            assert loaded is model
            adapter.load_via_native.assert_called_once()
            engine.register_memory.assert_called_once_with(
                model.weight.data_ptr(), model.weight.numel() * model.weight.element_size()
            )
            publish.assert_called_once_with(
                ctx=ctx,
                session_id="target-session",
                weight_info={
                    "weight": (model.weight.data_ptr(), model.weight.numel(), model.weight.element_size())
                },
            )
    find_source.assert_called_once_with(ctx)
    adapter.before_rdma_receive.assert_not_called()


@pytest.mark.parametrize(
    ("drain_times", "warning_times"),
    [([1, 29, 30, 31, 59, 60, 90], [30, 60]), ([30], []), ([1], [])],
)
def test_transfer_engine_pending_warnings_are_periodic(
    drain_times, warning_times, caplog
):
    now = [100.0]
    ticket = _transfer_ticket(
        *(["COMPLETION_UNKNOWN"] * (len(drain_times) - 1)), "COMPLETED"
    )
    advance = ticket.drain.side_effect
    times = iter(drain_times)

    def drain(timeout_ms):
        now[0] = 100 + next(times)
        return advance(timeout_ms)

    ticket.drain.side_effect = drain
    with patch(
        "modelexpress.engines.sglang.loader.time.monotonic", side_effect=lambda: now[0]
    ), caplog.at_level("WARNING", logger=sglang_loader.logger.name):
        MxModelLoader._drain_transfer_engine_ticket(ticket, 7, 1024**3)

    warnings = [record for record in caplog.records if record.name == sglang_loader.logger.name]
    assert [record.getMessage() for record in warnings] == [
        f"[Worker 7] TransferEngine receive still pending after {elapsed:.1f}s "
        "(batch_bytes=1073741824); retaining registered buffers while draining"
        for elapsed in warning_times
    ]
    assert ticket.drained


@pytest.mark.parametrize(
    "failure", ["drained_failure", "later_batch", "submission_exception", "drain_exception", "interrupted", "validation"]
)
def test_transfer_engine_receive_failure_waits_for_safe_fallback(failure, monkeypatch):
    transfer_engine = MagicMock()
    transfer_engine.register_memory.return_value = 0

    def unregister(_addr):
        if failure != "validation":
            assert failed_ticket.drained
        return 0

    transfer_engine.unregister_memory.side_effect = unregister
    failed_ticket = _transfer_ticket("COMPLETION_UNKNOWN", "FAILED_DRAINED")
    if failure == "drain_exception":
        failed_ticket = _transfer_ticket("COMPLETION_UNKNOWN", RuntimeError("drain failed"))
    elif failure == "interrupted":
        failed_ticket = _transfer_ticket(KeyboardInterrupt())
    transfer_engine.submit_scatter_read.return_value = failed_ticket
    if failure == "submission_exception":
        transfer_engine.submit_scatter_read.side_effect = RuntimeError("submit failed")
    if failure == "later_batch":
        transfer_engine.submit_scatter_read.side_effect = [
            _transfer_ticket("COMPLETED"), failed_ticket
        ]
    load_config = _load_config(
        modelexpress_transport="transfer_engine",
        remote_instance_weight_loader_transfer_engine=transfer_engine,
        remote_instance_weight_loader_transfer_engine_session_id="target-session",
    )
    loader = MxModelLoader(load_config)
    initial_model = nn.Linear(2, 2)
    prepared_model = nn.Linear(2, 2)
    fresh_model = nn.Linear(2, 2)
    native_model = nn.Linear(2, 2)
    target_tensor = SimpleNamespace(
        data_ptr=lambda: 4104,
        numel=lambda: 6,
        element_size=lambda: 4,
        is_cuda=True,
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_snapshot",
        lambda: [{
            "address": 4096,
            "is_expandable": False,
            "blocks": [{"address": 4096, "size": 512, "state": "active_allocated"}],
        }],
    )
    native_tensor = torch.randn(3, 2)
    prepared_result = SimpleNamespace(value=prepared_model, model=prepared_model)
    fresh_result = SimpleNamespace(value=fresh_model, model=fresh_model)
    native_result = SimpleNamespace(value=native_model, model=native_model)
    adapter = MagicMock()
    adapter.before_rdma_receive.return_value = prepared_result
    adapter.discover_tensors.side_effect = [
        {"target": target_tensor},
        {"native": native_tensor},
    ]
    adapter.reinit_for_retry.return_value = fresh_result
    adapter.load_via_native.return_value = native_result
    ctx = SimpleNamespace(
        global_rank=0,
        identity=SimpleNamespace(model_name="model"),
        adapter=adapter,
        tensors={},
    )
    source_worker = p2p_pb2.WorkerMetadata(
        transfer_engine_session_id="source-session",
        tensors=[
            p2p_pb2.TensorDescriptor(
                name="target",
                addr=1234,
                size=(
                    target_tensor.numel() * target_tensor.element_size()
                    + (1 if failure == "validation" else 0)
                ),
            )
        ],
    )

    with patch(
        "modelexpress.engines.sglang.loader.build_sglang_load_context",
        return_value=ctx,
    ), patch.object(
        loader,
        "_find_transfer_engine_source",
        return_value=source_worker,
    ), patch.object(
        loader,
        "_publish_transfer_engine_source",
        return_value=True,
    ) as publish, patch.dict(
        sglang_loader._pending_transfer_engine_receives, clear=True
    ), patch(
        "modelexpress.engines.sglang.loader._TRANSFER_ENGINE_BATCH_BYTES", 8
    ):
        if failure in ("submission_exception", "drain_exception", "interrupted"):
            error = KeyboardInterrupt if failure == "interrupted" else RuntimeError
            with pytest.raises(error):
                loader._load_model_via_transfer_engine(
                    model=initial_model,
                    model_config=_model_config(),
                    device_config=_device_config(),
                )
            assert list(sglang_loader._pending_transfer_engine_receives.values()) == [
                (None if failure == "submission_exception" else failed_ticket,
                 transfer_engine, {"target": target_tensor})
            ]
            transfer_engine.unregister_memory.assert_not_called()
            adapter.reinit_for_retry.assert_not_called()
            adapter.load_via_native.assert_not_called()
            publish.assert_not_called()
            return
        loaded = loader._load_model_via_transfer_engine(
            model=initial_model,
            model_config=_model_config(),
            device_config=_device_config(),
        )
        assert not sglang_loader._pending_transfer_engine_receives

    if failure == "validation":
        transfer_engine.submit_scatter_read.assert_not_called()
    else:
        assert transfer_engine.submit_scatter_read.call_count == (
            2 if failure == "later_batch" else 1
        )
        assert failed_ticket.drained
        assert failed_ticket.drain.call_count == 2
    assert loaded is native_model
    transfer_engine.unregister_memory.assert_called_once_with(4096)
    adapter.reinit_for_retry.assert_called_once_with(prepared_result)
    adapter.load_via_native.assert_called_once_with(fresh_result)
    publish.assert_called_once()
    assert publish.call_args.kwargs["weight_info"] == {
        "native": (native_tensor.data_ptr(), native_tensor.numel(), native_tensor.element_size())
    }


def test_transfer_engine_source_registration_failure_keeps_native_model():
    transfer_engine = MagicMock()
    transfer_engine.register_memory.side_effect = [0, -1]
    load_config = _load_config(
        modelexpress_transport="transfer_engine",
        remote_instance_weight_loader_transfer_engine=transfer_engine,
        remote_instance_weight_loader_transfer_engine_session_id="source-session",
    )
    loader = MxModelLoader(load_config)
    initial_model = nn.Linear(2, 2)
    native_model = nn.Linear(2, 2)
    first = torch.randn(2, 3)
    second = torch.randn(3, 2)
    native_result = SimpleNamespace(value=native_model, model=native_model)
    adapter = MagicMock()
    adapter.load_via_native.return_value = native_result
    adapter.discover_tensors.return_value = {"first": first, "second": second}
    ctx = SimpleNamespace(
        global_rank=0,
        identity=SimpleNamespace(model_name="model"),
        adapter=adapter,
        tensors={},
    )

    with patch(
        "modelexpress.engines.sglang.loader.build_sglang_load_context",
        return_value=ctx,
    ), patch.object(
        loader,
        "_find_transfer_engine_source",
        return_value=None,
    ), patch.object(
        loader,
        "_publish_transfer_engine_source",
    ) as publish:
        loaded = loader._load_model_via_transfer_engine(
            model=initial_model,
            model_config=_model_config(),
            device_config=_device_config(),
        )

    assert loaded is native_model
    transfer_engine.unregister_memory.assert_called_once_with(first.data_ptr())
    adapter.reinit_for_retry.assert_not_called()
    adapter.load_via_native.assert_called_once()
    publish.assert_not_called()


def test_mx_model_loader_rejects_unknown_transport_in_mx_package():
    loader = MxModelLoader(_load_config(modelexpress_transport="unknown"))

    try:
        loader.load_model(
            model=nn.Linear(2, 2),
            model_config=_model_config(),
            device_config=_device_config(),
        )
    except ValueError as exc:
        assert "unknown" in str(exc)
    else:
        raise AssertionError("Expected unsupported transport to fail")


def test_transfer_engine_registers_discovered_tensor_map():
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    tensor = torch.randn(2, 3)
    empty = torch.empty(0)
    calls = []

    class FakeTransferEngine:
        def register_memory(self, addr, size):
            calls.append((addr, size))
            return 0

    weight_info, registered_ptrs = loader._register_transfer_engine_tensors(
        {"weight.__storage": tensor, "empty": empty},
        FakeTransferEngine(),
    )

    assert calls == [(tensor.data_ptr(), tensor.numel() * tensor.element_size())]
    assert registered_ptrs == {tensor.data_ptr()}
    assert weight_info == {
        "weight.__storage": (
            tensor.data_ptr(),
            tensor.numel(),
            tensor.element_size(),
        ),
        "empty": (empty.data_ptr(), empty.numel(), empty.element_size()),
    }


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([], []),
        ([(100, 200, 0)], []),
        (
            [(100, 200, 8), (300, 400, 8)],
            [[(100, 200, 8)], [(300, 400, 8)]],
        ),
        (
            [(100, 200, 18)],
            [[(100, 200, 8)], [(108, 208, 8)], [(116, 216, 2)]],
        ),
        (
            [(100, 200, 6), (900, 900, 0), (300, 400, 18), (500, 600, 2)],
            [
                [(100, 200, 6), (300, 400, 2)],
                [(302, 402, 8)],
                [(310, 410, 8)],
                [(500, 600, 2)],
            ],
        ),
    ],
)
def test_receive_batches_preserve_byte_ranges(ranges, expected):
    assert list(sglang_loader._iter_receive_batches(iter(ranges), 8)) == expected


@pytest.mark.parametrize("valid_manifest", [True, False])
def test_transfer_engine_receive_bounds_batches_and_validates_manifest(valid_manifest):
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    source_tensors = {
        "a": torch.arange(3, dtype=torch.int16),
        "b": torch.arange(9, dtype=torch.int16) + 10,
        "c": torch.tensor([42], dtype=torch.int16),
    }
    targets = {name: torch.zeros_like(tensor) for name, tensor in source_tensors.items()}
    source_worker = p2p_pb2.WorkerMetadata(
        transfer_engine_session_id="te-session",
        tensors=[
            p2p_pb2.TensorDescriptor(
                name=name,
                addr=tensor.data_ptr(),
                size=(
                    tensor.numel() * tensor.element_size()
                    + (1 if name == "c" and not valid_manifest else 0)
                ),
            )
            for name, tensor in source_tensors.items()
        ],
    )

    def receive(session, local, local_sizes, remote, remote_sizes, local_offsets, remote_offsets, lengths):
        assert session == "te-session"
        assert local_sizes == remote_sizes == [sizes[0] for sizes in lengths]
        assert local_offsets == remote_offsets == [[0] for _ in lengths]
        assert sum(local_sizes) <= 8
        ticket = _transfer_ticket("COMPLETION_UNKNOWN", "COMPLETED")
        advance = ticket.drain.side_effect

        def drain(timeout_ms):
            assert not transfer_engine.unregister_memory.called
            assert len(sglang_loader._pending_transfer_engine_receives) == 1
            status = advance(timeout_ms)
            if ticket.drained:
                for destination, source, size in zip(local, remote, local_sizes):
                    ctypes.memmove(destination, source, size)
            return status

        ticket.drain.side_effect = drain
        return ticket

    transfer_engine = MagicMock()
    transfer_engine.submit_scatter_read.side_effect = receive
    with patch(
        "modelexpress.engines.sglang.loader._TRANSFER_ENGINE_BATCH_BYTES",
        8,
    ):
        if not valid_manifest:
            with pytest.raises(RuntimeError, match="size mismatch"):
                loader._receive_via_transfer_engine(
                    targets, transfer_engine, source_worker, SimpleNamespace(global_rank=0)
                )
            transfer_engine.submit_scatter_read.assert_not_called()
            return
        loader._receive_via_transfer_engine(
            targets, transfer_engine, source_worker, SimpleNamespace(global_rank=0)
        )

    assert transfer_engine.submit_scatter_read.call_count == 4
    for name, tensor in targets.items():
        torch.testing.assert_close(tensor, source_tensors[name])


def test_transfer_engine_receive_uses_discovered_tensor_map():
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    tensor = torch.randn(2, 3)
    empty = torch.empty(0)
    ctx = SimpleNamespace(global_rank=0)
    transferred = {}
    source_worker = p2p_pb2.WorkerMetadata(
        transfer_engine_session_id="te-session",
        tensors=[
            p2p_pb2.TensorDescriptor(
                name="weight.__storage",
                addr=1234,
                size=tensor.numel() * tensor.element_size(),
                device_id=0,
            ),
            p2p_pb2.TensorDescriptor(name="empty", addr=0, size=0, device_id=0),
        ],
    )

    class FakeTransferEngine:
        def submit_scatter_read(
            self, session_id, client_ptr_list, client_len_list,
            seed_ptr_list, seed_len_list, local_offsets, remote_offsets, lengths,
        ):
            assert seed_len_list == client_len_list
            assert local_offsets == remote_offsets == [[0]]
            assert lengths == [[client_len_list[0]]]
            transferred["session_id"] = session_id
            transferred["client_ptr_list"] = client_ptr_list
            transferred["seed_ptr_list"] = seed_ptr_list
            transferred["client_len_list"] = client_len_list
            return _transfer_ticket("COMPLETED")

    loader._receive_via_transfer_engine(
        {"weight.__storage": tensor, "empty": empty},
        FakeTransferEngine(),
        source_worker,
        ctx,
    )

    assert transferred == {
        "session_id": "te-session",
        "client_ptr_list": [tensor.data_ptr()],
        "seed_ptr_list": [1234],
        "client_len_list": [tensor.numel() * tensor.element_size()],
    }


@pytest.mark.parametrize(
    ("ready_url", "health_gated"),
    [("", False), ("http://127.0.0.1:30000/health", True)],
)
def test_transfer_engine_publish_starts_non_nixl_heartbeat(
    ready_url, health_gated
):
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = SimpleNamespace(
        global_rank=9,
        worker_rank=3,
        worker_id="worker-id",
        device_id=1,
        tensors={"weight": torch.zeros(4, dtype=torch.float16)},
        identity=p2p_pb2.SourceIdentity(model_name="sglang-model"),
        mx_client=SimpleNamespace(),
        accelerator_backend=SimpleNamespace(name="cuda"),
    )
    published = {}

    def publish_metadata(identity, worker, worker_id):
        published["identity"] = identity
        published["worker"] = worker
        published["worker_id"] = worker_id
        return "mx-source-id"

    def update_status(**kwargs):
        published["status"] = kwargs
        return True

    ctx.mx_client.publish_metadata = publish_metadata
    ctx.mx_client.update_status = update_status

    class FakePublisher:
        def __init__(self, **kwargs):
            published["heartbeat"] = kwargs

        def start(self):
            published["heartbeat_started"] = True

    with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ready_url}), patch(
        "modelexpress.engines.sglang.loader.PublisherThread",
        FakePublisher,
    ):
        published_ok = loader._publish_transfer_engine_source(
            ctx=ctx,
            session_id="te-session",
            weight_info={"weight": (1000, 4, 2)},
        )

    assert published_ok
    assert "identity" not in published
    assert "status" not in published
    assert published["heartbeat"]["nixl_manager"] is None
    assert callable(published["heartbeat"]["publish_fn"])
    if health_gated:
        assert callable(published["heartbeat"]["ready_fn"])
    else:
        assert published["heartbeat"]["ready_fn"] is None
    assert published["heartbeat_started"]

    mx_source_id = published["heartbeat"]["publish_fn"]()

    assert mx_source_id == "mx-source-id"
    assert published["worker"].transfer_engine_session_id == "te-session"
    assert published["worker"].accelerator == "cuda"
    assert "status" not in published


def test_transfer_engine_publish_failure_is_deferred_to_publisher():
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = SimpleNamespace(
        global_rank=9,
        worker_rank=3,
        worker_id="worker-id",
        device_id=1,
        tensors={"weight": torch.zeros(4, dtype=torch.float16)},
        identity=p2p_pb2.SourceIdentity(model_name="sglang-model"),
        accelerator_backend=SimpleNamespace(name="cuda"),
        mx_client=SimpleNamespace(
            publish_metadata=lambda *args: (_ for _ in ()).throw(
                RuntimeError("metadata down")
            )
        ),
    )

    scheduled = {}

    class FakePublisher:
        def __init__(self, **kwargs):
            scheduled.update(kwargs)

        def start(self):
            pass

    with patch(
        "modelexpress.engines.sglang.loader.PublisherThread",
        FakePublisher,
    ):
        assert loader._publish_transfer_engine_source(
            ctx=ctx,
            session_id="te-session",
            weight_info={"weight": (1000, 4, 2)},
        )

    with pytest.raises(RuntimeError, match="metadata down"):
        scheduled["publish_fn"]()


# ---------------------------------------------------------------------------
# _find_transfer_engine_source: source-selector wiring
# ---------------------------------------------------------------------------


def _te_ref(sid, wid, rank=0):
    return p2p_pb2.SourceInstanceRef(
        mx_source_id=sid, worker_id=wid, model_name="m", worker_rank=rank
    )


def _te_ctx(instances):
    ctx = SimpleNamespace()
    ctx.global_rank = 0
    ctx.worker_rank = 0
    ctx.worker_id = "tgt-0"
    ctx.identity = SimpleNamespace(model_name="m")
    ctx.mx_client = MagicMock()
    ctx.mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(
        instances=instances
    )
    return ctx


def _te_meta(found=True, transfer_engine=False):
    if not found:
        return SimpleNamespace(found=False, worker=None)
    worker = (
        p2p_pb2.WorkerMetadata(worker_rank=0, transfer_engine_session_id="te")
        if transfer_engine
        else p2p_pb2.WorkerMetadata(worker_rank=0)
    )
    return SimpleNamespace(found=True, worker=worker)


def test_te_find_source_filters_rank_and_returns_transfer_engine(monkeypatch):
    monkeypatch.delenv("MX_P2P_SOURCE_SELECTOR", raising=False)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx(
        [
            _te_ref("s0aaaaaaaaaaaaaa", "w0", rank=0),
            _te_ref("s1aaaaaaaaaaaaaa", "w1", rank=1),  # wrong rank -> filtered out
            _te_ref("s2aaaaaaaaaaaaaa", "w2", rank=0),
        ]
    )
    ctx.mx_client.get_metadata.side_effect = lambda mx_source_id, worker_id: _te_meta(
        transfer_engine=(worker_id == "w2")
    )

    worker = loader._find_transfer_engine_source(ctx)
    assert worker is not None
    assert worker.WhichOneof("backend_metadata") == "transfer_engine_session_id"
    queried = {c.kwargs["worker_id"] for c in ctx.mx_client.get_metadata.call_args_list}
    assert "w1" not in queried  # rank-mismatched source never queried


def test_te_find_source_iterates_in_selector_order_and_none_when_no_match(monkeypatch):
    class _ReverseSelector:
        name = "reverse"

        def order(self, candidates, context):
            return list(reversed(candidates))

    monkeypatch.setattr(
        "modelexpress.engines.sglang.loader.get_configured_selector",
        lambda: _ReverseSelector(),
    )
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx([_te_ref(f"s{i}aaaaaaaaaaaaaa", f"w{i}", rank=0) for i in range(3)])
    ctx.mx_client.get_metadata.side_effect = lambda mx_source_id, worker_id: _te_meta(
        transfer_engine=False
    )

    # No transfer_engine source -> None, and iteration follows the selector order.
    assert loader._find_transfer_engine_source(ctx) is None
    order = [c.kwargs["worker_id"] for c in ctx.mx_client.get_metadata.call_args_list]
    assert order == ["w2", "w1", "w0"]


def test_te_find_source_required_zone_never_queries_other_zones(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(tmp_path / "absent"))
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"zone": "az1"}')
    monkeypatch.delenv("MX_P2P_TOPOLOGY_ENFORCEMENT", raising=False)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    far = _te_ref("s0aaaaaaaaaaaaaa", "far")
    far.topology["zone"] = "az2"
    near = _te_ref("s1aaaaaaaaaaaaaa", "near")
    near.topology["zone"] = "az1"
    ctx = _te_ctx([far, near])
    ctx.mx_client.get_metadata.side_effect = lambda mx_source_id, worker_id: _te_meta(
        transfer_engine=True
    )

    assert loader._find_transfer_engine_source(ctx) is not None
    queried = [c.kwargs["worker_id"] for c in ctx.mx_client.get_metadata.call_args_list]
    assert queried == ["near"]


def test_te_find_source_required_zone_unknown_locally_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(tmp_path / "absent"))
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", "{}")
    monkeypatch.setattr("modelexpress.topology.DOMAIN_WAIT_TIMEOUT_S", 0.0)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx([_te_ref("s0aaaaaaaaaaaaaa", "w0")])

    assert loader._find_transfer_engine_source(ctx) is None
    ctx.mx_client.list_sources.assert_not_called()


def test_te_find_source_empty_emits_topology_stage_only_with_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(tmp_path / "absent"))
    m = MagicMock()
    monkeypatch.setattr("modelexpress.engines.sglang.loader.selection_metrics", m)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))

    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    assert loader._find_transfer_engine_source(_te_ctx([])) is None
    assert {c.args[1] for c in m.observe_candidates.call_args_list} == {"listed", "rank_matched"}

    m.reset_mock()
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"zone": "az1"}')
    assert loader._find_transfer_engine_source(_te_ctx([])) is None
    observed = {c.args[1]: c.args[2] for c in m.observe_candidates.call_args_list}
    assert observed == {"listed": 0, "rank_matched": 0, "topology_matched": 0}


def test_te_find_source_skips_not_found(monkeypatch):
    # Force identity order so w0 (not-found) is queried first and the
    # `if not metadata.found: continue` branch is actually exercised.
    class _IdentitySelector:
        name = "identity"

        def order(self, candidates, context):
            return list(candidates)

    monkeypatch.setattr(
        "modelexpress.engines.sglang.loader.get_configured_selector",
        lambda: _IdentitySelector(),
    )
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx(
        [_te_ref("s0aaaaaaaaaaaaaa", "w0"), _te_ref("s1aaaaaaaaaaaaaa", "w1")]
    )
    ctx.mx_client.get_metadata.side_effect = lambda mx_source_id, worker_id: _te_meta(
        found=(worker_id == "w1"), transfer_engine=(worker_id == "w1")
    )
    worker = loader._find_transfer_engine_source(ctx)
    assert worker is not None
    assert worker.WhichOneof("backend_metadata") == "transfer_engine_session_id"
    assert [
        c.kwargs["worker_id"] for c in ctx.mx_client.get_metadata.call_args_list
    ] == ["w0", "w1"]


# ---------------------------------------------------------------------------
# TransferEngine source discovery -> selection metrics
#
# This transport bypasses LoadStrategyChain and RdmaStrategy, so the D8
# instrumentation added to RdmaStrategy._find_source_instances does not reach
# it. Without its own recording, a mooncake/transfer_engine pod exports
# mx_build_info and nothing else in every state, and a metadata-backend outage
# is indistinguishable from a cluster that has published no peers.
# ---------------------------------------------------------------------------


def _patched_te_metrics(monkeypatch):
    m = MagicMock()
    monkeypatch.setattr("modelexpress.engines.sglang.loader.selection_metrics", m)
    return m


def test_te_find_source_records_a_list_sources_error(monkeypatch):
    m = _patched_te_metrics(monkeypatch)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx([])
    ctx.mx_client.list_sources.side_effect = RuntimeError("grpc down")

    assert loader._find_transfer_engine_source(ctx) is None

    assert m.record_list_sources.call_args.args[1] == "error"


def test_te_find_source_records_a_zero_funnel_when_no_peers(monkeypatch):
    m = _patched_te_metrics(monkeypatch)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))

    assert loader._find_transfer_engine_source(_te_ctx([])) is None

    assert m.record_list_sources.call_args.args[1] == "empty"
    observed = {
        call.args[1]: call.args[2] for call in m.observe_candidates.call_args_list
    }
    assert observed == {"listed": 0, "rank_matched": 0}


def test_te_find_source_records_the_funnel_on_success(monkeypatch):
    m = _patched_te_metrics(monkeypatch)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    ctx = _te_ctx(
        [_te_ref("s0aaaaaaaaaaaaaa", "w0"), _te_ref("s1aaaaaaaaaaaaaa", "w1")]
    )

    loader._find_transfer_engine_source(ctx)

    assert m.record_list_sources.call_args.args[1] == "ok"
    observed = {
        call.args[1]: call.args[2] for call in m.observe_candidates.call_args_list
    }
    assert observed["listed"] == 2


# ---------------------------------------------------------------------------
# Speculative draft (MTP / NextN) second load on the same worker
# ---------------------------------------------------------------------------


@pytest.fixture
def _clean_sglang_registries():
    from modelexpress.engines.sglang import loader as loader_mod

    yield loader_mod
    for registry in (
        loader_mod._tensor_registry,
        loader_mod._nixl_managers,
        loader_mod._loader_registry,
        loader_mod._draft_publication_gates,
    ):
        registry.clear()


def _run_nixl_pass(
    model_config, chain, *, ready_url="", expects_draft=False, model=None
):
    loader = MxModelLoader(_load_config(modelexpress_transport="nixl"))
    captured = {}

    def run(model, ctx):
        captured["ctx"] = ctx
        return chain(model, ctx)

    with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ready_url}), patch(
        "modelexpress.engines.sglang.loader.run_load_strategy_chain",
        side_effect=run,
    ), patch(
        "modelexpress.engines.sglang.loader.install_sglang_cache_artifacts",
    ) as install, patch(
        "modelexpress.engines.sglang.loader.schedule_sglang_cache_artifact_publish",
    ) as schedule, patch(
        "modelexpress.engines.sglang.loader._speculative_server_args",
        return_value=(
            SimpleNamespace(speculative_algorithm="NEXTN") if expects_draft else None
        ),
    ):
        loader.load_model(
            model=model if model is not None else nn.Linear(2, 2),
            model_config=model_config,
            device_config=_device_config(),
        )
    return loader, captured["ctx"], install, schedule


class Qwen3_5MoeForCausalLM(nn.Module):
    pass


class Qwen3_5ForCausalLMMTP(nn.Module):
    pass


def _target_chain(manager, tensors):
    def chain(model, ctx):
        ctx.nixl_manager = manager
        ctx.tensors = tensors
        return model

    return chain


@pytest.mark.parametrize("disable_draft_p2p", [None, "0", "1"])
def test_sglang_draft_adopts_main_agent_and_extends_registry(
    _clean_sglang_registries, monkeypatch, disable_draft_p2p,
):
    if disable_draft_p2p is None:
        monkeypatch.delenv("MX_DISABLE_DRAFT_P2P", raising=False)
    else:
        monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", disable_draft_p2p)
    enabled = disable_draft_p2p != "1"
    loader_mod = _clean_sglang_registries
    manager = MagicMock()
    target_weight = torch.zeros(1)
    with patch(
        "modelexpress.engines.sglang.loader._sglang_version", return_value="0.5.16"
    ):
        main_loader, main_ctx, _, _ = _run_nixl_pass(
            _model_config(),
            _target_chain(manager, {"target.weight": target_weight}),
            model=Qwen3_5MoeForCausalLM(), expects_draft=True,
        )
    assert main_ctx.p2p_role == "main"

    draft_weight = torch.zeros(1)

    def draft_chain(model, ctx):
        if not enabled:
            assert ctx.p2p_enabled is False
            assert ctx.shared_nixl_manager is None
            return model
        # Registration adopts the shared agent (see register_tensors).
        assert ctx.shared_nixl_manager is manager
        assert ctx.draft_tensor_namespace.startswith("mx_draft::")
        assert ctx.draft_tensor_namespace != "mx_draft::"
        ctx.nixl_manager = ctx.shared_nixl_manager
        ctx.tensors = {ctx.draft_tensor_namespace + "model.layers.0.w": draft_weight}
        ctx.draft_published = True
        return model

    with patch(
        "modelexpress.engines.sglang.loader._sglang_version", return_value="0.5.16"
    ):
        draft_loader, draft_ctx, install, schedule = _run_nixl_pass(
            _model_config(is_draft_model=True), draft_chain,
            model=Qwen3_5ForCausalLMMTP(),
        )

    assert draft_ctx.p2p_role == "draft"
    assert main_ctx.p2p_enabled is True
    assert draft_ctx.p2p_enabled is enabled
    if enabled:
        assert main_ctx.source_ready_fn()
    else:
        assert main_ctx.source_ready_fn is None
    install.assert_not_called()
    schedule.assert_not_called()
    assert loader_mod._loader_registry[0] is main_loader
    assert loader_mod._nixl_managers[0] is manager
    assert loader_mod._tensor_registry[0] is main_ctx.tensors
    expected = {"target.weight": target_weight}
    if enabled:
        expected[draft_ctx.draft_tensor_namespace + "model.layers.0.w"] = draft_weight
    assert loader_mod._tensor_registry[0] == expected
    assert main_loader.tensors is main_ctx.tensors
    assert draft_loader._ctx is None


@pytest.mark.parametrize(
    ("main_class", "draft_class", "layer"),
    [
        ("DeepseekV32ForCausalLM", "DeepseekV3ForCausalLMNextN", 61),
        ("Glm4MoeForCausalLM", "Glm4MoeForCausalLMNextN", 92),
        ("GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN", 78),
    ],
)
def test_sglang_nextn_draft_reuses_main_nixl_agent(
    _clean_sglang_registries, main_class, draft_class, layer
):
    def model_for(name):
        model_type = type(name, (nn.Module,), {})
        model = model_type()
        model.config = SimpleNamespace(
            num_hidden_layers=layer, num_nextn_predict_layers=1
        )
        return model

    manager = MagicMock()
    with patch(
        "modelexpress.engines.sglang.loader._sglang_version", return_value="0.5.16"
    ):
        _run_nixl_pass(
            _model_config(), _target_chain(manager, {"main.weight": torch.zeros(1)}),
            model=model_for(main_class),
        )

        def draft_chain(model, ctx):
            assert ctx.shared_nixl_manager is manager
            assert ctx.draft_tensor_namespace.startswith("mx_draft::")
            ctx.nixl_manager = manager
            ctx.draft_published = True
            return model

        _, draft_ctx, _, _ = _run_nixl_pass(
            _model_config(is_draft_model=True),
            draft_chain,
            model=model_for(draft_class),
        )
    assert draft_ctx.p2p_enabled is True
    assert draft_ctx.p2p_role == "draft"


def test_sglang_unknown_draft_uses_storage_fallback_not_unsafe_peer(
    _clean_sglang_registries,
):
    _run_nixl_pass(
        _model_config(),
        _target_chain(MagicMock(), {"target.weight": torch.zeros(1)}),
    )
    _, draft_ctx, _, _ = _run_nixl_pass(
        _model_config(is_draft_model=True), lambda model, ctx: model
    )

    assert draft_ctx.p2p_enabled is False


def test_sglang_draft_with_other_identity_stays_out_of_p2p(
    _clean_sglang_registries, monkeypatch,
):
    monkeypatch.setenv("MX_MODEL_URI", "s3://main/weights")
    loader_mod = _clean_sglang_registries
    _run_nixl_pass(
        _model_config(),
        _target_chain(MagicMock(), {"target.weight": torch.zeros(1)}),
    )

    _, draft_ctx, _, _ = _run_nixl_pass(
        _model_config(model_path="org/eagle-head", is_draft_model=True),
        lambda model, ctx: model,
    )

    from modelexpress.load_strategy.model_streamer_strategy import _resolve_model_uri
    assert _resolve_model_uri(draft_ctx) == "org/eagle-head"
    assert draft_ctx.p2p_enabled is False
    assert draft_ctx.shared_nixl_manager is None
    assert set(loader_mod._tensor_registry[0]) == {"target.weight"}


def test_sglang_draft_register_never_binds_a_second_port(monkeypatch):
    from modelexpress.load_strategy.base import register_tensors

    shared = MagicMock()
    shared.tensor_descriptors = [MagicMock()]
    ctx = build_sglang_load_context(
        _load_config(),
        _model_config(is_draft_model=True),
        _device_config(),
    )
    ctx.p2p_role = "draft"
    ctx.shared_nixl_manager = shared
    ctx.adapter = MagicMock()
    ctx.adapter.discover_tensors.return_value = {"w": torch.zeros(4)}
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:8001")
    with patch(
        "modelexpress.load_strategy.base.is_nixl_available", return_value=True
    ), patch("modelexpress.load_strategy.base._init_nixl_manager") as init:
        register_tensors(nn.Module(), ctx)

    init.assert_not_called()
    assert ctx.nixl_manager is shared
    shared.register_additional_tensors.assert_called_once_with(ctx.tensors)
    assert list(ctx.tensors) == ["mx_draft::w"]
    shared.register_arena.assert_not_called()


def test_sglang_draft_registration_and_receive_use_only_matching_namespace(
    monkeypatch,
):
    from modelexpress.load_strategy.base import register_tensors
    from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
    from modelexpress.nixl_transfer import TensorDescriptor

    ctx = build_sglang_load_context(
        _load_config(), _model_config(is_draft_model=True), _device_config()
    )
    ctx.p2p_role = "draft"
    ctx.draft_tensor_namespace = "mx_draft::compatible::"
    ctx.shared_nixl_manager = MagicMock()
    ctx.adapter = MagicMock()
    ctx.adapter.discover_tensors.return_value = {"w": torch.ones(1)}
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:8001")
    with patch("modelexpress.load_strategy.base.is_nixl_available", return_value=True):
        register_tensors(nn.Module(), ctx)

    assert list(ctx.tensors) == ["mx_draft::compatible::w"]
    manifest = [
        TensorDescriptor("mx_draft::other::w", 1, 4, 0, "torch.float32"),
        TensorDescriptor("mx_draft::compatible::w", 2, 4, 0, "torch.float32"),
    ]
    assert [
        tensor.name for tensor in RdmaStrategy._scope_source_tensors(ctx, manifest)
    ] == ["mx_draft::compatible::w"]


def test_sglang_main_publication_waits_for_draft_pass(
    _clean_sglang_registries, monkeypatch
):
    monkeypatch.setattr(
        "modelexpress.engines.sglang.loader._sglang_version", lambda: "0.5.16"
    )
    loader_mod = _clean_sglang_registries
    manager = MagicMock()
    _, main_ctx, _, _ = _run_nixl_pass(
        _model_config(),
        _target_chain(manager, {"target.weight": torch.zeros(1)}),
        expects_draft=True, model=Qwen3_5MoeForCausalLM(),
    )
    assert callable(main_ctx.source_ready_fn)
    assert main_ctx.source_ready_fn() is False

    def draft_chain(model, ctx):
        assert main_ctx.source_ready_fn() is False
        ctx.nixl_manager = ctx.shared_nixl_manager
        ctx.tensors = {"mx_draft::w": torch.zeros(1)}
        ctx.draft_published = True
        return model

    _run_nixl_pass(
        _model_config(is_draft_model=True), draft_chain, model=Qwen3_5ForCausalLMMTP()
    )

    assert main_ctx.source_ready_fn() is True
    assert 0 not in loader_mod._draft_publication_gates


def test_sglang_qwen35_draft_failure_keeps_main_publication_hidden(
    _clean_sglang_registries, monkeypatch,
):
    monkeypatch.setattr(
        "modelexpress.engines.sglang.loader._sglang_version", lambda: "0.5.16"
    )
    loader = MxModelLoader(_load_config(modelexpress_transport="nixl"))
    with patch.dict(os.environ, {"MX_ARTIFACT_READY_URL": ""}), patch(
        "modelexpress.engines.sglang.loader.run_load_strategy_chain",
        side_effect=_target_chain(MagicMock(), {"target.weight": torch.zeros(1)}),
    ), patch("modelexpress.engines.sglang.loader._expects_draft_pass", return_value=True), patch(
        "modelexpress.engines.sglang.loader.install_sglang_cache_artifacts"
    ), patch("modelexpress.engines.sglang.loader.schedule_sglang_cache_artifact_publish"):
        loader.load_model(
            model=Qwen3_5MoeForCausalLM(),
            model_config=_model_config(),
            device_config=_device_config(),
        )
    main_ctx = loader._ctx
    assert main_ctx.source_ready_fn() is False

    def failing_chain(model, ctx):
        raise RuntimeError("no strategy")

    with patch(
        "modelexpress.engines.sglang.loader._sglang_version", return_value="0.5.16"
    ), pytest.raises(RuntimeError, match="no strategy"):
        _run_nixl_pass(
            _model_config(is_draft_model=True), failing_chain,
            model=Qwen3_5ForCausalLMMTP(),
        )

    assert main_ctx.source_ready_fn() is False


def test_sglang_qwen35_gate_does_not_expire_without_draft_registration():
    from modelexpress.engines.sglang.loader import _DraftPublicationGate

    gate = _DraftPublicationGate(grace_secs=None)
    gate.arm()

    assert gate.is_open() is False


def test_sglang_health_url_replaces_draft_gate(_clean_sglang_registries):
    loader_mod = _clean_sglang_registries
    _, main_ctx, _, _ = _run_nixl_pass(
        _model_config(),
        _target_chain(MagicMock(), {}),
        ready_url="http://127.0.0.1:30000/health",
        expects_draft=True,
    )
    assert callable(main_ctx.source_ready_fn)
    assert 0 not in loader_mod._draft_publication_gates


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (None, False),
        (SimpleNamespace(speculative_algorithm=None), False),
        (SimpleNamespace(speculative_algorithm="NGRAM"), False),
        (SimpleNamespace(speculative_algorithm="NEXTN"), True),
        (
            SimpleNamespace(
                speculative_algorithm="EAGLE",
                speculative_draft_load_format="remote_instance",
            ),
            True,
        ),
        (
            SimpleNamespace(
                speculative_algorithm="EAGLE",
                speculative_draft_load_format="auto",
            ),
            False,
        ),
    ],
)
def test_sglang_expects_draft_pass(spec, expected):
    from modelexpress.engines.sglang import loader as loader_mod

    with patch.object(loader_mod, "_speculative_server_args", return_value=spec):
        ctx = build_sglang_load_context(_load_config(), _model_config(), _device_config())
        assert loader_mod._expects_draft_pass(ctx) is expected


@pytest.mark.parametrize(
    "case", ["independent", "native", "disabled", "main_disabled", "revision", "unsupported"]
)
def test_sglang_main_does_not_wait_for_non_p2p_draft(
    case, monkeypatch, _clean_sglang_registries
):
    loader_mod = _clean_sglang_registries
    spec = SimpleNamespace(speculative_algorithm="NEXTN")
    if case == "independent":
        spec.speculative_draft_model_path = "org/draft"
    elif case == "native":
        spec.speculative_draft_load_format = "auto"
    elif case == "disabled":
        monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "1")
    elif case == "revision":
        spec.speculative_draft_model_revision = "other"
    ctx = build_sglang_load_context(_load_config(), _model_config(), _device_config())
    if case == "main_disabled":
        ctx.p2p_enabled = False
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "")
    monkeypatch.setattr(loader_mod, "_speculative_server_args", lambda: spec)
    monkeypatch.setattr(loader_mod, "_sglang_version", lambda: "0.5.16")
    monkeypatch.setattr(loader_mod, "build_sglang_load_context", lambda *args: ctx)
    monkeypatch.setattr(
        loader_mod.MxModelLoader, "_run_nixl_load", lambda self, model, ctx: model
    )
    loader = MxModelLoader(_load_config(modelexpress_transport="nixl"))
    loader.load_model(
        model=nn.Linear(2, 2) if case == "unsupported" else Qwen3_5MoeForCausalLM(),
        model_config=ctx.model_config, device_config=_device_config(),
    )
    assert ctx.source_ready_fn is None
    assert 0 not in loader_mod._draft_publication_gates


def test_sglang_transfer_engine_draft_loads_natively_without_publishing():
    model = nn.Linear(2, 2)
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    adapter = MagicMock()
    adapter.load_via_native.side_effect = lambda result: result
    ctx = SimpleNamespace(global_rank=0, adapter=adapter, tensors={"stale": 1})

    with patch(
        "modelexpress.engines.sglang.loader.build_sglang_load_context",
        return_value=ctx,
    ), patch.object(loader, "_find_transfer_engine_source") as find, patch.object(
        loader, "_publish_transfer_engine_source"
    ) as publish:
        loaded = loader._load_model_via_transfer_engine(
            model=model,
            model_config=_model_config(is_draft_model=True),
            device_config=_device_config(),
        )

    assert loaded is model
    adapter.load_via_native.assert_called_once()
    find.assert_not_called()
    publish.assert_not_called()
    assert ctx.tensors == {}
    assert loader._ctx is None


class _SharedHeadDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(4, 2)
        self.model.eh_proj = nn.Linear(2, 2)
        self.lm_head = nn.Linear(2, 4)

    def set_embed_and_head(self, embed, head):
        pass


def test_sglang_draft_discovery_drops_target_shared_embed_and_head():
    adapter = SglangAdapter(
        _load_config(), _model_config(is_draft_model=True), _device_config()
    )
    with patch(
        "modelexpress.engines.sglang.adapter.adopt_hidden_tensors"
    ), patch(
        "modelexpress.engines.sglang.adapter.collect_module_tensors",
        side_effect=lambda model, _backend, **_kwargs: dict(model.named_parameters()),
    ):
        tensors = adapter.discover_tensors(
            LoadResult(value=None, model=_SharedHeadDraft())
        )

    assert set(tensors) == {"model.eh_proj.weight", "model.eh_proj.bias"}


def test_sglang_target_discovery_keeps_embed_and_head():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    with patch(
        "modelexpress.engines.sglang.adapter.adopt_hidden_tensors"
    ), patch(
        "modelexpress.engines.sglang.adapter.collect_module_tensors",
        side_effect=lambda model, _backend, **_kwargs: dict(model.named_parameters()),
    ):
        tensors = adapter.discover_tensors(
            LoadResult(value=None, model=_SharedHeadDraft())
        )

    assert "model.embed_tokens.weight" in tensors
    assert "lm_head.weight" in tensors


def test_transfer_engine_rejects_source_only_runtime_tensor():
    loader = MxModelLoader(_load_config(modelexpress_transport="transfer_engine"))
    transfer_engine = MagicMock()
    source = p2p_pb2.WorkerMetadata(
        transfer_engine_session_id="source",
        tensors=[p2p_pb2.TensorDescriptor(name="proj.weight_scale_inv_swizzled", size=2048)],
    )
    with pytest.raises(RuntimeError, match="source-only tensors"):
        loader._receive_via_transfer_engine({}, transfer_engine, source,
                                            SimpleNamespace(global_rank=0))
    transfer_engine.submit_scatter_read.assert_not_called()


@pytest.mark.parametrize("local_dummy", [False, True])
def test_sglang_context_captures_http_readiness(monkeypatch, local_dummy):
    from modelexpress.engines.sglang import adapter, artifacts, readiness

    captured = readiness.SglangServerReadiness(
        "http://127.0.0.1:9007/health", local_dummy=local_dummy
    )
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    monkeypatch.setattr(adapter, "sglang_server_readiness", lambda: captured)
    ctx = build_sglang_load_context(_load_config(), _model_config(), _device_config())
    ctx.head_addr = "head.internal"
    def unavailable():
        raise AssertionError("Readiness must use the configuration captured at load")
    monkeypatch.setattr(artifacts, "sglang_server_readiness", unavailable)
    probe = MagicMock(return_value=True)
    monkeypatch.setattr(artifacts._common_artifacts, "artifact_health_ready", probe)
    assert ctx.artifact_ready_fn()
    host = "127.0.0.1" if local_dummy else "head.internal"
    probe.assert_called_once_with(f"http://{host}:9007/health", timeout_secs=5.0)
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "https://custom-health/ready")
    assert ctx.artifact_ready_fn()
    assert probe.call_args.args == ("https://custom-health/ready",)


def _patch_sglang_default_loader(tensors, *, has_instanttensor=True):
    load_format = SimpleNamespace(AUTO="auto")
    if has_instanttensor:
        load_format.INSTANTTENSOR = "instanttensor"
    loader_instance = MagicMock()
    loader_instance._get_all_weights.return_value = iter(tensors)
    loader_cls = MagicMock(return_value=loader_instance)
    return patch.dict(
        sys.modules,
        {
            "sglang.srt.configs.load_config": SimpleNamespace(LoadFormat=load_format),
            "sglang.srt.model_loader.loader": SimpleNamespace(DefaultModelLoader=loader_cls),
        },
    ), loader_cls, loader_instance


def test_sglang_instanttensor_iter_uses_instanttensor_load_format():
    tensor = torch.randn(2, 2)
    model_config = _model_config()
    load_config = _load_config(load_format="remote_instance")
    adapter = SglangAdapter(load_config, model_config, _device_config())
    patcher, loader_cls, loader_instance = _patch_sglang_default_loader([("w", tensor)])
    model = MagicMock()

    with patcher:
        weights = list(adapter.build_instanttensor_weight_iter(model=model))

    assert loader_cls.call_args.args[0].load_format == "instanttensor"
    assert load_config.load_format == "remote_instance"
    loader_instance._get_all_weights.assert_called_once_with(model_config, model)
    assert weights == [("w", tensor)]


def test_sglang_instanttensor_iter_drops_default_loader_options():
    extra_config = {"enable_multithread_load": True, "num_threads": 8, "enable_gds": True, "other": 1}
    load_config = _load_config(model_loader_extra_config=extra_config)
    adapter = SglangAdapter(load_config, _model_config(), _device_config())
    patcher, loader_cls, _ = _patch_sglang_default_loader([])

    with patcher:
        adapter.build_instanttensor_weight_iter(model=MagicMock())

    assert loader_cls.call_args.args[0].model_loader_extra_config == {"other": 1}
    assert load_config.model_loader_extra_config is extra_config
    assert len(extra_config) == 4


def test_sglang_apply_weight_iter_uses_sglang_load_weights_only():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    weights_iter = iter([("w", torch.randn(2))])
    model = MagicMock()
    loader_cls = SimpleNamespace(load_weights_only=MagicMock())
    result = LoadResult(value=None, model=model)

    with patch.dict(
        sys.modules,
        {"sglang.srt.model_loader.loader": SimpleNamespace(DefaultModelLoader=loader_cls)},
    ):
        assert adapter.apply_weight_iter(result, weights_iter) is result

    loader_cls.load_weights_only.assert_called_once_with(
        model, weights_iter, adapter.target_device
    )
    model.load_weights.assert_not_called()


def test_sglang_apply_weight_iter_without_load_weights_only_calls_model():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    weights_iter = iter([("w", torch.randn(2))])
    model = MagicMock()
    result = LoadResult(value=None, model=model)

    with patch.dict(
        sys.modules,
        {"sglang.srt.model_loader.loader": SimpleNamespace(DefaultModelLoader=SimpleNamespace())},
    ):
        adapter.apply_weight_iter(result, weights_iter)

    model.load_weights.assert_called_once_with(weights_iter)


def test_sglang_instanttensor_iter_requires_model():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    with pytest.raises(RuntimeError, match="requires result.model"):
        adapter.build_instanttensor_weight_iter(model=None)


def test_sglang_instanttensor_iter_requires_sglang_with_instanttensor():
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    patcher, loader_cls, _ = _patch_sglang_default_loader([], has_instanttensor=False)
    with patcher, pytest.raises(RuntimeError, match="SGLang >= 0.5.22"):
        adapter.build_instanttensor_weight_iter(model=MagicMock())
    loader_cls.assert_not_called()


def test_sglang_adapter_is_eligible_for_instant_tensor_strategy(monkeypatch):
    from modelexpress.load_strategy.instant_tensor_strategy import InstantTensorStrategy

    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    monkeypatch.setattr(SglangAdapter, "is_cuda_alike", lambda self: True)
    monkeypatch.setattr(
        "modelexpress.load_strategy.instant_tensor_strategy.importlib.util.find_spec",
        lambda name: object(),
    )
    monkeypatch.setenv("MX_INSTANT_TENSOR", "1")
    monkeypatch.delenv("MX_MODEL_URI", raising=False)
    ctx = SimpleNamespace(adapter=adapter, global_rank=0)

    assert InstantTensorStrategy().is_available(ctx)


def test_sglang_after_weight_iter_load_releases_cache_before_post_processing(monkeypatch):
    adapter = SglangAdapter(_load_config(), _model_config(), _device_config())
    calls_at_processing = []

    def process(result):
        calls_at_processing.append(adapter.accelerator_backend.empty_cache_calls)
        return result

    monkeypatch.setattr(adapter, "_process_weights_after_loading", process)
    result = LoadResult(value=MagicMock(), model=MagicMock())

    assert adapter.after_weight_iter_load(result) is result
    assert calls_at_processing == [1]
