# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch

from modelexpress import nixl_transfer, tensor_utils
from modelexpress.metadata.publish import build_tensor_protos
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress.types import ManifestMismatchError


def padded_tensor(addr):
    tensor = MagicMock()
    tensor.device = SimpleNamespace(type="npu", index=3)
    tensor.dtype = torch.float16
    tensor.shape = (17, 19)
    tensor.stride.return_value = (19, 1)
    tensor.numel.return_value = 17 * 19
    tensor.element_size.return_value = 2
    tensor.data_ptr.return_value = addr
    tensor.storage_offset.return_value = 0
    tensor.untyped_storage().data_ptr.return_value = addr
    tensor.untyped_storage().nbytes.return_value = 2048
    tensor.is_contiguous.return_value = False
    tensor.is_cuda = False
    return tensor


@pytest.fixture
def npu_manager(monkeypatch, mock_accelerator_backend_cls):
    monkeypatch.setenv("MX_NIXL_BACKEND", "ascend")
    backend = mock_accelerator_backend_cls(name="npu", torch_device_type="npu")
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(get_npu_format=lambda t: 29)
    )
    executor = SimpleNamespace(GetNpuStorageSizes=lambda t: (2, 2, 16, 16))
    monkeypatch.setitem(
        sys.modules, "torchair.core", SimpleNamespace(_npu_graph_executor=executor)
    )
    monkeypatch.setattr(
        torch._C,
        "_get_tensor_metadata",
        lambda t: {
            "base_sizes_/17/19/": True,
            "base_strides_/19/1/": True,
            "origin_format_/ND": True,
        },
    )
    manager = NixlTransferManager("ascend", 3, accelerator_backend=backend)
    manager._agent = MagicMock()
    manager._agent.get_agent_metadata.return_value = b"metadata"
    return manager


def test_npu_registers_and_publishes_physical_vram(npu_manager):
    tensor = padded_tensor(4096)
    second = padded_tensor(8192)
    npu_manager.register_tensors({"w": tensor})
    npu_manager.register_additional_tensors({"v": second})
    assert npu_manager._agent.register_memory.call_args_list == [
        call([(4096, 2048, 3, "")], mem_type="VRAM", backends=["ASCEND"]),
        call([(8192, 2048, 3, "")], mem_type="VRAM", backends=["ASCEND"]),
    ]
    protos = build_tensor_protos(
        {"w": tensor, "v": second},
        3,
        0,
        accelerator_backend=npu_manager.accelerator_backend,
    )
    for proto, descriptor in zip(protos, npu_manager.tensor_descriptors, strict=True):
        assert proto.size == descriptor.size == 2048
        assert proto.storage_layout == descriptor.storage_layout
        assert proto.storage_layout


def test_discovery_preserves_noncontiguous_nz_format(npu_manager, monkeypatch):
    tensor = padded_tensor(4096)
    tensor.device = torch.device("privateuseone", 3)
    tensor.data = tensor
    backend = npu_manager.accelerator_backend
    backend.torch_device_type = tensor.device.type
    monkeypatch.setattr(
        tensor_utils, "iter_module_tensors", lambda *a, **kw: [("w", tensor, "param")]
    )
    assert tensor_utils.collect_module_tensors(torch.nn.Module(), backend) == {"w": tensor}


def test_discovery_skips_nondense_local_runtime_buffer_alias(npu_manager, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 2)
    workspace = torch.ones(4, 4)
    alias = workspace[:, :2]
    weight = torch.ones(2, 2)
    backend = npu_manager.accelerator_backend
    backend.torch_device_type = "cpu"
    model = torch.nn.Module()
    model.register_buffer("workspace", workspace, persistent=False)
    model.register_buffer("scratch_alias", alias, persistent=False)
    model.weight = torch.nn.Parameter(weight)

    collected = tensor_utils.collect_module_tensors(
        model, backend, preserve_local=[workspace]
    )
    assert set(collected) == {"weight"}

    model.register_buffer("bad_transfer_buf", torch.ones(4, 4)[:, :2], persistent=False)
    with pytest.raises(ValueError, match="Cannot transfer 'bad_transfer_buf'"):
        tensor_utils.collect_module_tensors(model, backend, preserve_local=[workspace])


def test_nd_accepts_dense_transpose_and_rejects_gaps_and_overlap(npu_manager, monkeypatch):
    from modelexpress.accelerators.npu_storage import describe_npu_storage

    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 2)
    tensor = torch.ones(3, 4)
    size, layout = describe_npu_storage(tensor.T)
    assert size == tensor.numel() * tensor.element_size()
    assert layout != describe_npu_storage(tensor)[1]
    for view in (tensor[:, :2], tensor[:1].expand(3, 4)):
        with pytest.raises(ValueError, match="not dense"):
            describe_npu_storage(view)


def test_nd_registers_only_the_contiguous_view_range(npu_manager, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 2)
    tensor = padded_tensor(4096)
    tensor.is_contiguous.return_value = True
    tensor.storage_offset.return_value = 10
    tensor.data_ptr.return_value = 4116
    npu_manager.register_tensors({"w": tensor})
    npu_manager._agent.register_memory.assert_called_once_with(
        [(4116, 646, 3, "")], mem_type="VRAM", backends=["ASCEND"]
    )


@pytest.mark.parametrize("error", ["bytes", "offset", "view", "ordinal"])
def test_rejects_unverifiable_formatted_storage(npu_manager, error):
    tensor = padded_tensor(4096)
    if error == "bytes":
        tensor.untyped_storage().nbytes.return_value = 4096
    elif error == "offset":
        tensor.storage_offset.return_value = 1
    elif error == "view":
        tensor.shape = (16, 19)
    else:
        tensor.device.index = 4
    with pytest.raises(ValueError):
        npu_manager.register_tensors({"w": tensor})
    npu_manager._agent.register_memory.assert_not_called()


@pytest.mark.parametrize("remote_layout", ["", "another layout"])
def test_layout_mismatch_prevents_entire_read(npu_manager, remote_layout):
    tensors = {"a": padded_tensor(4096), "b": padded_tensor(8192)}
    npu_manager.register_tensors(tensors)
    a, b = npu_manager.tensor_descriptors
    with pytest.raises(ManifestMismatchError, match="storage layout"):
        npu_manager.receive_from_source(
            b"", [a, replace(b, storage_layout=remote_layout)], remote_agent_name="peer"
        )
    npu_manager._agent.prep_xfer_dlist.assert_not_called()


def test_npu_validates_installed_plugin_without_nvidia_nic_probe(
    npu_manager, monkeypatch
):
    agent = MagicMock()
    monkeypatch.setattr(nixl_transfer, "NIXL_AVAILABLE", True)
    monkeypatch.setattr(nixl_transfer, "NixlAgent", lambda *args: agent)
    monkeypatch.setattr(nixl_transfer, "nixl_agent_config", MagicMock())
    probe = MagicMock()
    monkeypatch.setattr(nixl_transfer.ucx_utils, "apply_nic_pin_for_device", probe)
    npu_manager._agent = None
    agent.get_plugin_list.return_value = ["UCX"]
    with pytest.raises(RuntimeError, match="not installed"):
        npu_manager.initialize()
    agent.get_plugin_list.return_value = ["ASCEND"]
    agent.get_backend_mem_types.return_value = ["VRAM"]
    npu_manager.initialize()
    probe.assert_not_called()
    npu_manager.shutdown()


def test_npu_plugin_validation_matches_mixed_case_plugin(npu_manager, monkeypatch):
    agent = MagicMock()
    monkeypatch.setattr(nixl_transfer, "NIXL_AVAILABLE", True)
    monkeypatch.setattr(nixl_transfer, "NixlAgent", lambda *args: agent)
    monkeypatch.setattr(nixl_transfer, "nixl_agent_config", MagicMock())
    npu_manager._agent = None
    agent.get_plugin_list.return_value = ["Ascend"]
    agent.get_backend_mem_types.return_value = ["VRAM"]
    npu_manager.initialize()
    agent.get_backend_mem_types.assert_called_once_with("Ascend")
    npu_manager.shutdown()


def test_describe_npu_storage_handles_base_formats_singleton_strides_and_formatted_edges(
    npu_manager, monkeypatch
):
    from modelexpress.accelerators.npu_storage import describe_npu_storage

    # Base 4D NCHW format (0) should not require TorchAir introspection.
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 0)
    monkeypatch.setitem(sys.modules, "torchair.core", None)
    conv_weight = torch.ones(2, 3, 1, 1)
    size, layout = describe_npu_storage(conv_weight)
    assert size == conv_weight.numel() * conv_weight.element_size()
    assert layout

    # Singleton dimensions with differing strides share a normalized signature.
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 2)
    base = torch.ones(1, 4)
    same_data = base.as_strided((1, 4), (99, 1))
    assert describe_npu_storage(base)[1] == describe_npu_storage(same_data)[1]

    # Tensor-valued metadata entries must not raise ambiguous truth-value errors,
    # and missing TorchAir should surface as ValueError.
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda t: 29)
    monkeypatch.setattr(
        torch._C,
        "_get_tensor_metadata",
        lambda t: {
            "base_sizes_/17/19/": torch.tensor([17, 19]),
            "base_strides_/19/1/": torch.tensor([19, 1]),
            "origin_format_/ND": True,
        },
    )
    with pytest.raises(ValueError, match="TorchAir"):
        describe_npu_storage(padded_tensor(4096))

    # Empty physical_shape must be rejected even for 1-element tensors.
    empty_exec = SimpleNamespace(GetNpuStorageSizes=lambda t: ())
    monkeypatch.setitem(
        sys.modules, "torchair.core", SimpleNamespace(_npu_graph_executor=empty_exec)
    )
    one_elem = padded_tensor(4096)
    one_elem.shape = (1,)
    one_elem.stride.return_value = (1,)
    one_elem.numel.return_value = 1
    one_elem.untyped_storage().nbytes.return_value = 2
    monkeypatch.setattr(
        torch._C,
        "_get_tensor_metadata",
        lambda t: {
            "base_sizes_/1/": True,
            "base_strides_/1/": True,
            "origin_format_/ND": True,
        },
    )
    with pytest.raises(ValueError, match="physical storage size"):
        describe_npu_storage(one_elem)
