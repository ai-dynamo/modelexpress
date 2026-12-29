# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transfer ND and padded FRACTAL_NZ weights between two Ascend 910C devices."""

from uuid import uuid4

import pytest
import torch


def test_910c_nixl_weight_transfer():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires two visible Ascend 910C NPUs")
    devices = [torch.npu.get_device_name(i) for i in (0, 1)]
    if not all(name.startswith(("Ascend910_93", "Ascend910C")) for name in devices):
        pytest.skip(f"requires two Ascend 910C devices, found {devices}")

    from modelexpress import envs, p2p_pb2
    from modelexpress._nixl import load_nixl_api
    from modelexpress.accelerators import accelerator_backend_for
    from modelexpress.nixl_transfer import NixlTransferManager

    api = load_nixl_api()
    if api is None:
        pytest.skip("requires Ascend-compatible NIXL bindings")
    plugin = envs.MX_NIXL_BACKEND
    try:
        probe = api.nixl_agent(f"910c-probe-{uuid4()}", api.nixl_agent_config(backends=[]))
    except RuntimeError as exc:
        if "no plugins available" not in str(exc).lower():
            raise
        pytest.skip(str(exc))
    if plugin not in probe.get_plugin_list():
        pytest.skip(f"NIXL plugin {plugin} is unavailable")
    del probe

    backend = accelerator_backend_for("npu:0")
    source = NixlTransferManager(f"910c-source-{uuid4()}", 0, accelerator_backend=backend)
    target = NixlTransferManager(f"910c-target-{uuid4()}", 1, accelerator_backend=backend)
    assert source.backends == target.backends == [plugin]
    expected = torch.arange(17 * 33, dtype=torch.float16).reshape(17, 33)
    # ACL_FORMAT_ND and ACL_FORMAT_FRACTAL_NZ. The odd dimensions require NZ padding.
    formats = {"nd": 2, "nz": 29}
    original_device = torch.npu.current_device()
    # torch.npu.config.allow_internal_format is a write-only setting.
    internal_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    try:
        torch.npu.config.allow_internal_format = True
        source.initialize()
        source_weights = {
            name: torch_npu.npu_format_cast(expected.to("npu:0"), fmt)
            for name, fmt in formats.items()
        }
        torch.npu.synchronize(0)
        metadata = source.register_tensors(source_weights)
        descriptors = {d.name: d for d in source.tensor_descriptors}
        logical_bytes = expected.numel() * expected.element_size()
        assert descriptors["nd"].size == logical_bytes
        assert descriptors["nz"].size > logical_bytes
        assert all(d.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM for d in descriptors.values())

        target.initialize()
        target_weights = {
            name: torch_npu.npu_format_cast(torch.full_like(expected, -1, device="npu:1"), fmt)
            for name, fmt in formats.items()
        }
        torch.npu.synchronize(1)
        target.register_tensors(target_weights)
        nbytes, count, _ = target.receive_from_source(
            metadata, source.tensor_descriptors, require_exact_match=True, timeout_seconds=30
        )
        assert count == len(formats)
        assert nbytes == sum(d.size for d in descriptors.values())
        for name, fmt in formats.items():
            assert torch_npu.get_npu_format(target_weights[name]) == fmt
            assert torch.equal(target_weights[name].cpu(), expected), name
    finally:
        with torch.npu.device(1):
            target.shutdown()
        with torch.npu.device(0):
            source.shutdown()
        torch.npu.set_device(original_device)
        torch.npu.config.allow_internal_format = internal_format == b"enable"
