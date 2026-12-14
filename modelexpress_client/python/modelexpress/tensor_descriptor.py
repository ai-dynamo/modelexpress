# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construct the descriptor used by NIXL registration and manifest publication."""

import torch

from . import p2p_pb2
from .accelerators import AcceleratorBackend
from .accelerators.npu_storage import describe_npu_storage
from .types import TensorDescriptor


def describe_tensor(
    name: str, tensor: torch.Tensor, device_id: int, backend: AcceleratorBackend
) -> TensorDescriptor:
    mem_type = backend.tensor_mem_type(tensor)
    layout = ""
    if backend.name == "npu" and mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM:
        if tensor.device.index != device_id:
            raise ValueError(
                f"Tensor '{name}' on {tensor.device} is not on NPU {device_id}"
            )
        size, layout = describe_npu_storage(tensor)
    else:
        size = tensor.numel() * tensor.element_size()
    return TensorDescriptor(
        name=name,
        addr=tensor.data_ptr(),
        size=size,
        device_id=0 if mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM else device_id,
        dtype=str(tensor.dtype),
        mem_type=mem_type,
        storage_layout=layout,
    )
