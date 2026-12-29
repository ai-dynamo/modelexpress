# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ascend NPU implementation of the accelerator backend boundary."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

import torch

from .. import p2p_pb2
from .base import NIXL_ACCELERATOR_MEM_TYPE


def npu_runtime():
    runtime = getattr(torch, "npu", None)
    if runtime is None:
        try:
            import_module("torch_npu")
            runtime = torch.npu
        except (ImportError, OSError, AttributeError) as exc:
            raise ValueError("Ascend NPU devices require a working torch_npu installation") from exc
    return runtime


@dataclass(frozen=True)
class NpuAcceleratorBackend:
    """Ascend NPU with NIXL per-tensor registration."""

    @property
    def name(self) -> str:
        return "npu"

    @property
    def torch_device_type(self) -> str:
        return "npu"

    @property
    def nixl_mem_type(self) -> str:
        return NIXL_ACCELERATOR_MEM_TYPE

    def set_device(self, device_id: int) -> None:
        npu_runtime().set_device(device_id)

    def current_device(self) -> int:
        return int(npu_runtime().current_device())

    def synchronize(self, device_id: int | None = None) -> None:
        npu_runtime().synchronize(device_id)

    def empty_cache(self) -> None:
        npu_runtime().empty_cache()

    def torch_device(self, device_id: int) -> torch.device:
        npu_runtime()
        return torch.device(self.torch_device_type, device_id)

    def is_accel_tensor(self, tensor: torch.Tensor) -> bool:
        return tensor.device.type == self.torch_device_type

    def tensor_mem_type(self, tensor: torch.Tensor) -> int:
        if self.is_accel_tensor(tensor):
            return p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        if tensor.device.type == "cpu":
            return p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        raise ValueError(f"Cannot register a tensor on {tensor.device} for transfer")

    def supports_rdma_p2p(self) -> bool:
        return True

    def supports_pool_reg(self) -> bool:
        return False

    def supports_vmm(self) -> bool:
        return False

    def supports_gds(self) -> bool:
        return False

    def requires_classic_alloc_pool(self) -> bool:
        return False
