# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""XPU implementation of the accelerator backend boundary."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import p2p_pb2
from .base import NIXL_ACCELERATOR_MEM_TYPE


@dataclass(frozen=True)
class XpuAcceleratorBackend:
    """XPU implementation of the accelerator backend boundary."""

    @property
    def name(self) -> str:
        return "xpu"

    @property
    def torch_device_type(self) -> str:
        return "xpu"

    @property
    def nixl_mem_type(self) -> str:
        return NIXL_ACCELERATOR_MEM_TYPE

    def _xpu(self):
        xpu = getattr(torch, "xpu", None)
        if xpu is None:
            raise RuntimeError("torch.xpu is not available")
        return xpu

    def set_device(self, device_id: int) -> None:
        self._xpu().set_device(device_id)

    def current_device(self) -> int:
        return int(self._xpu().current_device())

    def synchronize(self, device_id: int | None = None) -> None:
        xpu = self._xpu()
        if device_id is None:
            xpu.synchronize()
            return

        try:
            xpu.synchronize(device_id)
        except TypeError:
            current_device = int(xpu.current_device())
            xpu.set_device(device_id)
            try:
                xpu.synchronize()
            finally:
                xpu.set_device(current_device)

    def empty_cache(self) -> None:
        empty_cache = getattr(self._xpu(), "empty_cache", None)
        if callable(empty_cache):
            empty_cache()

    def torch_device(self, device_id: int) -> torch.device:
        return torch.device(self.torch_device_type, device_id)

    def device_arch(self, device_id: int) -> str:
        # torch.xpu documents its "architecture" property as experimental, so
        # partition by product name instead.
        return f"xpu:{self._xpu().get_device_name(device_id)}"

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
        # The classic pool works around a CUDA-specific interaction between
        # expandable-segment allocations and nvidia_peermem pinning; no equivalent
        # hazard is known or has been observed on XPU. Not a proof of absence -
        # modelexpress_rl/refit/reshard/cuda_pool.py has the failure signature and
        # docs/rl/ARCHITECTURE.md what would settle it.
        return False
