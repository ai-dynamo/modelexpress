# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accelerator backend abstraction for device-specific operations."""

from __future__ import annotations

import torch

from .base import NIXL_ACCELERATOR_MEM_TYPE, AcceleratorBackend
from .cuda import CudaAcceleratorBackend
from .npu import NpuAcceleratorBackend, npu_runtime
from .xpu import XpuAcceleratorBackend

__all__ = [
    "NIXL_ACCELERATOR_MEM_TYPE",
    "AcceleratorBackend",
    "CudaAcceleratorBackend",
    "NpuAcceleratorBackend",
    "XpuAcceleratorBackend",
    "accelerator_backend_for",
    "current_accelerator_backend",
    "parse_accelerator_device",
]


def _is_runtime_available(device_type: str) -> bool:
    runtime = getattr(torch, device_type, None)
    is_available = getattr(runtime, "is_available", None)
    if is_available is None:
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _supported_device_types() -> str:
    supported = ["cuda"]
    for device_type in ("xpu", "npu"):
        if _is_runtime_available(device_type):
            supported.append(device_type)
    return ", ".join(supported)


def parse_accelerator_device(device: torch.device | str) -> torch.device:
    """Register the optional Ascend device type before PyTorch parses an NPU string."""
    if isinstance(device, str) and device.partition(":")[0] == "npu":
        npu_runtime()
    return torch.device(device)


def accelerator_backend_for(device: torch.device | str) -> AcceleratorBackend:
    """Return the backend implementation for ``device``.

    CUDA is always selectable. XPU and Ascend NPU require an available runtime.
    """
    torch_device = parse_accelerator_device(device)
    if torch_device.type == "cuda":
        return CudaAcceleratorBackend()
    if torch_device.type in ("xpu", "npu"):
        if _is_runtime_available(torch_device.type):
            if torch_device.type == "npu":
                return NpuAcceleratorBackend()
            return XpuAcceleratorBackend()
        raise ValueError(
            "Unsupported accelerator backend for torch device "
            f"{torch_device!s}: torch.{torch_device.type} is not available; "
            f"supported device types: {_supported_device_types()}"
        )
    raise ValueError(
        "Unsupported accelerator backend for torch device "
        f"{torch_device!s}; supported device types: {_supported_device_types()}"
    )


def current_accelerator_backend() -> AcceleratorBackend:
    """Return the backend for the process's active torch accelerator.

    For callers that hold a device ordinal but no device type, which cannot tell
    ``cuda:0`` from ``xpu:0``. Prefer :func:`accelerator_backend_for` wherever a
    typed device is available.
    """
    # torch 2.6 raises from current_accelerator() when none is available, and
    # later releases return None, so check availability first.
    if not torch.accelerator.is_available():
        raise ValueError(
            "No torch accelerator is available; supported device types: "
            f"{_supported_device_types()}"
        )
    return accelerator_backend_for(torch.accelerator.current_accelerator())
