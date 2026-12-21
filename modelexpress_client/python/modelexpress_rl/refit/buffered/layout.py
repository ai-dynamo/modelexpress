# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage geometry shared by trainer and receiver registrations."""

from __future__ import annotations

import torch

from ..reshard.transport.base import ReadDescriptor


def registration_layout(tensors: dict[str, torch.Tensor]) -> dict:
    """Freeze the storage identity and layout used by a NIXL registration."""
    return {
        name: (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)
        for name, t in tensors.items()
    }


def storage_span(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous physical span starting at the first element, including padding."""
    if tensor.is_contiguous():
        return tensor
    size = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return tensor.as_strided((size if tensor.numel() else 0,), (1,))


def strided_reads(agent, address, tensor):
    """Coalesce dense dimensions and leave gaps in shared storage untouched."""
    target = tensor.data_ptr()
    if tensor.is_contiguous():
        yield ReadDescriptor(agent, address, target, tensor.nbytes)
        return

    width = 1
    gaps = []
    for stride, count in sorted(zip(tensor.stride(), tensor.shape)):
        if count <= 1 or stride == 0:
            continue
        if stride == width and not gaps:
            width *= count
        else:
            gaps.append((stride, count))

    def offsets(dim, base):
        if dim == len(gaps):
            yield base
            return
        stride, count = gaps[dim]
        for i in range(count):
            yield from offsets(dim + 1, base + i * stride)

    item = tensor.element_size()
    for offset in offsets(0, 0):
        yield ReadDescriptor(
            agent, address + offset * item, target + offset * item, width * item
        )
