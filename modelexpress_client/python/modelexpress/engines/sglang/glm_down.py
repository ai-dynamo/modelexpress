# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack TP4 FlashInfer W2 weights and scales once for two TP8 readers."""

import logging
import math
import time

import torch

logger = logging.getLogger(__name__)
_LAYOUT = "glm53-w2-half-major-tile512-v1"
_ARENA = "mx_glm53_w2_halves"


def _layout():
    from .glm_finalized import _PREFIXES, _SHAPES

    for prefix in _PREFIXES:
        for family in ("w2_weight", "w2_weight_scale"):
            yield f"{prefix}.{family}", _SHAPES[family]


def _pack_layer(param, output):
    # The block scales are striped across 8 tiles of 512 bytes. A column
    # split on the last dimension of the named parameter would corrupt them.
    source = param.detach().view(torch.uint8)
    if param.dtype == torch.float8_e4m3fn:
        source = source.view(256, 48, 8, 512)
        axis = 2
    else:
        axis = -1
    for dst, half in zip(output.unbind(0), source.chunk(2, dim=axis), strict=True):
        dst.view(half.shape).copy_(half)


def pack_down(params):
    """The caller retains and registers this extra storage with the frozen donor."""
    started = time.perf_counter()
    size = sum(params[name].numel() for name, _ in _layout())
    device = next(iter(params.values())).device
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < size + 4 * 2**30:
        raise RuntimeError("not enough HBM for frozen W2 packing")
    arena = torch.empty((2, size // 2), dtype=torch.uint8, device=device)
    offset = 0
    for name, shape in _layout():
        param = params[name]
        dtype = torch.float8_e4m3fn if name.endswith("_scale") else torch.uint8
        if (
            tuple(param.shape) != shape
            or param.dtype != dtype
            or param.device != device
            or not param.is_contiguous()
        ):
            raise ValueError(f"invalid frozen W2 parameter {name}")
        width = param.numel() // 2
        _pack_layer(param, arena.narrow(1, offset, width))
        offset += width
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    logger.info(
        "CROSS_TOPOLOGY packed W2 bytes=%d seconds=%.6f",
        size,
        time.perf_counter() - started,
    )
    return {_ARENA: arena}


def packed_manifest(extra):
    arena = extra[_ARENA]
    return {"layout": _LAYOUT, "addr": arena.data_ptr(), "bytes": arena.numel()}


class PackedDown:
    """Build one descriptor per W2 parameter using the qualified layout."""

    def __init__(self, parts, rank, params):
        if not 0 <= rank < 8 or set(parts) != set(range(4)):
            raise ValueError("packed W2 requires TP4 to TP8")
        device, half = divmod(rank, 2)
        layout = list(_layout())
        size = sum(math.prod(shape) for _, shape in layout)
        for part in parts.values():
            pub = part.get("packed_down")
            if not isinstance(pub, dict) or pub.get("layout") != _LAYOUT:
                raise ValueError("missing or unsupported packed W2 publication")
            addr = pub.get("addr")
            other_regions = list(part["regions"].values())
            if "dense" in part:
                dense = part["dense"]
                other_regions.append((dense["addr"], dense["bytes"]))
            if (
                type(addr) is not int
                or addr <= 0
                or addr + size > 2**64
                or type(pub.get("bytes")) is not int
                or pub["bytes"] != size
                or any(
                    start < addr + size and addr < start + count
                    for start, count in other_regions
                )
            ):
                raise ValueError("invalid packed W2 registration")
        offset = parts[device]["packed_down"]["addr"] + half * (size // 2)
        self._reads = {}
        for name, shape in layout:
            tensor = params[name]
            if (
                tuple(tensor.shape) != (*shape[:-1], shape[-1] // 2)
                or tensor.element_size() != 1
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"invalid packed W2 destination {name}")
            self._reads[name] = (offset, tensor.data_ptr(), tensor.numel(), device)
            offset += tensor.numel()

    def read(self, name):
        return self._reads[name]
