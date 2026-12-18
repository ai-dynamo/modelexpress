# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack FlashInfer W2 weights and scales once for two readers."""

import logging
import math
import time

import torch

logger = logging.getLogger(__name__)
# Keep the existing wire format for GLM donors.
_LAYOUT = "glm53-w2-half-major-tile512-v1"
_ARENA = "mx_glm53_w2_halves"


def down_layout(prefixes, shapes):
    return [
        (f"{prefix}.{key}", shapes[key])
        for prefix in prefixes
        for key in ("w2_weight", "w2_weight_scale")
    ]


def down_halves(source, *, scale):
    if source.shape[-1] % 2:
        raise ValueError("unaligned W2 split")
    if scale:
        # FlashInfer block scales are swizzled in 128 x 4 byte tiles.
        experts, rows, cols = source.shape
        if rows % 128 or cols % 8:
            raise ValueError("unaligned W2 scale split")
        source = source.view(experts, rows // 128, cols // 4, 512)
    return source.chunk(2, dim=2)


def _pack_layer(param, output):
    source = param.detach().view(torch.uint8)
    halves = down_halves(source, scale=param.dtype == torch.float8_e4m3fn)
    for dst, half in zip(output.unbind(0), halves, strict=True):
        dst.view(half.shape).copy_(half)


def pack_down(params, *, layout):
    """The caller retains and registers this extra storage with the frozen donor."""
    started = time.perf_counter()
    size = sum(params[name].numel() for name, _ in layout)
    device = next(iter(params.values())).device
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < size + 4 * 2**30:
        raise RuntimeError("not enough HBM for frozen W2 packing")
    arena = torch.empty((2, size // 2), dtype=torch.uint8, device=device)
    offset = 0
    for name, shape in layout:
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

    def __init__(self, parts, rank, params, *, layout, tp):
        if not 0 <= rank < 2 * tp or set(parts) != set(range(tp)):
            raise ValueError("packed W2 requires complete source and doubled TP")
        device, half = divmod(rank, 2)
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
