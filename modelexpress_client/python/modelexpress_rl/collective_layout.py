# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture-derived receive geometry for fixed collective worker pools."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from .refit.reshard.slice_plan import _view_to_box_perm
from .refit.reshard.types import UnsupportedReshard


@dataclass(frozen=True)
class SourceView:
    """A proven view prefix; the remaining operations run on each fresh update."""

    prefix: int
    box: tuple
    shape: tuple
    axes: tuple

    def bind(self, tensor, origin):
        strides = tensor.stride()
        offset = sum(
            (lo - start) * stride
            for (lo, _), start, stride in zip(self.box, origin, strides, strict=True)
        )
        if any(
            lo < start or hi > start + size
            for (lo, hi), start, size in zip(
                self.box, origin, tensor.shape, strict=True
            )
        ):
            raise ValueError("captured source view exceeds negotiated receive region")
        return tensor.as_strided(
            self.shape,
            tuple(0 if axis is None else strides[axis] for axis in self.axes),
            tensor.storage_offset() + offset,
        )


def source_view(recorded, shape, dtype):
    """Find the deepest box-shaped view before a materializing operation.

    Singleton view dimensions carry no data and may be inserted or removed by
    expert loaders. Ignore them when proving the mapping to source axes.
    """
    from .refit.reshard.geometry import _SUPPORTED_OPS

    root = torch.empty(shape, dtype=dtype, device="meta")
    if any(name == "zero_" for name, _, _ in recorded.op_chain):
        # A compact receive may make contiguous() a no-op. Keep the original
        # source strides when a later in-place operation could observe that.
        return SourceView(
            0, tuple((0, n) for n in shape), tuple(shape), tuple(range(len(shape)))
        )
    value = root
    selected = None
    for length in range(len(recorded.op_chain) + 1):
        if length:
            name, args, kwargs = recorded.op_chain[length - 1]
            if name not in _SUPPORTED_OPS.values() or name in {
                "to",
                "float",
                "bfloat16",
                "half",
                "double",
                "zero_",
            }:
                break
            value = getattr(value, name)(*args, **dict(kwargs))
            if not isinstance(value, torch.Tensor):
                continue
            if value is not root and value._base is not root:
                break
        dims = [i for i, size in enumerate(value.shape) if size != 1]
        try:
            box, perm = _view_to_box_perm(
                value.storage_offset(),
                tuple(value.shape[i] for i in dims),
                tuple(value.stride()[i] for i in dims),
                shape,
            )
        except UnsupportedReshard:
            continue
        axes = dict(zip(dims, perm, strict=True))
        selected = SourceView(
            length,
            tuple(box),
            tuple(value.shape),
            tuple(axes.get(i) for i in range(value.ndim)),
        )
    if selected is None:
        raise UnsupportedReshard(f"{recorded.src_name}: no transferable source view")
    return selected


def receive_geometry(layout, name, rank):
    """Return local shape, origin and mesh placements for one logical source."""
    item = next(item for item in layout["tensors"] if item["name"] == name)
    shape = list(item["shape"])
    generators = layout["generators"]
    if type(rank) is not int or not 0 <= rank < generators:
        raise ValueError("generator rank is outside the collective mesh")
    receive = layout.get("receives", {}).get(name)
    if receive is None:
        return tuple(shape), (0,) * len(shape), (generators,), (None,)
    axis, parts, replicas_first = (
        receive["axis"],
        receive["parts"],
        receive["replicas_first"],
    )
    if (
        type(axis) is not int
        or not 0 <= axis < len(shape)
        or type(parts) is not int
        or parts < 2
        or generators % parts
        or shape[axis] % parts
        or type(replicas_first) is not bool
    ):
        raise ValueError(f"invalid collective receive geometry: {name}")
    replicas = generators // parts
    index = rank % parts if replicas_first else rank // replicas
    shape[axis] //= parts
    origin = [0] * len(shape)
    origin[axis] = index * shape[axis]
    if replicas == 1:
        mesh, placements = (parts,), (axis,)
    elif replicas_first:
        mesh, placements = (replicas, parts), (None, axis)
    else:
        mesh, placements = (parts, replicas), (axis, None)
    return tuple(shape), tuple(origin), mesh, placements


def negotiate_receives(layout, requirements):
    """Choose regular one-axis shards proven sufficient for every receiver.

    Irregular or multi-axis envelopes retain replicated receives. No parameter
    names, model family assumptions or receiver addresses participate.
    """
    if "receives" in layout:
        raise ValueError(
            "negotiate from the source layout, not an existing receive plan"
        )
    count = layout["generators"]
    if len(requirements) != count or {r["rank"] for r in requirements} != set(
        range(count)
    ):
        raise ValueError(
            "receive negotiation requires exactly one description per generator"
        )
    ordered = sorted(requirements, key=lambda r: r["rank"])
    tensors = {item["name"]: item for item in layout["tensors"]}
    for requirement in ordered:
        if type(requirement["rank"]) is not int or requirement["layout"] != layout:
            raise ValueError("receiver describes a different source layout")
        if requirement["boxes"].keys() != tensors.keys():
            raise ValueError("receiver tensor set differs from the source layout")
        for name, box in requirement["boxes"].items():
            shape = tensors[name]["shape"]
            if len(box) != len(shape) or any(
                len(bounds) != 2
                or any(type(n) is not int for n in bounds)
                or not 0 <= bounds[0] < bounds[1] <= size
                for bounds, size in zip(box, shape, strict=True)
            ):
                raise ValueError(f"invalid receive requirement: {name}")
    result = copy.deepcopy(layout)
    result["receives"] = {}
    for name, item in tensors.items():
        selected = None
        for parts in range(count, 1, -1):
            if count % parts:
                continue
            for axis, extent in enumerate(item["shape"]):
                if extent % parts:
                    continue
                for replicas_first in (True, False):
                    candidate = {
                        "axis": axis,
                        "parts": parts,
                        "replicas_first": replicas_first,
                    }
                    result["receives"][name] = candidate
                    sufficient = True
                    for rank, requirement in enumerate(ordered):
                        shape, origin, _, _ = receive_geometry(result, name, rank)
                        if any(
                            lo < start or hi > start + size
                            for (lo, hi), start, size in zip(
                                requirement["boxes"][name], origin, shape, strict=True
                            )
                        ):
                            sufficient = False
                            break
                    if sufficient:
                        selected = candidate
                        break
                if selected is not None:
                    break
            if selected is not None:
                break
        if selected is None:
            result["receives"].pop(name, None)
        else:
            result["receives"][name] = selected
    return result
