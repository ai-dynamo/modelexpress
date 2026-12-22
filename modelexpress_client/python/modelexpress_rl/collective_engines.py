# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-update collective adapters using the same vLLM installer as NIXL."""

from __future__ import annotations

import copy
from dataclasses import replace
from math import prod
from time import perf_counter

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from .collective import LocalParamSpec, MeshSpec, ParamPlan, Placement, ReshardPlan
from .collective_layout import negotiate_receives, receive_geometry, source_view


def _plan(layout: dict) -> ReshardPlan:
    if layout.get("schema") != 1:
        raise ValueError("unsupported collective layout schema")
    trainers, generators = layout["trainers"], layout["generators"]
    if any(type(n) is not int or n < 1 for n in (trainers, generators)):
        raise ValueError("collective worker counts must be positive integers")
    entries = []
    names = set()
    receives = layout.get("receives", {})
    if not isinstance(receives, dict):
        raise ValueError("collective receives must be a tensor mapping")
    for item in layout["tensors"]:
        name, shape, dtype, axis = (
            item["name"],
            tuple(item["shape"]),
            item["dtype"],
            item["shard_dim"],
        )
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("collective tensor names must be nonempty and unique")
        names.add(name)
        if not 1 <= len(shape) <= 3 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError(f"unsupported collective shape for {name}: {shape}")
        if dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"unsupported collective dtype for {name}: {dtype}")
        if axis is not None and (
            type(axis) is not int
            or not 0 <= axis < len(shape)
            or shape[axis] % trainers
        ):
            raise ValueError(f"collective sources must be evenly sharded: {name}")
        _, _, mesh, placements = receive_geometry(layout, name, 0)
        entries.append(
            ParamPlan(
                name=name,
                global_shape=shape,
                dtype=dtype,
                partition_id=0,
                src_mesh=MeshSpec((trainers,)),
                src_placements=(
                    Placement.replicate() if axis is None else Placement.shard(axis),
                ),
                dst_mesh=MeshSpec(mesh, rank_offset=trainers),
                dst_placements=tuple(
                    Placement.replicate() if dim is None else Placement.shard(dim)
                    for dim in placements
                ),
            )
        )
    if not entries:
        raise ValueError("collective layout has no floating tensors")
    if receives.keys() - names:
        raise ValueError("receive plan names unknown source tensors")
    return ReshardPlan(bulk=entries)


class FSDPCollectivePublisher:
    """Regular one-dimensional FSDP shards, with current buffers bound per update.

    Sources must be GPU resident. A wire-format copy is retained until release;
    CPU staging, uneven shards and multi-axis/strided layouts are unsupported.
    """

    def __init__(
        self,
        tensors,
        *,
        trainer_world_size,
        generator_world_size,
        rank,
        wire_dtype_overrides=None,
    ):
        self._trainers = trainer_world_size
        self._generators = generator_world_size
        self._rank = rank
        if not 0 <= rank < trainer_world_size:
            raise ValueError("trainer rank is outside the collective mesh")
        self._overrides = dict(wire_dtype_overrides or {})
        self._specs = {}
        self._layout = None
        self._source_dtypes = None
        self._receive_layout = None
        self.refresh(tensors)

    @property
    def layout(self) -> dict:
        """Address-independent JSON data for the generator adapter."""
        return copy.deepcopy(self._layout)

    def refresh(self, tensors) -> None:
        items, sources, source_dtypes = [], {}, {}
        for name, tensor in sorted(tensors.items()):
            if not tensor.is_floating_point():
                continue
            axis = None
            local = tensor
            if isinstance(tensor, DTensor):
                mesh = tensor.device_mesh.mesh
                if mesh.ndim != 1 or mesh.tolist() != list(range(self._trainers)):
                    raise ValueError(
                        "M2N requires a one-dimensional FSDP mesh in world-rank order"
                    )
                (placement,) = tensor.placements
                if type(placement) is Shard:
                    axis = placement.dim
                elif type(placement) is not Replicate:
                    raise ValueError(
                        "M2N does not support strided or partial source placements"
                    )
                local = tensor.to_local()
            if local.device.type != "cuda":
                raise ValueError("M2N requires GPU-resident source tensors")
            dtype = self._overrides.get(name, torch.bfloat16)
            items.append(
                {
                    "name": name,
                    "shape": list(tensor.shape),
                    "dtype": str(dtype).removeprefix("torch."),
                    "shard_dim": axis,
                }
            )
            source_dtypes[name] = str(tensor.dtype)
            sources[name] = local.detach()
        layout = {
            "schema": 1,
            "trainers": self._trainers,
            "generators": self._generators,
            "tensors": items,
        }
        _plan(layout)
        if self._layout is not None and (
            layout != self._layout or source_dtypes != self._source_dtypes
        ):
            raise ValueError(
                "collective source geometry or dtype changed; restart the group"
            )
        for item in items:
            name = item["name"]
            shape = list(item["shape"])
            if item["shard_dim"] is not None:
                shape[item["shard_dim"]] //= self._trainers
            if tuple(sources[name].shape) != tuple(shape):
                raise ValueError(
                    f"local source shape does not match the collective plan: {name}"
                )
        # Keep the specs themselves stable: the collective client owns references.
        for item in items:
            name = item["name"]
            value = (
                sources[name]
                .to(dtype=getattr(torch, item["dtype"]), copy=True)
                .contiguous()
            )
            self._specs.setdefault(name, LocalParamSpec()).base = value
        self._layout, self._source_dtypes = layout, source_dtypes

    def release(self) -> None:
        """Release source references only after the completed collective drains."""
        for spec in self._specs.values():
            spec.base = None

    def capture(self):
        return _plan(self._receive_layout or self._layout)

    def configure_receives(self, layout):
        """Freeze the receiver-negotiated geometry before session preparation."""
        source = {key: value for key, value in layout.items() if key != "receives"}
        if source != self._layout:
            raise ValueError("receive plan describes a different source layout")
        if self._receive_layout is not None and layout != self._receive_layout:
            raise ValueError("receive geometry changed; restart the group")
        _plan(layout)
        self._receive_layout = copy.deepcopy(layout)

    def parameter_names(self):
        return list(self._specs)

    def local_params(self):
        return self._specs

    def start_new_round(self, version):
        if any(spec.base is None for spec in self._specs.values()):
            raise RuntimeError(
                "refresh source tensors before starting the next collective update"
            )

    def cleanup(self):
        self.release()


class VllmCollectiveLoader:
    """Captured source views, selective receives and the shared MX installer.

    Call ``describe_receives`` on each worker, ``negotiate_receives`` once for
    the pool, then ``configure_receives`` on both sides before preparing the
    collective session. Without negotiation, receives remain replicated.
    """

    negotiate_receives = staticmethod(negotiate_receives)

    def __init__(
        self,
        context,
        layout,
        *,
        device,
        max_receive_bytes=None,
        rank=0,
        defer_allocation=False,
    ):
        from .inference.engines.vllm.context import VllmGeneratorContext
        from .inference.engines.vllm.installer import _VllmInstaller
        from .inference.trainer_plan import TrainerTransferPlan
        from .refit.reshard.slice_plan import Shard as SourceShard
        from .refit.reshard.transfer_plan import SourceInfo, plan_transfer

        if not isinstance(context, VllmGeneratorContext):
            raise TypeError("collective installation requires VllmGeneratorContext")
        if context.vllm_config.quant_config is not None:
            raise ValueError("quantized collective refit is not qualified")
        self._layout = copy.deepcopy(layout)
        self._plan = _plan(layout)
        self._device = device
        self._rank = rank
        self._max_receive_bytes = max_receive_bytes
        self._configured_layout = None
        self._installer = _VllmInstaller(
            model=context.model,
            vllm_config=context.vllm_config,
            model_config=context.vllm_config.model_config,
            device=torch.device(device),
            convert_native_to_hf=context.convert_native_to_hf,
        )
        manifest = [
            (p.name, getattr(torch, p.dtype), p.global_shape) for p in self._plan.bulk
        ]
        capture, destinations = self._installer.capture(manifest)
        sources = {
            name: SourceInfo(
                shape,
                dtype,
                dtype.itemsize,
                [
                    SourceShard(
                        (0,) * len(shape), shape, "collective", 0, dtype.itemsize
                    )
                ],
            )
            for name, dtype, shape in manifest
        }
        logical = plan_transfer(capture, sources)
        TrainerTransferPlan.validate_capture(capture, destinations, logical)
        self._capture = capture
        by_name = {name: (shape, dtype) for name, dtype, shape in manifest}
        self._views = tuple(
            source_view(recorded, *by_name[recorded.src_name])
            for recorded in capture.copies
        )
        self._specs = {}
        self._writes = ()
        self._installed = False
        self.last_install_seconds = None
        if not defer_allocation:
            self.configure_receives(layout)

    def describe_receives(self):
        """Address-free source envelopes derived from this worker's loaders."""
        boxes = {}
        for recorded, view in zip(self._capture.copies, self._views, strict=True):
            previous = boxes.get(recorded.src_name, view.box)
            boxes[recorded.src_name] = [
                [min(a, c), max(b, d)]
                for (a, b), (c, d) in zip(previous, view.box, strict=True)
            ]
        for item in self._layout["tensors"]:
            boxes.setdefault(item["name"], [[0, n] for n in item["shape"]])
        return {
            "rank": self._rank,
            "layout": copy.deepcopy(self._layout),
            "boxes": boxes,
        }

    def configure_receives(self, layout):
        source = {key: value for key, value in layout.items() if key != "receives"}
        if source != self._layout:
            raise ValueError("receive plan describes a different source layout")
        if self._configured_layout is not None:
            if layout != self._configured_layout:
                raise ValueError("receive geometry changed; restart the group")
            return
        plan = _plan(layout)
        geometries = {
            p.name: receive_geometry(layout, p.name, self._rank) for p in plan.bulk
        }
        total = sum(
            prod(geometries[p.name][0]) * getattr(torch, p.dtype).itemsize
            for p in plan.bulk
        )
        if self._max_receive_bytes is not None and total > self._max_receive_bytes:
            raise ValueError(
                f"M2N needs {total} bytes; receive limit is {self._max_receive_bytes}"
            )
        # Prove containment before allocating any device memory.
        boxes = self.describe_receives()["boxes"]
        for name, (shape, origin, _, _) in geometries.items():
            if any(
                lo < start or hi > start + size
                for (lo, hi), start, size in zip(
                    boxes[name], origin, shape, strict=True
                )
            ):
                raise ValueError(f"receive plan omits required source weights: {name}")
        specs = {
            p.name: LocalParamSpec(
                base=torch.empty(
                    geometries[p.name][0],
                    dtype=getattr(torch, p.dtype),
                    device=self._device,
                )
            )
            for p in plan.bulk
        }
        self._writes = tuple(
            (
                index,
                replace(recorded, op_chain=recorded.op_chain[view.prefix :]),
                view.bind(
                    specs[recorded.src_name].base, geometries[recorded.src_name][1]
                ),
            )
            for index, (recorded, view) in enumerate(
                zip(self._capture.copies, self._views, strict=True)
            )
        )
        self._specs, self._plan = specs, plan
        self._configured_layout = copy.deepcopy(layout)
        self.receive_bytes = total
        self.full_receive_bytes = sum(
            prod(p.global_shape) * getattr(torch, p.dtype).itemsize for p in plan.bulk
        )
        self.selective_tensor_count = len(layout.get("receives", {}))

    def capture(self):
        if self._configured_layout is None:
            raise RuntimeError(
                "configure receives before preparing the collective session"
            )
        return self._plan

    def parameter_names(self):
        return list(self._specs)

    def local_params(self):
        return self._specs

    def start_new_round(self, version):
        self._installed = False
        self.last_install_seconds = None

    def install(self, layer_group_id):
        from .inference.plan import SourceReplayBatch

        if layer_group_id != 0 or self._installed:
            raise ValueError(
                "full-update collective loader requires exactly one layer group"
            )
        started = perf_counter()
        self._installer.install_tensors(
            SourceReplayBatch(self._writes, self._capture.replay_id)
        )
        # install_tensors synchronizes its device before returning.
        self.last_install_seconds = perf_counter() - started
        self._installed = True

    def finish(self):
        if not self._installed:
            raise RuntimeError("collective update did not install weights")

    def cleanup(self):
        self._writes = ()
        self._specs.clear()
