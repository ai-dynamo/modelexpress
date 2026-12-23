# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen expert registration and batched reads for two-way TP splits."""

import base64
import itertools
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import torch

from modelexpress.cross_topology.gpu_reads import (
    read_gpu_ranges,
    registered_destinations,
)
from modelexpress.nixl_transfer import NixlTransferManager

logger = logging.getLogger(__name__)


@contextmanager
def publish(
    model, adapter, identity, sessions, *, packed_down=False, finalized_parameters=False
):
    """Keep GPU registration provisional until the CPU manifest is serving."""
    from modelexpress.cross_topology.transfer import _rank_phase

    with ExitStack() as cleanup:
        with _rank_phase(adapter, "frozen donor registration"):
            rank = adapter.get_worker_rank()
            device = torch.cuda.current_device()
            tp = torch.distributed.get_world_size()
            if device != rank:
                raise ValueError("frozen donor requires one node with rank-local GPUs")
            torch.cuda.synchronize()
            if identity["quantization"] == "compressed-tensors":
                from .mxfp4_finalized import capture
            elif identity["quantization"] == "modelopt_fp4":
                from .nvfp4_finalized import capture
            else:
                raise ValueError("unsupported finalized expert backend")
            layout, params = capture(model, tp)
            manager = NixlTransferManager(f"final-source-{uuid.uuid4().hex}", device)
            cleanup.callback(manager.shutdown)
            registrations = params.copy()
            extras = {}
            if packed_down:
                torch.cuda.empty_cache()
                logger.info(
                    "CROSS_TOPOLOGY donor free HBM bytes=%d",
                    torch.cuda.mem_get_info()[0],
                )
                from .expert_down import pack_down, packed_manifest

                packed = pack_down(params, layout=down_layout(params))
                registrations.update(packed)
                extras["packed_down"] = packed_manifest(packed)
            if finalized_parameters:
                from .dense_snapshot import pack_source

                arena, extras["dense"] = pack_source(model, tp)
                registrations["mx_dense_snapshot"] = arena
            manager.initialize()
            metadata = manager.register_tensors(registrations, force_per_tensor=True)
        agents = adapter.all_gather_state(manager.agent_name)
        with _rank_phase(adapter, "frozen donor metadata"):
            if (
                len(agents) != tp
                or len(set(agents)) != tp
                or agents[rank] != manager.agent_name
            ):
                raise RuntimeError("incomplete frozen donor group")
            publication = {
                **extras,
                "layout": layout,
                "agents": list(agents),
                "device": device,
                "regions": {
                    name: [p.data_ptr(), p.nbytes] for name, p in params.items()
                },
                "metadata": base64.b64encode(metadata).decode(),
            }
        yield publication
        sessions.append((manager, registrations))
        cleanup.pop_all()


def validate_group(parts, tp, layout, sizes):
    if set(parts) != set(range(tp)):
        raise ValueError("incomplete GPU publication")
    agents = tuple(parts[0]["agents"])
    if len(agents) != tp or len(set(agents)) != tp:
        raise ValueError("invalid GPU agents")
    for rank, part in parts.items():
        if (
            part["layout"] != layout
            or tuple(part["agents"]) != agents
            or part["device"] != rank
        ):
            raise ValueError("mixed GPU generation or layout")
        regions = part["regions"]
        if regions.keys() != sizes.keys():
            raise ValueError("incomplete GPU regions")
        intervals = []
        for name, expected in sizes.items():
            addr, size = regions[name]
            if (
                type(addr) is not int
                or addr <= 0
                or type(size) is not int
                or size != expected
                or addr + size > 2**64
            ):
                raise ValueError("invalid GPU registration extent")
            intervals.append((addr, addr + size))
        intervals.sort()
        if any(a[1] > b[0] for a, b in itertools.pairwise(intervals)):
            raise ValueError("overlapping GPU regions")
    return agents


def _read_ranges(src, dst, half, device):
    # Each expert's fused, shuffled W13 rows split into contiguous TP halves.
    width = dst[0].nbytes
    return [
        (src + (2 * i + half) * width, dst.data_ptr() + i * width, width, device)
        for i in range(len(dst))
    ]


def _split_down(src, out, half, *, scale):
    from .expert_down import down_halves

    selected = down_halves(src, scale=scale)[half]
    out.view(selected.shape).copy_(selected)


DOWN = ("w2_weight", "w2_weight_scale")


def down_layout(params):
    return [
        (n, tuple(p.shape)) for n, p in params.items() if n.rsplit(".", 1)[1] in DOWN
    ]


def capture_parameters(layers, shapes, dtype_for, *, bind=getattr):
    """Bind a qualified expert layout to contiguous, rank-local GPU storage."""
    params = {}
    device = torch.cuda.current_device()
    for prefix, layer in layers.items():
        for key, shape in shapes.items():
            tensor = bind(layer, key)
            if (
                not tensor.is_cuda
                or tensor.device.index != device
                or tensor.dtype != dtype_for(key)
                or tuple(tensor.shape) != tuple(shape)
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"invalid finalized expert parameter {prefix}.{key}")
            params[f"{prefix}.{key}"] = tensor
    return params


def check_storage(model, params, *, aliases=None):
    owners = {p.untyped_storage().data_ptr() for p in params.values()}
    if len(owners) != len(params):
        raise ValueError("aliased finalized experts")
    for name, tensor in itertools.chain(
        model.named_parameters(remove_duplicate=False),
        model.named_buffers(remove_duplicate=False),
    ):
        if name not in params and tensor.untyped_storage().data_ptr() in owners:
            if aliases and tensor is params.get(aliases.get(name)):
                continue
            raise ValueError(f"aliased finalized experts: {name}")


class ExpertTransfer:
    down = None
    replicated = ()

    def install(self, stream, placement):
        self.transfer(stream.manager, stream)
        self.exclude_inputs(stream, placement)

    @contextmanager
    def overlap(self, stream):
        # A separate agent owns the GPU lane. Never post on one agent
        # concurrently or finalize a model before both lanes have drained.
        device = torch.cuda.current_device()
        torch.cuda.synchronize()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._read_worker, device, stream)
            try:
                yield
            finally:
                future.result()

    @torch.inference_mode()
    def _read_worker(self, device, stream):
        with (
            torch.cuda.device(device),
            torch.cuda.stream(torch.cuda.Stream(device=device)),
        ):
            self.worker_manager = NixlTransferManager(
                f"final-overlap-{uuid.uuid4().hex}", device
            )
            try:
                self.worker_manager.initialize()
                self.transfer(self.worker_manager, stream)
            finally:
                if not stream.gpu_read_in_flight:
                    self.worker_manager.shutdown()

    def bind_peer(self, manager):
        peer = manager.add_remote_agent(
            base64.b64decode(self.part["metadata"], validate=True)
        )
        expected = self.agents[self.device]
        if peer not in (expected, expected.encode()):
            raise ValueError("stale NIXL GPU registration")
        return peer

    def transfer(self, manager, stream, *, peer=None):
        start = time.perf_counter()
        if peer is None:
            peer = self.bind_peer(manager)
        # Keep scratch and destinations reachable through the stream on failure.
        prefixes, shapes = self.expert_layout()
        self.scratch = {
            k: torch.empty(v, device=stream.device, dtype=torch.uint8)
            for k, v in shapes.items()
            if self.down is None and k in DOWN
        }
        torch.cuda.synchronize()
        registered = {**self.scratch, **self.params}
        moved = 0
        with registered_destinations(manager, registered):
            for prefix in prefixes:
                ranges = []
                for family in shapes:
                    name = f"{prefix}.{family}"
                    addr, size = self.part["regions"][name]
                    if self.down is not None and family in DOWN:
                        ranges.append(self.down.read(name))
                    elif family in self.scratch:
                        ranges.append(
                            (addr, self.scratch[family].data_ptr(), size, self.device)
                        )
                    elif family in self.replicated:
                        ranges.append(
                            (addr, self.params[name].data_ptr(), size, self.device)
                        )
                    else:
                        ranges.extend(
                            _read_ranges(
                                addr, self.params[name], self.half, self.device
                            )
                        )
                moved += read_gpu_ranges(stream, manager, peer, ranges)
                for family, src in self.scratch.items():
                    dst = self.params[f"{prefix}.{family}"].detach().view(torch.uint8)
                    _split_down(src, dst, self.half, scale=family.endswith("scale"))
                torch.cuda.synchronize()
        self.scratch.clear()
        logger.info(
            "CROSS_TOPOLOGY finalized GPU experts tensors=%d bytes=%d seconds=%.6f",
            len(self.params),
            moved,
            time.perf_counter() - start,
        )
