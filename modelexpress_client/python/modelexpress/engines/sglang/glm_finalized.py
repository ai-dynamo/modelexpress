# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen GLM-5.3 NVFP4 expert snapshots for SGLang 0.5.22, TP4 to TP8."""

import base64
import itertools
import logging
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from modelexpress.nixl_transfer import NixlTransferManager

logger = logging.getLogger(__name__)
_SHUFFLE_LOCK = threading.Lock()
_LAYOUT = "glm53-nvfp4-trtllm-sglang-0.5.22-tp4-v1"
_REVISION = "6e389189d564d9d3e4ea7fa284fe91f136d8ae2a"
_SHAPES = {
    "w13_weight": (256, 1024, 3072),
    "w13_weight_scale": (256, 1024, 384),
    "w2_weight": (256, 6144, 256),
    "w2_weight_scale": (256, 6144, 32),
}
_PREFIXES = tuple(f"model.layers.{i}.mlp.experts" for i in range(3, 78))


def _parameters(model, *, target):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.version import __version__

    if (
        __version__.split("+")[0] != "0.5.22"
        or model.num_fused_shared_experts
        or type(model).__module__ != "sglang.srt.models.glm4_moe"
        or type(model).__name__ != "GlmMoeDsaForCausalLM"
    ):
        raise ValueError("unqualified SGLang expert layout")
    locations = get_global_expert_location_metadata()
    modules = dict(model.named_modules())
    params = {}
    for prefix in _PREFIXES:
        layer = modules[prefix]
        method = layer.quant_method
        if (
            type(method) is not ModelOptNvFp4FusedMoEMethod
            or not method.enable_flashinfer_trtllm_moe
            or not method.use_flashinfer_trtllm_weight_layout
            or method.load_up_proj_weight_first
            or not layer.moe_runner_config.is_gated
            or layer.moe_tp_size != (8 if target else 4)
            or layer.moe_tp_rank != torch.distributed.get_rank()
            or layer.moe_ep_size != 1
            or layer.use_presharded_weights
            or layer.num_local_experts != 256
            or layer._expert_storage_rank != 0
            or layer._num_local_routed != 256
            or getattr(layer, "inference_moe_w13_interleaved", False)
            or (
                locations is not None
                and any(
                    locations.logical_to_all_physical(layer.layer_id, i) != [i]
                    for i in range(256)
                )
            )
        ):
            raise ValueError(f"unqualified finalized expert layout for {prefix}")
        for family, dims in _SHAPES.items():
            param = getattr(layer, family)
            shape = list(dims)
            if target:
                shape[1 if family.startswith("w13") else 2] //= 2
            dtype = torch.float8_e4m3fn if family.endswith("scale") else torch.uint8
            if (
                not param.is_cuda
                or param.device.index != torch.cuda.current_device()
                or param.dtype != dtype
                or list(param.shape) != shape
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"unexpected finalized expert parameter {prefix}.{family}"
                )
            params[f"{prefix}.{family}"] = param
    return params


def publish(model, adapter, identity, sessions, *, packed_down=False, gpu_only=False):
    rank = adapter.get_worker_rank()
    device = torch.cuda.current_device()
    if (
        torch.distributed.get_world_size() != 4
        or device != rank
        or identity["checkpoint_revision"] != _REVISION
        or identity["quantization"] != "modelopt_fp4"
    ):
        raise ValueError("frozen experts require GLM-5.3 NVFP4 TP4 on one node")
    torch.cuda.synchronize()
    params = _parameters(model, target=False)
    manager = NixlTransferManager(f"final-source-{uuid.uuid4().hex}", device)
    registrations = params.copy()
    extras = {}
    sessions.append((manager, registrations))
    if packed_down or gpu_only:
        torch.cuda.empty_cache()
        logger.info(
            "CROSS_TOPOLOGY donor free HBM bytes=%d", torch.cuda.mem_get_info()[0]
        )
    if gpu_only:
        from .glm_gpu_only import pack_source

        registrations["mx_dense"], extras["dense"] = pack_source(model)
    if packed_down:
        from .glm_down import pack_down, packed_manifest

        packed = pack_down(params)
        registrations.update(packed)
        extras["packed_down"] = packed_manifest(packed)
    manager.initialize()
    metadata = manager.register_tensors(registrations, force_per_tensor=True)
    agents = adapter.all_gather_state(manager.agent_name)
    if len(set(agents)) != 4 or agents[rank] != manager.agent_name:
        raise RuntimeError("incomplete frozen donor group")
    return {
        **extras,
        "layout": _LAYOUT,
        "agents": list(agents),
        "device": device,
        "regions": {name: [p.data_ptr(), p.numel()] for name, p in params.items()},
        "metadata": base64.b64encode(metadata).decode(),
    }


def _validate_group(parts):
    if set(parts) != set(range(4)):
        raise ValueError("incomplete TP4 GPU publication")
    agents = tuple(parts[0]["agents"])
    if len(agents) != 4 or len(set(agents)) != 4:
        raise ValueError("invalid GPU agents")
    for rank, part in parts.items():
        if (
            part["layout"] != _LAYOUT
            or tuple(part["agents"]) != agents
            or part["device"] != rank
        ):
            raise ValueError("mixed GPU generation or layout")
        regions = part["regions"]
        if len(regions) != len(_SHAPES) * len(_PREFIXES):
            raise ValueError("incomplete GPU regions")
        intervals = []
        for prefix in _PREFIXES:
            for family, shape in _SHAPES.items():
                addr, size = regions[f"{prefix}.{family}"]
                if (
                    type(addr) is not int
                    or addr <= 0
                    or type(size) is not int
                    or size != math.prod(shape)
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
    width = dst[0].numel()
    return [
        (src + (2 * i + half) * width, dst.data_ptr() + i * width, width, device)
        for i in range(len(dst))
    ]


def _split_down(src, out, half, *, scale):
    if scale:
        # FlashInfer stores W2 block scales in 512-byte tiles.
        src = src.view(256, 48, 8, 512)
        out = out.view(256, 48, 4, 512)
    out.copy_(src.chunk(2, dim=2)[half])


def install_gpu_only(adapter, model, stream, quantization):
    from .glm_gpu_only import DenseWeights

    rank = adapter.get_global_rank()
    error = None
    try:
        if (
            torch.distributed.get_world_size() != 8
            or quantization != "modelopt_fp4"
            or stream.verify_checksums
            or stream.receive_mode != "batched"
        ):
            raise ValueError("gpu_only requires unverified batched GLM NVFP4 TP8")
        stream.finalized = FinalizedExperts(
            model,
            None,
            stream.gpu_parts,
            rank,
            stream.revision,
            packed_down=stream.packed_down,
        )
        stream.dense = DenseWeights(model, stream.gpu_parts, rank)
        peer = stream.finalized.bind_peer(stream.manager)
        stream.dense.prepare(stream, peer)
    except Exception as exc:  # noqa: BLE001 - All ranks must vote before GPU writes.
        error = f"{type(exc).__name__}: {exc}"
    for failure in adapter.all_gather_state(error):
        if failure is not None:
            raise RuntimeError(f"GPU-only planning failed: {failure}")
    stream.finalized.transfer(stream.manager, stream.device, peer=peer)
    stream.dense.install(stream)
    stream.complete = True


class FinalizedExperts:
    down = None

    def __init__(self, model, placement, parts, rank, revision, *, packed_down=False):
        if revision != _REVISION:
            raise ValueError("unqualified GLM checkpoint")
        self.agents = _validate_group(parts)
        self.device, self.half = divmod(rank, 2)
        self.part = parts[self.device]
        self.params = _parameters(model, target=True)
        addresses = {p.untyped_storage().data_ptr() for p in self.params.values()}
        if len(addresses) != len(self.params) or any(
            name not in self.params and p.untyped_storage().data_ptr() in addresses
            for name, p in model.named_parameters(remove_duplicate=False)
        ):
            raise ValueError("aliased finalized experts")

        if packed_down:
            from .glm_down import PackedDown

            self.down = PackedDown(parts, rank, self.params)
        if placement is None:
            return
        self.replaced = set(placement.direct)
        self.replaced.update(
            name
            for name, (_, key, _, _) in placement.staged.items()
            if key in self.params
        )
        expected_parents = {k for k in self.params if ".w13_" in k}
        if (
            len(self.replaced) != len(_PREFIXES) * 256 * 6
            or placement.parents.keys() != expected_parents
        ):
            raise ValueError("incomplete GLM expert coverage")

    def install(self, stream, placement):
        self.transfer(stream.manager, stream.device)
        self.exclude_inputs(stream, placement)

    @contextmanager
    def overlap(self, stream):
        # A separate agent owns the GPU lane. Never post on one agent
        # concurrently or finalize a model before both lanes have drained.
        device = torch.cuda.current_device()
        torch.cuda.synchronize()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._read_worker, device)
            try:
                yield
            finally:
                future.result()

    @torch.inference_mode()
    def _read_worker(self, device):
        with (
            torch.cuda.device(device),
            torch.cuda.stream(torch.cuda.Stream(device=device)),
        ):
            self.worker_manager = NixlTransferManager(
                f"final-overlap-{uuid.uuid4().hex}", device
            )
            self.worker_manager.initialize()
            self.transfer(self.worker_manager, torch.device("cuda", device))
            self.worker_manager.shutdown()

    def bind_peer(self, manager):
        peer = manager.add_remote_agent(
            base64.b64decode(self.part["metadata"], validate=True)
        )
        expected = self.agents[self.device]
        if peer not in (expected, expected.encode()):
            raise ValueError("stale NIXL GPU registration")
        return peer

    def transfer(self, manager, device, *, peer=None):
        start = time.perf_counter()
        if peer is None:
            peer = self.bind_peer(manager)
        # Keep scratch and destinations reachable through the stream on failure.
        self.scratch = {
            k: torch.empty(v, device=device, dtype=torch.uint8)
            for k, v in _SHAPES.items()
            if self.down is None and k.startswith("w2")
        }
        torch.cuda.synchronize()
        registered = {**self.scratch, **self.params}
        manager.register_additional_tensors(registered)
        moved = 0
        for prefix in _PREFIXES:
            ranges = []
            for family in _SHAPES:
                name = f"{prefix}.{family}"
                addr, size = self.part["regions"][name]
                if self.down is not None and family.startswith("w2"):
                    ranges.append(self.down.read(name))
                elif family in self.scratch:
                    ranges.append(
                        (addr, self.scratch[family].data_ptr(), size, self.device)
                    )
                else:
                    ranges.extend(
                        _read_ranges(addr, self.params[name], self.half, self.device)
                    )
            posted = manager.post_read_batch(
                peer, ranges, mem_type="VRAM", local_mem_type="VRAM"
            )
            nbytes, count, _ = manager.await_read_batches([posted], timeout_seconds=60)
            if count != len(ranges) or nbytes != sum(r[2] for r in ranges):
                raise RuntimeError("incomplete finalized expert batch")
            moved += nbytes
            for family, src in self.scratch.items():
                dst = self.params[f"{prefix}.{family}"].detach().view(torch.uint8)
                _split_down(src, dst, self.half, scale=family.endswith("scale"))
            torch.cuda.synchronize()
        manager.deregister_tensors(list(registered))
        self.scratch.clear()
        logger.info(
            "CROSS_TOPOLOGY finalized GPU experts tensors=%d bytes=%d seconds=%.6f",
            len(self.params),
            moved,
            time.perf_counter() - start,
        )

    def exclude_inputs(self, stream, placement):
        stream.shapes = {
            k: v for k, v in stream.shapes.items() if k not in self.replaced
        }
        placement.parents.clear()
        placement.direct.clear()
        placement.windows.clear()
        for key in self.replaced:
            placement.staged.pop(key, None)

    def postprocess(self, adapter, result):
        from sglang.srt.layers.quantization import utils

        # Keep SGLang's own scale, alias and padding logic. Intercept only the
        # four-tensor transform for the precise destinations already installed.
        destinations = {self.params[f"{p}.w13_weight"].data_ptr(): p for p in _PREFIXES}
        pending = set(destinations)

        def prepared(w13, w2, s13, s2, *args, **kwargs):
            prefix = destinations.get(w13.data_ptr())
            if prefix is None:
                return native(w13, w2, s13, s2, *args, **kwargs)
            if w13.data_ptr() not in pending:
                raise RuntimeError("duplicate finalized expert postprocessing")
            pending.remove(w13.data_ptr())
            if any(
                x.data_ptr() != self.params[f"{prefix}.{k}"].data_ptr()
                for x, k in zip((w13, s13, w2, s2), _SHAPES)
            ):
                raise RuntimeError("rebound finalized weights before postprocessing")
            return w13, s13, w2, s2

        with _SHUFFLE_LOCK:
            native = utils.prepare_static_weights_for_trtllm_fp4_moe
            utils.prepare_static_weights_for_trtllm_fp4_moe = prepared
            try:
                result = adapter.after_weight_iter_load(result)
            finally:
                utils.prepare_static_weights_for_trtllm_fp4_moe = native
        if pending:
            raise RuntimeError("incomplete finalized expert postprocessing")
        return result
