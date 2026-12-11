# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental HF input capture and TP-to-TP loading with explicit endpoints.

HTTP carries only immutable metadata. Weight bytes use the existing MX domain
planner and NIXL transport. No discovery, election, refit or disk fallback.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import torch
from modelexpress_rl.refit.reshard.slice_plan import Shard, plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport
from modelexpress_rl.refit.reshard.types import RecordedCopy

from modelexpress.load_strategy.context import LoadResult
from modelexpress.nixl_transfer import NixlTransferManager

from .adapter import SglangAdapter

logger = logging.getLogger(__name__)
# Also retain buffers on failed transfers: completion may be unknown.
_sessions: list[object] = []
_SCHEMA = "mx.sglang.hf-inputs.v2"


def tensor_digest(tensor: torch.Tensor) -> str:
    raw = (
        tensor.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )
    return hashlib.sha256(raw).hexdigest()


def checkpoint_dtype(name):
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"unsupported checkpoint dtype: {name}")
    return dtype


class CheckpointCapture:
    """Retain disjoint copies before the native loader can mutate its inputs."""

    def __init__(self, rank, tp, device, max_bytes):
        if not 0 <= rank < tp:
            raise ValueError("invalid source TP rank")
        self.rank, self.tp, self.device = rank, tp, device
        self.max_bytes = max_bytes
        self.catalog = {}
        self.shards = {}
        self.bytes = 0
        self.complete = False

    def __call__(self, weights):
        for name, tensor in weights:
            if name in self.catalog:
                raise ValueError(f"duplicate checkpoint tensor: {name}")
            if tensor.layout != torch.strided or tensor.numel() == 0:
                raise ValueError(f"unsupported checkpoint tensor: {name}")
            shape = tuple(tensor.shape)
            self.catalog[name] = {
                "shape": list(shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
            }
            offset = [0] * tensor.ndim
            if tensor.ndim:
                start = shape[0] * self.rank // self.tp
                end = shape[0] * (self.rank + 1) // self.tp
                offset[0] = start
                view = tensor[start:end]
            else:
                view = tensor if self.rank == 0 else None
            if view is not None and view.numel():
                self.bytes += view.numel() * view.element_size()
                if self.bytes > self.max_bytes:
                    raise ValueError("captured source shards exceed staging budget")
                # copy=True protects CPU inputs too; preserve original checkpoint dtype.
                retained = view.detach().to(device=self.device, copy=True).contiguous()
                self.shards[name] = (retained, tuple(offset), shape)
            yield name, tensor
        self.complete = True

    def validate_group(self, adapter):
        state = (self.complete, self.catalog)
        states = adapter.all_gather_state(state)
        if not self.complete or not self.catalog or any(s != state for s in states):
            raise ValueError("source ranks must consume the same complete HF stream")


def validate_domains(shape, shards, element_size=2):
    """Disjoint, in-bounds boxes with exact total volume cover the full tensor."""
    volume = 0
    boxes = []
    for shard in shards:
        if len(shard.shape) != len(shape) or len(shard.shard_offset) != len(shape):
            raise ValueError("source domain rank mismatch")
        box = tuple(
            zip(
                shard.shard_offset,
                (o + n for o, n in zip(shard.shard_offset, shard.shape)),
            )
        )
        if any(
            n <= 0 or lo < 0 or hi > full
            for n, (lo, hi), full in zip(shard.shape, box, shape)
        ):
            raise ValueError("source domain out of bounds")
        if any(
            all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(box, old))
            for old in boxes
        ):
            raise ValueError("overlapping source domains")
        if shard.elsize != element_size or shard.addr <= 0:
            raise ValueError("invalid source registration")
        boxes.append(box)
        volume += math.prod(shard.shape)
    if volume != math.prod(shape):
        raise ValueError("incomplete source domains")


def plan_tensor(name, tensor, shards):
    validate_domains(tuple(tensor.shape), shards, tensor.element_size())
    copy = RecordedCopy(
        name, (), name, 0, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype
    )
    runs = plan_pull(
        copy,
        tensor.shape,
        tensor.dtype,
        tensor.element_size(),
        shards,
        buffer_indices=tuple(range(len(shards))),
    )
    return [
        ReadDescriptor(
            shards[r.source_buffer].session,
            shards[r.source_buffer].addr + r.src_byte,
            tensor.data_ptr() + r.dst_byte,
            r.nbytes,
        )
        for r in runs
    ]


def _publish(capture, adapter, options, identity):
    rank = adapter.get_worker_rank()
    tp = adapter.build_identity().tensor_parallel_size
    shards = capture.shards
    tensors = {name: item[0] for name, item in shards.items()}
    torch.cuda.synchronize()
    manager = NixlTransferManager(
        f"cross-source-{uuid.uuid4().hex}", adapter.get_device_id()
    )
    _sessions.append((manager, tensors))
    manager.initialize()
    metadata = manager.register_tensors(tensors)
    manifest = dict(
        identity,
        rank=rank,
        tp=tp,
        catalog=list(capture.catalog.items()),
        agent=manager.agent_name,
        device=adapter.get_device_id(),
        metadata=base64.b64encode(metadata).decode(),
        tensors={
            name: {
                "shape": list(full),
                "offset": list(offset),
                "local_shape": list(t.shape),
                "addr": t.data_ptr(),
                "digest": tensor_digest(t),
            }
            for name, (t, offset, full) in shards.items()
        },
    )
    payload = json.dumps(manifest).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/manifest":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(
        (options.get("bind_host", "0.0.0.0"), int(options.get("port", 19000)) + rank),
        Handler,
    )
    _sessions.append(server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info(
        "CROSS_TOPOLOGY_SOURCE rank=%d tp=%d tensors=%d bytes=%d",
        rank,
        tp,
        len(tensors),
        sum(t.numel() * t.element_size() for t in tensors.values()),
    )


def _receive(adapter, options, identity):
    urls = options.get("source_urls", [])
    if not urls:
        raise ValueError("target requires explicit source_urls")
    manifests = []
    for url in urls:
        with urlopen(url, timeout=15) as response:
            payload = response.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise ValueError("source manifest too large")
        manifest = json.loads(payload)
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("source checkpoint, config or group mismatch")
        manifests.append(manifest)
    if {m["rank"] for m in manifests} != set(range(len(manifests))) or any(
        m["tp"] != len(manifests) for m in manifests
    ):
        raise ValueError("source group must contain each TP rank exactly once")
    # Threaded checkpoint readers may yield files in different orders per rank.
    catalog = manifests[0]["catalog"]
    specs = dict(catalog)
    if not specs or any(dict(m["catalog"]) != specs for m in manifests):
        raise ValueError("source tensor catalogs differ")
    if any(len(dict(m["catalog"])) != len(m["catalog"]) for m in manifests):
        raise ValueError("duplicate checkpoint tensor in catalog")
    if set().union(*(m["tensors"] for m in manifests)) != set(specs):
        raise ValueError("source tensor catalog mismatch")
    shapes = {name: tuple(spec["shape"]) for name, spec in specs.items()}
    if any(any(not isinstance(n, int) or n <= 0 for n in s) for s in shapes.values()):
        raise ValueError("invalid checkpoint shape")
    dtypes = {name: checkpoint_dtype(spec["dtype"]) for name, spec in specs.items()}
    sizes = {
        name: torch.empty((), dtype=dtype).element_size()
        for name, dtype in dtypes.items()
    }
    budget = int(options.get("max_staging_bytes", 2 * 1024**3))
    if sum(math.prod(shape) * sizes[name] for name, shape in shapes.items()) > budget:
        raise ValueError("full HF loader inputs exceed staging budget")
    domains = {}
    for name, shape in shapes.items():
        entries = [(m, m["tensors"][name]) for m in manifests if name in m["tensors"]]
        if any(tuple(t["shape"]) != shape for _, t in entries):
            raise ValueError(f"source shape mismatch: {name}")
        domains[name] = [
            Shard(
                tuple(t["offset"]),
                tuple(t["local_shape"]),
                m["agent"],
                int(t["addr"]),
                sizes[name],
                t["digest"],
            )
            for m, t in entries
        ]
        validate_domains(shape, domains[name], sizes[name])
    buffers = {
        name: torch.empty(shape, dtype=dtypes[name], device=adapter.target_device)
        for name, shape in shapes.items()
    }
    manager = NixlTransferManager(
        f"cross-target-{uuid.uuid4().hex}", adapter.get_device_id()
    )
    session = (manager, buffers)
    _sessions.append(session)
    manager.initialize()
    manager.register_tensors(buffers)
    agents = {
        m["agent"]: manager.add_remote_agent(
            base64.b64decode(m["metadata"], validate=True)
        )
        for m in manifests
    }
    transport = NixlReshardTransport(
        manager,
        agents,
        {m["agent"]: m["device"] for m in manifests},
        timeout_seconds=60,
    )
    start = time.perf_counter()
    for name, tensor in buffers.items():
        transport.read(plan_tensor(name, tensor, domains[name]))
        for shard in domains[name]:
            view = tensor[
                tuple(slice(o, o + n) for o, n in zip(shard.shard_offset, shard.shape))
            ]
            if tensor_digest(view) != shard.digest:
                raise ValueError(f"received shard checksum mismatch: {name}")
    logger.info(
        "CROSS_TOPOLOGY_RECEIVED rank=%d tensors=%d bytes=%d seconds=%.6f verified=true",
        adapter.get_worker_rank(),
        len(buffers),
        transport.bytes_moved,
        time.perf_counter() - start,
    )
    return buffers, session


def load_cross_topology(model, load_config, model_config, device_config, raw_options):
    options = json.loads(raw_options)
    config = model_config.hf_config
    adapter = SglangAdapter(load_config, model_config, device_config)
    native_identity = adapter.build_identity()
    if (
        getattr(model_config, "quantization", None)
        or getattr(config, "quantization_config", None)
        or native_identity.pipeline_parallel_size != 1
        or torch.distributed.get_world_size() != native_identity.tensor_parallel_size
    ):
        raise ValueError(
            "cross-topology POC requires unquantized models with TP, PP=DP=1"
        )
    if (
        options.get("role") not in ("source", "target")
        or not options.get("checkpoint_revision")
        or not options.get("group_id")
    ):
        raise ValueError("role, checkpoint_revision and unique group_id are required")
    config_dict = config.to_dict()
    for key in ("_name_or_path", "_commit_hash", "transformers_version"):
        config_dict.pop(key, None)
    config_digest = hashlib.sha256(
        json.dumps(config_dict, sort_keys=True).encode()
    ).hexdigest()
    identity = {
        "schema": _SCHEMA,
        "config_digest": config_digest,
        "checkpoint_revision": options["checkpoint_revision"],
        "group_id": options["group_id"],
        "model_dtype": str(model_config.dtype),
    }
    result = LoadResult(value=model, model=model)
    if options["role"] == "source":
        capture = CheckpointCapture(
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
            adapter.target_device,
            int(options.get("max_staging_bytes", 2 * 1024**3)),
        )
        result = adapter.load_via_native(result, weight_iter_transform=capture)
        capture.validate_group(adapter)
        _publish(capture, adapter, options, identity)
    else:
        buffers, session = _receive(adapter, options, identity)
        result = adapter.apply_weight_iter(result, iter(buffers.items()))
        torch.cuda.synchronize()
        session[0].shutdown()
        _sessions.remove(session)
        buffers.clear()
        result = adapter.after_weight_iter_load(result)
        torch.cuda.synchronize()
        states = adapter.all_gather_state("installed")
        if any(state != "installed" for state in states):
            raise RuntimeError("incomplete target installation")
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
