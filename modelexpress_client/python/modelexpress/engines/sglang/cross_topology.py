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
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import torch

from modelexpress.load_strategy.context import LoadResult
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress_rl.refit.reshard.slice_plan import Shard, plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport
from modelexpress_rl.refit.reshard.types import RecordedCopy

from .adapter import SglangAdapter

logger = logging.getLogger(__name__)
# Also retain buffers on failed transfers: completion may be unknown.
_sessions: list[object] = []
_SCHEMA = "mx.sglang.hf-inputs.v4"
_CAPTURE_CHUNK_BYTES = 64 * 1024**2


def tensor_digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def checkpoint_dtype(name):
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"unsupported checkpoint dtype: {name}")
    return dtype


class CheckpointCapture:
    """Retain disjoint copies before the native loader can mutate its inputs."""

    def __init__(self, rank, tp, device, max_bytes, *, pin_memory=False):
        if not 0 <= rank < tp:
            raise ValueError("invalid source TP rank")
        self.rank, self.tp, self.device = rank, tp, device
        self.max_bytes = max_bytes
        self.pin_memory = pin_memory
        self.catalog = {}
        self.shards = {}
        self.arenas = []
        self.allocated_bytes = 0
        self._arena_used = 0
        self.bytes = 0
        self.complete = False
        self.failure = None

    def __call__(self, weights):
        for name, tensor in weights:
            self._capture(name, tensor)
            yield name, tensor
        self.complete = True

    def during_load(self, weights):
        # Keep supplying native inputs after a staging failure so peers can
        # finish any engine collectives before voting down the publication.
        for name, tensor in weights:
            if self.failure is None:
                try:
                    self._capture(name, tensor)
                except Exception as exc:  # noqa: BLE001 - report after native load
                    self.failure = f"{type(exc).__name__}: {exc}"
            yield name, tensor
        self.complete = self.failure is None

    def _capture(self, name, tensor):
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
            # Copy before the native loader can mutate the original input.
            retained = self._allocate(view.shape, view.dtype)
            retained.copy_(view.detach())
            self.shards[name] = (retained, tuple(offset), shape)

    def _allocate(self, shape, dtype):
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        offset = (self._arena_used + 255) // 256 * 256
        if not self.arenas or offset + nbytes > self.arenas[-1].numel():
            available = self.max_bytes - self.allocated_bytes
            if nbytes > available:
                raise ValueError("source capture allocation exceeds staging budget")
            size = min(max(_CAPTURE_CHUNK_BYTES, nbytes), available)
            self.arenas.append(
                torch.empty(
                    size,
                    dtype=torch.uint8,
                    device=self.device,
                    pin_memory=self.pin_memory,
                )
            )
            self.allocated_bytes += size
            offset = 0
        self._arena_used = offset + nbytes
        return self.arenas[-1][offset : self._arena_used].view(dtype).reshape(shape)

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


def _publication_id(members, tp):
    """Bind the group to one set of per-load NIXL agent UUIDs."""
    ordered = sorted(members)
    if [rank for rank, _ in ordered] != list(range(tp)) or len(
        {agent for _, agent in ordered}
    ) != tp:
        raise ValueError("expected one unique source agent per TP rank")
    return hashlib.sha256(json.dumps(ordered).encode()).hexdigest()


def _region_bounds(regions):
    starts, ends = [], []
    for addr, size in regions:
        if (
            type(addr) is not int
            or type(size) is not int
            or addr <= 0
            or size <= 0
            or addr + size > 2**64
            or (ends and addr < ends[-1])
        ):
            raise ValueError("invalid registered CPU arena")
        starts.append(addr)
        ends.append(addr + size)
    return starts, ends


def _check_binding(bounds, addr, nbytes):
    starts, ends = bounds
    if type(addr) is not int or nbytes <= 0:
        raise ValueError("invalid source shard binding")
    region = bisect_right(starts, addr) - 1
    if region < 0 or addr + nbytes > ends[region]:
        raise ValueError("source shard exceeds registered arena")


@contextmanager
def _rank_phase(adapter, stage):
    """All ranks must finish a local phase before any can advance."""
    error = None
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - report local failures to peers
        error = f"{type(exc).__name__}: {exc}"
    for rank, failure in enumerate(adapter.all_gather_state(error)):
        if failure is not None:
            raise ValueError(f"{stage} failed: rank {rank}: {failure}")


def _publish(capture, adapter, options, identity):
    rank = adapter.get_worker_rank()
    tp = adapter.build_identity().tensor_parallel_size
    shards = capture.shards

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

    with ExitStack() as cleanup:
        error = agent = None
        try:
            torch.cuda.synchronize()
            manager = NixlTransferManager(
                f"cross-source-{uuid.uuid4().hex}", adapter.get_device_id()
            )
            cleanup.callback(manager.shutdown)
            agent = manager.agent_name
            registrations = {str(i): arena for i, arena in enumerate(capture.arenas)}
            manager.initialize()
            metadata = manager.register_tensors(registrations)
            server = ThreadingHTTPServer(
                (
                    options.get("bind_host", "0.0.0.0"),
                    int(options.get("port", 19000)) + rank,
                ),
                Handler,
            )
            cleanup.callback(server.server_close)
        except Exception as exc:  # noqa: BLE001 - vote before serving any manifest
            error = f"{type(exc).__name__}: {exc}"
        states = adapter.all_gather_state((rank, agent, error))
        for _, _, failure in states:
            if failure is not None:
                raise ValueError(f"source registration failed: {failure}")
        members = [(r, agent) for r, agent, _ in states]
        with _rank_phase(adapter, "source manifest"):
            manifest = dict(
                identity,
                publication_id=_publication_id(members, tp),
                regions=sorted([a.data_ptr(), a.nbytes] for a in capture.arenas),
                rank=rank,
                tp=tp,
                catalog=list(capture.catalog.items()),
                agent=manager.agent_name,
                device=0,
                memory_type="DRAM",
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

        threading.Thread(target=server.serve_forever, daemon=True).start()
        _sessions.extend(((manager, registrations), server))
        cleanup.pop_all()
    logger.info(
        "CROSS_TOPOLOGY_SOURCE rank=%d tp=%d tensors=%d bytes=%d",
        rank,
        tp,
        len(shards),
        sum(t.nbytes for t, _, _ in shards.values()),
    )


def receive_settings(options):
    verify = options.get("verify_checksums", False)
    if not isinstance(verify, bool):
        raise TypeError("verify_checksums must be a JSON boolean")
    mode = options.get("receive_mode", "batched")
    if mode not in ("per_tensor", "tiny", "batched"):
        raise ValueError("receive_mode must be per_tensor, tiny or batched")
    settings = {"verify_checksums": verify, "receive_mode": mode}
    for name, default in (
        ("max_staging_bytes", 2 * 1024**3),
        ("max_batch_bytes", 64 * 1024**2),
        ("max_batch_descriptors", 4096),
    ):
        value = options.get(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        settings[name] = value
    if settings["max_batch_descriptors"] > 65536:
        raise ValueError("max_batch_descriptors must not exceed 65536")
    return settings


def _read_manifest(url, options):
    limit = int(options.get("max_manifest_bytes", 8 * 1024**2))
    if not 0 < limit <= 256 * 1024**2:
        raise ValueError("max_manifest_bytes must be between 1 and 256 MiB")
    with urlopen(url, timeout=15) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("source manifest too large")
    return json.loads(payload)


def _native_metadata(options, identity, settings):
    urls = options.get("source_urls", [])
    if not urls:
        raise ValueError("target requires explicit source_urls")
    manifests = []
    for url in urls:
        manifest = _read_manifest(url, options)
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("source checkpoint, config or group mismatch")
        manifests.append(manifest)
    if {m["rank"] for m in manifests} != set(range(len(manifests))) or any(
        type(m["rank"]) is not int
        or type(m["tp"]) is not int
        or m["tp"] != len(manifests)
        for m in manifests
    ):
        raise ValueError("source group must contain each TP rank exactly once")
    manifests.sort(key=lambda m: m["rank"])
    publication = _publication_id(
        [(m["rank"], m["agent"]) for m in manifests], len(manifests)
    )
    if any(m.get("publication_id") != publication for m in manifests):
        raise ValueError("mixed or incomplete source publication")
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
    if any(any(type(n) is not int or n <= 0 for n in s) for s in shapes.values()):
        raise ValueError("invalid checkpoint shape")
    dtypes = {name: checkpoint_dtype(spec["dtype"]) for name, spec in specs.items()}
    sizes = {
        name: torch.empty((), dtype=dtype).element_size()
        for name, dtype in dtypes.items()
    }
    budget = int(options.get("max_staging_bytes", 2 * 1024**3))
    if budget <= 0 or any(
        math.prod(shape) * sizes[name] > budget for name, shape in shapes.items()
    ):
        raise ValueError("an HF loader input exceeds staging budget")
    if any(m.get("memory_type") != "DRAM" or m["device"] != 0 for m in manifests):
        raise ValueError("source must publish host checkpoint shards")
    bounds = {m["agent"]: _region_bounds(m["regions"]) for m in manifests}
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
                t["addr"],
                sizes[name],
                t["digest"],
            )
            for m, t in entries
        ]
        validate_domains(shape, domains[name], sizes[name])
        for shard in domains[name]:
            _check_binding(
                bounds[shard.session], shard.addr, math.prod(shard.shape) * sizes[name]
            )
    return manifests, shapes, dtypes, domains


def _receive(adapter, options, identity):
    error = publication = None
    try:
        settings = receive_settings(options)
        manifests, shapes, dtypes, domains = _native_metadata(
            options, identity, settings
        )
        publication = manifests[0]["publication_id"]
    except Exception as exc:  # noqa: BLE001 - all ranks must vote even on local failure
        error = f"{type(exc).__name__}: {exc}"
    states = adapter.all_gather_state((error, publication))
    for failure, _ in states:
        if failure is not None:
            raise ValueError(f"source publication rejected: {failure}")
    if any(value != publication for _, value in states):
        raise ValueError("target ranks saw different source publications")
    with ExitStack() as cleanup:
        with _rank_phase(adapter, "source binding"):
            manager = NixlTransferManager(
                f"cross-target-{uuid.uuid4().hex}", adapter.get_device_id()
            )
            cleanup.callback(manager.shutdown)
            stream = ReceivedWeights(
                manager, shapes, dtypes, domains, adapter.target_device, **settings
            )
            agents = {}
            manager.initialize()
            for manifest in manifests:
                expected = manifest["agent"]
                peer = manager.add_remote_agent(
                    base64.b64decode(manifest["metadata"], validate=True)
                )
                if peer not in (expected, expected.encode()):
                    raise ValueError("stale NIXL CPU registration")
                agents[expected] = peer
            stream.transport = NixlReshardTransport(
                manager,
                agents,
                {m["agent"]: m["device"] for m in manifests},
                session_to_memory={m["agent"]: m["memory_type"] for m in manifests},
                local_mem_type="VRAM",
                timeout_seconds=60,
            )
        _sessions.append(stream)
        cleanup.pop_all()
    return stream


def _receive_buffer(shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


class ReceivedWeights:
    """Preserve native input ownership while amortizing RDMA registrations.

    Tiny slots are never reused. General arena inputs are copied into independent
    storage before native handoff. Failed reads retain all arenas through the
    session owner because releasing a transfer handle does not prove completion.
    """

    def __init__(
        self,
        manager,
        shapes,
        dtypes,
        domains,
        device="cpu",
        *,
        verify_checksums=False,
        receive_mode="per_tensor",
        max_staging_bytes=2 * 1024**3,
        max_batch_bytes=64 * 1024**2,
        max_batch_descriptors=4096,
    ):
        self.manager = manager
        self.device = device
        self.shapes, self.dtypes, self.domains = shapes, dtypes, domains
        self.verify_checksums = verify_checksums
        self.receive_mode = receive_mode
        self.max_staging_bytes = max_staging_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_batch_descriptors = max_batch_descriptors
        self.transport = None
        self.pending = None
        self.arenas = {}
        self.tiny_views = {}
        self.arena_names = {}
        self.started = self.complete = False
        self.peak_registered_bytes = 0
        self.receive_seconds = 0.0
        self.copy_seconds = 0.0
        self.read_batches = self.verified_inputs = self.registration_calls = 0

    def _verify(self, name, tensor):
        if not self.verify_checksums:
            return
        for shard in self.domains[name]:
            view = tensor[
                tuple(slice(o, o + n) for o, n in zip(shard.shard_offset, shard.shape))
            ]
            if tensor_digest(view) != shard.digest:
                raise ValueError(f"received shard checksum mismatch: {name}")
        self.verified_inputs += 1

    def _size(self, name):
        return math.prod(self.shapes[name]) * self.dtypes[name].itemsize

    def _view(self, arena, name, offset):
        return (
            arena[offset : offset + self._size(name)]
            .view(self.dtypes[name])
            .reshape(self.shapes[name])
        )

    def _prepare_arenas(self):
        largest = max(self._size(name) for name in self.shapes)
        if largest > self.max_staging_bytes:
            raise ValueError("an HF loader input exceeds staging budget")
        limit = min(16 * 1024**2, self.max_staging_bytes - largest)
        offsets = {}
        used = 0
        for name in self.shapes:
            size = self._size(name)
            if size > 8:
                continue
            alignment = self.dtypes[name].itemsize
            offset = (used + alignment - 1) // alignment * alignment
            if offset + size <= limit:
                offsets[name] = offset
                used = offset + size
        if used:
            self.arenas["tiny"] = _receive_buffer((used,), torch.uint8, self.device)
            self.tiny_views = {
                name: self._view(self.arenas["tiny"], name, offset)
                for name, offset in offsets.items()
            }
        remaining = [name for name in self.shapes if name not in self.tiny_views]
        if remaining and self.receive_mode == "batched":
            capacity = min(
                self.max_staging_bytes - used,
                max(self.max_batch_bytes, max(self._size(n) for n in remaining)),
            )
            self.arenas["receive"] = _receive_buffer(
                (capacity,), torch.uint8, self.device
            )
        if self.arenas:
            prefix = f"mx-arena-{uuid.uuid4().hex}-"
            self.arena_names = {name: prefix + name for name in self.arenas}
            if any(name in self.shapes for name in self.arena_names.values()):
                raise ValueError("arena registration name collides with input")
            self.manager.register_additional_tensors(
                {self.arena_names[name]: tensor for name, tensor in self.arenas.items()}
            )
            self.registration_calls += 1
            self.peak_registered_bytes = sum(t.numel() for t in self.arenas.values())
        self._read_views(self.tiny_views.items())

    def _read_views(self, items):
        descriptors = []
        for name, tensor in items:
            for descriptor in plan_tensor(name, tensor, self.domains[name]):
                descriptors.append(descriptor)
                if len(descriptors) == self.max_batch_descriptors:
                    self.transport.read(descriptors)
                    self.read_batches += 1
                    descriptors = []
        if descriptors:
            self.transport.read(descriptors)
            self.read_batches += 1

    def _batches(self):
        arena = self.arenas.get("receive")
        if arena is None:
            return
        used = 0
        views = {}
        for name in self.shapes:
            if name in self.tiny_views:
                continue
            alignment = self.dtypes[name].itemsize
            offset = (used + alignment - 1) // alignment * alignment
            size = self._size(name)
            if views and offset + size > min(arena.numel(), self.max_batch_bytes):
                self._read_views(views.items())
                yield views
                views, used, offset = {}, 0, 0
            views[name] = self._view(arena, name, offset)
            used = offset + size
        if views:
            self._read_views(views.items())
            yield views

    def _copy_owned(self, view):
        started = time.perf_counter()
        tensor = view.clone()
        torch.cuda.synchronize()
        self.copy_seconds += time.perf_counter() - started
        return tensor

    def __iter__(self):
        if self.started:
            raise RuntimeError("checkpoint stream can only be consumed once")
        self.started = True
        started = time.perf_counter()
        if self.receive_mode != "per_tensor":
            self._prepare_arenas()
        self.receive_seconds += time.perf_counter() - started
        batches = self._batches()
        batch = {}
        for name, shape in self.shapes.items():
            started = time.perf_counter()
            if name in self.tiny_views:
                tensor = self.tiny_views[name]
                self._verify(name, tensor)
            elif self.receive_mode == "batched":
                if name not in batch:
                    batch = next(batches)
                view = batch.pop(name)
                self._verify(name, view)
                tensor = self._copy_owned(view)
            else:
                tensor = self.pending = _receive_buffer(
                    shape, self.dtypes[name], self.device
                )
                self.manager.register_additional_tensors({name: tensor})
                self.registration_calls += 1
                self.peak_registered_bytes = max(
                    self.peak_registered_bytes,
                    tensor.numel() * tensor.element_size()
                    + sum(t.numel() for t in self.arenas.values()),
                )
                self._read_views([(name, tensor)])
                self._verify(name, tensor)
                self.manager.deregister_tensors([name])
            self.receive_seconds += time.perf_counter() - started
            yield name, tensor
            torch.cuda.synchronize()
            self.pending = None
            del tensor
        if self.arenas:
            self.manager.deregister_tensors(list(self.arena_names.values()))
        self.complete = True
        logger.info(
            "CROSS_TOPOLOGY_RECEIVED tensors=%d bytes=%d seconds=%.6f "
            "peak_registered_bytes=%d verified=%s verified_inputs=%d "
            "receive_mode=%s registration_calls=%d read_batches=%d copy_seconds=%.6f",
            len(self.shapes),
            self.transport.bytes_moved,
            self.receive_seconds,
            self.peak_registered_bytes,
            str(self.verify_checksums).lower(),
            self.verified_inputs,
            self.receive_mode,
            self.registration_calls,
            self.read_batches,
            self.copy_seconds,
        )


def _serialized_mxfp4(checkpoint):
    if (
        checkpoint.get("quant_method") != "compressed-tensors"
        or checkpoint.get("format") != "mxfp4-pack-quantized"
        or checkpoint.get("quantization_status") != "compressed"
        or checkpoint.get("kv_cache_scheme") is not None
    ):
        return False
    groups = checkpoint.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        return False
    for group in groups.values():
        if not isinstance(group, dict):
            return False
        weights = group.get("weights")
        if (
            group.get("format", checkpoint["format"]) != checkpoint["format"]
            or group.get("input_activations") is not None
            or group.get("output_activations") is not None
            or not isinstance(weights, dict)
            or weights.get("num_bits") != 4
            or weights.get("type") != "float"
            or weights.get("strategy") != "group"
            or weights.get("group_size") != 32
            or weights.get("symmetric") is not True
            or weights.get("dynamic", False) is not False
        ):
            return False
    return True


def checkpoint_quantization(model_config):
    quantization = getattr(model_config, "quantization", None)
    config = model_config.hf_config
    checkpoint = getattr(config, "quantization_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        text_config = getattr(config, "text_config", None)
    nested = (
        text_config.get("quantization_config")
        if isinstance(text_config, dict)
        else getattr(text_config, "quantization_config", None)
    )
    if checkpoint is not None and nested is not None and checkpoint != nested:
        raise ValueError("conflicting root and text checkpoint quantization")
    if checkpoint is None:
        checkpoint = nested
    if quantization is None and not checkpoint:
        return None
    if isinstance(checkpoint, dict):
        if (
            quantization == "modelopt_fp4"
            and checkpoint.get("quant_method") in ("modelopt", "modelopt_fp4")
            and checkpoint.get("quant_algo") == "NVFP4"
        ):
            return quantization
        if quantization == "compressed-tensors" and _serialized_mxfp4(checkpoint):
            return quantization
    raise ValueError(
        "cross-topology POC supports unquantized, serialized ModelOpt NVFP4, "
        "or serialized compressed-tensors MXFP4 checkpoints"
    )


def load_cross_topology(model, load_config, model_config, device_config, raw_options):
    options = json.loads(raw_options)
    config = model_config.hf_config
    adapter = SglangAdapter(load_config, model_config, device_config)
    native_identity = adapter.build_identity()
    quantization = checkpoint_quantization(model_config)
    if (
        native_identity.pipeline_parallel_size != 1
        or torch.distributed.get_world_size() != native_identity.tensor_parallel_size
    ):
        raise ValueError("cross-topology POC requires TP with PP=DP=1")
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
        "quantization": quantization,
    }
    result = LoadResult(value=model, model=model)
    if options["role"] == "source":
        with _rank_phase(adapter, "source capture"):
            capture = CheckpointCapture(
                adapter.get_worker_rank(),
                native_identity.tensor_parallel_size,
                "cpu",
                int(options.get("max_staging_bytes", 2 * 1024**3)),
                pin_memory=True,
            )
            result = adapter.load_via_native(
                result, weight_iter_transform=capture.during_load
            )
            if capture.failure:
                raise RuntimeError(capture.failure)
        capture.validate_group(adapter)
        _publish(capture, adapter, options, identity)
    else:
        with _rank_phase(adapter, "target receive settings"):
            settings = receive_settings(options)
        if any(value != settings for value in adapter.all_gather_state(settings)):
            raise ValueError("target receive settings differ across ranks")
        stream = _receive(adapter, options, identity)
        # Failed reads retain the session until process exit. A timeout does
        # not imply that the NIC has stopped writing into the destination.
        with _rank_phase(adapter, "target receive"):
            result = adapter.apply_weight_iter(result, iter(stream))
            if not stream.complete:
                raise RuntimeError(
                    "native loader did not consume the complete checkpoint"
                )
            torch.cuda.synchronize()
            stream.manager.shutdown()
            _sessions.remove(stream)
        with _rank_phase(adapter, "target postprocessing"):
            result = adapter.after_weight_iter_load(result)
            torch.cuda.synchronize()
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
