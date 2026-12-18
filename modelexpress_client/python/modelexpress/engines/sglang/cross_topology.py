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
from contextlib import ExitStack, closing, contextmanager, nullcontext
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


def _live_layout(shards, element_size):
    # Registration identity and addresses are live even for repeated layouts.
    if any(s.elsize != element_size or s.addr <= 0 for s in shards):
        raise ValueError("invalid source registration")
    return tuple((s.shard_offset, s.shape) for s in shards)


def validate_domains(shape, shards, element_size=2, *, checked=None):
    layout = _live_layout(shards, element_size)
    key = (shape, layout)
    if checked is None or key not in checked:
        _validate_layout(shape, layout)
        if checked is not None and len(checked) < 256:
            checked.add(key)


def _validate_layout(shape, layout):
    """Disjoint, in-bounds boxes with exact total volume cover the full tensor."""
    volume = 0
    boxes = []
    for offset, local_shape in layout:
        if len(local_shape) != len(shape) or len(offset) != len(shape):
            raise ValueError("source domain rank mismatch")
        box = tuple(
            zip(
                offset,
                (o + n for o, n in zip(offset, local_shape)),
            )
        )
        if any(
            n <= 0 or lo < 0 or hi > full
            for n, (lo, hi), full in zip(local_shape, box, shape)
        ):
            raise ValueError("source domain out of bounds")
        if any(
            all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(box, old))
            for old in boxes
        ):
            raise ValueError("overlapping source domains")
        boxes.append(box)
        volume += math.prod(local_shape)
    if volume != math.prod(shape):
        raise ValueError("incomplete source domains")


def plan_tensor(name, tensor, shards, window=None, geometry=None):
    shape = tuple(tensor.shape) if window is None else window.shape
    ops = () if window is None else (("narrow", (0, window.start, window.count), ()),)
    layout = _live_layout(shards, tensor.element_size())
    runs = None
    if geometry is not None:
        # Equal layouts share relative offsets only. Bind current sessions and
        # addresses below, even on a hit. This cache lives for one installation.
        key = (
            shape,
            ops,
            tuple(tensor.shape),
            tensor.stride(),
            tensor.dtype,
            layout,
        )
        runs = geometry.get(key)
    if runs is None:
        _validate_layout(shape, layout)
        copy = RecordedCopy(
            name,
            ops,
            name,
            0,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )
        # Meta replay needs view tracking even when the server uses inference mode.
        with torch.inference_mode(False) if window is not None else nullcontext():
            runs = plan_pull(
                copy,
                shape,
                tensor.dtype,
                tensor.element_size(),
                shards,
                buffer_indices=tuple(range(len(shards))),
            )
        if geometry is not None and len(geometry) < 256:
            geometry[key] = runs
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
            raise ValueError("invalid registered checkpoint arena")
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
    return starts[region]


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


def _cache_arenas(arenas, registrations, budget, device):
    """Mirror whole immutable arenas. Keep the CPU publication intact."""
    regions = []
    for index, arena in enumerate(arenas):
        if arena.nbytes > budget:
            continue
        mirror = arena.to(device=device, copy=True, non_blocking=True)
        registrations[f"cache-{index}"] = mirror
        regions.append([arena.data_ptr(), mirror.data_ptr(), arena.nbytes])
        budget -= arena.nbytes
    return regions


def _publish(capture, adapter, options, identity):
    rank = adapter.get_worker_rank()
    tp = adapter.build_identity().tensor_parallel_size
    shards = capture.shards

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = responses.get(self.path)
            if payload is None:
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
            budget = _features(options)["gpu_cache_bytes"]
            cache = []
            if budget:
                device = torch.device("cuda", adapter.get_device_id())
                cache = _cache_arenas(capture.arenas, registrations, budget, device)
                torch.cuda.synchronize(device)
                logger.info(
                    "CROSS_TOPOLOGY cached_bytes=%d rank=%d",
                    sum(region[2] for region in cache),
                    rank,
                )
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
            responses = {"/manifest": json.dumps(manifest).encode()}
        if _feature(options, "optimized_metadata"):
            from . import optimized_metadata

            if cache:
                manifest["gpu_cache"] = {
                    "device": adapter.get_device_id(),
                    "regions": cache,
                }
            responses.update(optimized_metadata.publish(manifest, adapter))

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
    for name in ("prefetch", "batch_scales"):
        value = options.get(name, False)
        if type(value) is not bool:
            raise TypeError(f"{name} must be a JSON boolean")
        settings[name] = value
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
    specs = None
    for manifest in manifests:
        catalog = manifest["catalog"]
        entries = dict(catalog)
        if len(entries) != len(catalog):
            raise ValueError("duplicate checkpoint tensor in catalog")
        if not entries or (specs is not None and entries != specs):
            raise ValueError("source tensor catalogs differ")
        if specs is None:
            specs = entries
    if set().union(*(m["tensors"] for m in manifests)) != set(specs):
        raise ValueError("source tensor catalog mismatch")
    shapes = {name: tuple(spec["shape"]) for name, spec in specs.items()}
    if any(any(type(n) is not int or n <= 0 for n in s) for s in shapes.values()):
        raise ValueError("invalid checkpoint shape")
    dtypes = {name: checkpoint_dtype(spec["dtype"]) for name, spec in specs.items()}
    budget = int(options.get("max_staging_bytes", 2 * 1024**3))
    if budget <= 0 or any(
        math.prod(shape) * dtypes[name].itemsize > budget
        for name, shape in shapes.items()
    ):
        raise ValueError("an HF loader input exceeds staging budget")
    if any(m.get("memory_type") != "DRAM" or m["device"] != 0 for m in manifests):
        raise ValueError("source must publish host checkpoint shards")
    bounds = {m["agent"]: _region_bounds(m["regions"]) for m in manifests}
    domains = {}
    checked = (
        set()
        if options.get("optimized_install") and not settings["verify_checksums"]
        else None
    )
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
                dtypes[name].itemsize,
                t["digest"],
            )
            for m, t in entries
        ]
        validate_domains(shape, domains[name], dtypes[name].itemsize, checked=checked)
        for shard in domains[name]:
            _check_binding(
                bounds[shard.session], shard.addr, math.prod(shard.shape) * shard.elsize
            )
    return manifests, shapes, dtypes, domains


def _receive(adapter, options, identity):
    error = generation = None
    try:
        settings = receive_settings(options)
        features = _features(options)
        compact = features["optimized_metadata"] and not settings["verify_checksums"]
        gpu_only = compact and features["gpu_only"]
        if compact:
            from .optimized_metadata import cache_session, fetch

            manifests, _, shapes, dtypes, domains = fetch(
                options.get("source_urls", []),
                int(options.get("max_manifest_bytes", 8 * 1024**2)),
                identity,
                gpu_only=gpu_only,
                max_staging_bytes=settings["max_staging_bytes"],
            )
            generation = manifests[0]["generation"]
        else:
            manifests, shapes, dtypes, domains = _native_metadata(
                options, identity, settings
            )
            generation = manifests[0]["publication_id"]
    except Exception as exc:  # noqa: BLE001 - all ranks must vote even on local failure
        error = f"{type(exc).__name__}: {exc}"
    states = adapter.all_gather_state((error, generation))
    for failure, _ in states:
        if failure is not None:
            raise ValueError(f"source publication rejected: {failure}")
    if any(value != generation for _, value in states):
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
            if (
                _finalized_enabled(options)
                and not settings["verify_checksums"]
                and identity.get("checkpoint_revision")
            ):
                stream.gpu_parts = {
                    m["rank"]: m["finalized"] for m in manifests if "finalized" in m
                }
                stream.revision = identity["checkpoint_revision"]
            if compact:
                stream.generation = generation
                if features["node_sharing"]:
                    stream.share_adapter = adapter
            stream.gpu_only = gpu_only
            stream.packed_down = features["packed_down"]
            stream.overlap_reads = features["overlap_reads"]
            cpu_manifests = () if gpu_only else manifests
            agents, devices, memory = {}, {}, {}
            manager.initialize()
            for manifest in cpu_manifests:
                expected = manifest["agent"]
                peer = manager.add_remote_agent(
                    base64.b64decode(manifest["metadata"], validate=True)
                )
                if peer not in (expected, expected.encode()):
                    raise ValueError("stale NIXL CPU registration")
                agents[expected] = peer
                devices[expected] = manifest["device"]
                memory[expected] = manifest["memory_type"]
                if compact and "gpu_cache" in manifest:
                    session = cache_session(expected)
                    agents[session] = peer
                    devices[session] = manifest["gpu_cache"]["device"]
                    memory[session] = "VRAM"
            if not gpu_only:
                stream.transport = NixlReshardTransport(
                    manager,
                    agents,
                    devices,
                    session_to_memory=memory,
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
        prefetch=False,
        batch_scales=False,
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
        self.batch_scales = batch_scales
        self.prefetch = prefetch
        self.prefetched_batches = 0
        self.max_staging_bytes = max_staging_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_batch_descriptors = max_batch_descriptors
        self.transport = None
        self.pending = None
        self.arenas = {}
        self.tiny_views = {}
        self.windows = {}
        self.geometry = None
        self.placement = None
        self.gpu_only = self.packed_down = self.overlap_reads = False
        self.gpu_parts = {}
        self.share_adapter = None
        self.finalized = None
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

    def _receive_shape(self, name):
        window = self.windows.get(name)
        if window is None:
            return self.shapes[name]
        return (window.count, window.shape[1])

    def _size(self, name):
        return math.prod(self._receive_shape(name)) * self.dtypes[name].itemsize

    def _view(self, arena, name, offset):
        return (
            arena[offset : offset + self._size(name)]
            .view(self.dtypes[name])
            .reshape(self._receive_shape(name))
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
        if self.placement and self.placement.parents:
            torch.cuda.synchronize()
            parents = self.placement.parents
            self.manager.register_additional_tensors(parents)
            self.registration_calls += 1
            self.peak_registered_bytes += sum(
                t.numel() * t.element_size() for t in parents.values()
            )
        self._read_views(self.tiny_views.items())
        if self.placement and self.placement.scales:
            installed = self.placement.install_scales(
                self.arenas.get("tiny"), self.tiny_views
            )
            logger.info("CROSS_TOPOLOGY GLM batched_scales=%d", installed)

    def _descriptor_batches(self, items):
        descriptors = []
        for name, tensor in items:
            for descriptor in plan_tensor(
                name,
                tensor,
                self.domains[name],
                self.windows.get(name),
                self.geometry,
            ):
                descriptors.append(descriptor)
                if len(descriptors) == self.max_batch_descriptors:
                    yield descriptors
                    descriptors = []
        if descriptors:
            yield descriptors

    def _read_views(self, items):
        for descriptors in self._descriptor_batches(items):
            self.transport.read(descriptors)
            self.read_batches += 1

    def _layouts(self, capacity):
        entries = []
        used = 0
        for name in self.shapes:
            if name in self.tiny_views:
                continue
            alignment = self.dtypes[name].itemsize
            offset = (used + alignment - 1) // alignment * alignment
            size = self._size(name)
            if entries and offset + size > capacity:
                yield entries, used
                entries, offset = [], 0
            entries.append((name, offset))
            used = offset + size
        if entries:
            yield entries, used

    def _batch_views(self, entries, base):
        views = {}
        for name, offset in entries:
            if self.placement and name in self.placement.direct:
                views[name] = self.placement.direct[name]
            else:
                views[name] = self._view(self.arenas["receive"], name, base + offset)
        return views

    def _post_next(self, entries, base):
        views = self._batch_views(entries, base)
        # Only the last descriptor set can be outstanding at handoff.
        # Finish earlier sets before planning more or reusing the window.
        chunks = self._descriptor_batches(views.items())
        descriptors = next(chunks)
        for following in chunks:
            self.transport.read(descriptors)
            self.read_batches += 1
            descriptors = following
        handles = self.transport.post_reads(descriptors)
        self.read_batches += 1
        self.prefetched_batches += bool(handles)
        return views, handles

    def _batches(self):
        arena = self.arenas.get("receive")
        if arena is None:
            return
        capacity = min(arena.numel(), self.max_batch_bytes)
        # Leave tiny slots untouched. Both byte offsets must support every dtype.
        stride = min(arena.numel() // 2, capacity) // 16 * 16
        overlap = (
            self.prefetch
            and (
                self.placement is not None
                or bool(self.windows)
                or self.finalized is not None
            )
            and stride > 0
        )
        layouts = self._layouts(stride if overlap else capacity)
        current = next(layouts, None)
        base = 0
        pending = None
        try:
            while current:
                entries, size = current
                if pending is None:
                    views = self._batch_views(entries, 0)
                    self._read_views(views.items())
                    base = 0
                else:
                    views, handles = pending
                    # Waiting consumes the handles even if completion fails.
                    pending = None
                    self.transport.await_reads(handles, from_post=True)
                current = next(layouts, None)
                if overlap and current and max(size, current[1]) <= stride:
                    base = stride - base
                    pending = self._post_next(current[0], base)
                yield views
                if self.placement:
                    # Staged expert callbacks enqueue copies from this window.
                    torch.cuda.synchronize()
        finally:
            if pending is not None:
                self.transport.await_reads(pending[1], from_post=True)

    def _copy_owned(self, view):
        started = time.perf_counter()
        tensor = view.clone()
        torch.cuda.synchronize()
        self.copy_seconds += time.perf_counter() - started
        return tensor

    def __iter__(self):
        if self.share_adapter is not None:
            from .glm_sharing import shared_iterator

            yield from shared_iterator(self, self.share_adapter)
            return
        yield from self._iterate(self._batches)

    def _iterate(self, batches_factory):
        if self.started:
            raise RuntimeError("checkpoint stream can only be consumed once")
        self.started = True
        started = time.perf_counter()
        if self.receive_mode != "per_tensor":
            self._prepare_arenas()
        self.receive_seconds += time.perf_counter() - started
        with closing(batches_factory()) as batches:
            yield from self._consume(batches)

    def _consume(self, batches):
        batch = {}
        for name, shape in self.shapes.items():
            started = time.perf_counter()
            if name in self.tiny_views:
                tensor = self.tiny_views[name]
                self._verify(name, tensor)
                if self.placement and name in self.placement.scales:
                    self.receive_seconds += time.perf_counter() - started
                    continue
            elif self.receive_mode == "batched":
                if name not in batch:
                    batch = next(batches)
                view = batch.pop(name)
                self._verify(name, view)
                if self.placement and name in self.placement.direct:
                    self.receive_seconds += time.perf_counter() - started
                    continue
                if self.placement and name in self.placement.staged:
                    tensor = view
                else:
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
            if self.placement and name in self.placement.staged:
                self.placement.load_staged(name, tensor)
                continue
            if name in self.windows:
                from .expert_rows import ExpertRows

                tensor = ExpertRows(tensor, self.windows[name])
                yield name, tensor
                if not tensor.consumed:
                    raise RuntimeError(f"native loader skipped selected rows: {name}")
            else:
                yield name, tensor
            torch.cuda.synchronize()
            self.pending = None
            del tensor
        if self.placement:
            torch.cuda.synchronize()
            if self.placement.parents:
                self.manager.deregister_tensors(list(self.placement.parents))
            # Release views before SGLang replaces the pre-shuffle parameters.
            self.placement = None
        if self.arenas:
            self.manager.deregister_tensors(list(self.arena_names.values()))
        self.complete = True
        logger.info(
            "CROSS_TOPOLOGY_RECEIVED tensors=%d bytes=%d seconds=%.6f "
            "peak_registered_bytes=%d verified=%s verified_inputs=%d "
            "receive_mode=%s registration_calls=%d read_batches=%d copy_seconds=%.6f "
            "prefetched_batches=%d",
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
            self.prefetched_batches,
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


def _feature(options, key):
    value = options.get(key, False)
    if type(value) is not bool:
        raise TypeError(f"{key} must be a JSON boolean")
    return value and options.get("optimized_install") is True


def _finalized_enabled(options):
    return _feature(options, "finalized_experts")


def _features(options):
    flags = {
        key: _feature(options, key)
        for key in (
            "finalized_experts",
            "optimized_metadata",
            "gpu_only",
            "packed_down",
            "overlap_reads",
            "node_sharing",
        )
    }
    if (
        any(flags[k] for k in ("packed_down", "gpu_only", "overlap_reads"))
        and not flags["finalized_experts"]
    ):
        raise ValueError("GPU options require finalized_experts")
    if flags["gpu_only"] and (
        not flags["optimized_metadata"] or flags["overlap_reads"]
    ):
        raise ValueError("gpu_only requires optimized_metadata without hybrid overlap")
    if flags["node_sharing"] and (
        not flags["optimized_metadata"]
        or not flags["finalized_experts"]
        or flags["overlap_reads"]
        or flags["gpu_only"]
        or options.get("prefetch", False)
        or options.get("receive_mode", "batched") != "batched"
    ):
        raise ValueError("node_sharing requires compact batched hybrid without overlap")
    cache = options.get("gpu_cache_bytes", 0)
    if type(cache) is not int or cache < 0:
        raise TypeError("gpu_cache_bytes must be a nonnegative integer")
    if options.get("optimized_install") is not True:
        cache = 0
    if cache and (not flags["optimized_metadata"] or flags["finalized_experts"]):
        raise ValueError(
            "gpu_cache_bytes requires compact metadata without finalized_experts"
        )
    flags["gpu_cache_bytes"] = cache
    return flags


def _target_policy(adapter, options):
    optimized = options.get("optimized_install", False)
    try:
        if type(optimized) is not bool:
            raise TypeError("optimized_install must be a JSON boolean")
        policy = dict(
            receive_settings(options),
            optimized_install=optimized,
            **_features(options),
        )
    except (TypeError, ValueError) as exc:
        policy = {"error": str(exc)}
    states = adapter.all_gather_state(policy)
    for state in states:
        if "error" in state:
            raise ValueError(state["error"])
    if any(state != policy for state in states):
        raise ValueError("target receive settings differ across ranks")
    return optimized


def _try_selective_install(adapter, model, stream, quantization):
    from modelexpress_rl.refit.reshard.types import UnsupportedReshard

    from .expert_rows import plan_expert_rows
    from .selective_install import install, plan_install

    if stream.gpu_only is True:
        from .glm_finalized import install_gpu_only

        install_gpu_only(adapter, model, stream, quantization)
        return True

    plan = windows = placement = finalized = None
    error = reason = None
    try:
        if stream.verify_checksums:
            raise UnsupportedReshard("whole-shard verification requested")
        if quantization is not None:
            rank, tp = adapter.get_global_rank(), torch.distributed.get_world_size()
            windows = plan_expert_rows(model, stream, quantization, rank, tp)
            if stream.gpu_parts and quantization == "compressed-tensors":
                from .kimi_finalized import KimiExperts

                finalized = KimiExperts(model, stream, rank, tp)
            if (
                quantization == "modelopt_fp4"
                and torch.device(stream.device).type == "cuda"
            ):
                from .glm_placement import plan_glm_placement

                try:
                    placement = plan_glm_placement(
                        model,
                        stream,
                        windows,
                        rank,
                        tp,
                        batch_scales=stream.batch_scales,
                    )
                    if stream.gpu_parts and tp == 8:
                        from .glm_finalized import FinalizedExperts

                        finalized = FinalizedExperts(
                            model,
                            placement,
                            stream.gpu_parts,
                            rank,
                            stream.revision,
                            packed_down=stream.packed_down,
                        )
                except (ImportError, UnsupportedReshard) as exc:
                    logger.info("CROSS_TOPOLOGY keeping native expert copies: %s", exc)
        elif (
            type(model).__module__ == "sglang.srt.models.qwen3"
            and type(model).__name__ == "Qwen3ForCausalLM"
            and all(dtype == torch.bfloat16 for dtype in stream.dtypes.values())
        ):
            from sglang.srt.model_loader.weight_utils import default_weight_loader

            plan = plan_install(model, stream, default_weight_loader)
        else:
            raise UnsupportedReshard("unsupported loader or dtype")
    except UnsupportedReshard as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001
        # A peer must not enter the read phase after a local planning failure.
        error = f"{type(exc).__name__}: {exc}"
    route = ("direct", 0)
    if windows:
        # Compare keys, not offsets. Each TP rank requests different rows.
        route = (
            "glm_placement" if placement else "expert_rows",
            bool(placement and placement.scales),
            finalized.agents if finalized else None,
            hashlib.sha256(json.dumps(list(windows)).encode()).hexdigest(),
        )
    states = adapter.all_gather_state((error, reason, route))
    for failure, _, _ in states:
        if failure is not None:
            raise RuntimeError(f"selective installation planning failed: {failure}")
    reasons = [reason for _, reason, _ in states]
    if any(r is not None for r in reasons) or any(
        peer != route for _, _, peer in states
    ):
        logger.info("CROSS_TOPOLOGY native fallback states=%s", states)
        return False
    if windows:
        # Keep the native iterator and quantization hooks. Only the receive
        # buffers shrink. The planner still uses the original source domains.
        if placement:
            stream.placement = placement
            windows = placement.windows
            logger.info(
                "CROSS_TOPOLOGY GLM direct=%d staged=%d",
                len(placement.direct),
                len(placement.staged),
            )
        if finalized:
            stream.finalized = finalized
            if stream.overlap_reads:
                finalized.exclude_inputs(stream, placement)
            else:
                finalized.install(stream, placement)
            if placement is None:
                windows = {}
        stream.geometry = {}
        stream.windows = windows
        logger.info("CROSS_TOPOLOGY selective expert matrices=%d", len(windows))
        return False
    install(stream, *plan)
    logger.info(
        "CROSS_TOPOLOGY direct install bytes=%d descriptors=%d",
        stream.transport.bytes_moved,
        len(plan[1]),
    )
    return True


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
        with _rank_phase(adapter, "source policy"):
            features = _features(options)
        frozen = features["finalized_experts"]
        if any(value != features for value in adapter.all_gather_state(features)):
            raise ValueError("source expert policies differ across ranks")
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
        if frozen:
            from .finalized import publish

            with publish(
                result.model,
                adapter,
                identity,
                _sessions,
                packed_down=features["packed_down"],
                gpu_only=features["gpu_only"],
            ) as publication:
                _publish(
                    capture, adapter, options, dict(identity, finalized=publication)
                )
            # The experimental donor owns the live storage until process exit.
            # Never hand it back to an engine capable of refit or offload.
            logger.info("CROSS_TOPOLOGY frozen GPU donor ready")
            threading.Event().wait()
        else:
            _publish(capture, adapter, options, identity)
    else:
        optimized = _target_policy(adapter, options)
        stream = _receive(adapter, options, identity)
        # Retain the session on an uncertain read, including direct GPU writes.
        with _rank_phase(adapter, "target receive"):
            if not optimized or not _try_selective_install(
                adapter, result.model, stream, quantization
            ):
                overlap = (
                    stream.finalized.overlap(stream)
                    if optimized and stream.overlap_reads is True and stream.finalized
                    else nullcontext()
                )
                with overlap, closing(iter(stream)) as inputs:
                    result = adapter.apply_weight_iter(result, inputs)
            if not stream.complete:
                raise RuntimeError(
                    "native loader did not consume the complete checkpoint"
                )
            torch.cuda.synchronize()
            stream.manager.shutdown()
            _sessions.remove(stream)
        with _rank_phase(adapter, "target postprocessing"):
            if _finalized_enabled(options) and stream.finalized:
                if stream.gpu_only is True:
                    from .adapter import capture_tensor_attrs

                    with capture_tensor_attrs(adapter.accelerator_backend):
                        result = adapter._post_load_weights(result)
                result = stream.finalized.postprocess(adapter, result)
            else:
                result = adapter.after_weight_iter_load(result)
            torch.cuda.synchronize()
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
