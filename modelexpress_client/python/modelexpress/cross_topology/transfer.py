# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a checkpoint on the MX worker service and receive it in bounded batches."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import time
import uuid
from bisect import bisect_right
from contextlib import ExitStack, closing, contextmanager

import torch

from modelexpress.adapter import EngineAdapter
from modelexpress.metadata.worker_server import WorkerGrpcServer
from modelexpress.nixl_transfer import NixlTransferManager, ReadPreparationError
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport

from .capture import CheckpointCapture, checkpoint_dtype, tensor_digest
from .gpu_reads import registered_destinations
from .planner import plan_tensor, validate_domains
from .session import CHECKPOINT_FORMAT, CheckpointReads, SourceSession

logger = logging.getLogger(__name__)
_SCHEMA = "mx.hf-inputs.v4"
_failed_reads: list[ReceivedWeights] = []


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


def _tile_cached_columns(capture, registrations, shapes, parts):
    """Pack only the mirror. Keep the DRAM checkpoint in original order."""
    mirrors = {
        arena.data_ptr(): registrations[f"cache-{i}"]
        for i, arena in enumerate(capture.cache_arenas)
        if f"cache-{i}" in registrations
    }
    tiles = {}
    for name, (local, _, full) in capture.shards.items():
        # Same row count and a TP-local width are a useful hint for choosing
        # what to pack. The receiver still derives exact slices independently.
        if (
            len(full) != 2
            or not local.is_floating_point()
            or capture.tp <= 1
            or full[1] % capture.tp
            or full[1] % parts
            or shapes.get(name) != (full[0], full[1] // capture.tp)
        ):
            continue
        host = local.untyped_storage().data_ptr()
        if host not in mirrors:
            continue
        raw = mirrors[host].narrow(0, local.data_ptr() - host, local.nbytes)
        rows, cols = local.shape
        packed = (
            raw.view(rows, parts, cols * local.element_size() // parts)
            .transpose(0, 1)
            .contiguous()
        )
        raw.copy_(packed.reshape(-1))
        tiles[name] = parts
    logger.info("CROSS_TOPOLOGY column_tiles matrices=%d parts=%d", len(tiles), parts)
    return tiles


def _publish(capture, adapter: EngineAdapter, options, identity, *, model=None):
    rank = adapter.get_worker_rank()
    tp = capture.tp
    shards = capture.shards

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
            features = _features(options)
            budget = features["gpu_cache_bytes"]
            if features["gpu_only"]:
                needed = sum(a.nbytes for a in capture.cache_arenas)
                if budget and needed > budget:
                    raise ValueError("gpu_only exceeds GPU cache budget")
                budget = needed
            cache = []
            tiles = {}
            if budget:
                device = torch.device("cuda", adapter.get_device_id())
                cache = _cache_arenas(
                    capture.cache_arenas, registrations, budget, device
                )
                if features["gpu_cache_target_tp"]:
                    shapes = {k: tuple(v.shape) for k, v in model.named_parameters()}
                    tiles = _tile_cached_columns(
                        capture, registrations, shapes, features["gpu_cache_target_tp"]
                    )
                torch.cuda.synchronize(device)
                logger.info(
                    "CROSS_TOPOLOGY cached_bytes=%d rank=%d",
                    sum(region[2] for region in cache),
                    rank,
                )
            manager.initialize()
            metadata = manager.register_tensors(registrations)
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
            responses = {CHECKPOINT_FORMAT: json.dumps(manifest).encode()}
            if cache:
                manifest["gpu_cache"] = {
                    "device": adapter.get_device_id(),
                    "regions": cache,
                }
                if tiles:
                    manifest["gpu_cache"]["column_tiles"] = tiles
        if features["optimized_metadata"]:
            from . import optimized_metadata

            responses.update(optimized_metadata.publish(manifest, adapter))

        with _rank_phase(adapter, "source listener"):
            port = int(options.get("port", 19000))
            server = WorkerGrpcServer(
                tensor_protos=[],
                mx_source_id=identity["group_id"],
                port=port + rank if port else 0,
                worker_rank=rank,
                worker_id=agent,
                agent_name=agent,
                bind_host=options.get("bind_host", "0.0.0.0"),
                checkpoint_manifests=responses,
            )
            cleanup.callback(server.stop)
            server.bind()
        session = SourceSession(
            server, manager, registrations, manifest["publication_id"]
        )
        cleanup.pop_all()
    try:
        with _rank_phase(adapter, "source publication"):
            server.serve()
    except BaseException:
        session._on_unload()
        raise
    logger.info(
        "CROSS_TOPOLOGY_SOURCE rank=%d tp=%d tensors=%d bytes=%d",
        rank,
        tp,
        len(shards),
        sum(t.nbytes for t, _, _ in shards.values()),
    )
    return session


def capture_native(adapter: EngineAdapter, result, tp, options, *, cache_filter=None):
    with _rank_phase(adapter, "source capture"):
        capture = CheckpointCapture(
            adapter.get_worker_rank(),
            tp,
            "cpu",
            options.get("max_staging_bytes", 2 * 1024**3),
            pin_memory=True,
            cache_filter=cache_filter,
        )
        result = adapter.load_with_checkpoint_capture(result, capture.during_load)
        if capture.failure:
            raise RuntimeError(capture.failure)
    capture.validate_group(adapter)
    return result, capture


def receive_settings(options):
    verify = options.get("verify_checksums", False)
    if not isinstance(verify, bool):
        raise TypeError("verify_checksums must be a JSON boolean")
    if "receive_mode" in options:
        raise ValueError("remove receive_mode: all checkpoint reads are batched")
    settings = {"verify_checksums": verify}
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


def _read_manifest(endpoint, options, reads):
    limit = options.get("max_manifest_bytes", 8 * 1024**2)
    return json.loads(reads.read(endpoint, options["group_id"], limit))


def _native_metadata(options, identity, settings, reads):
    urls = options.get("source_endpoints", [])
    if not urls:
        raise ValueError("target requires explicit source_endpoints")
    manifests = []
    for url in urls:
        manifest = _read_manifest(url, options, reads)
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


def _receive(adapter: EngineAdapter, options, identity):
    reads = CheckpointReads()
    try:
        stream = _bind(adapter, options, identity, reads)
    except BaseException:
        reads.close()
        raise
    stream.reads = reads
    return stream


def _bind(adapter, options, identity, reads):
    error = generation = None
    try:
        settings = receive_settings(options)
        features = _features(options)
        compact = features["optimized_metadata"] and not settings["verify_checksums"]
        gpu_only = compact and features["gpu_only"]
        if features["finalized_parameters"]:
            from .optimized_metadata import fetch_snapshot

            manifests = fetch_snapshot(
                options.get("source_endpoints", []),
                int(options.get("max_manifest_bytes", 8 * 1024**2)),
                identity,
                reads,
            )
            shapes, dtypes, domains = {}, {}, {}
            generation = manifests[0]["generation"]
        elif compact:
            from .optimized_metadata import cache_session, fetch

            manifests, _, shapes, dtypes, domains = fetch(
                options.get("source_endpoints", []),
                int(options.get("max_manifest_bytes", 8 * 1024**2)),
                identity,
                reads=reads,
                max_staging_bytes=settings["max_staging_bytes"],
            )
            generation = manifests[0]["generation"]
        else:
            manifests, shapes, dtypes, domains = _native_metadata(
                options, identity, settings, reads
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
                manager,
                shapes,
                dtypes,
                domains,
                adapter.get_target_device(),
                **settings,
            )
            if (
                _finalized_enabled(options)
                and not settings["verify_checksums"]
                and identity.get("checkpoint_revision")
            ):
                stream.gpu_parts = {
                    m["rank"]: m["finalized"] for m in manifests if "finalized" in m
                }
            if compact:
                stream.generation = generation
                if features["node_sharing"]:
                    stream.share_adapter = adapter
            stream.gpu_only = gpu_only
            stream.packed_down = features["packed_down"]
            stream.overlap_reads = features["overlap_reads"]
            agents, devices, memory = {}, {}, {}
            manager.initialize()
            for manifest in manifests:
                if features["finalized_parameters"]:
                    # Only the expert GPU agent owns the finalized arena.
                    continue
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
            if gpu_only:
                stream.host_inputs = {
                    name
                    for name, shards in domains.items()
                    if any(memory[shard.session] != "VRAM" for shard in shards)
                }
            stream.transport = NixlReshardTransport(
                manager,
                agents,
                devices,
                session_to_memory=memory,
                local_mem_type="VRAM",
                timeout_seconds=60,
            )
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
        max_staging_bytes=2 * 1024**3,
        max_batch_bytes=64 * 1024**2,
        max_batch_descriptors=4096,
    ):
        self.manager = manager
        self.device = device
        self.shapes, self.dtypes, self.domains = shapes, dtypes, domains
        self.verify_checksums = verify_checksums
        self.batch_scales = batch_scales
        self.prefetch = prefetch
        self.prefetched_batches = 0
        self.max_staging_bytes = max_staging_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_batch_descriptors = max_batch_descriptors
        self.transport = None
        self.reads = None
        self._copy_streams = set()
        self.arenas = {}
        self.tiny_views = {}
        self.windows = {}
        self.geometry = None
        self.placement = None
        self.gpu_only = self.packed_down = self.overlap_reads = False
        self.gpu_parts = {}
        self.host_inputs = set()
        self.share_adapter = None
        self.wrap_rows = None
        self.finalized = None
        self.arena_names = {}
        self.started = self.complete = False
        self.pending = None
        self.read_in_flight = False
        self.gpu_read_in_flight = False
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
        if remaining:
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
            logger.info("CROSS_TOPOLOGY NVFP4 batched_scales=%d", installed)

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
            self._read_batch(descriptors)

    @torch.no_grad()
    def install_direct(self, params, reads, padding):
        """Install a validated plan and retain destinations on uncertain completion."""
        if self.started:
            raise RuntimeError("checkpoint stream can only be consumed once")
        self.started = True
        self.pending = params
        torch.cuda.synchronize()
        with registered_destinations(self.manager, params):
            for name, rows in padding.items():
                params[name][-rows:].zero_()
            for i in range(0, len(reads), self.max_batch_descriptors):
                self._read_batch(reads[i : i + self.max_batch_descriptors])
            torch.cuda.synchronize()
        self.pending = None
        self.complete = True

    def _read_batch(self, descriptors):
        # If read raises, NIXL may still be writing into the registered arena.
        self.read_in_flight = True
        try:
            self.transport.read(descriptors)
        except ReadPreparationError:
            self.read_in_flight = False
            raise
        self.read_in_flight = False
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
            self._read_batch(descriptors)
            descriptors = following
        self.read_in_flight = True
        try:
            handles = self.transport.post_reads(descriptors)
        except ReadPreparationError:
            self.read_in_flight = False
            raise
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
                    self.read_in_flight = False
                current = next(layouts, None)
                if overlap and current and max(size, current[1]) <= stride:
                    base = stride - base
                    pending = self._post_next(current[0], base)
                yield views
                self._wait_for_copies()
                if self.placement:
                    # Staged expert callbacks enqueue copies from this window.
                    torch.cuda.synchronize()
        finally:
            if pending is not None:
                self.transport.await_reads(pending[1], from_post=True)
                self.read_in_flight = False

    def _wait_for_copies(self):
        # NIXL writes are external to CUDA. Fence just the streams that read
        # this arena before allowing a subsequent batch to overwrite it.
        for stream in self._copy_streams:
            stream.record_event().synchronize()
        self._copy_streams.clear()

    def release(self):
        """Drop staging storage once the transfer and all GPU work completed."""
        self.manager.shutdown()
        self.arenas.clear()
        self.tiny_views.clear()
        if self.reads is not None:
            self.reads.close()

    def _copy_owned(self, view):
        started = time.perf_counter()
        tensor = view.clone()
        if view.is_cuda:
            self._copy_streams.add(torch.cuda.current_stream(view.device))
        self.copy_seconds += time.perf_counter() - started
        return tensor

    def __iter__(self):
        if self.share_adapter is not None:
            from .node_sharing import shared_iterator

            yield from shared_iterator(self, self.share_adapter)
            return
        yield from self._iterate(self._batches)

    def _iterate(self, batches_factory):
        if self.started:
            raise RuntimeError("checkpoint stream can only be consumed once")
        self.started = True
        started = time.perf_counter()
        self._prepare_arenas()
        self.receive_seconds += time.perf_counter() - started
        with closing(batches_factory()) as batches:
            yield from self._consume(batches)

    def _consume(self, batches):
        batch = {}
        for name in self.shapes:
            started = time.perf_counter()
            if name in self.tiny_views:
                tensor = self.tiny_views[name]
                self._verify(name, tensor)
                if self.placement and name in self.placement.scales:
                    self.receive_seconds += time.perf_counter() - started
                    continue
            else:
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
            self.receive_seconds += time.perf_counter() - started
            if self.placement and name in self.placement.staged:
                self.placement.load_staged(name, tensor)
                continue
            if name in self.windows:
                tensor = self.wrap_rows(tensor, self.windows[name])
                yield name, tensor
                if not tensor.consumed:
                    raise RuntimeError(f"native loader skipped selected rows: {name}")
            else:
                yield name, tensor
            del tensor
        if self.placement:
            torch.cuda.synchronize()
            if self.placement.parents:
                self.manager.deregister_tensors(list(self.placement.parents))
            # Release views before SGLang replaces the pre-shuffle parameters.
            self.placement = None
        self._wait_for_copies()
        if self.arenas:
            self.manager.deregister_tensors(list(self.arena_names.values()))
        self.complete = True
        logger.info(
            "CROSS_TOPOLOGY_RECEIVED tensors=%d bytes=%d seconds=%.6f "
            "peak_registered_bytes=%d verified=%s verified_inputs=%d "
            "registration_calls=%d read_batches=%d copy_seconds=%.6f "
            "prefetched_batches=%d",
            len(self.shapes),
            self.transport.bytes_moved,
            self.receive_seconds,
            self.peak_registered_bytes,
            str(self.verify_checksums).lower(),
            self.verified_inputs,
            self.registration_calls,
            self.read_batches,
            self.copy_seconds,
            self.prefetched_batches,
        )


@contextmanager
def receiving(adapter: EngineAdapter, options, identity):
    with receive_session(adapter, options, identity) as stream:
        yield stream
        if not stream.complete:
            raise RuntimeError("native loader did not consume the complete checkpoint")


@contextmanager
def receive_session(adapter: EngineAdapter, options, identity):
    """Share lease and buffer cleanup between native loading and bulk probes."""
    stream = _receive(adapter, options, identity)
    try:
        yield stream
    finally:
        if stream.read_in_flight or stream.gpu_read_in_flight is True:
            _failed_reads.append(stream)
        else:
            try:
                if stream.read_batches:
                    torch.cuda.synchronize()
                stream.release()
            except BaseException:
                _failed_reads.append(stream)
                raise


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
            "finalized_parameters",
            "optimized_metadata",
            "gpu_only",
            "packed_down",
            "overlap_reads",
            "node_sharing",
        )
    }
    if (
        any(flags[k] for k in ("packed_down", "overlap_reads"))
        and not flags["finalized_experts"]
    ):
        raise ValueError("GPU options require finalized_experts")
    if flags["finalized_parameters"] and not (
        flags["finalized_experts"]
        and (flags["gpu_only"] or options.get("role") == "source")
    ):
        raise ValueError(
            "finalized_parameters requires finalized_experts and a gpu_only target"
        )
    if (flags["gpu_only"] or flags["finalized_parameters"]) and (
        not flags["optimized_metadata"]
        or flags["overlap_reads"]
        or options.get("verify_checksums", False)
    ):
        raise ValueError(
            "GPU loading requires optimized_metadata without checksums or overlap"
        )
    if flags["node_sharing"] and (
        not flags["optimized_metadata"]
        or options.get("verify_checksums", False)
        or flags["overlap_reads"]
        or flags["gpu_only"]
        or options.get("prefetch", False)
    ):
        raise ValueError(
            "node_sharing requires compact replicated inputs without overlap"
        )
    cache = options.get("gpu_cache_bytes", 0)
    if type(cache) is not int or cache < 0:
        raise TypeError("gpu_cache_bytes must be a nonnegative integer")
    if options.get("optimized_install") is not True:
        cache = 0
    if cache and (
        not flags["optimized_metadata"]
        or (flags["finalized_experts"] and not flags["gpu_only"])
    ):
        raise ValueError(
            "gpu_cache_bytes requires compact metadata and gpu_only for finalized experts"
        )
    parts = (
        options.get("gpu_cache_target_tp", 0)
        if options.get("optimized_install") is True
        else 0
    )
    if type(parts) is not int or (parts != 0 and not 2 <= parts <= 64):
        raise ValueError(
            "gpu_cache_target_tp must be zero or an integer between 2 and 64"
        )
    if parts and (
        options.get("role") != "source"
        or flags["finalized_experts"]
        or not (cache or flags["gpu_only"])
    ):
        raise ValueError(
            "gpu_cache_target_tp requires a source checkpoint cache without finalized experts"
        )
    flags["gpu_cache_target_tp"] = parts
    flags["gpu_cache_bytes"] = cache
    return flags
