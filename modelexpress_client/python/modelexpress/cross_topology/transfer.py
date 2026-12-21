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
from contextlib import ExitStack, contextmanager

import torch

from modelexpress.adapter import EngineAdapter
from modelexpress.metadata.worker_server import WorkerGrpcServer
from modelexpress.nixl_transfer import NixlTransferManager, ReadPreparationError
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport

from .capture import CheckpointCapture, checkpoint_dtype, tensor_digest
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


def _publish(capture, adapter: EngineAdapter, options, identity):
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


def capture_native(adapter: EngineAdapter, result, tp, options):
    with _rank_phase(adapter, "source capture"):
        capture = CheckpointCapture(
            adapter.get_worker_rank(),
            tp,
            "cpu",
            options.get("max_staging_bytes", 2 * 1024**3),
            pin_memory=True,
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
    error = publication = None
    try:
        settings = receive_settings(options)
        manifests, shapes, dtypes, domains = _native_metadata(
            options, identity, settings, reads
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
                manager,
                shapes,
                dtypes,
                domains,
                adapter.get_target_device(),
                **settings,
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
        max_staging_bytes=2 * 1024**3,
        max_batch_bytes=64 * 1024**2,
        max_batch_descriptors=4096,
    ):
        self.manager = manager
        self.device = device
        self.shapes, self.dtypes, self.domains = shapes, dtypes, domains
        self.verify_checksums = verify_checksums
        self.max_staging_bytes = max_staging_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_batch_descriptors = max_batch_descriptors
        self.transport = None
        self.reads = None
        self._copy_streams = set()
        self.arenas = {}
        self.tiny_views = {}
        self.arena_names = {}
        self.started = self.complete = False
        self.read_in_flight = False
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
        self._read_views(self.tiny_views.items())

    def _read_views(self, items):
        descriptors = []
        for name, tensor in items:
            for descriptor in plan_tensor(name, tensor, self.domains[name]):
                descriptors.append(descriptor)
                if len(descriptors) == self.max_batch_descriptors:
                    self._read_batch(descriptors)
                    descriptors = []
        if descriptors:
            self._read_batch(descriptors)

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
                self._wait_for_copies()
                views, used, offset = {}, 0, 0
            views[name] = self._view(arena, name, offset)
            used = offset + size
        if views:
            self._read_views(views.items())
            yield views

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
        if self.started:
            raise RuntimeError("checkpoint stream can only be consumed once")
        self.started = True
        started = time.perf_counter()
        self._prepare_arenas()
        self.receive_seconds += time.perf_counter() - started
        batches = self._batches()
        batch = {}
        for name in self.shapes:
            started = time.perf_counter()
            if name in self.tiny_views:
                tensor = self.tiny_views[name]
                self._verify(name, tensor)
            else:
                if name not in batch:
                    batch = next(batches)
                view = batch.pop(name)
                self._verify(name, view)
                tensor = self._copy_owned(view)
            self.receive_seconds += time.perf_counter() - started
            yield name, tensor
            del tensor
        self._wait_for_copies()
        if self.arenas:
            self.manager.deregister_tensors(list(self.arena_names.values()))
        self.complete = True
        logger.info(
            "CROSS_TOPOLOGY_RECEIVED tensors=%d bytes=%d seconds=%.6f "
            "peak_registered_bytes=%d verified=%s verified_inputs=%d "
            "registration_calls=%d read_batches=%d copy_seconds=%.6f",
            len(self.shapes),
            self.transport.bytes_moved,
            self.receive_seconds,
            self.peak_registered_bytes,
            str(self.verify_checksums).lower(),
            self.verified_inputs,
            self.registration_calls,
            self.read_batches,
            self.copy_seconds,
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
        if stream.read_in_flight:
            _failed_reads.append(stream)
        else:
            try:
                if stream.read_batches:
                    torch.cuda.synchronize()
                stream.release()
            except BaseException:
                _failed_reads.append(stream)
                raise
