# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIXL transfer helpers for sealed file-backed artifacts."""

from __future__ import annotations

import contextlib
import logging
import os
import random
import shutil
import tarfile
import tempfile
import threading
import time
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import uuid4

import grpc
import torch

from .. import p2p_pb2
from ..metrics import metrics as install_metrics
from ..nixl_transfer import NIXL_DRAM_MEM_TYPE, NixlTransferManager
from ..topology import (
    apply_policy,
    blocks_selection,
    in_domain,
    local_topology,
    resolve_policy,
    warn_if_no_domain_match,
)
from .artifact_manifest import (
    _crc32c_hex,
    artifact_source_metadata,
    artifact_manifest_id,
    build_artifact_manifest,
)
from .payload import accelerators_compatible
from .publisher import PublisherThread
from .publish import _get_worker_host, _publish_metadata_to_server
from .worker_server import (
    WorkerGrpcServer,
    fetch_artifact_manifest_chunks,
    fetch_artifact_manifest_header,
    prepare_artifact_chunk,
    release_artifact_chunk,
)

logger = logging.getLogger("modelexpress.metadata.artifact_transfer")

_DEFAULT_SOURCE_MAX_BUFFERS = 16
_DEFAULT_MAX_INFLIGHT_CHUNKS = 4
# Source-side leases are released and their buffers may be reused after this TTL.
# Keep it longer than the target transfer timeout so normal transfers complete
# and explicitly release leases before the source expires them.
_DEFAULT_LEASE_TTL_SECONDS = 300.0
_RESOURCE_EXHAUSTED_PREPARE_ATTEMPTS = 5
_RESOURCE_EXHAUSTED_INITIAL_DELAY_SECONDS = 0.05
_RESOURCE_EXHAUSTED_MAX_DELAY_SECONDS = 0.5
_SKIPPED_ENTRY_PREVIEW = 5


@dataclass
class _ArtifactChunkLease:
    artifact_id: str
    chunk: p2p_pb2.ArtifactManifestChunk
    slot_index: int
    expires_at: float


@dataclass
class _ArtifactBufferSlot:
    buffer: torch.Tensor
    registered: object | None


@dataclass
class _TargetBufferSlot:
    buffer: torch.Tensor
    registered: object | None


@dataclass(frozen=True)
class ArtifactBundle:
    """Source-side tar bundle and manifest published by an artifact worker."""

    source_root: Path
    bundle_root: Path
    tar_path: Path
    manifest: p2p_pb2.ArtifactManifest
    artifact_id: str


@dataclass(frozen=True)
class ArtifactCacheRoot:
    """Named source and target directories packaged into one cache artifact."""

    name: str
    source_root: Path
    target_root: Path
    optional: bool = False


@dataclass(frozen=True)
class ArtifactSourceEndpoint:
    """MX-discovered worker endpoint for one published artifact source."""

    mx_source_id: str
    worker_id: str
    worker_rank: int
    worker_grpc_endpoint: str
    artifact_id: str


@dataclass
class PublishedArtifactSource:
    """Running source-side artifact publication."""

    endpoint: ArtifactSourceEndpoint
    grpc_server: WorkerGrpcServer
    heartbeat: PublisherThread
    artifact_chunk_manager: "NixlArtifactChunkManager"

    def stop(self) -> None:
        self.heartbeat.stop()
        self.grpc_server.unregister_artifact_source(
            self.endpoint.mx_source_id,
            self.endpoint.artifact_id,
        )
        self.artifact_chunk_manager.close()


@runtime_checkable
class ArtifactTransfer(Protocol):
    """Backend-independent definition of one file-backed artifact.

    This interface describes what is packaged and how the staged files are
    installed. It deliberately does not describe how the bundle moves between
    workers; that is supplied by a transport backend.
    """

    name: str
    mx_source_type: int
    roots: tuple[ArtifactCacheRoot, ...]
    bundle_root: Path

    def prepare_source(self) -> ArtifactBundle:
        """Seal local source files and return the publishable artifact."""

    def install(
        self,
        header: p2p_pb2.GetArtifactManifestHeaderResponse,
    ) -> None:
        """Install a transferred artifact into the target root."""

    def target_file_paths(self) -> list[Path]:
        """Return local staging paths used by file-oriented transports."""


@dataclass(frozen=True)
class TarredArtifactTransfer(ArtifactTransfer):
    """Tar-backed artifact used by all transport backends."""

    name: str
    mx_source_type: int
    roots: tuple[ArtifactCacheRoot, ...]
    bundle_root: Path
    chunk_size: int | None = None
    tar_name: str = "artifact.tar"

    def prepare_source(self) -> ArtifactBundle:
        """Tar the source directories into bundle_root and build their manifest."""
        start = time.perf_counter()
        root_archives = self._root_archives()
        self._validate_archive_names(root_archives)
        bundle_path = self.bundle_root.resolve()
        resolved_sources: dict[str, Path | None] = {}
        for tar_name, root in root_archives:
            source_candidate = root.source_root.resolve()
            if bundle_path == source_candidate or bundle_path.is_relative_to(
                source_candidate
            ):
                raise ValueError("artifact bundle_root must not be inside source_root")
            try:
                resolved_source = root.source_root.resolve(strict=True)
            except FileNotFoundError:
                if not root.optional:
                    raise
                resolved_source = None
            if resolved_source is not None and not resolved_source.is_dir():
                raise ValueError(
                    f"artifact source root is not a directory: {resolved_source}"
                )
            resolved_sources[tar_name] = resolved_source

        source_path = resolved_sources[self.tar_name]
        if source_path is None:
            raise ValueError("primary artifact source root is required")

        bundle_path.mkdir(parents=True, exist_ok=True)
        tar_paths = {bundle_path / tar_name for tar_name, _ in root_archives}
        for child in bundle_path.iterdir():
            if child not in tar_paths:
                raise ValueError(
                    f"artifact bundle_root must be dedicated; found {child}"
                )
        for tar_path in tar_paths:
            tar_path.unlink(missing_ok=True)

        for tar_name, _ in root_archives:
            tar_path = bundle_path / tar_name
            resolved_source = resolved_sources[tar_name]
            if resolved_source is None:
                with tarfile.open(tar_path, "w"):
                    pass
                continue
            entries, skipped = _tar_source_entries(resolved_source)
            _log_skipped_entries(tar_name, skipped)
            _write_tar_from_entries(tar_path, resolved_source, entries)

        manifest = build_artifact_manifest(
            bundle_path,
            chunk_size=self.chunk_size,
            mx_source_type=self.mx_source_type,
        )
        artifact_id = artifact_manifest_id(manifest)
        elapsed = time.perf_counter() - start
        total_size = sum(file.size for file in manifest.files)
        logger.info(
            "[TIMING] Artifact prepare complete: name=%s artifact_id=%s "
            "files=%d chunks=%d size=%.2f MiB elapsed=%.3fs",
            self.name,
            artifact_id,
            len(manifest.files),
            len(manifest.chunks),
            _mib(total_size),
            elapsed,
        )
        return ArtifactBundle(
            source_root=source_path,
            bundle_root=bundle_path,
            tar_path=bundle_path / self.tar_name,
            manifest=manifest,
            artifact_id=artifact_id,
        )

    def install(
        self,
        header: p2p_pb2.GetArtifactManifestHeaderResponse,
    ) -> None:
        start = time.perf_counter()
        root_archives = self._root_archives()
        self._validate_archive_names(root_archives)
        expected_names = {tar_name for tar_name, _ in root_archives}
        file_names = [Path(file.path).name for file in header.files]
        if len(set(file_names)) != len(file_names):
            raise ValueError("artifact bundle files must be unique by archive name")
        files_by_name = dict(zip(file_names, header.files, strict=True))
        if set(files_by_name) != expected_names:
            raise ValueError(
                "artifact bundle files do not match configured cache roots: "
                f"{sorted(files_by_name)} != {sorted(expected_names)}"
            )
        installed_targets = []
        validate_total = 0.0
        extract_total = 0.0
        for tar_name, root in root_archives:
            tar_file = Path(files_by_name[tar_name].path).resolve(strict=True)
            output_path = root.target_root.resolve()
            output_path.mkdir(parents=True, exist_ok=True)
            archive_bytes = tar_file.stat().st_size
            # The two steps are timed separately because they fail differently:
            # validate is a Python walk over the member list and scales with
            # file count; extract writes the file contents and scales with
            # bytes and with the target filesystem. One number could not say
            # which is slow.
            step_start = time.perf_counter()
            with install_metrics.time_artifact_install_step(self.name, root.name, "validate"):
                _validate_tar_members(tar_file)
            validate_seconds = time.perf_counter() - step_start
            step_start = time.perf_counter()
            with install_metrics.time_artifact_install_step(self.name, root.name, "extract"):
                _extract_tar_members(tar_file, output_path)
            extract_seconds = time.perf_counter() - step_start
            install_metrics.record_artifact_install_bytes(self.name, root.name, archive_bytes)
            validate_total += validate_seconds
            extract_total += extract_seconds
            logger.info(
                "[TIMING] Artifact archive extracted: name=%s archive=%s target=%s "
                "size=%.2f MiB validate=%.3fs extract=%.3fs",
                self.name,
                root.name,
                output_path,
                _mib(archive_bytes),
                validate_seconds,
                extract_seconds,
            )
            installed_targets.append(str(output_path))
        elapsed = time.perf_counter() - start
        logger.info(
            "[TIMING] Artifact install complete: artifact_id=%s targets=%s "
            "size=%.2f MiB validate=%.3fs extract=%.3fs elapsed=%.3fs",
            header.artifact_id,
            installed_targets,
            _mib(header.total_size),
            validate_total,
            extract_total,
            elapsed,
        )

    def target_file_paths(self) -> list[Path]:
        root_archives = self._root_archives()
        self._validate_archive_names(root_archives)
        bundle_path = self.bundle_root.resolve()
        for _, root in root_archives:
            target_path = root.target_root.resolve()
            if bundle_path == target_path or bundle_path.is_relative_to(target_path):
                raise ValueError("artifact bundle_root must not be inside target_root")
        bundle_path.mkdir(parents=True, exist_ok=True)
        tar_paths = [bundle_path / tar_name for tar_name, _ in root_archives]
        for child in bundle_path.iterdir():
            if child not in tar_paths:
                raise ValueError(
                    f"artifact bundle_root must be dedicated; found {child}"
                )
        for tar_path in tar_paths:
            if tar_path.is_symlink():
                raise ValueError(
                    f"artifact target bundle path must not be a symlink: {tar_path}"
                )
        return sorted(tar_paths)

    def _root_archives(self) -> tuple[tuple[str, ArtifactCacheRoot], ...]:
        if not self.roots:
            raise ValueError("artifact transfer requires at least one cache root")
        return ((self.tar_name, self.roots[0]),) + tuple(
            (f"{root.name}.tar", root) for root in self.roots[1:]
        )

    @staticmethod
    def _validate_archive_names(
        root_archives: tuple[tuple[str, ArtifactCacheRoot], ...],
    ) -> None:
        names = [tar_name for tar_name, _ in root_archives]
        if any(Path(name).name != name for name in names):
            raise ValueError("artifact tar names must be file names, not paths")
        if len(set(names)) != len(names):
            raise ValueError("artifact tar names must be unique")


def torch_compile_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "torch_compile_cache",
        p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def triton_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "triton_cache",
        p2p_pb2.MX_SOURCE_TYPE_TRITON_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def tvm_ffi_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "tvm_ffi_cache",
        p2p_pb2.MX_SOURCE_TYPE_TVM_FFI_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def deep_gemm_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "deep_gemm_cache",
        p2p_pb2.MX_SOURCE_TYPE_DEEP_GEMM_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def tilelang_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "tilelang_cache",
        p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def cute_dsl_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "cute_dsl_cache",
        p2p_pb2.MX_SOURCE_TYPE_CUTE_DSL_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
    )


def flashinfer_cache_artifact_transfer(
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None = None,
    additional_roots: tuple[ArtifactCacheRoot, ...] = (),
) -> ArtifactTransfer:
    return _cache_artifact_transfer(
        "flashinfer_cache",
        p2p_pb2.MX_SOURCE_TYPE_FLASHINFER_CACHE,
        source_root,
        target_root,
        bundle_root,
        chunk_size=chunk_size,
        additional_roots=additional_roots,
    )


def publish_artifact_source(
    mx_client,
    transfer: ArtifactTransfer,
    bundle: ArtifactBundle,
    identity: p2p_pb2.SourceIdentity,
    nixl_manager: NixlTransferManager,
    worker_id: str,
    *,
    worker_grpc_server: WorkerGrpcServer,
    worker_rank: int = 0,
    node_rank: int = 0,
    max_inflight_chunks: int = _DEFAULT_SOURCE_MAX_BUFFERS,
    host: str | None = None,
    accelerator: str = "cuda",
) -> PublishedArtifactSource:
    """Publish a prepared artifact source to the MX server for discovery."""
    if identity.mx_source_type != transfer.mx_source_type:
        raise ValueError(
            "artifact identity mx_source_type does not match transfer "
            f"source type: {identity.mx_source_type} != {transfer.mx_source_type}"
        )
    if artifact_manifest_id(bundle.manifest) != bundle.artifact_id:
        raise ValueError("artifact bundle id does not match its manifest")
    if bundle.manifest.mx_source_type != transfer.mx_source_type:
        raise ValueError(
            "artifact manifest mx_source_type does not match transfer "
            f"source type: {bundle.manifest.mx_source_type} != {transfer.mx_source_type}"
        )

    policy = resolve_policy(timeout=0)
    if blocks_selection(policy):
        raise LookupError("required artifact publish topology is unknown")
    topology = local_topology()
    worker_host = host or _get_worker_host()
    metadata_endpoint = _nixl_metadata_endpoint(worker_host, nixl_manager)
    if worker_grpc_server.port is None:
        raise RuntimeError("worker gRPC server must be started before artifact publish")
    worker_grpc_endpoint = f"{worker_host}:{worker_grpc_server.port}"
    worker = p2p_pb2.WorkerMetadata(
        worker_rank=worker_rank,
        metadata_endpoint=metadata_endpoint,
        agent_name=nixl_manager.agent_name,
        worker_grpc_endpoint=worker_grpc_endpoint,
        artifact_source=artifact_source_metadata(bundle.manifest, node_rank=node_rank),
        accelerator=accelerator,
        topology=topology,
    )
    if policy is not None and policy.required and not in_domain(worker, policy):
        raise LookupError("required artifact publish topology changed during resolution")
    artifact_chunk_manager = NixlArtifactChunkManager(
        nixl_manager,
        max_buffers=max_inflight_chunks,
    )
    try:
        mx_source_id = _publish_metadata_to_server(
            mx_client=mx_client,
            identity=identity,
            worker=worker,
            worker_id=worker_id,
            worker_rank=worker_rank,
        )
    except Exception:
        artifact_chunk_manager.close()
        raise
    try:
        worker_grpc_server.register_artifact_source(
            mx_source_id,
            bundle.artifact_id,
            bundle.manifest,
            artifact_chunk_manager,
        )
    except Exception:
        artifact_chunk_manager.close()
        raise

    heartbeat = PublisherThread(
        mx_client=mx_client,
        mx_source_id=mx_source_id,
        worker_id=worker_id,
        worker_rank=worker_rank,
        nixl_manager=nixl_manager,
    )
    try:
        nixl_manager.refresh_agent_metadata()
        heartbeat.start()
    except Exception:
        worker_grpc_server.unregister_artifact_source(mx_source_id, bundle.artifact_id)
        artifact_chunk_manager.close()
        raise
    logger.debug(
        "Published artifact source to MX server "
        "(mx_source_id=%s, artifact_id=%s, worker_grpc=%s)",
        mx_source_id,
        bundle.artifact_id,
        worker_grpc_endpoint,
    )
    return PublishedArtifactSource(
        endpoint=ArtifactSourceEndpoint(
            mx_source_id=mx_source_id,
            worker_id=worker_id,
            worker_rank=worker_rank,
            worker_grpc_endpoint=worker_grpc_endpoint,
            artifact_id=bundle.artifact_id,
        ),
        grpc_server=worker_grpc_server,
        heartbeat=heartbeat,
        artifact_chunk_manager=artifact_chunk_manager,
    )


def iter_artifact_sources(
    mx_client,
    identity: p2p_pb2.SourceIdentity,
    *,
    worker_rank: int | None = None,
    node_rank: int | None = None,
    artifact_id: str = "",
    accelerator: str = "",
    shuffle: bool = False,
):
    policy = resolve_policy()
    if blocks_selection(policy):
        raise LookupError("required artifact source topology is unknown")
    sources = mx_client.list_sources(
        identity=identity,
        status_filter=p2p_pb2.SOURCE_STATUS_READY,
    )
    candidates = [
        source
        for source in sources.instances
        if (worker_rank is None or source.worker_rank == worker_rank)
        and accelerators_compatible(
            accelerator,
            source.accelerator,
            mx_source_type=identity.mx_source_type,
        )
    ]
    warn_if_no_domain_match(candidates, policy, worker_rank)
    if shuffle and len(candidates) > 1:
        random.Random().shuffle(candidates)
    found_any = False
    last_metadata_error: Exception | None = None
    for source in apply_policy(candidates, policy):
        try:
            metadata = mx_client.get_metadata(source.mx_source_id, source.worker_id)
        except Exception as exc:
            last_metadata_error = exc
            logger.warning(
                "Failed to fetch artifact metadata for source worker %s: %s; "
                "skipping candidate",
                source.worker_id,
                exc,
            )
            continue
        if not metadata.found:
            continue
        worker = metadata.worker
        if policy is not None and policy.required and not in_domain(worker, policy):
            continue
        if worker.WhichOneof("source_payload") != "artifact_source":
            continue
        if not accelerators_compatible(
            accelerator,
            worker.accelerator,
            mx_source_type=identity.mx_source_type,
        ):
            continue
        if node_rank is not None and worker.artifact_source.node_rank != node_rank:
            continue
        if not worker.worker_grpc_endpoint:
            continue
        published_artifact_id = worker.artifact_source.artifact_id
        if artifact_id and published_artifact_id != artifact_id:
            continue
        found_any = True
        yield ArtifactSourceEndpoint(
            mx_source_id=metadata.mx_source_id,
            worker_id=metadata.worker_id,
            worker_rank=worker.worker_rank,
            worker_grpc_endpoint=worker.worker_grpc_endpoint,
            artifact_id=published_artifact_id,
        )
    if not found_any and last_metadata_error is not None:
        raise last_metadata_error


def discover_artifact_source(
    mx_client,
    identity: p2p_pb2.SourceIdentity,
    *,
    worker_rank: int | None = None,
    node_rank: int | None = None,
    artifact_id: str = "",
    accelerator: str = "",
) -> ArtifactSourceEndpoint:
    """Find a ready engine artifact source through the MX server.

    Artifact sources are not rank-matched by default. Pass node_rank for
    node-scoped artifacts or worker_rank for worker-specific artifacts. Pass
    accelerator to skip sources published by an incompatible runtime; engine
    JIT/compile caches (Torch compile, Triton, DeepGEMM, FlashInfer, etc.) are
    accelerator-specific, so a cache bundle from a different accelerator family
    must not be installed. Empty means unknown and is accepted for backward
    compatibility, matching RDMA tensor source selection.
    Transfer-domain policy filters source refs before fetching metadata and
    rechecks required domains on the fetched worker.
    """
    endpoint = next(
        iter_artifact_sources(
            mx_client,
            identity,
            worker_rank=worker_rank,
            node_rank=node_rank,
            artifact_id=artifact_id,
            accelerator=accelerator,
            shuffle=False,
        ),
        None,
    )
    if endpoint is None:
        raise LookupError("no ready artifact source found")
    return endpoint


def _cache_artifact_transfer(
    name: str,
    mx_source_type: int,
    source_root: str | Path,
    target_root: str | Path,
    bundle_root: str | Path,
    *,
    chunk_size: int | None,
    additional_roots: tuple[ArtifactCacheRoot, ...] = (),
) -> ArtifactTransfer:
    return TarredArtifactTransfer(
        name=name,
        mx_source_type=mx_source_type,
        roots=(
            ArtifactCacheRoot(
                name="primary",
                source_root=Path(source_root),
                target_root=Path(target_root),
            ),
            *additional_roots,
        ),
        bundle_root=Path(bundle_root),
        chunk_size=chunk_size,
    )


class NixlArtifactChunkManager:
    """Source-side lease manager for artifact chunks staged in NIXL DRAM."""

    def __init__(
        self,
        nixl_manager: NixlTransferManager,
        max_buffers: int = _DEFAULT_SOURCE_MAX_BUFFERS,
        lease_ttl_seconds: float = _DEFAULT_LEASE_TTL_SECONDS,
    ):
        if max_buffers <= 0:
            raise ValueError("artifact chunk manager max_buffers must be positive")
        if lease_ttl_seconds <= 0:
            raise ValueError("artifact chunk manager lease_ttl_seconds must be positive")
        self._nixl_manager = nixl_manager
        self._max_buffers = max_buffers
        self._lease_ttl_seconds = lease_ttl_seconds
        self._slots: list[_ArtifactBufferSlot] = []
        self._free_slots: list[int] = []
        self._leases: dict[str, _ArtifactChunkLease] = {}
        self._lock = threading.Lock()

    def prepare(
        self,
        manifest: p2p_pb2.ArtifactManifest,
        artifact_id: str,
        chunk: p2p_pb2.ArtifactManifestChunk,
    ) -> tuple[str, p2p_pb2.ArtifactChunkTransferDescriptor, bytes]:
        if chunk.file_index >= len(manifest.files):
            raise ValueError(
                f"chunk {chunk.chunk_index} references missing file_index "
                f"{chunk.file_index}"
            )
        if chunk.length == 0:
            raise ValueError(f"chunk {chunk.chunk_index} has zero length")
        if chunk.length > manifest.chunk_size:
            raise ValueError(
                f"chunk {chunk.chunk_index} length {chunk.length} exceeds "
                f"manifest chunk_size {manifest.chunk_size}"
            )

        slot_index = self._reserve_slot(int(manifest.chunk_size))
        slot = self._slots[slot_index]
        view = slot.buffer.narrow(0, 0, int(chunk.length))
        try:
            file = manifest.files[chunk.file_index]
            _read_file_range_into_buffer(
                Path(file.path),
                chunk.file_offset,
                chunk.length,
                view,
            )
        except Exception:
            self._release_slot(slot_index)
            raise

        lease_id = str(uuid4())
        with self._lock:
            self._leases[lease_id] = _ArtifactChunkLease(
                artifact_id=artifact_id,
                chunk=chunk,
                slot_index=slot_index,
                expires_at=time.monotonic() + self._lease_ttl_seconds,
            )
        descriptor = p2p_pb2.ArtifactChunkTransferDescriptor(
            addr=slot.buffer.data_ptr(),
            length=chunk.length,
            device_id=0,
        )
        return lease_id, descriptor, self._nixl_manager.nixl_metadata

    def release(self, lease_id: str) -> tuple[str, p2p_pb2.ArtifactManifestChunk]:
        with self._lock:
            self._expire_leases_locked()
            lease = self._leases.pop(lease_id)
        self._release_slot(lease.slot_index)
        return lease.artifact_id, lease.chunk

    def close(self) -> None:
        with self._lock:
            slots = self._slots
            self._slots = []
            self._free_slots = []
            self._leases = {}
        for slot in slots:
            if slot.registered is None:
                continue
            try:
                self._nixl_manager.deregister_memory(slot.registered)
            except Exception:
                logger.warning(
                    "Failed to deregister source artifact buffer",
                    exc_info=True,
                )

    def _reserve_slot(self, buffer_size: int) -> int:
        with self._lock:
            self._expire_leases_locked()
            if self._slots and buffer_size > self._slots[0].buffer.numel():
                raise ValueError(
                    f"artifact chunk size {buffer_size} exceeds registered buffer "
                    f"size {self._slots[0].buffer.numel()}"
                )
            if not self._free_slots and len(self._slots) < self._max_buffers:
                # Grow on demand so the buffer cap is not an upfront reservation.
                slot_index = len(self._slots)
                buffer = torch.empty(buffer_size, dtype=torch.uint8, device="cpu")
                registered = self._nixl_manager.register_dram_buffer(buffer)
                self._slots.append(
                    _ArtifactBufferSlot(buffer=buffer, registered=registered)
                )
                self._free_slots.append(slot_index)
            if not self._free_slots:
                raise RuntimeError("all artifact transfer buffers are currently leased")
            return self._free_slots.pop()

    def _release_slot(self, slot_index: int) -> None:
        with self._lock:
            self._free_slots.append(slot_index)

    def _expire_leases_locked(self) -> None:
        now = time.monotonic()
        expired = [
            lease_id
            for lease_id, lease in self._leases.items()
            if lease.expires_at <= now
        ]
        for lease_id in expired:
            lease = self._leases.pop(lease_id)
            self._free_slots.append(lease.slot_index)
            logger.warning(
                "Expired artifact chunk lease %s for chunk %d; released buffer slot %d",
                lease_id,
                lease.chunk.chunk_index,
                lease.slot_index,
            )


def transfer_artifact_from_worker(
    endpoint: str,
    mx_source_id: str,
    artifact_id: str,
    nixl_manager: NixlTransferManager,
    timeout: float = 120.0,
    max_inflight_chunks: int = _DEFAULT_MAX_INFLIGHT_CHUNKS,
    target_file_paths: list[str | Path] | None = None,
) -> p2p_pb2.GetArtifactManifestHeaderResponse:
    """Transfer all files in an artifact from one source worker via NIXL."""
    start = time.perf_counter()
    if max_inflight_chunks <= 0:
        raise ValueError("max_inflight_chunks must be positive")
    # One channel for the whole transfer: the per-chunk prepare/release RPCs
    # below would otherwise each open a fresh TCP connection to the source.
    with grpc.insecure_channel(endpoint) as channel:
        header, _ = fetch_artifact_manifest_header(
            endpoint,
            mx_source_id=mx_source_id,
            artifact_id=artifact_id,
            channel=channel,
        )
        chunks = _fetch_all_chunks(
            endpoint,
            mx_source_id,
            header.artifact_id,
            expected_chunk_count=header.chunk_count,
            channel=channel,
        )
        _validate_fetched_artifact_manifest(header, chunks, artifact_id)
        target_header = _header_with_target_file_paths(header, target_file_paths)
        target_files = target_header.files
        _prepare_target_files(target_files)
        if not chunks:
            elapsed = time.perf_counter() - start
            logger.info(
                "[TIMING] Artifact transfer complete: artifact_id=%s source=%s "
                "files=%d chunks=0 size=%.2f MiB elapsed=%.3fs throughput=%.2f Gbps",
                header.artifact_id,
                endpoint,
                header.file_count,
                _mib(header.total_size),
                elapsed,
                _gbps(header.total_size, elapsed),
            )
            return target_header

        target_slots = _register_target_buffers(
            nixl_manager,
            buffer_size=max(int(chunk.length) for chunk in chunks),
            buffer_count=min(max_inflight_chunks, len(chunks)),
        )
        remote_agent_name = ""
        loaded_source_metadata: bytes | None = None
        try:
            next_chunk = 0
            while next_chunk < len(chunks):
                batch = chunks[next_chunk : next_chunk + max_inflight_chunks]
                prepared = _prepare_chunk_batch(
                    endpoint,
                    mx_source_id,
                    header.artifact_id,
                    batch,
                    channel=channel,
                )
                released_leases: set[str] = set()
                release_lock = threading.Lock()

                def _release_once(
                    response: p2p_pb2.PrepareArtifactChunkResponse,
                ) -> None:
                    with release_lock:
                        if response.lease_id in released_leases:
                            return
                        released_leases.add(response.lease_id)
                    if not _release_prepared_chunk(
                        endpoint,
                        mx_source_id,
                        header.artifact_id,
                        response,
                        channel=channel,
                    ):
                        with release_lock:
                            released_leases.discard(response.lease_id)

                try:
                    latest_metadata = prepared[-1].source_metadata
                    if latest_metadata != loaded_source_metadata:
                        remote_agent_name = nixl_manager.add_remote_agent(
                            latest_metadata
                        )
                        loaded_source_metadata = latest_metadata
                    _transfer_prepared_batch(
                        nixl_manager,
                        remote_agent_name,
                        target_files,
                        prepared,
                        target_slots,
                        timeout,
                        release_fn=_release_once,
                    )
                finally:
                    for response in prepared:
                        _release_once(response)
                next_chunk += len(prepared)
        except Exception:
            _cleanup_target_files(target_files)
            raise
        finally:
            _close_target_buffers(nixl_manager, target_slots)

    elapsed = time.perf_counter() - start
    logger.info(
        "[TIMING] Artifact transfer complete: artifact_id=%s source=%s "
        "files=%d chunks=%d size=%.2f MiB elapsed=%.3fs throughput=%.2f Gbps",
        header.artifact_id,
        endpoint,
        header.file_count,
        header.chunk_count,
        _mib(header.total_size),
        elapsed,
        _gbps(header.total_size, elapsed),
    )
    return target_header


def _transfer_prepared_batch(
    nixl_manager: NixlTransferManager,
    remote_agent_name: str,
    files,
    prepared: list[p2p_pb2.PrepareArtifactChunkResponse],
    target_slots: list[_TargetBufferSlot],
    timeout: float,
    release_fn=None,
) -> None:
    first_error: Exception | None = None
    with futures.ThreadPoolExecutor(max_workers=len(prepared)) as executor:
        pending = [
            executor.submit(
                _transfer_prepared_chunk,
                nixl_manager,
                remote_agent_name,
                files,
                response,
                target_slots[index],
                timeout,
                release_fn,
            )
            for index, response in enumerate(prepared)
        ]
        for future in futures.as_completed(pending):
            try:
                future.result()
            except Exception as exc:
                if first_error is None or (
                    isinstance(exc, TimeoutError)
                    and not isinstance(first_error, TimeoutError)
                ):
                    first_error = exc
    if first_error is not None:
        raise first_error


def _transfer_prepared_chunk(
    nixl_manager: NixlTransferManager,
    remote_agent_name: str,
    files,
    response: p2p_pb2.PrepareArtifactChunkResponse,
    target_slot: _TargetBufferSlot,
    timeout: float,
    release_fn=None,
) -> None:
    try:
        nixl_manager.receive_dram_into_buffer(
            remote_agent_name=remote_agent_name,
            remote_addr=response.source.addr,
            local_buffer=target_slot.buffer,
            size=response.source.length,
            remote_device_id=response.source.device_id,
            remote_mem_type=NIXL_DRAM_MEM_TYPE,
            timeout_seconds=timeout,
        )
    finally:
        if release_fn is not None:
            release_fn(response)
    tensor = target_slot.buffer.narrow(0, 0, int(response.source.length))
    _verify_and_write_chunk(files, response.chunk, tensor)


def _register_target_buffers(
    nixl_manager: NixlTransferManager,
    buffer_size: int,
    buffer_count: int,
) -> list[_TargetBufferSlot]:
    slots: list[_TargetBufferSlot] = []
    try:
        for _ in range(buffer_count):
            buffer = torch.empty(buffer_size, dtype=torch.uint8, device="cpu")
            registered = nixl_manager.register_dram_buffer(buffer)
            slots.append(_TargetBufferSlot(buffer=buffer, registered=registered))
    except Exception:
        _close_target_buffers(nixl_manager, slots)
        raise
    return slots


def _close_target_buffers(
    nixl_manager: NixlTransferManager,
    slots: list[_TargetBufferSlot],
) -> None:
    for slot in slots:
        if slot.registered is None:
            continue
        try:
            nixl_manager.deregister_memory(slot.registered)
        except Exception:
            logger.warning("Failed to deregister target artifact buffer", exc_info=True)


@dataclass(frozen=True)
class _SkippedEntry:
    path: Path
    kind: str
    detail: str


def _tar_source_entries(source_root: Path) -> tuple[list[str], list[_SkippedEntry]]:
    """Enumerate the archive members under source_root.

    Only regular files and directories are listed, which keeps the
    file-or-directory invariant that _validate_tar_members enforces on the
    receiving side. Anything else is reported back so the caller can log it.

    Symlinks are left out rather than followed or copied verbatim: in the JIT
    caches this packs they are derived state that the engine rebuilds. The
    walk does not descend into a symlinked directory and members are added
    without recursion, so dropping one costs the link entry alone.
    """
    names: list[str] = []
    skipped: list[_SkippedEntry] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        directory = Path(dirpath)
        names.append(_tar_member_name(directory, source_root))
        kept: list[str] = []
        for name in sorted(dirnames):
            path = directory / name
            if path.is_symlink():
                skipped.append(_classify_skipped_entry(path, source_root))
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = directory / name
            if path.is_symlink() or not path.is_file():
                skipped.append(_classify_skipped_entry(path, source_root))
                continue
            names.append(_tar_member_name(path, source_root))
    return names, skipped


def _tar_member_name(path: Path, source_root: Path) -> str:
    relative = path.relative_to(source_root).as_posix()
    return "./" if relative == "." else f"./{relative}"


def _classify_skipped_entry(path: Path, source_root: Path) -> _SkippedEntry:
    if not path.is_symlink():
        return _SkippedEntry(path=path, kind="not a file or directory", detail="")
    try:
        detail = os.readlink(path)
    except OSError:
        detail = ""
    resolved = path.resolve()
    if not resolved.exists():
        return _SkippedEntry(path=path, kind="broken symlink", detail=detail)
    if resolved.is_relative_to(source_root):
        return _SkippedEntry(path=path, kind="internal symlink", detail=detail)
    return _SkippedEntry(path=path, kind="external symlink", detail=detail)


def _log_skipped_entries(archive_name: str, skipped: list[_SkippedEntry]) -> None:
    if not skipped:
        return
    internal = [entry for entry in skipped if entry.kind == "internal symlink"]
    if internal:
        logger.debug(
            "Artifact archive %s skipped %d symlink(s) resolving inside the "
            "source root; their targets are archived under their real paths",
            archive_name,
            len(internal),
        )
    notable = [entry for entry in skipped if entry.kind != "internal symlink"]
    if not notable:
        return
    preview = ", ".join(
        f"{entry.path} ({entry.kind}{f' -> {entry.detail}' if entry.detail else ''})"
        for entry in notable[:_SKIPPED_ENTRY_PREVIEW]
    )
    remaining = len(notable) - _SKIPPED_ENTRY_PREVIEW
    if remaining > 0:
        preview = f"{preview}, ... {remaining} more"
    logger.warning(
        "Artifact archive %s skipped %d path(s) that a tar archive cannot "
        "carry as a file or directory; engines that need them rebuild them on "
        "demand: %s",
        archive_name,
        len(notable),
        preview,
    )


def _write_tar_from_entries(
    tar_path: Path,
    source_root: Path,
    entries: list[str],
) -> None:
    # GNU format matches what `tar -cf` wrote before and, unlike the PAX
    # default, does not add an extended header to every member for its
    # sub-second mtime.
    with tarfile.open(tar_path, "w", format=tarfile.GNU_FORMAT) as archive:
        for name in entries:
            archive.add(source_root / name, arcname=name, recursive=False)


def _validate_tar_members(tar_path: Path) -> None:
    with tarfile.open(tar_path, mode="r:") as archive:
        for member in archive:
            name = member.name
            while name.startswith("./"):
                name = name[2:]
            parts = [part for part in name.split("/") if part]
            if name.startswith("/") or ".." in parts:
                raise ValueError(f"unsafe tar member path: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported tar member type: {member.name}")


def _tar_member_parts(name: str) -> list[str]:
    return [part for part in name.split("/") if part and part != "."]


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _ensure_extract_dir(root: str, directory: str, created_dirs: list[str]) -> None:
    """Create directory below root, one level at a time, never following a symlink.

    New directories start owner-only (0700) so files published into them are
    not reachable by other users before the archived mode is restored.
    """
    relative = os.path.relpath(directory, root)
    current = root
    for part in [p for p in relative.split(os.sep) if p and p != "."]:
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise ValueError(f"refusing to extract through symlink: {current}")
        if not os.path.isdir(current):
            os.mkdir(current, 0o700)
            created_dirs.append(current)


def _extract_tar_members(tar_path: Path, output_path: Path) -> None:
    """Extract an archive that passed _validate_tar_members into output_path.

    Each regular file is written to a temporary file in its destination
    directory and then published with os.replace(), so a process that already
    has the old file open keeps reading it and a later open sees the complete
    new file, never a partly written one. Directories this call creates get
    their archived mode (minus the process umask) once their contents are in
    place.
    """
    root = str(output_path)
    umask = _current_umask()
    ensured: set[str] = set()
    created_dirs: list[str] = []
    dir_modes: dict[str, int] = {}
    with tarfile.open(tar_path, mode="r:") as archive:
        for member in archive:
            destination = os.path.join(root, *_tar_member_parts(member.name))
            if member.isdir():
                directory = destination
                dir_modes[directory] = member.mode
            elif member.isfile():
                directory = os.path.dirname(destination)
            else:
                raise ValueError(f"unsupported tar member type: {member.name}")
            if directory not in ensured:
                _ensure_extract_dir(root, directory, created_dirs)
                ensured.add(directory)
            if member.isfile():
                _publish_tar_member(archive, member, directory, destination, umask)
    # Deepest first so a read-only parent never blocks a child.
    for directory in sorted(created_dirs, key=len, reverse=True):
        mode = dir_modes.get(directory)
        if mode is None:
            mode = 0o777
        os.chmod(directory, mode & 0o755 & ~umask)


def _publish_tar_member(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    directory: str,
    destination: str,
    umask: int,
) -> None:
    # Short fixed prefix: a destination basename near NAME_MAX would otherwise
    # make the temporary name too long for the filesystem.
    fd, temp_path = tempfile.mkstemp(
        prefix=".mx-",
        suffix=".partial",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"tar member has no file data: {member.name}")
            with source:
                shutil.copyfileobj(source, handle)
        # Archived mode, never group or world writable, and never wider than
        # the receiver's umask allows (what tar does for a non-root user).
        os.chmod(temp_path, member.mode & 0o755 & ~umask)
        os.utime(temp_path, (member.mtime, member.mtime))
        os.replace(temp_path, destination)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_path)
        raise


def _nixl_metadata_endpoint(host: str, nixl_manager: NixlTransferManager) -> str:
    listen_port = getattr(nixl_manager, "_listen_port", None)
    if listen_port is None:
        return ""
    return f"{host}:{listen_port}"


def _cleanup_target_files(files) -> None:
    for file in files:
        try:
            Path(file.path).unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove partial artifact file %s", file.path)


def _header_with_target_file_paths(
    header: p2p_pb2.GetArtifactManifestHeaderResponse,
    target_file_paths: list[str | Path] | None,
) -> p2p_pb2.GetArtifactManifestHeaderResponse:
    if target_file_paths is None:
        return header
    if len(target_file_paths) != len(header.files):
        raise ValueError(
            "target_file_paths length must match artifact file count: "
            f"{len(target_file_paths)} != {len(header.files)}"
        )

    target_header = p2p_pb2.GetArtifactManifestHeaderResponse()
    target_header.CopyFrom(header)
    del target_header.files[:]
    for source_file, target_path in zip(header.files, target_file_paths, strict=True):
        target_file = p2p_pb2.ArtifactManifestFile()
        target_file.CopyFrom(source_file)
        target_file.path = Path(target_path).absolute().as_posix()
        target_header.files.append(target_file)
    return target_header


def _prepare_chunk_batch(
    endpoint: str,
    mx_source_id: str,
    artifact_id: str,
    chunks: list[p2p_pb2.ArtifactManifestChunk],
    channel: grpc.Channel | None = None,
) -> list[p2p_pb2.PrepareArtifactChunkResponse]:
    prepared: list[p2p_pb2.PrepareArtifactChunkResponse] = []
    resource_exhausted_attempts = 0
    delay = _RESOURCE_EXHAUSTED_INITIAL_DELAY_SECONDS
    rng = random.Random()
    while len(prepared) < len(chunks):
        chunk = chunks[len(prepared)]
        try:
            response, _ = prepare_artifact_chunk(
                endpoint,
                mx_source_id=mx_source_id,
                artifact_id=artifact_id,
                chunk_index=chunk.chunk_index,
                channel=channel,
            )
            prepared.append(response)
            resource_exhausted_attempts = 0
            delay = _RESOURCE_EXHAUSTED_INITIAL_DELAY_SECONDS
        except Exception as exc:
            if _is_resource_exhausted(exc):
                if prepared:
                    return prepared
                resource_exhausted_attempts += 1
                if resource_exhausted_attempts >= _RESOURCE_EXHAUSTED_PREPARE_ATTEMPTS:
                    raise
                time.sleep(delay * rng.uniform(0.5, 1.0))
                delay = min(delay * 2.0, _RESOURCE_EXHAUSTED_MAX_DELAY_SECONDS)
                continue
            _release_prepared_chunks(
                endpoint, mx_source_id, artifact_id, prepared, channel=channel
            )
            raise
    return prepared


def _is_resource_exhausted(exc: Exception) -> bool:
    return (
        isinstance(exc, grpc.RpcError)
        and exc.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    )


def _release_prepared_chunk(
    endpoint: str,
    mx_source_id: str,
    artifact_id: str,
    response: p2p_pb2.PrepareArtifactChunkResponse,
    channel: grpc.Channel | None = None,
) -> bool:
    try:
        release_artifact_chunk(
            endpoint,
            mx_source_id=mx_source_id,
            artifact_id=artifact_id,
            lease_id=response.lease_id,
            channel=channel,
        )
        return True
    except Exception:
        logger.warning(
            "Failed to release prepared artifact chunk lease %s",
            response.lease_id,
            exc_info=True,
        )
        return False


def _release_prepared_chunks(
    endpoint: str,
    mx_source_id: str,
    artifact_id: str,
    prepared: list[p2p_pb2.PrepareArtifactChunkResponse],
    channel: grpc.Channel | None = None,
) -> None:
    for response in prepared:
        _release_prepared_chunk(
            endpoint,
            mx_source_id,
            artifact_id,
            response,
            channel=channel,
        )


def _prepare_target_files(files) -> None:
    for file in files:
        path = Path(file.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError(f"artifact target file must not be a symlink: {path}")
        with path.open("wb") as output:
            output.truncate(file.size)


def _fetch_all_chunks(
    endpoint: str,
    mx_source_id: str,
    artifact_id: str,
    *,
    expected_chunk_count: int,
    channel: grpc.Channel | None = None,
) -> list[p2p_pb2.ArtifactManifestChunk]:
    if expected_chunk_count == 0:
        return []
    chunks: list[p2p_pb2.ArtifactManifestChunk] = []
    start = 0
    while True:
        response, _ = fetch_artifact_manifest_chunks(
            endpoint,
            mx_source_id=mx_source_id,
            artifact_id=artifact_id,
            start_chunk_index=start,
            channel=channel,
        )
        chunks.extend(response.chunks)
        if len(chunks) > expected_chunk_count:
            raise RuntimeError("artifact chunk pages exceeded chunk_count")
        if not response.next_page_token:
            return chunks
        next_start = int(response.next_page_token)
        if next_start <= start:
            raise RuntimeError("artifact chunk page token did not advance")
        start = next_start


def _validate_fetched_artifact_manifest(
    header: p2p_pb2.GetArtifactManifestHeaderResponse,
    chunks: list[p2p_pb2.ArtifactManifestChunk],
    expected_artifact_id: str,
) -> None:
    if expected_artifact_id and header.artifact_id != expected_artifact_id:
        raise RuntimeError("artifact header id mismatch")
    if header.file_count != len(header.files) or header.chunk_count != len(chunks):
        raise RuntimeError("artifact manifest count mismatch")

    files = list(header.files)
    coverage = [0 for _ in files]
    for chunk_index, chunk in enumerate(chunks):
        if (
            chunk.chunk_index != chunk_index
            or chunk.file_index >= len(files)
            or chunk.length == 0
            or chunk.length > header.chunk_size
        ):
            raise RuntimeError("invalid artifact chunk table")
        file = files[chunk.file_index]
        if chunk.file_offset != coverage[chunk.file_index]:
            raise RuntimeError("artifact chunk coverage gap or overlap")
        coverage[chunk.file_index] += chunk.length
        if coverage[chunk.file_index] > file.size:
            raise RuntimeError("artifact chunk exceeds file size")

    if any(file.file_index != index for index, file in enumerate(files)):
        raise RuntimeError("invalid artifact file table")
    if any(covered != file.size for covered, file in zip(coverage, files, strict=True)):
        raise RuntimeError("artifact file coverage mismatch")

    manifest = p2p_pb2.ArtifactManifest(
        manifest_version=header.manifest_version,
        mx_source_type=header.mx_source_type,
        chunk_size=header.chunk_size,
        files=header.files,
        chunks=chunks,
    )
    computed_artifact_id = artifact_manifest_id(manifest)
    if computed_artifact_id != header.artifact_id:
        raise RuntimeError("artifact manifest id mismatch")


def _mib(size_bytes: int) -> float:
    return size_bytes / (1024 * 1024)


def _gbps(size_bytes: int, elapsed_secs: float) -> float:
    if elapsed_secs <= 0:
        return 0.0
    return size_bytes * 8 / elapsed_secs / 1_000_000_000


def _read_file_range_into_buffer(
    path: Path,
    offset: int,
    length: int,
    buffer: torch.Tensor,
) -> None:
    with path.open("rb") as file:
        file.seek(offset)
        view = memoryview(buffer.numpy()).cast("B")
        read = file.readinto(view)
    if read != length:
        raise OSError(f"short read from {path}: expected {length} bytes, got {read}")


def _verify_and_write_chunk(
    files,
    chunk: p2p_pb2.ArtifactManifestChunk,
    tensor: torch.Tensor,
) -> None:
    if chunk.file_index >= len(files):
        raise ValueError(
            f"chunk {chunk.chunk_index} references missing file_index "
            f"{chunk.file_index}"
        )
    array = tensor.numpy()
    checksum = _crc32c_hex(array)
    if checksum != chunk.checksum:
        raise RuntimeError(
            f"artifact chunk {chunk.chunk_index} crc32c mismatch: "
            f"expected {chunk.checksum}, got {checksum}"
        )

    data = memoryview(array).cast("B")
    path = Path(files[chunk.file_index].path)
    # Transfer threads open independent file descriptors and write non-overlapping
    # manifest chunks, so they do not share a mutable file offset.
    with path.open("r+b") as output:
        output.seek(chunk.file_offset)
        output.write(data)
