# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI-safe artifact transfer protocol tests."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import stat
import tarfile
import threading
import time
from concurrent import futures
from pathlib import Path
from unittest.mock import MagicMock

import grpc
import pytest
import torch

import modelexpress.metadata.artifact_transfer as artifact_transfer_module
import modelexpress.metadata.worker_server as worker_server_module
from modelexpress import p2p_pb2, p2p_pb2_grpc
from modelexpress.metadata.artifact_manifest import (
    artifact_manifest_id,
    build_artifact_manifest,
)
from modelexpress.metadata.artifact_transfer import (
    ArtifactTransfer,
    ArtifactBundle,
    ArtifactCacheRoot,
    cute_dsl_cache_artifact_transfer,
    deep_gemm_cache_artifact_transfer,
    discover_artifact_source,
    flashinfer_cache_artifact_transfer,
    publish_artifact_source,
    transfer_artifact_from_worker,
    triton_cache_artifact_transfer,
    tilelang_cache_artifact_transfer,
    tvm_ffi_cache_artifact_transfer,
    torch_compile_cache_artifact_transfer,
)
from modelexpress.metadata.source_id import compute_mx_source_id
from modelexpress.metadata.worker_server import (
    WorkerGrpcServer,
    WorkerServiceServicer,
    prepare_tensor_read,
    fetch_tensor_manifest,
)


def test_transfer_artifact_from_worker_reconstructs_file_and_releases_leases(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=5,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {
        file.path: artifact_file.read_bytes()
        for file in manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        header = transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=1.0,
        )
    finally:
        server.stop(grace=None)

    assert header.artifact_id == artifact_id
    assert artifact_file.read_bytes() == b"0123456789abcdef"
    assert target_nixl.loaded_metadata == [b"fake-source-metadata"]
    assert sorted(target_nixl.received_addrs) == [
        chunk_manager.prepared_addrs_by_chunk[index]
        for index in range(len(manifest.chunks))
    ]
    assert target_nixl.registered_sizes == [5, 5, 5, 5]
    assert target_nixl.deregistered_count == 4
    assert not chunk_manager.leases
    assert sorted(chunk_manager.released_chunks) == [0, 1, 2, 3]


def test_transfer_artifact_from_worker_reuses_one_channel(tmp_path, monkeypatch):
    """One transfer must not open one TCP connection per chunk RPC.

    The per-chunk prepare/release RPCs used to open a fresh channel each, so a
    transfer of N chunks dialed the same endpoint 2N+ times. Repeated transfers
    then piled up TIME_WAIT sockets until connects failed with EADDRNOTAVAIL.
    """
    chunk_count = 64
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"x" * (16 * chunk_count))
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=16,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    assert len(manifest.chunks) == chunk_count
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {
        file.path: artifact_file.read_bytes() for file in manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    real_insecure_channel = grpc.insecure_channel
    opened = []

    def counting_channel(*args, **kwargs):
        opened.append(args[0] if args else kwargs.get("target"))
        return real_insecure_channel(*args, **kwargs)

    monkeypatch.setattr(grpc, "insecure_channel", counting_channel)
    try:
        transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=5.0,
        )
    finally:
        server.stop(grace=None)

    assert len(opened) == 1, (
        f"transferring a {chunk_count}-chunk artifact opened {len(opened)} "
        f"connections to the same endpoint; the transfer should share one channel"
    )
    assert not chunk_manager.leases
    assert artifact_file.read_bytes() == b"x" * (16 * chunk_count)


def test_worker_grpc_server_shares_port_for_tensor_and_artifact_sources(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"compiled-cache")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=8,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    server = WorkerGrpcServer(
        tensor_protos=[
            p2p_pb2.TensorDescriptor(
                name="weight",
                addr=1234,
                size=8,
                device_id=0,
                dtype="torch.float16",
            )
        ],
        mx_source_id=None,
        port=0,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
        worker_id="weight-generation",
    )
    port = server.start()
    endpoint = f"127.0.0.1:{port}"
    server.set_mx_source_id("weight-source")
    server.register_artifact_source(
        "artifact-source",
        artifact_id,
        manifest,
        object(),
    )

    try:
        tensor_manifest = fetch_tensor_manifest(
            endpoint,
            "weight-source",
            timeout=1.0,
            worker_id="weight-generation",
        )
        header, _ = artifact_transfer_module.fetch_artifact_manifest_header(
            endpoint,
            "artifact-source",
            artifact_id,
            timeout=1.0,
        )
        with pytest.raises(grpc.RpcError):
            artifact_transfer_module.fetch_artifact_manifest_header(
                endpoint,
                "weight-source",
                artifact_id,
                timeout=1.0,
            )
    finally:
        server.stop(grace=None)

    assert [tensor.name for tensor in tensor_manifest.tensors] == ["weight"]
    assert tensor_manifest.agent_name == "source-agent"
    assert tensor_manifest.metadata_endpoint == "127.0.0.1:5555"
    assert header.mx_source_id == "artifact-source"
    assert header.artifact_id == artifact_id


def test_tensor_read_drain_waits_for_inflight_lease_and_rejects_new_readers():
    server = WorkerGrpcServer(
        tensor_protos=[
            p2p_pb2.TensorDescriptor(
                name="weight",
                addr=1234,
                size=8,
                device_id=0,
                dtype="torch.float16",
            )
        ],
        mx_source_id="source-123",
        port=0,
        worker_id="generation-1",
    )
    port = server.start()
    endpoint = f"127.0.0.1:{port}"
    lease, _ = prepare_tensor_read(
        endpoint,
        "source-123",
        worker_id="generation-1",
        timeout=1.0,
    )
    drain_finished = threading.Event()
    drain_started = threading.Event()

    def drain() -> None:
        drain_started.set()
        server.drain_tensor_reads(timeout=5.0)
        drain_finished.set()

    thread = threading.Thread(target=drain)
    thread.start()
    try:
        assert drain_started.wait(timeout=1.0)
        assert not drain_finished.is_set()
        deadline = time.monotonic() + 1.0
        while True:
            try:
                late_lease, _ = prepare_tensor_read(
                    endpoint,
                    "source-123",
                    worker_id="generation-1",
                    timeout=1.0,
                )
            except grpc.RpcError as error:
                exc_info = error
                break
            late_lease.release()
            late_lease.close()
            if time.monotonic() >= deadline:
                raise AssertionError("tensor source did not enter drain state")
        assert exc_info.code() == grpc.StatusCode.UNAVAILABLE
        with pytest.raises(grpc.RpcError) as manifest_error:
            fetch_tensor_manifest(
                endpoint,
                "source-123",
                worker_id="generation-1",
                timeout=1.0,
            )
        assert manifest_error.value.code() == grpc.StatusCode.UNAVAILABLE

        lease.release()
        thread.join(timeout=2.0)
        assert drain_finished.is_set()
    finally:
        lease.close()
        server.stop(grace=None)


def test_tensor_read_drain_timeout_restores_source_availability():
    server = WorkerGrpcServer(
        tensor_protos=[],
        mx_source_id="source-123",
        port=0,
        worker_id="generation-1",
    )
    port = server.start()
    endpoint = f"127.0.0.1:{port}"
    lease, _ = prepare_tensor_read(
        endpoint,
        "source-123",
        worker_id="generation-1",
        timeout=1.0,
    )
    try:
        with pytest.raises(TimeoutError, match="tensor readers"):
            server.drain_tensor_reads(timeout=0.01)

        next_lease, _ = prepare_tensor_read(
            endpoint,
            "source-123",
            worker_id="generation-1",
            timeout=1.0,
        )
        next_lease.release()
        next_lease.close()
    finally:
        lease.release()
        lease.close()
        server.stop(grace=None)


def test_abandoned_tensor_read_lease_expires_without_client_cleanup(monkeypatch):
    monkeypatch.setattr(
        "modelexpress.metadata.worker_server._tensor_read_lease_timeout_seconds",
        lambda: 0.01,
    )
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        worker_id="generation-1",
    )
    response = servicer.PrepareTensorRead(
        p2p_pb2.PrepareTensorReadRequest(
            mx_source_id="source-123",
            worker_id="generation-1",
        ),
        MagicMock(),
    )
    assert response.lease_id

    # Simulate a target pod disappearing without calling ReleaseTensorRead.
    time.sleep(0.02)
    servicer.drain_tensor_reads(timeout=0)


def test_tensor_read_lease_covers_handshake_and_transfer_timeouts(monkeypatch):
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "10")

    assert worker_server_module._tensor_read_lease_timeout_seconds() == 270


def test_tensor_manifest_does_not_prepare_an_rl_read_lease():
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
    )
    servicer.GetTensorManifest(
        p2p_pb2.GetTensorManifestRequest(mx_source_id="source-123"),
        MagicMock(),
    )
    servicer.GetTensorManifest(
        p2p_pb2.GetTensorManifestRequest(mx_source_id="source-123"),
        MagicMock(),
    )

    servicer.drain_tensor_reads(timeout=0)


def test_prepare_tensor_read_requires_source_id():
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
    )
    context = MagicMock()
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        servicer.PrepareTensorRead(
            p2p_pb2.PrepareTensorReadRequest(),
            context,
        )

    assert context.abort.call_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT


def test_fetch_tensor_manifest_rejects_stale_worker_generation():
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        worker_id="new-generation",
    )
    server, port = _start_server(servicer)

    try:
        with pytest.raises(grpc.RpcError) as exc_info:
            fetch_tensor_manifest(
                f"127.0.0.1:{port}",
                "source-123",
                worker_id="old-generation",
                timeout=1.0,
            )
    finally:
        server.stop(grace=None)

    assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert "worker_id mismatch" in exc_info.value.details()


def test_fetch_tensor_manifest_default_timeout_is_five_seconds(monkeypatch):
    channel = MagicMock()
    stub = MagicMock()
    stub.GetTensorManifest.return_value = p2p_pb2.GetTensorManifestResponse()
    monkeypatch.setattr(grpc, "insecure_channel", MagicMock(return_value=channel))
    monkeypatch.setattr(
        p2p_pb2_grpc,
        "WorkerServiceStub",
        MagicMock(return_value=stub),
    )

    fetch_tensor_manifest("source:6555", "source-123")

    assert stub.GetTensorManifest.call_args.kwargs["timeout"] == 5.0
    channel.close.assert_called_once()


def test_fetch_tensor_manifest_closes_channel_on_rpc_error(monkeypatch):
    channel = MagicMock()
    stub = MagicMock()
    stub.GetTensorManifest.side_effect = grpc.RpcError("manifest failed")
    monkeypatch.setattr(grpc, "insecure_channel", MagicMock(return_value=channel))
    monkeypatch.setattr(
        p2p_pb2_grpc,
        "WorkerServiceStub",
        MagicMock(return_value=stub),
    )

    with pytest.raises(grpc.RpcError, match="manifest failed"):
        fetch_tensor_manifest("source:6555", "source-123")

    channel.close.assert_called_once()


def test_prepare_tensor_read_releases_a_rejected_response(monkeypatch):
    channel = MagicMock()
    stub = MagicMock()
    stub.PrepareTensorRead.return_value = p2p_pb2.PrepareTensorReadResponse(
        lease_id="lease-1",
        manifest=p2p_pb2.GetTensorManifestResponse(
            mx_source_id="unexpected-source",
            worker_id="unexpected-worker",
        ),
    )
    monkeypatch.setattr(grpc, "insecure_channel", MagicMock(return_value=channel))
    monkeypatch.setattr(
        p2p_pb2_grpc,
        "WorkerServiceStub",
        MagicMock(return_value=stub),
    )

    with pytest.raises(RuntimeError, match="mx_source_id mismatch"):
        prepare_tensor_read(
            "source:6555",
            "expected-source",
            worker_id="expected-worker",
        )

    release_request = stub.ReleaseTensorRead.call_args.args[0]
    assert release_request.mx_source_id == "unexpected-source"
    assert release_request.worker_id == "unexpected-worker"
    assert release_request.lease_id == "lease-1"
    channel.close.assert_called_once()


def test_rejected_response_preserves_validation_error_when_release_fails(
    monkeypatch,
):
    channel = MagicMock()
    stub = MagicMock()
    stub.PrepareTensorRead.return_value = p2p_pb2.PrepareTensorReadResponse(
        lease_id="lease-1",
        manifest=p2p_pb2.GetTensorManifestResponse(
            mx_source_id="unexpected-source",
        ),
    )
    stub.ReleaseTensorRead.side_effect = grpc.RpcError("release failed")
    monkeypatch.setattr(grpc, "insecure_channel", MagicMock(return_value=channel))
    monkeypatch.setattr(
        p2p_pb2_grpc,
        "WorkerServiceStub",
        MagicMock(return_value=stub),
    )

    with pytest.raises(RuntimeError, match="mx_source_id mismatch"):
        prepare_tensor_read("source:6555", "expected-source")

    channel.close.assert_called_once()


def test_fetch_tensor_manifest_accepts_legacy_source_without_worker_id():
    class LegacyServicer(p2p_pb2_grpc.WorkerServiceServicer):
        def GetTensorManifest(self, request, context):
            return p2p_pb2.GetTensorManifestResponse(
                mx_source_id=request.mx_source_id,
            )

    server, port = _start_server(LegacyServicer())

    try:
        manifest = fetch_tensor_manifest(
            f"127.0.0.1:{port}",
            "source-123",
            worker_id="selected-generation",
            timeout=1.0,
        )
    finally:
        server.stop(grace=None)

    assert list(manifest.tensors) == []


def test_new_server_accepts_legacy_request_without_worker_id():
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        worker_id="new-generation",
    )
    server, port = _start_server(servicer)

    try:
        manifest = fetch_tensor_manifest(
            f"127.0.0.1:{port}",
            "source-123",
            timeout=1.0,
        )
    finally:
        server.stop(grace=None)

    assert list(manifest.tensors) == []


def test_transfer_artifact_from_worker_retries_after_source_buffer_exhaustion(
    tmp_path,
):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=4,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {
        file.path: artifact_file.read_bytes()
        for file in manifest.files
    }
    chunk_manager = _LimitedFakeArtifactChunkManager(source_bytes_by_path, max_active=2)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=1.0,
            max_inflight_chunks=4,
        )
    finally:
        server.stop(grace=None)

    assert artifact_file.read_bytes() == b"0123456789abcdef"
    assert not chunk_manager.leases
    assert chunk_manager.max_observed_active == 2
    assert sorted(chunk_manager.released_chunks) == [0, 1, 2, 3]


def test_transfer_artifact_from_worker_cleans_partial_files_on_checksum_error(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=16,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {file.path: b"xxxxxxxxxxxxxxxx" for file in manifest.files}
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        with pytest.raises(RuntimeError, match="crc32c mismatch"):
            transfer_artifact_from_worker(
                f"127.0.0.1:{port}",
                mx_source_id="source-123",
                artifact_id=artifact_id,
                nixl_manager=target_nixl,
                timeout=1.0,
            )
    finally:
        server.stop(grace=None)

    assert not artifact_file.exists()
    assert not chunk_manager.leases
    assert target_nixl.deregistered_count == 1


def test_validate_fetched_manifest_rejects_missing_chunk(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=5,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    header = _artifact_header_from_manifest(manifest)

    with pytest.raises(RuntimeError, match="manifest count mismatch"):
        artifact_transfer_module._validate_fetched_artifact_manifest(
            header,
            list(manifest.chunks[:-1]),
            header.artifact_id,
        )


def test_validate_fetched_manifest_rejects_overlapping_chunks(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=8,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    chunks = [p2p_pb2.ArtifactManifestChunk() for _ in manifest.chunks]
    for target, source in zip(chunks, manifest.chunks, strict=True):
        target.CopyFrom(source)
    chunks[1].file_offset = 0
    header = _artifact_header_from_manifest(manifest, chunks=chunks)

    with pytest.raises(RuntimeError, match="coverage gap or overlap"):
        artifact_transfer_module._validate_fetched_artifact_manifest(
            header,
            chunks,
            header.artifact_id,
        )


def test_validate_fetched_manifest_rejects_manifest_id_mismatch(tmp_path):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=8,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    header = _artifact_header_from_manifest(manifest)
    header.artifact_id = "bad-artifact-id"

    with pytest.raises(RuntimeError, match="artifact header id mismatch"):
        artifact_transfer_module._validate_fetched_artifact_manifest(
            header,
            list(manifest.chunks),
            artifact_manifest_id(manifest),
        )


def test_tarred_artifact_transfer_prepares_single_file_bundle(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    nested = source / "nested"
    nested.mkdir()
    (source / "a.txt").write_text("alpha")
    (nested / "b.bin").write_bytes(b"beta")

    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "extract",
        tmp_path / "bundle",
        chunk_size=4,
    )
    bundle = transfer.prepare_source()
    header = p2p_pb2.GetArtifactManifestHeaderResponse(files=bundle.manifest.files)
    transfer.install(header)

    assert bundle.tar_path == (tmp_path / "bundle" / "artifact.tar").resolve()
    assert bundle.artifact_id == artifact_manifest_id(bundle.manifest)
    assert [file.path for file in bundle.manifest.files] == [
        bundle.tar_path.as_posix()
    ]
    assert bundle.manifest.files[0].size == bundle.tar_path.stat().st_size
    assert len(bundle.manifest.chunks) > 1
    assert (transfer.roots[0].target_root / "a.txt").read_text() == "alpha"
    assert (transfer.roots[0].target_root / "nested" / "b.bin").read_bytes() == b"beta"
    assert isinstance(bundle, ArtifactBundle)


def test_flashinfer_cache_transfer_includes_engine_autotune_files(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="modelexpress.metadata.artifact_transfer")
    jit_source = tmp_path / "jit-source"
    autotune_source = tmp_path / "autotune-source"
    jit_source.mkdir()
    autotune_source.mkdir()
    (jit_source / "kernel.so").write_bytes(b"compiled")
    (autotune_source / "configs.json").write_text("{}")
    jit_target = tmp_path / "jit-target"
    autotune_target = tmp_path / "autotune-target"

    source_transfer = flashinfer_cache_artifact_transfer(
        jit_source,
        tmp_path / "unused-jit-target",
        tmp_path / "source-bundle",
        additional_roots=(
            ArtifactCacheRoot(
                name="autotune",
                source_root=autotune_source,
                target_root=tmp_path / "unused-autotune-target",
                optional=True,
            ),
        ),
    )
    target_transfer = flashinfer_cache_artifact_transfer(
        jit_source,
        jit_target,
        tmp_path / "target-bundle",
        additional_roots=(
            ArtifactCacheRoot(
                name="autotune",
                source_root=autotune_source,
                target_root=autotune_target,
                optional=True,
            ),
        ),
    )
    bundle = source_transfer.prepare_source()
    source_bytes_by_path = {
        file.path: Path(file.path).read_bytes() for file in bundle.manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={bundle.artifact_id: bundle.manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        header = transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=bundle.artifact_id,
            nixl_manager=target_nixl,
            target_file_paths=target_transfer.target_file_paths(),
            timeout=1.0,
        )
        target_transfer.install(header)
    finally:
        server.stop(grace=None)

    assert [Path(file.path).name for file in bundle.manifest.files] == [
        "artifact.tar",
        "autotune.tar",
    ]
    assert [Path(file.path).name for file in header.files] == [
        "artifact.tar",
        "autotune.tar",
    ]
    assert (jit_target / "kernel.so").read_bytes() == b"compiled"
    assert (autotune_target / "configs.json").read_text() == "{}"
    assert f"targets=['{jit_target}', '{autotune_target}']" in caplog.text


def test_flashinfer_cache_transfer_allows_missing_optional_root(tmp_path):
    jit_source = tmp_path / "jit-source"
    jit_source.mkdir()
    (jit_source / "kernel.so").write_bytes(b"compiled")

    transfer = flashinfer_cache_artifact_transfer(
        jit_source,
        tmp_path / "jit-target",
        tmp_path / "bundle",
        additional_roots=(
            ArtifactCacheRoot(
                name="autotune",
                source_root=tmp_path / "missing-autotune-source",
                target_root=tmp_path / "autotune-target",
                optional=True,
            ),
        ),
    )
    bundle = transfer.prepare_source()
    transfer.install(
        p2p_pb2.GetArtifactManifestHeaderResponse(files=bundle.manifest.files)
    )

    assert (transfer.roots[0].target_root / "kernel.so").read_bytes() == b"compiled"
    assert (tmp_path / "autotune-target").is_dir()


def test_tarred_artifact_transfer_rejects_unsafe_staging(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        source / "bundle",
    )

    with pytest.raises(ValueError, match="bundle_root"):
        transfer.prepare_source()


def test_tarred_artifact_transfer_rejects_stale_bundle_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "stale.bin").write_bytes(b"stale")
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        bundle,
    )

    with pytest.raises(ValueError, match="dedicated"):
        transfer.prepare_source()


def test_tarred_artifact_transfer_rejects_target_bundle_symlink(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    bundle = tmp_path / "target-bundle"
    bundle.mkdir()
    outside = tmp_path / "outside.tar"
    outside.write_bytes(b"keep-me")
    (bundle / "artifact.tar").symlink_to(outside)
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        bundle,
    )

    with pytest.raises(ValueError, match="symlink"):
        transfer_artifact_from_worker(
            "127.0.0.1:1",
            mx_source_id="source-123",
            artifact_id="artifact",
            nixl_manager=object(),
            target_file_paths=transfer.target_file_paths(),
        )
    assert outside.read_bytes() == b"keep-me"


def _prepare_and_install(source, target, bundle):
    transfer = torch_compile_cache_artifact_transfer(source, target, bundle)
    installed = transfer.prepare_source()
    transfer.install(
        p2p_pb2.GetArtifactManifestHeaderResponse(files=installed.manifest.files)
    )
    return transfer


def test_tarred_artifact_transfer_skips_internal_symlink(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "target.txt").write_text("target")
    (source / "link.txt").symlink_to(source / "target.txt")
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "target.txt").read_text() == "target"
    assert not (target / "link.txt").exists()


def test_tarred_artifact_transfer_skips_external_symlink(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="modelexpress.metadata.artifact_transfer")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "header.h").write_text("outside")
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.so").write_bytes(b"compiled")
    (source / "include").symlink_to(outside, target_is_directory=True)
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "kernel.so").read_bytes() == b"compiled"
    assert not (target / "include").exists()
    assert (outside / "header.h").read_text() == "outside"
    assert "external symlink" in caplog.text


def test_tarred_artifact_transfer_survives_broken_symlink(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="modelexpress.metadata.artifact_transfer")
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.so").write_bytes(b"compiled")
    (source / "dangling").symlink_to(tmp_path / "never-created")
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "kernel.so").read_bytes() == b"compiled"
    assert not (target / "dangling").is_symlink()
    assert "broken symlink" in caplog.text


def test_tarred_artifact_transfer_archives_awkward_member_names(tmp_path):
    source = tmp_path / "source"
    (source / "gen").mkdir(parents=True)
    (source / "gen" / "config[sm100].inc").write_text("kept")
    (source / "gen" / "new\nline.cu").write_text("also kept")
    (source / "gen" / "link[sm100]").symlink_to(tmp_path / "never-created")
    (source / "gen" / "new\nline_link").symlink_to(tmp_path / "never-created")
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "gen" / "config[sm100].inc").read_text() == "kept"
    assert (target / "gen" / "new\nline.cu").read_text() == "also kept"
    assert not (target / "gen" / "link[sm100]").is_symlink()
    assert not (target / "gen" / "new\nline_link").is_symlink()


def test_tarred_artifact_transfer_keeps_empty_directories(tmp_path):
    source = tmp_path / "source"
    (source / "cached_ops" / "tmp").mkdir(parents=True)
    (source / "cached_ops" / "kernel.so").write_bytes(b"compiled")
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "cached_ops" / "tmp").is_dir()
    assert (target / "cached_ops" / "kernel.so").read_bytes() == b"compiled"


def test_tarred_artifact_transfer_does_not_need_a_tar_executable(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "triton" / "abc").mkdir(parents=True)
    (source / "triton" / "abc" / "kernel.cubin").write_bytes(b"cubin")
    (source / "empty").mkdir()
    target = tmp_path / "target"
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "triton" / "abc" / "kernel.cubin").read_bytes() == b"cubin"
    assert (target / "empty").is_dir()


def test_tarred_artifact_install_keeps_file_mode_and_mtime(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    launcher = source / "launcher.so"
    launcher.write_bytes(b"elf")
    launcher.chmod(0o775)
    os.utime(launcher, (1_700_000_000, 1_700_000_000))
    target = tmp_path / "target"

    _prepare_and_install(source, target, tmp_path / "bundle")

    installed = (target / "launcher.so").stat()
    assert stat.S_IMODE(installed.st_mode) == 0o755
    assert installed.st_mtime == 1_700_000_000


def test_tarred_artifact_install_replaces_existing_files_atomically(tmp_path):
    source = tmp_path / "source"
    (source / "cache").mkdir(parents=True)
    (source / "cache" / "entry.bin").write_bytes(b"new contents")
    target = tmp_path / "target"
    (target / "cache").mkdir(parents=True)
    existing = target / "cache" / "entry.bin"
    existing.write_bytes(b"old")
    old_inode = existing.stat().st_ino

    with existing.open("rb") as reader:
        _prepare_and_install(source, target, tmp_path / "bundle")
        assert reader.read() == b"old"

    assert existing.read_bytes() == b"new contents"
    assert existing.stat().st_ino != old_inode
    assert sorted(path.name for path in (target / "cache").iterdir()) == ["entry.bin"]


def test_tarred_artifact_install_removes_partial_file_on_failure(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "entry.bin").write_bytes(b"new contents")
    target = tmp_path / "target"
    target.mkdir()
    (target / "entry.bin").write_bytes(b"old")

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(artifact_transfer_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        _prepare_and_install(source, target, tmp_path / "bundle")

    assert (target / "entry.bin").read_bytes() == b"old"
    assert sorted(path.name for path in target.iterdir()) == ["entry.bin"]


def test_install_records_validate_and_extract_per_archive(tmp_path, monkeypatch):
    """Each archive of a multi-root artifact gets both steps and its byte count.

    Asserted against the collector calls rather than a registry because the
    property under test is the call site: install() is the one place the two
    steps run, and a second site would double-count the way a second phase
    site would.
    """
    recorder = MagicMock()
    recorder.time_artifact_install_step.return_value.__enter__ = MagicMock()
    recorder.time_artifact_install_step.return_value.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(artifact_transfer_module, "install_metrics", recorder)

    source = tmp_path / "source"
    (source / "cubin").mkdir(parents=True)
    (source / "kernel.so").write_bytes(b"k" * 100)
    (source / "cubin" / "a.cubin").write_bytes(b"c" * 50)
    extra = ArtifactCacheRoot(
        name="cubin",
        source_root=source / "cubin",
        target_root=tmp_path / "extract-cubin",
    )
    transfer = flashinfer_cache_artifact_transfer(
        source,
        tmp_path / "extract",
        tmp_path / "bundle",
        additional_roots=(extra,),
    )
    bundle = transfer.prepare_source()
    transfer.install(
        p2p_pb2.GetArtifactManifestHeaderResponse(files=bundle.manifest.files)
    )

    steps = [call.args for call in recorder.time_artifact_install_step.call_args_list]
    assert steps == [
        ("flashinfer_cache", "primary", "validate"),
        ("flashinfer_cache", "primary", "extract"),
        ("flashinfer_cache", "cubin", "validate"),
        ("flashinfer_cache", "cubin", "extract"),
    ]
    sizes = {Path(file.path).name: file.size for file in bundle.manifest.files}
    assert [call.args for call in recorder.record_artifact_install_bytes.call_args_list] == [
        ("flashinfer_cache", "primary", sizes["artifact.tar"]),
        ("flashinfer_cache", "cubin", sizes["cubin.tar"]),
    ]


def test_install_stops_at_validate_for_an_unsafe_archive(tmp_path, monkeypatch):
    """A rejected archive records its validate step and never reaches extract."""
    recorder = MagicMock()
    recorder.time_artifact_install_step.return_value.__enter__ = MagicMock()
    recorder.time_artifact_install_step.return_value.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(artifact_transfer_module, "install_metrics", recorder)

    tar_path = tmp_path / "artifact.tar"
    info = tarfile.TarInfo("../escape.txt")
    info.size = 6
    with tarfile.open(tar_path, "w") as archive:
        archive.addfile(info, io.BytesIO(b"escape"))
    transfer = torch_compile_cache_artifact_transfer(
        tmp_path, tmp_path / "extract", tmp_path / "bundle"
    )
    header = p2p_pb2.GetArtifactManifestHeaderResponse(
        files=[p2p_pb2.ArtifactManifestFile(path=tar_path.as_posix())]
    )

    with pytest.raises(ValueError, match="unsafe tar member"):
        transfer.install(header)

    assert [call.args for call in recorder.time_artifact_install_step.call_args_list] == [
        ("torch_compile_cache", "primary", "validate"),
    ]
    recorder.record_artifact_install_bytes.assert_not_called()


def test_extract_tarred_artifact_rejects_unsafe_member(tmp_path):
    tar_path = tmp_path / "artifact.tar"
    data = b"escape"
    info = tarfile.TarInfo("../escape.txt")
    info.size = len(data)
    with tarfile.open(tar_path, "w") as archive:
        archive.addfile(info, io.BytesIO(data))
    transfer = torch_compile_cache_artifact_transfer(
        tmp_path,
        tmp_path / "extract",
        tmp_path / "bundle",
    )
    header = p2p_pb2.GetArtifactManifestHeaderResponse(
        files=[p2p_pb2.ArtifactManifestFile(path=tar_path.as_posix())]
    )

    with pytest.raises(ValueError, match="unsafe tar member"):
        transfer.install(header)


def test_extract_tarred_artifact_rejects_duplicate_archive_names(tmp_path):
    transfer = torch_compile_cache_artifact_transfer(
        tmp_path,
        tmp_path / "extract",
        tmp_path / "bundle",
    )
    header = p2p_pb2.GetArtifactManifestHeaderResponse(
        files=[
            p2p_pb2.ArtifactManifestFile(path="left/artifact.tar"),
            p2p_pb2.ArtifactManifestFile(path="right/artifact.tar"),
        ]
    )

    with pytest.raises(ValueError, match="unique by archive name"):
        transfer.install(header)


def test_tarred_artifact_transfer_splits_transfer_and_install(tmp_path, caplog):
    source = tmp_path / "source"
    source.mkdir()
    (source / "bucket-000").mkdir()
    (source / "bucket-001").mkdir()
    (source / "bucket-000" / "kernel-00000.bin").write_bytes(b"compiled-cache-a")
    (source / "bucket-001" / "kernel-00001.bin").write_bytes(b"compiled-cache-b")
    source_transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "unused-source-target",
        tmp_path / "source-bundle",
        chunk_size=5,
    )
    target_transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "extract",
        tmp_path / "target-bundle",
        chunk_size=5,
    )
    with caplog.at_level(
        logging.INFO,
        logger="modelexpress.metadata.artifact_transfer",
    ):
        bundle = source_transfer.prepare_source()
    source_bytes_by_path = {
        file.path: Path(file.path).read_bytes()
        for file in bundle.manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={bundle.artifact_id: bundle.manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        with caplog.at_level(
            logging.INFO,
            logger="modelexpress.metadata.artifact_transfer",
        ):
            header = transfer_artifact_from_worker(
                f"127.0.0.1:{port}",
                mx_source_id="source-123",
                artifact_id=bundle.artifact_id,
                nixl_manager=target_nixl,
                target_file_paths=target_transfer.target_file_paths(),
                timeout=1.0,
            )
        assert header.files[0].path == (
            tmp_path / "target-bundle" / "artifact.tar"
        ).resolve().as_posix()
        assert not (target_transfer.roots[0].target_root / "bucket-000").exists()
        with caplog.at_level(
            logging.INFO,
            logger="modelexpress.metadata.artifact_transfer",
        ):
            target_transfer.install(header)
    finally:
        server.stop(grace=None)

    assert header.artifact_id == bundle.artifact_id
    installed_files = {
        file.relative_to(target_transfer.roots[0].target_root).as_posix(): file.read_bytes()
        for file in target_transfer.roots[0].target_root.rglob("*")
        if file.is_file()
    }
    assert installed_files == {
        "bucket-000/kernel-00000.bin": b"compiled-cache-a",
        "bucket-001/kernel-00001.bin": b"compiled-cache-b",
    }
    assert bundle.tar_path == (tmp_path / "source-bundle" / "artifact.tar").resolve()
    assert Path(header.files[0].path) == (
        tmp_path / "target-bundle" / "artifact.tar"
    ).resolve()
    assert not chunk_manager.leases
    assert sorted(chunk_manager.released_chunks) == [
        chunk.chunk_index for chunk in bundle.manifest.chunks
    ]
    assert "[TIMING] Artifact prepare complete: name=torch_compile_cache" in caplog.text
    assert (
        "[TIMING] Artifact archive extracted: name=torch_compile_cache archive=primary"
        in caplog.text
    )
    assert re.search(
        r"\[TIMING\] Artifact install complete: .*validate=\d+\.\d{3}s extract=\d+\.\d{3}s "
        r"elapsed=\d+\.\d{3}s",
        caplog.text,
    ), caplog.text
    assert "[TIMING] Artifact transfer complete" in caplog.text
    assert "[TIMING] Artifact install complete" in caplog.text


@pytest.mark.parametrize(
    ("factory", "name", "mx_source_type"),
    [
        (
            torch_compile_cache_artifact_transfer,
            "torch_compile_cache",
            p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        ),
        (
            triton_cache_artifact_transfer,
            "triton_cache",
            p2p_pb2.MX_SOURCE_TYPE_TRITON_CACHE,
        ),
        (
            tvm_ffi_cache_artifact_transfer,
            "tvm_ffi_cache",
            p2p_pb2.MX_SOURCE_TYPE_TVM_FFI_CACHE,
        ),
        (
            deep_gemm_cache_artifact_transfer,
            "deep_gemm_cache",
            p2p_pb2.MX_SOURCE_TYPE_DEEP_GEMM_CACHE,
        ),
        (
            tilelang_cache_artifact_transfer,
            "tilelang_cache",
            p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
        ),
        (
            cute_dsl_cache_artifact_transfer,
            "cute_dsl_cache",
            p2p_pb2.MX_SOURCE_TYPE_CUTE_DSL_CACHE,
        ),
        (
            flashinfer_cache_artifact_transfer,
            "flashinfer_cache",
            p2p_pb2.MX_SOURCE_TYPE_FLASHINFER_CACHE,
        ),
    ],
)
def test_cache_artifact_transfers_share_artifact_interface(
    tmp_path,
    factory,
    name,
    mx_source_type,
):
    source = tmp_path / f"{name}-source"
    source.mkdir()
    (source / "kernel.so").write_bytes(f"{name}-bytes".encode())
    transfer = factory(
        source,
        tmp_path / f"{name}-target",
        tmp_path / f"{name}-bundle",
        chunk_size=6,
    )

    assert isinstance(transfer, ArtifactTransfer)
    assert transfer.name == name
    assert transfer.mx_source_type == mx_source_type
    bundle = transfer.prepare_source()
    source_bytes_by_path = {
        file.path: Path(file.path).read_bytes()
        for file in bundle.manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={bundle.artifact_id: bundle.manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        header = transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=bundle.artifact_id,
            nixl_manager=target_nixl,
            target_file_paths=transfer.target_file_paths(),
            timeout=1.0,
        )
        assert not (transfer.roots[0].target_root / "kernel.so").exists()
        transfer.install(header)
    finally:
        server.stop(grace=None)

    assert header.mx_source_type == mx_source_type
    assert (transfer.roots[0].target_root / "kernel.so").read_bytes() == (
        f"{name}-bytes".encode()
    )


def test_publish_artifact_source_registers_mx_discovery_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"site":"site-a","rack":"rack-a"}')
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.bin").write_bytes(b"compiled-cache")
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        tmp_path / "bundle",
        chunk_size=8,
    )
    bundle = transfer.prepare_source()
    identity = p2p_pb2.SourceIdentity(
        mx_version="0.10.0",
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        model_name="test/model",
        backend_framework=p2p_pb2.BACKEND_FRAMEWORK_VLLM,
        backend_framework_version="vllm-0.10.0",
        torch_version="2.8.0",
        cuda_version="12.8",
        triton_version="3.4.0",
        gpu_arch="sm90",
        compile_config_digest="cache-key",
    )
    mx_client = _FakeMxClient(mx_source_id="server-artifact-source-id")
    source_nixl = _FakeSourceNixlManager(listen_port=7010)
    worker_server = _FakeWorkerGrpcServer()

    published = publish_artifact_source(
        mx_client,
        transfer,
        bundle,
        identity,
        source_nixl,
        worker_id="source-worker-0",
        worker_grpc_server=worker_server,
        host="127.0.0.1",
    )
    try:
        discovered = discover_artifact_source(mx_client, identity)
    finally:
        published.stop()

    assert source_nixl.refresh_metadata_count == 1
    assert discovered == published.endpoint
    assert published.endpoint.mx_source_id == "server-artifact-source-id"
    assert worker_server.registered == [
        ("server-artifact-source-id", bundle.artifact_id)
    ]
    assert worker_server.unregistered == [
        ("server-artifact-source-id", bundle.artifact_id)
    ]
    assert mx_client.published_worker.worker_grpc_endpoint == (
        published.endpoint.worker_grpc_endpoint
    )
    assert mx_client.published_worker.metadata_endpoint == "127.0.0.1:7010"
    assert mx_client.published_worker.artifact_source.artifact_id == bundle.artifact_id
    assert mx_client.published_worker.artifact_source.file_count == 1
    assert dict(mx_client.published_worker.topology) == {
        "site": "site-a", "rack": "rack-a"
    }


@pytest.mark.parametrize(
    "topology,snapshot,error",
    [
        pytest.param({}, {}, "topology is unknown", id="unknown"),
        pytest.param({"site": "site-a"}, {}, "topology changed", id="snapshot-missing"),
        pytest.param(
            {"site": "site-a"}, {"site": "site-b"}, "topology changed",
            id="snapshot-changed",
        ),
    ],
)
def test_publish_artifact_source_recovers_after_invalid_topology(
    tmp_path, monkeypatch, topology, snapshot, error
):
    _artifact_topology_policy(monkeypatch)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", json.dumps(topology))
    transfer = torch_compile_cache_artifact_transfer(
        tmp_path / "source", tmp_path / "target", tmp_path / "bundle"
    )
    transfer.roots[0].source_root.mkdir()
    bundle = transfer.prepare_source()
    identity = p2p_pb2.SourceIdentity(mx_source_type=transfer.mx_source_type)
    mx_client = _FakeMxClient()
    worker_server = _FakeWorkerGrpcServer()
    source_nixl = _FakeSourceNixlManager(listen_port=7010)
    chunk_manager = MagicMock(wraps=artifact_transfer_module.NixlArtifactChunkManager)
    monkeypatch.setattr(artifact_transfer_module, "NixlArtifactChunkManager", chunk_manager)
    monkeypatch.setattr(artifact_transfer_module, "PublisherThread", MagicMock())

    def publish():
        return publish_artifact_source(
            mx_client, transfer, bundle, identity, source_nixl,
            worker_id="source-worker", worker_grpc_server=worker_server,
            host="127.0.0.1",
        )

    with monkeypatch.context() as snapshot_patch:
        snapshot_patch.setattr(
            artifact_transfer_module, "local_topology", lambda: snapshot, raising=False
        )
        with pytest.raises(LookupError, match=error):
            publish()
    chunk_manager.assert_not_called()
    assert mx_client.published_worker is None
    assert worker_server.registered == []
    assert source_nixl.refresh_metadata_count == 0

    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"site":"site-a"}')
    published = publish()
    try:
        assert dict(mx_client.published_worker.topology) == {"site": "site-a"}
        assert len(worker_server.registered) == 1
    finally:
        published.stop()


def test_discover_artifact_source_does_not_rank_match_by_default(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.bin").write_bytes(b"compiled-cache")
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        tmp_path / "bundle",
        chunk_size=8,
    )
    bundle = transfer.prepare_source()
    identity = p2p_pb2.SourceIdentity(
        mx_version="0.10.0",
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        model_name="test/model",
    )
    mx_client = _FakeMxClient()
    published = publish_artifact_source(
        mx_client,
        transfer,
        bundle,
        identity,
        _FakeSourceNixlManager(listen_port=7010),
        worker_id="source-worker-3",
        worker_rank=3,
        worker_grpc_server=_FakeWorkerGrpcServer(),
        host="127.0.0.1",
    )
    try:
        assert discover_artifact_source(mx_client, identity) == published.endpoint
        with pytest.raises(LookupError):
            discover_artifact_source(mx_client, identity, worker_rank=0)
    finally:
        published.stop()


def test_discover_artifact_source_matches_node_rank():
    identity = p2p_pb2.SourceIdentity(
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
        model_name="test/model",
    )
    mx_source_id = compute_mx_source_id(identity)
    instances = [
        p2p_pb2.SourceInstanceRef(
            mx_source_id=mx_source_id,
            worker_id=f"source-pod-{node_rank}",
            worker_rank=worker_rank,
        )
        for node_rank, worker_rank in [(0, 3), (1, 7)]
    ]
    metadata = {
        f"source-pod-{node_rank}": p2p_pb2.GetMetadataResponse(
            found=True,
            mx_source_id=mx_source_id,
            worker_id=f"source-pod-{node_rank}",
            worker=p2p_pb2.WorkerMetadata(
                worker_rank=worker_rank,
                worker_grpc_endpoint=f"source-pod-{node_rank}:6555",
                artifact_source=p2p_pb2.ArtifactSourceMetadata(
                    artifact_id=f"artifact-{node_rank}",
                    node_rank=node_rank,
                ),
            ),
        )
        for node_rank, worker_rank in [(0, 3), (1, 7)]
    }
    mx_client = MagicMock()
    mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(
        instances=instances
    )
    mx_client.get_metadata.side_effect = (
        lambda source_id, worker_id: metadata[worker_id]
    )

    source_0 = discover_artifact_source(mx_client, identity, node_rank=0)
    source_1 = discover_artifact_source(mx_client, identity, node_rank=1)

    assert source_0.worker_id == "source-pod-0"
    assert source_0.artifact_id == "artifact-0"
    assert source_1.worker_id == "source-pod-1"
    assert source_1.worker_rank == 7
    assert source_1.artifact_id == "artifact-1"


def _artifact_discovery_client(instances_and_workers):
    """Build a MagicMock mx_client from (SourceInstanceRef, WorkerMetadata) pairs."""
    identity = p2p_pb2.SourceIdentity(
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
        model_name="test/model",
    )
    metadata = {
        ref.worker_id: p2p_pb2.GetMetadataResponse(
            found=True,
            mx_source_id=ref.mx_source_id,
            worker_id=ref.worker_id,
            worker=worker,
        )
        for ref, worker in instances_and_workers
    }
    mx_client = MagicMock()
    mx_client.list_sources.return_value = p2p_pb2.ListSourcesResponse(
        instances=[ref for ref, _ in instances_and_workers]
    )
    mx_client.get_metadata.side_effect = (
        lambda source_id, worker_id: metadata[worker_id]
    )
    return mx_client, identity


def _artifact_worker(worker_grpc_endpoint, artifact_id, accelerator=""):
    return p2p_pb2.WorkerMetadata(
        worker_grpc_endpoint=worker_grpc_endpoint,
        accelerator=accelerator,
        artifact_source=p2p_pb2.ArtifactSourceMetadata(artifact_id=artifact_id),
    )


def _artifact_topology_policy(monkeypatch, domain="site", enforcement="required"):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", domain)
    monkeypatch.setenv("MX_P2P_TOPOLOGY_ENFORCEMENT", enforcement)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", json.dumps({domain: "site-a"}))
    monkeypatch.setattr("modelexpress.topology.DOMAIN_WAIT_TIMEOUT_S", 0)


def _artifact_topology_source(worker_id, topology, metadata_topology=None):
    ref = p2p_pb2.SourceInstanceRef(
        mx_source_id="artifact-source", worker_id=worker_id, topology=topology,
    )
    worker = _artifact_worker(f"{worker_id}:6555", "artifact-id")
    worker.topology.update(topology if metadata_topology is None else metadata_topology)
    return ref, worker


@pytest.mark.parametrize("domain", ["datacenter", "site"])
def test_discover_artifact_source_required_skips_cross_domain_before_metadata(
    monkeypatch, domain
):
    _artifact_topology_policy(monkeypatch, domain)
    client, identity = _artifact_discovery_client([
        _artifact_topology_source("cross", {domain: "site-b"}),
        _artifact_topology_source("unknown", {}),
        _artifact_topology_source("empty", {domain: ""}),
        _artifact_topology_source("blank", {domain: " \t"}),
        _artifact_topology_source("same", {domain: "site-a"}),
    ])
    source = discover_artifact_source(client, identity)
    assert source.worker_id == "same"
    client.get_metadata.assert_called_once_with("artifact-source", "same")


@pytest.mark.parametrize("topology", [{}, {"site": " \t"}])
def test_discover_artifact_source_required_unknown_local_skips_listing(monkeypatch, topology):
    _artifact_topology_policy(monkeypatch)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", json.dumps(topology))
    client, identity = _artifact_discovery_client([
        _artifact_topology_source("same", topology)
    ])
    with pytest.raises(LookupError):
        discover_artifact_source(client, identity)
    client.list_sources.assert_not_called()
    client.get_metadata.assert_not_called()


@pytest.mark.parametrize("metadata_topology", [{"site": "site-b"}, {}, {"site": " \t"}])
def test_discover_artifact_source_required_rechecks_metadata_topology(
    monkeypatch, metadata_topology
):
    _artifact_topology_policy(monkeypatch)
    client, identity = _artifact_discovery_client([
        _artifact_topology_source("drifted", {"site": "site-a"}, metadata_topology)
    ])
    with pytest.raises(LookupError):
        discover_artifact_source(client, identity)
    client.get_metadata.assert_called_once_with("artifact-source", "drifted")


@pytest.mark.parametrize(
    "source_accelerator,source_rank,should_warn",
    [
        pytest.param("cuda", 0, True, id="cross-domain"),
        pytest.param("xpu", 0, False, id="incompatible"),
        pytest.param("cuda", 1, False, id="other-rank"),
    ],
)
def test_discover_artifact_source_warns_only_for_domain_filtered_candidates(
    monkeypatch, caplog, source_accelerator, source_rank, should_warn
):
    _artifact_topology_policy(monkeypatch)
    ref, worker = _artifact_topology_source("source", {"site": "site-b"})
    ref.accelerator = source_accelerator
    ref.worker_rank = source_rank
    client, identity = _artifact_discovery_client([(ref, worker)])

    with caplog.at_level(logging.WARNING), pytest.raises(
        LookupError, match="no ready artifact source"
    ):
        discover_artifact_source(client, identity, accelerator="cuda", worker_rank=0)

    warnings = [record for record in caplog.records if "No P2P source shares" in record.message]
    assert len(warnings) == int(should_warn)
    if should_warn:
        assert "site='site-a'" in warnings[0].message


def test_discover_artifact_source_preferred_orders_same_domain_and_allows_fallback(monkeypatch):
    _artifact_topology_policy(monkeypatch, enforcement="preferred")
    cross = _artifact_topology_source("cross", {"site": "site-b"})
    same = _artifact_topology_source("same", {"site": "site-a"})
    client, identity = _artifact_discovery_client([cross, same])
    assert discover_artifact_source(client, identity).worker_id == "same"
    client.get_metadata.assert_called_once_with("artifact-source", "same")
    client, identity = _artifact_discovery_client([cross])
    assert discover_artifact_source(client, identity).worker_id == "cross"


def test_discover_artifact_source_unset_policy_preserves_source_order(monkeypatch):
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    client, identity = _artifact_discovery_client([
        _artifact_topology_source("legacy", {}),
        _artifact_topology_source("same", {"site": "site-a"}),
    ])
    assert discover_artifact_source(client, identity).worker_id == "legacy"


def test_discover_artifact_source_skips_incompatible_accelerator():
    # A compatible source listed after an incompatible one must still be
    # chosen; the incompatible source is dropped before GetMetadata.
    mx_source_id = compute_mx_source_id(
        p2p_pb2.SourceIdentity(
            mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
            model_name="test/model",
        )
    )
    incompatible = p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id, worker_id="other-0", accelerator="other"
    )
    compatible = p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id, worker_id="cuda-0", accelerator="cuda"
    )
    mx_client, identity = _artifact_discovery_client(
        [
            (incompatible, _artifact_worker("other-0:6555", "a-other", "other")),
            (compatible, _artifact_worker("cuda-0:6555", "a-cuda", "cuda")),
        ]
    )

    discovered = discover_artifact_source(mx_client, identity, accelerator="cuda")

    assert discovered.worker_id == "cuda-0"
    # The incompatible source was filtered before its metadata was fetched.
    mx_client.get_metadata.assert_called_once_with(mx_source_id, "cuda-0")


def test_discover_artifact_source_rejects_cross_family_hetero_pair():
    # cuda<->xpu is enabled for weights but artifacts stay strict same-family:
    # a cuda target must not install an xpu-published cache bundle.
    mx_source_id = compute_mx_source_id(
        p2p_pb2.SourceIdentity(
            mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
            model_name="test/model",
        )
    )
    xpu_source = p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id, worker_id="xpu-0", accelerator="xpu"
    )
    mx_client, identity = _artifact_discovery_client(
        [(xpu_source, _artifact_worker("xpu-0:6555", "a-xpu", "xpu"))]
    )

    with pytest.raises(LookupError):
        discover_artifact_source(mx_client, identity, accelerator="cuda")

    # The incompatible source was dropped before any metadata fetch.
    mx_client.get_metadata.assert_not_called()


def test_discover_artifact_source_empty_accelerator_is_compatible():
    # A source whose ref predates the accelerator field (empty) is accepted;
    # a populated mismatch is still skipped.
    mx_source_id = compute_mx_source_id(
        p2p_pb2.SourceIdentity(
            mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
            model_name="test/model",
        )
    )
    legacy = p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id, worker_id="legacy-0", accelerator=""
    )
    mx_client, identity = _artifact_discovery_client(
        [(legacy, _artifact_worker("legacy-0:6555", "a-legacy", ""))]
    )

    discovered = discover_artifact_source(mx_client, identity, accelerator="cuda")

    assert discovered.worker_id == "legacy-0"


def test_discover_artifact_source_rechecks_worker_metadata_accelerator():
    # Defense-in-depth: an empty ref accelerator passes the pre-fetch filter,
    # but the authoritative WorkerMetadata.accelerator mismatch is caught after
    # GetMetadata, so no incompatible source is returned.
    mx_source_id = compute_mx_source_id(
        p2p_pb2.SourceIdentity(
            mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TILELANG_CACHE,
            model_name="test/model",
        )
    )
    drifted = p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id, worker_id="drift-0", accelerator=""
    )
    mx_client, identity = _artifact_discovery_client(
        [(drifted, _artifact_worker("drift-0:6555", "a-drift", "other"))]
    )

    with pytest.raises(LookupError, match="no ready artifact source"):
        discover_artifact_source(mx_client, identity, accelerator="cuda")


def test_publish_artifact_source_stops_server_when_refresh_fails(
    tmp_path,
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.bin").write_bytes(b"compiled-cache")
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        tmp_path / "bundle",
        chunk_size=8,
    )
    bundle = transfer.prepare_source()
    identity = p2p_pb2.SourceIdentity(
        mx_version="0.10.0",
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        model_name="test/model",
    )
    mx_client = _FakeMxClient()
    source_nixl = _FailingRefreshNixlManager(listen_port=7010)
    worker_server = _FakeWorkerGrpcServer()

    with pytest.raises(RuntimeError, match="refresh failed"):
        publish_artifact_source(
            mx_client,
            transfer,
            bundle,
            identity,
            source_nixl,
            worker_id="source-worker-0",
            worker_grpc_server=worker_server,
            host="127.0.0.1",
        )

    assert mx_client.published_worker is not None
    mx_source_id = compute_mx_source_id(identity)
    assert worker_server.registered == [(mx_source_id, bundle.artifact_id)]
    assert worker_server.unregistered == [(mx_source_id, bundle.artifact_id)]


def test_torch_compile_cache_transfer_discovers_source_through_mx_server(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "bucket-000").mkdir()
    (source / "bucket-001").mkdir()
    (source / "bucket-000" / "kernel-00000.bin").write_bytes(b"compiled-cache-a")
    (source / "bucket-001" / "kernel-00001.bin").write_bytes(b"compiled-cache-b")
    transfer = torch_compile_cache_artifact_transfer(
        source,
        tmp_path / "target",
        tmp_path / "bundle",
        chunk_size=8,
    )
    bundle = transfer.prepare_source()
    identity = p2p_pb2.SourceIdentity(
        mx_version="0.10.0",
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        model_name="test/model",
        backend_framework=p2p_pb2.BACKEND_FRAMEWORK_VLLM,
        backend_framework_version="vllm-0.10.0",
        torch_version="2.8.0",
        cuda_version="12.8",
        triton_version="3.4.0",
        gpu_arch="sm90",
        compile_config_digest="cache-key",
    )
    mx_source_id = compute_mx_source_id(identity)
    source_bytes_by_path = {
        file.path: Path(file.path).read_bytes()
        for file in bundle.manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id=mx_source_id,
        artifact_manifests={bundle.artifact_id: bundle.manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:7010",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)
    mx_client = _FakeMxClient()
    mx_client.publish_metadata(
        identity,
        p2p_pb2.WorkerMetadata(
            worker_rank=0,
            metadata_endpoint="127.0.0.1:7010",
            agent_name="source-agent",
            worker_grpc_endpoint=f"127.0.0.1:{port}",
            artifact_source=p2p_pb2.ArtifactSourceMetadata(
                artifact_id=bundle.artifact_id,
                total_size=sum(file.size for file in bundle.manifest.files),
                file_count=len(bundle.manifest.files),
                chunk_count=len(bundle.manifest.chunks),
            ),
        ),
        "source-worker-0",
    )

    try:
        discovered = discover_artifact_source(mx_client, identity)
        header = transfer_artifact_from_worker(
            discovered.worker_grpc_endpoint,
            discovered.mx_source_id,
            discovered.artifact_id,
            target_nixl,
            target_file_paths=transfer.target_file_paths(),
            timeout=1.0,
            max_inflight_chunks=2,
        )
        assert not transfer.roots[0].target_root.exists()
        transfer.install(header)
    finally:
        server.stop(grace=None)

    assert discovered.mx_source_id == mx_source_id
    assert discovered.artifact_id == bundle.artifact_id
    assert header.artifact_id == bundle.artifact_id
    installed_files = {
        file.relative_to(transfer.roots[0].target_root).as_posix(): file.read_bytes()
        for file in transfer.roots[0].target_root.rglob("*")
        if file.is_file()
    }
    assert installed_files == {
        "bucket-000/kernel-00000.bin": b"compiled-cache-a",
        "bucket-001/kernel-00001.bin": b"compiled-cache-b",
    }


def test_fetch_all_chunks_rejects_non_advancing_page_token(monkeypatch):
    def fake_fetch_artifact_manifest_chunks(*args, **kwargs):
        del args, kwargs
        return (
            p2p_pb2.GetArtifactManifestChunksResponse(
                mx_source_id="source-123",
                artifact_id="artifact",
                start_chunk_index=0,
                next_page_token="0",
            ),
            0,
        )

    monkeypatch.setattr(
        artifact_transfer_module,
        "fetch_artifact_manifest_chunks",
        fake_fetch_artifact_manifest_chunks,
    )

    with pytest.raises(RuntimeError, match="did not advance"):
        artifact_transfer_module._fetch_all_chunks(
            "127.0.0.1:1",
            "source-123",
            "artifact",
            expected_chunk_count=1,
        )


def _artifact_header_from_manifest(
    manifest: p2p_pb2.ArtifactManifest,
    *,
    chunks: list[p2p_pb2.ArtifactManifestChunk] | None = None,
) -> p2p_pb2.GetArtifactManifestHeaderResponse:
    if chunks is None:
        chunks = list(manifest.chunks)
    reconstructed = p2p_pb2.ArtifactManifest(
        manifest_version=manifest.manifest_version,
        mx_source_type=manifest.mx_source_type,
        chunk_size=manifest.chunk_size,
        files=manifest.files,
        chunks=chunks,
    )
    return p2p_pb2.GetArtifactManifestHeaderResponse(
        mx_source_id="source-123",
        artifact_id=artifact_manifest_id(reconstructed),
        manifest_version=manifest.manifest_version,
        mx_source_type=manifest.mx_source_type,
        total_size=sum(file.size for file in manifest.files),
        file_count=len(manifest.files),
        chunk_count=len(chunks),
        chunk_size=manifest.chunk_size,
        files=manifest.files,
    )


def _start_server(servicer) -> tuple[grpc.Server, int]:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    p2p_pb2_grpc.add_WorkerServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


class _FakeArtifactChunkManager:
    def __init__(self, source_bytes_by_path: dict[str, bytes]):
        self._source_bytes_by_path = source_bytes_by_path
        self.buffers: dict[int, bytes] = {}
        self.leases: dict[str, tuple[str, p2p_pb2.ArtifactManifestChunk, int]] = {}
        self.prepared_addrs_by_chunk: dict[int, int] = {}
        self.released_chunks: list[int] = []

    def prepare(
        self,
        manifest: p2p_pb2.ArtifactManifest,
        artifact_id: str,
        chunk: p2p_pb2.ArtifactManifestChunk,
    ) -> tuple[str, p2p_pb2.ArtifactChunkTransferDescriptor, bytes]:
        file = manifest.files[chunk.file_index]
        source = self._source_bytes_by_path[file.path]
        start = chunk.file_offset
        end = start + chunk.length
        addr = chunk.chunk_index + 1
        self.buffers[addr] = source[start:end]
        lease_id = f"lease-{chunk.chunk_index}"
        self.leases[lease_id] = (artifact_id, chunk, addr)
        self.prepared_addrs_by_chunk[chunk.chunk_index] = addr
        return (
            lease_id,
            p2p_pb2.ArtifactChunkTransferDescriptor(
                addr=addr,
                length=chunk.length,
                device_id=0,
            ),
            b"fake-source-metadata",
        )

    def release(self, lease_id: str) -> tuple[str, p2p_pb2.ArtifactManifestChunk]:
        artifact_id, chunk, addr = self.leases.pop(lease_id)
        self.buffers.pop(addr)
        self.released_chunks.append(chunk.chunk_index)
        return artifact_id, chunk


class _LimitedFakeArtifactChunkManager(_FakeArtifactChunkManager):
    def __init__(self, source_bytes_by_path: dict[str, bytes], max_active: int):
        super().__init__(source_bytes_by_path)
        self._max_active = max_active
        self.max_observed_active = 0

    def prepare(
        self,
        manifest: p2p_pb2.ArtifactManifest,
        artifact_id: str,
        chunk: p2p_pb2.ArtifactManifestChunk,
    ) -> tuple[str, p2p_pb2.ArtifactChunkTransferDescriptor, bytes]:
        if len(self.leases) >= self._max_active:
            raise RuntimeError("all artifact transfer buffers are currently leased")
        result = super().prepare(manifest, artifact_id, chunk)
        self.max_observed_active = max(self.max_observed_active, len(self.leases))
        return result


class _FakeTargetNixlManager:
    def __init__(self, source: _FakeArtifactChunkManager):
        self._source = source
        self.loaded_metadata: list[bytes] = []
        self.received_addrs: list[int] = []
        self.registered_sizes: list[int] = []
        self.deregistered_count = 0

    def add_remote_agent(self, source_metadata: bytes) -> str:
        self.loaded_metadata.append(source_metadata)
        return "source-agent"

    def register_dram_buffer(self, buffer):
        self.registered_sizes.append(buffer.numel())
        return object()

    def deregister_memory(self, registered):
        del registered
        self.deregistered_count += 1

    def receive_dram_into_buffer(
        self,
        remote_agent_name: str,
        remote_addr: int,
        local_buffer: torch.Tensor,
        size: int,
        remote_device_id: int = 0,
        remote_mem_type: str = "DRAM",
        timeout_seconds: float | None = None,
    ) -> float:
        del remote_agent_name, remote_device_id, remote_mem_type, timeout_seconds
        self.received_addrs.append(remote_addr)
        data = self._source.buffers[remote_addr]
        assert len(data) == size
        view = memoryview(local_buffer.numpy()).cast("B")
        view[:size] = data
        return 0.0


class _FakeMxClient:
    def __init__(self, mx_source_id: str | None = None):
        self.mx_source_id = mx_source_id
        self.published_identity = None
        self.published_worker = None
        self.published_worker_id = ""
        self.status_updates = []

    def publish_metadata(self, identity, worker, worker_id):
        self.published_identity = p2p_pb2.SourceIdentity()
        self.published_identity.CopyFrom(identity)
        self.published_worker = p2p_pb2.WorkerMetadata()
        self.published_worker.CopyFrom(worker)
        self.published_worker_id = worker_id
        return self.mx_source_id or compute_mx_source_id(identity)

    def list_sources(self, identity=None, status_filter=None):
        assert identity == self.published_identity
        assert status_filter == p2p_pb2.SOURCE_STATUS_READY
        return p2p_pb2.ListSourcesResponse(
            instances=[
                p2p_pb2.SourceInstanceRef(
                    mx_source_id=self.mx_source_id
                    or compute_mx_source_id(self.published_identity),
                    worker_id=self.published_worker_id,
                    model_name=self.published_identity.model_name,
                    worker_rank=self.published_worker.worker_rank,
                )
            ]
        )

    def get_metadata(self, mx_source_id, worker_id):
        assert mx_source_id == (
            self.mx_source_id or compute_mx_source_id(self.published_identity)
        )
        assert worker_id == self.published_worker_id
        worker = p2p_pb2.WorkerMetadata()
        worker.CopyFrom(self.published_worker)
        return p2p_pb2.GetMetadataResponse(
            found=True,
            worker=worker,
            mx_source_id=mx_source_id,
            worker_id=worker_id,
        )

    def update_status(self, mx_source_id, worker_id, worker_rank, status):
        self.status_updates.append((mx_source_id, worker_id, worker_rank, status))
        return True


class _FakeSourceNixlManager:
    def __init__(self, listen_port: int):
        self.agent_name = "source-agent"
        self.nixl_metadata = b"fake-source-metadata"
        self._listen_port = listen_port
        self.buffers = {}
        self.refresh_metadata_count = 0

    def register_dram_buffer(self, buffer):
        self.buffers[buffer.data_ptr()] = buffer
        return object()

    def refresh_agent_metadata(self):
        self.refresh_metadata_count += 1
        return self.nixl_metadata

    def is_healthy(self):
        return True


class _FailingRefreshNixlManager(_FakeSourceNixlManager):
    def refresh_agent_metadata(self):
        raise RuntimeError("refresh failed")


class _FakeWorkerGrpcServer:
    def __init__(self, *args, artifact_chunk_manager=None, **kwargs):
        del args, kwargs
        self.artifact_chunk_manager = artifact_chunk_manager
        self.mx_source_id = None
        self.port = 7100
        self.registered = []
        self.unregistered = []
        self.stopped = False

    def start(self):
        return 7100

    def set_mx_source_id(self, mx_source_id: str):
        self.mx_source_id = mx_source_id

    def register_artifact_source(
        self,
        mx_source_id,
        artifact_id,
        manifest,
        artifact_chunk_manager,
    ):
        del manifest
        self.artifact_chunk_manager = artifact_chunk_manager
        self.registered.append((mx_source_id, artifact_id))

    def unregister_artifact_source(self, mx_source_id, artifact_id):
        self.unregistered.append((mx_source_id, artifact_id))

    def stop(self, grace: float = 5.0):
        del grace
        self.stopped = True


def test_source_chunk_manager_defaults_to_16_buffers():
    manager = artifact_transfer_module.NixlArtifactChunkManager(MagicMock())
    assert manager._max_buffers == 16
    assert artifact_transfer_module._DEFAULT_MAX_INFLIGHT_CHUNKS == 4


def test_transfer_releases_source_lease_before_verify_and_write(tmp_path, monkeypatch):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"0123456789abcdef")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=8,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {
        file.path: artifact_file.read_bytes()
        for file in manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    original_verify = artifact_transfer_module._verify_and_write_chunk
    released_before_write: list[bool] = []

    def spy_verify(files, chunk, tensor):
        released_before_write.append(chunk.chunk_index in chunk_manager.released_chunks)
        return original_verify(files, chunk, tensor)

    monkeypatch.setattr(artifact_transfer_module, "_verify_and_write_chunk", spy_verify)

    try:
        transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=1.0,
            max_inflight_chunks=2,
        )
    finally:
        server.stop(grace=None)

    assert released_before_write == [True, True]
    assert not chunk_manager.leases


def test_prepare_chunk_batch_backs_off_exponentially(monkeypatch):
    class _ResourceExhaustedError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.RESOURCE_EXHAUSTED

    chunk = p2p_pb2.ArtifactManifestChunk(
        chunk_index=0, file_index=0, file_offset=0, length=4, checksum="00000000"
    )
    ok_response = p2p_pb2.PrepareArtifactChunkResponse(
        mx_source_id="src", artifact_id="art", lease_id="lease-0", chunk=chunk
    )
    attempts = 0

    def fake_prepare(*args, **kwargs):
        nonlocal attempts
        del args, kwargs
        attempts += 1
        if attempts < 5:
            raise _ResourceExhaustedError()
        return ok_response, 0

    sleeps: list[float] = []
    monkeypatch.setattr(artifact_transfer_module, "prepare_artifact_chunk", fake_prepare)
    monkeypatch.setattr(artifact_transfer_module.time, "sleep", sleeps.append)
    rng = MagicMock()
    rng.uniform.return_value = 1.0
    monkeypatch.setattr(
        artifact_transfer_module.random, "Random", MagicMock(return_value=rng)
    )

    prepared = artifact_transfer_module._prepare_chunk_batch(
        "127.0.0.1:1234",
        "src",
        "art",
        [chunk],
    )

    assert prepared == [ok_response]
    assert attempts == 5
    assert sleeps == [0.05, 0.1, 0.2, 0.4]


def test_prepare_chunk_batch_raises_after_max_attempts(monkeypatch):
    class _ResourceExhaustedError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.RESOURCE_EXHAUSTED

    chunk = p2p_pb2.ArtifactManifestChunk(
        chunk_index=0, file_index=0, file_offset=0, length=4, checksum="00000000"
    )
    sleeps: list[float] = []
    prepare_mock = MagicMock(side_effect=_ResourceExhaustedError())

    monkeypatch.setattr(artifact_transfer_module, "prepare_artifact_chunk", prepare_mock)
    monkeypatch.setattr(artifact_transfer_module.time, "sleep", sleeps.append)
    rng = MagicMock()
    rng.uniform.return_value = 1.0
    monkeypatch.setattr(
        artifact_transfer_module.random, "Random", MagicMock(return_value=rng)
    )

    with pytest.raises(_ResourceExhaustedError):
        artifact_transfer_module._prepare_chunk_batch(
            "127.0.0.1:1234",
            "src",
            "art",
            [chunk],
        )

    assert prepare_mock.call_count == artifact_transfer_module._RESOURCE_EXHAUSTED_PREPARE_ATTEMPTS
    assert sleeps == [0.05, 0.1, 0.2, 0.4]


def test_iter_artifact_sources_shuffles_within_topology_tier(monkeypatch):
    _artifact_topology_policy(monkeypatch, enforcement="preferred")
    cross = _artifact_topology_source("cross", {"site": "site-b"})
    same_a = _artifact_topology_source("same-a", {"site": "site-a"})
    same_b = _artifact_topology_source("same-b", {"site": "site-a"})
    client, identity = _artifact_discovery_client([cross, same_a, same_b])

    rng = MagicMock()
    rng.shuffle.side_effect = lambda items: items.reverse()
    monkeypatch.setattr(
        artifact_transfer_module.random, "Random", MagicMock(return_value=rng)
    )

    sources = list(
        artifact_transfer_module.iter_artifact_sources(client, identity, shuffle=True)
    )

    assert [source.worker_id for source in sources] == ["same-b", "same-a", "cross"]


def test_iter_artifact_sources_preserves_usable_source_when_metadata_fails(
    monkeypatch,
):
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    good = _artifact_topology_source("good", {})
    broken = _artifact_topology_source("broken", {})
    client, identity = _artifact_discovery_client([good, broken])
    original_get_metadata = client.get_metadata.side_effect

    def get_metadata(mx_source_id, worker_id):
        if worker_id == "broken":
            raise RuntimeError("metadata rpc failed")
        return original_get_metadata(mx_source_id, worker_id)

    client.get_metadata.side_effect = get_metadata

    sources = list(
        artifact_transfer_module.iter_artifact_sources(client, identity, shuffle=False)
    )

    assert [source.worker_id for source in sources] == ["good"]


def test_iter_artifact_sources_raises_metadata_error_when_no_usable_source(
    monkeypatch,
):
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    broken = _artifact_topology_source("broken", {})
    client, identity = _artifact_discovery_client([broken])
    client.get_metadata.side_effect = RuntimeError("metadata rpc failed")

    with pytest.raises(RuntimeError, match="metadata rpc failed"):
        list(
            artifact_transfer_module.iter_artifact_sources(
                client, identity, shuffle=False
            )
        )


def test_transfer_retries_release_in_finally_when_early_release_fails(
    tmp_path, monkeypatch
):
    artifact_file = tmp_path / "cache.bin"
    artifact_file.write_bytes(b"01234567")
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=8,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)
    source_bytes_by_path = {
        file.path: artifact_file.read_bytes()
        for file in manifest.files
    }
    chunk_manager = _FakeArtifactChunkManager(source_bytes_by_path)
    target_nixl = _FakeTargetNixlManager(chunk_manager)
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    original_release = artifact_transfer_module.release_artifact_chunk
    release_calls = 0

    def flaky_release(*args, **kwargs):
        nonlocal release_calls
        release_calls += 1
        if release_calls == 1:
            raise RuntimeError("transient release RPC failure")
        return original_release(*args, **kwargs)

    monkeypatch.setattr(
        artifact_transfer_module, "release_artifact_chunk", flaky_release
    )

    try:
        transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=1.0,
            max_inflight_chunks=1,
        )
    finally:
        server.stop(grace=None)

    assert release_calls == 2
    assert chunk_manager.released_chunks == [0]
    assert not chunk_manager.leases


def test_transfer_refreshes_remote_metadata_when_source_grows_new_slot(tmp_path):
    source_file = tmp_path / "source.bin"
    payload = b"aaaabbbbccccddddeeee"
    source_file.write_bytes(payload)
    target_file = tmp_path / "target.bin"
    manifest = build_artifact_manifest(
        tmp_path,
        chunk_size=4,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
    )
    artifact_id = artifact_manifest_id(manifest)

    class _GrowingSourceNixl:
        def __init__(self):
            self._buffers: dict[int, torch.Tensor] = {}
            self.nixl_metadata = b"[]"

        def register_dram_buffer(self, buffer: torch.Tensor):
            addr = buffer.data_ptr()
            self._buffers[addr] = buffer
            self.nixl_metadata = json.dumps(sorted(self._buffers)).encode()
            return addr

        def deregister_memory(self, registered):
            self._buffers.pop(registered, None)
            self.nixl_metadata = json.dumps(sorted(self._buffers)).encode()

    source_nixl = _GrowingSourceNixl()
    chunk_manager = artifact_transfer_module.NixlArtifactChunkManager(
        source_nixl, max_buffers=8
    )
    held_leases: list[str] = []
    batch_releases = 0
    original_release = chunk_manager.release

    def release_then_saturate(lease_id: str):
        nonlocal batch_releases
        result = original_release(lease_id)
        batch_releases += 1
        if batch_releases == 4:
            for index in range(4):
                extra_lease, _, _ = chunk_manager.prepare(
                    manifest, artifact_id, manifest.chunks[index]
                )
                held_leases.append(extra_lease)
        return result

    chunk_manager.release = release_then_saturate

    class _MetadataCheckingTargetNixl:
        def __init__(self):
            self.loaded_metadata: list[bytes] = []
            self.known_addrs: set[int] = set()

        def register_dram_buffer(self, buffer: torch.Tensor):
            return buffer.data_ptr()

        def deregister_memory(self, registered):
            del registered

        def add_remote_agent(self, metadata: bytes) -> str:
            self.loaded_metadata.append(metadata)
            self.known_addrs = set(json.loads(metadata.decode()))
            return "source-agent"

        def receive_dram_into_buffer(
            self,
            *,
            remote_agent_name: str,
            remote_addr: int,
            local_buffer: torch.Tensor,
            size: int,
            remote_device_id: int = 0,
            remote_mem_type: str = "DRAM",
            timeout_seconds: float | None = None,
        ) -> float:
            del remote_agent_name, remote_device_id, remote_mem_type, timeout_seconds
            if remote_addr not in self.known_addrs:
                raise RuntimeError(f"NIXL_ERR_NOT_FOUND: unknown addr {remote_addr}")
            local_buffer[:size].copy_(source_nixl._buffers[remote_addr][:size])
            return 0.0

    target_nixl = _MetadataCheckingTargetNixl()
    servicer = WorkerServiceServicer(
        tensor_protos=[],
        mx_source_id="source-123",
        artifact_manifests={artifact_id: manifest},
        artifact_chunk_manager=chunk_manager,
        metadata_endpoint="127.0.0.1:5555",
        agent_name="source-agent",
        worker_rank=0,
    )
    server, port = _start_server(servicer)

    try:
        transfer_artifact_from_worker(
            f"127.0.0.1:{port}",
            mx_source_id="source-123",
            artifact_id=artifact_id,
            nixl_manager=target_nixl,
            timeout=1.0,
            max_inflight_chunks=4,
            target_file_paths=[target_file],
        )
    finally:
        for lease_id in held_leases:
            original_release(lease_id)
        chunk_manager.close()
        server.stop(grace=None)

    assert target_file.read_bytes() == payload
    assert len(target_nixl.loaded_metadata) == 2


def _make_tar(tar_path, members):
    with tarfile.open(tar_path, "w") as archive:
        for name, mode, data in members:
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.mtime = 1_700_000_000
            if data is None:
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def test_tar_extract_keeps_private_directory_restrictive(tmp_path):
    tar_path = tmp_path / "a.tar"
    _make_tar(tar_path, [("secret", 0o700, None), ("secret/key.bin", 0o644, b"k")])
    out = tmp_path / "out"
    out.mkdir()
    old = os.umask(0o022)
    try:
        artifact_transfer_module._extract_tar_members(tar_path, out)
    finally:
        os.umask(old)
    assert stat.S_IMODE((out / "secret").stat().st_mode) == 0o700
    assert (out / "secret" / "key.bin").read_bytes() == b"k"


def test_tar_extract_honors_restrictive_umask(tmp_path):
    tar_path = tmp_path / "a.tar"
    _make_tar(tar_path, [("f.bin", 0o644, b"x")])
    out = tmp_path / "out"
    out.mkdir()
    old = os.umask(0o077)
    try:
        artifact_transfer_module._extract_tar_members(tar_path, out)
    finally:
        os.umask(old)
    assert stat.S_IMODE((out / "f.bin").stat().st_mode) == 0o600


def test_tar_extract_uses_short_temp_prefix_for_long_names(tmp_path):
    tar_path = tmp_path / "a.tar"
    name = "n" * 255
    _make_tar(tar_path, [(name, 0o644, b"x")])
    out = tmp_path / "out"
    out.mkdir()
    artifact_transfer_module._extract_tar_members(tar_path, out)
    assert (out / name).read_bytes() == b"x"


def test_tar_extract_rejects_symlinked_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "d").symlink_to(outside, target_is_directory=True)
    tar_path = tmp_path / "a.tar"
    _make_tar(tar_path, [("d/f.bin", 0o644, b"x")])
    with pytest.raises(ValueError, match="symlink"):
        artifact_transfer_module._extract_tar_members(tar_path, out)
    assert list(outside.iterdir()) == []
