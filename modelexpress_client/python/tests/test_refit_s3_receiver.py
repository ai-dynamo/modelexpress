# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import safetensors.numpy
import safetensors.torch
import s3transfer.manager
import torch
import zstandard
from safetensors.torch import load_file, save_file

from modelexpress import p2p_pb2
from modelexpress_rl import (
    ModelExpressGeneratorClient,
    ObjectStorageGeneratorConfig,
    ObjectStorageSource,
    ObjectStorageType,
    WeightPayloadFormat,
    WeightSource,
    WeightVersion,
    WeightVersionRef,
    WeightVersionState,
    refit_pb2,
)
from modelexpress_rl.control import _weight_version
from modelexpress_rl.inference import checkpoint_store as checkpoint_store_module
from modelexpress_rl.inference import receiver as receiver_module
from modelexpress_rl.inference.methods import (
    CanonicalDeltaUpdateMethod,
    RuntimeTensorNixlUpdateMethod,
)
import modelexpress_rl.inference.methods.canonical_delta as canonical_delta_module
from modelexpress_rl.inference.receiver import PreparedCheckpoint
from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    EngineInstaller,
    GeneratorPeerUpdateSource,
    ObjectStorageUpdateSource,
    PreparedCheckpointArtifact,
    PreparedRuntimeTensors,
    SourceResolver,
)
from modelexpress_rl.inference.runtime import EngineRuntime, GeneratorRuntime
from modelexpress_rl.inference.session import WeightUpdateSession
from modelexpress_rl.inference.source import ObjectStorageSourceResolver
from modelexpress_rl.s3 import ImmutableS3Conflict, S3Client, _TransferManagerDownloader
from modelexpress_rl.utils import checksum_factory, compress_delta, compute_delta

from modelexpress_rl.inference.engines.sglang.installer import _SglangInstaller
from tests.test_refit_sglang_adapter import _install_sglang_modules
from tests.test_refit_sglang_adapter import _runner as _sglang_runner
from tests.test_refit_trainer_s3 import _MemoryS3 as _TrainerStorage
from tests.test_refit_trainer_s3 import _trainer, _write_safetensors, refit_server


def _checksum(value):
    checksum = checksum_factory("adler32")
    checksum.update(value)
    return checksum.hexdigest()


class _MemoryS3:
    def __init__(self, objects):
        self.objects = objects
        self.calls = []
        self.fail_key_once = None

    def get(self, uri):
        self.calls.append(uri)
        if uri == self.fail_key_once:
            self.fail_key_once = None
            raise OSError("injected shard download failure")
        return self.objects[uri]

    def size(self, uri):
        return len(self.objects[uri])

    def close(self):
        pass


class _TransferFuture:
    def result(self):
        pass


class _TransferManager:
    def __init__(self, client, config):
        self.client = client
        self.config = config

    def download(self, bucket, key, target):
        response = self.client.get_object(Bucket=bucket, Key=key)
        body = response["Body"]
        try:
            target.write(body.read())
        finally:
            body.close()
        return _TransferFuture()

    def shutdown(self):
        pass


class _Body:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def close(self):
        pass


class _S3Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class _S3Backend:
    def __init__(
        self,
        data=b"",
        *,
        put_error=None,
        complete_error=None,
        barrier=None,
    ):
        self.data = data
        self.put_error = put_error
        self.complete_error = complete_error
        self.barrier = barrier
        self.parts = {}
        self.put_request = None
        self.get_request = None
        self.get_requests = []
        self.head_request = None
        self.completed = None
        self.aborted = False

    def put_object(self, **request):
        self.put_request = request
        if self.put_error is not None:
            raise self.put_error

    def get_object(self, **request):
        self.get_request = request
        self.get_requests.append(request)
        return {"Body": _Body(self.data)}

    def head_object(self, **request):
        self.head_request = request
        return {"ContentLength": len(self.data)}

    def create_multipart_upload(self, **request):
        assert request == {"Bucket": "weights", "Key": "delta"}
        return {"UploadId": "upload-1"}

    def upload_part(self, **request):
        if self.barrier is not None and request["PartNumber"] <= 2:
            self.barrier.wait(timeout=2)
        self.parts[request["PartNumber"]] = request["Body"]
        return {"ETag": f"etag-{request['PartNumber']}"}

    def complete_multipart_upload(self, **request):
        if self.complete_error is not None:
            raise self.complete_error
        self.completed = request

    def abort_multipart_upload(self, **_request):
        self.aborted = True

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _transfer_manager(monkeypatch):
    monkeypatch.setattr(s3transfer.manager, "TransferManager", _TransferManager)


class _Adapter:
    def __init__(self, **kwargs):
        self.installed = []
        self._method = CanonicalDeltaUpdateMethod(**kwargs)
        self._active = None

    @property
    def _checkpoint(self):
        return self._method._checkpoint

    def stage_weight(self, inputs) -> PreparedCheckpoint:
        version = WeightVersion(
            trainer_mesh_generation=0,
            version_id=inputs.version_id,
            model_name="test/model",
            payload_format=inputs.payload_format,
            base_version_id=inputs.base_version_id,
            object_storage=inputs.object_storage,
            layout_signature=inputs.layout_signature,
            state=WeightVersionState.READY,
            created_at_unix_ms=0,
        )
        self._active = self._method.prepare(
            version=version,
            source=ObjectStorageUpdateSource(
                storage=inputs.object_storage,
                payload_format=inputs.payload_format,
            ),
        )
        return self._active.checkpoint

    def stage_chain(self, inputs) -> PreparedCheckpoint:
        chain = []
        for item in inputs:
            version = WeightVersion(
                trainer_mesh_generation=0,
                version_id=item.version_id,
                model_name="test/model",
                payload_format=item.payload_format,
                base_version_id=item.base_version_id,
                object_storage=item.object_storage,
                layout_signature=item.layout_signature,
                state=WeightVersionState.READY,
                created_at_unix_ms=0,
            )
            chain.append(
                (
                    version,
                    ObjectStorageUpdateSource(
                        storage=item.object_storage,
                        payload_format=item.payload_format,
                    ),
                )
            )
        self._active = self._method.prepare_chain(tuple(chain))
        return self._active.checkpoint

    def apply_weight(self, staged):
        assert self._active is not None and self._active.checkpoint is staged
        with self._method.installation_context(self._active):
            self.installed.append(staged.path)
        return {"perf/mx_receive_install_time": 0.0}

    def release_staged_weight(self, staged):
        assert self._active is not None and self._active.checkpoint is staged
        self._method.release(self._active)
        self._active = None

    def close(self):
        self._method.close()


def test_s3_read_parses_uri():
    data = b"canonical-root"
    backend = _S3Backend(data)
    s3 = object.__new__(S3Client)
    s3._client = backend
    s3._downloader = _TransferManagerDownloader(backend)
    assert s3.get("s3://weights/root.json") == data
    assert backend.get_request == {
        "Bucket": "weights",
        "Key": "root.json",
    }


def test_s3_size_reads_object_content_length():
    backend = _S3Backend(b"canonical-root")
    s3 = object.__new__(S3Client)
    s3._client = backend

    assert s3.size("s3://weights/root.json") == len(b"canonical-root")
    assert backend.head_request == {
        "Bucket": "weights",
        "Key": "root.json",
    }


@pytest.mark.parametrize(
    "uri",
    [
        "s3://weights//root.json",
        "s3://weights/root.json?query",
        "s3://weights/root.json#fragment",
    ],
)
def test_s3_rejects_noncanonical_uri(uri):
    s3 = object.__new__(S3Client)
    with pytest.raises(ValueError, match="invalid S3 URI"):
        s3.get(uri)


def test_s3_write_accepts_only_an_identical_immutable_retry():
    backend = _S3Backend(b"same", put_error=_S3Error("PreconditionFailed"))
    s3 = object.__new__(S3Client)
    s3._client = backend
    s3._multipart_threshold_bytes = 100
    s3._downloader = _TransferManagerDownloader(backend)
    s3.put(uri="s3://weights/root.json", data=b"same")
    with pytest.raises(ImmutableS3Conflict):
        s3.put(uri="s3://weights/root.json", data=b"different")
    assert backend.put_request["IfNoneMatch"] == "*"


def test_s3_client_uses_transfer_connection_and_retry_settings(monkeypatch):
    import boto3

    captured = {}
    backend = _S3Backend()

    def client(_service, **kwargs):
        captured.update(kwargs)
        return backend

    monkeypatch.setenv("MX_S3_UPLOAD_WORKERS", "2")
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "3")
    monkeypatch.setenv("MX_REFIT_DOWNLOAD_WORKERS", "11")
    monkeypatch.setenv("MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES", "4096")
    monkeypatch.setenv("MX_S3_DOWNLOAD_RANGE_BYTES", "1024")
    monkeypatch.setenv("MX_S3_DOWNLOAD_IO_CHUNK_BYTES", "512")
    monkeypatch.setenv("MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS", "7")
    monkeypatch.setenv("MX_S3_MAX_POOL_CONNECTIONS", "17")
    monkeypatch.setenv("MX_S3_MAX_ATTEMPTS", "6")
    monkeypatch.setenv("MX_S3_TCP_KEEPALIVE", "false")
    monkeypatch.setattr(boto3, "client", client)

    s3 = S3Client()
    try:
        config = captured["config"]
        assert config.max_pool_connections == 17
        assert config.retries == {"total_max_attempts": 6, "mode": "standard"}
        assert config.tcp_keepalive is False
        assert s3._upload_pool._max_workers == 2
        transfer = s3._downloader._manager.config
        assert transfer.multipart_threshold == 4096
        assert transfer.multipart_chunksize == 1024
        assert transfer.max_request_concurrency == 11
        assert transfer.io_chunksize == 512
        assert transfer.max_io_queue_size == 7
        assert transfer.max_in_memory_download_chunks == 7
        assert transfer.num_download_attempts == 6
    finally:
        s3.close()


@pytest.mark.parametrize("full_checkpoint", [True, False], ids=["full", "delta"])
@pytest.mark.parametrize(
    ("workers", "expected_workers"), [(1, 1), (8, 3)],
    ids=["configured", "capped-by-shard-count"],
)
def test_receiver_uses_configured_download_workers_capped_by_shard_count(
    monkeypatch, tmp_path, full_checkpoint, workers, expected_workers
):
    monkeypatch.setenv("MX_REFIT_DOWNLOAD_WORKERS", str(workers))
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "2")
    weight_map = {f"weight_{i}": f"shard-{i}.safetensors" for i in range(3)}
    storage = _MemoryS3(
        {
            f"s3://weights/{shard}": safetensors.torch.save({name: torch.ones(1)})
            for name, shard in weight_map.items()
        }
    )
    pools = []
    threadpool_map = receiver_module.threadpool_map

    def track_pool(*args, **kwargs):
        pools.append(kwargs["max_workers"])
        return threadpool_map(*args, **kwargs)

    monkeypatch.setattr(receiver_module, "threadpool_map", track_pool)
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "seed",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=storage,
    )
    checkpoint.store.initialize()

    if full_checkpoint:
        receiver_module._download_full_checkpoint(
            reader=storage,
            store=checkpoint.store,
            target=tmp_path,
            index_metadata={},
            weight_map=weight_map,
            root_uri="s3://weights/model.safetensors.index.json",
            protected_versions=set(),
        )
    else:
        checkpoint._download_deltas(
            weight_map, "s3://weights/model.safetensors.index.json"
        )
    assert pools == [expected_workers] * (2 if full_checkpoint else 1)
    assert sorted(storage.calls) == sorted(storage.objects)


def test_s3_multipart_uploads_parts_concurrently_and_completes_immutably(
    monkeypatch,
):
    import boto3

    part_bytes = 5 * 1024**2
    barrier = threading.Barrier(2)
    backend = _S3Backend(barrier=barrier)
    monkeypatch.setenv("MX_S3_MULTIPART_THRESHOLD_BYTES", "1")
    monkeypatch.setenv("MX_S3_UPLOAD_PART_BYTES", str(part_bytes))
    monkeypatch.setenv("MX_S3_UPLOAD_WORKERS", "2")
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: backend)
    data = b"a" * part_bytes + b"b" * part_bytes + b"c"

    s3 = S3Client()
    try:
        s3.put(uri="s3://weights/delta", data=data)
    finally:
        s3.close()

    assert backend.parts == {
        1: data[:part_bytes],
        2: data[part_bytes : 2 * part_bytes],
        3: b"c",
    }
    assert backend.completed["IfNoneMatch"] == "*"
    assert backend.completed["MultipartUpload"] == {
        "Parts": [
            {"ETag": "etag-1", "PartNumber": 1},
            {"ETag": "etag-2", "PartNumber": 2},
            {"ETag": "etag-3", "PartNumber": 3},
        ]
    }
    assert backend.aborted is False


def test_s3_multipart_aborts_and_propagates_conditional_conflict(monkeypatch):
    import boto3

    error = _S3Error("ConditionalRequestConflict")
    backend = _S3Backend(complete_error=error)
    monkeypatch.setenv("MX_S3_MULTIPART_THRESHOLD_BYTES", "1")
    monkeypatch.setenv("MX_S3_UPLOAD_PART_BYTES", str(5 * 1024**2))
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: backend)

    s3 = S3Client()
    try:
        with pytest.raises(_S3Error) as raised:
            s3.put(uri="s3://weights/delta", data=b"x" * (5 * 1024**2))
    finally:
        s3.close()

    assert raised.value is error
    assert backend.aborted is True


def test_s3_multipart_precondition_failure_accepts_identical_retry(monkeypatch):
    import boto3

    data = b"x" * (5 * 1024**2)
    backend = _S3Backend(
        data,
        complete_error=_S3Error("PreconditionFailed"),
    )
    monkeypatch.setenv("MX_S3_MULTIPART_THRESHOLD_BYTES", "1")
    monkeypatch.setenv("MX_S3_UPLOAD_PART_BYTES", str(5 * 1024**2))
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: backend)

    s3 = S3Client()
    try:
        s3.put(uri="s3://weights/delta", data=data)
    finally:
        s3.close()

    assert backend.aborted is True


def _artifact(
    base,
    target,
    *,
    checksum=None,
    version="target-a",
    version_label=1,
    base_version="base-a",
):
    delta, _ = compute_delta(target, base)
    assert delta is not None
    shard = safetensors.numpy.save(
        {"weight": compress_delta(delta)},
        metadata={"weight": checksum or _checksum(target)},
    )
    root = json.dumps(
        {
            "metadata": {
                "version": version,
                "base_version": base_version,
                "delta_encoding": "xor",
                "compression_format": "zstd",
                "checksum_format": "adler32",
            },
            "weight_map": {"weight": "model-00000-of-00001.safetensors"},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    prefix = f"s3://weights/test/v{version_label}"
    return {
        f"{prefix}/model.safetensors.index.json": root,
        f"{prefix}/model-00000-of-00001.safetensors": shard,
    }


def _inputs(
    _root,
    *,
    base_version="base-a",
    version="target-a",
    version_label=1,
    uri=None,
) -> SimpleNamespace:
    if uri is None:
        uri = f"s3://weights/test/v{version_label}/model.safetensors.index.json"
    return SimpleNamespace(
        version_id=version,
        base_version_id=base_version,
        layout_signature="",
        payload_format=WeightPayloadFormat.XOR_DELTA,
        sources=(),
        object_storage=ObjectStorageSource(
            storage_type=ObjectStorageType.S3,
            uri=uri,
        ),
    )


def _save_full_tensors(tensors):
    checksums = {
        name: _checksum(
            tensor.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
        )
        for name, tensor in tensors.items()
    }
    return safetensors.torch.save(tensors, metadata=checksums)


def _full_artifact(tensor, *, version_label=2):
    shard_name = "model-00001-of-00001.safetensors"
    shard = _save_full_tensors({"weight": tensor})
    root = json.dumps(
        {
            "metadata": {
                "total_size": tensor.numel() * tensor.element_size(),
                "checksum_format": "adler32",
            },
            "weight_map": {"weight": shard_name},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    prefix = f"s3://weights/test/v{version_label}"
    return {
        f"{prefix}/model.safetensors.index.json": root,
        f"{prefix}/{shard_name}": shard,
    }


def _full_inputs(*, version="full-a", version_label=2):
    inputs = _inputs(None, version=version, version_label=version_label)
    inputs.base_version_id = None
    inputs.payload_format = WeightPayloadFormat.FULL_HF_CHECKPOINT
    return inputs


@pytest.mark.parametrize("reported_size_gb", [None, 600])
def test_bootstrap_s3_checkpoint_downloads_and_reuses_full_root(
    monkeypatch, tmp_path, reported_size_gb
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    storage = _MemoryS3(objects)
    if reported_size_gb is not None:
        monkeypatch.setattr(storage, "size", lambda _uri: reported_size_gb * 10**9)
        monkeypatch.setattr(
            checkpoint_store_module.shutil,
            "disk_usage",
            lambda _path: SimpleNamespace(free=3_000_000_000_000),
        )
    version = receiver_module._ObjectStorageVersion(
        version_id="full-a",
        base_version_id=None,
        payload_format=WeightPayloadFormat.FULL_HF_CHECKPOINT,
        uri="s3://weights/test/v2/model.safetensors.index.json",
    )

    path = receiver_module.bootstrap_object_storage_checkpoint(
        model_name="test/model",
        version=version,
        refit_checkpoint_dir=tmp_path / "cache",
        reader=storage,
    )

    assert torch.equal(
        load_file(path / "model-00001-of-00001.safetensors")["weight"],
        torch.tensor([7.0, 8.0]),
    )
    first_calls = list(storage.calls)
    assert first_calls == [
        "s3://weights/test/v2/model.safetensors.index.json",
        "s3://weights/test/v2/model-00001-of-00001.safetensors",
    ]

    assert receiver_module.bootstrap_object_storage_checkpoint(
        model_name="test/model",
        version=version,
        refit_checkpoint_dir=tmp_path / "cache",
        reader=storage,
    ) == path
    assert storage.calls == first_calls


def test_implicit_cached_seed_restores_without_copying(monkeypatch, tmp_path):
    weights = torch.tensor([1.0, 2.0])
    storage = _MemoryS3(_full_artifact(weights, version_label=20))
    seed = receiver_module.bootstrap_object_storage_checkpoint(
        model_name="test/model",
        version=receiver_module._ObjectStorageVersion(
            version_id="seed/v0",
            base_version_id=None,
            payload_format=WeightPayloadFormat.FULL_HF_CHECKPOINT,
            uri="s3://weights/test/v20/model.safetensors.index.json",
        ),
        refit_checkpoint_dir=tmp_path / "cache",
        reader=storage,
    )
    storage.calls.clear()
    copy_file = Mock(side_effect=AssertionError("cached seed must not be copied"))
    copy_tree = Mock(side_effect=AssertionError("cached seed must not be copied"))
    monkeypatch.setattr(receiver_module.shutil, "copy2", copy_file)
    monkeypatch.setattr(receiver_module.shutil, "copytree", copy_tree)
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="seed/v0",
            seed_checkpoint_path=None,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=storage,
    )

    checkpoint.initialize()

    assert checkpoint.local_checkpoint == seed
    assert checkpoint.store.state().version == "seed/v0"
    assert torch.equal(
        load_file(seed / "model-00001-of-00001.safetensors")["weight"], weights
    )
    assert storage.calls == []
    copy_file.assert_not_called()
    copy_tree.assert_not_called()


@pytest.mark.parametrize("explicit_cached_seed", [False, True])
@pytest.mark.parametrize("stream_full_checkpoints", [False, True])
@pytest.mark.parametrize("checksums", [False, True])
def test_p2p_startup_s3_bootstrap_retries_without_activating(
    monkeypatch, tmp_path, explicit_cached_seed, stream_full_checkpoints, checksums
):
    weights = torch.tensor([7.0, 8.0])
    objects = _full_artifact(weights)
    if not checksums:
        uri = "s3://weights/test/v2/model.safetensors.index.json"
        index = json.loads(objects[uri])
        del index["metadata"]["checksum_format"]
        objects[uri] = json.dumps(index).encode()
    storage = _MemoryS3(objects)
    monkeypatch.setattr(canonical_delta_module, "S3Client", lambda **_kwargs: storage)
    store = checkpoint_store_module.LocalCheckpointStore(
        root=tmp_path / "cache", model_name="test/model"
    )
    adapter = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=(
                store.full_path("base-a") if explicit_cached_seed else None
            ),
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        stream_full_checkpoints=stream_full_checkpoints,
    )
    try:
        with pytest.raises(RuntimeError, match="requires a full replay root"):
            adapter.stage_weight(_inputs(None))
        adapter._method.preparation_failed()
        assert storage.calls == []
        storage.fail_key_once = "s3://weights/test/v2/model-00001-of-00001.safetensors"
        with pytest.raises(RuntimeError, match="full HF checkpoint download failed"):
            adapter.stage_weight(_full_inputs())
        adapter._method.preparation_failed()
        assert adapter._method.requires_full_root
        assert not store.active_path.exists()
        staged = adapter.stage_weight(_full_inputs())
        assert staged.streaming is None
        assert torch.equal(
            load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
            weights,
        )
        assert not store.active_path.exists()
        assert not adapter._method.requires_full_root
        adapter.apply_weight(staged)
        assert store.active_version() == "full-a"
        adapter.release_staged_weight(staged)
    finally:
        adapter.close()


def test_p2p_startup_does_not_trust_corrupt_recorded_seed(monkeypatch, tmp_path):
    storage = _MemoryS3({})
    monkeypatch.setattr(canonical_delta_module, "S3Client", lambda **_kwargs: storage)
    store = checkpoint_store_module.LocalCheckpointStore(
        root=tmp_path / "cache", model_name="test/model"
    )
    seed = store.full_path("base-a")
    seed.mkdir(parents=True)
    save_file({"weight": torch.tensor([1.0, 2.0])}, seed / "model.safetensors")
    store.record_artifact(seed)
    (seed / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cached checkpoint artifact changed"):
        CanonicalDeltaUpdateMethod(
            model_name="test/model",
            config=ObjectStorageGeneratorConfig(
                storage_type=ObjectStorageType.S3,
                initial_base_version_id="base-a",
                seed_checkpoint_path=None,
                refit_checkpoint_dir=tmp_path / "cache",
            ),
        )
    assert storage.calls == []


@pytest.mark.parametrize(
    "cached_root, error, message",
    [
        ("missing", FileNotFoundError, "cached seed checkpoint.*seed/v0.*not found"),
        ("unrecorded", ValueError, "cached checkpoint artifact changed"),
        ("corrupt", ValueError, "cached checkpoint artifact changed"),
    ],
)
def test_implicit_cached_seed_requires_valid_root(
    monkeypatch, tmp_path, cached_root, error, message
):
    storage = _MemoryS3({})
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="seed/v0",
            seed_checkpoint_path=None,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=storage,
    )
    seed = checkpoint.local_checkpoint
    if cached_root != "missing":
        seed.mkdir(parents=True)
        save_file({"weight": torch.tensor([1.0, 2.0])}, seed / "model.safetensors")
        if cached_root == "corrupt":
            checkpoint.store.record_artifact(seed)
            (seed / "model.safetensors").write_bytes(b"corrupt")
    reset = Mock(side_effect=AssertionError("cached seed must not be copied"))
    monkeypatch.setattr(checkpoint, "reset_initial_checkpoint", reset)

    with pytest.raises(error, match=message):
        checkpoint.initialize()

    assert storage.calls == []
    reset.assert_not_called()


@pytest.mark.parametrize("implicit_seed", [False, True])
@pytest.mark.parametrize("aliased_manifest_ids", [False, True])
def test_cold_start_ranks_do_not_rewind_prepared_target(
    monkeypatch, tmp_path, aliased_manifest_ids, implicit_seed
):
    base = torch.tensor([1.0, 2.0])
    target = torch.tensor([3.0, 4.0])
    objects = _full_artifact(base, version_label=20)
    objects.update(
        _artifact(
            base.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="snapshot-21" if aliased_manifest_ids else "v21",
            version_label=21,
            base_version="snapshot-20" if aliased_manifest_ids else "v20",
        )
    )
    storage = _MemoryS3(objects)
    monkeypatch.setattr(canonical_delta_module, "S3Client", lambda **_kwargs: storage)
    root = receiver_module._ObjectStorageVersion(
        version_id="v20",
        base_version_id=None,
        payload_format=WeightPayloadFormat.FULL_HF_CHECKPOINT,
        uri="s3://weights/test/v20/model.safetensors.index.json",
    )
    cache = tmp_path / "cache"
    seed = receiver_module.bootstrap_object_storage_checkpoint(
        model_name="test/model",
        version=root,
        refit_checkpoint_dir=cache,
        reader=storage,
    )
    adapter = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="v20",
            seed_checkpoint_path=None if implicit_seed else seed,
            refit_checkpoint_dir=cache,
        ),
    )
    staged = adapter.stage_chain(
        (
            _full_inputs(version="v20", version_label=20),
            _inputs(
                None,
                base_version="v20",
                version="v21",
                version_label=21,
            ),
        )
    )
    state_before = adapter._checkpoint.store.state_path.read_bytes()
    assert not adapter._checkpoint.store.active_path.exists()

    assert receiver_module.bootstrap_object_storage_checkpoint(
        model_name="test/model",
        version=root,
        refit_checkpoint_dir=cache,
        reader=storage,
    ) == seed
    assert adapter._checkpoint.store.state_path.read_bytes() == state_before
    assert not adapter._checkpoint.store.active_path.exists()

    calls_before_follower = list(storage.calls)
    follower = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="v20",
            seed_checkpoint_path=None if implicit_seed else seed,
            refit_checkpoint_dir=cache,
        ),
    )
    assert follower._checkpoint.local_checkpoint == staged.path
    assert follower._checkpoint.store.state_path.read_bytes() == state_before
    follower_staged = follower.stage_chain(
        (
            _full_inputs(version="v20", version_label=20),
            _inputs(
                None,
                base_version="v20",
                version="v21",
                version_label=21,
            ),
        )
    )
    assert follower_staged.path == staged.path
    assert storage.calls == calls_before_follower

    follower.release_staged_weight(follower_staged)
    follower.close()
    adapter.release_staged_weight(staged)
    adapter.close()

    store = adapter._checkpoint.store
    store.write_state(
        status=checkpoint_store_module.CheckpointState.UPDATING,
        version="v21",
        checkpoint_paths=(),
    )
    recovered = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="v20",
            seed_checkpoint_path=None if implicit_seed else seed,
            refit_checkpoint_dir=cache,
        ),
    )
    assert recovered._checkpoint.store.state().version == "v20"
    recovered_staged = recovered.stage_chain(
        (
            _full_inputs(version="v20", version_label=20),
            _inputs(
                None,
                base_version="v20",
                version="v21",
                version_label=21,
            ),
        )
    )
    assert recovered_staged.path == staged.path
    recovered.release_staged_weight(recovered_staged)
    recovered.close()


def test_full_root_replay_replaces_unverified_launch_seed(monkeypatch, tmp_path):
    catalog_base = torch.tensor([1.0, 2.0])
    target = torch.tensor([3.0, 4.0])
    objects = _full_artifact(catalog_base, version_label=0)
    objects.update(
        _artifact(
            catalog_base.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-a",
            version_label=1,
            base_version="base-a",
        )
    )
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": torch.tensor([9.0, 10.0])},
    )

    staged = adapter.stage_chain(
        (
            _full_inputs(version="base-a", version_label=0),
            _inputs(
                None,
                base_version="base-a",
                version="target-a",
                version_label=1,
            ),
        )
    )

    assert torch.equal(
        load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
        target,
    )
    root = adapter._checkpoint.store.full_path("base-a")
    source = json.loads((root / ".source.json").read_text())["source"]
    assert source == {
        "uri": "s3://weights/test/v0/model.safetensors.index.json"
    }
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize(
    "filename",
    ["/tmp/shard", "../shard", "foo/bar", "foo/bar/", ".", ".."],
)
def test_canonical_s3_rejects_unsafe_delta_shard_filenames(
    monkeypatch, tmp_path, filename
):
    objects = _artifact(
        torch.tensor([1.0, 2.0]).view(torch.uint8).numpy(),
        torch.tensor([3.0, 4.0]).view(torch.uint8).numpy(),
    )
    root_uri = "s3://weights/test/v1/model.safetensors.index.json"
    manifest = json.loads(objects[root_uri])
    manifest["weight_map"] = {"weight": filename}
    objects[root_uri] = json.dumps(manifest).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="The index manifest has invalid"):
        adapter.stage_weight(_inputs(objects[root_uri]))

    assert storage.calls == [root_uri]
    assert not adapter._checkpoint.store.delta_path("target-a").exists()
    adapter.close()


def _build(
    monkeypatch,
    tmp_path,
    objects,
    launch_tensors=None,
    checkpoint_max_size_gb=500,
    background_seed_copy=False,
):
    launch = tmp_path / "launch"
    launch.mkdir(exist_ok=True)
    save_file(
        launch_tensors or {"weight": torch.tensor([1.0, 2.0])},
        launch / "model.safetensors",
    )
    storage = _MemoryS3(objects)
    monkeypatch.setattr(canonical_delta_module, "S3Client", lambda **_kwargs: storage)
    adapter = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=launch,
            refit_checkpoint_dir=tmp_path / "cache",
            refit_checkpoint_max_size_gb=checkpoint_max_size_gb,
        ),
        background_seed_copy=background_seed_copy,
    )
    return adapter, storage


@pytest.mark.parametrize("max_size_gb", [0, -1])
def test_object_storage_generator_config_rejects_nonpositive_cache_quota(
    tmp_path, max_size_gb
):
    with pytest.raises(ValueError, match="must be positive"):
        ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
            refit_checkpoint_max_size_gb=max_size_gb,
        )


def test_canonical_s3_forwards_endpoint_and_region(monkeypatch, tmp_path):
    storage = _MemoryS3({})
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return storage

    monkeypatch.setattr(canonical_delta_module, "S3Client", create)
    monkeypatch.setattr(
        receiver_module._LocalCheckpoint, "initialize", Mock(return_value=True)
    )
    method = CanonicalDeltaUpdateMethod(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "seed",
            refit_checkpoint_dir=tmp_path / "cache",
            endpoint_url="https://s3.example.test",
            region_name="test-region",
        ),
    )
    try:
        assert calls == [{
            "endpoint_url": "https://s3.example.test", "region_name": "test-region",
        }]
    finally:
        method.close()


def test_object_storage_generator_config_converts_cache_quota_to_bytes(
    monkeypatch, tmp_path
):
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        {},
        checkpoint_max_size_gb=2,
    )

    assert adapter._checkpoint.store.max_size_bytes == 2_000_000_000
    adapter.close()


def test_object_storage_generator_config_defaults_cache_quota(tmp_path):
    config = ObjectStorageGeneratorConfig(
        storage_type=ObjectStorageType.S3,
        initial_base_version_id="base-a",
        seed_checkpoint_path=tmp_path / "launch",
        refit_checkpoint_dir=tmp_path / "cache",
    )

    assert config.refit_checkpoint_max_size_gb == 2000


def test_reset_initial_checkpoint_transitions_updating_to_ready(monkeypatch, tmp_path):
    events = []
    write_state = checkpoint_store_module.LocalCheckpointStore.write_state
    symlink_to = receiver_module.Path.symlink_to

    def track_state(self, *, status, version, checkpoint_paths, source=None):
        events.append(status.value)
        write_state(
            self,
            status=status,
            version=version,
            checkpoint_paths=checkpoint_paths,
            source=source,
        )

    def track_link(self, target, *args, **kwargs):
        events.append("LINK")
        return symlink_to(self, target, *args, **kwargs)

    monkeypatch.setattr(
        checkpoint_store_module.LocalCheckpointStore,
        "write_state",
        track_state,
    )
    monkeypatch.setattr(receiver_module.Path, "symlink_to", track_link)
    adapter, _storage = _build(monkeypatch, tmp_path, {})

    assert events == ["UPDATING", "LINK", "READY"]
    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    files = state.pop("files")
    assert files["model.safetensors"][0] > 0
    assert files["model.safetensors"][1] > 0
    assert state == {"status": "READY", "version": "base-a"}
    adapter.close()


def test_initial_checkpoint_links_seed_and_first_delta_copies_it(
    monkeypatch, tmp_path
):
    base = torch.arange(4096, dtype=torch.float32)
    target = base + 1
    objects = _artifact(
        base.view(torch.uint8).numpy(),
        target.view(torch.uint8).numpy(),
    )
    adapter, _storage = _build(
        monkeypatch, tmp_path, objects, launch_tensors={"weight": base}
    )
    store = adapter._checkpoint.store
    seed = tmp_path / "launch" / "model.safetensors"
    linked = store.full_path("base-a") / "model.safetensors"

    assert linked.is_symlink()
    assert linked.resolve() == seed.resolve()
    assert store.cache_size_bytes() < seed.stat().st_size
    assert adapter._method._seed_copy is None

    staged = adapter.stage_weight(_inputs(None))
    materialized = staged.path / "model.safetensors"
    assert not materialized.is_symlink()
    assert torch.equal(load_file(materialized)["weight"], target)
    assert torch.equal(load_file(seed)["weight"], base)
    adapter.release_staged_weight(staged)
    adapter.close()


def _seed_and_first_delta():
    base = torch.arange(4096, dtype=torch.float32)
    target = base + 1
    objects = _artifact(
        base.view(torch.uint8).numpy(),
        target.view(torch.uint8).numpy(),
    )
    return base, target, objects


def test_first_delta_renames_the_background_seed_copy(monkeypatch, tmp_path):
    base, target, objects = _seed_and_first_delta()
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": base},
        background_seed_copy=True,
    )
    adapter._method._seed_copy.join()
    store = adapter._checkpoint.store
    seed = tmp_path / "launch" / "model.safetensors"
    working_copy = store.materialized_path("base-a") / "model.safetensors"
    assert not working_copy.is_symlink()
    assert working_copy.read_bytes() == seed.read_bytes()

    with patch.object(
        receiver_module.shutil,
        "copytree",
        side_effect=AssertionError("full checkpoint copied"),
    ):
        staged = adapter.stage_weight(_inputs(None))

    assert staged.path == store.materialized_path("target-a")
    assert not store.materialized_path("base-a").exists()
    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], target)
    assert torch.equal(load_file(seed)["weight"], base)
    assert staged.metrics["perf/mx_receive_prepare_lock_wait"] >= 0
    adapter.release_staged_weight(staged)
    adapter.close()


def test_first_delta_waits_for_background_seed_copy(monkeypatch, tmp_path):
    copy_file = checkpoint_store_module._copy_checkpoint_file
    started, release = threading.Event(), threading.Event()
    copies = []

    def gated_copy(source, destination, *, cancelled=None):
        copies.append(Path(destination).parent)
        started.set()
        assert release.wait(10)
        return copy_file(source, destination, cancelled=cancelled)

    monkeypatch.setattr(checkpoint_store_module, "_copy_checkpoint_file", gated_copy)
    base, target, objects = _seed_and_first_delta()
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": base},
        background_seed_copy=True,
    )
    assert started.wait(10)
    timer = threading.Timer(0.2, release.set)
    timer.start()

    staged = adapter.stage_weight(_inputs(None))

    timer.join()
    store = adapter._checkpoint.store
    assert copies == [store.materialized_path("base-a")]
    assert staged.metrics["perf/mx_receive_prepare_lock_wait"] >= 0.1
    assert not store.materialized_path("base-a").exists()
    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], target)
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize("stop", ["full_checkpoint", "close"])
def test_full_checkpoint_or_close_cancels_background_seed_copy(
    monkeypatch, tmp_path, stop
):
    started = threading.Event()
    cancelled_in_time = []

    def wait_for_cancel(source, destination, *, cancelled=None):
        started.set()
        # The copy thread only logs errors, so the main thread checks this.
        cancelled_in_time.append(cancelled.wait(5))
        raise checkpoint_store_module.CheckpointCopyCancelled("cancelled")

    monkeypatch.setattr(
        checkpoint_store_module, "_copy_checkpoint_file", wait_for_cancel
    )
    full_tensor = torch.tensor([7.0, 8.0])
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        _full_artifact(full_tensor),
        background_seed_copy=True,
    )
    store = adapter._checkpoint.store
    assert started.wait(5)

    if stop == "close":
        adapter.close()
    else:
        full = adapter.stage_weight(_full_inputs())
        assert torch.equal(
            load_file(full.path / "model-00001-of-00001.safetensors")["weight"],
            full_tensor,
        )
        adapter.release_staged_weight(full)
        adapter.close()

    assert cancelled_in_time == [True]
    assert adapter._method._seed_copy is None
    # A cancelled copy is never recorded, and the full checkpoint drops it.
    working_copy = store.materialized_path("base-a")
    assert working_copy.exists() is (stop == "close")
    assert not store.has_artifact_record(working_copy)


@pytest.mark.parametrize("wait", ["installation lock", "store lock", "recording"])
def test_close_does_not_wait_for_a_lock_held_by_another_rank(
    monkeypatch, tmp_path, wait
):
    # Another rank holds the store locks while it installs, so the seed copy waits.
    waiting = threading.Event()
    flock = checkpoint_store_module.fcntl.flock

    def note_a_busy_lock(handle, operation):
        try:
            return flock(handle, operation)
        except BlockingIOError:
            waiting.set()
            raise

    monkeypatch.setattr(checkpoint_store_module.fcntl, "flock", note_a_busy_lock)
    reached, resume = threading.Event(), threading.Event()
    if wait == "recording":
        owner, name = checkpoint_store_module, "_copy_checkpoint_file"
    else:
        owner, name = receiver_module._LocalCheckpoint, "prepare_seed_working_copy"
    original = getattr(owner, name)

    def pause(*args, **kwargs):
        reached.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, pause)
    base, _target, objects = _seed_and_first_delta()
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": base},
        background_seed_copy=True,
    )
    store = adapter._checkpoint.store
    hold = store.installation_locked if wait == "installation lock" else store.locked
    assert reached.wait(5)

    with hold(shared=True):
        resume.set()
        assert waiting.wait(5)
        closing = threading.Thread(target=adapter.close)
        closing.start()
        closing.join(5)
        assert not closing.is_alive()

    assert adapter._method._seed_copy is None
    assert not store.has_artifact_record(store.materialized_path("base-a"))


def test_first_delta_replaces_a_partial_working_copy(monkeypatch, tmp_path):
    copy_file = checkpoint_store_module._copy_checkpoint_file

    def cancel_partial_copy(source, destination, *, cancelled=None):
        if cancelled is None:
            return copy_file(source, destination)
        Path(destination).write_bytes(b"partial")
        raise checkpoint_store_module.CheckpointCopyCancelled("cancelled")

    monkeypatch.setattr(
        checkpoint_store_module, "_copy_checkpoint_file", cancel_partial_copy
    )
    base, target, objects = _seed_and_first_delta()
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": base},
        background_seed_copy=True,
    )
    adapter._method._seed_copy.join()
    partial = adapter._checkpoint.store.materialized_path("base-a")
    assert (partial / "model.safetensors").read_bytes() == b"partial"

    staged = adapter.stage_weight(_inputs(None))

    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], target)
    adapter.release_staged_weight(staged)
    adapter.close()


def test_full_root_replay_drops_the_seed_working_copy_it_replaces(
    monkeypatch, tmp_path, caplog
):
    base, target, objects = _seed_and_first_delta()
    objects.update(_full_artifact(base, version_label=0))
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": base},
        background_seed_copy=True,
    )
    adapter._method._seed_copy.join()
    store = adapter._checkpoint.store
    seed_copy = store.materialized_path("base-a")
    assert store.artifact_source(seed_copy) is None
    # Room for the downloaded root and its working copy, but not a third copy.
    store.max_size_bytes = int(2.5 * store.path_size_bytes(seed_copy))

    caplog.set_level("WARNING", logger=receiver_module.__name__)
    with patch.object(
        receiver_module.shutil,
        "copytree",
        side_effect=AssertionError("full checkpoint copied"),
    ):
        staged = adapter.stage_chain(
            [_full_inputs(version="base-a", version_label=0), _inputs(None)]
        )

    assert "No room for a working copy" not in caplog.text
    assert torch.equal(
        load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
        target,
    )
    adapter.release_staged_weight(staged)
    adapter.close()


def test_cached_full_root_replay_drops_the_seed_working_copy(monkeypatch, tmp_path):
    shard = "model-00001-of-00001.safetensors"
    seed_tensors = {"weight": torch.zeros(4096)}
    full_tensor = torch.arange(4096, dtype=torch.float32)
    next_tensor = full_tensor + 1
    objects = _full_artifact(full_tensor)
    adapter, _storage = _build(
        monkeypatch, tmp_path, objects, launch_tensors=seed_tensors
    )
    full = adapter.stage_weight(_full_inputs())
    adapter.apply_weight(full)
    adapter.release_staged_weight(full)
    # The delta takes the full checkpoint's working copy.
    delta = _stage_delta_after_full(adapter, objects, full_tensor, next_tensor)
    adapter.apply_weight(delta)
    adapter.release_staged_weight(delta)
    adapter.close()

    # A restart reseeds the cache head and copies it; the full stays cached.
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors=seed_tensors,
        background_seed_copy=True,
    )
    adapter._method._seed_copy.join()
    store = adapter._checkpoint.store
    seed_copy = store.materialized_path("base-a")
    assert store.has_artifact_record(seed_copy)
    # Room to copy the cached full checkpoint, but not beside the seed's copy.
    store.max_size_bytes = (
        store.cache_size_bytes()
        + store.path_size_bytes(store.full_path("full-a"))
        - store.path_size_bytes(seed_copy) // 2
    )

    staged = adapter.stage_chain(
        [
            _full_inputs(),
            _inputs(
                None,
                base_version="full-a",
                version="delta-after-full",
                version_label=3,
            ),
        ]
    )

    assert not seed_copy.exists()
    assert torch.equal(load_file(staged.path / shard)["weight"], next_tensor)
    adapter.release_staged_weight(staged)
    adapter.close()


def test_reseeding_drops_the_working_copy_of_the_old_seed(monkeypatch, tmp_path):
    adapter, _storage = _build(monkeypatch, tmp_path, {}, background_seed_copy=True)
    adapter._method._seed_copy.join()
    working_copy = adapter._checkpoint.store.materialized_path("base-a")
    assert adapter._checkpoint.store.has_artifact_record(working_copy)
    adapter.close()

    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        {},
        launch_tensors={"weight": torch.tensor([3.0, 4.0, 5.0])},
    )

    assert not working_copy.exists()
    adapter.close()


def test_seed_copy_is_made_once_and_not_during_preparation(
    monkeypatch, tmp_path
):
    adapter, _storage = _build(monkeypatch, tmp_path, {})
    checkpoint = adapter._checkpoint
    store = checkpoint.store

    with store.preparation_locked():
        assert not checkpoint.prepare_seed_working_copy(threading.Event())
    assert not store.materialized_path("base-a").exists()

    assert checkpoint.prepare_seed_working_copy(threading.Event())
    assert store.artifact_source(store.materialized_path("base-a")) is None
    assert not checkpoint.prepare_seed_working_copy(threading.Event())
    adapter.close()


def test_seed_copy_without_room_is_left_to_the_first_delta(
    monkeypatch, tmp_path, caplog
):
    adapter, _storage = _build(monkeypatch, tmp_path, {})
    store = adapter._checkpoint.store
    store.max_size_bytes = store.cache_size_bytes() + 1

    caplog.set_level("WARNING", logger=receiver_module.__name__)
    assert not adapter._checkpoint.prepare_seed_working_copy(threading.Event())

    assert "No room for a working copy of full checkpoint base-a" in caplog.text
    assert list(store.materialized_cache.iterdir()) == []
    adapter.close()


def test_seed_copy_evicts_stale_entries_to_fit_the_quota(monkeypatch, tmp_path):
    adapter, _storage = _build(monkeypatch, tmp_path, {})
    store = adapter._checkpoint.store
    stale = store.materialized_path("stale")
    stale.mkdir()
    (stale / "model.safetensors").write_bytes(bytes(4096))
    # Room for the working copy only once the stale entry is evicted.
    store.max_size_bytes = (
        store.cache_size_bytes() + store.path_size_bytes(store.full_path("base-a")) - 1
    )

    assert adapter._checkpoint.prepare_seed_working_copy(threading.Event())

    assert not stale.exists()
    assert store.cache_size_bytes() <= store.max_size_bytes
    adapter.close()


def test_canonical_s3_rejects_checkpoint_that_exceeds_cache_quota(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store
    store.max_size_bytes = store.cache_size_bytes()

    with pytest.raises(
        checkpoint_store_module.CheckpointCacheCapacityError,
        match="checkpoint cache quota",
    ):
        adapter.stage_weight(_full_inputs())

    assert store.active_version() == "base-a"
    assert store.full_path("base-a").exists()
    assert not store.full_path("full-a").exists()

    state = store.state()
    assert state is not None
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"

    store.max_size_bytes = None
    staged = adapter.stage_weight(_full_inputs())
    assert staged.path == store.full_path("full-a")
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_preserves_active_checkpoint_when_disk_is_full(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store

    with monkeypatch.context() as patch:
        patch.setattr(
            checkpoint_store_module.shutil,
            "disk_usage",
            lambda _path: SimpleNamespace(free=0),
        )
        with pytest.raises(
            checkpoint_store_module.CheckpointCacheCapacityError,
            match="filesystem has 0 bytes free",
        ):
            adapter.stage_weight(_full_inputs())

    assert store.active_version() == "base-a"
    assert store.full_path("base-a").exists()
    assert not store.full_path("full-a").exists()
    state = store.state()
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"

    staged = adapter.stage_weight(_full_inputs())
    assert staged.path == store.full_path("full-a")
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_reseeds_a_modified_ready_checkpoint(monkeypatch, tmp_path):
    first, _storage = _build(monkeypatch, tmp_path, {})
    checkpoint_path = first._checkpoint.local_checkpoint / "model.safetensors"
    previous = checkpoint_path.stat()
    save_file({"weight": torch.tensor([9.0, 10.0])}, checkpoint_path)
    # Make the same-size overwrite visible on filesystems with coarse timestamps.
    os.utime(
        checkpoint_path,
        ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000),
    )
    first.close()

    second = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )

    assert torch.equal(
        load_file(second._checkpoint.local_checkpoint / "model.safetensors")["weight"],
        torch.tensor([1.0, 2.0]),
    )
    second.close()


@pytest.mark.parametrize(
    ("storage_type", "scheme"),
    [(ObjectStorageType.GCS, "gs"), (ObjectStorageType.AZURE, "az")],
)
def test_canonical_s3_rejects_non_s3_source_before_storage_access(
    monkeypatch,
    tmp_path,
    storage_type,
    scheme,
):
    adapter, storage = _build(monkeypatch, tmp_path, {})
    inputs = _inputs(None)
    inputs.object_storage = ObjectStorageSource(
        storage_type=storage_type,
        uri=f"{scheme}://weights/test/v1/model.safetensors.index.json",
    )

    with pytest.raises(ValueError, match="storage type must match configured reader"):
        adapter.stage_weight(inputs)

    assert storage.calls == []


def test_canonical_s3_prepares_then_installs_one_global_index(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target_tensor = torch.tensor([3.0, 4.0])
    target = target_tensor.view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root = objects["s3://weights/test/v1/model.safetensors.index.json"]
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    staged = adapter.stage_weight(_inputs(root))

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    files = state.pop("files")
    assert files["model.safetensors"][0] > 0
    assert files["model.safetensors"][1] > 0
    assert state == {
        "source": {"uri": "s3://weights/test/v1/model.safetensors.index.json"},
        "status": "READY",
        "version": "target-a",
    }
    assert adapter.installed == []
    assert torch.equal(
        load_file(staged.path / "model.safetensors")["weight"], target_tensor
    )
    assert storage.calls == [
        "s3://weights/test/v1/model.safetensors.index.json",
        "s3://weights/test/v1/model-00000-of-00001.safetensors",
    ]
    assert staged.metrics["perf/mx_receive_delta_download"] >= 0
    assert adapter.apply_weight(staged)["perf/mx_receive_install_time"] >= 0
    assert adapter.installed == [staged.path]
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_replays_multiple_deltas_before_one_install(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0])
    first = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(base.view(torch.uint8).numpy(), first.view(torch.uint8).numpy())
    objects.update(
        _artifact(
            first.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )
    parse_calls = []
    parse_index_manifest = receiver_module._parse_index_manifest

    def track_parse(data, *, is_delta, version=None):
        if is_delta:
            parse_calls.append(version.version_id)
        return parse_index_manifest(data, is_delta=is_delta, version=version)

    monkeypatch.setattr(receiver_module, "_parse_index_manifest", track_parse)
    adapter, _ = _build(monkeypatch, tmp_path, objects)

    staged = adapter.stage_chain(
        (
            _inputs(None),
            _inputs(
                None,
                version="target-b",
                version_label=2,
                base_version="target-a",
            ),
        )
    )

    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], target)
    assert json.loads(adapter._checkpoint.store.state_path.read_text())["version"] == (
        "target-b"
    )
    assert parse_calls == ["target-a", "target-b"]
    assert adapter.installed == []
    adapter.apply_weight(staged)
    assert adapter.installed == [staged.path]
    adapter.release_staged_weight(staged)
    adapter.close()


def _two_delta_objects():
    base = torch.tensor([1.0, 2.0])
    first = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(base.view(torch.uint8).numpy(), first.view(torch.uint8).numpy())
    objects.update(
        _artifact(
            first.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )
    return objects


def _colocated(tmp_path):
    return _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )


def _two_delta_chain():
    return (
        _inputs(None),
        _inputs(None, version="target-b", version_label=2, base_version="target-a"),
    )


def test_canonical_s3_prepared_delta_records_changed_tensor_lineage(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())

    staged = adapter.stage_chain(_two_delta_chain())

    assert staged.delta_changes == (
        receiver_module.DeltaChange("base-a", "target-a", frozenset({"weight"})),
        receiver_module.DeltaChange("target-a", "target-b", frozenset({"weight"})),
    )
    adapter.release_staged_weight(staged)
    adapter.close()


def test_changed_tensor_lineage_does_not_require_writer_versions_to_match_ids(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    objects = _two_delta_objects()
    for label, base, version in ((1, "000000", "000001"), (2, "000001", "000002")):
        key = f"s3://weights/test/v{label}/model.safetensors.index.json"
        index = json.loads(objects[key])
        index["metadata"].update(base_version=base, version=version)
        objects[key] = json.dumps(index).encode()
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    follower = _colocated(tmp_path)

    staged = adapter.stage_chain(_two_delta_chain())
    reused = follower.stage_chain(_two_delta_chain())

    assert staged.delta_changes == (
        receiver_module.DeltaChange("base-a", "target-a", frozenset({"weight"})),
        receiver_module.DeltaChange("target-a", "target-b", frozenset({"weight"})),
    )
    assert reused.delta_changes == staged.delta_changes
    assert reused.metrics["perf/mx_receive_delta_download"] == 0.0
    follower.release_staged_weight(reused)
    adapter.release_staged_weight(staged)
    follower.close()
    adapter.close()


def test_colocated_rank_reusing_prepared_target_gets_the_same_lineage(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())
    follower = _colocated(tmp_path)
    staged = adapter.stage_chain(_two_delta_chain())

    reused = follower.stage_chain(_two_delta_chain())

    assert reused.metrics["perf/mx_receive_delta_download"] == 0.0
    assert reused.delta_changes == staged.delta_changes
    follower.release_staged_weight(reused)
    adapter.release_staged_weight(staged)
    follower.close()
    adapter.close()


def test_missing_delta_index_drops_lineage_instead_of_guessing(monkeypatch, tmp_path):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())
    follower = _colocated(tmp_path)
    staged = adapter.stage_chain(_two_delta_chain())
    store = adapter._checkpoint.store
    (store.delta_path("target-a") / "model.safetensors.index.json").unlink()

    reused = follower.stage_chain(_two_delta_chain())

    assert staged.delta_changes
    assert reused.delta_changes == ()
    follower.release_staged_weight(reused)
    adapter.release_staged_weight(staged)
    follower.close()
    adapter.close()


def test_canonical_s3_validates_all_replay_manifests_before_mutation(
    monkeypatch, tmp_path
):
    base_tensor = torch.tensor([1.0, 2.0])
    first = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(
        base_tensor.view(torch.uint8).numpy(), first.view(torch.uint8).numpy()
    )
    objects.update(
        _artifact(
            first.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )
    second_root = "s3://weights/test/v2/model.safetensors.index.json"
    manifest = json.loads(objects[second_root])
    manifest["metadata"]["checksum_format"] = "crc32"
    objects[second_root] = json.dumps(manifest).encode()
    adapter, _ = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match=r"checksum_format.*target-b"):
        adapter.stage_chain(
            (
                _inputs(None),
                _inputs(
                    None,
                    version="target-b",
                    version_label=2,
                    base_version="target-a",
                ),
            )
        )

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    state.pop("files")
    assert state == {"status": "READY", "version": "base-a"}
    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")["weight"],
        base_tensor,
    )


def test_canonical_s3_keeps_checkpoint_ready_after_install_failure(
    monkeypatch, tmp_path
):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    staged = adapter.stage_weight(_inputs(None))

    with pytest.raises(RuntimeError, match="injected install failure"):
        with adapter._method.installation_context(adapter._active):
            raise RuntimeError("injected install failure")
    adapter._method.installation_failed(adapter._active)

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "READY"
    assert state["version"] == "target-a"
    assert adapter._checkpoint.store.active_version() == "base-a"
    adapter.release_staged_weight(staged)
    cached = adapter.stage_weight(_inputs(None))
    assert cached.path == staged.path
    adapter.release_staged_weight(cached)
    adapter.close()


@pytest.mark.parametrize("target_version", ["v3", "v4", "v5"])
def test_canonical_s3_recovers_from_failed_v2_install_with_disjoint_target(
    monkeypatch, tmp_path, target_version
):
    # The configured base-a checkpoint represents v1 in this lineage.
    tensors = {
        "v1": torch.tensor([1.0, 2.0]),
        "v2": torch.tensor([3.0, 4.0]),
        "v3": torch.tensor([5.0, 6.0]),
        "v4": torch.tensor([7.0, 8.0]),
        "v5": torch.tensor([9.0, 10.0]),
    }
    objects = {}
    for version, base in (("v2", "v1"), ("v3", "v2"), ("v5", "v4")):
        objects.update(
            _artifact(
                tensors[base].view(torch.uint8).numpy(),
                tensors[version].view(torch.uint8).numpy(),
                version=version,
                version_label=int(version[1:]),
                base_version="base-a" if base == "v1" else base,
            )
        )
    objects.update(_full_artifact(tensors["v4"], version_label=4))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    def delta(version, base):
        return _inputs(
            None,
            version=version,
            version_label=int(version[1:]),
            base_version="base-a" if base == "v1" else base,
        )

    failed = adapter.stage_weight(delta("v2", "v1"))
    with pytest.raises(RuntimeError, match="injected install failure"):
        with adapter._method.installation_context(adapter._active):
            raise RuntimeError("injected install failure")
    adapter._method.installation_failed(adapter._active)
    adapter.release_staged_weight(failed)
    assert adapter._checkpoint.store.state().version == "v2"
    assert adapter._checkpoint.store.active_version() == "base-a"

    replays = {
        "v3": (delta("v2", "v1"), delta("v3", "v2")),
        "v4": (_full_inputs(version="v4", version_label=4),),
        "v5": (
            _full_inputs(version="v4", version_label=4),
            delta("v5", "v4"),
        ),
    }
    replay = replays[target_version]
    recovered = (
        adapter.stage_weight(replay[0])
        if len(replay) == 1
        else adapter.stage_chain(replay)
    )
    shard = recovered.path / "model.safetensors"
    if not shard.exists():
        shard = recovered.path / "model-00001-of-00001.safetensors"
    assert torch.equal(
        load_file(shard)["weight"],
        tensors[target_version],
    )
    adapter.apply_weight(recovered)
    assert adapter._checkpoint.store.active_version() == target_version
    adapter.release_staged_weight(recovered)
    adapter.close()


def test_canonical_s3_reinstalls_active_checkpoint_after_install_failure(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    objects.update(
        _full_artifact(
            torch.tensor([9.0, 10.0]),
            version_label=3,
        )
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    active = adapter.stage_weight(_full_inputs())
    adapter.apply_weight(active)
    adapter.release_staged_weight(active)

    failed = adapter.stage_weight(_full_inputs(version="full-b", version_label=3))
    adapter._method.installation_failed(adapter._active)
    adapter.release_staged_weight(failed)

    recovery = adapter.stage_weight(_full_inputs())
    assert recovery.path == adapter._checkpoint.store.full_path("full-a")
    adapter.apply_weight(recovery)
    adapter.release_staged_weight(recovery)
    assert (
        adapter._checkpoint.store.state().status
        is checkpoint_store_module.CheckpointState.READY
    )
    assert adapter._checkpoint.store.active_version() == "full-a"
    adapter.close()


@pytest.mark.parametrize("omit_version_metadata", [False, True])
def test_canonical_s3_replays_aliased_manifest_ids_using_mx_cache_ids(
    monkeypatch, tmp_path, omit_version_metadata
):
    tensors = [torch.tensor([float(i), float(i + 1)]) for i in (1, 3, 5)]
    objects = {}
    for index in (1, 2):
        objects.update(
            _artifact(
                tensors[index - 1].view(torch.uint8).numpy(),
                tensors[index].view(torch.uint8).numpy(),
                version=f"snapshot-{index}",
                base_version=f"snapshot-{index - 1}",
                version_label=index,
            )
        )
        if omit_version_metadata:
            uri = f"s3://weights/test/v{index}/model.safetensors.index.json"
            manifest = json.loads(objects[uri])
            del manifest["metadata"]["version"]
            del manifest["metadata"]["base_version"]
            objects[uri] = json.dumps(manifest).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)
    first = _inputs(None)
    second = _inputs(
        None, version="target-b", base_version="target-a", version_label=2
    )
    staged = adapter.stage_weight(first)
    adapter.apply_weight(staged)
    adapter.release_staged_weight(staged)
    storage.calls.clear()

    cached = adapter.stage_weight(first)
    assert storage.calls == []
    adapter.release_staged_weight(cached)
    staged = adapter.stage_chain((first, second))

    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], tensors[2])
    store = adapter._checkpoint.store
    assert store.chain("target-b") == {
        "version": "target-b",
        "full_version": "base-a",
        "deltas": ["target-a", "target-b"],
    }
    assert store.state().version == "target-b"
    assert store.active_version() == "target-a"
    assert (
        store.delta_path("target-b") / "model.safetensors.index.json"
    ).read_bytes() == objects[second.object_storage.uri]
    adapter.apply_weight(staged)
    assert store.active_version() == "target-b"
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("delta_encoding", "delta_encoding does not match revision"),
        ("compression_format", "unsupported compression format"),
        ("checksum_format", "checksum_format does not match revision"),
    ],
)
def test_canonical_s3_requires_delta_index_metadata_fields(
    monkeypatch,
    tmp_path,
    field,
    message,
):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_uri = "s3://weights/test/v1/model.safetensors.index.json"
    manifest = json.loads(objects[root_uri])
    del manifest["metadata"][field]
    objects[root_uri] = json.dumps(manifest).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match=message):
        adapter.stage_weight(_inputs(objects[root_uri]))

    assert storage.calls == [root_uri]
    state = adapter._checkpoint.store.state()
    assert state is not None
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"
    adapter.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [("delta_encoding", "replace"), ("checksum_format", "crc32")],
)
def test_canonical_s3_rejects_mismatched_delta_formats(
    monkeypatch,
    tmp_path,
    field,
    value,
):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_uri = "s3://weights/test/v1/model.safetensors.index.json"
    manifest = json.loads(objects[root_uri])
    manifest["metadata"][field] = value
    objects[root_uri] = json.dumps(manifest).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match=rf"{field} does not match revision"):
        adapter.stage_weight(_inputs(objects[root_uri]))

    assert storage.calls == [root_uri]
    state = adapter._checkpoint.store.state()
    assert state is not None
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"
    adapter.close()


@pytest.mark.parametrize("seed_mode", ["implicit", "cached", "external"])
@pytest.mark.parametrize("intermediate_delta", [False, True])
def test_full_checkpoint_preserves_metadata_after_cached_seed_eviction(
    monkeypatch, tmp_path, seed_mode, intermediate_delta
):
    """Full updates retain metadata when the original cached seed is evicted."""
    weights = torch.arange(2048, dtype=torch.float32)
    config_text = '{"model_type":"llama"}'
    launch = tmp_path / "launch"
    launch.mkdir()
    (launch / "config.json").write_text(config_text)
    next_full = _full_artifact(weights + 3, version_label=3)
    objects = {**_full_artifact(weights + 1, version_label=1), **next_full}
    adapter, _storage = _build(
        monkeypatch, tmp_path, objects, launch_tensors={"weight": weights}
    )
    seed = adapter._checkpoint.store.full_path("base-a")
    adapter.close()
    adapter = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path={
                "implicit": None,
                "cached": seed,
                "external": launch,
            }[seed_mode],
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )
    store = adapter._checkpoint.store
    first = adapter.stage_weight(_full_inputs(version="full-a", version_label=1))
    adapter.apply_weight(first)
    adapter.release_staged_weight(first)

    if intermediate_delta:
        delta_objects = _artifact(
            (weights + 1).view(torch.uint8).numpy(),
            (weights + 2).view(torch.uint8).numpy(),
            version="delta-a",
            version_label=2,
            base_version="full-a",
        )
        objects.update(delta_objects)
        store.max_size_bytes = (
            store.cache_size_bytes()
            - store._payload_size_bytes(seed)
            + sum(len(data) for data in delta_objects.values())
        )
        delta = adapter.stage_weight(
            _inputs(None, version="delta-a", version_label=2, base_version="full-a")
        )
        adapter.apply_weight(delta)
        adapter.release_staged_weight(delta)
        assert not seed.exists()

    if seed_mode == "external":
        config_text = '{"model_type":"llama","external_seed":true}'
        (launch / "config.json").write_text(config_text)
    # Preparing full-b drops full-a's unused working copy before reserving.
    store.max_size_bytes = (
        store.cache_size_bytes()
        - store._payload_size_bytes(seed)
        - store._payload_size_bytes(store.materialized_path("full-a"))
        + sum(len(data) for data in next_full.values())
        + len(config_text.encode())
    )
    second = adapter.stage_weight(_full_inputs(version="full-b", version_label=3))

    assert (second.path / "config.json").read_text() == config_text
    assert torch.equal(
        load_file(second.path / "model-00001-of-00001.safetensors")["weight"],
        weights + 3,
    )
    assert not seed.exists()
    adapter.apply_weight(second)
    adapter.release_staged_weight(second)
    adapter.close()


def test_cached_metadata_source_is_protected_before_first_activation(tmp_path):
    """Reject insufficient capacity before evicting an unactivated copy source."""
    weights = torch.arange(2048, dtype=torch.float32)
    storage = _MemoryS3(_full_artifact(weights + 1))
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=None,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=storage,
    )
    seed = checkpoint.local_checkpoint
    seed.mkdir(parents=True)
    (seed / "model.safetensors").write_bytes(_save_full_tensors({"weight": weights}))
    (seed / "config.json").write_text('{"model_type":"llama"}')
    checkpoint.store.record_artifact(seed)
    checkpoint.initialize()
    uri = "s3://weights/test/v2/model.safetensors.index.json"
    checkpoint.store.max_size_bytes = (
        checkpoint.store.cache_size_bytes() + len(storage.objects[uri])
    )

    with pytest.raises(checkpoint_store_module.CheckpointCacheCapacityError):
        checkpoint.prepare(
            receiver_module._ObjectStorageVersion(
                version_id="full-a",
                base_version_id=None,
                payload_format=WeightPayloadFormat.FULL_HF_CHECKPOINT,
                uri=uri,
            )
        )

    assert (seed / "config.json").is_file()
    state = checkpoint.store.state()
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"


def test_canonical_s3_full_checkpoint_resets_base_for_next_delta(monkeypatch, tmp_path):
    full_tensor = torch.tensor([7.0, 8.0])
    objects = _full_artifact(full_tensor)
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    full = adapter.stage_weight(_full_inputs())
    assert torch.equal(
        load_file(full.path / "model-00001-of-00001.safetensors")["weight"],
        full_tensor,
    )
    assert adapter.apply_weight(full)["perf/mx_receive_install_time"] >= 0
    adapter.release_staged_weight(full)

    next_tensor = torch.tensor([9.0, 10.0])
    objects.update(
        _artifact(
            full_tensor.view(torch.uint8).numpy(),
            next_tensor.view(torch.uint8).numpy(),
            version="delta-after-full",
            version_label=3,
            base_version="full-a",
        )
    )
    delta = adapter.stage_weight(
        _inputs(
            None,
            base_version="full-a",
            version="delta-after-full",
            version_label=3,
        )
    )
    assert torch.equal(
        load_file(delta.path / "model-00001-of-00001.safetensors")["weight"],
        next_tensor,
    )
    assert storage.calls[:2] == [
        "s3://weights/test/v2/model.safetensors.index.json",
        "s3://weights/test/v2/model-00001-of-00001.safetensors",
    ]
    adapter.release_staged_weight(delta)
    adapter.close()


def _stage_delta_after_full(adapter, objects, full_tensor, next_tensor):
    objects.update(
        _artifact(
            full_tensor.view(torch.uint8).numpy(),
            next_tensor.view(torch.uint8).numpy(),
            version="delta-after-full",
            version_label=3,
            base_version="full-a",
        )
    )
    return adapter.stage_weight(
        _inputs(
            None,
            base_version="full-a",
            version="delta-after-full",
            version_label=3,
        )
    )


def test_next_delta_mutates_full_checkpoint_working_copy(monkeypatch, tmp_path):
    shard = "model-00001-of-00001.safetensors"
    full_tensor = torch.tensor([7.0, 8.0])
    next_tensor = torch.tensor([9.0, 10.0])
    objects = _full_artifact(full_tensor)
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store
    working_copy = store.materialized_path("full-a")

    full = adapter.stage_weight(_full_inputs())
    assert torch.equal(load_file(working_copy / shard)["weight"], full_tensor)
    adapter.apply_weight(full)
    adapter.release_staged_weight(full)

    with patch.object(
        receiver_module.shutil,
        "copytree",
        side_effect=AssertionError("full checkpoint copied"),
    ):
        delta = _stage_delta_after_full(adapter, objects, full_tensor, next_tensor)

    assert delta.path == store.materialized_path("delta-after-full")
    assert not working_copy.exists()
    assert torch.equal(load_file(delta.path / shard)["weight"], next_tensor)
    assert torch.equal(
        load_file(store.full_path("full-a") / shard)["weight"],
        full_tensor,
    )
    adapter.release_staged_weight(delta)
    adapter.close()


def test_full_checkpoint_without_room_for_working_copy_is_copied_by_next_delta(
    monkeypatch, tmp_path, caplog
):
    shard = "model-00001-of-00001.safetensors"
    full_tensor = torch.tensor([7.0, 8.0])
    next_tensor = torch.tensor([9.0, 10.0])
    objects = _full_artifact(full_tensor)
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store
    store.max_size_bytes = store.cache_size_bytes() + sum(
        len(data) for data in objects.values()
    )

    caplog.set_level("WARNING", logger=receiver_module.__name__)
    full = adapter.stage_weight(_full_inputs())
    assert "No room for a working copy of full checkpoint full-a" in caplog.text
    assert not store.materialized_path("full-a").exists()
    adapter.apply_weight(full)
    adapter.release_staged_weight(full)

    store.max_size_bytes = None
    delta = _stage_delta_after_full(adapter, objects, full_tensor, next_tensor)
    assert torch.equal(load_file(delta.path / shard)["weight"], next_tensor)
    assert torch.equal(
        load_file(store.full_path("full-a") / shard)["weight"],
        full_tensor,
    )
    adapter.release_staged_weight(delta)
    adapter.close()


def test_next_full_checkpoint_drops_unused_working_copy(monkeypatch, tmp_path):
    objects = {
        **_full_artifact(torch.tensor([7.0, 8.0])),
        **_full_artifact(torch.tensor([9.0, 10.0]), version_label=3),
    }
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store
    first = adapter.stage_weight(_full_inputs())
    adapter.apply_weight(first)
    adapter.release_staged_weight(first)
    assert store.materialized_path("full-a").is_dir()

    second = adapter.stage_weight(_full_inputs(version="full-b", version_label=3))

    assert not store.materialized_path("full-a").exists()
    assert store.materialized_path("full-b").is_dir()
    adapter.release_staged_weight(second)
    adapter.close()


def test_canonical_s3_caches_immutable_lineage_and_activates_after_install(
    monkeypatch, tmp_path
):
    full_tensor = torch.tensor([7.0, 8.0])
    objects = _full_artifact(full_tensor)
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    cache = adapter._checkpoint.store.cache

    assert json.loads((cache / "active.json").read_text()) == {"version": "base-a"}
    assert (cache / "full" / "base-a" / "model.safetensors").is_file()
    assert json.loads((cache / "chains" / "base-a.json").read_text()) == {
        "deltas": [],
        "full_version": "base-a",
        "version": "base-a",
    }

    full = adapter.stage_weight(_full_inputs())
    assert full.path == cache / "full" / "full-a"
    assert (full.path / "model.safetensors.index.json").is_file()
    assert json.loads((cache / "active.json").read_text()) == {"version": "base-a"}
    assert json.loads((cache / "chains" / "full-a.json").read_text()) == {
        "deltas": [],
        "full_version": "full-a",
        "version": "full-a",
    }

    adapter.apply_weight(full)
    assert json.loads((cache / "active.json").read_text()) == {"version": "full-a"}
    adapter.release_staged_weight(full)

    next_tensor = torch.tensor([9.0, 10.0])
    objects.update(
        _artifact(
            full_tensor.view(torch.uint8).numpy(),
            next_tensor.view(torch.uint8).numpy(),
            version="delta-after-full",
            version_label=3,
            base_version="full-a",
        )
    )
    delta = adapter.stage_weight(
        _inputs(
            None,
            base_version="full-a",
            version="delta-after-full",
            version_label=3,
        )
    )

    assert delta.path == cache / "materialized" / "delta-after-full"
    assert (
        cache
        / "deltas"
        / "delta-after-full"
        / "model.safetensors.index.json"
    ).is_file()
    assert json.loads(
        (cache / "chains" / "delta-after-full.json").read_text()
    ) == {
        "deltas": ["delta-after-full"],
        "full_version": "full-a",
        "version": "delta-after-full",
    }
    assert json.loads((cache / "active.json").read_text()) == {"version": "full-a"}
    assert torch.equal(
        load_file(delta.path / "model-00001-of-00001.safetensors")["weight"],
        next_tensor,
    )
    assert torch.equal(
        load_file(full.path / "model-00001-of-00001.safetensors")["weight"],
        full_tensor,
    )

    adapter.apply_weight(delta)
    assert json.loads((cache / "active.json").read_text()) == {
        "version": "delta-after-full"
    }
    adapter.release_staged_weight(delta)
    adapter.close()


def test_canonical_s3_failed_install_keeps_previous_active_version(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    prepared = adapter.stage_weight(_full_inputs())

    with pytest.raises(RuntimeError, match="injected install failure"):
        with adapter._method.installation_context(adapter._active):
            raise RuntimeError("injected install failure")

    assert json.loads(
        (adapter._checkpoint.store.active_path).read_text()
    ) == {
        "version": "base-a"
    }
    adapter.release_staged_weight(prepared)
    adapter.close()


def test_canonical_s3_can_defer_activation_until_distributed_load_completes(
    monkeypatch, tmp_path
):
    """Defer checkpoint activation until distributed loading completes."""
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    prepared = adapter.stage_weight(_full_inputs())

    with adapter._method.installation_context(
        adapter._active,
        activate=False,
    ):
        pass

    assert adapter._checkpoint.store.active_version() == "base-a"
    adapter._method.activate(adapter._active)
    assert adapter._checkpoint.store.active_version() == "full-a"
    adapter.release_staged_weight(prepared)
    adapter.close()


def test_first_delta_retains_full_materialization_capacity_check(monkeypatch, tmp_path):
    objects = _artifact(
        torch.tensor([1.0, 2.0]).view(torch.uint8).numpy(),
        torch.tensor([3.0, 4.0]).view(torch.uint8).numpy(),
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    store = adapter._checkpoint.store
    base = store.full_path("base-a")
    base_size = store.path_size_bytes(base)
    ensure_capacity = store.ensure_capacity
    reservations = []

    def track_capacity(additional_bytes, **kwargs):
        reservations.append(additional_bytes)
        ensure_capacity(additional_bytes, **kwargs)

    monkeypatch.setattr(store, "ensure_capacity", track_capacity)
    staged = adapter.stage_weight(_inputs(None))
    assert base_size in reservations
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_applies_one_delta_to_the_active_checkpoint(
    monkeypatch, tmp_path
):
    base = torch.tensor([1.0, 2.0])
    middle = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(
        base.view(torch.uint8).numpy(),
        middle.view(torch.uint8).numpy(),
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    first = adapter.stage_weight(_inputs(None))
    adapter.apply_weight(first)
    adapter.release_staged_weight(first)
    first_materialized = adapter._checkpoint.store.materialized_path("target-a")
    apply_shards = adapter._checkpoint._apply_shards
    replace_directory = adapter._checkpoint.store.replace_directory
    apply_calls = 0
    checkpoint_copy_calls = 0

    def track_apply(shards, *, index_metadata):
        nonlocal apply_calls
        apply_calls += 1
        apply_shards(shards, index_metadata=index_metadata)

    @contextmanager
    def track_replace(target, *, copy_from=None):
        nonlocal checkpoint_copy_calls
        if copy_from is not None:
            checkpoint_copy_calls += 1
        with replace_directory(target, copy_from=copy_from) as temporary:
            yield temporary

    monkeypatch.setattr(adapter._checkpoint, "_apply_shards", track_apply)
    monkeypatch.setattr(adapter._checkpoint.store, "replace_directory", track_replace)
    objects.update(
        _artifact(
            middle.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=3,
            base_version="target-a",
        )
    )
    second = adapter.stage_weight(
        _inputs(
            None,
            base_version="target-a",
            version="target-b",
            version_label=3,
        )
    )

    assert json.loads(
        (adapter._checkpoint.store.chain_cache / "target-b.json").read_text()
    ) == {
        "deltas": ["target-a", "target-b"],
        "full_version": "base-a",
        "version": "target-b",
    }
    assert torch.equal(
        load_file(second.path / "model.safetensors")["weight"], target
    )
    assert apply_calls == 1
    assert checkpoint_copy_calls == 0
    assert not first_materialized.exists()
    assert torch.equal(
        load_file(
            adapter._checkpoint.store.full_cache
            / "base-a"
            / "model.safetensors"
        )["weight"],
        base,
    )
    adapter.apply_weight(second)

    assert not first_materialized.exists()
    assert second.path.exists()
    adapter.release_staged_weight(second)
    adapter.close()


@pytest.mark.parametrize(
    ("cached_delta_count", "checkpoint_installed"),
    [(-1, False), (0, True), (1, True), (2, True), (2, False)],
)
def test_full_lineage_replay_resumes_from_verified_local_checkpoint(
    monkeypatch, tmp_path, cached_delta_count, checkpoint_installed
):
    tensors = [torch.tensor([float(i), float(i + 1)]) for i in (1, 3, 5, 7)]
    objects = _full_artifact(tensors[0], version_label=0)
    lineage = [_full_inputs(version="full-a", version_label=0)]
    for index in range(1, len(tensors)):
        base_version = lineage[-1].version_id
        version = f"delta-{index}"
        objects.update(
            _artifact(
                tensors[index - 1].view(torch.uint8).numpy(),
                tensors[index].view(torch.uint8).numpy(),
                version=version,
                version_label=index,
                base_version=base_version,
            )
        )
        lineage.append(
            _inputs(
                None,
                version=version,
                version_label=index,
                base_version=base_version,
            )
        )
    adapter, storage = _build(monkeypatch, tmp_path, objects)
    if cached_delta_count >= 0:
        previous = adapter.stage_chain(lineage[: cached_delta_count + 1])
        if checkpoint_installed:
            adapter.apply_weight(previous)
        adapter.release_staged_weight(previous)
    storage.calls.clear()

    with (
        patch.object(
            adapter._checkpoint,
            "_apply_shards",
            wraps=adapter._checkpoint._apply_shards,
        ) as apply_shards,
        patch.object(
            adapter._checkpoint.store,
            "replace_directory",
            wraps=adapter._checkpoint.store.replace_directory,
        ) as replace_directory,
    ):
        staged = adapter.stage_chain(lineage)

    assert torch.equal(
        load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
        tensors[-1],
    )
    assert [uri for uri in storage.calls if uri.endswith(".index.json")] == [
        version.object_storage.uri for version in lineage[cached_delta_count + 1 :]
    ]
    assert apply_shards.call_count == 3 - max(cached_delta_count, 0)
    assert not any(
        call.kwargs.get("copy_from") is not None
        for call in replace_directory.call_args_list
    )
    adapter.apply_weight(staged)
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize("startup_seed", ["external", "missing", "unrecorded"])
@pytest.mark.parametrize("use_peer_for_second_delta", [False, True])
@pytest.mark.parametrize("aliased_manifest_ids", [False, True])
def test_generator_s3_fallback_uses_disk_version_after_peer_updates(
    monkeypatch, tmp_path, use_peer_for_second_delta, aliased_manifest_ids, startup_seed
) -> None:
    tensors = [torch.tensor([float(i), float(i + 1)]) for i in (1, 3, 5, 7)]
    objects = _full_artifact(tensors[0], version_label=0)
    inputs = [_full_inputs(version="base-a", version_label=0)]
    for index in range(1, len(tensors)):
        base_version = inputs[-1].version_id
        version = f"delta-{index}"
        objects.update(
            _artifact(
                tensors[index - 1].view(torch.uint8).numpy(),
                tensors[index].view(torch.uint8).numpy(),
                version=f"snapshot-{index}" if aliased_manifest_ids else version,
                version_label=index,
                base_version=(
                    f"snapshot-{index - 1}" if aliased_manifest_ids else base_version
                ),
            )
        )
        inputs.append(
            _inputs(
                None,
                version=version,
                version_label=index,
                base_version=base_version,
            )
        )
    versions = {
        item.version_id: WeightVersion(
            trainer_mesh_generation=0,
            version_id=item.version_id,
            model_name="test/model",
            payload_format=item.payload_format,
            base_version_id=item.base_version_id,
            object_storage=item.object_storage,
            layout_signature="",
            state=WeightVersionState.READY,
            created_at_unix_ms=0,
        )
        for item in inputs
    }
    if startup_seed == "external":
        adapter, storage = _build(monkeypatch, tmp_path, objects)
    else:
        storage = _MemoryS3(objects)
        monkeypatch.setattr(canonical_delta_module, "S3Client", lambda **_kwargs: storage)
        store = checkpoint_store_module.LocalCheckpointStore(
            root=tmp_path / "cache", model_name="test/model"
        )
        if startup_seed == "unrecorded":
            seed = store.full_path("base-a")
            seed.mkdir(parents=True)
            save_file({"weight": torch.tensor([-1.0, -2.0])}, seed / "model.safetensors")
        adapter = _Adapter(
            model_name="test/model",
            config=ObjectStorageGeneratorConfig(
                storage_type=ObjectStorageType.S3,
                initial_base_version_id="base-a",
                seed_checkpoint_path=None,
                refit_checkpoint_dir=tmp_path / "cache",
            ),
        )
        assert adapter._method.requires_full_root
        assert storage.calls == []
        assert adapter._checkpoint.store.state() is None
        assert not adapter._checkpoint.store.active_path.exists()
    generator = ModelExpressGeneratorClient()
    generator._serving_version_id = "base-a"
    generator._max_replay_chain_length = 64
    generator._streaming = None
    monkeypatch.setattr(
        generator,
        "_fetch_ready_version",
        lambda version_id, **_kwargs: versions[version_id],
    )
    peer = GeneratorPeerUpdateSource(
        worker=p2p_pb2.WorkerMetadata(worker_grpc_endpoint="peer:9000"),
        mx_source_id="peer",
        worker_id="peer",
        identity=p2p_pb2.SourceIdentity(model_name="model"),
    )
    resolver = Mock(spec=SourceResolver, kind=WeightSource.GENERATOR)
    resolver.supports.return_value = True
    resolver.payload_format.return_value = WeightPayloadFormat.FULL_TENSOR
    resolver.candidates.side_effect = lambda version: (
        (peer,) if use_peer_for_second_delta and version.version_id == "delta-2" else ()
    )
    peer_method = RuntimeTensorNixlUpdateMethod(
        manager=Mock(),
        device_id=0,
        accelerator="cuda",
        runtime_tensors={"weight": tensors[0]},
    )
    monkeypatch.setattr(peer_method, "_prepare_peer_read", lambda _source: Mock())
    monkeypatch.setattr(peer_method, "_receive_peer", lambda _read: {})
    installer = Mock(spec=EngineInstaller)
    installer.capabilities = EngineCapabilities(
        artifact_types=frozenset({PreparedCheckpointArtifact, PreparedRuntimeTensors})
    )
    methods = (adapter._method, peer_method)
    generator._runtime = GeneratorRuntime(
        engine=EngineRuntime(model_name="test/model", installer=installer),
        methods=methods,
        session=WeightUpdateSession(
            resolvers=(resolver, ObjectStorageSourceResolver()),
            methods=methods,
            installer=installer,
            max_transfer_attempts=1,
            start_lease=lambda _version_id: Mock(),
            resolve_replay_chain=lambda version: generator._resolve_replay_chain(
                version.version_id, from_full_root=True
            ),
        ),
        p2p_client=None,
        initial_version_id="base-a",
    )

    try:
        for version_id in ("delta-1", "delta-2"):
            staged = generator.stage_weight(version=WeightVersionRef(version_id))
            generator.apply_weight(staged)
            staged.release()

        assert generator._serving_version_id == "delta-2"
        assert adapter._checkpoint.store.state().version == (
            "delta-1" if use_peer_for_second_delta else "delta-2"
        )
        assert staged._update.plan.source.kind is (
            WeightSource.GENERATOR
            if use_peer_for_second_delta
            else WeightSource.OBJECT_STORAGE
        )
        storage.calls.clear()

        staged = generator.stage_weight(version=WeightVersionRef("delta-3"))
        generator.apply_weight(staged)
        staged.release()

        missing = inputs[2:] if use_peer_for_second_delta else inputs[3:]
        assert [uri for uri in storage.calls if uri.endswith(".index.json")] == [
            version.object_storage.uri for version in missing
        ]
        assert torch.equal(
            load_file(
                adapter._checkpoint.local_checkpoint / "model-00001-of-00001.safetensors"
            )["weight"],
            tensors[-1],
        )
        assert generator._serving_version_id == "delta-3"
        assert adapter._checkpoint.store.active_version() == "delta-3"
    finally:
        generator.close()


def test_replay_base_requires_the_same_source_identity(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0])
    middle = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(base.view(torch.uint8).numpy(), middle.view(torch.uint8).numpy())
    objects.update(
        _artifact(
            middle.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )
    adapter, storage = _build(monkeypatch, tmp_path, objects)
    previous = adapter.stage_weight(_inputs(None))
    adapter.apply_weight(previous)
    adapter.release_staged_weight(previous)
    storage.calls.clear()

    with pytest.raises(RuntimeError, match="different source identity"):
        adapter.stage_chain(
            (
                _inputs(None, uri="s3://weights/changed/model.safetensors.index.json"),
                _inputs(
                    None,
                    version="target-b",
                    version_label=2,
                    base_version="target-a",
                ),
            )
        )

    assert storage.calls == []
    assert adapter._checkpoint.store.state().version == "target-a"
    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")["weight"],
        middle,
    )
    adapter.close()


def test_canonical_s3_in_place_delta_failure_requires_recovery(
    monkeypatch, tmp_path
):
    base = torch.tensor([1.0, 2.0])
    middle = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(
        base.view(torch.uint8).numpy(),
        middle.view(torch.uint8).numpy(),
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    first = adapter.stage_weight(_inputs(None))
    adapter.apply_weight(first)
    adapter.release_staged_weight(first)
    first_path = adapter._checkpoint.store.materialized_path("target-a")
    second_path = adapter._checkpoint.store.materialized_path("target-b")
    objects.update(
        _artifact(
            middle.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=3,
            base_version="target-a",
        )
    )

    def fail_apply(_shards, *, index_metadata):
        raise RuntimeError("injected delta failure")

    monkeypatch.setattr(adapter._checkpoint, "_apply_shards", fail_apply)
    with pytest.raises(RuntimeError, match="injected delta failure"):
        adapter.stage_weight(
            _inputs(
                None,
                base_version="target-a",
                version="target-b",
                version_label=3,
            )
        )

    assert not first_path.exists()
    assert second_path.exists()
    assert adapter._checkpoint.store.active_version() == "target-a"
    assert (
        adapter._checkpoint.store.state().status
        is checkpoint_store_module.CheckpointState.UPDATING
    )

    adapter._method.preparation_failed()

    state = adapter._checkpoint.store.state()
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"
    assert adapter._checkpoint.store.active_version() == "target-a"
    adapter.close()


@pytest.mark.parametrize("payload", ["full", "delta"])
def test_prepared_target_can_be_reused_during_installation(
    monkeypatch, tmp_path, payload
):
    if payload == "full":
        objects = _full_artifact(torch.tensor([7.0, 8.0]))
        inputs = _full_inputs()
    else:
        objects = _artifact(
            torch.tensor([1.0, 2.0]).view(torch.uint8).numpy(),
            torch.tensor([7.0, 8.0]).view(torch.uint8).numpy(),
        )
        inputs = _inputs(None)
    first, storage = _build(monkeypatch, tmp_path, objects)
    second = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )
    first_staged = first.stage_weight(inputs)
    downloads = list(storage.calls)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with first._method.installation_context(first._active):
            second_staged = pool.submit(second.stage_weight, inputs).result(timeout=2)
            assert second_staged.path == first_staged.path
            assert storage.calls == downloads
    first.release_staged_weight(first_staged)
    second.release_staged_weight(second_staged)
    first.close()
    second.close()


def test_installation_fence_blocks_prepare_until_activation(monkeypatch, tmp_path):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    objects.update(
        _full_artifact(
            torch.tensor([9.0, 10.0]),
            version_label=3,
        )
    )
    first, storage = _build(monkeypatch, tmp_path, objects)
    second = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )
    first_staged = first.stage_weight(_full_inputs())
    original_locked = first._checkpoint.store.locked
    shared_lock_released = threading.Event()
    allow_activation = threading.Event()

    @contextmanager
    def pause_after_shared_lock(*, shared=False):
        with original_locked(shared=shared):
            yield
        if shared:
            shared_lock_released.set()
            assert allow_activation.wait(timeout=5)

    monkeypatch.setattr(first._checkpoint.store, "locked", pause_after_shared_lock)
    prepare_fence_entered = threading.Event()
    installation_locked = second._checkpoint.store.installation_locked

    @contextmanager
    def track_installation_fence(*, shared=False):
        if not shared:
            prepare_fence_entered.set()
        with installation_locked(shared=shared):
            yield

    monkeypatch.setattr(
        second._checkpoint.store,
        "installation_locked",
        track_installation_fence,
    )
    install_errors = []

    def install():
        try:
            with first._method.installation_context(first._active):
                pass
        except BaseException as error:
            install_errors.append(error)

    install_thread = threading.Thread(target=install)
    install_thread.start()
    assert shared_lock_released.wait(timeout=5)

    download_started = threading.Event()
    prepare_errors = []
    second_staged = []
    get = storage.get

    def track_get(uri):
        if "/v3/" in uri:
            download_started.set()
        return get(uri)

    storage.get = track_get

    def prepare():
        try:
            second_staged.append(
                second.stage_weight(
                    _full_inputs(version="full-b", version_label=3)
                )
            )
        except BaseException as error:
            prepare_errors.append(error)

    prepare_thread = threading.Thread(target=prepare)
    prepare_thread.start()
    assert prepare_fence_entered.wait(timeout=5)
    assert not download_started.wait(timeout=0.1)

    allow_activation.set()
    install_thread.join(timeout=5)
    prepare_thread.join(timeout=5)

    assert not install_thread.is_alive()
    assert not prepare_thread.is_alive()
    assert install_errors == []
    assert prepare_errors == []
    assert download_started.is_set()
    first.release_staged_weight(first_staged)
    second.release_staged_weight(second_staged[0])
    first.close()
    second.close()


def test_canonical_s3_reuses_an_immutable_full_artifact_after_restart(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    first, storage = _build(monkeypatch, tmp_path, objects)
    staged = first.stage_weight(_full_inputs())
    first.apply_weight(staged)
    first.close()

    storage.calls.clear()
    restarted = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )
    reused = restarted.stage_weight(_full_inputs())

    assert reused.path == restarted._checkpoint.store.full_cache / "full-a"
    assert storage.calls == [
        "s3://weights/test/v2/model.safetensors.index.json"
    ]
    restarted.release_staged_weight(reused)
    restarted.close()


def test_canonical_s3_rejects_a_modified_full_artifact_after_restart(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    first, _storage = _build(monkeypatch, tmp_path, objects)
    staged = first.stage_weight(_full_inputs())
    first.apply_weight(staged)
    first.close()
    save_file(
        {"weight": torch.tensor([9.0, 10.0])},
        staged.path / "model-00001-of-00001.safetensors",
    )

    restarted = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )

    with pytest.raises(RuntimeError, match="cached checkpoint artifact changed"):
        restarted.stage_weight(_full_inputs())
    restarted.close()


def test_canonical_s3_rejects_a_corrupt_cached_delta_during_replay(
    monkeypatch, tmp_path
):
    base = torch.tensor([1.0, 2.0])
    middle = torch.tensor([3.0, 4.0])
    target = torch.tensor([5.0, 6.0])
    objects = _artifact(
        base.view(torch.uint8).numpy(),
        middle.view(torch.uint8).numpy(),
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    first = adapter.stage_weight(_inputs(None))
    adapter.apply_weight(first)
    adapter.release_staged_weight(first)

    corrupt = _artifact(
        base.view(torch.uint8).numpy(),
        torch.tensor([9.0, 10.0]).view(torch.uint8).numpy(),
    )["s3://weights/test/v1/model-00000-of-00001.safetensors"]
    delta_path = (
        adapter._checkpoint.store.delta_cache
        / "target-a"
        / "model-00000-of-00001.safetensors"
    )
    previous = delta_path.stat()
    delta_path.write_bytes(corrupt)
    os.utime(
        delta_path,
        ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000),
    )
    objects.update(
        _artifact(
            middle.view(torch.uint8).numpy(),
            target.view(torch.uint8).numpy(),
            version="target-b",
            version_label=3,
            base_version="target-a",
        )
    )

    with pytest.raises(RuntimeError, match="cached checkpoint artifact changed"):
        adapter.stage_weight(
            _inputs(
                None,
                base_version="target-a",
                version="target-b",
                version_label=3,
            )
        )
    adapter.close()


def test_canonical_s3_downloads_full_shards_concurrently(
    monkeypatch, tmp_path
):
    target = {
        "a": torch.tensor([3.0, 4.0]),
        "b": torch.tensor([5.0, 6.0]),
    }
    prefix = "s3://weights/test/v2"
    filenames = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    objects = {
        f"{prefix}/{filenames[0]}": _save_full_tensors({"a": target["a"]}),
        f"{prefix}/{filenames[1]}": _save_full_tensors({"b": target["b"]}),
    }
    objects[f"{prefix}/model.safetensors.index.json"] = json.dumps(
        {
            "metadata": {"total_size": 16},
            "weight_map": {"a": filenames[0], "b": filenames[1]},
        }
    ).encode()
    adapter, storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={
            "a": torch.tensor([1.0, 1.0]),
            "b": torch.tensor([2.0, 2.0]),
        },
    )
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "2")
    download_barrier = threading.Barrier(2)
    write_barrier = threading.Barrier(2)
    download_threads = set()
    write_threads = set()
    get = storage.get
    write_bytes = Path.write_bytes

    def track_get(uri):
        if uri.endswith(".safetensors"):
            download_threads.add(threading.get_ident())
            download_barrier.wait(timeout=5)
        return get(uri)

    storage.get = track_get

    def track_write(path, data):
        if path.name in filenames:
            write_threads.add(threading.get_ident())
            write_barrier.wait(timeout=5)
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", track_write)

    staged = adapter.stage_weight(_full_inputs())

    assert len(download_threads) == 2
    assert len(write_threads) == 2
    assert torch.equal(load_file(staged.path / filenames[0])["a"], target["a"])
    assert torch.equal(load_file(staged.path / filenames[1])["b"], target["b"])
    assert not (adapter._checkpoint.store.full_cache / "full-a.tmp").exists()
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_streams_scalar_full_tensor(monkeypatch, tmp_path):
    objects = _full_artifact(torch.tensor(2.0))
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": torch.tensor(1.0)},
    )

    staged = adapter.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
        torch.tensor(2.0),
    )
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {"format": "pt"},
        {"format": "pt", "creator": "test", "weight": "trained-v2"},
    ],
    ids=["absent", "unrelated", "multiple-with-tensor-name-collision"],
)
def test_canonical_s3_accepts_full_checkpoint_without_checksums(
    monkeypatch,
    tmp_path,
    metadata,
):
    target = torch.tensor([7.0, 8.0])
    objects = _full_artifact(target)
    root_uri = "s3://weights/test/v2/model.safetensors.index.json"
    index = json.loads(objects[root_uri])
    del index["metadata"]["checksum_format"]
    objects[root_uri] = json.dumps(index).encode()
    shard_uri = "s3://weights/test/v2/model-00001-of-00001.safetensors"
    objects[shard_uri] = safetensors.torch.save(
        {"weight": target},
        metadata=metadata,
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    staged = adapter.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(staged.path / "model-00001-of-00001.safetensors")["weight"],
        target,
    )
    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_requires_declared_full_checkpoint_checksums(
    monkeypatch,
    tmp_path,
):
    target = torch.tensor([7.0, 8.0])
    objects = _full_artifact(target)
    shard_uri = "s3://weights/test/v2/model-00001-of-00001.safetensors"
    objects[shard_uri] = safetensors.torch.save(
        {"weight": target},
        metadata={"format": "pt"},
    )
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="missing checksum for tensor 'weight'"):
        adapter.stage_weight(_full_inputs())

    adapter.close()


@pytest.mark.parametrize("checksum_format", [None, "crc32"])
def test_canonical_s3_rejects_unsupported_full_checkpoint_checksum_format(
    monkeypatch,
    tmp_path,
    checksum_format,
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    root_uri = "s3://weights/test/v2/model.safetensors.index.json"
    index = json.loads(objects[root_uri])
    index["metadata"]["checksum_format"] = checksum_format
    objects[root_uri] = json.dumps(index).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="unsupported checksum format"):
        adapter.stage_weight(_full_inputs())

    assert storage.calls == [root_uri]
    adapter.close()


def test_canonical_s3_rejects_corrupt_full_tensor_bytes(monkeypatch, tmp_path):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    shard_uri = "s3://weights/test/v2/model-00001-of-00001.safetensors"
    shard = bytearray(objects[shard_uri])
    shard[-1] ^= 1
    objects[shard_uri] = bytes(shard)
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="checksum differs"):
        adapter.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")[
            "weight"
        ],
        torch.tensor([1.0, 2.0]),
    )
    adapter.close()


@pytest.mark.parametrize(
    ("launch_tensors", "remote_tensors"),
    [
        (
            {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])},
            {"a": torch.tensor([3.0])},
        ),
        (
            {"a": torch.tensor([1.0])},
            {"a": torch.tensor([3.0]), "b": torch.tensor([4.0])},
        ),
    ],
    ids=["missing-tensor", "extra-tensor"],
)
def test_canonical_s3_requires_exact_full_checkpoint_tensor_set(
    monkeypatch,
    tmp_path,
    launch_tensors,
    remote_tensors,
):
    prefix = "s3://weights/test/v2"
    shard_name = "model-00001-of-00001.safetensors"
    objects = {
        f"{prefix}/model.safetensors.index.json": json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": dict.fromkeys(remote_tensors, shard_name),
            }
        ).encode(),
        f"{prefix}/{shard_name}": _save_full_tensors(remote_tensors),
    }
    adapter, storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors=launch_tensors,
    )

    with pytest.raises(RuntimeError, match="tensor set differs"):
        adapter.stage_weight(_full_inputs())

    assert storage.calls == [f"{prefix}/model.safetensors.index.json"]
    checkpoint = load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")
    assert checkpoint.keys() == launch_tensors.keys()
    assert all(
        torch.equal(checkpoint[name], tensor)
        for name, tensor in launch_tensors.items()
    )
    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    adapter.close()


@pytest.mark.parametrize(
    ("local_tensor", "remote_tensor"),
    [
        (
            torch.tensor([1.0, 2.0]),
            torch.tensor([3, 4], dtype=torch.int32),
        ),
        (
            torch.tensor([1.0, 2.0]),
            torch.tensor([[3.0, 4.0]]),
        ),
    ],
    ids=["dtype", "shape"],
)
def test_canonical_s3_rejects_incompatible_full_checkpoint_tensor_metadata(
    monkeypatch,
    tmp_path,
    local_tensor,
    remote_tensor,
):
    objects = _full_artifact(remote_tensor)
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": local_tensor},
    )

    with pytest.raises(RuntimeError, match="metadata differs"):
        adapter.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")[
            "weight"
        ],
        local_tensor,
    )
    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    adapter.close()


def test_canonical_s3_rejects_incompatible_full_checkpoint_byte_size(
    monkeypatch,
    tmp_path,
):
    local_tensor = torch.tensor([1.0, 2.0])
    objects = _full_artifact(torch.tensor([3.0, 4.0]))
    shard_uri = "s3://weights/test/v2/model-00001-of-00001.safetensors"
    shard = bytearray(objects[shard_uri])
    header_size = int.from_bytes(shard[:8], "little")
    header = json.loads(shard[8 : 8 + header_size])
    header["weight"]["data_offsets"][1] = 1
    encoded_header = json.dumps(header, separators=(",", ":")).encode()
    assert len(encoded_header) <= header_size
    shard[8 : 8 + header_size] = encoded_header.ljust(header_size, b" ")
    objects[shard_uri] = bytes(shard)
    adapter, _storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={"weight": local_tensor},
    )

    with pytest.raises(RuntimeError, match="metadata differs"):
        adapter.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")[
            "weight"
        ],
        local_tensor,
    )
    adapter.close()


def test_canonical_s3_full_download_failure_leaves_checkpoint_updating(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, storage = _build(monkeypatch, tmp_path, objects)
    shard_uri = "s3://weights/test/v2/model-00001-of-00001.safetensors"
    storage.fail_key_once = shard_uri

    with pytest.raises(RuntimeError, match="full HF checkpoint download failed"):
        adapter.stage_weight(_full_inputs())

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"
    assert torch.equal(
        load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")["weight"],
        torch.tensor([1.0, 2.0]),
    )
    assert not (adapter._checkpoint.store.full_cache / "full-a.tmp").exists()

    with pytest.raises(RuntimeError, match="update is incomplete"):
        adapter.stage_weight(_full_inputs())
    adapter.close()


def test_canonical_s3_midstream_failure_leaves_cache_failed_closed(
    monkeypatch, tmp_path
):
    target = {
        "a": torch.tensor([3.0]),
        "b": torch.tensor([4.0]),
    }
    filenames = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    prefix = "s3://weights/test/v2"
    objects = {
        f"{prefix}/{filenames[0]}": _save_full_tensors({"a": target["a"]}),
        f"{prefix}/{filenames[1]}": _save_full_tensors({"b": target["b"]}),
        f"{prefix}/model.safetensors.index.json": json.dumps(
            {
                "metadata": {"total_size": 8},
                "weight_map": {"a": filenames[0], "b": filenames[1]},
            }
        ).encode(),
    }
    adapter, storage = _build(
        monkeypatch,
        tmp_path,
        objects,
        launch_tensors={
            "a": torch.tensor([1.0]),
            "b": torch.tensor([2.0]),
        },
    )

    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "2")
    get = storage.get

    def fail_second_download(uri):
        if uri.endswith(filenames[1]):
            raise RuntimeError("injected batch download failure")
        return get(uri)

    storage.get = fail_second_download

    with pytest.raises(RuntimeError, match="full HF checkpoint download failed"):
        adapter.stage_weight(_full_inputs())

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"
    checkpoint = load_file(adapter._checkpoint.local_checkpoint / "model.safetensors")
    assert torch.equal(checkpoint["a"], torch.tensor([1.0]))
    assert torch.equal(checkpoint["b"], torch.tensor([2.0]))
    assert not (adapter._checkpoint.store.full_cache / "full-a").exists()
    with pytest.raises(RuntimeError, match="update is incomplete"):
        adapter.stage_weight(_full_inputs())
    adapter.close()


def test_canonical_s3_final_state_failure_leaves_checkpoint_updating(
    monkeypatch, tmp_path
):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)

    write_state = adapter._checkpoint.store.write_state

    def fail_ready_state(*, status, version, checkpoint_paths, source=None):
        if status == checkpoint_store_module.CheckpointState.READY:
            raise OSError("state failed")
        write_state(
            status=status,
            version=version,
            checkpoint_paths=checkpoint_paths,
            source=source,
        )

    monkeypatch.setattr(adapter._checkpoint.store, "write_state", fail_ready_state)

    with pytest.raises(OSError, match="state failed"):
        adapter.stage_weight(_full_inputs())

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"
    with pytest.raises(RuntimeError, match="update is incomplete"):
        adapter.stage_weight(_full_inputs())
    assert torch.equal(
        load_file(
            adapter._checkpoint.local_checkpoint
            / "model-00001-of-00001.safetensors"
        )["weight"],
        torch.tensor([7.0, 8.0]),
    )
    assert not (adapter._checkpoint.store.full_cache / "full-a.tmp").exists()
    adapter.close()


def test_canonical_s3_install_rejects_updating_checkpoint(monkeypatch, tmp_path):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    staged = adapter.stage_weight(_full_inputs())
    adapter._checkpoint.store.write_state(
        status=checkpoint_store_module.CheckpointState.UPDATING,
        version="full-a",
        checkpoint_paths=adapter._checkpoint.checkpoint_paths,
    )

    with pytest.raises(RuntimeError, match="prepared checkpoint changed"):
        adapter.apply_weight(staged)

    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_install_rejects_modified_checkpoint(monkeypatch, tmp_path):
    objects = _full_artifact(torch.tensor([7.0, 8.0]))
    adapter, _storage = _build(monkeypatch, tmp_path, objects)
    staged = adapter.stage_weight(_full_inputs())
    save_file(
        {"weight": torch.tensor([9.0, 10.0])},
        staged.path / "model-00001-of-00001.safetensors",
    )

    with pytest.raises(RuntimeError, match="prepared checkpoint changed"):
        adapter.apply_weight(staged)

    adapter.release_staged_weight(staged)
    adapter.close()


def test_canonical_s3_shared_cache_observes_full_update(
    monkeypatch, tmp_path
):
    full_tensor = torch.tensor([7.0, 8.0])
    objects = _full_artifact(full_tensor)
    first, storage = _build(monkeypatch, tmp_path, objects)
    second = _Adapter(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=tmp_path / "launch",
            refit_checkpoint_dir=tmp_path / "cache",
        ),
    )

    first_staged = first.stage_weight(_full_inputs())
    second_staged = second.stage_weight(_full_inputs())

    assert torch.equal(
        load_file(second_staged.path / "model-00001-of-00001.safetensors")[
            "weight"
        ],
        full_tensor,
    )
    assert storage.calls == [
        "s3://weights/test/v2/model.safetensors.index.json",
        "s3://weights/test/v2/model-00001-of-00001.safetensors",
    ]
    first.release_staged_weight(first_staged)
    second.release_staged_weight(second_staged)
    first.close()
    second.close()


def test_canonical_s3_accepts_an_empty_delta(monkeypatch, tmp_path):
    key = "s3://weights/test/v1/model.safetensors.index.json"
    root = json.dumps(
        {
            "metadata": {
                "version": "target-a",
                "base_version": "base-a",
                "delta_encoding": "xor",
                "compression_format": "zstd",
                "checksum_format": "adler32",
            },
            "weight_map": {},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    adapter, storage = _build(monkeypatch, tmp_path, {key: root})

    staged = adapter.stage_weight(_inputs(root))

    assert storage.calls == [key]
    assert torch.equal(
        load_file(staged.path / "model.safetensors")["weight"],
        torch.tensor([1.0, 2.0]),
    )


def test_canonical_s3_rejects_unsupported_compression(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    key = "s3://weights/test/v1/model.safetensors.index.json"
    manifest = json.loads(objects[key])
    manifest["metadata"]["compression_format"] = "gzip"
    objects[key] = json.dumps(manifest).encode()
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="unsupported compression format 'gzip'"):
        adapter.stage_weight(_inputs(objects[key]))

    assert storage.calls == [key]
    state = adapter._checkpoint.store.state()
    assert state is not None
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"


def test_canonical_s3_rejects_invalid_manifest_json(monkeypatch, tmp_path):
    key = "s3://weights/test/v1/model.safetensors.index.json"
    adapter, storage = _build(monkeypatch, tmp_path, {key: b"not-json"})

    with pytest.raises(RuntimeError, match="not valid JSON"):
        adapter.stage_weight(_inputs(None))

    assert storage.calls == [key]
    state = adapter._checkpoint.store.state()
    assert state is not None
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert state.version == "base-a"


def test_canonical_s3_downloads_unique_shards_concurrently(monkeypatch, tmp_path):
    adapter, storage = _build(monkeypatch, tmp_path, {})
    barrier = threading.Barrier(2)

    def get(uri):
        barrier.wait(timeout=2)
        return uri.encode()

    storage.get = get
    root = "s3://weights/prefix/model.safetensors.index.json"

    shards = adapter._checkpoint._download_deltas(
        {
            "weight_a": "model-00000-of-00002.safetensors",
            "weight_b": "model-00000-of-00002.safetensors",
            "weight_c": "model-00001-of-00002.safetensors",
        },
        root,
    )

    assert shards == {
        "model-00000-of-00002.safetensors": (
            b"s3://weights/prefix/model-00000-of-00002.safetensors",
            ["weight_a", "weight_b"],
        ),
        "model-00001-of-00002.safetensors": (
            b"s3://weights/prefix/model-00001-of-00002.safetensors",
            ["weight_c"],
        ),
    }


def test_canonical_s3_applies_delta_tensors_concurrently(monkeypatch, tmp_path):
    """Verify parallel tensor application uses bounded decompressor reads."""
    launch = tmp_path / "launch"
    launch.mkdir()
    chunk = receiver_module._APPLY_CHUNK_BYTES
    tensor_size = chunk + 1
    base = {
        "weight_a": torch.zeros(tensor_size, dtype=torch.uint8),
        "weight_b": torch.ones(tensor_size, dtype=torch.uint8),
    }
    target = {
        "weight_a": torch.full((tensor_size,), 2, dtype=torch.uint8),
        "weight_b": torch.full((tensor_size,), 3, dtype=torch.uint8),
    }
    save_file(base, launch / "model.safetensors")
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=launch,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=_MemoryS3({}),
    )
    checkpoint.initialize()

    encoded = {}
    checksums = {}
    for name in target:
        current = target[name].view(torch.uint8).numpy()
        delta, _ = compute_delta(current, base[name].view(torch.uint8).numpy())
        assert delta is not None
        encoded[name] = compress_delta(delta)
        checksums[name] = _checksum(current)
    shard = safetensors.numpy.save(encoded, metadata=checksums)

    barrier = threading.Barrier(2)
    decompressor = zstandard.ZstdDecompressor
    read_counts = {}
    read_sizes = []
    read_lock = threading.Lock()

    class TrackingReader:
        def __init__(self, reader):
            self.reader = reader

        def read(self, size):
            block = self.reader.read(size)
            with read_lock:
                read_sizes.append(size)
                if block:
                    thread_id = threading.get_ident()
                    read_counts[thread_id] = read_counts.get(thread_id, 0) + 1
            return block

        def close(self):
            self.reader.close()

    class StreamingDecompressor:
        def stream_reader(self, compressed):
            barrier.wait(timeout=2)
            return TrackingReader(decompressor().stream_reader(compressed))

        def decompress(self, *_args, **_kwargs):
            raise AssertionError("full-tensor decompression should not be used")

    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "2")
    monkeypatch.setattr(
        zstandard,
        "ZstdDecompressor",
        StreamingDecompressor,
    )

    checkpoint._apply_shards(
        index_metadata={
            "compression_format": "zstd",
            "checksum_format": "adler32",
        },
        shards={"delta.safetensors": (shard, list(target))},
    )

    loaded = load_file(checkpoint.local_checkpoint / "model.safetensors")
    assert all(torch.equal(loaded[name], value) for name, value in target.items())
    assert sorted(read_counts.values()) == [2, 2]
    assert max(read_sizes) == chunk
    assert all(0 < size <= chunk for size in read_sizes)


def test_reconstructed_checksum_failure_propagates(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target, checksum="00000000")
    root = objects["s3://weights/test/v1/model.safetensors.index.json"]
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    with pytest.raises(RuntimeError, match="target checksum differs"):
        adapter.stage_weight(_inputs(root))

    failed_state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert failed_state["status"] == "UPDATING"
    assert failed_state["version"] == "base-a"

    recovered, _ = _build(monkeypatch, tmp_path, objects)
    state = json.loads(recovered._checkpoint.store.state_path.read_text())
    assert state["status"] == "READY"
    assert state["version"] == "base-a"
    assert torch.equal(
        load_file(recovered._checkpoint.local_checkpoint / "model.safetensors")[
            "weight"
        ],
        torch.tensor([1.0, 2.0]),
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing_metadata", "missing checksum metadata"),
        ("missing_tensor", "missing tensor 'weight'"),
        ("missing_checksum", "missing checksum for tensor 'weight'"),
        ("missing_local_tensor", "tensor 'other'.*absent from the local checkpoint"),
    ],
)
def test_malformed_delta_shard_reports_context(
    monkeypatch,
    tmp_path,
    case,
    message,
):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_key = "s3://weights/test/v1/model.safetensors.index.json"
    filename = "model-00000-of-00001.safetensors"
    shard_key = f"s3://weights/test/v1/{filename}"
    delta, _ = compute_delta(target, base)
    assert delta is not None
    encoded = compress_delta(delta)
    checksum = _checksum(target)

    if case == "missing_metadata":
        objects[shard_key] = safetensors.numpy.save({"weight": encoded})
    elif case == "missing_tensor":
        objects[shard_key] = safetensors.numpy.save(
            {"other": encoded}, metadata={"other": checksum}
        )
    elif case == "missing_checksum":
        objects[shard_key] = safetensors.numpy.save(
            {"weight": encoded}, metadata={"other": checksum}
        )
    else:
        manifest = json.loads(objects[root_key])
        manifest["weight_map"] = {"other": filename}
        objects[root_key] = json.dumps(manifest).encode()
        objects[shard_key] = safetensors.numpy.save(
            {"other": encoded}, metadata={"other": checksum}
        )

    adapter, _ = _build(monkeypatch, tmp_path, objects)
    with pytest.raises(RuntimeError, match=message) as raised:
        adapter.stage_weight(_inputs(objects[root_key]))

    assert filename in str(raised.value)
    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"


def test_wrong_base_fails_before_s3_download(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root = objects["s3://weights/test/v1/model.safetensors.index.json"]
    adapter, storage = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="exact base"):
        adapter.stage_weight(_inputs(root, base_version="other-base"))

    assert storage.calls == []


def test_child_download_failure_leaves_checkpoint_updating(
    monkeypatch,
    tmp_path,
):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_key = "s3://weights/test/v1/model.safetensors.index.json"
    shard_key = "s3://weights/test/v1/model-00000-of-00001.safetensors"
    adapter, storage = _build(monkeypatch, tmp_path, objects)
    storage.fail_key_once = shard_key

    with pytest.raises(RuntimeError, match="injected shard download failure"):
        adapter.stage_weight(_inputs(objects[root_key]))

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"
    with pytest.raises(RuntimeError, match="update is incomplete"):
        adapter.stage_weight(_inputs(objects[root_key]))


def test_corrupt_zstd_fails_before_checkpoint_mutation(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_key = "s3://weights/test/v1/model.safetensors.index.json"
    shard_key = "s3://weights/test/v1/model-00000-of-00001.safetensors"
    shard = bytearray(objects[shard_key])
    header_size = int.from_bytes(shard[:8], "little")
    data_start = 8 + header_size
    shard[data_start:] = b"\x28\xb5\x2f\xfd" + bytes(len(shard) - data_start - 4)
    objects[shard_key] = bytes(shard)
    adapter, _ = _build(monkeypatch, tmp_path, objects)

    with pytest.raises(RuntimeError, match="delta byte size differs"):
        adapter.stage_weight(_inputs(objects[root_key]))

    state = json.loads(adapter._checkpoint.store.state_path.read_text())
    assert state["status"] == "UPDATING"
    assert state["version"] == "base-a"


def test_cached_target_requires_the_same_source_identity(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    target = torch.tensor([3.0, 4.0]).view(torch.uint8).numpy()
    objects = _artifact(base, target)
    root_key = "s3://weights/test/v1/model.safetensors.index.json"
    alternate_key = "s3://weights/test/alternate/v1/model.safetensors.index.json"
    objects[alternate_key] = objects[root_key]
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    staged = adapter.stage_weight(_inputs(objects[root_key]))
    adapter.apply_weight(staged)
    adapter.release_staged_weight(staged)

    with pytest.raises(RuntimeError, match="different source identity"):
        adapter.stage_weight(_inputs(objects[alternate_key], uri=alternate_key))


def test_installed_target_becomes_the_next_exact_base(monkeypatch, tmp_path):
    base = torch.tensor([1.0, 2.0]).view(torch.uint8).numpy()
    first_tensor = torch.tensor([3.0, 4.0])
    first = first_tensor.view(torch.uint8).numpy()
    second_tensor = torch.tensor([5.0, 6.0])
    second = second_tensor.view(torch.uint8).numpy()
    objects = _artifact(base, first)
    objects.update(
        _artifact(
            first,
            second,
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    first_root = objects["s3://weights/test/v1/model.safetensors.index.json"]
    staged = adapter.stage_weight(_inputs(first_root))
    adapter.apply_weight(staged)
    adapter.release_staged_weight(staged)

    second_root = objects["s3://weights/test/v2/model.safetensors.index.json"]
    staged = adapter.stage_weight(
        _inputs(
            second_root,
            version="target-b",
            version_label=2,
            base_version="target-a",
        )
    )

    assert torch.equal(
        load_file(staged.path / "model.safetensors")["weight"],
        second_tensor,
    )


@pytest.mark.parametrize("flag", [None, "false"])
def test_disabled_surgical_does_not_read_lineage(monkeypatch, tmp_path, flag):
    if flag is None:
        monkeypatch.delenv("MX_REFIT_DELTA_SURGICAL", raising=False)
    else:
        monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", flag)
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())
    staged = adapter.stage_chain(_two_delta_chain())

    def unexpected_read(_version):
        raise AssertionError("disabled surgical feature must not read lineage")

    monkeypatch.setattr(adapter._checkpoint.store, "chain", unexpected_read)
    assert staged.delta_changes == ()
    assert adapter._checkpoint._delta_changes("target-b") == ()
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize(
    "index",
    [
        [],
        {"metadata": [], "weight_map": {}},
        {"metadata": {"delta_encoding": "overwrite"}, "weight_map": {}},
    ],
)
def test_malformed_delta_lineage_falls_back(monkeypatch, tmp_path, index):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())
    staged = adapter.stage_chain(_two_delta_chain())
    store = adapter._checkpoint.store
    (store.delta_path("target-a") / "model.safetensors.index.json").write_text(
        json.dumps(index)
    )
    assert adapter._checkpoint._delta_changes("target-b") == ()
    adapter.release_staged_weight(staged)
    adapter.close()


def test_delta_apply_alternates_checkpoint_files(monkeypatch, tmp_path):
    """Schedule large tensors first while alternating destination files."""
    launch = tmp_path / "launch"
    launch.mkdir()
    sizes = {"a0": 64, "a1": 32, "a2": 16, "b0": 48, "b1": 8}
    base = {name: torch.zeros(size, dtype=torch.uint8) for name, size in sizes.items()}
    save_file({name: base[name] for name in ("a0", "a1", "a2")}, launch / "model-a.safetensors")
    save_file({name: base[name] for name in ("b0", "b1")}, launch / "model-b.safetensors")
    weight_map = {name: f"model-{name[0]}.safetensors" for name in sizes}
    (launch / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=launch,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=_MemoryS3({}),
    )
    checkpoint.initialize()
    encoded, checksums = {}, {}
    for name, size in sizes.items():
        target = np.full(size, 7, dtype=np.uint8)
        delta, _ = compute_delta(target, base[name].numpy())
        encoded[name] = compress_delta(delta)
        checksums[name] = _checksum(target)
    shard = safetensors.numpy.save(encoded, metadata=checksums)
    order = []
    threadpool_map = receiver_module.threadpool_map

    def record(items, process, **kwargs):
        """Capture scheduling order before running the real worker pool."""
        items = list(items)
        order.extend(name for name, _data, _checksum in items)
        return threadpool_map(items, process, **kwargs)

    monkeypatch.setattr(receiver_module, "threadpool_map", record)

    checkpoint._apply_shards(
        index_metadata={"compression_format": "zstd", "checksum_format": "adler32"},
        shards={"delta.safetensors": (shard, list(sizes))},
    )

    # Writes to one file serialize, so consecutive tensors come from different files.
    assert order == ["a0", "b0", "a1", "b1", "a2"]


def test_adler32_checksums_of_parts_combine():
    """Combining uneven chunks must match the checksum of the original bytes."""
    data = np.random.default_rng(2).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
    whole = checksum_factory("adler32")
    whole.update(data)
    combined = checksum_factory("adler32")
    for start in range(0, len(data), 70_001):
        part = checksum_factory("adler32")
        part.update(data[start : start + 70_001])
        combined.extend(part, len(data[start : start + 70_001]))

    assert combined.hexdigest() == whole.hexdigest()


@pytest.mark.parametrize("wrong_checksum", [False, True])
def test_large_delta_tensors_spread_their_chunks(monkeypatch, tmp_path, wrong_checksum):
    """Verify large tensors submit every chunk and reject corrupt target checksums."""
    launch = tmp_path / "launch"
    launch.mkdir()
    generator = torch.Generator().manual_seed(4)
    base = {
        "large": torch.randint(0, 256, (1000,), generator=generator, dtype=torch.uint8),
        "small": torch.randint(0, 256, (40,), generator=generator, dtype=torch.uint8),
    }
    target = {}
    for name, value in base.items():
        changed = value.clone()
        mask = torch.rand(value.shape, generator=generator) < 0.3
        changed[mask] ^= torch.randint(1, 256, value.shape, generator=generator, dtype=torch.uint8)[mask]
        target[name] = changed
    save_file(base, launch / "model.safetensors")
    checkpoint = receiver_module._LocalCheckpoint(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=launch,
            refit_checkpoint_dir=tmp_path / "cache",
        ),
        reader=_MemoryS3({}),
    )
    checkpoint.initialize()
    encoded, checksums = {}, {}
    for name in target:
        current = target[name].numpy()
        delta, _ = compute_delta(current, base[name].numpy())
        encoded[name] = compress_delta(delta)
        checksums[name] = _checksum(current)
    if wrong_checksum:
        checksums["large"] = "00000000"
    shard = safetensors.numpy.save(encoded, metadata=checksums)
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "4")
    monkeypatch.setattr(receiver_module, "_APPLY_CHUNK_BYTES", 64)
    monkeypatch.setattr(receiver_module, "_SPREAD_TENSOR_BYTES", 256)

    submissions = []
    executor = receiver_module.ThreadPoolExecutor

    class RecordingExecutor(executor):
        def submit(self, function, *args, **kwargs):
            """Record real chunk submissions while preserving executor behavior."""
            if function.__name__ == "apply_chunk":
                submissions.append((args[1], args[3]))
            return super().submit(function, *args, **kwargs)

    monkeypatch.setattr(receiver_module, "ThreadPoolExecutor", RecordingExecutor)

    def apply():
        checkpoint._apply_shards(
            index_metadata={"compression_format": "zstd", "checksum_format": "adler32"},
            shards={"delta.safetensors": (shard, list(target))},
        )

    if wrong_checksum:
        with pytest.raises(ValueError, match="target checksum differs for 'large'"):
            apply()
    else:
        apply()
    large_offset = checkpoint.locations["large"][1]
    assert sorted(position for offset, position in submissions if offset == large_offset) == list(range(0, 1000, 64))
    if wrong_checksum:
        return

    loaded = load_file(checkpoint.local_checkpoint / "model.safetensors")
    for name, value in target.items():
        assert torch.equal(loaded[name], value)


def test_capacity_failure_restores_last_completed_replay_step(monkeypatch, tmp_path):
    """A quota failure preserves the last successful step and permits retry."""
    adapter, _ = _build(monkeypatch, tmp_path, _two_delta_objects())
    checkpoint = adapter._checkpoint
    prepare_delta = checkpoint._prepare_delta

    def prepare(version, *args):
        """Inject quota failure only after the first delta completes."""
        if version.version_id == "target-b":
            raise checkpoint_store_module.CheckpointCacheCapacityError("injected capacity failure")
        return prepare_delta(version, *args)

    monkeypatch.setattr(checkpoint, "_prepare_delta", prepare)
    with pytest.raises(checkpoint_store_module.CheckpointCacheCapacityError):
        adapter.stage_chain(_two_delta_chain())
    state = checkpoint.store.state()
    assert state.version == "target-a"
    assert state.status is checkpoint_store_module.CheckpointState.READY
    assert torch.equal(load_file(checkpoint.local_checkpoint / "model.safetensors")["weight"], torch.tensor([3.0, 4.0]))
    monkeypatch.setattr(checkpoint, "_prepare_delta", prepare_delta)
    staged = adapter.stage_chain(_two_delta_chain())
    assert torch.equal(load_file(staged.path / "model.safetensors")["weight"], torch.tensor([5.0, 6.0]))
    adapter.release_staged_weight(staged)
    adapter.close()


@pytest.mark.parametrize("head_format", ["delta", "full"])
def test_full_capacity_failure_protects_restoration_head(monkeypatch, tmp_path, head_format):
    """Quota rejection preserves a prepared head that differs from the active version."""
    objects = _two_delta_objects()
    objects.update(_full_artifact(torch.tensor([3.0, 4.0]), version_label=6))
    objects.update(_full_artifact(torch.tensor([7.0, 8.0]), version_label=7))
    adapter, _ = _build(monkeypatch, tmp_path, objects)
    checkpoint = adapter._checkpoint
    store = checkpoint.store
    head = _two_delta_chain()[0] if head_format == "delta" else _full_inputs(version="head-full", version_label=6)
    staged = adapter.stage_weight(head)
    adapter.release_staged_weight(staged)
    store.max_size_bytes = 0
    full = _full_inputs(version="full-a", version_label=7)
    with pytest.raises(checkpoint_store_module.CheckpointCacheCapacityError):
        adapter.stage_weight(full)
    state = store.state()
    assert (state.version, state.status) == (head.version_id, checkpoint_store_module.CheckpointState.READY)
    assert store.active_version() == "base-a"
    assert torch.equal(load_file(checkpoint.checkpoint_paths[0])["weight"], torch.tensor([3.0, 4.0]))
    store.max_size_bytes = None
    staged = adapter.stage_weight(full)
    adapter.release_staged_weight(staged)
    adapter.close()


def test_single_large_delta_uses_all_configured_chunk_workers(monkeypatch, tmp_path):
    """A barrier requires all configured chunk workers to run concurrently."""
    barrier = threading.Barrier(4)
    original_read = receiver_module._read_exactly
    threads = set()
    def read(*args):
        """Require four chunk workers to reach the read barrier together."""
        if threading.current_thread().name.startswith("modelexpress-delta-chunk"):
            threads.add(threading.get_ident())
            barrier.wait(timeout=5)
        return original_read(*args)
    monkeypatch.setattr(receiver_module, "_read_exactly", read)
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "4")
    monkeypatch.setattr(receiver_module, "_APPLY_CHUNK_BYTES", 16)
    monkeypatch.setattr(receiver_module, "_SPREAD_TENSOR_BYTES", 32)
    path = tmp_path / "weight.bin"
    base = np.arange(256, dtype=np.uint8)
    delta = np.full(256, 7, dtype=np.uint8)
    target = base ^ delta
    base.tofile(path)
    shard = safetensors.numpy.save({"weight": compress_delta(delta)}, metadata={"weight": _checksum(target)})
    checkpoint = receiver_module._LocalCheckpoint.__new__(receiver_module._LocalCheckpoint)
    checkpoint.locations = {"weight": (path, 0, 256)}
    checkpoint._apply_shards({"delta.safetensors": (shard, ["weight"])}, index_metadata={"checksum_format": "adler32", "compression_format": "zstd"})
    assert len(threads) == 4
    assert np.array_equal(np.fromfile(path, dtype=np.uint8), target)


def test_full_admission_can_drop_uninstalled_heads_working_copy(monkeypatch, tmp_path):
    """A finite quota can fit the next full checkpoint once the redundant copy is gone."""
    head_objects = _full_artifact(torch.tensor([3.0, 4.0]), version_label=6)
    next_objects = _full_artifact(torch.tensor([7.0, 8.0]), version_label=7)
    adapter, _ = _build(monkeypatch, tmp_path, head_objects | next_objects)
    checkpoint = adapter._checkpoint
    store = checkpoint.store
    head = _full_inputs(version="head-full", version_label=6)
    prepared = adapter.stage_weight(head)
    adapter.release_staged_weight(prepared)
    copy = store.working_copy(head.version_id)
    assert copy is not None
    incoming_size = sum(map(len, next_objects.values()))
    store.max_size_bytes = (
        store.cache_size_bytes() - sum(map(len, head_objects.values())) + incoming_size
    )
    assert store.active_version() == "base-a"

    target = _full_inputs(version="next-full", version_label=7)
    prepared = adapter.stage_weight(target)
    assert not copy.exists()
    assert store.full_path(head.version_id).exists()
    assert torch.equal(
        load_file(prepared.path / "model-00001-of-00001.safetensors")["weight"],
        torch.tensor([7.0, 8.0]),
    )
    adapter.release_staged_weight(prepared)
    adapter.close()


def test_spread_tensors_share_one_chunk_budget(monkeypatch, tmp_path):
    """Several large tensors share the same cap on running and queued blocks."""
    workers = 4
    budget = 2 * workers
    names = [f"weight-{i}" for i in range(workers)]
    base = np.arange(256, dtype=np.uint8)
    delta = np.full_like(base, 7)
    target = base ^ delta
    path = tmp_path / "weights.bin"
    np.tile(base, workers).tofile(path)
    tensors = dict.fromkeys(names, compress_delta(delta))
    shard = safetensors.numpy.save(tensors, metadata=dict.fromkeys(names, _checksum(target)))
    checkpoint = receiver_module._LocalCheckpoint.__new__(receiver_module._LocalCheckpoint)
    checkpoint.locations = {
        name: (path, index * base.nbytes, base.nbytes) for index, name in enumerate(names)
    }
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", str(workers))
    monkeypatch.setattr(receiver_module, "_APPLY_CHUNK_BYTES", 16)
    monkeypatch.setattr(receiver_module, "_SPREAD_TENSOR_BYTES", 32)

    changed = threading.Condition()
    unblock = threading.Event()
    outstanding = peak = 0

    class RecordingExecutor(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            nonlocal outstanding, peak
            with changed:
                outstanding += 1
                peak = max(peak, outstanding)
                changed.notify_all()

            def blocked_chunk():
                nonlocal outstanding
                try:
                    assert unblock.wait(timeout=10)
                    return fn(*args, **kwargs)
                finally:
                    with changed:
                        outstanding -= 1

            return super().submit(blocked_chunk)

    monkeypatch.setattr(receiver_module, "ThreadPoolExecutor", RecordingExecutor)
    with ThreadPoolExecutor(max_workers=1) as coordinator:
        finished = coordinator.submit(
            checkpoint._apply_shards,
            {"delta.safetensors": (shard, names)},
            index_metadata={"checksum_format": "adler32", "compression_format": "zstd"},
        )
        try:
            with changed:
                assert changed.wait_for(lambda: peak >= budget, timeout=5)
                assert not changed.wait_for(lambda: peak > budget, timeout=0.25)
        finally:
            unblock.set()
        finished.result(timeout=5)

    assert peak == budget
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint8), np.tile(target, workers))


def _tied_receiver(seed_path, cache_dir):
    return CanonicalDeltaUpdateMethod(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=ObjectStorageType.S3,
            initial_base_version_id="base-a",
            seed_checkpoint_path=seed_path,
            refit_checkpoint_dir=cache_dir,
        ),
    )


@pytest.mark.parametrize("staging", ["iterator", "bucket"])
@pytest.mark.parametrize("seed_layout", ["file", "directory"])
@pytest.mark.parametrize("cache", ["fresh", "reused", "cached_before_config"])
def test_tied_alias_is_omitted_from_published_full_and_delta_replay(
    monkeypatch, tmp_path, refit_server, seed_layout, cache, staging
):
    service, server_url = refit_server
    tied_config = json.dumps({"tie_word_embeddings": True})
    embedding = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    weight = torch.tensor([5.0, 6.0])
    # The seed file physically holds the alias, which the seed index must skip.
    seed_tensors = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding.clone(),
        "weight": weight,
    }
    receiver_seed = tmp_path / "receiver-seed"
    receiver_seed.mkdir()
    _write_safetensors(receiver_seed / "model.safetensors", seed_tensors)
    seed_path = (
        receiver_seed / "model.safetensors" if seed_layout == "file" else receiver_seed
    )
    storage = _TrainerStorage()
    monkeypatch.setattr(
        canonical_delta_module, "S3Client", lambda **_kwargs: _MemoryS3(storage.objects)
    )
    if cache != "cached_before_config":
        (receiver_seed / "config.json").write_text(tied_config)
    if cache != "fresh":
        _tied_receiver(seed_path, tmp_path / "cache").close()
    if cache == "cached_before_config":
        (receiver_seed / "config.json").write_text(tied_config)

    trainer_seed = tmp_path / "trainer-seed"
    trainer_seed.mkdir()
    (trainer_seed / "config.json").write_text(tied_config)
    trainer, _ = _trainer(
        monkeypatch, trainer_seed, server_url, seed_tensors, storage=storage
    )
    versions = []
    try:
        for number, payload_format in (
            (1, refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA),
            (2, refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT),
            (3, refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA),
        ):
            target = service.target
            target.uid = f"version-{number}"
            target.object_storage.uri = (
                f"s3://weights/tests/v{number}/model.safetensors.index.json"
            )
            target.state = refit_pb2.WEIGHT_VERSION_STATE_STAGING
            target.payload_format = payload_format
            if payload_format == refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT:
                target.ClearField("base_version_id")
            else:
                target.base_version_id = (
                    versions[-1].version_id if versions else "base-a"
                )
            # A tied trainer hands out the embedding under both names.
            embedding_n = embedding + number
            bucket = [
                ("model.embed_tokens.weight", embedding_n),
                ("lm_head.weight", embedding_n),
                ("weight", weight + number),
            ]
            if staging == "bucket":
                staged = trainer.stage_shard(
                    version=WeightVersionRef(target.uid), tensors=bucket
                )
            else:
                staged = trainer.stage_shard(
                    version=WeightVersionRef(target.uid), tensor_iter=iter([bucket])
                )
            staged.publish()
            weight_map = json.loads(storage.objects[target.object_storage.uri])[
                "weight_map"
            ]
            assert set(weight_map) == {"model.embed_tokens.weight", "weight"}
            target.state = refit_pb2.WEIGHT_VERSION_STATE_READY
            versions.append(_weight_version(target))
    finally:
        trainer.close()

    receiver = _tied_receiver(seed_path, tmp_path / "cache")
    try:
        for number, version in enumerate(versions, start=1):
            prepared = receiver.prepare(
                version=version,
                source=ObjectStorageUpdateSource(
                    storage=version.object_storage,
                    payload_format=version.payload_format,
                ),
            )
            assert "lm_head.weight" not in receiver._checkpoint.tensor_metadata
            replayed = {}
            for shard in prepared.checkpoint.path.glob("*.safetensors"):
                replayed.update(load_file(shard))
            assert torch.equal(
                replayed["model.embed_tokens.weight"], embedding + number
            )
            assert torch.equal(replayed["weight"], weight + number)
            with receiver.installation_context(prepared):
                pass
            receiver.release(prepared)
    finally:
        receiver.close()


@pytest.mark.parametrize("tied", [True, False])
def test_sglang_install_skips_the_stale_tied_alias_of_a_seed_working_copy(
    monkeypatch, tmp_path, refit_server, tied
):
    service, server_url = refit_server
    config = json.dumps({"tie_word_embeddings": tied})
    embedding = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    head = embedding.clone() if tied else torch.tensor([[7.0, 8.0], [9.0, 10.0]])
    weight = torch.tensor([5.0, 6.0])
    norm = torch.tensor([11.0])
    # The seed's alias shares its shard with a real tensor, so the shard is read.
    first = {"model.embed_tokens.weight": embedding, "weight": weight}
    second = {"lm_head.weight": head, "model.norm.weight": norm}
    seed = tmp_path / "seed"
    seed.mkdir()
    _write_safetensors(seed / "model-00001-of-00002.safetensors", first)
    _write_safetensors(seed / "model-00002-of-00002.safetensors", second)
    weight_map = {name: "model-00001-of-00002.safetensors" for name in first}
    weight_map.update({name: "model-00002-of-00002.safetensors" for name in second})
    (seed / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (seed / "config.json").write_text(config)
    storage = _TrainerStorage()
    monkeypatch.setattr(
        canonical_delta_module, "S3Client", lambda **_kwargs: _MemoryS3(storage.objects)
    )
    trainer_seed = tmp_path / "trainer-seed"
    trainer_seed.mkdir()
    (trainer_seed / "config.json").write_text(config)
    trainer, _ = _trainer(
        monkeypatch, trainer_seed, server_url, {**first, **second}, storage=storage
    )
    target = service.target
    target.uid = "version-1"
    target.object_storage.uri = "s3://weights/tests/v1/model.safetensors.index.json"
    target.state = refit_pb2.WEIGHT_VERSION_STATE_STAGING
    target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA
    target.base_version_id = "base-a"
    updated_head = embedding + 1 if tied else head + 1
    try:
        trainer.stage_shard(
            version=WeightVersionRef(target.uid),
            tensors=[
                ("model.embed_tokens.weight", embedding + 1),
                ("lm_head.weight", updated_head),
                ("weight", weight + 1),
                ("model.norm.weight", norm + 1),
            ],
        ).publish()
    finally:
        trainer.close()
    target.state = refit_pb2.WEIGHT_VERSION_STATE_READY
    version = _weight_version(target)

    loaded = {}

    class Loader:
        def _get_weights_iterator(self, source):
            for shard in sorted(Path(source.model_or_path).glob("*.safetensors")):
                yield from load_file(shard).items()

        def load_weights_and_postprocess(self, _model, weights, _device):
            # SGLang's tied last pipeline rank copies the embedding into its
            # head, then accepts a later lm_head.weight over it.
            for name, tensor in weights:
                loaded[name] = tensor
                if tied and name == "model.embed_tokens.weight":
                    loaded["head"] = tensor
                elif name == "lm_head.weight":
                    loaded["head"] = tensor

    _install_sglang_modules(monkeypatch, Loader())
    receiver = _tied_receiver(seed, tmp_path / "cache")
    try:
        prepared = receiver.prepare(
            version=version,
            source=ObjectStorageUpdateSource(
                storage=version.object_storage, payload_format=version.payload_format
            ),
        )
        on_disk = load_file(
            prepared.checkpoint.path / "model-00002-of-00002.safetensors"
        )
        assert torch.equal(on_disk["lm_head.weight"], head if tied else head + 1)
        with receiver.installation_context(prepared):
            _SglangInstaller(_sglang_runner(tmp_path)).install(prepared)
        receiver.release(prepared)
    finally:
        receiver.close()

    assert torch.equal(loaded["head"], updated_head)
    assert ("lm_head.weight" in loaded) is not tied
    assert torch.equal(loaded["model.norm.weight"], norm + 1)
