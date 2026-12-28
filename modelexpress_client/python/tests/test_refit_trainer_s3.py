# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import json
import logging
import struct
import threading
import zlib
from concurrent import futures

import grpc
import numpy as np
import pytest
import safetensors.numpy
import safetensors.torch
import torch
import zstandard
from modelexpress_rl import (
    ModelExpressTrainerClient,
    ModelExpressTrainerConfig,
    ObjectStorageConfig,
    ObjectStorageType,
    TrainerStagingMode,
    WeightPayloadFormat,
    WeightVersionRef,
    refit_pb2,
    refit_pb2_grpc,
)
from modelexpress_rl.s3 import S3Client
from modelexpress_rl.train import client as trainer_client_module
from modelexpress_rl.train import runtime as trainer_runtime_module
from modelexpress_rl.train.methods import canonical_delta as canonical_delta_module


class _MemoryS3:
    def __init__(self) -> None:
        self.objects = {}
        self.fail_next = False
        self.closed = False

    def put(self, *, uri, data):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("injected upload failure")
        existing = self.objects.setdefault(uri, data)
        if existing != data:
            raise RuntimeError("immutable object differs")

    def close(self):
        self.closed = True


class _S3Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class _FailingAbortS3:
    def __init__(self, complete_error):
        self.complete_error = complete_error
        self.abort_calls = 0

    def create_multipart_upload(self, **_request):
        return {"UploadId": "upload-1"}

    def upload_part(self, **request):
        return {"ETag": "etag", "PartNumber": request["PartNumber"]}

    def complete_multipart_upload(self, **_request):
        raise self.complete_error

    def abort_multipart_upload(self, **_request):
        self.abort_calls += 1
        raise RuntimeError("abort failed")


class _RefitService(refit_pb2_grpc.RefitServiceServicer):
    def __init__(self) -> None:
        self.registrations = set()
        self.shards = []
        self.deleted_shards = []
        self.target = refit_pb2.WeightVersion(
            uid="target-a",
            model_name="test/model",
            payload_format=refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA,
            base_version_id="base-a",
            object_storage=refit_pb2.ObjectStorageSource(
                uri="s3://weights/tests/v1/model.safetensors.index.json",
                storage_type=refit_pb2.OBJECT_STORAGE_TYPE_S3,
            ),
            state=refit_pb2.WEIGHT_VERSION_STATE_STAGING,
        )

    def RegisterWorker(self, request, _context):
        self.registrations.add(request.worker.worker_id)
        return refit_pb2.RegisterWorkerResponse(worker=request.worker)

    def GetWeightVersion(self, request, context):
        if request.uid != self.target.uid:
            context.abort(grpc.StatusCode.NOT_FOUND, "version not found")
        return refit_pb2.GetWeightVersionResponse(version=self.target)

    def CreateWeightVersionShard(self, request, _context):
        self.shards.append(request.shard)
        return refit_pb2.CreateWeightVersionShardResponse(
            shard=request.shard,
            version=self.target,
        )

    def DeleteWeightVersionShard(self, request, context):
        if any(
            deleted.version_id == request.version_id
            and deleted.logical_shard_id == request.logical_shard_id
            and deleted.worker_id == request.worker_id
            for deleted in self.deleted_shards
        ):
            context.abort(grpc.StatusCode.NOT_FOUND, "shard already deleted")
        self.deleted_shards.append(request)
        return refit_pb2.DeleteWeightVersionShardResponse(deleted=True)


def _write_safetensors(path, tensors):
    header = {}
    payload = bytearray()
    for name, tensor in tensors.items():
        data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(tensor.shape),
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload.extend(data)
    encoded_header = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(encoded_header)) + encoded_header + payload)


@pytest.fixture
def refit_server():
    service = _RefitService()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    refit_pb2_grpc.add_RefitServiceServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield service, f"127.0.0.1:{port}"
    finally:
        server.stop(grace=None).wait()


def _trainer(
    monkeypatch,
    tmp_path,
    server_url,
    seed_tensors=None,
    process_group=None,
    prepare_base=True,
    storage_type=ObjectStorageType.S3,
    storage=None,
):
    launch = tmp_path / "model.safetensors"
    seed_tensors = seed_tensors or {"weight": torch.tensor([1.0, 2.0])}
    _write_safetensors(launch, seed_tensors)
    storage = _MemoryS3() if storage is None else storage
    factory = "AzureBlobClient" if storage_type is ObjectStorageType.AZURE else "S3Client"
    scheme = "az" if storage_type is ObjectStorageType.AZURE else "s3"
    monkeypatch.setattr(trainer_runtime_module, factory, lambda **_kwargs: storage)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda _group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group=None: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, group=None: output.__setitem__(0, value),
    )
    monkeypatch.setattr(
        torch.distributed,
        "gather_object",
        lambda value, output, dst=0, group=None: (
            output.__setitem__(0, value) if output is not None else None
        ),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda value, op=None, group=None: None,
    )
    trainer = ModelExpressTrainerClient.initialize(
        ModelExpressTrainerConfig(
            model_name="test/model",
            worker_id="trainer-a",
            server_url=server_url,
            staging_mode=TrainerStagingMode.WRITE_TO_STORAGE,
            payload_format=WeightPayloadFormat.XOR_DELTA,
            registration_ttl_seconds=60,
            process_group=process_group,
            object_storage=ObjectStorageConfig(
                storage_type=storage_type,
                uri_prefix=f"{scheme}://weights/tests",
                initial_base_version_id="base-a",
                seed_checkpoint_path=launch,
            ),
        )
    )
    if prepare_base:
        trainer.prepare_delta_base(
            tensor_iter=iter([list(seed_tensors.items())]),
        )
    return trainer, storage


def test_s3_rejects_unsupported_checksum_format(
    monkeypatch,
    tmp_path,
    refit_server,
):
    _service, server_url = refit_server
    monkeypatch.setenv("MX_REFIT_CHECKSUM_FORMAT", "crc32")

    with pytest.raises(ValueError, match="unsupported checksum format 'crc32'"):
        _trainer(monkeypatch, tmp_path, server_url)


@pytest.mark.parametrize("code", ["InternalError", "PreconditionFailed"])
def test_s3_multipart_abort_failure_preserves_upload_outcome(code, caplog):
    data = b"delta"
    error = _S3Error(code)
    backend = _FailingAbortS3(error)
    s3 = object.__new__(S3Client)
    s3._client = backend
    s3._multipart_threshold_bytes = 1
    s3._upload_part_bytes = 5 * 1024**2
    s3._upload_pool = futures.ThreadPoolExecutor(max_workers=1)
    reads = []
    s3.get = lambda uri: reads.append(uri) or data
    caplog.set_level(logging.WARNING)

    try:
        if code == "PreconditionFailed":
            s3.put(uri="s3://weights/delta", data=data)
        else:
            with pytest.raises(_S3Error) as raised:
                s3.put(uri="s3://weights/delta", data=data)
            assert raised.value is error
    finally:
        s3._upload_pool.shutdown()

    assert backend.abort_calls == 1
    assert reads == (["s3://weights/delta"] if code == "PreconditionFailed" else [])
    assert "Failed to abort multipart upload" in caplog.text


def test_s3_prepare_delta_base_uses_owned_seed_tensors(
    monkeypatch, tmp_path, refit_server, caplog
):
    _service, server_url = refit_server
    seed_tensors = {
        "a": torch.tensor([1.0]),
        "b": torch.tensor([2.0]),
    }
    trainer, _storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        seed_tensors,
        prepare_base=False,
    )
    try:
        with caplog.at_level(logging.INFO, logger=trainer_client_module.__name__):
            trainer.prepare_delta_base(
                tensor_iter=iter([[("a", torch.tensor([9.0]))]]),
            )

        assert set(trainer._runtime.method.snapshot) == {"a"}
        assert np.array_equal(
            trainer._runtime.method.snapshot["a"],
            seed_tensors["a"].view(torch.uint8).numpy(),
        )
        assert (
            "ModelExpress prepare_delta_base: rank=0 tensors=1 duration=" in caplog.text
        )
    finally:
        trainer.close()


def test_s3_prepare_delta_base_reads_framework_buckets_concurrently(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "2")
    trainer, _storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        {
            "a": torch.tensor([1.0]),
            "b": torch.tensor([2.0]),
        },
        prepare_base=False,
    )
    reader = trainer._runtime.method._read_seed_tensor
    assert reader is not None
    barrier = threading.Barrier(2)
    threads = set()

    def read(name):
        threads.add(threading.get_ident())
        barrier.wait(timeout=2)
        return reader(name)

    trainer._runtime.method._read_seed_tensor = read
    try:
        trainer.prepare_delta_base(
            tensor_iter=iter(
                [
                    [("a", torch.tensor([9.0]))],
                    [("b", torch.tensor([9.0]))],
                ]
            ),
        )

        assert len(threads) == 2
        assert set(trainer._runtime.method.snapshot) == {"a", "b"}
    finally:
        trainer.close()


def test_s3_close_releases_delta_base(monkeypatch, tmp_path, refit_server):
    _service, server_url = refit_server
    trainer, _storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method
    method._metric_delta = object()

    trainer.close()

    assert method.snapshot == {}
    assert method._metric_delta is None


def test_s3_process_group_belongs_to_trainer_config(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    process_group = object()
    trainer, _storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        process_group=process_group,
    )

    try:
        assert trainer._runtime.method._process_group is process_group
    finally:
        trainer.close()


def test_s3_stage_is_local_then_publish_uploads_version_root(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    current = torch.tensor([1.0, 3.0])

    try:
        with pytest.raises(RuntimeError, match="requires full-tensor publication"):
            _ = trainer.logical_shard_id
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", current)]]),
        )
        assert storage.objects == {}

        staged.publish()
        staged.publish()
    finally:
        trainer.close()

    assert service.registrations == set()
    assert service.shards == []
    root_uri = "s3://weights/tests/v1/model.safetensors.index.json"
    index = json.loads(storage.objects[root_uri])
    assert index["metadata"] == {
        "base_version": "base-a",
        "checksum_format": "adler32",
        "compression_format": "zstd",
        "delta_encoding": "xor",
        "version": "target-a",
    }
    assert index["weight_map"] == {"weight": "model-00000-of-00001.safetensors"}
    removed_digests = {"base_digest", "target_digest", "format_digest"}
    assert removed_digests.isdisjoint(index)
    shard_key = next(uri for uri in storage.objects if uri.endswith(".safetensors"))
    assert shard_key == "s3://weights/tests/v1/model-00000-of-00001.safetensors"
    blob = storage.objects[shard_key]
    (header_size,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + header_size])
    expected_checksum = f"{zlib.adler32(current.view(torch.uint8).numpy()):08x}"
    assert header["__metadata__"] == {"weight": expected_checksum}
    assert removed_digests.isdisjoint(header)
    encoded = safetensors.numpy.load(blob)["weight"]
    assert header["weight"] == {
        "data_offsets": [0, len(encoded)],
        "dtype": "U8",
        "shape": [len(encoded)],
    }
    assert encoded.dtype == np.uint8
    assert encoded.ndim == 1
    assert encoded.tobytes().startswith(bytes.fromhex("28b52ffd"))
    decoded = zstandard.ZstdDecompressor().decompress(encoded)
    expected_delta = torch.bitwise_xor(
        torch.tensor([1.0, 2.0]).view(torch.uint8), current.view(torch.uint8)
    )
    assert decoded == expected_delta.numpy().tobytes()


def test_s3_full_hf_checkpoint_publishes_native_tensors_and_rebases(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method
    current = torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16)
    expected = current.clone()

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", current)]]),
        )
        assert storage.objects == {}
        staged_tensor = method.snapshot["weight"]
        assert isinstance(staged_tensor, torch.Tensor)
        assert staged_tensor.data_ptr() != current.data_ptr()
        staged_bytes = staged_tensor.view(torch.uint8).numpy()
        current.zero_()

        staged.publish()
        assert np.shares_memory(method.snapshot["weight"], staged_bytes)
        del staged_tensor, staged_bytes
        gc.collect()

        root_uri = "s3://weights/tests/v1/model.safetensors.index.json"
        index = json.loads(storage.objects[root_uri])
        assert index == {
            "metadata": {
                "total_size": expected.numel() * expected.element_size(),
                "checksum_format": "adler32",
            },
            "weight_map": {"weight": "model-00001-of-00001.safetensors"},
        }
        shard = storage.objects[
            "s3://weights/tests/v1/model-00001-of-00001.safetensors"
        ]
        loaded = safetensors.torch.load(shard)
        assert torch.equal(loaded["weight"], expected)
        (header_size,) = struct.unpack("<Q", shard[:8])
        header = json.loads(shard[8 : 8 + header_size])
        assert header["__metadata__"] == {
            "weight": (f"{zlib.adler32(expected.view(torch.uint8).numpy()):08x}")
        }
        assert method.current_base_version_id == "target-a"
        assert np.array_equal(
            method.snapshot["weight"],
            expected.view(torch.uint8).reshape(-1).numpy(),
        )

        service.target.CopyFrom(
            refit_pb2.WeightVersion(
                uid="target-b",
                model_name="test/model",
                payload_format=refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA,
                base_version_id="target-a",
                object_storage=refit_pb2.ObjectStorageSource(
                    uri="s3://weights/tests/v2/model.safetensors.index.json",
                    storage_type=refit_pb2.OBJECT_STORAGE_TYPE_S3,
                ),
                state=refit_pb2.WEIGHT_VERSION_STATE_STAGING,
            )
        )
        trainer.stage_shard(
            version=WeightVersionRef("target-b"),
            tensor_iter=iter(
                [[("weight", torch.tensor([[5.0, 6.0]], dtype=torch.bfloat16))]]
            ),
        ).publish()
        assert method.current_base_version_id == "target-b"
    finally:
        trainer.close()


def test_s3_full_hf_checkpoint_upload_failure_is_retryable(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([3.0, 4.0]))]]),
        )
        storage.fail_next = True
        with pytest.raises(RuntimeError, match="injected upload failure"):
            staged.publish()
        assert method.current_base_version_id == "base-a"
        assert isinstance(method.snapshot["weight"], torch.Tensor)

        retry = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([9.0, 10.0]))]]),
        )
        assert retry._staged is staged._staged
        retry.publish()
        assert method.current_base_version_id == "target-a"
        index = json.loads(
            storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
        )
        shard_uri = f"s3://weights/tests/v1/{index['weight_map']['weight']}"
        assert torch.equal(
            safetensors.torch.load(storage.objects[shard_uri])["weight"],
            torch.tensor([3.0, 4.0]),
        )
    finally:
        trainer.close()


def test_s3_full_hf_checkpoint_blocks_a_second_staged_update(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([3.0, 4.0]))]]),
        )
        with pytest.raises(RuntimeError, match="before staging another"):
            trainer.stage_shard(
                version=WeightVersionRef("target-b"),
                tensor_iter=iter([[("weight", torch.tensor([5.0, 6.0]))]]),
            )
        staged.publish()
    finally:
        trainer.close()

    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    shard_uri = f"s3://weights/tests/v1/{index['weight_map']['weight']}"
    assert torch.equal(
        safetensors.torch.load(storage.objects[shard_uri])["weight"],
        torch.tensor([3.0, 4.0]),
    )


def test_s3_full_hf_checkpoint_captures_buckets_concurrently(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "2")
    trainer, storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])},
    )
    method = trainer._runtime.method
    capture_barrier = threading.Barrier(2)
    capture_threads = set()
    capture_bucket = method._process_full_checkpoint_bucket

    def track_capture(bucket):
        capture_threads.add(threading.get_ident())
        capture_barrier.wait(timeout=5)
        return capture_bucket(bucket)

    method._process_full_checkpoint_bucket = track_capture
    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter(
                [
                    [("a", torch.tensor([3.0]))],
                    [("b", torch.tensor([4.0]))],
                ]
            ),
        ).publish()
        assert len(capture_threads) == 2
    finally:
        trainer.close()

    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    assert index["weight_map"] == {
        "a": "model-00001-of-00001.safetensors",
        "b": "model-00001-of-00001.safetensors",
    }


def test_s3_full_hf_checkpoint_batches_tensors_by_size(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    monkeypatch.setenv("MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES", "8")
    tensors = {
        "a": torch.tensor([1.0]),
        "b": torch.tensor([2.0]),
        "oversized": torch.tensor([3.0, 4.0, 5.0]),
        "d": torch.tensor([6.0]),
    }
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url, tensors)

    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([list(tensors.items())]),
        ).publish()
    finally:
        trainer.close()

    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    assert index["weight_map"] == {
        "a": "model-00001-of-00003.safetensors",
        "b": "model-00001-of-00003.safetensors",
        "oversized": "model-00002-of-00003.safetensors",
        "d": "model-00003-of-00003.safetensors",
    }
    oversized = safetensors.torch.load(
        storage.objects["s3://weights/tests/v1/model-00002-of-00003.safetensors"]
    )
    assert list(oversized) == ["oversized"]


def test_s3_full_hf_checkpoint_uploads_batches_concurrently(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    service.target.payload_format = refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
    service.target.ClearField("base_version_id")
    monkeypatch.setenv("MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES", "4")
    monkeypatch.setenv("MX_REFIT_UPLOAD_WORKERS", "2")
    monkeypatch.setenv("MX_S3_UPLOAD_WORKERS", "1")
    tensors = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url, tensors)
    upload = storage.put
    upload_barrier = threading.Barrier(2)
    upload_threads = set()

    def track_upload(*, uri, data):
        if uri.endswith(".safetensors"):
            upload_threads.add(threading.get_ident())
            upload_barrier.wait(timeout=5)
        upload(uri=uri, data=data)

    storage.put = track_upload
    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([list(tensors.items())]),
        ).publish()
    finally:
        trainer.close()

    assert len(upload_threads) == 2


@pytest.mark.parametrize(
    "uri",
    [
        "s3://weights/other/v1/model.safetensors.index.json",
        "s3://weights/testsv1/model.safetensors.index.json",
    ],
)
def test_s3_stage_requires_version_uri_under_configured_prefix(
    monkeypatch, tmp_path, refit_server, uri
):
    service, server_url = refit_server
    service.target.object_storage.uri = uri
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        with pytest.raises(RuntimeError, match="does not match the configured prefix"):
            trainer.stage_shard(
                version=WeightVersionRef("target-a"),
                tensor_iter=iter([[("weight", torch.tensor([1.0, 3.0]))]]),
            )
    finally:
        trainer.close()

    assert storage.objects == {}


def test_s3_stage_accepts_caller_uri_under_configured_prefix(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    uri = "s3://weights/tests/caller-owned/model.safetensors.index.json"
    service.target.object_storage.uri = uri
    trainer, _storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([1.0, 3.0]))]]),
        )
    finally:
        trainer.close()

    assert staged._staged.object_storage_uri == uri


def test_s3_publish_failure_keeps_handle_retryable(monkeypatch, tmp_path, refit_server):
    service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([4.0, 5.0]))]]),
        )
        encoded = {
            name: value.tobytes()
            for name, value in staged._staged.encoded_deltas.items()
        }
        storage.fail_next = True
        with pytest.raises(RuntimeError, match="injected upload failure"):
            staged.publish()
        assert trainer._runtime.method.current_base_version_id == "base-a"
        assert service.shards == []
        assert {
            name: value.tobytes()
            for name, value in staged._staged.encoded_deltas.items()
        } == encoded

        staged.publish()
        assert trainer._runtime.method.current_base_version_id == "target-a"
        assert staged._staged.encoded_deltas == {}
        assert staged._staged.checksums == {}
    finally:
        trainer.close()

    assert service.shards == []


def test_s3_index_publish_failure_keeps_handle_retryable(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([1.0, 2.0]))]]),
        )
        storage.fail_next = True
        with pytest.raises(RuntimeError, match="injected upload failure"):
            staged.publish()
        assert trainer._runtime.method.current_base_version_id == "base-a"
        assert staged._staged.candidate_snapshot

        staged.publish()
        assert trainer._runtime.method.current_base_version_id == "target-a"
    finally:
        trainer.close()


def test_s3_remote_index_failure_prevents_non_root_state_transition(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    trainer, _storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method
    method._rank = 1
    method._world_size = 2

    def all_gather(output, value, group=None):
        del group
        if isinstance(value, tuple):
            output[:] = [(0, 0), (1, 0)]
        else:
            output[:] = ["RuntimeError: injected upload failure", None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather)
    monkeypatch.setattr(
        torch.distributed, "gather_object", lambda *_args, **_kwargs: None
    )

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([1.0, 2.0]))]]),
        )
        with pytest.raises(RuntimeError, match="failed on rank 0"):
            staged.publish()
        assert method.current_base_version_id == "base-a"
        assert staged._staged.candidate_snapshot
    finally:
        trainer.close()


@pytest.mark.parametrize("provider", [ObjectStorageType.S3, ObjectStorageType.AZURE])
def test_storage_client_closes_when_publication_method_initialization_fails(
    monkeypatch, tmp_path, provider
):
    storage = _MemoryS3()
    scheme = "az" if provider is ObjectStorageType.AZURE else "s3"
    config = ObjectStorageConfig(
        storage_type=provider,
        uri_prefix=f"{scheme}://weights/tests",
        initial_base_version_id="base-a",
        seed_checkpoint_path=tmp_path / "launch",
    )
    monkeypatch.setattr(
        trainer_runtime_module,
        "make_tensor_reader",
        lambda _path: (lambda _name: None, None),
    )
    factory = "AzureBlobClient" if provider is ObjectStorageType.AZURE else "S3Client"
    monkeypatch.setattr(trainer_runtime_module, factory, lambda **_kwargs: storage)
    monkeypatch.setattr(
        trainer_runtime_module,
        "CanonicalDeltaPublicationMethod",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("init failed")),
    )

    with pytest.raises(RuntimeError, match="init failed"):
        trainer_runtime_module.TrainerRuntime.initialize(
            engine_context=None,
            device_id=None,
            agent_name=None,
            model_name="test/model",
            staging_mode=TrainerStagingMode.WRITE_TO_STORAGE,
            payload_format=WeightPayloadFormat.XOR_DELTA,
            worker_id="trainer-a",
            object_storage=config,
            process_group=None,
            service=lambda: object(),
            rpc_timeout_seconds=30,
        )

    assert storage.closed


def test_s3_processes_buckets_concurrently_and_uploads_one_shard(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "2")
    trainer, storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        {
            "a": torch.tensor([1.0, 2.0]),
            "b": torch.tensor([3.0, 4.0]),
        },
    )
    process_barrier = threading.Barrier(2)
    process_threads = set()
    process_bucket = trainer._runtime.method._process_delta_bucket
    save = safetensors.numpy.save
    save_calls = 0

    def track_process(bucket):
        process_threads.add(threading.get_ident())
        process_barrier.wait(timeout=5)
        return process_bucket(bucket)

    def track_save(*args, **kwargs):
        nonlocal save_calls
        save_calls += 1
        return save(*args, **kwargs)

    trainer._runtime.method._process_delta_bucket = track_process
    monkeypatch.setattr(safetensors.numpy, "save", track_save)
    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter(
                [
                    [("a", torch.tensor([2.0, 3.0]))],
                    [("b", torch.tensor([4.0, 5.0]))],
                ]
            ),
        )
        assert len(process_threads) == 2
        assert save_calls == 0
        staged.publish()
        assert save_calls == 1
    finally:
        trainer.close()

    filenames = sorted(
        uri.rsplit("/", 1)[-1]
        for uri in storage.objects
        if uri.endswith(".safetensors")
    )
    assert filenames == ["model-00000-of-00001.safetensors"]
    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    assert set(index["weight_map"]) == {"a", "b"}
    assert set(index["weight_map"].values()) == {filenames[0]}


def test_s3_preserves_framework_bucket_boundaries(monkeypatch, tmp_path, refit_server):
    _service, server_url = refit_server
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "1")
    trainer, _storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        {
            "a": torch.tensor([1.0]),
            "b": torch.tensor([2.0]),
            "c": torch.tensor([3.0]),
        },
    )
    buckets = [
        [
            ("a", torch.tensor([2.0])),
            ("b", torch.tensor([3.0])),
        ],
        [("c", torch.tensor([4.0]))],
    ]
    processed = []
    process_bucket = trainer._runtime.method._process_delta_bucket

    def track_process(bucket):
        processed.append(bucket)
        return process_bucket(bucket)

    trainer._runtime.method._process_delta_bucket = track_process
    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter(buckets),
        )
    finally:
        trainer.close()

    assert processed[0] is buckets[0]
    assert processed[1] is buckets[1]


def test_s3_exposes_local_metrics_after_publication(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    current = torch.tensor([1.0, 3.0])
    clock = iter([10.0, 12.0, 20.0, 23.0, 30.0, 34.0])
    gather_calls = 0
    all_gather = torch.distributed.all_gather_object

    def track_gather(output, value, group=None):
        nonlocal gather_calls
        gather_calls += 1
        return all_gather(output, value, group=group)

    monkeypatch.setattr(torch.distributed, "all_gather_object", track_gather)
    monkeypatch.setattr(
        canonical_delta_module,
        "perf_counter",
        lambda: next(clock),
    )
    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", current)]]),
        )
        expected_delta = torch.bitwise_xor(
            torch.tensor([1.0, 2.0]).view(torch.uint8),
            current.view(torch.uint8),
        )
        assert gather_calls == 0
        assert staged._staged.changed_bytes == int(torch.count_nonzero(expected_delta))
        assert staged._staged.total_bytes == current.numel() * current.element_size()
        assert staged._staged.wire_bytes == 0

        staged.publish()
        assert gather_calls == 2
        shard = next(
            data
            for uri, data in storage.objects.items()
            if uri.endswith(".safetensors")
        )
        assert staged._staged.wire_bytes == len(shard)

        assert trainer.pop_metrics() == {
            "changed_bytes": int(torch.count_nonzero(expected_delta)),
            "total_bytes": expected_delta.numel(),
            "wire_bytes": len(shard),
            "stage_delta_time": 2.0,
            "publish_object_storage_time": 3.0,
        }
        assert trainer.pop_metrics() == {}
    finally:
        trainer.close()


def test_s3_clean_update_still_publishes_root_index(
    monkeypatch, tmp_path, refit_server
):
    service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([1.0, 2.0]))]]),
        )
        assert staged._staged.encoded_deltas == {}
        assert staged._staged.checksums == {}
        assert staged._staged.wire_bytes == 0
        staged.publish()
        metrics = trainer.pop_metrics()
    finally:
        trainer.close()

    assert len(storage.objects) == 1
    assert service.shards == []
    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    assert index["weight_map"] == {}
    assert metrics["changed_bytes"] == 0
    assert metrics["total_bytes"] > 0
    assert metrics["wire_bytes"] == 0
    assert metrics["stage_delta_time"] >= 0
    assert metrics["publish_object_storage_time"] >= 0


@pytest.mark.parametrize("incremental", [False, True])
def test_s3_chains_from_published_base_and_keeps_previous_advertisement(
    monkeypatch, tmp_path, refit_server, incremental
):
    service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        first_bucket = [("weight", torch.tensor([1.0, 3.0]))]
        first_inputs = (
            {"tensors": first_bucket}
            if incremental
            else {"tensor_iter": iter([first_bucket])}
        )
        first = trainer.stage_shard(
            version=WeightVersionRef("target-a"), **first_inputs
        )
        first.publish()
        assert first._staged.encoded_deltas == {}
        assert first._staged.checksums == {}
        assert first._staged.candidate_snapshot == {}

        service.target = refit_pb2.WeightVersion(
            uid="target-b",
            model_name="test/model",
            payload_format=refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA,
            base_version_id="target-a",
            object_storage=refit_pb2.ObjectStorageSource(
                uri="s3://weights/tests/v2/model.safetensors.index.json",
                storage_type=refit_pb2.OBJECT_STORAGE_TYPE_S3,
            ),
            state=refit_pb2.WEIGHT_VERSION_STATE_STAGING,
        )
        second_bucket = [("weight", torch.tensor([2.0, 4.0]))]
        second_inputs = (
            {"tensors": second_bucket}
            if incremental
            else {"tensor_iter": iter([second_bucket])}
        )
        second = trainer.stage_shard(
            version=WeightVersionRef("target-b"), **second_inputs
        )
        second.publish()
        assert second._staged.encoded_deltas == {}
        assert second._staged.checksums == {}
        assert second._staged.candidate_snapshot == {}
        trainer.release_version(version=WeightVersionRef("target-a"))
        assert not hasattr(trainer._runtime.method, "published")
    finally:
        trainer.close()

    second_shard = next(
        data
        for uri, data in storage.objects.items()
        if "/v2/" in uri and uri.endswith(".safetensors")
    )
    encoded = safetensors.numpy.load(second_shard)["weight"]
    decoded = zstandard.ZstdDecompressor().decompress(encoded)
    expected = torch.bitwise_xor(
        torch.tensor([1.0, 3.0]).view(torch.uint8),
        torch.tensor([2.0, 4.0]).view(torch.uint8),
    )
    assert decoded == expected.numpy().tobytes()
    assert service.deleted_shards == []


def test_s3_release_keeps_canonical_advertisement(monkeypatch, tmp_path, refit_server):
    service, server_url = refit_server
    trainer, _storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([1.0, 3.0]))]]),
        ).publish()
        service.target = refit_pb2.WeightVersion(
            uid="target-b",
            model_name="test/model",
            payload_format=refit_pb2.WEIGHT_PAYLOAD_FORMAT_XOR_DELTA,
            base_version_id="target-a",
            object_storage=refit_pb2.ObjectStorageSource(
                uri="s3://weights/tests/v2/model.safetensors.index.json",
                storage_type=refit_pb2.OBJECT_STORAGE_TYPE_S3,
            ),
            state=refit_pb2.WEIGHT_VERSION_STATE_STAGING,
        )
        trainer.stage_shard(
            version=WeightVersionRef("target-b"),
            tensor_iter=iter([[("weight", torch.tensor([2.0, 4.0]))]]),
        ).publish()

        trainer.release_version(version=WeightVersionRef("target-a"))
        assert not hasattr(trainer._runtime.method, "published")
    finally:
        trainer.close()

    assert service.shards == []
    assert service.deleted_shards == []


def test_s3_propagates_tensor_processing_error(monkeypatch, tmp_path, refit_server):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    try:
        with pytest.raises(KeyError, match="missing"):
            trainer.stage_shard(
                version=WeightVersionRef("target-a"),
                tensor_iter=iter([[("missing", torch.tensor([1.0]))]]),
            )
    finally:
        trainer.close()

    assert storage.objects == {}


def test_object_storage_config_requires_storage_delta_pair(tmp_path):
    launch = tmp_path / "model.safetensors"
    _write_safetensors(launch, {"weight": torch.tensor([1.0])})
    object_storage = ObjectStorageConfig(
        storage_type=ObjectStorageType.S3,
        uri_prefix="s3://weights/tests",
        initial_base_version_id="base-a",
        seed_checkpoint_path=launch,
    )
    with pytest.raises(ValueError, match="WRITE_TO_STORAGE and XOR_DELTA"):
        ModelExpressTrainerClient.initialize(
            ModelExpressTrainerConfig(
                model_name="test/model",
                staging_mode=TrainerStagingMode.IN_PLACE,
                payload_format=WeightPayloadFormat.XOR_DELTA,
                object_storage=object_storage,
            )
        )


def test_object_storage_config_rejects_unsupported_provider(tmp_path):
    launch = tmp_path / "model.safetensors"
    _write_safetensors(launch, {"weight": torch.tensor([1.0])})

    with pytest.raises(ValueError, match="only S3 and Azure object storage"):
        ModelExpressTrainerClient.initialize(
            ModelExpressTrainerConfig(
                model_name="test/model",
                staging_mode=TrainerStagingMode.WRITE_TO_STORAGE,
                payload_format=WeightPayloadFormat.XOR_DELTA,
                object_storage=ObjectStorageConfig(
                    storage_type=ObjectStorageType.GCS,
                    uri_prefix="gs://weights/tests",
                    initial_base_version_id="base-a",
                    seed_checkpoint_path=launch,
                ),
            )
        )


@pytest.mark.parametrize("full", [False, True])
def test_s3_incremental_buckets_process_concurrently_and_publish_once(
    monkeypatch, tmp_path, refit_server, full
):
    service, server_url = refit_server
    if full:
        service.target.payload_format = (
            refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
        )
        service.target.ClearField("base_version_id")
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "2")
    seeds = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url, seeds)
    method = trainer._runtime.method
    entered = {name: threading.Event() for name in seeds}
    release = threading.Event()
    process_name = "_process_full_checkpoint_bucket" if full else "_process_delta_bucket"
    original = getattr(method, process_name)

    def process(bucket):
        entered[bucket[0][0]].set()
        assert release.wait(5), "bucket workers did not run concurrently"
        return original(bucket)

    monkeypatch.setattr(method, process_name, process)
    version = WeightVersionRef("target-a")
    try:
        staged = trainer.stage_shard(version=version, tensors=[])
        for name, tensor in seeds.items():
            bucket = [(name, tensor + 1)]
            handle = trainer.stage_shard(version=version, tensors=bucket)
            assert handle._staged is staged._staged
        assert all(event.wait(5) for event in entered.values())
        assert storage.objects == {}
        assert method.current_base_version_id == "base-a"
        release.set()
        staged.publish()
        staged.publish()
        assert method._stage_threadpool is None
        assert method.current_base_version_id == "target-a"
        assert len(storage.objects) == 2
        index = json.loads(
            storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
        )
        assert set(index["weight_map"]) == set(seeds)
        for name, filename in index["weight_map"].items():
            blob = storage.objects[f"s3://weights/tests/v1/{filename}"]
            if full:
                assert torch.equal(safetensors.torch.load(blob)[name], seeds[name] + 1)
            else:
                encoded = safetensors.numpy.load(blob)[name]
                delta = np.frombuffer(
                    zstandard.ZstdDecompressor().decompress(encoded), dtype=np.uint8
                )
                actual = np.bitwise_xor(seeds[name].view(torch.uint8).numpy(), delta)
                assert np.array_equal(
                    actual, (seeds[name] + 1).view(torch.uint8).numpy()
                )
    finally:
        release.set()
        trainer.close()


@pytest.mark.parametrize("full", [False, True])
def test_s3_incremental_rejects_another_version_without_changing_payload(
    monkeypatch, tmp_path, refit_server, full
):
    service, server_url = refit_server
    if full:
        service.target.payload_format = (
            refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
        )
        service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    expected = torch.tensor([3.0, 4.0])
    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"), tensors=[("weight", expected)]
        )
        with pytest.raises(RuntimeError, match="publish the staged canonical checkpoint"):
            trainer.stage_shard(
                version=WeightVersionRef("target-b"),
                tensors=[("weight", torch.tensor([5.0, 6.0]))],
            )
        staged.publish()
        index = json.loads(
            storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
        )
        shard = storage.objects[
            f"s3://weights/tests/v1/{index['weight_map']['weight']}"
        ]
        if full:
            actual = safetensors.torch.load(shard)["weight"].view(torch.uint8).numpy()
        else:
            encoded = safetensors.numpy.load(shard)["weight"]
            delta = np.frombuffer(
                zstandard.ZstdDecompressor().decompress(encoded), dtype=np.uint8
            )
            actual = np.bitwise_xor(
                torch.tensor([1.0, 2.0]).view(torch.uint8).numpy(), delta
            )
        assert np.array_equal(actual, expected.view(torch.uint8).numpy())
        assert trainer._runtime.method.current_base_version_id == "target-a"
    finally:
        trainer.close()


@pytest.mark.parametrize("full", [False, True])
def test_s3_incremental_publish_failure_keeps_complete_payload_retryable(
    monkeypatch, tmp_path, refit_server, full
):
    service, server_url = refit_server
    if full:
        service.target.payload_format = (
            refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
        )
        service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    version = WeightVersionRef("target-a")
    try:
        staged = trainer.stage_shard(
            version=version, tensors=[("weight", torch.tensor([3.0, 4.0]))]
        )
        storage.fail_next = True
        with pytest.raises(RuntimeError, match="injected upload failure"):
            staged.publish()
        assert trainer._runtime.method.current_base_version_id == "base-a"
        staged.publish()
        assert trainer._runtime.method.current_base_version_id == "target-a"
        assert len(storage.objects) == 2
    finally:
        trainer.close()


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("during_submission", [False, True])
def test_s3_incremental_processing_failure_cannot_publish_partial_weights(
    monkeypatch, tmp_path, refit_server, full, during_submission
):
    service, server_url = refit_server
    if full:
        service.target.payload_format = (
            refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
        )
        service.target.ClearField("base_version_id")
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "1")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method

    def fail(_bucket):
        raise RuntimeError("bucket encoding failed")

    monkeypatch.setattr(
        method, "_process_full_checkpoint_bucket" if full else "_process_delta_bucket", fail
    )
    try:
        staged = trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensors=[("weight", torch.tensor([3.0, 4.0]))],
        )
        if during_submission:
            with pytest.raises(RuntimeError, match="bucket encoding failed"):
                trainer.stage_shard(
                    version=WeightVersionRef("target-a"),
                    tensors=[("weight", torch.tensor([5.0, 6.0]))],
                )
        for _ in range(2):
            with pytest.raises(RuntimeError, match="bucket encoding failed"):
                staged.publish()
        assert storage.objects == {}
        assert method.current_base_version_id == "base-a"
        assert method._stage_threadpool is None
    finally:
        trainer.close()


def test_s3_incremental_buckets_backpressure_the_producer(
    monkeypatch, tmp_path, refit_server
):
    _service, server_url = refit_server
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "1")
    seeds = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    trainer, _storage = _trainer(monkeypatch, tmp_path, server_url, seeds)
    method = trainer._runtime.method
    release = threading.Event()
    second_submitted = threading.Event()
    process_bucket = method._process_delta_bucket

    def process(bucket):
        assert release.wait(5), "test failed to release bucket processing"
        return process_bucket(bucket)

    monkeypatch.setattr(method, "_process_delta_bucket", process)
    version = WeightVersionRef("target-a")
    try:
        staged = trainer.stage_shard(version=version, tensors=[])
        trainer.stage_shard(version=version, tensors=[("a", torch.tensor([3.0]))])
        submit = method._stage_threadpool.submit

        def observe_submit(*args, **kwargs):
            future = submit(*args, **kwargs)
            second_submitted.set()
            return future

        monkeypatch.setattr(method._stage_threadpool, "submit", observe_submit)
        with futures.ThreadPoolExecutor(max_workers=1) as producer:
            pending = producer.submit(
                trainer.stage_shard,
                version=version,
                tensors=[("b", torch.tensor([4.0]))],
            )
            try:
                assert second_submitted.wait(5)
                assert not pending.done()
            finally:
                release.set()
            pending.result(timeout=5)
        staged.publish()
    finally:
        release.set()
        trainer.close()


@pytest.mark.parametrize("full", [False, True])
def test_s3_failed_iterator_can_retry_the_complete_stream(
    monkeypatch, tmp_path, refit_server, full
):
    service, server_url = refit_server
    if full:
        service.target.payload_format = (
            refit_pb2.WEIGHT_PAYLOAD_FORMAT_FULL_HF_CHECKPOINT
        )
        service.target.ClearField("base_version_id")
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)

    def broken():
        yield [("weight", torch.tensor([3.0, 4.0]))]
        raise RuntimeError("gather failed")

    try:
        with pytest.raises(RuntimeError, match="gather failed"):
            trainer.stage_shard(
                version=WeightVersionRef("target-a"), tensor_iter=broken()
            )
        assert storage.objects == {}
        assert trainer._runtime.method._stage_threadpool is None
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("weight", torch.tensor([5.0, 6.0]))]]),
        ).publish()
        assert trainer._runtime.method.current_base_version_id == "target-a"
        assert len(storage.objects) == 2
        shard = next(
            data
            for uri, data in storage.objects.items()
            if uri.endswith(".safetensors")
        )
        expected = torch.tensor([5.0, 6.0])
        if full:
            assert torch.equal(safetensors.torch.load(shard)["weight"], expected)
        else:
            encoded = safetensors.numpy.load(shard)["weight"]
            delta = np.frombuffer(
                zstandard.ZstdDecompressor().decompress(encoded), dtype=np.uint8
            )
            actual = np.bitwise_xor(
                torch.tensor([1.0, 2.0]).view(torch.uint8).numpy(), delta
            )
            assert np.array_equal(actual, expected.view(torch.uint8).numpy())
    finally:
        trainer.close()


@pytest.mark.parametrize("incremental", [False, True])
def test_s3_rank_without_tensors_still_publishes(
    monkeypatch, tmp_path, refit_server, incremental
):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url, prepare_base=False)
    inputs = {"tensors": []} if incremental else {"tensor_iter": iter([])}
    try:
        staged = trainer.stage_shard(version=WeightVersionRef("target-a"), **inputs)
        staged.publish()
        index = json.loads(
            storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
        )
        assert index["weight_map"] == {}
        assert len(storage.objects) == 1
        assert trainer._runtime.method.current_base_version_id == "target-a"
    finally:
        trainer.close()


@pytest.mark.parametrize("both", [False, True])
def test_s3_staging_requires_exactly_one_input_form(
    monkeypatch, tmp_path, refit_server, both
):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    try:
        inputs = {"tensors": [], "tensor_iter": iter([])} if both else {}
        with pytest.raises(
            ValueError, match="either tensor_iter or a tensor bucket"
        ):
            trainer.stage_shard(version=WeightVersionRef("target-a"), **inputs)
        assert storage.objects == {}
    finally:
        trainer.close()


def test_s3_close_discards_unpublished_bucket_work(monkeypatch, tmp_path, refit_server):
    _service, server_url = refit_server
    trainer, storage = _trainer(monkeypatch, tmp_path, server_url)
    method = trainer._runtime.method
    trainer.stage_shard(
        version=WeightVersionRef("target-a"),
        tensors=[("weight", torch.tensor([3.0, 4.0]))],
    )
    trainer.close()
    assert storage.closed and storage.objects == {}
    assert method._stage_threadpool is None and not method._stage_futures
    assert method._staged is None and method.snapshot == {}


def test_untied_lm_head_is_published(monkeypatch, tmp_path, refit_server):
    _service, server_url = refit_server
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
    trainer, storage = _trainer(
        monkeypatch,
        tmp_path,
        server_url,
        {"lm_head.weight": torch.tensor([1.0, 2.0])},
    )

    try:
        trainer.stage_shard(
            version=WeightVersionRef("target-a"),
            tensor_iter=iter([[("lm_head.weight", torch.tensor([3.0, 4.0]))]]),
        ).publish()
    finally:
        trainer.close()

    index = json.loads(
        storage.objects["s3://weights/tests/v1/model.safetensors.index.json"]
    )
    assert list(index["weight_map"]) == ["lm_head.weight"]
