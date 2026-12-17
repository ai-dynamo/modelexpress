# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import grpc
import pytest
import torch

from modelexpress_rl import ModelExpressTrainerClient, WeightVersionRef
from modelexpress_rl.inference.source import TrainerSourceResolver
from modelexpress_rl.refit.buffered_pull import (
    BUFFERED_HEADER_BYTES,
    PublishedSlot,
    SlotManifest,
    bucket_notification,
    decode_bucket_notification,
)
from modelexpress_rl.refit.reshard.rendezvous import (
    decode_shard_table,
    decode_stable_manifest,
)
from modelexpress_rl.train.engines.buffered import (
    BufferedPublication,
    BufferedSlotAdapter,
)
from modelexpress_rl.train.resources import _TrainerResources


class _Source:
    def __init__(self, buffers, readers=((None, 0, "target"),)):
        self.buffers = buffers
        self.readers = frozenset(readers)

    def subscribe(self, *, on_bucket, on_finish):
        self.on_bucket = on_bucket
        self.on_finish = on_finish


class _Manager:
    agent_name = "trainer-r0"
    listen_port = 19000

    def __init__(self):
        self.registrations = []

    @property
    def nixl_metadata(self):
        return b"registered-metadata" if self.registrations else b""

    def deregister_tensors(self, names):
        self.retired = names

    def register_additional_tensors(self, tensors):
        self.registrations.append(tensors.copy())
        return self.nixl_metadata


class _HostBuffer(torch.Tensor):
    """A CPU buffer for exercising the manifest without a CUDA allocator."""

    def is_pinned(self, device=None):
        return True


@pytest.fixture
def buffered_client(monkeypatch):
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "123")
    monkeypatch.setenv("MX_RESHARD_PUBLISH_DIGEST", "0")
    manager = _Manager()
    resources = MagicMock(manager=manager, worker_endpoint="trainer:19001")
    monkeypatch.setattr(
        "modelexpress_rl.train.engines.buffered.trainer._allocate_header",
        lambda: torch.empty(BUFFERED_HEADER_BYTES, dtype=torch.uint8).as_subclass(_HostBuffer),
    )
    monkeypatch.setenv("MX_WORKER_HOST", "trainer")
    monkeypatch.setattr(_TrainerResources, "initialize", lambda **_: resources)
    monkeypatch.setattr(ModelExpressTrainerClient, "_register_worker", lambda _: None)
    client = ModelExpressTrainerClient.initialize(
        ModelExpressTrainerClient.Config(
            model_name="test/model", device_id=0, worker_id="trainer-r0", buffered_slots=True
        )
    )
    client._channel = MagicMock()
    client._stub = MagicMock()
    version = client._stub.GetWeightVersion.return_value.version
    version.trainer_mesh_generation = 1
    version.trainer_mesh_id = "mesh"
    mesh = client._stub.GetTrainerMesh.return_value.mesh
    mesh.mesh_id = "mesh"
    mesh.generation = 1
    mesh.workers = {"trainer-r0": SimpleNamespace(logical_shard_id="local")}
    resources.manifest_service.publish_metadata.return_value = "trainer:19001"
    resources.manifest_service.endpoint = "trainer:19001"
    try:
        yield client, resources
    finally:
        client.close()


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setattr(BufferedPublication, "start", MagicMock())
    monkeypatch.setattr(BufferedPublication, "wait_drained", MagicMock())
    return BufferedPublication


def test_buffered_client_publishes_stable_slots_without_model_tensors(
    buffered_client, stream
):
    client, resources = buffered_client
    manager = resources.manager
    slot = torch.ones(17, dtype=torch.uint8).as_subclass(_HostBuffer)
    source = _Source([slot])
    client.bind_tensors(source)
    header = client._runtime._headers[0]
    assert isinstance(client._runtime.method._adapter, BufferedSlotAdapter)
    stale = None
    for version in (WeightVersionRef("v1"), WeightVersionRef("v2")):
        client.publish_version(version=version)
        if stale is not None:
            with pytest.raises(RuntimeError, match="no active publication"):
                stale(source.readers, lambda _: pytest.fail("stale producer ran"))
        stale = source.on_bucket
        metadata = resources.manifest_service.publish_metadata.call_args.kwargs[
            "metadata"
        ]
        assert "tensors" not in json.loads(metadata.data)
        assert decode_stable_manifest(metadata.data) == SlotManifest(
            manager.nixl_metadata,
            manager.agent_name,
            "trainer:19000",
            [PublishedSlot("0", 0, slot.data_ptr(), slot.nbytes, header.data_ptr())],
        )
        source.on_finish()
        with pytest.raises(ValueError, match="not active"):
            client.release_version(version=WeightVersionRef("wrong"))
        client.release_version(version=version)
    client._stub.GetTrainerMesh.assert_called_once()
    assert len(manager.registrations) == 1
    stub = MagicMock()
    stub.GetTrainerShardMetadata.return_value = SimpleNamespace(
        metadata=metadata.data, metadata_digest=metadata.digest
    )
    resolver = TrainerSourceResolver(service=MagicMock(), rpc_timeout_seconds=1)
    assert resolver._fetch_stable_metadata(
        stub,
        SimpleNamespace(stable_metadata_digest=metadata.digest),
        {"manifest_fetch_s": 0},
    ) == (metadata.data, {})


def test_rebind_routes_each_version_to_its_current_producer(buffered_client, stream):
    client, resources = buffered_client
    slots = [torch.zeros(8, dtype=torch.uint8).as_subclass(_HostBuffer)]
    first, second = _Source(slots), _Source(slots)

    for source, uid, value in [(first, "v1", 1), (second, "v2", 2)]:
        client.bind_tensors(source)
        version = WeightVersionRef(uid)
        client.publish_version(version=version)

        def pack(buffer):
            return {"weight": buffer.fill_(value)}

        if source is second:
            with pytest.raises(RuntimeError, match="no active publication"):
                first.on_bucket(first.readers, pack)
            assert slots[0].tolist() == [1] * 8
        source.on_bucket(source.readers, pack)
        assert slots[0].tolist() == [value] * 8
        source.on_finish()
        client.release_version(version=version)

    assert len(resources.manager.registrations) == 1
    assert client._stub.CreateWeightVersionShard.call_count == 2
    assert client._stub.DeleteWeightVersionShard.call_count == 2


def test_buffered_binding_requires_readers(buffered_client):
    client, resources = buffered_client
    with pytest.raises(ValueError, match="reader"):
        client.bind_tensors(_Source([torch.empty(8, dtype=torch.uint8)], readers=()))
    assert not resources.manager.registrations


def test_rebind_reuses_slots_and_requires_fresh_mesh_for_moved_buffers(
    buffered_client, stream
):
    client, resources = buffered_client
    manager = resources.manager
    first = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    binding = client.bind_tensors(first)
    second = _Source(first.buffers)
    assert client.bind_tensors(second) == binding
    assert len(manager.registrations) == 1
    version = WeightVersionRef("v1")
    client.publish_version(version=version)
    moved = _Source([first.buffers[0].clone()])
    with pytest.raises(RuntimeError, match="before rebinding"):
        client.bind_tensors(moved)
    second.on_finish()
    client.release_version(version=version)

    assert client.bind_tensors(moved) == binding
    assert manager.retired and len(manager.registrations) == 2
    version = WeightVersionRef("v2")
    with pytest.raises(RuntimeError, match="new mesh or generation"):
        client.publish_version(version=version)
    client._stub.GetWeightVersion.return_value.version.trainer_mesh_generation = 2
    client._stub.GetTrainerMesh.return_value.mesh.generation = 2
    client.publish_version(version=version)
    moved.on_finish()
    client.release_version(version=version)
    larger = _Source([torch.ones(16, dtype=torch.uint8).as_subclass(_HostBuffer)])
    assert client.bind_tensors(larger).logical_shard_id != binding.logical_shard_id
    draft = _Source(larger.buffers, {("a:1", 0, "draft")})
    assert client.bind_tensors(draft) != binding
    assert client._runtime._readers == {"a:1/draft/0"}


def test_failed_rebind_blocks_publication_until_retry(buffered_client, stream):
    client, resources = buffered_client
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    client.bind_tensors(source)
    replacement = _Source([source.buffers[0].clone()])
    register = resources.manager.register_additional_tensors
    resources.manager.register_additional_tensors = MagicMock(
        side_effect=RuntimeError("registration failed")
    )
    with pytest.raises(RuntimeError, match="registration failed"):
        client.bind_tensors(replacement)
    with pytest.raises(RuntimeError, match="must succeed"):
        client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_not_called()
    resources.manager.register_additional_tensors = register
    client.bind_tensors(replacement)
    assert client._runtime._source is replacement


def test_first_bucket_can_arrive_during_subscription(buffered_client, stream):
    client, _ = buffered_client
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])

    def subscribe(*, on_bucket, on_finish):
        on_bucket(source.readers, lambda slot: {"w": slot})
        on_finish()

    source.subscribe = subscribe
    client.bind_tensors(source)
    version = WeightVersionRef("v1")
    client.publish_version(version=version)
    stream.start.assert_called_once()
    client.release_version(version=version)


def test_failed_subscription_does_not_advertise_or_start_stream(
    buffered_client, stream, monkeypatch
):
    monkeypatch.setenv("MX_RESHARD_PUBLISH_DIGEST", "1")
    client, resources = buffered_client
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    source.subscribe = MagicMock(side_effect=RuntimeError("subscription failed"))
    client.bind_tensors(source)
    source.subscribe.assert_not_called()
    with pytest.raises(RuntimeError, match="subscription failed"):
        client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_not_called()
    client._stub.CreateWeightVersionShard.assert_not_called()
    assert client._runtime._publication is None
    resources.manifest_service.publish_version_metadata.assert_called_once()
    resources.manifest_service.release_version_metadata.assert_called_once_with(
        version_id="v1", logical_shard_id=client._runtime.method.logical_shard_id
    )


def test_invalid_buffered_publication_is_not_advertised(buffered_client):
    client, resources = buffered_client
    slot = torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)
    source = _Source([slot])
    client.bind_tensors(source)
    client._runtime._headers.clear()
    with pytest.raises(ValueError, match="registered header"):
        client.publish_version(version=WeightVersionRef("v1"))
    client._stub.CreateWeightVersionShard.assert_not_called()
    assert client._runtime._publication is None


@pytest.mark.parametrize("offset", [0, 4, 8])
def test_only_same_slot_can_share_storage(buffered_client, stream, offset):
    client, resources = buffered_client
    storage = torch.ones(16, dtype=torch.uint8).as_subclass(_HostBuffer)
    source = _Source([storage[:8], storage[offset : offset + 8]], {(None, 0, "target"), (None, 1, "target")})
    if offset == 8:
        client.bind_tensors(source)
        client.publish_version(version=WeightVersionRef("v1"))
        source.on_finish()
        client.release_version(version=WeightVersionRef("v1"))
    else:
        with pytest.raises(ValueError, match="overlap"):
            client.bind_tensors(source)
        stream.start.assert_not_called()
        client._stub.CreateWeightVersionShard.assert_not_called()


def test_buffered_mesh_rejects_replicas_before_subscription(buffered_client, stream):
    client, _ = buffered_client
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    binding = client.bind_tensors(source)
    mesh = client._stub.GetTrainerMesh.return_value.mesh
    mesh.workers = {"trainer-r0": binding, "trainer-r1": binding}
    with pytest.raises(ValueError, match="buffered.*replica"):
        client.publish_version(version=WeightVersionRef("v1"))
    assert not hasattr(source, "on_bucket")
    client._stub.CreateWeightVersionShard.assert_not_called()


@pytest.mark.parametrize("ambiguous", [False, True])
@pytest.mark.parametrize("times_out", [False, True])
def test_failed_publication_waits_for_running_pack(buffered_client, ambiguous, times_out):
    client, resources = buffered_client
    resources.manager.receive_notifications = lambda: {}
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    client.bind_tensors(source)
    version = WeightVersionRef("v1")
    if times_out:
        client._runtime._timeout = 0.05
    subscribed, packing, resume = Event(), Event(), Event()

    def pack(slot):
        packing.set()
        assert resume.wait(5)
        return {"weight": slot}

    def reject(*args, **kwargs):
        subscribed.set()
        assert packing.wait(5)
        error = grpc.RpcError()
        error.code = lambda: (
            grpc.StatusCode.UNAVAILABLE if ambiguous else grpc.StatusCode.INVALID_ARGUMENT
        )
        raise error

    def publish_and_cleanup():
        if times_out and not ambiguous:
            client.publish_version(version=version)
            return
        with pytest.raises(grpc.RpcError):
            client.publish_version(version=version)
        client.release_version(version=version)

    client._stub.CreateWeightVersionShard.side_effect = reject
    client._stub.ListWeightVersionShards.return_value.shards = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        cleanup = pool.submit(publish_and_cleanup)
        assert subscribed.wait(5)
        publication = client._runtime._publication
        producer = pool.submit(source.on_bucket, source.readers, pack)
        try:
            with publication._condition:
                assert publication._condition.wait_for(lambda: publication._cancelled, 5)
            if times_out:
                with pytest.raises(TimeoutError, match="pack") as exc:
                    cleanup.result(timeout=2)
                if not ambiguous:
                    assert isinstance(exc.value.__context__, grpc.RpcError)
                assert client._runtime._publication is publication
                with pytest.raises(RuntimeError, match="before rebinding"):
                    client.bind_tensors(source)
            else:
                assert not cleanup.done()
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            producer.result(timeout=5)
        if times_out:
            client.release_version(version=version)
        else:
            cleanup.result(timeout=5)
    assert client._runtime._publication is None


def test_cancel_wakes_producer_waiting_for_a_busy_slot():
    readers = frozenset({"0"})
    publication = BufferedPublication(
        version_id="v1", slots=1, readers=readers,
        headers={0: torch.empty(16, dtype=torch.uint8)},
    )
    publication.publish(0, b"header", readers=readers)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(publication.wait_reusable, 0, timeout=5)
        assert publication.cancel_if_unopened(timeout=0)
        with pytest.raises(RuntimeError, match="cancelled"):
            waiting.result(timeout=2)


def test_ambiguous_advertisement_requires_confirmed_absence(buffered_client):
    client, resources = buffered_client
    resources.manager.receive_notifications = lambda: {}
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    client.bind_tensors(source)
    version = WeightVersionRef("v1")
    error = grpc.RpcError()
    error.code = lambda: grpc.StatusCode.UNAVAILABLE
    create = client._stub.CreateWeightVersionShard
    create.side_effect = error
    with pytest.raises(grpc.RpcError):
        client.publish_version(version=version)

    listing = client._stub.ListWeightVersionShards
    listing.side_effect = error
    with pytest.raises(grpc.RpcError):
        client.release_version(version=version)
    listing.side_effect = None
    listing.return_value.shards = [create.call_args.args[0].shard]
    with pytest.raises(RuntimeError, match="finish publication"):
        client.release_version(version=version)
    listing.return_value.shards = []
    client.release_version(version=version)
    assert client._runtime._publication is None
    assert not client._runtime.method.published
    client._stub.DeleteWeightVersionShard.assert_not_called()


def test_rejected_advertisement_can_retry_without_leaking_a_stream(buffered_client, stream):
    client, resources = buffered_client
    source = _Source([torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)])
    client.bind_tensors(source)
    version = WeightVersionRef("v1")
    error = grpc.RpcError()
    error.code = lambda: grpc.StatusCode.FAILED_PRECONDITION
    client._stub.CreateWeightVersionShard.side_effect = [error, None]
    with pytest.raises(grpc.RpcError):
        client.publish_version(version=version)
    client.release_version(version=version)
    stream.start.assert_not_called()
    assert client._runtime._publication is None
    assert not client._runtime.method.published
    client.publish_version(version=version)
    stream.start.assert_called_once_with(resources.manager, timeout=123)
    assert len(client._runtime.method.published["v1"]) == 1
    client.release_version(version=version)


def test_staging_failure_allows_retry_but_advertisement_failure_keeps_fence(
    buffered_client,
    stream,
):
    client, resources = buffered_client
    slot = torch.ones(8, dtype=torch.uint8).as_subclass(_HostBuffer)
    source = _Source([slot])
    manager = resources.manager
    register = manager.register_additional_tensors
    manager.register_additional_tensors = MagicMock(
        side_effect=RuntimeError("registration failed")
    )
    with pytest.raises(RuntimeError, match="registration failed"):
        client.bind_tensors(source)
    stream.start.assert_not_called()
    assert client._runtime._publication is None
    manager.register_additional_tensors = register
    client.bind_tensors(source)
    client._stub.GetWeightVersion.side_effect = TimeoutError("lookup failed")
    with pytest.raises(TimeoutError, match="lookup failed"):
        client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_not_called()
    assert client._runtime._publication is None
    client._stub.GetWeightVersion.side_effect = None
    client._stub.CreateWeightVersionShard.side_effect = TimeoutError("unknown outcome")
    with pytest.raises(TimeoutError, match="unknown outcome"):
        client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_called_once()
    assert client._runtime._publication.version_id == "v1"


@pytest.mark.parametrize("checksum, strided", [(False, False), (False, True), (True, False)])
def test_client_packs_into_registered_slots_and_encodes_views(buffered_client, checksum, strided):
    client, resources = buffered_client
    slots = [
        torch.empty(16, dtype=torch.uint8).as_subclass(_HostBuffer) for _ in range(2)
    ]
    readers = frozenset({"a:1/0", "b:1/0"})
    incoming = [bucket_notification("v1", reader, "open", reader) for reader in readers]
    received = []

    def on_notification(agent, raw):
        version, session, kind, *payload = decode_bucket_notification(raw)
        if kind == "ready":
            slot, sequence, size = payload
            header = client._runtime._headers[slot][:size].numpy().tobytes()
            received.append((slot, header))
            incoming.append(bucket_notification(version, session, "ack", session, sequence))

    manager = resources.manager
    manager.has_remote_metadata = lambda agent: True
    manager.receive_notifications = lambda: {
        "agent": [incoming.pop()] if incoming else []
    }
    manager.send_notification = on_notification
    readers = frozenset({("a:1", 0, "target"), ("b:1", 0, "target")})
    source = _Source(slots, readers)
    client.bind_tensors(source)
    client.publish_version(version=WeightVersionRef("v1"))
    def fail_pack(_):
        raise RuntimeError("packing failed")

    with pytest.raises(RuntimeError, match="packing failed"):
        source.on_bucket(readers, fail_pack)
    with pytest.raises(ValueError, match="current buffer"):
        source.on_bucket(readers, pack=lambda _: {"other": slots[1]})

    def pack(buffer):
        weight = buffer.view(torch.float32).view(2, 2)
        return {"w": weight.t() if strided else weight}

    for _ in range(3):
        source.on_bucket(readers, checksum=checksum, pack=pack)
    source.on_finish()
    client.release_version(version=WeightVersionRef("v1"))

    assert sorted(index for index, _ in received) == [0, 0, 0, 0, 1, 1]
    for index, header in received:
        (tensor,) = decode_shard_table(header)
        assert tensor.full_shape == (2, 2)
        schema = "buffered_bucket.v1" if checksum or strided else "shard_table.v2"
        assert json.loads(header)["schema"] == f"mx.reshard.{schema}"
        assert tensor.shards[0].stride == ((1, 2) if strided else None)
        assert bool(tensor.shards[0].digest) == checksum
        assert tensor.dtype == "torch.float32"
        assert tensor.shards[0].addr == slots[index].data_ptr()
        assert tensor.shards[0].agent_name == manager.agent_name
        assert tensor.shards[0].memory_type == "DRAM"
