# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import grpc
import pytest
import torch

from modelexpress_rl import ModelExpressTrainerClient, WeightVersionRef
from modelexpress_rl.inference.source import TrainerSourceResolver
from modelexpress_rl.refit.buffered.protocol import (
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
from modelexpress_rl.train.engines.buffered import BufferedPublication
from modelexpress_rl.train.resources import _TrainerResources


def _host_buffer(size=8):
    return torch.ones(size, dtype=torch.uint8).as_subclass(_HostBuffer)


class _Source:
    def __init__(self, buffers=None, readers=((None, 0, "target"),)):
        self.buffers = [_host_buffer()] if buffers is None else buffers
        self.readers = frozenset(readers)

    def subscribe(self, *, on_bucket, on_finish):
        self.on_bucket = on_bucket
        self.on_finish = on_finish


class _HostBuffer(torch.Tensor):
    """A CPU buffer for exercising the manifest without a CUDA allocator."""

    def is_pinned(self, device=None):
        return True


@pytest.fixture
def buffered_client(monkeypatch):
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "123")
    monkeypatch.setenv("MX_RESHARD_PUBLISH_DIGEST", "0")
    manager = MagicMock(
        agent_name="trainer-r0", listen_port=19000, nixl_metadata=b"registered-metadata"
    )
    manager.receive_notifications.return_value = {}
    resources = MagicMock(manager=manager, worker_endpoint="trainer:19001")
    monkeypatch.setattr(
        "modelexpress_rl.train.engines.buffered.trainer._allocate_header",
        lambda: _host_buffer(BUFFERED_HEADER_BYTES),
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
    slot = _host_buffer(17)
    source = _Source([slot])
    client.bind_tensors(source)
    header = client._runtime._bound_tensors.headers[0]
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
    manager.register_additional_tensors.assert_called_once()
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
    slots = [_host_buffer()]
    first, second = _Source(slots), _Source(slots)

    for source, uid, value in [(first, "v1", 1), (second, "v2", 2)]:
        client.bind_tensors(source)
        version = WeightVersionRef(uid)
        client.publish_version(version=version)

        def pack(buffer, value=value):
            return {"weight": buffer.fill_(value)}

        if source is second:
            with pytest.raises(RuntimeError, match="no active publication"):
                first.on_bucket(first.readers, pack)
            assert slots[0].tolist() == [1] * 8
        source.on_bucket(source.readers, pack)
        assert slots[0].tolist() == [value] * 8
        source.on_finish()
        client.release_version(version=version)

    resources.manager.register_additional_tensors.assert_called_once()
    assert client._stub.CreateWeightVersionShard.call_count == 2
    assert client._stub.DeleteWeightVersionShard.call_count == 2


def test_buffered_binding_requires_readers(buffered_client):
    client, resources = buffered_client
    with pytest.raises(ValueError, match="reader"):
        client.bind_tensors(_Source(readers=()))
    resources.manager.register_additional_tensors.assert_not_called()


def test_rebind_reuses_slots_and_requires_fresh_mesh_for_moved_buffers(
    buffered_client, stream
):
    client, resources = buffered_client
    manager = resources.manager
    first = _Source()
    binding = client.bind_tensors(first)
    second = _Source(first.buffers)
    assert client.bind_tensors(second) == binding
    manager.register_additional_tensors.assert_called_once()
    version = WeightVersionRef("v1")
    client.publish_version(version=version)
    moved = _Source([first.buffers[0].clone()])
    with pytest.raises(RuntimeError, match="before rebinding"):
        client.bind_tensors(moved)
    second.on_finish()
    client.release_version(version=version)

    assert client.bind_tensors(moved) == binding
    manager.deregister_tensors.assert_called_once()
    assert manager.register_additional_tensors.call_count == 2
    version = WeightVersionRef("v2")
    with pytest.raises(RuntimeError, match="new mesh or generation"):
        client.publish_version(version=version)
    client._stub.GetWeightVersion.return_value.version.trainer_mesh_generation = 2
    client._stub.GetTrainerMesh.return_value.mesh.generation = 2
    client.publish_version(version=version)
    moved.on_finish()
    client.release_version(version=version)
    larger = _Source([_host_buffer(16)])
    assert client.bind_tensors(larger).logical_shard_id != binding.logical_shard_id


@pytest.mark.parametrize(
    "role, expected",
    [("target", {"a:1/0", "b:1/0"}), ("draft", {"a:1/draft/0", "b:1/draft/0"})],
)
def test_reader_change_reuses_physical_registration(buffered_client, stream, role, expected):
    client, resources = buffered_client
    slot = _host_buffer()
    original = client.bind_tensors(_Source([slot]))
    readers = {("a:1", 0, role), ("b:1", 0, role)}
    source = _Source([slot], readers)
    assert client.bind_tensors(source) != original
    resources.manager.register_additional_tensors.assert_called_once()
    version = WeightVersionRef("v1")
    client.publish_version(version=version)
    metadata = resources.manifest_service.publish_metadata.call_args.kwargs["metadata"]
    slots = decode_stable_manifest(metadata.data).slots
    assert {s.reader_id for s in slots} == expected
    assert {s.addr for s in slots} == {slot.data_ptr()}
    assert len({s.header_addr for s in slots}) == 1
    source.on_finish()
    client.release_version(version=version)


@pytest.mark.parametrize("damage", ["resize", "missing_header"])
def test_invalid_registration_is_not_advertised(buffered_client, stream, damage):
    client, _ = buffered_client
    source = _Source()
    client.bind_tensors(source)
    if damage == "resize":
        source.buffers[0].resize_(4)
        message = "registered buffer changed"
    else:
        client._runtime._bound_tensors.headers.clear()
        message = "registered header"
    with pytest.raises(ValueError, match=message):
        client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_not_called()
    client._stub.CreateWeightVersionShard.assert_not_called()


@pytest.mark.parametrize("rebind", [False, True])
def test_failed_registration_allows_retry(buffered_client, stream, rebind):
    client, resources = buffered_client
    if rebind:
        client.bind_tensors(_Source())
    source = _Source()
    register = resources.manager.register_additional_tensors
    register.side_effect = RuntimeError("registration failed")
    with pytest.raises(RuntimeError, match="registration failed"):
        client.bind_tensors(source)
    if rebind:
        with pytest.raises(RuntimeError, match="must succeed"):
            client.publish_version(version=WeightVersionRef("v1"))
    stream.start.assert_not_called()
    register.side_effect = None
    client.bind_tensors(source)
    client.publish_version(version=WeightVersionRef("v1"))
    source.on_finish()
    client.release_version(version=WeightVersionRef("v1"))


def test_first_bucket_can_arrive_during_subscription(buffered_client, stream):
    client, _ = buffered_client
    source = _Source()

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
    source = _Source()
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


def test_blocked_close_keeps_trainer_alive(buffered_client, stream):
    client, resources = buffered_client
    client.bind_tensors(_Source())
    client.publish_version(version=WeightVersionRef("v1"))
    stream.wait_drained.side_effect = TimeoutError("still has readers")
    with pytest.raises(TimeoutError, match="still has readers"):
        client.close()
    assert not client._registration_stop.is_set()
    client._channel.close.assert_not_called()
    resources.close.assert_not_called()

    stream.wait_drained.reset_mock(side_effect=True)
    client.close()
    stream.wait_drained.assert_called()
    resources.close.assert_called_once()


@pytest.mark.parametrize("offset", [0, 4, 8])
def test_only_same_slot_can_share_storage(buffered_client, stream, offset):
    client, resources = buffered_client
    storage = _host_buffer(16)
    source = _Source([storage[:8], storage[offset : offset + 8]], {(None, 0, "target"), (None, 1, "target")})
    if offset == 8:
        client.bind_tensors(source)
        regions = resources.manager.register_additional_tensors.call_args.args[0]
        assert sorted(t.nbytes for t in regions.values()) == [
            16, BUFFERED_HEADER_BYTES, BUFFERED_HEADER_BYTES
        ]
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
    source = _Source()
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
    client, _ = buffered_client
    source = _Source()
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
    client, _ = buffered_client
    client.bind_tensors(_Source())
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
    client.bind_tensors(_Source())
    version = WeightVersionRef("v1")
    error = grpc.RpcError()
    error.code = lambda: grpc.StatusCode.FAILED_PRECONDITION
    client._stub.CreateWeightVersionShard.side_effect = [error, None]
    with pytest.raises(grpc.RpcError):
        client.publish_version(version=version)
    client.release_version(version=version)
    stream.start.assert_not_called()
    client.publish_version(version=version)
    stream.start.assert_called_once_with(resources.manager, timeout=123)
    client.release_version(version=version)


def test_lookup_failure_allows_retry_but_advertisement_timeout_keeps_fence(
    buffered_client, stream
):
    client, _ = buffered_client
    client.bind_tensors(_Source())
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
    slots = [_host_buffer(16), _host_buffer(16)]
    readers = frozenset({"a:1/0", "b:1/0"})
    incoming = [bucket_notification("v1", reader, "open", reader) for reader in readers]
    received = []

    def on_notification(agent, raw):
        version, session, kind, *payload = decode_bucket_notification(raw)
        if kind == "ready":
            slot, sequence, size = payload
            header = client._runtime._bound_tensors.headers[slot][:size].numpy().tobytes()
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
    with pytest.raises(RuntimeError, match="packing failed"):
        source.on_bucket(readers, Mock(side_effect=RuntimeError("packing failed")))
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
