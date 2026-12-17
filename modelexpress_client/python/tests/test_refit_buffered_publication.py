# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import memmove
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from modelexpress.accelerators.cuda import CudaAcceleratorBackend
from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE
from modelexpress_rl import ModelExpressTrainerClient
from modelexpress_rl.inference.methods import buffered_trainer
from modelexpress_rl.inference.plan import ResolvedTrainerSource, TrainerSourceSnapshot
from modelexpress_rl.refit.buffered_pull import (
    SLOT_SCHEMA,
    PublishedSlot,
    SlotManifest,
    bucket_notification,
    decode_bucket_notification,
)
from modelexpress_rl.refit.reshard.rendezvous import (
    PublishedShard,
    PublishedTensor,
    decode_stable_manifest,
    encode_shard_table,
)
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport
from modelexpress_rl.train.engines.buffered import BufferedPublication
from modelexpress_rl.train.resources import _TrainerResources
from modelexpress_rl.train.engines.buffered.trainer import _BufferedTrainer


@pytest.mark.parametrize(
    "field, value",
    [
        ("reader_id", ""),
        ("slot_id", -1),
        ("addr", 0),
        ("capacity_bytes", -1),
        ("header_addr", False),
    ],
)
def test_invalid_slot_registration(field, value):
    slot = dict(
        reader_id="0", slot_id=0, addr=1024, capacity_bytes=64, header_addr=2048
    )
    slot[field] = value
    with pytest.raises(ValueError, match="invalid trainer slot"):
        decode_stable_manifest(
            json.dumps({"schema": SLOT_SCHEMA, "slots": [slot]}).encode()
        )


def test_slot_identity_includes_reader():
    first = PublishedSlot("0", 0, 1024, 64, 2048)
    second = PublishedSlot("1", 0, 1024, 64, 2048)
    metadata = SlotManifest(b"agent", "trainer", "trainer:19000", [first, second])
    assert decode_stable_manifest(metadata.encode()) == metadata
    with pytest.raises(ValueError, match="duplicate"):
        SlotManifest(b"agent", "trainer", "trainer:19000", [first, first])


class _Agent:
    def __init__(self, name, agents):
        self.name = name
        self.agents = agents
        self.messages = Queue()
        agents[name] = self

    def send_notification(self, agent_name, message):
        self.agents[agent_name].messages.put((self.name, message))

    def receive_notifications(self):
        result = {}
        while True:
            try:
                name, message = self.messages.get_nowait()
            except Empty:
                return result
            result.setdefault(name, []).append(message)

    def has_remote_metadata(self, agent_name):
        return agent_name in self.agents

    def add_remote_agent(self, metadata):
        return metadata.decode()

    def send_local_metadata(self, host, port):
        assert (host, port) == ("trainer", 19000)

    def receive_dram_into_buffer(self, agent_name, address, buffer, size, **kwargs):
        assert agent_name == "trainer"
        memmove(buffer.data_ptr(), address, size)


def _next_notification(agent):
    _, raw = agent.messages.get(timeout=2)
    return decode_bucket_notification(raw)


def test_buffered_reader_rechecks_notifications_before_sleeping(monkeypatch):
    monkeypatch.setattr(
        buffered_trainer.BufferedTrainerNixlUpdateMethod,
        "_register_destination",
        Mock(),
    )
    agents = {}
    trainer = _Agent("trainer", agents)
    rollout = _Agent("rollout", agents)
    sleep = Mock()
    monkeypatch.setattr(
        buffered_trainer, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleep)
    )
    monkeypatch.setattr(
        buffered_trainer, "NixlTransferManager", lambda **kwargs: rollout
    )
    method = buffered_trainer.BufferedTrainerNixlUpdateMethod(
        reader_id="0",
        device_id=0,
        accelerator_backend=CudaAcceleratorBackend(),
        worker_id="rollout",
        tensors=dict,
        timeout=2,
    )
    read = SimpleNamespace(agent_name="trainer", version_id="v1")
    notifications = method._bucket_notifications(read, "session")

    trainer.send_notification(
        "rollout", bucket_notification("v1", "session", "ready", 0, 0, 5)
    )
    assert next(notifications) == ["ready", 0, 0, 5]
    trainer.send_notification("rollout", bucket_notification("v1", "session", "end"))
    assert next(notifications) == ["end"]
    sleep.assert_not_called()


def test_idle_stream_survives_late_open_and_slow_packing():
    agents = {}
    trainer = _Agent("trainer", agents)
    reader = _Agent("rollout", agents)
    readers = frozenset({"0"})
    publication = BufferedPublication(
        version_id="v1", slots=1, readers=readers, headers={0: torch.empty(16, dtype=torch.uint8)}
    )
    publication.start(trainer, timeout=0.1)
    time.sleep(0.2)
    for raw in (b"mx-bucket:{", b"mx-bucket:[]", b"mx-bucket:{}", b"mx-bucket:\xff"):
        reader.send_notification("trainer", raw)
    reader.send_notification("trainer", bucket_notification("v1", "s", "open", "0"))
    for sequence in range(2):
        publication.publish(0, b"header", readers=readers)
        assert _next_notification(reader) == ["v1", "s", "ready", 0, sequence, 6]
        reader.send_notification("trainer", bucket_notification("v1", "s", "ack", "0", sequence))
        publication.wait_reusable(0, timeout=2)
        time.sleep(0.2)
    publication.finish()
    assert _next_notification(reader) == ["v1", "s", "end"]
    publication.wait_drained(timeout=2)


def test_slot_reuse_requires_all_readers_and_exact_publication_session():
    agents = {}
    trainer = _Agent("trainer", agents)
    r0 = _Agent("rank0", agents)
    r1 = _Agent("rank1", agents)
    readers = frozenset({"0", "1"})
    header = torch.empty(16, dtype=torch.uint8)
    publication = BufferedPublication(version_id="v1", slots=1, readers=readers, headers={0: header})
    publication.start(trainer, timeout=2)
    publication.publish(0, b"first", readers=readers)
    for agent, rank in [(r0, "0"), (r1, "1")]:
        agent.send_notification(
            "trainer", bucket_notification("v1", "session", "open", rank)
        )
        assert _next_notification(agent) == ["v1", "session", "ready", 0, 0, 5]

    r0.send_notification("trainer", bucket_notification("v1", "session", "ack", "0", 0))
    r1.send_notification(
        "trainer", bucket_notification("previous-version", "session", "ack", "1", 0)
    )
    r1.send_notification(
        "trainer", bucket_notification("v1", "old-session", "ack", "1", 0)
    )
    with pytest.raises(TimeoutError, match="still has readers"):
        publication.wait_reusable(0, timeout=0.02)
    assert header[:5].numpy().tobytes() == b"first"

    r1.send_notification("trainer", bucket_notification("v1", "session", "ack", "1", 0))
    publication.wait_reusable(0, timeout=2)
    publication.publish(0, b"second", readers=frozenset({"0"}))
    publication.finish()
    assert _next_notification(r0) == ["v1", "session", "ready", 0, 1, 6]
    r0.send_notification("trainer", bucket_notification("v1", "session", "ack", "0", 0))
    with pytest.raises(TimeoutError, match="still has readers"):
        publication.wait_drained(timeout=0.02)
    r0.send_notification("trainer", bucket_notification("v1", "session", "ack", "0", 1))
    assert _next_notification(r0) == ["v1", "session", "end"]
    assert _next_notification(r1) == ["v1", "session", "end"]
    publication.wait_drained(timeout=2)


def _published_tensor(name, source):
    shape = tuple(source.shape)
    return PublishedTensor(
        name,
        str(source.dtype),
        source.element_size(),
        shape,
        [
            PublishedShard(
                "trainer",
                0,
                source.data_ptr(),
                (0,) * source.ndim,
                shape,
                stride=None if source.is_contiguous() else source.stride(),
                memory_type=NIXL_DRAM_MEM_TYPE,
            )
        ],
    )


@pytest.mark.parametrize("offset", [-2, 2])
def test_bucket_must_fit_in_registered_slot(offset):
    source = torch.ones(4, dtype=torch.bfloat16)
    slot = PublishedSlot("0", 0, source.data_ptr(), source.nbytes, 2048)
    tensor = _published_tensor("w", source)
    tensor.shards[0].addr += offset
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        buffered_trainer.BufferedTrainerNixlUpdateMethod._descriptors(
            encode_shard_table([tensor]), "trainer", slot, {"w": torch.zeros_like(source)}
        )


def test_registration_rejects_overlapping_writes_but_accepts_interleaved_views(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(buffered_trainer, "NixlTransferManager", lambda **kwargs: manager)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    weights = torch.zeros(4)
    tensors = {"first": weights, "second": weights[1:3]}
    header = torch.empty(buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8)
    monkeypatch.setattr(buffered_trainer.torch, "empty", Mock(return_value=header))

    def register():
        return buffered_trainer.BufferedTrainerNixlUpdateMethod(
            reader_id="0",
            device_id=0,
            accelerator_backend=CudaAcceleratorBackend(),
            worker_id="rollout",
            tensors=lambda: tensors,
            timeout=1,
        )

    with pytest.raises(ValueError, match="overlap.*first.*second"):
        register()
    manager.initialize.assert_not_called()

    tensors = {"first": weights[::2], "second": weights[1::2]}
    method = register()
    manager.register_tensors.assert_called_once()
    method.close()


def test_register_destination_uses_engine_accelerator(monkeypatch):
    """XPU rollout weights register through the engine backend without pinned headers."""
    manager_kwargs = {}
    manager = Mock()

    def create_manager(**kwargs):
        manager_kwargs.update(kwargs)
        return manager

    monkeypatch.setattr(buffered_trainer, "NixlTransferManager", create_manager)
    backend = SimpleNamespace(
        name="xpu",
        torch_device_type="xpu",
        is_accel_tensor=lambda tensor: tensor.device_type == "xpu",
    )
    tensors = {"weight": Mock(device_type="xpu", dtype=torch.bfloat16, shape=(2,))}
    header = torch.empty(buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8)
    empty = Mock(return_value=header)
    monkeypatch.setattr(buffered_trainer.torch, "empty", empty)

    def register():
        return buffered_trainer.BufferedTrainerNixlUpdateMethod(
            reader_id="0",
            device_id=0,
            accelerator_backend=backend,
            worker_id="rollout",
            tensors=lambda: tensors,
            timeout=1,
        )

    register().close()
    assert manager_kwargs["accelerator_backend"] is backend
    assert empty.call_args.kwargs["pin_memory"] is False

    tensors = {"weight": Mock(device_type="cpu", dtype=torch.bfloat16, shape=(2,))}
    with pytest.raises(ValueError, match="requires xpu weights"):
        register()


def test_register_mixed_destination_dtypes(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(buffered_trainer, "NixlTransferManager", lambda **kwargs: manager)
    tensors = {
        str(dtype): Mock(is_cuda=True, dtype=dtype, shape=(2,))
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    }
    header = torch.empty(buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8)
    monkeypatch.setattr(buffered_trainer.torch, "empty", Mock(return_value=header))
    method = buffered_trainer.BufferedTrainerNixlUpdateMethod(
        reader_id="0",
        device_id=0,
        accelerator_backend=CudaAcceleratorBackend(),
        worker_id="rollout",
        tensors=lambda: tensors,
        timeout=1,
    )
    manager.initialize.assert_called_once_with()
    manager.register_tensors.assert_called_once_with(tensors)
    monkeypatch.setattr(method, "_resolve_read", Mock())
    for version_id in ("v1", "v2"):
        method.prepare(
            version=SimpleNamespace(version_id=version_id),
            source=Mock(spec=ResolvedTrainerSource),
        )
    manager.register_tensors.assert_called_once_with(tensors)
    manager.register_additional_tensors.assert_called_once()
    method.close()
    manager.shutdown.assert_called_once_with()


def test_mixed_bucket_uses_each_parameter_dtype_and_rejects_equal_width_mismatch():
    slot = torch.arange(36, dtype=torch.uint8)
    registration = PublishedSlot("0", 0, slot.data_ptr(), slot.nbytes, 2048)
    sources = {
        "half": slot[:8].view(torch.float16),
        "single": slot[8:16].view(torch.float32),
        "bf16": slot[16:24].view(torch.bfloat16),
        "proj.weight": slot[24:32].view(torch.float8_e4m3fn),
        "proj.weight_scale_inv": slot[32:].view(torch.float32),
    }
    metadata = encode_shard_table([_published_tensor(k, v) for k, v in sources.items()])
    targets = {k: torch.empty_like(v) for k, v in sources.items()}
    descriptors = buffered_trainer.BufferedTrainerNixlUpdateMethod._descriptors
    reads = descriptors(metadata, "trainer", registration, targets.copy())
    InMemoryReferenceTransport().read(reads)
    for name, value in targets.items():
        assert torch.equal(value.view(torch.uint8), sources[name].view(torch.uint8))

    targets["half"] = torch.empty(4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        descriptors(metadata, "trainer", registration, targets)


@pytest.mark.parametrize("failure", [None, "read", "descriptor", "moved", "checksum"])
def test_buffered_pull_copies_new_bytes_after_reusing_the_slot(monkeypatch, failure):
    monkeypatch.setattr(
        buffered_trainer.BufferedTrainerNixlUpdateMethod,
        "_register_destination",
        Mock(),
    )
    agents = {}
    trainer = _Agent("trainer", agents)
    rollout = _Agent("rollout", agents)
    transport = InMemoryReferenceTransport()
    if failure == "read":

        def fail(*args):
            raise TimeoutError("native read timed out")

        transport.read = fail
    monkeypatch.setattr(
        buffered_trainer, "NixlTransferManager", lambda **kwargs: rollout
    )
    monkeypatch.setattr(
        buffered_trainer, "NixlReshardTransport", lambda *args, **kwargs: transport
    )
    slot = torch.tensor([1, 3, 2, 4], dtype=torch.bfloat16)
    targets = {name: torch.zeros_like(slot) for name in ("first", "second")}
    method = buffered_trainer.BufferedTrainerNixlUpdateMethod(
        reader_id="engine:1234/0",
        device_id=0,
        accelerator_backend=CudaAcceleratorBackend(),
        worker_id="rollout",
        tensors=lambda: targets.copy(),
        timeout=2,
    )
    method._registered = method._destination_layout(targets)
    method._header = torch.empty(
        buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8
    )
    readers = frozenset({"0"})
    header = torch.empty_like(method._header)
    publication = BufferedPublication(version_id="v1", slots=1, readers=readers, headers={0: header})
    publication.start(trainer, timeout=2)
    metadata = SlotManifest(
        b"trainer",
        "trainer",
        "trainer:19000",
        [PublishedSlot("0", 0, slot.data_ptr(), slot.nbytes, header.data_ptr())],
    ).encode()
    prepared = method.prepare(
        version=SimpleNamespace(version_id="v1"),
        source=ResolvedTrainerSource(
            TrainerSourceSnapshot(
                mesh_identity=None, shards=(SimpleNamespace(metadata=metadata),)
            )
        ),
    )
    first = _published_tensor("unknown" if failure == "descriptor" else "first", slot)
    first.shards[0].digest = buffered_trainer.bucket_checksum(slot)
    publication.publish(0, encode_shard_table([first]), readers=readers)
    if failure == "checksum":
        slot.neg_()

    def pull():
        with method.installation_context(prepared):
            pass

    if failure == "moved":
        old_tensor = targets["first"]
        targets["first"] = old_tensor.clone()
        rollout.shutdown = Mock()

        def register(tensors):
            method._registered = method._destination_layout(tensors)
            method._header = torch.empty_like(header)

        monkeypatch.setattr(method, "_register_destination", register)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(pull)
        if failure in ("checksum", "read", "descriptor"):
            error, message = {
                "read": (TimeoutError, "native read"),
                "descriptor": (ValueError, "unexpected or repeated rollout weight"),
                "checksum": (ValueError, "checksum mismatch"),
            }[failure]
            with pytest.raises(error, match=message):
                future.result(timeout=2)
            assert prepared.staged.started is (failure != "descriptor")
            with pytest.raises(RuntimeError, match="restarting the generator"):
                pull()
            with pytest.raises(TimeoutError, match="still has readers"):
                publication.wait_reusable(0, timeout=0)
            with pytest.raises(RuntimeError, match="retain registered"):
                method.validate_close()
            return
        publication.wait_reusable(0, timeout=2)
        original = slot.clone()
        slot.neg_()
        publication.publish(
            0, encode_shard_table([_published_tensor("second", slot)]), readers=readers
        )
        publication.finish()
        future.result(timeout=2)
    if failure == "moved":
        rollout.shutdown.assert_called_once()
        assert not old_tensor.any()
    assert torch.equal(targets["first"].view(torch.int16), original.view(torch.int16))
    assert torch.equal(targets["second"].view(torch.int16), slot.view(torch.int16))
    assert prepared.metrics["bytes_received"] == 2 * slot.nbytes
    publication.wait_drained(timeout=2)


def test_blocked_trainer_close_preserves_publication_and_client():
    client = ModelExpressTrainerClient()
    resources = _TrainerResources(
        manager=Mock(),
        manifest_service=Mock(),
        server=Mock(),
        worker_endpoint="trainer",
    )
    publication = Mock()
    publication.wait_drained.side_effect = TimeoutError("publication still has readers")
    runtime = _BufferedTrainer(resources=resources, full_tensor_factory=Mock(), timeout=1)
    runtime._publication = publication
    client._runtime = runtime
    client._channel = Mock()
    client._registration_thread = Mock()

    with pytest.raises(TimeoutError, match="still has readers"):
        client.close()
    assert client._runtime is runtime
    assert runtime._publication is publication
    assert not client._registration_stop.is_set()
    client._channel.close.assert_not_called()
    resources.manager.shutdown.assert_not_called()

    publication.wait_drained.side_effect = None
    client.close()
    resources.manager.shutdown.assert_called_once()


def test_fragmented_pull_builds_descriptors_lazily(monkeypatch):
    source = torch.arange(128)
    target = torch.full_like(source, -1)
    slot = PublishedSlot("0", 0, source.data_ptr(), source.nbytes, 2048)
    metadata = encode_shard_table([_published_tensor("w", source[::2])])
    build = Mock(wraps=buffered_trainer.ReadDescriptor)
    monkeypatch.setattr(buffered_trainer, "ReadDescriptor", build)
    reads = buffered_trainer.BufferedTrainerNixlUpdateMethod._descriptors(
        metadata, "trainer", slot, {"w": target[::2]}
    )
    build.assert_not_called()
    InMemoryReferenceTransport().read(reads)
    assert torch.equal(target[::2], source[::2])
    assert (target[1::2] == -1).all()


def test_strided_pull_preserves_shared_storage_gaps():
    source = torch.arange(12).view(3, 4)
    target = torch.full_like(source, -1)
    slot = PublishedSlot("0", 0, source.data_ptr(), source.nbytes, 2048)
    metadata = encode_shard_table([_published_tensor("w", source[:, :2].t())])
    descriptors = buffered_trainer.BufferedTrainerNixlUpdateMethod._descriptors
    reads = descriptors(metadata, "trainer", slot, {"w": target[:, :2].t()})
    InMemoryReferenceTransport().read(reads)
    assert torch.equal(target[:, :2], source[:, :2])
    assert (target[:, 2:] == -1).all()
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        descriptors(metadata, "trainer", slot, {"w": target[:2, :3]})
