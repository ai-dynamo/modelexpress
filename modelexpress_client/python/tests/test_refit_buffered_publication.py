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

from modelexpress_rl.inference.methods import buffered_session, buffered_trainer
from modelexpress_rl.inference.plan import ResolvedTrainerSource, TrainerSourceSnapshot
from modelexpress_rl.refit.buffered import codec, layout
from modelexpress_rl.refit.buffered.protocol import (
    SLOT_SCHEMA,
    PublishedSlot,
    SlotManifest,
    bucket_notification,
    decode_bucket_notification,
)
from modelexpress_rl.refit.reshard.rendezvous import (
    decode_stable_manifest,
)
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport
from modelexpress_rl.train.engines.buffered import BufferedPublication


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
    slot = {
        "reader_id": "0",
        "slot_id": 0,
        "addr": 1024,
        "capacity_bytes": 64,
        "header_addr": 2048,
    }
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
    agents = {}
    trainer = _Agent("trainer", agents)
    rollout = _Agent("rollout", agents)
    sleep = Mock()
    monkeypatch.setattr(
        buffered_session, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleep)
    )
    monkeypatch.setattr(buffered_session, "NixlReshardTransport", Mock())
    read = SimpleNamespace(
        agent_name="trainer", version_id="v1", slots={0: SimpleNamespace(reader_id="0")}
    )
    session = buffered_session.PullSession(rollout, Mock(), read, 2)
    notifications = session._bucket_notifications()

    trainer.send_notification(
        "rollout", bucket_notification("v1", session._session_id, "ready", 0, 0, 5)
    )
    assert next(notifications) == ["ready", 0, 0, 5]
    trainer.send_notification(
        "rollout", bucket_notification("v1", session._session_id, "end")
    )
    assert next(notifications) == ["end"]
    sleep.assert_not_called()


def test_idle_stream_survives_late_open_and_slow_packing():
    agents = {}
    trainer = _Agent("trainer", agents)
    reader = _Agent("rollout", agents)
    readers = frozenset({"0"})
    publication = BufferedPublication(
        version_id="v1",
        slots=1,
        readers=readers,
        headers={0: torch.empty(16, dtype=torch.uint8)},
    )
    publication.start(trainer, timeout=0.1)
    time.sleep(0.2)
    for raw in (b"mx-bucket:{", b"mx-bucket:[]", b"mx-bucket:{}", b"mx-bucket:\xff"):
        reader.send_notification("trainer", raw)
    reader.send_notification("trainer", bucket_notification("v1", "s", "open", "0"))
    for sequence in range(2):
        publication.publish(0, b"header", readers=readers)
        assert _next_notification(reader) == ["v1", "s", "ready", 0, sequence, 6]
        reader.send_notification(
            "trainer", bucket_notification("v1", "s", "ack", "0", sequence)
        )
        publication.wait_reusable(0, timeout=2)
        assert not publication.cancel_if_unopened(timeout=0)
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
    publication = BufferedPublication(
        version_id="v1", slots=1, readers=readers, headers={0: header}
    )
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


@pytest.mark.parametrize("offset", [-2, 2])
def test_bucket_must_fit_in_registered_slot(offset):
    source = torch.ones(4, dtype=torch.bfloat16)
    slot = PublishedSlot("0", 0, source.data_ptr() + offset, source.nbytes, 2048)
    metadata = codec.encode_bucket({"w": source}, source, "trainer", checksum=False)
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        codec.plan_bucket_reads(
            metadata, "trainer", slot, {"w": torch.zeros_like(source)}
        )


@pytest.fixture
def rollout(monkeypatch):
    agents = {}
    agent = _Agent("rollout", agents)
    agent.initialize = Mock()
    agent.register_tensors = Mock()
    agent.register_additional_tensors = Mock()
    agent.shutdown = Mock()
    monkeypatch.setattr(
        buffered_trainer, "NixlTransferManager", Mock(return_value=agent)
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    # Only the destination header needs a pinned allocator.
    cpu = SimpleNamespace(
        empty=lambda size, *, dtype, pin_memory: torch.empty(size, dtype=dtype),
        uint8=torch.uint8,
    )
    monkeypatch.setattr(buffered_trainer, "torch", cpu)
    return agent


def test_registration_rejects_overlapping_writes_but_accepts_interleaved_views(rollout):
    weights = torch.zeros(4)
    with pytest.raises(ValueError, match="overlap.*first.*second"):
        buffered_trainer.RegisteredDestination(
            "rollout", 0, CudaAcceleratorBackend(), {"first": weights, "second": weights[1:3]}
        )
    rollout.initialize.assert_not_called()
    destination = buffered_trainer.RegisteredDestination(
        "rollout", 0, CudaAcceleratorBackend(), {"first": weights[::2], "second": weights[1::2]}
    )
    rollout.register_tensors.assert_called_once()
    destination.close()


def test_register_mixed_destination_dtypes_once(rollout):
    tensors = {
        str(dtype): torch.zeros(2, dtype=dtype)
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    }
    destination = buffered_trainer.RegisteredDestination(
        "rollout", 0, CudaAcceleratorBackend(), tensors
    )
    rollout.initialize.assert_called_once_with()
    for version in ("v1", "v2"):
        read = buffered_session.BufferedRead(
            version,
            "trainer:19000",
            "trainer",
            b"trainer",
            {0: PublishedSlot("0", 0, 1024, 64, 2048)},
        )
        destination.session(read, tensors, timeout=1)
    rollout.register_tensors.assert_called_once_with(tensors)
    rollout.register_additional_tensors.assert_called_once()
    destination.close()
    rollout.shutdown.assert_called_once_with()


def test_register_destination_uses_engine_accelerator(rollout, monkeypatch):
    """XPU rollout weights register through the engine backend without pinned headers."""
    manager_kwargs = {}

    def create_manager(**kwargs):
        manager_kwargs.update(kwargs)
        return rollout

    monkeypatch.setattr(buffered_trainer, "NixlTransferManager", create_manager)
    empty = Mock(
        return_value=torch.empty(buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8)
    )
    monkeypatch.setattr(buffered_trainer.torch, "empty", empty)
    backend = SimpleNamespace(
        name="xpu",
        torch_device_type="xpu",
        is_accel_tensor=lambda tensor: tensor.device_type == "xpu",
    )
    weight = Mock(device_type="xpu", dtype=torch.bfloat16, shape=(2,))
    monkeypatch.setattr(buffered_trainer, "overlapping_destination_groups", lambda _: [])
    monkeypatch.setattr(buffered_trainer, "storage_span", lambda tensor: tensor)

    buffered_trainer.RegisteredDestination(
        "rollout", 0, backend, {"weight": weight}
    ).close()
    assert manager_kwargs["accelerator_backend"] is backend
    assert empty.call_args.kwargs["pin_memory"] is False

    weight = Mock(device_type="cpu", dtype=torch.bfloat16, shape=(2,))
    with pytest.raises(ValueError, match="requires xpu weights"):
        buffered_trainer.RegisteredDestination("rollout", 0, backend, {"weight": weight})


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
    metadata = codec.encode_bucket(sources, slot, "trainer", checksum=False)
    targets = {k: torch.empty_like(v) for k, v in sources.items()}
    reads = codec.plan_bucket_reads(metadata, "trainer", registration, targets.copy())
    InMemoryReferenceTransport().read(reads.descriptors)
    for name, value in targets.items():
        assert torch.equal(value.view(torch.uint8), sources[name].view(torch.uint8))

    targets["half"] = torch.empty(4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        codec.plan_bucket_reads(metadata, "trainer", registration, targets)


@pytest.fixture
def transfer(monkeypatch, rollout):
    trainer = _Agent("trainer", rollout.agents)
    transport = InMemoryReferenceTransport()
    monkeypatch.setattr(
        buffered_session, "NixlReshardTransport", Mock(return_value=transport)
    )
    slot = torch.tensor([1, 3, 2, 4], dtype=torch.bfloat16)
    targets = {name: torch.zeros_like(slot) for name in ("first", "second")}
    header = torch.empty(buffered_trainer.BUFFERED_HEADER_BYTES, dtype=torch.uint8)
    method = buffered_trainer.BufferedTrainerNixlUpdateMethod(
        reader_id="engine:1234/0",
        device_id=0,
        accelerator_backend=CudaAcceleratorBackend(),
        worker_id="rollout",
        tensors=lambda: targets.copy(),
        timeout=2,
    )
    readers = frozenset({"0"})
    publication = BufferedPublication(
        version_id="v1", slots=1, readers=readers, headers={0: header}
    )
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

    def pull():
        with method.installation_context(prepared):
            pass

    def publish(name, *, checksum=True):
        metadata = codec.encode_bucket({name: slot}, slot, "trainer", checksum=checksum)
        publication.publish(0, metadata, readers=readers)

    return SimpleNamespace(
        pull=pull,
        publish=publish,
        publication=publication,
        method=method,
        prepared=prepared,
        slot=slot,
        targets=targets,
        transport=transport,
    )


@pytest.mark.parametrize(
    "failure, error, message",
    [
        ("read", TimeoutError, "native read"),
        ("descriptor", ValueError, "unexpected or repeated rollout weight"),
        ("checksum", ValueError, "checksum mismatch"),
    ],
)
def test_failed_pull_blocks_retry_and_slot_reuse(transfer, failure, error, message):
    transfer.publish("unknown" if failure == "descriptor" else "first")
    if failure == "checksum":
        transfer.slot.neg_()
    if failure == "read":
        transfer.transport.read = Mock(
            side_effect=TimeoutError("native read timed out")
        )
    with pytest.raises(error, match=message):
        transfer.pull()
    mutated = transfer.method.mutated_during_installation_context(transfer.prepared)
    assert mutated is (failure != "descriptor")
    with pytest.raises(RuntimeError, match="restarting the generator"):
        transfer.pull()
    with pytest.raises(TimeoutError, match="still has readers"):
        transfer.publication.wait_reusable(0, timeout=0)
    with pytest.raises(RuntimeError, match="retain registered"):
        transfer.method.validate_close()


@pytest.mark.parametrize("moved", [False, True])
def test_buffered_pull_copies_new_bytes_after_reusing_the_slot(
    transfer, rollout, moved
):
    slot, targets = transfer.slot, transfer.targets
    transfer.publish("first")
    if moved:
        old_tensor = targets["first"]
        targets["first"] = old_tensor.clone()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(transfer.pull)
        transfer.publication.wait_reusable(0, timeout=2)
        original = slot.clone()
        slot.neg_()
        transfer.publish("second", checksum=False)
        transfer.publication.finish()
        future.result(timeout=2)
    if moved:
        rollout.shutdown.assert_called_once()
        assert rollout.register_tensors.call_count == 2
        assert not old_tensor.any()
    assert torch.equal(targets["first"].view(torch.int16), original.view(torch.int16))
    assert torch.equal(targets["second"].view(torch.int16), slot.view(torch.int16))
    assert transfer.prepared.metrics["bytes_received"] == 2 * slot.nbytes
    transfer.publication.wait_drained(timeout=2)


@pytest.mark.parametrize("supply_scale", [False, True])
def test_buffered_pull_keeps_optional_scale_unless_supplied(monkeypatch, supply_scale):
    monkeypatch.setattr(
        buffered_session,
        "NixlReshardTransport",
        lambda *args, **kwargs: InMemoryReferenceTransport(),
    )
    slot = torch.tensor([2.0, 3.0])
    targets = {"weight": torch.tensor(0.0), "attn.k_scale": torch.tensor(1.0)}
    read = buffered_session.BufferedRead(
        "v1",
        "trainer:19000",
        "trainer",
        b"trainer",
        {0: PublishedSlot("0", 0, slot.data_ptr(), slot.nbytes, 2048)},
    )
    sources = {"weight": slot[0]}
    if supply_scale:
        sources["attn.k_scale"] = slot[1]
    metadata = codec.encode_bucket(sources, slot, "trainer", checksum=False)

    def pull():
        session = buffered_session.PullSession(Mock(), Mock(), read, 2)
        session._buckets = lambda: [(0, 0, metadata)]
        session.pull_into(targets, lambda name, tensor: name == "attn.k_scale")

    pull()
    assert targets["weight"].item() == 2.0
    assert targets["attn.k_scale"].item() == (3.0 if supply_scale else 1.0)

    targets["missing"] = torch.tensor(0.0)
    with pytest.raises(ValueError, match="missing"):
        pull()


def test_fragmented_pull_builds_descriptors_lazily(monkeypatch):
    source = torch.arange(128)
    target = torch.full_like(source, -1)
    slot = PublishedSlot("0", 0, source.data_ptr(), source.nbytes, 2048)
    metadata = codec.encode_bucket(
        {"w": source[::2]}, source, "trainer", checksum=False
    )
    build = Mock(wraps=layout.ReadDescriptor)
    monkeypatch.setattr(layout, "ReadDescriptor", build)
    reads = codec.plan_bucket_reads(metadata, "trainer", slot, {"w": target[::2]})
    build.assert_not_called()
    InMemoryReferenceTransport().read(reads.descriptors)
    assert torch.equal(target[::2], source[::2])
    assert (target[1::2] == -1).all()


def test_strided_pull_preserves_shared_storage_gaps():
    source = torch.arange(12).view(3, 4)
    target = torch.full_like(source, -1)
    slot = PublishedSlot("0", 0, source.data_ptr(), source.nbytes, 2048)
    metadata = codec.encode_bucket(
        {"w": source[:, :2].t()}, source, "trainer", checksum=False
    )
    reads = codec.plan_bucket_reads(metadata, "trainer", slot, {"w": target[:, :2].t()})
    InMemoryReferenceTransport().read(reads.descriptors)
    assert torch.equal(target[:, :2], source[:, :2])
    assert (target[:, 2:] == -1).all()
    with pytest.raises(ValueError, match="invalid buffered metadata"):
        codec.plan_bucket_reads(metadata, "trainer", slot, {"w": target[:2, :3]})
