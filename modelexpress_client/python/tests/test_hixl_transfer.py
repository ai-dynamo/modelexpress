# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the HIXL Python binding contract without Ascend hardware."""

from dataclasses import replace
import sys
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call
import weakref

import pytest
import torch

from modelexpress import hixl_transfer, p2p_pb2, tensor_descriptor
from modelexpress.hixl_transfer import HixlTransferManager
from modelexpress.types import ManifestMismatchError

LOCAL = "127.0.0.1:40001"
PEER = "127.0.0.1:40002"


def tensor(addr, size=256, device=1):
    return SimpleNamespace(
        device=SimpleNamespace(type="npu", index=device),
        dtype=torch.float16,
        data_ptr=lambda: addr,
        numel=lambda: size // 2,
        element_size=lambda: 2,
    )


@pytest.fixture
def worker(monkeypatch, mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(name="npu", torch_device_type="npu")
    snapshot = [
        dict(device=1, address=12288, total_size=4096),
        dict(device=0, address=4096, total_size=4096),
        dict(device=1, address=4096, total_size=4096),
        dict(device=1, address=8192, total_size=4096),
    ]
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(memory_snapshot=lambda: snapshot), raising=False
    )
    monkeypatch.setattr(
        tensor_descriptor,
        "describe_npu_storage",
        lambda t: (t.numel() * 2, "ND"),
    )
    engine = MagicMock()
    for method in (
        "initialize",
        "connect",
        "transfer_sync",
        "disconnect",
        "deregister_mem",
    ):
        getattr(engine, method).return_value = 0
    engine.register_mem.side_effect = lambda segment, kind: (0, segment[0])
    hixl = SimpleNamespace(
        Hixl=lambda: engine,
        MemDesc=lambda *args: args,
        MEM_DEVICE="device",
        READ="read",
        TransferOpDesc=lambda *args: args,
    )
    monkeypatch.setitem(sys.modules, "hixl", hixl)
    manager = HixlTransferManager(1, backend, LOCAL)
    manager.initialize()
    yield manager, engine
    manager.shutdown()


def test_register_whole_segments_read_physical_ranges_only(worker, monkeypatch):
    manager, engine = worker
    engine.initialize.assert_called_once_with(LOCAL, {})
    assert manager.agent_name.startswith("hixl-")
    assert not manager.is_healthy()
    assert not manager.retains_source_read(lambda: None)
    weights = {"a": tensor(4112), "b": tensor(5120), "empty": tensor(0, 0)}
    monkeypatch.setattr(
        tensor_descriptor,
        "describe_npu_storage",
        lambda t: (3072, "NZ") if t is weights["b"] else (t.numel() * 2, "ND"),
    )
    manager.register_tensors(weights)
    assert manager.is_healthy()
    engine.register_mem.assert_called_once_with((4096, 4096), "device")
    a, b, empty = manager.tensor_descriptors
    received, count, duration = manager.receive_from_peer(
        PEER, [replace(b, addr=20000, device_id=0), empty, replace(a, addr=18000)], 2
    )
    assert (received, count) == (3328, 2)
    assert duration >= 0
    engine.connect.assert_called_once_with(PEER, ANY)
    engine.transfer_sync.assert_called_once_with(
        PEER, "read", [(4112, 18000, 256), (5120, 20000, 3072)], ANY
    )
    engine.disconnect.assert_called_once_with(PEER, ANY)
    assert manager.accelerator_backend.synchronize_calls == [1, 1]
    manager.shutdown()
    assert len(weights) == 3
    assert not manager.is_healthy()
    assert manager.tensor_descriptors == []
    engine.deregister_mem.assert_called_once_with(4096)
    engine.finalize.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [tensor(4096, device=0), tensor(8190), tensor(0), tensor(17000), torch.ones(1)],
)
def test_registration_validates_all_buffers_before_registering(worker, bad):
    manager, engine = worker
    with pytest.raises(ValueError):
        manager.register_tensors({"a": tensor(4096), "b": bad})
    engine.register_mem.assert_not_called()
    engine.finalize.assert_called_once()


def test_reject_ambiguous_allocator_segments(worker, monkeypatch):
    manager, engine = worker
    snapshot = [
        dict(device=1, address=4096, total_size=4096),
        dict(device=1, address=6144, total_size=4096),
    ]
    monkeypatch.setattr(torch.npu, "memory_snapshot", lambda: snapshot)
    with pytest.raises(ValueError, match="Overlapping"):
        manager.register_tensors({"w": tensor(7000)})
    engine.register_mem.assert_not_called()


def test_reject_expandable_and_invalid_allocator_segments(worker, monkeypatch):
    manager, engine = worker
    monkeypatch.setattr(
        torch.npu,
        "memory_snapshot",
        lambda: [dict(device=1, address=4096, total_size=4096, is_expandable=True)],
    )
    with pytest.raises(ValueError, match="expandable_segments:False"):
        manager.register_tensors({"w": tensor(4096)})
    engine.register_mem.assert_not_called()

    manager.initialize()
    monkeypatch.setattr(
        torch.npu,
        "memory_snapshot",
        lambda: [dict(device=1, address=4096, total_size=0, is_expandable=True)],
    )
    with pytest.raises(ValueError, match="expandable_segments:False"):
        manager.register_tensors({"w": tensor(4096)})
    engine.register_mem.assert_not_called()

    manager.initialize()
    monkeypatch.setattr(
        torch.npu,
        "memory_snapshot",
        lambda: [dict(device=1, address=4096, total_size=0)],
    )
    with pytest.raises(ValueError, match="Invalid NPU allocator segment size"):
        manager.register_tensors({"w": tensor(4096)})
    engine.register_mem.assert_not_called()

    manager.initialize()
    monkeypatch.setattr(
        torch.npu,
        "memory_snapshot",
        lambda: [dict(device=1, address=0, total_size=4096)],
    )
    with pytest.raises(ValueError, match="Invalid NPU allocator segment address"):
        manager.register_tensors({"w": tensor(4096)})
    engine.register_mem.assert_not_called()


def test_registration_rollback_releases_only_owned_handles(worker):
    manager, engine = worker
    engine.register_mem.side_effect = [(0, "first"), (0, "second"), (42, None)]
    engine.deregister_mem.side_effect = [1, 0]
    with pytest.raises(RuntimeError, match="register_mem.*42"):
        manager.register_tensors(
            {"a": tensor(4096), "b": tensor(8192), "c": tensor(12288)}
        )
    manager.shutdown()
    assert engine.deregister_mem.call_args_list == [call("second"), call("first")]
    engine.finalize.assert_called_once()
    assert not manager.is_healthy()
    assert manager.tensor_descriptors == []


def test_storage_is_pinned_until_shutdown(worker):
    manager, _ = worker

    class Weight(SimpleNamespace):
        pass

    weights = {"a": Weight(**vars(tensor(4096)))}
    ref = weakref.ref(weights["a"])
    manager.register_tensors(weights)
    weights.clear()
    assert ref() is not None
    manager.shutdown()
    assert ref() is None


@pytest.mark.parametrize(
    "change",
    [
        {"name": "unknown"},
        {"name": "a"},
        {"size": 1},
        {"addr": 0},
        {"addr": (1 << 64) - 1},
        {"dtype": "torch.bfloat16"},
        {"mem_type": p2p_pb2.TENSOR_MEMORY_TYPE_DRAM},
        {"storage_layout": ""},
        {"storage_layout": "NZ"},
    ],
)
def test_bad_manifest_never_starts_a_read(worker, change):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096), "b": tensor(8192)})
    a, b = manager.tensor_descriptors
    with pytest.raises(ManifestMismatchError):
        manager.receive_from_peer(PEER, [a, replace(b, **change)], 1)
    engine.connect.assert_not_called()
    engine.transfer_sync.assert_not_called()


def test_missing_or_extra_source_tensor_fails_before_connect(worker):
    manager, engine = worker
    manager.register_tensors({"weight": tensor(4096)})
    (weight,) = manager.tensor_descriptors
    for source in ([], [weight, replace(weight, name="other")]):
        with pytest.raises(ManifestMismatchError):
            manager.receive_from_peer(PEER, source, 1)
    engine.connect.assert_not_called()


def test_batches_share_one_timeout_budget(worker, monkeypatch):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096), "b": tensor(8192)})
    monkeypatch.setattr(hixl_transfer, "_MAX_BATCH_OPS", 1)
    clock = iter([0, 0, 0.25, 1.25, 1.25])
    monkeypatch.setattr(
        hixl_transfer, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    errors = []
    monkeypatch.setattr(
        hixl_transfer.transfer_metrics, "record_nixl_error", errors.append
    )
    with pytest.raises(TimeoutError):
        manager.receive_from_peer(PEER, manager.tensor_descriptors, 1)
    engine.connect.assert_called_once_with(PEER, 1000)
    engine.transfer_sync.assert_called_once_with(PEER, "read", [(4096, 4096, 256)], 750)
    engine.disconnect.assert_called_once_with(PEER, 5000)
    assert not manager.is_healthy()
    assert manager.data_plane_error == "HIXL transfer timed out"
    assert errors == ["timeout"]


def test_disconnect_uses_floor_timeout_after_slow_completed_read(worker, monkeypatch):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096)})
    clock = iter([0.0, 0.0, 0.1, 1.5, 1.5])
    monkeypatch.setattr(
        hixl_transfer, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    receives = []
    monkeypatch.setattr(
        hixl_transfer.transfer_metrics, "record_nixl_receive", receives.append
    )
    received, count, _ = manager.receive_from_peer(PEER, manager.tensor_descriptors, 1)
    assert (received, count) == (256, 1)
    engine.disconnect.assert_called_once_with(PEER, 5000)
    assert manager.is_healthy()
    assert manager.data_plane_error is None
    assert receives == ["complete"]


def test_shutdown_selects_device_before_cleanup(worker):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096)})
    events = []
    manager.accelerator_backend.set_device = lambda dev: events.append(("set_device", dev))
    engine.deregister_mem.side_effect = lambda handle: (events.append(("deregister", handle)) or 0)
    engine.finalize.side_effect = lambda: events.append(("finalize", None))
    manager.shutdown()
    assert events == [("set_device", 1), ("deregister", 4096), ("finalize", None)]


def test_shutdown_still_cleans_up_if_set_device_fails(worker):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096)})

    def fail_set_device(_dev):
        raise RuntimeError("device unavailable")

    manager.accelerator_backend.set_device = fail_set_device
    manager.shutdown()
    engine.deregister_mem.assert_called_once_with(4096)
    engine.finalize.assert_called_once()
    assert not manager.is_healthy()


def test_disconnect_error_does_not_mask_failed_read(worker):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096)})
    engine.transfer_sync.return_value = 11
    engine.disconnect.return_value = 12
    with pytest.raises(RuntimeError, match="READ.*11"):
        manager.receive_from_peer(PEER, manager.tensor_descriptors, 1)
    engine.disconnect.assert_called_once()
    assert manager.data_plane_error == "HIXL READ failed with status 11"


@pytest.mark.parametrize("failure", ["connect", "transfer_sync", "disconnect"])
def test_failed_operation_marks_unhealthy_and_releases_connection(
    worker, monkeypatch, failure
):
    manager, engine = worker
    manager.register_tensors({"a": tensor(4096)})
    getattr(engine, failure).return_value = 4
    errors = []
    monkeypatch.setattr(
        hixl_transfer.transfer_metrics, "record_nixl_error", errors.append
    )
    with pytest.raises(RuntimeError, match="status 4"):
        manager.receive_from_peer(PEER, manager.tensor_descriptors, 1)
    assert engine.disconnect.call_count == int(failure != "connect")
    assert not manager.is_healthy()
    assert manager.data_plane_error is not None
    assert "status 4" in manager.data_plane_error
    assert errors == ["status_error"]
