# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from modelexpress_rl.refit.reshard.rendezvous import unwrap_rendezvous_blob
from modelexpress_rl.train.adapter import TrainerStagingMode, WeightPayloadFormat
from modelexpress_rl.train.context import FSDPTrainerContext
from modelexpress_rl.train.engines import _create_trainer_adapter
from modelexpress_rl.train.engines.fsdp.adapter import FSDPTrainerAdapter
from modelexpress_rl.train.manifest import bound_tensor_manifest

ADAPTER = "modelexpress_rl.train.engines.fsdp.adapter"
_HAS_CUDA_OR_XPU = torch.cuda.is_available() or (
    hasattr(torch, "xpu") and torch.xpu.is_available()
)


def _mock_host_allocation_without_accelerator(monkeypatch):
    """Exercise snapshot logic on CPU; the accelerator test checks real pinned copies."""
    if _HAS_CUDA_OR_XPU:
        return
    empty = torch.empty

    def allocate(size, *, dtype, device, pin_memory):
        assert device == "cpu"
        assert pin_memory is True
        return empty(size, dtype=dtype, device=device)

    monkeypatch.setattr(f"{ADAPTER}.torch.accelerator.is_available", lambda: True)
    monkeypatch.setattr(f"{ADAPTER}.torch.empty", allocate)


@pytest.mark.parametrize(
    "mode", [TrainerStagingMode.COPY_TO_HOST, TrainerStagingMode.COPY_TO_DEVICE]
)
def test_copy_preserves_per_tensor_dtype_and_warm_buffers(
    dist_ready, monkeypatch, mode
):
    if mode is TrainerStagingMode.COPY_TO_HOST:
        _mock_host_allocation_without_accelerator(monkeypatch)
    manager = _Manager()
    overrides = {"bias": torch.float32}
    adapter = _create_trainer_adapter(
        FSDPTrainerContext(wire_dtype_overrides=overrides),
        manager=manager,
        nixl_metadata_endpoint="host:1234",
    )
    # Use values that BF16 cannot represent exactly; restoring FP32 must not hide rounding.
    bias = torch.tensor([1.000123, -2.0031, 0.015540123], dtype=torch.float32)
    weights = torch.tensor([1.000123, 2.0031], dtype=torch.float32)
    state = {"bias": bias, "weights": weights}
    first = _stage(adapter, state, mode)
    first.publish_ready.wait()
    served = {
        key.split("__", 3)[-1]: value for key, value in manager.registered[0].items()
    }
    assert served["bias"].dtype == torch.float32
    assert torch.equal(served["bias"], bias)
    assert served["weights"].dtype == torch.bfloat16
    assert torch.equal(served["weights"], weights.bfloat16())
    assert first.metadata.total_bytes == bias.numel() * 4 + weights.numel() * 2
    published = {t.name: t for t in unwrap_rendezvous_blob(first.metadata.data).tensors}
    assert (published["bias"].dtype, published["bias"].elsize) == ("torch.float32", 4)
    assert (published["weights"].dtype, published["weights"].elsize) == (
        "torch.bfloat16",
        2,
    )
    addresses = {name: value.data_ptr() for name, value in served.items()}
    overrides["bias"] = torch.bfloat16  # Caller mutation cannot change a bound policy.
    bias.add_(0.000321)
    second = _stage(adapter, state, mode)
    second.publish_ready.wait()
    assert torch.equal(served["bias"], bias)
    assert second.metadata.total_bytes == first.metadata.total_bytes
    assert {name: value.data_ptr() for name, value in served.items()} == addresses
    assert len(manager.registered) == 1


def test_in_place_accepts_fp32_override(dist_ready):
    adapter = FSDPTrainerAdapter(
        manager=_Manager(),
        nixl_metadata_endpoint="host:1234",
        wire_dtype_overrides={"bias": torch.float32},
    )
    staged = _stage(
        adapter,
        {"bias": torch.tensor([1.000123]), "w": torch.ones(2, dtype=torch.bfloat16)},
    )
    assert staged.metadata.total_bytes == 8


def test_multiple_dtype_overrides_include_fp16_and_scalar(dist_ready, monkeypatch):
    manager = _Manager()
    adapter = FSDPTrainerAdapter(
        manager=manager,
        nixl_metadata_endpoint="host:1234",
        wire_dtype_overrides={"projection": torch.float16, "scale": torch.float32},
    )
    state = {
        "projection": torch.ones(2, 3),
        "scale": torch.tensor(1.000123),
        "weights": torch.ones(4),
    }
    staged = _stage(adapter, state, TrainerStagingMode.COPY_TO_DEVICE)
    served = {
        key.split("__", 3)[-1]: value for key, value in manager.registered[0].items()
    }
    assert served["projection"].dtype == torch.float16
    assert served["weights"].dtype == torch.bfloat16
    assert torch.equal(served["scale"], state["scale"])
    assert staged.metadata.total_bytes == 6 * 2 + 4 + 4 * 2


@pytest.mark.parametrize(
    "mode",
    [
        TrainerStagingMode.IN_PLACE,
        TrainerStagingMode.COPY_TO_HOST,
        TrainerStagingMode.COPY_TO_DEVICE,
    ],
)
@pytest.mark.parametrize(
    "dtype,values",
    [
        (torch.int64, [2**53 + 1, -(2**53 + 3)]),
        (torch.int32, [2**24 + 1, -(2**24 + 3)]),
        (torch.int16, [32767, -32768]),
        (torch.int8, [127, -128]),
        (torch.uint8, [255, 0]),
        (torch.bool, [True, False]),
    ],
)
@pytest.mark.parametrize("scalar", [False, True])
def test_copy_serves_integer_tensors_in_their_own_dtype(
    dist_ready, monkeypatch, mode, dtype, values, scalar
):
    if mode is TrainerStagingMode.COPY_TO_HOST:
        _mock_host_allocation_without_accelerator(monkeypatch)
    manager = _Manager()
    adapter = _adapter(manager)
    table = torch.tensor(values[0] if scalar else values, dtype=dtype)
    weight_dtype = (
        torch.bfloat16 if mode is TrainerStagingMode.IN_PLACE else torch.float32
    )
    state = {"weights": torch.ones(4, dtype=weight_dtype), "table": table}
    addresses = None
    for version in range(3):
        table.fill_(values[version % 2])
        staged = _stage(adapter, state, mode)
        staged.publish_ready.wait()
        served = {
            key.split("__", 3)[-1]: value
            for key, value in manager.registered[0].items()
        }
        assert served["weights"].dtype == torch.bfloat16
        assert served["table"].dtype == dtype
        assert torch.equal(served["table"], table)
        assert staged.metadata.total_bytes == 8 + table.numel() * table.element_size()
        published = {
            t.name: t for t in unwrap_rendezvous_blob(staged.metadata.data).tensors
        }
        assert published["table"].dtype == str(dtype)
        assert published["table"].elsize == table.element_size()
        current = {name: value.data_ptr() for name, value in served.items()}
        if addresses is not None:
            assert current == addresses
        addresses = current
    assert len(manager.registered) == 1


def test_copy_rejects_source_dtype_change_before_writing(dist_ready, monkeypatch):
    manager = _Manager()
    adapter = FSDPTrainerAdapter(
        manager=manager,
        nixl_metadata_endpoint="host:1234",
        wire_dtype_overrides={"bias": torch.float32},
    )
    _stage(
        adapter, {"bias": torch.tensor([1.000123])}, TrainerStagingMode.COPY_TO_DEVICE
    )
    arena = next(iter(manager.registered[0].values()))
    before = arena.clone()
    with pytest.raises(ValueError, match="dtype changed"):
        _stage(
            adapter,
            {"bias": torch.tensor([9.0], dtype=torch.bfloat16)},
            TrainerStagingMode.COPY_TO_DEVICE,
        )
    assert torch.equal(arena, before)


def test_rejects_unknown_override_name(dist_ready):
    adapter = FSDPTrainerAdapter(
        manager=_Manager(),
        nixl_metadata_endpoint="host:1234",
        wire_dtype_overrides={"misspelled": torch.float32},
    )
    with pytest.raises(ValueError, match="override.*state_dict"):
        adapter.bind_tensors({"bias": torch.ones(2)})


@pytest.mark.parametrize("dtype", [torch.int32, torch.float8_e4m3fn, "float32"])
def test_rejects_unsupported_wire_dtype(dist_ready, dtype):
    with pytest.raises(ValueError, match="wire dtype"):
        FSDPTrainerAdapter(
            manager=_Manager(),
            nixl_metadata_endpoint="host:1234",
            wire_dtype_overrides={"bias": dtype},
        )


class _Manager:
    agent_name = "trainer-r0"
    nixl_metadata = b"agent-metadata"
    listen_port = 19000

    def __init__(self):
        self.registered = []

    def register_tensors(self, tensors):
        self.registered.append(dict(tensors))
        return self.nixl_metadata


@pytest.fixture
def dist_ready(monkeypatch):
    monkeypatch.setattr(f"{ADAPTER}.dist.is_available", lambda: True)
    monkeypatch.setattr(f"{ADAPTER}.dist.is_initialized", lambda: True)
    monkeypatch.setattr(f"{ADAPTER}.dist.get_rank", lambda: 0)


def _adapter(manager=None):
    return FSDPTrainerAdapter(
        manager=manager or _Manager(), nixl_metadata_endpoint="host:1234"
    )


def _stage(adapter, state_dict, mode=TrainerStagingMode.IN_PLACE):
    return adapter.stage_shard(
        tensors=state_dict,
        staging_mode=mode,
        payload_format=WeightPayloadFormat.FULL_TENSOR,
    )


def test_requires_initialized_distributed_engine(monkeypatch):
    monkeypatch.setattr(f"{ADAPTER}.dist.is_available", lambda: True)
    monkeypatch.setattr(f"{ADAPTER}.dist.is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="distributed process group"):
        _adapter()


def test_logical_shard_id_requires_binding(dist_ready):
    with pytest.raises(RuntimeError, match="bind_tensors"):
        _ = _adapter().logical_shard_id


def test_bind_tensors_validates_state_dict_and_returns_wire_coverage(dist_ready):
    adapter = _adapter()

    binding = adapter.bind_tensors({"w": torch.ones(2, 4)})
    assert len(binding) == 64
    assert adapter.logical_shard_id == binding
    assert not adapter._manager.registered
    assert adapter._arenas == {}
    assert _adapter().bind_tensors({"w": torch.zeros(2, 4)}) == binding
    assert _adapter().bind_tensors({"w": torch.zeros(4, 4)}) != binding
    assert _adapter().bind_tensors({"w": torch.ones(2, 4, dtype=torch.bfloat16)}) == binding
    with pytest.raises(RuntimeError, match="coverage changed"):
        adapter.bind_tensors({"w": torch.ones(4, 4)})
    with pytest.raises(TypeError, match="state_dict"):
        adapter.bind_tensors([torch.ones(2, 4)])

    staged = _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.bfloat16)})
    assert binding == hashlib.sha256(
        bound_tensor_manifest(json.loads(staged.metadata.data)["tensors"])
    ).hexdigest()


def test_in_place_stage_registers_once(dist_ready):
    manager = _Manager()
    adapter = _adapter(manager)
    state_dict = {"w": torch.ones(2, 4, dtype=torch.bfloat16)}

    staged = _stage(adapter, state_dict)

    assert staged.metadata.tensor_count == 1
    assert staged.metadata.total_bytes == 2 * 4 * 2  # bf16 elsize
    assert staged.metadata.transport == "NIXL"
    staged.publish_ready.wait()  # IN_PLACE performs no copy: no-op

    # Re-staging the same weights must not re-register (setup is one-time).
    _stage(adapter, state_dict)
    assert len(manager.registered) == 1


def test_warm_stage_reuses_structural_manifest(dist_ready, monkeypatch):
    monkeypatch.delenv("MX_RESHARD_PUBLISH_DIGEST", raising=False)
    adapter = _adapter()
    state_dict = {"w": torch.ones(2, 4, dtype=torch.bfloat16)}

    first = _stage(adapter, state_dict)
    state_dict["w"].fill_(2)
    second = _stage(adapter, state_dict)

    assert second.metadata.data == first.metadata.data
    assert second.metadata.total_bytes == first.metadata.total_bytes


def test_digest_mode_refreshes_checksums_with_stable_metadata(dist_ready, monkeypatch) -> None:
    monkeypatch.setenv("MX_RESHARD_PUBLISH_DIGEST", "1")
    adapter = _adapter()
    state_dict = {"w": torch.ones(2, 4, dtype=torch.bfloat16)}

    first = _stage(adapter, state_dict)
    state_dict["w"].fill_(2)
    second = _stage(adapter, state_dict)

    assert second.metadata.data == first.metadata.data
    assert second.checksums != first.checksums
    assert second.metadata.total_bytes == first.metadata.total_bytes


def test_in_place_rejects_a_moved_source(dist_ready):
    adapter = _adapter()
    _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.bfloat16)})

    # Same name/shape/dtype but fresh storage: the registered address is stale.
    with pytest.raises(NotImplementedError, match="source storage moved"):
        _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.bfloat16)})


def test_stage_rejects_a_changed_tensor_set(dist_ready):
    adapter = _adapter()
    state_dict = {"w": torch.ones(2, 4, dtype=torch.bfloat16)}
    _stage(adapter, state_dict)

    state_dict["b"] = torch.ones(4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tensor set changed"):
        _stage(adapter, state_dict)


def test_stage_rejects_a_changed_shard_geometry(dist_ready):
    adapter = _adapter()
    _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.bfloat16)})

    # Same name, different local shape: geometry must stay fixed after initialize.
    with pytest.raises(ValueError, match="shard geometry changed"):
        _stage(adapter, {"w": torch.ones(4, 4, dtype=torch.bfloat16)})


def test_in_place_requires_wire_dtype_source(dist_ready):
    adapter = _adapter()
    with pytest.raises(NotImplementedError, match="use COPY_TO_HOST to cast"):
        _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.float32)})


def test_in_place_requires_contiguous_source(dist_ready):
    adapter = _adapter()
    strided = torch.ones(4, 4, dtype=torch.bfloat16).t()
    with pytest.raises(NotImplementedError, match="contiguous"):
        _stage(adapter, {"w": strided})


def test_staging_mode_cannot_change_after_initialize(dist_ready):
    adapter = _adapter()
    _stage(adapter, {"w": torch.ones(2, 4, dtype=torch.bfloat16)})

    with pytest.raises(ValueError, match="initialized for"):
        _stage(
            adapter,
            {"w": torch.ones(2, 4, dtype=torch.bfloat16)},
            mode=TrainerStagingMode.COPY_TO_DEVICE,
        )


def test_unsupported_staging_mode_is_rejected(dist_ready):
    adapter = _adapter()
    with pytest.raises(NotImplementedError, match="WRITE_TO_STORAGE"):
        _stage(
            adapter,
            {"w": torch.ones(2, 4, dtype=torch.bfloat16)},
            mode=TrainerStagingMode.WRITE_TO_STORAGE,
        )


def test_unsupported_payload_format_is_rejected(dist_ready):
    adapter = _adapter()
    with pytest.raises(NotImplementedError, match="XOR_DELTA"):
        adapter.stage_shard(
            tensors={"w": torch.ones(2, 4, dtype=torch.bfloat16)},
            staging_mode=TrainerStagingMode.IN_PLACE,
            payload_format=WeightPayloadFormat.XOR_DELTA,
        )


def test_non_dict_tensors_is_rejected(dist_ready):
    adapter = _adapter()
    with pytest.raises(TypeError, match="state_dict"):
        _stage(adapter, [torch.ones(2, 4, dtype=torch.bfloat16)])


class _FakeEvent:
    def __init__(self):
        self.recorded_on = None
        self.waits = 0

    def record(self, stream):
        self.recorded_on = stream

    def synchronize(self):
        self.waits += 1


class _FakeDeviceModule:
    """Stand-in for torch.cuda / torch.xpu that records how it was driven."""

    def __init__(self):
        self.requested = []
        self.streams_for = []
        self.events = []

    def Event(self):
        event = _FakeEvent()
        self.events.append(event)
        return event

    def current_stream(self, device=None):
        self.streams_for.append(device)
        return f"stream:{device}"


def _unexpected_cuda_call(*args, **kwargs):
    raise AssertionError("the snapshot fence must not touch the process CUDA device")


@pytest.fixture
def device_module(monkeypatch):
    module = _FakeDeviceModule()

    def get_device_module(device):
        module.requested.append(device)
        return module

    monkeypatch.setattr(torch, "get_device_module", get_device_module)
    return module


def test_device_fence_records_on_each_device_stream(device_module):
    xpu0, xpu1 = torch.device("xpu:0"), torch.device("xpu:1")

    fence = FSDPTrainerAdapter._device_fence([xpu1, xpu0, xpu1])

    # One event per distinct device, each from that device's own module and
    # recorded on that device's stream rather than the process current stream.
    assert device_module.requested == [xpu0, xpu1]
    assert device_module.streams_for == [xpu0, xpu1]
    assert [e.recorded_on for e in device_module.events] == [
        "stream:xpu:0",
        "stream:xpu:1",
    ]

    assert [e.waits for e in device_module.events] == [0, 0]
    fence.wait()
    assert [e.waits for e in device_module.events] == [1, 1]


def test_device_fence_ignores_the_process_cuda_device(device_module, monkeypatch):
    # The fence must come from the device's own module, so a non-CUDA
    # accelerator never reaches torch.cuda.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", _unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "Event", _unexpected_cuda_call)

    FSDPTrainerAdapter._device_fence([torch.device("xpu:0")]).wait()

    assert device_module.requested == [torch.device("xpu:0")]


def test_cpu_snapshot_needs_no_device_fence(dist_ready, device_module):
    staged = _stage(
        _adapter(),
        {"w": torch.ones(2, 4, dtype=torch.bfloat16)},
        mode=TrainerStagingMode.COPY_TO_DEVICE,
    )
    staged.publish_ready.wait()

    assert device_module.requested == []


def test_host_arena_needs_no_alloc_scope(monkeypatch):
    monkeypatch.setattr(
        f"{ADAPTER}.accelerator_backend_for",
        Mock(side_effect=AssertionError("host memory has no accelerator backend")),
    )

    assert isinstance(FSDPTrainerAdapter._registered_alloc_scope("cpu"), nullcontext)


def test_arena_alloc_scope_follows_the_arena_device(monkeypatch):
    backend, scope = object(), object()
    backend_for = Mock(return_value=backend)
    scope_for = Mock(return_value=scope)
    monkeypatch.setattr(f"{ADAPTER}.accelerator_backend_for", backend_for)
    monkeypatch.setattr(f"{ADAPTER}.registered_buffer_alloc_scope", scope_for)

    xpu1 = torch.device("xpu:1")
    assert FSDPTrainerAdapter._registered_alloc_scope(xpu1) is scope
    backend_for.assert_called_once_with(xpu1)
    scope_for.assert_called_once_with(backend, device=xpu1)


def test_device_arenas_are_allocated_inside_their_alloc_scope(dist_ready, monkeypatch):
    scoped_devices = []
    inside = []
    allocations = []
    empty = torch.empty

    class _Scope:
        def __enter__(self):
            inside.append(True)

        def __exit__(self, *exc):
            inside.pop()

    def alloc_scope(device):
        scoped_devices.append(device)
        return _Scope()

    def allocate(*args, **kwargs):
        if "pin_memory" in kwargs:
            allocations.append((kwargs["device"], bool(inside)))
        return empty(*args, **kwargs)

    monkeypatch.setattr(
        FSDPTrainerAdapter, "_registered_alloc_scope", staticmethod(alloc_scope)
    )
    monkeypatch.setattr(f"{ADAPTER}.torch.empty", allocate)
    state = {"a": torch.ones(2), "b": torch.ones(3)}

    _stage(_adapter(), state, TrainerStagingMode.COPY_TO_DEVICE).publish_ready.wait()

    cpu = torch.device("cpu")
    assert scoped_devices == [cpu, cpu]
    assert allocations == [(cpu, True), (cpu, True)]


@pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="requires XPU"
)
def test_xpu_device_snapshot_is_fenced_on_the_arena_device(dist_ready):
    manager = _Manager()
    adapter = _adapter(manager)
    device = torch.device("xpu", torch.xpu.current_device())
    addresses = None
    for value in (1.000123, 2.000321, 3.001234):
        state = {
            "w": torch.full((128, 256), value, device=device, dtype=torch.float32).t()
        }
        staged = _stage(adapter, state, TrainerStagingMode.COPY_TO_DEVICE)
        staged.publish_ready.wait()
        (served,) = manager.registered[0].values()
        assert served.device == device
        assert torch.equal(served.cpu(), torch.full((256, 128), value).bfloat16())
        if addresses is not None:
            assert served.data_ptr() == addresses
        addresses = served.data_ptr()
    assert len(manager.registered) == 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)
def test_cuda_arena_uses_classic_pool_when_another_device_is_current(dist_ready):
    from modelexpress_rl.refit.reshard import cuda_pool

    manager = _Manager()
    arena_device = torch.device("cuda", 0)
    previous = torch.cuda.current_device()
    torch.cuda.set_device(1)
    try:
        # Several shards: each arena re-enters the pool scope on the arena device.
        state = {
            name: torch.ones(64, 64, device=arena_device) for name in ("a", "b", "c")
        }
        _stage(_adapter(manager), state, TrainerStagingMode.COPY_TO_DEVICE).publish_ready.wait()
    finally:
        torch.cuda.set_device(previous)

    served = list(manager.registered[0].values())
    assert [t.device for t in served] == [arena_device] * 3
    segments = torch.cuda.memory_snapshot()
    pools = [
        segment.get("segment_pool_id")
        for t in served
        for segment in segments
        if segment["address"] <= t.data_ptr() < segment["address"] + segment["total_size"]
    ]
    assert pools == [tuple(cuda_pool._get_pool(0).id)] * 3


def test_host_staging_without_accelerator_rejects_before_allocation(
    dist_ready, monkeypatch
):
    manager = _Manager()
    adapter = _adapter(manager)
    source = torch.ones(2, dtype=torch.float32)
    allocate = Mock(side_effect=AssertionError("must reject before allocation"))
    monkeypatch.setattr(f"{ADAPTER}.torch.accelerator.is_available", lambda: False)
    monkeypatch.setattr(f"{ADAPTER}.torch.empty", allocate)

    with pytest.raises(
        RuntimeError, match="COPY_TO_HOST staging requires an accelerator"
    ):
        _stage(adapter, {"w": source}, TrainerStagingMode.COPY_TO_HOST)

    allocate.assert_not_called()
    assert manager.registered == []


def test_host_snapshot_survives_source_mutation_and_rematerialization(
    dist_ready, monkeypatch
):
    _mock_host_allocation_without_accelerator(monkeypatch)
    manager = _Manager()
    adapter = _adapter(manager)
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    staged = _stage(adapter, {"w": source}, TrainerStagingMode.COPY_TO_HOST)
    staged.publish_ready.wait()
    (served,) = staged.buffer_owner
    assert served.device.type == "cpu"
    assert served.is_contiguous()
    assert torch.equal(served, source.bfloat16())
    snapshot = served.clone()
    address = served.data_ptr()
    source.fill_(-1)
    assert torch.equal(served, snapshot)
    for value in (7, 11):
        next_source = torch.full((4, 3), value, dtype=torch.float32)
        next_stage = _stage(
            adapter, {"w": next_source}, TrainerStagingMode.COPY_TO_HOST
        )
        next_stage.publish_ready.wait()
        assert next_stage.metadata.data == staged.metadata.data
        assert served.data_ptr() == address
        assert torch.equal(served, next_source.bfloat16())
    assert len(manager.registered) == 1
    (published,) = unwrap_rendezvous_blob(staged.metadata.data).tensors
    assert published.shards[0].memory_type == "DRAM"


@pytest.mark.skipif(
    not _HAS_CUDA_OR_XPU, reason="requires CUDA or XPU pinned host copies"
)
def test_accelerator_host_snapshot_fences_nondefault_stream_and_preserves_fp32(
    dist_ready,
):
    manager = _Manager()
    adapter = FSDPTrainerAdapter(
        manager=manager,
        nixl_metadata_endpoint="host:1234",
        wire_dtype_overrides={"bias": torch.float32},
    )
    device = torch.accelerator.current_accelerator()
    device_module = torch.get_device_module(device)
    stream = device_module.Stream()
    addresses = None
    for value in (1.000123, 2.000321, 3.001234):
        with device_module.stream(stream):
            state = {
                "w": torch.full(
                    (128, 256), value, device=device, dtype=torch.float32
                ).t(),
                "bias": torch.tensor([value], device=device, dtype=torch.float32),
            }
            staged = _stage(adapter, state, TrainerStagingMode.COPY_TO_HOST)
        staged.publish_ready.wait()
        served = {k.split("__", 3)[-1]: v for k, v in manager.registered[0].items()}
        assert all(t.is_pinned() and t.device.type == "cpu" for t in served.values())
        assert torch.equal(served["w"], torch.full((256, 128), value).bfloat16())
        assert torch.equal(served["bias"], torch.tensor([value], dtype=torch.float32))
        current = {k: t.data_ptr() for k, t in served.items()}
        if addresses is not None:
            assert current == addresses
        addresses = current
    assert len(manager.registered) == 1


@pytest.mark.parametrize("change", ["shape", "mesh", "placements"])
def test_dtensor_geometry_cache_refreshes_weights_and_checks_layout(
    dist_ready, monkeypatch, change
):
    from torch.distributed.tensor import DTensor, Shard

    from modelexpress_rl.train.engines.fsdp import publisher

    geometry = Mock(return_value=((2, 2), (0, 0)))
    monkeypatch.setattr(publisher, "compute_local_shape_and_global_offset", geometry)
    mesh = object()

    def weight(value):
        tensor = Mock(spec=DTensor)
        tensor.shape = torch.Size((4, 2))
        tensor.device_mesh = mesh
        tensor.placements = (Shard(0),)
        tensor.to_local.return_value = torch.full((2, 2), value, dtype=torch.bfloat16)
        return tensor

    manager = _Manager()
    adapter = _adapter(manager)
    adapter.bind_tensors({"w": weight(0)})
    for value in (1, 2):
        staged = _stage(adapter, {"w": weight(value)}, TrainerStagingMode.COPY_TO_DEVICE)
        staged.publish_ready.wait()
        arena = next(iter(manager.registered[0].values()))
        assert torch.all(arena == value)
    geometry.assert_called_once()

    changed = weight(3)
    if change == "shape":
        changed.shape = torch.Size((6, 2))
    elif change == "mesh":
        changed.device_mesh = object()
    else:
        changed.placements = (Shard(1),)
    geometry.return_value = ((2, 2), (2, 0))
    with pytest.raises(ValueError, match="geometry changed"):
        _stage(adapter, {"w": changed}, TrainerStagingMode.COPY_TO_DEVICE)
    assert geometry.call_count == 2
    assert torch.all(arena == 2)
