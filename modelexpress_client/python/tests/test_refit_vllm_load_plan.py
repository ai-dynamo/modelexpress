# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
import torch

from modelexpress_rl.inference.methods.load_time_tensor import (
    InstallTimeTensorNixlUpdateMethod,
)
from modelexpress_rl.inference.plan import (
    PreparedStreamingTensors,
    ResolvedTrainerSource,
    SourceReplayBatch,
    StreamingSettings,
    WeightSource,
)
from modelexpress_rl.inference.session import WeightUpdateSession
from modelexpress_rl.inference.trainer_plan import TrainerTransferPlan
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transfer_plan import SourceInfo
from modelexpress_rl.train import WeightPayloadFormat
from modelexpress_rl.version import MeshIdentity


@pytest.mark.parametrize("bounded", [False, True])
def test_deferred_transfer_prepares_only_during_application(bounded):
    events = []
    values = {"weight": torch.arange(4.0)}

    class Transfer:
        bounded_staging = bounded

        def reserve_staging(self):
            events.append("reserve")

        def prepare(self, **kwargs):
            events.append("prepare")
            return SimpleNamespace(metrics={"plan_cache_hits": 0}, replay_id=uuid4())

        def stage(self, prepared):
            events.append("read")
            return SimpleNamespace(tensors=values, metrics={"bytes_received": 16})

        def iter_bounded(self, prepared, metrics):
            yield self.stage(prepared).tensors

    method = InstallTimeTensorNixlUpdateMethod(transfer=Transfer())
    prepared = method.prepare(
        version=SimpleNamespace(version_id="v1"),
        source=ResolvedTrainerSource(SimpleNamespace()),
    )
    assert events == []
    assert isinstance(prepared, PreparedStreamingTensors)
    installed = []
    with prepared.consume(lambda: None):
        prepared.apply(lambda batch: installed.append(batch["weight"].clone()))
    assert events == ["reserve", "prepare", "read"]
    torch.testing.assert_close(installed[0], torch.tensor([0.0, 1.0, 2.0, 3.0]))
    method.release(prepared)


@pytest.fixture
def planned_engine(monkeypatch):
    events = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Parameter(torch.zeros(12, 4), requires_grad=False)
            self.router = torch.nn.Parameter(
                torch.zeros(4, dtype=torch.float64), requires_grad=False
            )
            self.bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
            self._ckpt_param_names = frozenset(dict(self.named_parameters()))
            self._required_params = set()
            self.loaded = set()
            self.active = False
            self.plannable = True
            self.derived = 0.0

        def forward(self):
            return self.qkv

        def compute_logits(self, hidden):
            return hidden

        def compute_logits_local(self, hidden):
            return hidden

        def load_weights(self, weights):
            for name, value in weights:
                if name != "bias":
                    raise AssertionError(f"unexpected loader fallback {name}")
                self.bias.copy_(value * 2)
                self.loaded.add("bias")
            return {"bias"}

    model = Model()

    def check_plannable(model):
        if not model.plannable:
            raise RuntimeError("unsupported configuration")

    def start_reload(model):
        events.append("start")
        model.active = True
        model.loaded.clear()

    def finish_reload(model, config, device):
        required = {"qkv", "router", "bias"}
        if hasattr(model, "scale"):
            required.add("scale")
        if hasattr(model, "mirror"):
            required.add("mirror.weight")
        if model.loaded != required:
            raise RuntimeError("incomplete update")
        events.append("finish")
        model.derived = model.qkv.sum().item()
        model.active = False

    class Plan:
        def get_boxes(self, name):
            if name == "unused":
                return None
            return (((4, 8), (0, 4)),) if name in ("q", "k", "v") else (((0, 4),),)

        def get_dest(self, name):
            if name in ("q", "k", "v"):
                offset = {"q": 0, "k": 4, "v": 8}[name]
                box = self.get_boxes(name)[0]
                destinations = [(box, model.qkv[offset : offset + 4])]
                if name == "q" and hasattr(model, "mirror"):
                    destinations.append((box, model.mirror.weight))
                return destinations
            if name == "router":
                return [(self.get_boxes(name)[0], model.router)]
            if name == "scale":
                return [(self.get_boxes(name)[0], model.scale)]
            if name == "unused":
                return []
            return None

    def plan_loads(model, metadata):
        assert model.active
        events.append("plan")
        expected = {"q", "k", "v", "router", "bias", "unused"}
        if hasattr(model, "scale"):
            expected.add("scale")
        declared = {m.name for m in metadata}
        assert declared <= expected
        plan = Plan()
        plan.entries = {}
        for name in declared:
            destinations = plan.get_dest(name)
            writes = None
            if destinations is not None:
                writes = []
                for _, tensor in destinations:
                    if hasattr(model, "mirror") and tensor is model.mirror.weight:
                        writes.append(SimpleNamespace(module="mirror", tensor="weight"))
                    else:
                        target = "qkv" if name in ("q", "k", "v") else name
                        writes.append(SimpleNamespace(module="", tensor=target))
            plan.entries[name] = SimpleNamespace(writes=writes)
        return plan

    reload_module = ModuleType("vllm.model_executor.model_loader.reload")
    reload_module.LoadPlan = Plan
    reload_module.check_plannable = check_plannable
    reload_module.start_reload = start_reload
    reload_module.finish_reload = finish_reload
    reload_module.plan_loads = plan_loads
    monkeypatch.setitem(sys.modules, reload_module.__name__, reload_module)
    direct_module = ModuleType("vllm.model_executor.model_loader.reload.direct")
    direct_module.mark_loaded = lambda model, name: model.loaded.add(name)
    monkeypatch.setitem(sys.modules, direct_module.__name__, direct_module)
    base_module = ModuleType("vllm.distributed.weight_transfer.base")
    base_module.ParamMeta = lambda name, dtype, shape: SimpleNamespace(
        name=name, dtype=dtype, shape=shape
    )
    monkeypatch.setitem(sys.modules, base_module.__name__, base_module)
    config_module = ModuleType("vllm.config")
    config_module.set_current_vllm_config = lambda config: nullcontext()
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)

    def convert(weights):
        stack = weights.pop("stack")
        weights.update({name: stack[i] for i, name in enumerate(("q", "k", "v"))})
        return weights

    return _test_installer(model, convert), model, events


def _test_installer(model, convert):
    from modelexpress_rl.inference.engines.vllm.load_plan import (
        _LoadPlanDirectInstaller,
    )

    return _LoadPlanDirectInstaller(
        model=model,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1)
        ),
        model_config=SimpleNamespace(enforce_eager=False),
        device=torch.device("cpu"),
        convert_native_to_hf=convert,
    )


@pytest.mark.parametrize("enabled", [None, "1", "0"])
@pytest.mark.parametrize(
    "sources, support, expected",
    [
        ((WeightSource.TRAINER,), "supported", "direct"),
        ((WeightSource.GENERATOR, WeightSource.TRAINER), "supported", "direct"),
        ((WeightSource.TRAINER,), "missing", "layerwise"),
        ((WeightSource.TRAINER,), "unknown", "layerwise"),
        ((WeightSource.TRAINER,), "partial", "layerwise"),
        ((WeightSource.TRAINER,), "unsupported", "layerwise"),
        ((WeightSource.GENERATOR,), "supported", "layerwise"),
        ((WeightSource.OBJECT_STORAGE,), "supported", "layerwise"),
        (
            (WeightSource.GENERATOR, WeightSource.OBJECT_STORAGE),
            "supported",
            "layerwise",
        ),
    ],
)
def test_installer_selection(
    planned_engine, monkeypatch, enabled, sources, support, expected
):
    from modelexpress_rl.inference.engines.vllm import _create_installer
    from modelexpress_rl.inference.engines.vllm.layerwise import (
        _LazyWeightLayerwiseInstaller,
    )
    from modelexpress_rl.inference.engines.vllm.load_plan import (
        _LoadPlanDirectInstaller,
    )

    _, model, events = planned_engine
    key = "MX_REFIT_VLLM_ENABLE_LOAD_PLAN"
    if enabled is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, enabled)
    reload_api = sys.modules["vllm.model_executor.model_loader.reload"]
    if support == "missing":
        monkeypatch.delattr(reload_api, "start_reload")
    elif support == "unknown":
        del model._ckpt_param_names
    elif support == "partial":
        monkeypatch.delattr(reload_api.LoadPlan, "get_dest")
    elif support == "unsupported":
        model.plannable = False
    if enabled == "0" or WeightSource.TRAINER not in sources:
        monkeypatch.setattr(
            reload_api, "check_plannable", lambda _: pytest.fail("unexpected probe")
        )

    installer = _create_installer(
        source_order=sources,
        model=model,
        vllm_config=SimpleNamespace(),
        model_config=SimpleNamespace(),
        device=torch.device("cpu"),
    )
    assert type(installer) is (
        _LoadPlanDirectInstaller
        if expected == "direct" and enabled != "0"
        else _LazyWeightLayerwiseInstaller
    )
    assert events == []


def apply_values(
    installer, sources, *, fail=False, corrupt_replay=False, plans=None, arena=512
):
    def batches():
        capture, layout = installer.capture(
            [
                (name, value.dtype, tuple(value.shape))
                for name, value in sorted(sources.items())
            ]
        )
        if plans is not None:
            source_info, source_bytes = {}, {}
            for name, value in sources.items():
                shards = []
                axis = 1 if value.ndim == 2 else 0
                for rank, part in enumerate(value.chunk(2, dim=axis)):
                    part = part.contiguous()
                    offset = [0] * value.ndim
                    offset[axis] = rank * ((value.shape[axis] + 1) // 2)
                    origin = tuple(offset)
                    session = f"rank{rank}"
                    shards.append(
                        Shard(
                            origin,
                            tuple(part.shape),
                            session,
                            part.data_ptr(),
                            part.element_size(),
                        )
                    )
                    source_bytes[session, name] = part.view(torch.uint8).flatten()
                source_info[name] = SourceInfo(
                    tuple(value.shape), value.dtype, value.element_size(), shards
                )
            compiled = TrainerTransferPlan.compile(
                mesh_identity=MeshIdentity("trainer", 1),
                capture=capture,
                parameter_layout=layout,
                sources=source_info,
                streaming=StreamingSettings(2 * arena, staging_buffers=2),
            )
            plans.append(compiled)
            for batch in compiled.batches:
                writes = []
                for pull in batch.transfer_plan.full_pulls:
                    staged = torch.zeros(pull.global_shape, dtype=pull.dtype)
                    target = staged.view(torch.uint8).flatten()
                    for read in pull.segments:
                        buffer = compiled.transfer_plan.source_buffers[
                            read.source_buffer
                        ]
                        raw = source_bytes[buffer.source_slot_id, buffer.src_name]
                        target[read.dst_byte : read.dst_byte + read.nbytes].copy_(
                            raw[read.src_byte : read.src_byte + read.nbytes]
                        )
                    writes.extend(
                        zip(pull.copy_indices, pull.copies, [staged] * len(pull.copies))
                    )
                yield SourceReplayBatch(tuple(writes), capture.replay_id)
            return
        for index, recorded in enumerate(capture.copies):
            if fail and index == 1:
                raise RuntimeError("read failed")
            yield SourceReplayBatch(
                writes=((index, recorded, sources[recorded.src_name]),),
                replay_id=uuid4() if corrupt_replay else capture.replay_id,
            )

    prepared = PreparedStreamingTensors(batches, uuid4(), {})
    return installer.install(prepared)


def source_values(offset=0):
    return {
        "stack": torch.arange(96.0).reshape(3, 8, 4) + offset,
        "router": torch.tensor([0.25, 0.5, 0.75, 1.0]) + offset,
        "bias": torch.tensor([1.0, 2.0, 3.0, 4.0]) + offset,
        "unused": torch.ones(4),
    }


def test_load_plan_installs_native_shards_casts_and_loader_fallback(planned_engine):
    installer, model, events = planned_engine
    addresses = [p.data_ptr() for p in model.parameters()]
    for offset in (0, 100, 0):
        sources = source_values(offset)
        apply_values(installer, sources)
        torch.testing.assert_close(
            model.qkv, sources["stack"][:, 4:8, :].reshape(12, 4)
        )
        torch.testing.assert_close(model.router, sources["router"].double())
        torch.testing.assert_close(model.bias, sources["bias"] * 2)
        assert model.derived == model.qkv.sum().item()
        assert [p.data_ptr() for p in model.parameters()] == addresses
    assert events.count("plan") == 1
    assert events.count("start") == events.count("finish") == 3


def test_load_plan_rejects_capture_outside_reload(planned_engine):
    installer, _, events = planned_engine
    with pytest.raises(RuntimeError, match="reload"):
        installer.capture([])
    assert events == []


def test_load_plan_refuses_unsupported_model_before_mutation(planned_engine):
    installer, model, events = planned_engine
    model.plannable = False
    with pytest.raises(RuntimeError, match="unsupported"):
        apply_values(installer, source_values())
    assert events == []
    assert torch.count_nonzero(model.qkv) == 0


@pytest.mark.parametrize("corrupt_replay", [False, True])
def test_load_plan_failure_never_finalizes_partial_weights(
    planned_engine, corrupt_replay
):
    installer, model, events = planned_engine
    with pytest.raises(RuntimeError):
        apply_values(
            installer,
            source_values(),
            fail=not corrupt_replay,
            corrupt_replay=corrupt_replay,
        )
    assert "finish" not in events
    assert model.derived == 0
    with pytest.raises(RuntimeError, match="recreate"):
        model()
    with pytest.raises(RuntimeError, match="recreate"):
        model.compute_logits(model.qkv)
    with pytest.raises(RuntimeError, match="recreate"):
        model.compute_logits_local(model.qkv)
    with pytest.raises(RuntimeError, match="recreate"):
        apply_values(installer, source_values())
    assert events.count("start") == 1


@pytest.mark.parametrize("phase", ["_start_reload", "_finish_reload", "_synchronize"])
def test_failed_reload_lifecycle_fences_model(planned_engine, monkeypatch, phase):
    installer, model, _ = planned_engine

    def fail(*args):
        raise RuntimeError("backend failed")

    monkeypatch.setattr(installer, phase, fail)
    with pytest.raises(RuntimeError, match="failed"):
        apply_values(installer, source_values())
    with pytest.raises(RuntimeError, match="recreate"):
        model()
    with pytest.raises(RuntimeError, match="recreate"):
        model.compute_logits(model.qkv)
    with pytest.raises(RuntimeError, match="recreate"):
        _ = installer.capabilities


def _pad_qkv(model):
    model.qkv.weight_loader_numel = model.qkv.numel()
    model.qkv.data = torch.zeros(16, 4)


def test_direct_plan_excludes_declared_padding(planned_engine):
    installer, model, _ = planned_engine
    _pad_qkv(model)
    sources = source_values()
    apply_values(installer, sources)

    torch.testing.assert_close(model.qkv[:12], sources["stack"][:, 4:8].reshape(12, 4))
    assert not model.qkv[12:].count_nonzero()


@pytest.mark.parametrize("missing", ["q", "k", "v"])
@pytest.mark.parametrize("padded", [False, True])
def test_direct_plan_rejects_incomplete_fused_target(planned_engine, missing, padded):
    installer, model, events = planned_engine
    if padded:
        _pad_qkv(model)
    installer._convert_native_to_hf = None
    sources = source_values()
    sources.update(zip(("q", "k", "v"), sources.pop("stack").unbind()))
    del sources[missing]

    with pytest.raises(RuntimeError, match="incomplete.*qkv: planned 128 of 192 bytes"):
        apply_values(installer, sources)
    assert events == ["start", "plan"]
    assert not model.loaded
    assert not model.qkv.count_nonzero()


@pytest.mark.parametrize("change", ["offset", "stride"])
def test_direct_plan_rejects_rebound_view(planned_engine, change):
    installer, model, events = planned_engine
    storage = torch.zeros(96)
    model.qkv.data = storage[:48].view(12, 4)
    apply_values(installer, source_values())
    old = storage.clone()
    model.qkv.data = (
        storage[48:].view(12, 4) if change == "offset" else storage[:48].view(4, 12).t()
    )
    with pytest.raises(RuntimeError, match="storage|layout"):
        apply_values(installer, source_values(100))
    assert events.count("start") == 1
    torch.testing.assert_close(storage, old)


def test_load_plan_rejects_moved_destination_storage(planned_engine):
    installer, model, events = planned_engine
    apply_values(installer, source_values())
    model.qkv.data = model.qkv.clone()
    with pytest.raises(RuntimeError, match="storage|layout"):
        apply_values(installer, source_values(100))
    assert events.count("finish") == 1


def test_load_plan_reuses_bounded_trainer_shard_geometry(planned_engine):
    installer, model, _ = planned_engine
    # A noncontiguous live destination must retain its storage and strides.
    model.qkv.data = torch.zeros(4, 12).t()
    address = model.qkv.data_ptr()
    plans = []
    sources = source_values()
    apply_values(installer, sources, plans=plans)
    torch.testing.assert_close(model.qkv, sources["stack"][:, 4:8, :].reshape(12, 4))
    torch.testing.assert_close(model.router, sources["router"].double())
    assert model.qkv.data_ptr() == address
    assert model.qkv.stride() == (1, 12)
    assert plans[0].transfer_plan.bytes_planned() == 224
    assert plans[0].arena_bytes <= 512
    names = [s.checkpoint_name for s in installer._load_plan.slices]
    assert names == ["bias", "k", "q", "router", "v"]


def test_load_plan_coarsens_column_reads_within_each_packed_weight(
    planned_engine, monkeypatch
):
    monkeypatch.setenv("MX_RESHARD_MAX_SEGMENTS_PER_COPY", "2")
    installer, model, _ = planned_engine
    sources = source_values()
    # The entire stack fits in the arena, but only rows 4:8 of each weight
    # should be fetched when the four column reads exceed the descriptor limit.
    stack = sources["stack"] = torch.arange(120.0).reshape(3, 8, 5)
    plans = []
    apply_values(installer, sources, plans=plans)

    torch.testing.assert_close(model.qkv, stack[:, 4:8, :4].reshape(12, 4))
    expected = stack[:, 4:8].nbytes + sources["router"].nbytes + sources["bias"].nbytes
    assert plans[0].transfer_plan.bytes_planned() == expected


def test_load_plan_rejects_value_changing_trainer_conversion(planned_engine):
    installer, _, events = planned_engine
    original = installer._convert_native_to_hf
    installer._convert_native_to_hf = lambda values: {
        name: value + 1 for name, value in original(values).items()
    }
    with pytest.raises(RuntimeError, match="unsupported|Unsupported"):
        apply_values(installer, source_values())
    assert events == []


def test_load_plan_install_does_not_record_autograd_operations(planned_engine):
    installer, model, events = planned_engine
    model.qkv.requires_grad_(True)
    apply_values(installer, source_values())
    assert model.qkv.grad_fn is None
    assert "finish" in events


@pytest.mark.parametrize("use_reference", [False, True])
def test_load_plan_replays_trainer_conversion_before_box_selection(
    planned_engine, use_reference
):
    installer, model, events = planned_engine
    original = installer._convert_native_to_hf

    def convert(values):
        values["stack"] = values["stack"].transpose(1, 2).contiguous()
        values["router"] = (
            values["router"].to(values["bias"])
            if use_reference
            else values["router"].half()
        )
        values["bias"].zero_()
        return original(values)

    installer._convert_native_to_hf = convert
    sources = source_values()
    sources["stack"] = torch.arange(96.0).reshape(3, 4, 8)
    sources["bias"] = sources["bias"].half()
    sources["router"][0] = 0.123456
    apply_values(installer, sources, plans=[])
    expected = sources["stack"].transpose(1, 2)[:, 4:8].reshape(12, 4)
    torch.testing.assert_close(model.qkv, expected)
    torch.testing.assert_close(model.router, sources["router"].half().double())
    assert torch.count_nonzero(model.bias) == 0
    assert torch.count_nonzero(sources["bias"]) == 4
    assert events == ["start", "plan", "finish"]


def test_load_plan_accounts_for_persistent_buffers(planned_engine):
    installer, model, events = planned_engine
    model.register_buffer("scale", torch.zeros(4))
    sources = {**source_values(), "scale": torch.tensor([0.5, 1.0, 1.5, 2.0])}
    apply_values(installer, sources)
    torch.testing.assert_close(model.scale, sources["scale"])
    model.scale = model.scale.clone()
    with pytest.raises(RuntimeError, match="storage|layout"):
        apply_values(installer, sources)
    assert events.count("finish") == 1


def test_load_plan_reads_shared_box_once_and_marks_only_planned_names(planned_engine):
    installer, model, events = planned_engine
    model.mirror = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
    model.register_buffer("alias", model.qkv.detach())
    plans = []
    for offset in (0, 100):
        sources = source_values(offset)
        apply_values(installer, sources, plans=plans)
        expected = sources["stack"][0, 4:8]
        torch.testing.assert_close(model.qkv[:4], expected)
        torch.testing.assert_close(model.mirror.weight, expected.double())
        assert plans[-1].transfer_plan.bytes_planned() == 224
        assert "alias" not in model.loaded
    assert events.count("plan") == 1


def test_cached_transfer_starts_reload_without_recapture(planned_engine):
    installer, model, events = planned_engine
    apply_values(installer, source_values())
    capture = installer._load_plan.capture
    sources = source_values(100)
    writes = tuple(
        (i, copy, sources[copy.src_name]) for i, copy in enumerate(capture.copies)
    )
    batch = SourceReplayBatch(writes, capture.replay_id)
    installer.install(PreparedStreamingTensors(lambda: iter([batch]), None, {}))
    assert events == ["start", "plan", "finish", "start", "finish"]
    torch.testing.assert_close(model.qkv, sources["stack"][:, 4:8].reshape(12, 4))


@pytest.mark.parametrize("transposed", [False, True])
def test_direct_replay_interleaves_packed_trainer_columns(
    planned_engine, monkeypatch, transposed
):
    monkeypatch.setenv("MX_RESHARD_MAX_SEGMENTS_PER_COPY", "2")
    installer, model, _ = planned_engine
    installer._convert_native_to_hf = None
    if transposed:
        model.qkv.data = torch.zeros(4, 12).t()
    sources = source_values()
    stack = sources.pop("stack")
    sources.update(zip(("q", "k", "v"), stack.unbind()))
    plans = []
    apply_values(installer, sources, plans=plans)
    pulls = plans[0].transfer_plan.full_pulls
    assert sum(pull.global_shape == (2, 4, 2) for pull in pulls) == 3
    torch.testing.assert_close(model.qkv, stack[:, 4:8].reshape(12, 4))


@pytest.mark.parametrize(("axis", "split"), [(0, 4), (0, 6), (1, 2)])
def test_load_plan_resolves_concatenated_trainer_sources(planned_engine, axis, split):
    installer, model, events = planned_engine
    model.qkv.data = torch.zeros(4, 12).t()
    original = installer._convert_native_to_hf

    def convert(values):
        values = original(values)
        values["q"] = torch.cat([values.pop("left"), values.pop("right")], dim=axis)
        values["bias"] = torch.cat([values.pop("a"), values.pop("b")])
        return values

    installer._convert_native_to_hf = convert
    for offset in (0, 100):
        sources = source_values(offset)
        q = torch.arange(32.0).reshape(8, 4) + offset
        sources["left"], sources["right"] = q.tensor_split([split], dim=axis)
        bias = sources.pop("bias")
        sources["a"], sources["b"] = bias.chunk(2)
        plans = []
        apply_values(installer, sources, plans=plans)
        torch.testing.assert_close(model.qkv[:4], q[4:])
        torch.testing.assert_close(model.bias, bias * 2)
        assert plans[0].transfer_plan.bytes_planned() == 224
    assert events.count("plan") == 1


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("replicas", ["A", "ABC"])
@pytest.mark.parametrize("failure", ["transient", "persistent", "connection", "read"])
def test_install_time_retry_stops_before_first_read(
    planned_engine, bounded, replicas, failure
):
    installer, model, events = planned_engine
    sources = source_values()

    resolved, attempted, leases = [], [], []

    def candidates(version):
        for replica in replicas:
            resolved.append(replica)
            yield ResolvedTrainerSource(replica, checksums={"key": replica})

    def lease(version_id):
        leases.append(version_id)
        return SimpleNamespace(close=lambda: leases.append("closed"))

    class Transfer:
        bounded_staging = bounded

        def reserve_staging(self):
            assert "read" not in events

        def prepare(self, trainer_snapshot, checksums):
            assert checksums["key"] == trainer_snapshot
            attempted.append(trainer_snapshot)
            events.append("prepare")
            if failure == "persistent":
                raise RuntimeError("metadata failed")
            capture, _ = installer.capture(
                [
                    (name, value.dtype, tuple(value.shape))
                    for name, value in sources.items()
                ]
            )
            if failure == "connection" or (
                failure == "transient" and events.count("prepare") == 1
            ):
                raise RuntimeError("connection failed")
            return SimpleNamespace(metrics={}, capture=capture)

        def stage(self, prepared):
            events.append("read")
            if failure == "read":
                raise RuntimeError("read failed")
            capture = prepared.capture
            writes = tuple(
                (index, copy, sources[copy.src_name])
                for index, copy in enumerate(capture.copies)
            )
            batch = SourceReplayBatch(writes, capture.replay_id)
            return SimpleNamespace(tensors=batch, metrics={})

        def iter_bounded(self, prepared, metrics):
            yield self.stage(prepared).tensors

    method = InstallTimeTensorNixlUpdateMethod(transfer=Transfer())
    session = WeightUpdateSession(
        resolvers=(
            SimpleNamespace(
                kind=WeightSource.TRAINER,
                supports=lambda version: True,
                candidates=candidates,
            ),
        ),
        methods=(method,),
        installer=installer,
        max_transfer_attempts=2,
        start_lease=lease,
    )
    version = SimpleNamespace(
        version_id="v1", payload_format=WeightPayloadFormat.FULL_TENSOR
    )
    update = session.stage(version)
    assert resolved == ["A"]
    if failure == "read":
        with pytest.raises(RuntimeError, match="read failed"):
            session.apply(update)
        assert events.count("prepare") == events.count("read") == 1
        assert not method.can_release(update.prepared)
        assert leases == ["v1"]
        assert resolved == attempted == ["A"]
        return
    if failure == "persistent":
        with pytest.raises(RuntimeError, match="metadata failed"):
            session.apply(update)
        assert not update.installation_started
        with pytest.raises(RuntimeError, match="fresh transaction"):
            session.apply(update)
        assert events == ["prepare", "prepare"]
        assert model() is model.qkv
    elif failure == "connection":
        with pytest.raises(RuntimeError, match="connection failed"):
            session.apply(update)
        assert update.installation_started
        assert events == ["prepare", "start", "plan", "prepare"]
        with pytest.raises(RuntimeError, match="recreate"):
            model()
    else:
        session.apply(update)
        assert events == ["prepare", "start", "plan", "prepare", "read", "finish"]
    assert events.count("prepare") == 2
    assert leases == ["v1", "closed"]
    assert resolved == list(replicas[:2])
    assert attempted == (["A", "A"] if replicas == "A" else ["A", "B"])
    session.release(update)
    method.release(method.prepare(version=None, source=ResolvedTrainerSource("A")))


@pytest.mark.parametrize(
    "failure", ["capacity", "distributed", "unknown", "drain", "cleanup"]
)
def test_direct_preflight_preserves_only_proven_serving_version(
    planned_engine, failure
):
    from modelexpress_rl.inference.client import (
        ModelExpressGeneratorClient,
        StagedWeightHandle,
    )
    from modelexpress_rl.inference.plan import _PreparationCleanupError

    installer, model, events = planned_engine
    apply_values(installer, source_values())
    old = model.qkv.clone()
    events.clear()
    if failure == "distributed":
        installer._vllm_config.parallel_config.world_size = 2
    if failure == "unknown":
        installer._vllm_config.parallel_config = None
    if failure == "drain":

        def fail_drain():
            raise RuntimeError("drain failed")

        installer._synchronize = fail_drain

    def reject():
        if failure == "cleanup":
            raise _PreparationCleanupError("reset failed")
        raise RuntimeError("capacity exceeded")

    method = InstallTimeTensorNixlUpdateMethod(
        transfer=SimpleNamespace(bounded_staging=True, reserve_staging=reject)
    )
    session = WeightUpdateSession(
        resolvers=(
            SimpleNamespace(
                kind=WeightSource.TRAINER,
                supports=lambda version: True,
                candidates=lambda version: iter([ResolvedTrainerSource("source")]),
            ),
        ),
        methods=(method,),
        installer=installer,
        max_transfer_attempts=1,
        start_lease=lambda version_id: SimpleNamespace(close=lambda: None),
    )
    client = ModelExpressGeneratorClient()
    client._runtime = SimpleNamespace(
        session=session,
        unpublish_runtime_tensors=lambda: events.append("unpublish"),
        publish_runtime_tensors=events.append,
    )
    client._serving_version_id = "old"
    update = session.stage(
        SimpleNamespace(
            version_id="new", payload_format=WeightPayloadFormat.FULL_TENSOR
        )
    )
    handle = client._active_handle = StagedWeightHandle(
        client=client, version_id="new", update=update
    )
    with pytest.raises(
        (RuntimeError, _PreparationCleanupError), match="capacity exceeded|reset failed"
    ):
        client.apply_weight(handle)
    with pytest.raises(RuntimeError, match="fresh transaction"):
        client.apply_weight(handle)
    assert client._serving_version_id == "old"
    assert update.prepared.release_blocked == (failure in {"drain", "cleanup"})
    if failure == "capacity":
        assert events == ["unpublish", "old"]
        assert client._engine_state.value == "READY"
        torch.testing.assert_close(model(), old)
        handle.release()
        apply_values(installer, source_values(100))
    else:
        assert events == ["unpublish"]
        assert client._engine_state.value == "UNCERTAIN"
        with pytest.raises(RuntimeError, match="recreate"):
            model()


def test_dummy_reload_rejects_missing_parameter(planned_engine):
    installer, model, events = planned_engine
    model.stale = torch.nn.Parameter(torch.ones(1))
    model._ckpt_param_names |= {"stale"}
    installer = _test_installer(model, installer._convert_native_to_hf)
    with pytest.raises(RuntimeError, match="stale"):
        apply_values(installer, source_values())
    assert "finish" not in events


def test_reload_uses_required_names_from_real_cold_start(planned_engine):
    installer, model, events = planned_engine
    model._required_params = set(model._ckpt_param_names)
    model._ckpt_param_names |= {"unused"}
    installer = _test_installer(model, installer._convert_native_to_hf)
    apply_values(installer, source_values())
    assert "finish" in events


def test_dummy_reload_accounts_for_aliases_and_exclusions(planned_engine):
    installer, model, _ = planned_engine
    model.tied = model.qkv
    model.preserved = torch.nn.Parameter(torch.ones(1))
    model.foreign = torch.nn.Parameter(torch.ones(1))
    model._ckpt_owner = object()
    model.foreign._ckpt = (object(),)
    model._ckpt_param_names |= {"tied", "preserved", "foreign"}
    installer = _test_installer(model, installer._convert_native_to_hf)
    installer._model_config.sleep_preserve_parameter_names = ("preserv*",)
    apply_values(installer, source_values())


def test_reload_checks_reported_fallback_names(planned_engine):
    installer, model, events = planned_engine
    model.load_weights = lambda weights: set()
    with pytest.raises(RuntimeError, match="bias"):
        apply_values(installer, source_values())
    assert "finish" not in events


def test_reload_fingerprint_uses_serving_layout(planned_engine):
    installer, model, events = planned_engine
    start, finish = installer._start_reload, installer._finish_reload
    wrapper = torch.nn.Module()
    wrapper.register_parameter("weight", model.router)
    del model.router
    model.wrapper = wrapper

    def unwrap(model):
        del model.wrapper
        model.router = wrapper.weight
        start(model)

    def rewrap(model, config, device):
        finish(model, config, device)
        del model.router
        model.wrapper = wrapper

    installer._start_reload = unwrap
    installer._finish_reload = rewrap
    for offset in (0, 100):
        apply_values(installer, source_values(offset))
    assert events.count("plan") == 1
    assert events.count("finish") == 2
    torch.testing.assert_close(wrapper.weight, source_values(100)["router"].double())


def test_fused_source_writes_split_strided_destination(planned_engine, monkeypatch):
    installer, model, _ = planned_engine
    plan = sys.modules["vllm.model_executor.model_loader.reload"].LoadPlan
    original_dest = plan.get_dest
    original_convert = installer._convert_native_to_hf

    def get_dest(self, name):
        if name == "q":
            return [
                (self.get_boxes(name)[0], model.qkv[:4].view(2, 2, 4).transpose(0, 1))
            ]
        return original_dest(self, name)

    def convert(values):
        values = original_convert(values)
        values["q"] = torch.cat([values.pop("left"), values.pop("right")])
        return values

    monkeypatch.setattr(plan, "get_dest", get_dest)
    installer._convert_native_to_hf = convert
    sources = source_values()
    q = torch.arange(32.0).reshape(8, 4)
    sources["left"], sources["right"] = q.split([6, 2])
    apply_values(installer, sources, plans=[])
    torch.testing.assert_close(
        model.qkv[:4].view(2, 2, 4), q[4:].view(2, 2, 4).transpose(0, 1)
    )


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("split", [True, False])
def test_oversized_sharded_write_spans_batches(
    planned_engine, monkeypatch, packed, split
):
    installer, model, _ = planned_engine
    monkeypatch.setenv("MX_RESHARD_MAX_SEGMENTS_PER_COPY", "2" if packed else "1024")
    plan = sys.modules["vllm.model_executor.model_loader.reload"].LoadPlan
    model.router.data = torch.zeros(117, 2).t() if split else torch.zeros(18, 13).t()
    boxes = plan.get_boxes
    monkeypatch.setattr(
        plan,
        "get_boxes",
        lambda self, name: (
            (((0, 13), (0, 18)),) if name == "router" else boxes(self, name)
        ),
    )
    sources = dict(source_values(), router=torch.arange(234.0).reshape(13, 18))
    plans = []
    apply_values(installer, sources, plans=plans, arena=256)
    torch.testing.assert_close(
        model.router, sources["router"].reshape(model.router.shape)
    )
    assert plans[0].arena_bytes == 256
    pulls = [
        pull
        for pull in plans[0].transfer_plan.full_pulls
        if pull.copies[0].src_name == "router"
    ]
    assert len(pulls) == 4
    assert sum(len(pull.segments) for pull in pulls) == (5 if packed else 29)
    assert (
        sum(read.nbytes for pull in pulls for read in pull.segments)
        == sources["router"].nbytes
    )


def test_oversized_loader_fallback_assembles_one_owned_input(
    planned_engine, monkeypatch
):
    installer, model, events = planned_engine
    plan = sys.modules["vllm.model_executor.model_loader.reload"].LoadPlan
    boxes = plan.get_boxes

    def get_boxes(self, name):
        if name == "bias":
            return (((0, 131),),)
        return boxes(self, name)

    monkeypatch.setattr(plan, "get_boxes", get_boxes)
    model.bias.data = torch.zeros(131)
    sources = dict(source_values(), bias=torch.arange(131.0))
    apply_values(installer, sources, plans=[], arena=256)
    assert events.count("finish") == 1
    torch.testing.assert_close(model.bias, sources["bias"] * 2)
