# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
import torch

from modelexpress_rl.inference.methods.load_time_tensor import (
    LoadTimeTensorNixlUpdateMethod,
)
from modelexpress_rl.inference.plan import (
    PreparedStreamingTensors,
    ResolvedTrainerSource,
    SourceReplayBatch,
    StreamingSettings,
)
from modelexpress_rl.inference.trainer_plan import TrainerTransferPlan
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transfer_plan import SourceInfo
from modelexpress_rl.version import MeshIdentity


@pytest.mark.parametrize("bounded", [False, True])
def test_deferred_transfer_prepares_only_during_application(bounded):
    events = []
    values = {"weight": torch.arange(4.0)}

    class Transfer:
        bounded_staging = bounded

        def prepare(self, **kwargs):
            events.append("prepare")
            return SimpleNamespace(metrics={"plan_cache_hits": 0}, replay_id=uuid4())

        def stage(self, prepared):
            events.append("read")
            return SimpleNamespace(tensors=values, metrics={"bytes_received": 16})

        def iter_bounded(self, prepared, metrics):
            yield self.stage(prepared).tensors

    method = LoadTimeTensorNixlUpdateMethod(transfer=Transfer(), defer_preparation=True)
    prepared = method.prepare(
        version=SimpleNamespace(version_id="v1"),
        source=ResolvedTrainerSource(SimpleNamespace()),
    )
    assert events == []
    assert isinstance(prepared, PreparedStreamingTensors)
    installed = []
    with prepared.consume(lambda: None):
        prepared.apply(lambda batch: installed.append(batch["weight"].clone()))
    assert events == ["prepare", "read"]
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
            self.loaded = set()
            self.active = False
            self.plannable = True
            self.derived = 0.0

        def load_weights(self, weights):
            for name, value in weights:
                if name != "bias":
                    raise AssertionError(f"unexpected loader fallback {name}")
                self.bias.copy_(value * 2)
                self.loaded.add("bias")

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
                return [(self.get_boxes(name)[0], model.qkv[offset : offset + 4])]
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
        assert {m.name for m in metadata} == expected
        return Plan()

    reload_module = ModuleType("vllm.model_executor.model_loader.reload")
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

    from modelexpress_rl.inference.engines.vllm.load_plan import _VllmLoadPlanInstaller

    installer = _VllmLoadPlanInstaller(
        model=model,
        vllm_config=SimpleNamespace(),
        model_config=SimpleNamespace(enforce_eager=False),
        device=torch.device("cpu"),
        convert_native_to_hf=convert,
    )
    return installer, model, events


def apply_values(installer, sources, *, fail=False, corrupt_replay=False, plans=None):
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
                midpoint = value.shape[0] // 2
                for rank, (start, stop) in enumerate(
                    ((0, midpoint), (midpoint, value.shape[0]))
                ):
                    part = value[start:stop].contiguous()
                    origin = (start,) + (0,) * (value.ndim - 1)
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
                streaming=StreamingSettings(1024, staging_buffers=2),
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
    assert events.count("finish") == 3


def test_load_plan_rejects_capture_outside_reload(planned_engine):
    installer, model, events = planned_engine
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


def test_load_plan_rejects_moved_destination_storage(planned_engine):
    installer, model, events = planned_engine
    apply_values(installer, source_values())
    model.qkv.data = model.qkv.clone()
    with pytest.raises(RuntimeError, match="storage|layout"):
        apply_values(installer, source_values(100))
    assert events.count("finish") == 1


def test_load_plan_reuses_bounded_trainer_shard_geometry(planned_engine):
    installer, model, events = planned_engine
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


def test_load_plan_rejects_value_changing_trainer_conversion(planned_engine):
    installer, model, events = planned_engine
    original = installer._convert_native_to_hf
    installer._convert_native_to_hf = lambda values: {
        name: value + 1 for name, value in original(values).items()
    }
    with pytest.raises(RuntimeError, match="preserve source storage"):
        apply_values(installer, source_values())
    assert "finish" not in events


def test_load_plan_install_does_not_record_autograd_operations(planned_engine):
    installer, model, events = planned_engine
    model.qkv.requires_grad_(True)
    apply_values(installer, source_values())
    assert model.qkv.grad_fn is None
    assert "finish" in events


def test_load_plan_composes_transposed_native_views():
    from modelexpress_rl.inference.engines.vllm.load_plan import (
        _source_ops,
        _source_views,
    )

    views = _source_views(
        [("native", torch.float32, (3, 8, 4))],
        lambda values: {"hf": values["native"][1].t()},
    )
    name, root, view = views["hf"]
    operations = _source_ops(root, view[:2, 4:8])
    actual = torch.arange(96.0).reshape(3, 8, 4)
    expected = torch.tensor([[48.0, 52.0, 56.0, 60.0], [49.0, 53.0, 57.0, 61.0]])
    for operation, args, kwargs in operations:
        actual = getattr(actual, operation)(*args, **dict(kwargs))
    assert name == "native"
    torch.testing.assert_close(actual, expected)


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
