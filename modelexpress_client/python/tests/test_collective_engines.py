# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from modelexpress_rl import FSDPCollectivePublisher
from modelexpress_rl.collective_engines import _plan


def layout():
    return {
        "schema": 1,
        "trainers": 2,
        "generators": 4,
        "tensors": [
            {"name": "weight", "shape": [8, 16], "dtype": "float32", "shard_dim": 0},
            {"name": "bias", "shape": [8], "dtype": "bfloat16", "shard_dim": None},
        ],
    }


def test_collective_layout_keeps_source_precision_and_replicates_destinations():
    plan = _plan(layout())
    assert plan.bulk[0].dtype == "float32"
    assert plan.bulk[0].src_mesh.shape == (2,)
    assert plan.bulk[0].dst_mesh.rank_offset == 2
    assert plan.bulk[0].dst_mesh.shape == (4,)
    assert plan.bulk[0].dst_placements == plan.bulk[1].dst_placements


@pytest.mark.parametrize(
    "change",
    [
        {"shape": [7, 16]},
        {"shape": []},
        {"shape": [2, 2, 2, 2]},
        {"shard_dim": 2},
        {"dtype": "float64"},
        {"name": ""},
    ],
)
def test_collective_layout_rejects_unsupported_sources(change):
    candidate = copy.deepcopy(layout())
    candidate["tensors"][0].update(change)
    with pytest.raises(ValueError):
        _plan(candidate)


def test_collective_publisher_rejects_cpu_staging():
    with pytest.raises(ValueError, match="GPU-resident"):
        FSDPCollectivePublisher(
            {"weight": torch.ones(8)},
            trainer_world_size=1,
            generator_world_size=1,
            rank=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_collective_publisher_refreshes_storage_without_replacing_specs():
    source = torch.arange(8, dtype=torch.float32, device="cuda")
    publisher = FSDPCollectivePublisher(
        {"weight": source},
        trainer_world_size=1,
        generator_world_size=1,
        rank=0,
        wire_dtype_overrides={"weight": torch.float32},
    )
    spec = publisher.local_params()["weight"]
    before = spec.base
    publisher.refresh({"weight": source + 7})
    assert publisher.local_params()["weight"] is spec
    assert spec.base.data_ptr() != before.data_ptr()
    assert torch.equal(spec.base, source + 7)
    assert spec.base.dtype == torch.float32
    publisher.release()
    assert spec.base is None
    with pytest.raises(RuntimeError, match="refresh"):
        publisher.start_new_round("2")


@pytest.mark.parametrize("selective", [False, True])
def test_collective_loader_replays_source_slices_and_keeps_storage(
    monkeypatch, selective
):
    import sys
    from types import ModuleType, SimpleNamespace

    from modelexpress_rl import VllmCollectiveLoader, VllmGeneratorContext

    from tests.test_refit_vllm_installer import _install_fake_vllm

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, 4), requires_grad=False)

        def load_weights(self, weights):
            for _, source in weights:
                self.weight.weight_loader(self.weight, source[2:4])

    _install_fake_vllm(monkeypatch, lambda model: None)
    layerwise = sys.modules["vllm.model_executor.model_loader.reload.layerwise"]
    layerwise._place_kernel_tensors = lambda *args: None
    utils = ModuleType("vllm.model_executor.model_loader.weight_utils")
    utils.default_weight_loader = lambda target, source: target.copy_(source)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    model = Model()
    context = VllmGeneratorContext(
        model=model, vllm_config=SimpleNamespace(quant_config=None, model_config=None)
    )
    descriptor = {
        "schema": 1,
        "trainers": 2,
        "generators": 2,
        "tensors": [
            {"name": "weight", "shape": [4, 4], "dtype": "float32", "shard_dim": 0},
        ],
    }
    with pytest.raises(ValueError, match="receive limit"):
        VllmCollectiveLoader(context, descriptor, device="cpu", max_receive_bytes=63)
    loader = VllmCollectiveLoader(
        context,
        descriptor,
        device="cpu",
        rank=1,
        max_receive_bytes=32 if selective else 64,
        defer_allocation=selective,
    )
    if selective:
        rank1 = loader.describe_receives()
        rank0 = copy.deepcopy(rank1)
        rank0["rank"] = 0
        rank0["boxes"]["weight"][0] = [0, 2]
        negotiated = loader.negotiate_receives(descriptor, [rank1, rank0])
        wrong_axis = copy.deepcopy(negotiated)
        wrong_axis["receives"]["weight"]["axis"] = 1
        with pytest.raises(ValueError, match="omits required"):
            loader.configure_receives(wrong_axis)
        assert loader.local_params() == {}
        loader.configure_receives(negotiated)
        assert loader.receive_bytes == 32
        assert loader.selective_tensor_count == 1
        assert loader.capture().bulk[0].dst_placements[0].dim == 0
        invalid = copy.deepcopy(negotiated)
        invalid["receives"] = {}
        with pytest.raises(ValueError, match="geometry changed"):
            loader.configure_receives(invalid)
    pointer = model.weight.data_ptr()
    for version in (1, 2):
        source = torch.arange(16, dtype=torch.float32).reshape(4, 4) + version
        loader.start_new_round(str(version))
        loader.local_params()["weight"].base.copy_(source[2:4] if selective else source)
        from modelexpress_rl.refit.timing import RefitTimingRecorder, use_refit_timing

        timing = RefitTimingRecorder(backend="nccl_m2n", version=version)
        with use_refit_timing(timing):
            loader.install(0)
        loader.finish()
        stages = timing.as_dict()["stages"]
        assert stages["installation"]["count"] == 1
        assert stages["post_install"]["count"] == 1
        assert model.weight.data_ptr() == pointer
        torch.testing.assert_close(model.weight, source[2:4], rtol=0, atol=0)
        assert loader.last_install_seconds >= 0


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("replicas_first", [False, True])
def test_receive_negotiation_covers_tp_replicas_and_replicated_kv_heads(
    axis, replicas_first
):
    from modelexpress_rl.collective_layout import negotiate_receives, receive_geometry

    descriptor = layout()
    descriptor["tensors"][0]["shape"] = [8, 16, 8]
    requirements = []
    for rank in range(4):
        index = rank % 2 if replicas_first else rank // 2
        box = [[0, n] for n in [8, 16, 8]]
        width = box[axis][1] // 2
        box[axis] = [index * width, (index + 1) * width]
        requirements.append(
            {
                "rank": rank,
                "layout": descriptor,
                "boxes": {"weight": box, "bias": [[0, 8]]},
            }
        )
    negotiated = negotiate_receives(descriptor, list(reversed(requirements)))
    assert negotiated["receives"] == {
        "weight": {"axis": axis, "parts": 2, "replicas_first": replicas_first}
    }
    plan = _plan(negotiated)
    assert plan.bulk[0].dst_mesh.shape == (2, 2)
    assert len(plan.bulk) == 2  # grouped experts stay one collective per source
    for rank, requirement in enumerate(requirements):
        shape, origin, _, _ = receive_geometry(negotiated, "weight", rank)
        assert [
            [start, start + size] for start, size in zip(origin, shape)
        ] == requirement["boxes"]["weight"]


@pytest.mark.parametrize(
    "malformed", ["duplicate", "missing", "stale", "out_of_bounds", "unknown"]
)
def test_receive_negotiation_rejects_incomplete_or_stale_descriptions(malformed):
    from modelexpress_rl.collective_layout import negotiate_receives

    descriptor = layout()
    requirements = [
        {
            "rank": rank,
            "layout": copy.deepcopy(descriptor),
            "boxes": {"weight": [[0, 8], [0, 16]], "bias": [[0, 8]]},
        }
        for rank in range(4)
    ]
    if malformed == "duplicate":
        requirements[-1]["rank"] = 0
    elif malformed == "missing":
        requirements.pop()
    elif malformed == "stale":
        requirements[0]["layout"]["trainers"] = 1
    elif malformed == "out_of_bounds":
        requirements[0]["boxes"]["weight"][0] = [0, 9]
    else:
        requirements[0]["boxes"]["unknown"] = [[0, 1]]
    with pytest.raises(ValueError):
        negotiate_receives(descriptor, requirements)


def test_irregular_receive_mapping_retains_replication():
    from modelexpress_rl.collective_layout import negotiate_receives

    descriptor = layout()
    requirements = [
        {
            "rank": rank,
            "layout": descriptor,
            "boxes": {"weight": [[start, start + 2], [0, 16]], "bias": [[0, 8]]},
        }
        for rank, start in enumerate((0, 6, 4, 2))
    ]
    assert negotiate_receives(descriptor, requirements)["receives"] == {}


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize(
    "suffix", [(), (("float", (), ()),), (("contiguous", (), ()),)]
)
def test_grouped_expert_views_replay_from_selective_storage(axis, suffix):
    from modelexpress_rl.collective_layout import source_view
    from modelexpress_rl.refit.reshard.types import RecordedCopy

    source = torch.arange(4 * 8 * 8, dtype=torch.bfloat16).reshape(4, 8, 8)
    local = source.narrow(axis, 4, 4).clone().contiguous()
    origin = [0, 0, 0]
    origin[axis] = 4
    for expert in range(4):
        ops = (
            ("unbind", (), ()),
            ("__getitem__", (expert,), ()),
            ("unsqueeze", (0,), ()),
            ("unbind", (), ()),
            ("__getitem__", (0,), ()),
            ("narrow", (axis - 1, 4, 4), ()),
            ("t", (), ()),
        ) + suffix
        recorded = RecordedCopy("experts", ops, "weight", 0, (), (), torch.bfloat16)
        view = source_view(recorded, tuple(source.shape), source.dtype)
        actual = view.bind(local, origin)
        expected = source
        for name, args, kwargs in ops:
            expected = getattr(expected, name)(*args, **dict(kwargs))
        for name, args, kwargs in ops[view.prefix :]:
            actual = getattr(actual, name)(*args, **dict(kwargs))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        local.add_(1)
        source.narrow(axis, 4, 4).add_(1)


def test_mutating_source_suffix_retains_original_materialization_semantics():
    from modelexpress_rl.collective_layout import source_view
    from modelexpress_rl.refit.reshard.types import RecordedCopy

    ops = (("narrow", (1, 2, 2), ()), ("contiguous", (), ()), ("zero_", (), ()))
    recorded = RecordedCopy("weight", ops, "target", 0, (4, 2), (2, 1), torch.float32)
    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    before = source.clone()
    view = source_view(recorded, tuple(source.shape), source.dtype)
    assert view.prefix == 0
    assert view.box == ((0, 4), (0, 4))
    value = view.bind(source, (0, 0))
    for name, args, kwargs in recorded.op_chain:
        value = getattr(value, name)(*args, **dict(kwargs))
    assert not value.count_nonzero()
    torch.testing.assert_close(source, before)


def test_stacked_experts_install_into_fused_tp_replicas(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from modelexpress_rl import VllmCollectiveLoader, VllmGeneratorContext
    from modelexpress_rl.collective_layout import receive_geometry
    from tests.test_refit_vllm_installer import _install_fake_vllm

    _install_fake_vllm(monkeypatch, lambda model: None)
    sys.modules[
        "vllm.model_executor.model_loader.reload.layerwise"
    ]._place_kernel_tensors = lambda *args: None
    utils = ModuleType("vllm.model_executor.model_loader.weight_utils")
    utils.default_weight_loader = lambda target, source: target.copy_(source)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    class Model(torch.nn.Module):
        def __init__(self, rank):
            super().__init__()
            self.rank = rank % 2
            self.w13 = torch.nn.Parameter(torch.zeros(4, 8, 4), requires_grad=False)
            self.norm = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
            self.w13.weight_loader = self.load_expert

        def load_expert(self, param, source, *, expert, member):
            param.data[expert].narrow(0, member * 4, 4).copy_(
                source.narrow(0, self.rank * 4, 4)
            )

        def load_weights(self, weights):
            for name, source in weights:
                if name == "norm":
                    self.norm.weight_loader(self.norm, source)
                else:
                    projection, expert = name.split(".")
                    value = source.unsqueeze(0).unbind()[0]
                    self.w13.weight_loader(
                        self.w13, value, expert=int(expert), member=projection == "up"
                    )

    def convert(tensors):
        result = {"norm": tensors["norm"]}
        for projection in ("gate", "up"):
            result.update(
                (f"{projection}.{expert}", value)
                for expert, value in enumerate(tensors[projection].unbind())
            )
        return result

    descriptor = {
        "schema": 1,
        "trainers": 2,
        "generators": 4,
        "tensors": [
            {
                "name": name,
                "shape": [4, 8, 4] if name != "norm" else [4],
                "dtype": "float32",
                "shard_dim": 0 if name != "norm" else None,
            }
            for name in ("gate", "up", "norm")
        ],
    }
    models = [Model(rank) for rank in range(4)]
    loaders = [
        VllmCollectiveLoader(
            VllmGeneratorContext(
                model=model,
                vllm_config=SimpleNamespace(quant_config=None, model_config=None),
                convert_native_to_hf=convert,
            ),
            descriptor,
            device="cpu",
            rank=rank,
            defer_allocation=True,
            max_receive_bytes=528,
        )
        for rank, model in enumerate(models)
    ]
    negotiated = VllmCollectiveLoader.negotiate_receives(
        descriptor, [loader.describe_receives() for loader in loaders]
    )
    assert negotiated["receives"] == {
        name: {"axis": 1, "parts": 2, "replicas_first": True} for name in ("gate", "up")
    }
    for loader in loaders:
        loader.configure_receives(negotiated)
        assert loader.receive_bytes == 528
        assert loader.full_receive_bytes == 1040
        assert len(loader.capture().bulk) == 3
    addresses = [model.w13.data_ptr() for model in models]
    for version in (1, 2):
        sources = {
            "gate": torch.arange(128, dtype=torch.float32).reshape(4, 8, 4) + version,
            "up": torch.arange(128, dtype=torch.float32).reshape(4, 8, 4)
            + version
            + 1000,
            "norm": torch.arange(4, dtype=torch.float32) + version,
        }
        for rank, (loader, model) in enumerate(zip(loaders, models)):
            loader.start_new_round(str(version))
            for name, spec in loader.local_params().items():
                shape, origin, _, _ = receive_geometry(negotiated, name, rank)
                spec.base.copy_(
                    sources[name][
                        tuple(
                            slice(start, start + size)
                            for start, size in zip(origin, shape)
                        )
                    ]
                )
            loader.install(0)
            loader.finish()
            expected = torch.cat(
                [
                    sources[name][:, model.rank * 4 : (model.rank + 1) * 4]
                    for name in ("gate", "up")
                ],
                dim=1,
            )
            torch.testing.assert_close(model.w13, expected, rtol=0, atol=0)
            torch.testing.assert_close(model.norm, sources["norm"], rtol=0, atol=0)
            assert model.w13.data_ptr() == addresses[rank]
