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


def test_collective_loader_replays_source_slices_and_keeps_storage(monkeypatch):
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
        context, descriptor, device="cpu", max_receive_bytes=64
    )
    pointer = model.weight.data_ptr()
    for version in (1, 2):
        source = torch.arange(16, dtype=torch.float32).reshape(4, 4) + version
        loader.start_new_round(str(version))
        loader.local_params()["weight"].base.copy_(source)
        loader.install(0)
        loader.finish()
        assert model.weight.data_ptr() == pointer
        torch.testing.assert_close(model.weight, source[2:4], rtol=0, atol=0)
