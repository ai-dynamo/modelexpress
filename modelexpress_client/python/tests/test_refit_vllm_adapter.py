# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from modelexpress.engines.vllm.adapter import VllmAdapter
from modelexpress_rl.inference.engines.vllm import (
    VllmGeneratorContext,
    _create_vllm_engine_runtime,
)
from modelexpress_rl.inference.methods.load_time_tensor import (
    InstallTimeTensorNixlUpdateMethod,
    LoadTimeTensorNixlUpdateMethod,
)
from modelexpress_rl.inference.plan import WeightSource


@pytest.mark.parametrize("model_name", [None, "mx_model_abc"])
@pytest.mark.parametrize("use_load_plan", [False, True])
@pytest.mark.parametrize(
    (
        "quant_config",
        "cache_dtype",
        "enforce_eager",
        "has_nixl_manager",
        "runtime_p2p_available",
    ),
    [
        (None, "auto", False, True, True),
        (None, "auto", False, False, False),
        (object(), "auto", False, True, True),
        (None, "fp8_e4m3", False, True, True),
        (object(), "fp8_e4m3", False, True, True),
        (None, "auto", True, True, True),
        (object(), "auto", True, True, True),
        (object(), "auto", True, False, False),
        (None, "fp8_e4m3", True, True, True),
        (object(), "fp8_e4m3", True, True, True),
        (object(), "fp8_e4m3", True, False, False),
    ],
)
def test_vllm_engine_runtime_exposes_installation_and_full_tensor_geometry(
    monkeypatch,
    quant_config,
    cache_dtype,
    enforce_eager,
    has_nixl_manager,
    runtime_p2p_available,
    model_name,
    use_load_plan,
):
    monkeypatch.setenv("MX_REFIT_VLLM_ENABLE_LOAD_PLAN", str(int(use_load_plan)))
    if model_name is None:
        monkeypatch.delenv("MX_MODEL_NAME_OVERRIDE", raising=False)
    else:
        monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", model_name)

    class ModelConfig:
        model = "test/model"
        dtype = torch.bfloat16
        quantization = None
        revision = None

    class VllmConfig:
        model_config = ModelConfig()
        parallel_config = SimpleNamespace()
        load_config = SimpleNamespace(device="cuda:2")

        def __init__(self):
            self.quant_config = quant_config
            self.cache_config = SimpleNamespace(cache_dtype=cache_dtype)

    config_module = ModuleType("vllm.config")
    config_module.ModelConfig = ModelConfig
    config_module.VllmConfig = VllmConfig
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)

    class Engine(VllmAdapter):
        def __init__(self, vllm_config, model_config):
            assert vllm_config is config
            assert model_config is config.model_config
            super().__init__(vllm_config, model_config)

        def get_device_id(self):
            return 2

        def get_target_device(self):
            return torch.device("cuda:2")

        def get_worker_rank(self):
            return 3

    adapter_module = ModuleType("modelexpress.engines.vllm.adapter")
    adapter_module.VllmAdapter = Engine
    monkeypatch.setitem(
        sys.modules, "modelexpress.engines.vllm.adapter", adapter_module
    )
    model = torch.nn.Linear(4, 4)

    class Loader:
        worker_id = "inference-worker-3"

        def unpublish_runtime_tensors(self):
            publication_events.append(("unpublish", self))

        def publish_runtime_tensors(self, version_id):
            publication_events.append(("publish", self, version_id))

    loader = Loader()
    loader.tensors = {"weight": model.weight}
    loader.nixl_manager = object() if has_nixl_manager else None
    loader_module = ModuleType("modelexpress.engines.vllm.loader")
    loader_module.get_model_loader = lambda device_id: loader
    monkeypatch.setitem(
        sys.modules, "modelexpress.engines.vllm.loader", loader_module
    )
    publication_events = []
    from modelexpress_rl.inference.engines.vllm.layerwise import (
        _LazyWeightLayerwiseInstaller,
    )
    from modelexpress_rl.inference.engines.vllm.load_plan import (
        _LoadPlanDirectInstaller,
    )

    expected_installer = (
        _LoadPlanDirectInstaller if use_load_plan else _LazyWeightLayerwiseInstaller
    )

    def record_init(self, **kwargs):
        self.kwargs = kwargs

    monkeypatch.setattr(expected_installer, "__init__", record_init)

    config = VllmConfig()
    config.model_config.enforce_eager = enforce_eager
    convert_native_to_hf = lambda weights: weights
    runtime = _create_vllm_engine_runtime(
        VllmGeneratorContext(
            model,
            config,
            convert_native_to_hf=convert_native_to_hf,
        ),
        source_order=(WeightSource.GENERATOR, WeightSource.TRAINER),
    )

    assert runtime.model_name == (model_name or "test/model")
    assert type(runtime.installer) is expected_installer
    assert runtime.full_tensor is not None
    expected_method = (
        InstallTimeTensorNixlUpdateMethod
        if use_load_plan
        else LoadTimeTensorNixlUpdateMethod
    )
    assert runtime.full_tensor.trainer_update_method is expected_method
    assert config.model_config.model == "test/model"
    assert {
        key: value
        for key, value in runtime.installer.kwargs.items()
        if key != "runtime_tensors"
    } == {
        "model": model,
        "vllm_config": config,
        "model_config": config.model_config,
        "device": torch.device("cuda:2"),
        "convert_native_to_hf": convert_native_to_hf,
    }
    expected_runtime_tensors = (
        {"weight": model.weight} if runtime_p2p_available else None
    )
    assert runtime.installer.kwargs["runtime_tensors"] == expected_runtime_tensors
    assert runtime.full_tensor.device_id == 2
    assert runtime.full_tensor.worker_rank == 3
    assert runtime.full_tensor.capture_layout == runtime.installer.capture
    assert (runtime.full_tensor.runtime_tensors is loader.tensors) is (
        runtime_p2p_available
    )
    assert runtime.full_tensor.source_worker_id == (
        "inference-worker-3" if runtime_p2p_available else None
    )
    assert runtime.full_tensor.nixl_manager is loader.nixl_manager
    if runtime_p2p_available:
        runtime.full_tensor.unpublish_runtime_tensors()
        runtime.full_tensor.publish_runtime_tensors("version-a")
        assert publication_events == [
            ("unpublish", loader),
            ("publish", loader, "version-a"),
        ]
    monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", "changed-after-initialization")
    identity = runtime.full_tensor.build_identity("version-a")
    assert identity.model_name == runtime.model_name
    assert identity.revision == "version-a"
