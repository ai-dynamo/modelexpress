# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU stand-ins for the public vLLM direct-reload API contract."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from safetensors import safe_open


def install_api(monkeypatch):
    events = []
    state = SimpleNamespace(
        events=events, active=False, sources=[], schema=[], fail=None
    )

    def event(name):
        events.append(name)
        if state.fail == name:
            raise RuntimeError("injected " + name)

    @contextmanager
    def current_config(_config):
        yield

    @dataclass
    class ParamMeta:
        name: str
        dtype: torch.dtype
        shape: tuple

    class Loader:
        def __init__(self, config):
            assert config.load_format == "safetensors"

        def get_all_weights(self, config, model):
            event("read")
            assert config.revision is None
            for path in sorted(Path(config.model).glob("*.safetensors")):
                with safe_open(str(path), framework="pt", device="cpu") as reader:
                    names = reader.keys()
                    for name in names:
                        tensor = reader.get_tensor(name)
                        state.sources.append(tensor)
                        yield getattr(model, "rename", {}).get(name, name), tensor

    def check(model):
        event("check")
        if getattr(model, "reload_mode", "direct") != "direct":
            raise RuntimeError("load plan: requires direct reload")

    def start(model):
        assert not state.active
        state.active = True
        event("start")

    def plan(model, metadata):
        assert state.active
        event("plan")
        state.schema.append(metadata)
        params = dict(model.named_parameters())
        return SimpleNamespace(
            get_dest=lambda name: (
                None if name in getattr(model, "fallbacks", ()) else [params[name]]
            )
        )

    def load(model, plan, weights):
        assert state.active
        event("load")
        for name, source in weights:
            dest = plan.get_dest(name)
            if dest is None:
                model.load_weights([(name, source)])
            else:
                dest[0].copy_(source)

    def finish(model, config, device):
        assert state.active
        event("finish")
        state.active = False

    modules = {
        "vllm.config": {"set_current_vllm_config": current_config},
        "vllm.distributed.weight_transfer.base": {"ParamMeta": ParamMeta},
        "vllm.model_executor.model_loader.default_loader": {
            "DefaultModelLoader": Loader
        },
        "vllm.model_executor.model_loader.reload": {
            "check_plannable": check,
            "start_reload": start,
            "plan_loads": plan,
            "load_planned": load,
            "finish_reload": finish,
        },
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    state.fence = lambda: event("fence")
    return state
