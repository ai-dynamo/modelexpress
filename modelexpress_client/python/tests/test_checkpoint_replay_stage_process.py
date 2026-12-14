# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real CPU staging with the public vLLM direct-reload APIs stubbed."""

from types import SimpleNamespace

import pytest
import torch
from modelexpress_rl import WeightVersionRef
from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller

from tests import test_refit_stage_process as staging
from tests import test_vllm_stage_process as adapter
from tests.helpers.checkpoint_load_plan import install_api

harness = staging.harness


@pytest.mark.parametrize("stage_process", [False, True])
def test_staged_checkpoint_replays_only_at_apply(harness, monkeypatch, stage_process):
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "false")
    api = install_api(monkeypatch)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for name, value in harness.tensors["v0"].items():
        layer, _, leaf = name.rpartition(".")
        model.get_submodule(layer).register_parameter(
            leaf,
            torch.nn.Parameter(torch.from_numpy(value.copy()), requires_grad=False),
        )
    target = _VllmInstaller(
        model=model,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(quant_config=None, load_config=SimpleNamespace()),
        model_config=SimpleNamespace(),
    )
    monkeypatch.setattr(adapter, "_Installer", lambda: target)
    rig = adapter._Rig(harness, monkeypatch, stage_process=stage_process)
    pointers = {name: value.data_ptr() for name, value in model.named_parameters()}
    previous = "v0"
    for version in ("v1", "v2", "v3", "v4"):
        count = len(api.events)
        handle = rig.client.stage_weight(version=WeightVersionRef(version))
        assert len(api.events) == count
        for name, value in model.named_parameters():
            assert torch.equal(value, torch.from_numpy(harness.tensors[previous][name]))
        result = rig.client.apply_weight(handle)
        assert result["installation_checkpoint_load_plan"] == 1
        for name, value in model.named_parameters():
            assert torch.equal(value, torch.from_numpy(harness.tensors[version][name]))
            assert value.data_ptr() == pointers[name]
        handle.release()
        previous = version
    assert api.events.count("plan") == 1
    assert api.events.count("finish") == 4
    if stage_process:
        assert rig.parent_reads == []
        assert harness.shard_reads(rig.client._stage_process.pid)
    else:
        assert rig.parent_reads
    staging._wait_until(lambda: not harness.service.leases, "leases to be released")
