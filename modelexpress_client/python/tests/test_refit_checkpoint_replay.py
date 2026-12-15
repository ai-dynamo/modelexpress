# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint source ownership and orchestration of public vLLM reload APIs."""

import sys
from types import SimpleNamespace

import pytest
import torch
from modelexpress_rl import envs
from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
from modelexpress_rl.refit.reshard.types import IncompleteRefit
from safetensors.torch import save_file

from tests.helpers.checkpoint_load_plan import install_api


@pytest.fixture
def case(tmp_path, monkeypatch):
    api = install_api(monkeypatch)
    model = torch.nn.Linear(2, 2, bias=False)
    model.fallbacks = ()

    def native(weights):
        api.events.append("native")
        for name, source in weights:
            model.get_parameter(name).copy_(source)
            if name in model.fallbacks:
                source.zero_()

    model.load_weights = native
    config = SimpleNamespace(
        quant_config=None, load_config=SimpleNamespace(load_format="auto")
    )
    seed = tmp_path / "seed"
    seed.mkdir()
    save_file({"weight": torch.zeros(2, 2)}, seed / "model.safetensors")
    target = _VllmInstaller(
        model=model,
        vllm_config=config,
        model_config=SimpleNamespace(model=str(seed), revision="pinned"),
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(target, "_synchronize", api.fence)
    # These paths must not be called by checkpoint load-plan installation.
    monkeypatch.setattr(target, "capture", lambda _: pytest.fail("MX capture used"))
    monkeypatch.setattr(
        target, "install_tensors", lambda _: pytest.fail("MX replay used")
    )
    monkeypatch.setattr(
        target, "_reload", lambda _: pytest.fail("layerwise reload used")
    )
    save_file({"weight": torch.full((2, 2), 3.0)}, tmp_path / "weights.safetensors")
    return target, api, tmp_path


def test_public_lifecycle_reuses_plan_but_reads_fresh_values(case):
    target, api, path = case
    ptr = target._model.weight.data_ptr()
    target.install_checkpoint_direct(path)
    assert api.events == ["check", "read", "start", "plan", "load", "finish", "fence"]
    save_file({"weight": torch.full((2, 2), 7.0)}, path / "weights.safetensors")
    target.install_checkpoint_direct(path)
    assert api.events.count("plan") == 1
    assert torch.equal(target._model.weight, torch.full((2, 2), 7.0))
    assert target._model.weight.data_ptr() == ptr
    assert target._model_config.model == str(path / "seed")
    assert target._vllm_config.load_config.load_format == "auto"


@pytest.mark.parametrize("change", ["schema", "storage"])
def test_plan_rebuilt_when_schema_or_storage_changes(case, change):
    target, api, path = case
    target.install_checkpoint_direct(path)
    if change == "schema":
        save_file(
            {"weight": torch.ones(2, 2, dtype=torch.bfloat16)},
            path / "weights.safetensors",
        )
    else:
        target._model.weight = torch.nn.Parameter(torch.empty(2, 2))
    target.install_checkpoint_direct(path)
    assert api.events.count("plan") == 2
    assert torch.equal(
        target._model.weight, torch.full((2, 2), 1.0 if change == "schema" else 3.0)
    )


def test_plan_tracks_destinations_inside_reload_window(case, monkeypatch):
    target, api, path = case
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    start, finish = reload.start_reload, reload.finish_reload
    runtime = target._model.weight

    def begin_checkpoint_view(model):
        start(model)
        model.weight = torch.nn.Parameter(torch.zeros_like(runtime))

    def restore_runtime(model, config, device):
        runtime.copy_(model.weight)
        model.weight = runtime
        finish(model, config, device)

    monkeypatch.setattr(reload, "start_reload", begin_checkpoint_view)
    monkeypatch.setattr(reload, "finish_reload", restore_runtime)
    target.install_checkpoint_direct(path)
    save_file({"weight": torch.full((2, 2), 9.0)}, path / "weights.safetensors")
    target.install_checkpoint_direct(path)
    assert torch.equal(runtime, torch.full((2, 2), 9.0))
    assert api.events.count("plan") == 2


def test_runtime_storage_replacement_fences_future_updates(case, monkeypatch):
    target, api, path = case
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    finish = reload.finish_reload

    def move_storage(model, config, device):
        finish(model, config, device)
        model.weight.data = model.weight.detach().clone()

    monkeypatch.setattr(reload, "finish_reload", move_storage)
    with pytest.raises(IncompleteRefit, match="graph-bound"):
        target.install_checkpoint_direct(path)
    assert api.events[-1] == "fence"
    with pytest.raises(IncompleteRefit, match="recreate the engine"):
        target.install_checkpoint_direct(path)


def test_unused_seed_weights_can_be_filtered(case):
    target, api, path = case
    target._model.is_unused_checkpoint_weight = lambda name: name == "unused"
    save_file(
        {"weight": torch.ones(2, 2), "unused": torch.ones(2)},
        path / "seed" / "model.safetensors",
    )
    target.install_checkpoint_direct(path)
    assert api.events[-1] == "fence"


@pytest.mark.parametrize("problem", ["missing", "shape", "duplicate", "no_seed"])
def test_incompatible_checkpoint_rejected_before_first_write(case, problem):
    target, api, path = case
    original = target._model.weight.detach().clone()
    if problem == "missing":
        save_file(
            {"weight": original, "bias": torch.ones(2)},
            path / "seed" / "model.safetensors",
        )
    elif problem == "shape":
        # copy_ would silently broadcast this to the wrong shape.
        save_file({"weight": torch.ones(1, 2)}, path / "weights.safetensors")
    elif problem == "duplicate":
        save_file({"weight": original}, path / "second.safetensors")
    else:
        target._model_config.model = "unavailable/seed"
    with pytest.raises(IncompleteRefit):
        target.install_checkpoint_direct(path)
    assert "start" not in api.events
    assert torch.equal(target._model.weight, original)


@pytest.mark.parametrize("planned", [False, True])
def test_fallback_mutation_does_not_touch_checkpoint_sources(case, planned):
    target, api, path = case
    target._model.fallbacks = ("weight",)
    target.install_checkpoint_direct(path, use_plan=planned)
    assert torch.equal(api.sources[-1], torch.full((2, 2), 3.0))
    assert torch.equal(target._model.weight, torch.full((2, 2), 3.0))
    assert "native" in api.events
    assert ("load" in api.events) == planned


def test_loader_names_are_used_for_plan(case):
    target, api, path = case
    target._model.rename = {"raw_weight": "weight"}
    save_file({"raw_weight": torch.ones(2, 2)}, path / "weights.safetensors")
    target.install_checkpoint_direct(path)
    assert [m.name for m in api.schema[0]] == ["weight"]


@pytest.mark.parametrize("failure", ["start", "plan", "load", "finish", "fence"])
def test_failure_is_not_finalized_or_retried_and_retains_sources(
    case, failure, monkeypatch
):
    target, api, path = case
    api.fail = failure
    with pytest.raises(RuntimeError, match="injected"):
        target.install_checkpoint_direct(path)
    state = target._checkpoint_load_plan
    assert state._failed_sources[0][0][1] is api.sources[0]
    events = list(api.events)
    if failure in ("start", "plan", "load"):
        assert "finish" not in events
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "false")
    for retry in (
        lambda: target.install_checkpoint_direct(path),
        lambda: target.install_checkpoint(path),
        lambda: target.install(object()),
    ):
        with pytest.raises(IncompleteRefit, match="recreate the engine"):
            retry()
    assert api.events == events


@pytest.mark.parametrize(
    "unsupported",
    ["layerwise", "quantized", "converter", "secondary", "integer", "empty"],
)
def test_unsupported_inputs_rejected_before_reload(case, unsupported):
    target, api, path = case
    if unsupported == "layerwise":
        target._model.reload_mode = "layerwise"
    elif unsupported == "quantized":
        target._vllm_config.quant_config = object()
    elif unsupported == "converter":
        target._convert_native_to_hf = lambda x: x
    elif unsupported == "secondary":
        target._model.secondary_weights = [object()]
    else:
        save_file(
            {"weight": torch.ones(2, 2, dtype=torch.int64)}
            if unsupported == "integer"
            else {},
            path / "weights.safetensors",
        )
    with pytest.raises((IncompleteRefit, RuntimeError)):
        target.install_checkpoint_direct(path)
    assert "start" not in api.events


def test_opt_in_routes_to_direct_install(case, monkeypatch):
    target, api, path = case
    monkeypatch.delenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", raising=False)
    assert envs.MX_REFIT_CHECKPOINT_LOAD_PLAN is False
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    target.install_checkpoint(path)
    assert "load" in api.events
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "invalid")
    with pytest.raises(ValueError):
        target.install_checkpoint(path)


@pytest.mark.parametrize("outcome", ["success", "unsupported", "failed"])
def test_delta_install_precedes_checkpoint_load_plan(case, monkeypatch, outcome):
    from modelexpress_rl.inference.plan import PreparedCheckpointArtifact
    from modelexpress_rl.inference.receiver import PreparedCheckpoint

    target, api, path = case
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "false")
    target.record_live_version("v0")
    checkpoint = PreparedCheckpoint(target_version="v1", path=path, metrics={})

    def inplace(prepared, *, live_version):
        assert prepared is checkpoint
        assert live_version == "v0"
        if outcome == "failed":
            raise RuntimeError("live delta failed")
        return {"delta_installed": 1.0} if outcome == "success" else None

    monkeypatch.setattr(target, "_install_in_place", inplace)
    artifact = PreparedCheckpointArtifact(checkpoint=checkpoint)
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="live delta failed"):
            target.install(artifact)
        assert target._live_version is None
        assert api.events == []
    else:
        metrics = target.install(artifact)
        assert target._live_version == "v1"
        if outcome == "success":
            assert metrics["delta_installed"] == 1
            assert "installation_checkpoint_load_plan" not in metrics
            assert api.events == []
        else:
            assert metrics["installation_checkpoint_load_plan"] == 1
            assert "load" in api.events
