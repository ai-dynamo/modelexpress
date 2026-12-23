# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint source ownership and orchestration of public vLLM reload APIs."""

import json
import sys
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from modelexpress_rl import envs
from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
from modelexpress_rl.inference.plan import PreparedCheckpointArtifact
from modelexpress_rl.inference.receiver import PreparedCheckpoint
from modelexpress_rl.refit.reshard.types import IncompleteRefit
from safetensors.torch import save_file

from tests.helpers.checkpoint_load_plan import install_api


def _make_case(tmp_path, monkeypatch):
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
        model_config=SimpleNamespace(
            model=str(seed), revision="pinned", dtype=torch.float32
        ),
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


@pytest.fixture
def case(tmp_path, monkeypatch):
    target, api, path = _make_case(tmp_path, monkeypatch)
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    target.configure_checkpoint(None)
    return target, api, path


def test_public_lifecycle_reuses_plan_but_reads_fresh_values(case):
    target, api, path = case
    ptr = target._model.weight.data_ptr()
    target.install_checkpoint(path)
    assert api.events == ["check", "read", "start", "plan", "load", "finish", "fence"]
    save_file({"weight": torch.full((2, 2), 7.0)}, path / "weights.safetensors")
    target.install_checkpoint(path)
    assert api.events.count("plan") == 1
    assert torch.equal(target._model.weight, torch.full((2, 2), 7.0))
    assert target._model.weight.data_ptr() == ptr
    assert target._model_config.model == str(path / "seed")
    assert target._vllm_config.load_config.load_format == "auto"


@pytest.mark.parametrize("change", ["schema", "storage"])
def test_plan_rebuilt_when_schema_or_storage_changes(case, change):
    target, api, path = case
    if change == "schema":
        target._model.register_parameter("bias", torch.nn.Parameter(torch.zeros(2)))
    target.install_checkpoint(path)
    if change == "schema":
        save_file(
            {"weight": torch.ones(2, 2), "bias": torch.ones(2)},
            path / "weights.safetensors",
        )
    else:
        target._model.weight = torch.nn.Parameter(torch.empty(2, 2))
    target.install_checkpoint(path)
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
    target.install_checkpoint(path)
    save_file({"weight": torch.full((2, 2), 9.0)}, path / "weights.safetensors")
    target.install_checkpoint(path)
    assert torch.equal(runtime, torch.full((2, 2), 9.0))
    assert api.events.count("plan") == 2


@pytest.mark.parametrize("attribute", ["weight", "plain"])
def test_runtime_storage_replacement_fences_future_updates(
    case, monkeypatch, attribute
):
    target, api, path = case
    reload = sys.modules["vllm.model_executor.model_loader.reload"]
    finish = reload.finish_reload

    target._model.plain = torch.ones(2)

    def move_storage(model, config, device):
        finish(model, config, device)
        value = getattr(model, attribute)
        value.data = value.detach().clone()

    monkeypatch.setattr(reload, "finish_reload", move_storage)
    with pytest.raises(IncompleteRefit, match="graph-bound"):
        target.install_checkpoint(path)
    assert api.events[-1] == "fence"
    with pytest.raises(IncompleteRefit, match="recreate the engine"):
        target.install_checkpoint(path)


def test_unused_seed_weights_can_be_filtered(case):
    target, api, path = case
    target._model.is_unused_checkpoint_weight = lambda name: name == "unused"
    save_file(
        {"weight": torch.ones(2, 2), "unused": torch.ones(2)},
        path / "seed" / "model.safetensors",
    )
    target.install_checkpoint(path)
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
        target.install_checkpoint(path)
    assert "start" not in api.events
    assert torch.equal(target._model.weight, original)


def test_fallback_mutation_does_not_touch_checkpoint_sources(case):
    target, api, path = case
    target._model.fallbacks = ("weight",)
    target.install_checkpoint(path)
    assert torch.equal(api.sources[-1], torch.full((2, 2), 3.0))
    assert torch.equal(target._model.weight, torch.full((2, 2), 3.0))
    assert "native" in api.events
    assert "load" in api.events


def _write_two_shard_checkpoint(root, first, second, tied):
    root.mkdir()
    save_file(first, root / "model-00001-of-00002.safetensors")
    save_file(second, root / "model-00002-of-00002.safetensors")
    weight_map = {name: "model-00001-of-00002.safetensors" for name in first}
    weight_map.update({name: "model-00002-of-00002.safetensors" for name in second})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}))


@pytest.mark.parametrize("tied", [True, False])
def test_load_plan_skips_a_stale_tied_alias(tmp_path, monkeypatch, tied):
    api = install_api(monkeypatch)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Linear(2, 1, bias=False)
    model.model.norm = torch.nn.Linear(1, 1, bias=False)
    model.lm_head = torch.nn.Linear(2, 1, bias=False)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
        # The native tied loader accepts lm_head.weight into the shared head.
        model.fallbacks = ("lm_head.weight",)
    else:
        model.fallbacks = ()

    def native(weights):
        for name, source in weights:
            model.get_parameter(name).copy_(source)

    model.load_weights = native
    embedding = torch.tensor([[2.0, 3.0]])
    head = torch.tensor([[8.0, 9.0]])
    # A delta advanced the embedding but left the seed's alias bytes behind.
    stale = torch.tensor([[1.0, 2.0]])
    _write_two_shard_checkpoint(
        tmp_path / "seed",
        {"model.embed_tokens.weight": torch.zeros(1, 2)},
        {"lm_head.weight": torch.zeros(1, 2), "model.norm.weight": torch.zeros(1, 1)},
        tied,
    )
    # The alias shares its shard with a real tensor, so the shard is read.
    path = tmp_path / "prepared"
    _write_two_shard_checkpoint(
        path,
        {"model.embed_tokens.weight": embedding},
        {
            "lm_head.weight": stale if tied else head,
            "model.norm.weight": torch.tensor([[5.0]]),
        },
        tied,
    )
    target = _VllmInstaller(
        model=model,
        vllm_config=SimpleNamespace(
            quant_config=None, load_config=SimpleNamespace(load_format="auto")
        ),
        model_config=SimpleNamespace(
            model=str(tmp_path / "seed"), revision=None, dtype=torch.float32
        ),
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(target, "_synchronize", api.fence)
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    target.configure_checkpoint(None)

    target.install_checkpoint(path)

    assert torch.equal(model.lm_head.weight.detach(), embedding if tied else head)
    assert torch.equal(model.model.norm.weight.detach(), torch.tensor([[5.0]]))
    planned = {meta.name for meta in api.schema[-1]}
    assert ("lm_head.weight" in planned) is not tied


def test_loader_names_are_used_for_plan(case):
    target, api, path = case
    target._model.rename = {"raw_weight": "weight"}
    save_file({"raw_weight": torch.ones(2, 2)}, path / "weights.safetensors")
    target.install_checkpoint(path)
    assert [m.name for m in api.schema[0]] == ["weight"]


@pytest.mark.parametrize("failure", ["start", "plan", "load", "finish", "fence"])
def test_failure_is_not_finalized_or_retried_and_retains_sources(
    case, failure, monkeypatch
):
    target, api, path = case
    api.fail = failure
    with pytest.raises(RuntimeError, match="injected"):
        target.install_checkpoint(path)
    state = target._checkpoint_load_plan
    assert state._failed_sources[0][0][1] is api.sources[0]
    events = list(api.events)
    if failure in ("start", "plan", "load"):
        assert "finish" not in events
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "false")
    for retry in (
        lambda: target.install_checkpoint(path),
        lambda: target.install(object()),
    ):
        with pytest.raises(IncompleteRefit, match="recreate the engine"):
            retry()
    assert api.events == events


@pytest.mark.parametrize(
    "unsupported", ["layerwise", "quantized", "converter", "secondary"]
)
def test_unsupported_configuration_rejected_at_init(tmp_path, monkeypatch, unsupported):
    target, api, _ = _make_case(tmp_path, monkeypatch)
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
    if unsupported == "layerwise":
        target._model.reload_mode = "layerwise"
    elif unsupported == "quantized":
        target._vllm_config.quant_config = object()
    elif unsupported == "converter":
        target._convert_native_to_hf = lambda x: x
    else:
        target._model.secondary_weights = [object()]
    with pytest.raises(RuntimeError):
        target.configure_checkpoint(None)
    assert "read" not in api.events


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_matching_serving_dtype(case, dtype):
    target, api, path = case
    target._model.to(dtype)
    target._model_config.dtype = dtype
    save_file({"weight": torch.ones(2, 2, dtype=dtype)}, path / "weights.safetensors")
    target.install_checkpoint(path)
    assert api.events[-1] == "fence"


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, None])
def test_unsupported_inputs_rejected_before_reload(case, dtype):
    target, api, path = case
    target._model_config.dtype = torch.float16
    target._model.half()
    target._model.fallbacks = ("weight",)
    save_file(
        {"weight": torch.ones(2, 2, dtype=dtype)} if dtype else {},
        path / "weights.safetensors",
    )
    with pytest.raises(IncompleteRefit):
        target.install_checkpoint(path)
    assert "start" not in api.events
    assert "native" not in api.events


def test_opt_in_checked_at_init(tmp_path, monkeypatch):
    target, api, _ = _make_case(tmp_path, monkeypatch)
    monkeypatch.delenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", raising=False)
    assert envs.MX_REFIT_CHECKPOINT_LOAD_PLAN is False
    target.configure_checkpoint(None)
    assert target._checkpoint_load_plan is None
    assert api.events == []
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "invalid")
    with pytest.raises(ValueError):
        target.configure_checkpoint(None)


@pytest.mark.parametrize("outcome", ["success", "unsupported", "failed"])
def test_delta_install_precedes_checkpoint_load_plan(case, monkeypatch, outcome):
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
        assert api.events == ["check"]
    else:
        metrics = target.install(artifact)
        assert target._live_version == "v1"
        if outcome == "success":
            assert metrics["delta_installed"] == 1
            assert "installation_checkpoint_load_plan" not in metrics
            assert api.events == ["check"]
        else:
            assert metrics["installation_checkpoint_load_plan"] == 1
            assert "load" in api.events


def _exercise_staged_routes(rank, root, target, patch, scenario, ready):
    from modelexpress_rl.inference.methods import (
        CanonicalDeltaUpdateMethod,
        RuntimeTensorNixlUpdateMethod,
        canonical_delta,
    )
    from modelexpress_rl.inference.plan import GeneratorPeerUpdateSource, WeightSource
    from modelexpress_rl.inference.receiver import ObjectStorageGeneratorConfig
    from modelexpress_rl.inference.session import WeightUpdateSession
    from modelexpress_rl.inference.source import ObjectStorageSourceResolver

    from tests.test_refit_s3_receiver import _full_artifact, _full_inputs, _MemoryS3

    version = _full_inputs()
    weights = torch.full((2, 2), 7.0)
    storage = _MemoryS3(_full_artifact(weights))
    patch.setattr(canonical_delta, "S3Client", lambda **kwargs: storage)
    checkpoint = CanonicalDeltaUpdateMethod(
        model_name="test/model",
        config=ObjectStorageGeneratorConfig(
            storage_type=version.object_storage.storage_type,
            initial_base_version_id="base-a",
            seed_checkpoint_path=None,
            refit_checkpoint_dir=root / "shared",
        ),
    )
    peer = RuntimeTensorNixlUpdateMethod(
        manager=Mock(),
        device_id=rank,
        accelerator="cpu",
        runtime_tensors={"weight": target._model.weight},
    )
    donor = GeneratorPeerUpdateSource(
        worker=Mock(), mx_source_id="donor", worker_id="worker", identity=Mock()
    )
    resolver = Mock(kind=WeightSource.GENERATOR)
    resolver.supports.return_value = True
    resolver.payload_format.return_value = donor.payload_format
    mixed = scenario == "mixed"
    resolver.candidates.return_value = [donor] if mixed and rank == 0 else []
    patch.setattr(peer, "_prepare_peer_read", Mock())
    receive = Mock(side_effect=AssertionError("unexpected live peer write"))
    patch.setattr(peer, "_receive_peer", receive)
    session = WeightUpdateSession(
        resolvers=(resolver, ObjectStorageSourceResolver()),
        methods=(peer, checkpoint),
        installer=target,
        max_transfer_attempts=1,
        start_lease=Mock(),
        resolve_replay_chain=lambda v: (v,),
    )
    try:
        # Both methods must see an empty cache before the first rank stages.
        assert checkpoint.requires_full_root
        torch.distributed.barrier()
        if rank == 1:
            assert ready.wait(timeout=10)
            time.sleep(0.4)
        update = session.stage(version)
        if rank == 0:
            ready.set()
        if mixed:
            try:
                assert update.plan.method is (peer if rank == 0 else checkpoint)
                before = target._model.weight.detach().clone()
                with pytest.raises(IncompleteRefit, match="installation path"):
                    session.apply(update)
                assert not update.installation_started
                receive.assert_not_called()
                assert torch.equal(target._model.weight, before)
            finally:
                session.release(update)
            # Restage with no donors so both ranks use object storage.
            resolver.candidates.return_value = []
            update = session.stage(version)
        try:
            session.apply(update)
            assert update.applied
            assert torch.equal(target._model.weight, weights)
        finally:
            session.release(update)
    finally:
        peer.close()
        checkpoint.close()


def _run_tp_rank(rank, root, scenario, ready):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            group = SimpleNamespace(
                world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD
            )
            patch.setitem(
                sys.modules,
                "vllm.distributed.parallel_state",
                SimpleNamespace(get_tp_group=lambda: group),
            )
            patch.setenv("MX_REFIT_CHECKPOINT_LOAD_PLAN", "true")
            patch.setenv("MX_REFIT_INPLACE", "false")
            patch.setenv("MX_REFIT_DELTA_SURGICAL", "false")
            path = root / str(rank)
            path.mkdir()
            target, api, _ = _make_case(path, patch)
            target.configure_checkpoint(None)
            if scenario != "failure":
                _exercise_staged_routes(rank, root, target, patch, scenario, ready)
                return
            artifact = PreparedCheckpointArtifact(
                checkpoint=PreparedCheckpoint(
                    target_version="v1", path=path, metrics={}
                )
            )
            if rank == 1:
                api.fail = "read"
            with pytest.raises(
                RuntimeError, match="injected read" if rank else "validation failed on"
            ):
                target.install(artifact)
            assert "start" not in api.events
            api.fail = None
            target.install(artifact)
            assert target._live_version == "v1"
            if rank == 1:
                api.fail = "fence"
            update = PreparedCheckpointArtifact(
                checkpoint=PreparedCheckpoint(
                    target_version="v2", path=path, metrics={}
                )
            )
            with pytest.raises(
                RuntimeError, match="injected fence" if rank else "reload failed on"
            ):
                target.install(update)
            assert target._live_version is None
            with pytest.raises(IncompleteRefit, match="recreate the engine"):
                target.install(update)
            assert api.events.count("start") == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("scenario", ["bootstrap", "mixed", "failure"])
def test_tp_ranks_agree_before_writes_and_before_commit(tmp_path, scenario):
    ready = torch.multiprocessing.get_context("spawn").Event()
    torch.multiprocessing.spawn(
        _run_tp_rank, args=(tmp_path, scenario, ready), nprocs=2
    )


def test_load_plan_fallback_applies_all_staged_deltas(case, monkeypatch):
    from tests.test_refit_inplace import _stage

    target, api, path = case
    monkeypatch.setattr(target, "_install_in_place", lambda *args, **kwargs: None)
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "false")
    layers = []
    for index, (before, after) in enumerate(((3.0, 5.0), (5.0, 7.0))):
        layer = path / f"layer-{index}"
        values = tuple(
            torch.full((2, 2), value).view(torch.uint8).flatten().numpy()
            for value in (before, after)
        )
        _stage(layer, {"weight": values}).close()
        layers.append(layer)
    checkpoint = PreparedCheckpoint(
        target_version="v2", path=path, metrics={}, overlay=tuple(layers)
    )
    metrics = target.install(PreparedCheckpointArtifact(checkpoint=checkpoint))
    assert metrics["installation_checkpoint_load_plan"] == 1
    assert torch.equal(target._model.weight, torch.full((2, 2), 7.0))
    assert torch.equal(api.sources[0], torch.full((2, 2), 3.0))
