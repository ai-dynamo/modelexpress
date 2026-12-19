# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import multiprocessing
import os
import signal

import pytest
import torch
from safetensors.torch import load_file

from modelexpress_rl import envs
from modelexpress_rl.inference.checkpoint_store import CheckpointState
from modelexpress_rl.inference.engines.vllm.inplace import with_staged_deltas
from tests.refit_fixtures import _checkpoint, _delta, _delta_snapshot, _FakeS3


def scene(tmp_path):
    objects = _delta_snapshot(
        [1.0, 2.0], [1.0, 3.0], identity="v1", base_identity="base"
    )
    objects.update(
        _delta_snapshot([1.0, 3.0], [4.0, 3.0], identity="v2", base_identity="v1")
    )
    objects.update(
        _delta_snapshot([4.0, 3.0], [4.0, 8.0], identity="v3", base_identity="v2")
    )
    checkpoint = _checkpoint(tmp_path, _FakeS3(objects), stage_deltas=True)
    return checkpoint


def prepare(checkpoint, version, base):
    return checkpoint.prepare_chain((_delta(version, base=base, identity=version),))


def weight(checkpoint):
    return load_file(checkpoint.local_checkpoint / "model.safetensors")["weight"]


def test_deferred_writes_are_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("MX_REFIT_STAGED_LAYERS", raising=False)
    assert envs.MX_REFIT_STAGED_LAYERS == 0
    checkpoint = scene(tmp_path)
    prepared = prepare(checkpoint, "v1", "base")
    assert prepared.materialized
    assert checkpoint.store.state().status is CheckpointState.READY
    assert torch.equal(weight(checkpoint), torch.tensor([1.0, 3.0]))


def test_staged_chain_preserves_files_and_reloads_through_overlays(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "2")
    checkpoint = scene(tmp_path)
    prepare(checkpoint, "v1", "base")
    prepared = prepare(checkpoint, "v2", "v1")
    assert not prepared.materialized
    assert checkpoint.store.state().base == "base"
    assert torch.equal(weight(checkpoint), torch.tensor([1.0, 2.0]))
    target = dict(
        with_staged_deltas([("weight", weight(checkpoint))], prepared.overlay)
    )
    assert torch.equal(target["weight"], torch.tensor([4.0, 3.0]))
    checkpoint.activate(prepared)
    checkpoint.materialize_head()
    assert checkpoint.store.state().status is CheckpointState.READY
    assert torch.equal(weight(checkpoint), torch.tensor([4.0, 3.0]))


def test_bad_delta_at_limit_keeps_valid_rewritten_head(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    prepared = prepare(checkpoint, "v1", "base")
    checkpoint.activate(prepared)
    # The incoming delta has checksums for another base, so verification fails.
    checkpoint.reader.objects.update(
        _delta_snapshot([9.0, 9.0], [4.0, 3.0], identity="v2", base_identity="v1")
    )
    with pytest.raises(RuntimeError, match="checksum differs"):
        prepare(checkpoint, "v2", "v1")
    state = checkpoint.store.state()
    assert (state.version, state.status) == ("v1", CheckpointState.READY)
    assert torch.equal(weight(checkpoint), torch.tensor([1.0, 3.0]))
    checkpoint.recover_incomplete_preparation()
    assert checkpoint.store.state().version == "v1"


def test_failed_copy_rewrite_keeps_staged_head(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    prepared = prepare(checkpoint, "v1", "base")
    checkpoint.activate(prepared)

    def fail(*args, **kwargs):
        raise OSError("injected write failure")

    monkeypatch.setattr(checkpoint, "_write_overlays", fail)
    with pytest.raises(OSError, match="injected"):
        checkpoint.materialize_head()
    state = checkpoint.store.state()
    assert (state.version, state.status) == ("v1", CheckpointState.STAGED)
    assert torch.equal(weight(checkpoint), torch.tensor([1.0, 2.0]))
    checkpoint.recover_incomplete_preparation()
    assert checkpoint.store.state().status is CheckpointState.STAGED


def test_failed_foreground_rewrite_requires_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    checkpoint.activate(prepare(checkpoint, "v1", "base"))
    checkpoint.materialize_head()
    checkpoint.activate(prepare(checkpoint, "v2", "v1"))

    def fail(*args, **kwargs):
        raise OSError("injected write failure")

    monkeypatch.setattr(checkpoint, "_write_overlays", fail)
    with pytest.raises(OSError, match="injected"):
        prepare(checkpoint, "v3", "v2")
    assert checkpoint.store.state().status is CheckpointState.UPDATING
    checkpoint.recover_incomplete_preparation()
    assert checkpoint.store.state().version == "base"
    assert checkpoint.store.state().status is CheckpointState.READY


def test_disabling_staging_materializes_existing_head(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "2")
    checkpoint = scene(tmp_path)
    prepare(checkpoint, "v1", "base")
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "0")
    prepared = prepare(checkpoint, "v1", "base")
    assert prepared.materialized
    assert prepared.metrics["perf/mx_receive_delta_rewrite"] > 0
    assert torch.equal(weight(checkpoint), torch.tensor([1.0, 3.0]))


def test_staged_state_survives_reinitialization(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "2")
    checkpoint = scene(tmp_path)
    prepare(checkpoint, "v1", "base")
    from modelexpress_rl.inference.receiver import _LocalCheckpoint
    from tests.refit_fixtures import _config

    checkpoint = _LocalCheckpoint(
        model_name="test/model",
        config=dataclasses.replace(_config(tmp_path), seed_checkpoint_path=None),
        reader=checkpoint.reader,
        stage_deltas=True,
    )
    assert checkpoint.initialize()
    assert checkpoint.store.state().status is CheckpointState.STAGED
    assert prepare(checkpoint, "v1", "base").overlay


def test_layer_limit_rejects_negative_value(monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        _ = envs.MX_REFIT_STAGED_LAYERS


def test_capacity_rejection_keeps_every_staged_dependency(tmp_path, monkeypatch):
    from modelexpress_rl.inference.receiver import _protected_versions
    from modelexpress_rl.inference.checkpoint_store import CheckpointCacheCapacityError

    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "3")
    checkpoint = scene(tmp_path)
    prepare(checkpoint, "v1", "base")
    prepare(checkpoint, "v2", "v1")
    store = checkpoint.store
    store.max_size_bytes = store.cache_size_bytes()
    with pytest.raises(CheckpointCacheCapacityError):
        store.ensure_capacity(
            1, protected_versions=_protected_versions(store, head=True)
        )
    assert store.staging_path("v1").is_dir()
    assert store.staging_path("v2").is_dir()
    assert torch.equal(
        dict(
            with_staged_deltas(
                [("weight", weight(checkpoint))],
                prepare(checkpoint, "v2", "v1").overlay,
            )
        )["weight"],
        torch.tensor([4.0, 3.0]),
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_activation_keeps_materialized_delta_base_under_pressure(
    tmp_path, monkeypatch, explicit
):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    checkpoint.activate(prepare(checkpoint, "v1", "base"))
    prepared = prepare(checkpoint, "v2", "v1")
    store = checkpoint.store
    assert prepared.overlay_base == "v1"
    store.max_size_bytes = store.cache_size_bytes()
    stale = store.materialized_path("stale")
    stale.mkdir()
    (stale / "unused").write_bytes(b"unused")
    if explicit:
        checkpoint.activate(prepared)
    else:
        with checkpoint.installation_context(prepared):
            pass
    assert not stale.exists()
    assert store.active_version() == "v2"
    # The idle worker cannot afford a private copy. Foreground reuse still fits.
    store.max_size_bytes = store.cache_size_bytes()
    assert checkpoint.materialize_head() is None
    assert store.state().status is CheckpointState.STAGED
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "0")
    assert prepare(checkpoint, "v2", "v1").materialized
    assert torch.equal(weight(checkpoint), torch.tensor([4.0, 3.0]))


def test_full_admission_rejection_preserves_unactivated_staged_head(
    tmp_path, monkeypatch
):
    from modelexpress_rl.inference.receiver import (
        _ObjectStorageVersion,
        CheckpointCacheCapacityError,
    )
    from modelexpress_rl.train import WeightPayloadFormat
    from tests.test_refit_s3_receiver import _full_artifact

    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    prepare(checkpoint, "v1", "base")
    prepared = prepare(checkpoint, "v2", "v1")
    store = checkpoint.store
    assert store.active_version() == "base"
    before = store.state()
    assert before.base == "v1"
    store.max_size_bytes = store.cache_size_bytes()
    checkpoint.reader.objects.update(
        _full_artifact(torch.tensor([7.0, 8.0]), version_label=7)
    )
    full = _ObjectStorageVersion(
        "replacement",
        None,
        WeightPayloadFormat.FULL_HF_CHECKPOINT,
        "s3://weights/test/v7/model.safetensors.index.json",
    )
    with pytest.raises(CheckpointCacheCapacityError):
        checkpoint.prepare(full)
    assert store.state() == before
    assert prepare(checkpoint, "v2", "v1").overlay == prepared.overlay
    checkpoint.activate(prepared)
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "0")
    assert prepare(checkpoint, "v2", "v1").materialized
    assert weight(checkpoint).tolist() == [4.0, 3.0]


@pytest.mark.parametrize("cause", ["quota", "host"])
def test_staging_exhaustion_materializes_valid_head_then_replays(
    tmp_path, monkeypatch, cause
):
    from modelexpress_rl.inference import receiver

    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "3")
    checkpoint = scene(tmp_path)
    first = prepare(checkpoint, "v1", "base")
    checkpoint.activate(first)
    assert not first.materialized
    if cause == "host":
        monkeypatch.setattr(receiver, "host_memory_budget", lambda: 0)
    else:
        # With a working copy, eager replay needs room only for the new artifact.
        store = checkpoint.store
        with store.replace_directory(
            store.materialized_path("base"), copy_from=store.full_path("base")
        ) as copy:
            store.record_artifact(
                copy, source=store.artifact_source(store.full_path("base"))
            )
        incoming = sum(
            len(b) for key, b in checkpoint.reader.objects.items() if "/v2/" in key
        )
        store.max_size_bytes = store.cache_size_bytes() + incoming
    prepared = prepare(checkpoint, "v2", "v1")
    assert prepared.materialized and prepared.staging is None
    assert prepared.metrics["perf/mx_receive_delta_rewrite"] > 0
    assert checkpoint.store.state().status is CheckpointState.READY
    assert weight(checkpoint).tolist() == [4.0, 3.0]


def test_overlay_reload_rejects_missing_parameters(tmp_path, monkeypatch):
    import sys
    from tests.test_refit_inplace import _installer

    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    prepared = prepare(checkpoint, "v1", "base")
    installer = _installer()
    model = torch.nn.Linear(2, 1)
    installer._model = model
    monkeypatch.setattr(installer, "_reload", lambda load: load(None))
    monkeypatch.setattr(
        model, "load_weights", lambda items: set(dict(items)), raising=False
    )

    class Loader:
        def __init__(self, config):
            pass

        def get_all_weights(self, config, model):
            yield "weight", weight(checkpoint)

    monkeypatch.setattr(
        sys.modules["vllm.model_executor.model_loader.default_loader"],
        "DefaultModelLoader",
        Loader,
    )
    with pytest.raises(ValueError, match="bias"):
        installer.install_checkpoint(prepared.path, overlay=prepared.overlay)


def test_prefetched_sibling_after_materialization_at_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    checkpoint.activate(prepare(checkpoint, "v1", "base"))
    checkpoint.prepare_chain(
        (_delta("v2", base="v1", identity="v2"),), expected_head="v1"
    )
    checkpoint.reader.objects.update(
        _delta_snapshot([1.0, 3.0], [9.0, 3.0], identity="other", base_identity="v1")
    )
    prepared = prepare(checkpoint, "other", "v1")
    assert prepared.overlay_base == "v1"
    checkpoint.activate(prepared)
    checkpoint.materialize_head()
    assert weight(checkpoint).tolist() == [9.0, 3.0]


def _kill_during_rewrite(tmp_path, idle):
    from modelexpress_rl.inference import receiver
    from tests.refit_fixtures import _config

    checkpoint = receiver._LocalCheckpoint(
        model_name="test/model",
        config=dataclasses.replace(_config(tmp_path), seed_checkpoint_path=None),
        reader=_FakeS3(
            _delta_snapshot([4.0, 3.0], [4.0, 8.0], identity="v3", base_identity="v2")
        ),
        stage_deltas=True,
    )
    assert checkpoint.initialize()
    write = receiver._write_all

    def interrupt(fd, data, offset):
        write(fd, data[:4], offset)
        os.kill(os.getpid(), signal.SIGKILL)

    receiver._write_all = interrupt
    if idle:
        checkpoint.materialize_head()
    else:
        checkpoint.prepare_chain(
            (_delta("v3", base="v2", identity="v3"),), expected_head="v2"
        )


@pytest.mark.parametrize("idle", [True, False])
def test_killed_background_rewrite_keeps_exact_base(tmp_path, monkeypatch, idle):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    checkpoint.activate(prepare(checkpoint, "v1", "base"))
    checkpoint.materialize_head()
    checkpoint.activate(prepare(checkpoint, "v2", "v1"))
    before = checkpoint.store.state()
    assert before.base == "v1"
    child = multiprocessing.get_context("spawn").Process(
        target=_kill_during_rewrite, args=(tmp_path, idle)
    )
    child.start()
    try:
        child.join(timeout=45)
        assert child.exitcode == -signal.SIGKILL
    finally:
        if child.is_alive():
            child.kill()
            child.join()

    checkpoint.recover_incomplete_preparation()
    assert checkpoint.store.state() == before
    assert checkpoint.store.active_version() == "v2"
    assert weight(checkpoint).tolist() == [1.0, 3.0]
    prepared = prepare(checkpoint, "v3", "v2")
    checkpoint.activate(prepared)
    checkpoint.materialize_head()
    assert weight(checkpoint).tolist() == [4.0, 8.0]


def test_synchronous_rewrite_is_charged_once_to_new_staged_target(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_REFIT_STAGED_LAYERS", "1")
    checkpoint = scene(tmp_path)
    checkpoint.activate(prepare(checkpoint, "v1", "base"))
    prepared = prepare(checkpoint, "v2", "v1")
    assert not prepared.materialized
    assert prepared.metrics["perf/mx_receive_delta_rewrite"] > 0
    reused = prepare(checkpoint, "v2", "v1")
    assert "perf/mx_receive_delta_rewrite" not in reused.metrics
