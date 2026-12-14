# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch import nn

from modelexpress.engines.vllm import adapter, loader
from modelexpress.engines.vllm.source_identity import is_pinned_revision
from modelexpress.load_strategy import base, execute_load_strategies
from modelexpress.load_strategy.context import LoadResult
from modelexpress.load_strategy.instant_tensor_strategy import InstantTensorStrategy
from modelexpress.load_strategy.model_streamer_strategy import (
    ModelStreamerStrategy,
    _resolve_model_uri,
)
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
from modelexpress.metadata.source_id import compute_mx_source_id
from modelexpress.types import ManifestMismatchError


@pytest.fixture
def config(monkeypatch, mock_accelerator_backend_cls):
    for name in (
        "MX_MODEL_URI", "MX_DRAFT_MODEL_URI", "MX_MODEL_REVISION",
        "MX_DRAFT_MODEL_REVISION", "MX_MODEL_NAME_OVERRIDE", "MX_DISABLE_DRAFT_P2P",
        "MX_ARTIFACT_READY_URL", "MX_P2P_COLD_START",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:8001")
    monkeypatch.setenv("MX_METADATA_PORT", "5555")
    monkeypatch.setenv("MX_DRAFT_PORT_OFFSET", "10000")
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    monkeypatch.setattr(adapter, "accelerator_backend_for", lambda device: backend)
    monkeypatch.setattr(adapter, "create_metadata_client", MagicMock())
    monkeypatch.setattr(loader, "_loader_registry", {})
    target = SimpleNamespace(
        model="org/model", model_weights=None, revision="rev", quantization=None,
        dtype=torch.float32, runner_type="generate",
    )
    draft = SimpleNamespace(**{**vars(target), "runner_type": "draft"})
    return SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            target_model_config=target, draft_model_config=draft, method="mtp",
        ),
        load_config=SimpleNamespace(device="cpu:0"),
        parallel_config=SimpleNamespace(rank=0, tensor_parallel_size=1, pipeline_parallel_size=1),
    )


@pytest.mark.parametrize("draft_first", [False, True])
def test_models_on_one_device_publish_and_wake_their_own_weights(config, draft_first):
    main, draft = (loader.MxModelLoader(config.load_config) for _ in range(2))
    loads = [(main, config.model_config), (draft, config.speculative_config.draft_model_config)]
    if draft_first:
        loads.reverse()

    def register_and_publish(model, ctx):
        base.register_tensors(model, ctx)
        base.publish_metadata(ctx)
        return model

    with (
        patch.object(loader, "initialize_model", side_effect=lambda **kw: nn.Linear(2, 2)),
        patch.object(loader, "run_load_strategy_chain", side_effect=register_and_publish),
        patch.object(loader, "install_vllm_cache_artifacts") as install,
        patch.object(loader, "schedule_vllm_cache_artifact_publish") as artifacts,
        patch.object(base, "is_nixl_available", return_value=True),
        patch.object(base, "_init_nixl_manager", side_effect=lambda *args: MagicMock(
            tensor_descriptors=[],
        )) as init,
        patch.object(base, "publish_metadata_and_ready") as publish,
    ):
        for model_loader, model_config in loads:
            model = model_loader.load_model(config, model_config)
            ctx = model_loader._ctx
            assert ctx.source_ready_fn is None
            expected = {"weight", "bias"}
            if model_loader is draft:
                expected.add("_mx_draft_ownership")
            assert set(ctx.tensors) == expected
            assert model.weight.data_ptr() == ctx.tensors["weight"].data_ptr()
            assert init.call_args.args[3] == 5555 + ctx.port_offset
            assert publish.call_args.args[5] == ctx.identity
            assert publish.call_args.kwargs["publication_namespace"] == ctx.publication_namespace
            assert publish.call_args.kwargs["port_offset"] == ctx.port_offset

    assert loader.get_model_loader(0) is main
    assert loader.get_model_loader(0, "draft") is draft
    assert main.tensors["weight"].data_ptr() != draft.tensors["weight"].data_ptr()
    assert main.nixl_manager is not draft.nixl_manager
    assert main._ctx.port_offset == 0 and draft._ctx.port_offset == 10000
    assert main._ctx.publication_namespace == ""
    assert draft._ctx.publication_namespace == "vllm-draft"
    assert main._ctx.version_model_name is None
    assert draft._ctx.version_model_name == main._ctx.identity.model_name
    assert compute_mx_source_id(main._ctx.identity) != compute_mx_source_id(draft._ctx.identity)
    assert not main._ctx.identity.extra_parameters
    assert draft._ctx.identity.extra_parameters["model_role"] == "draft"
    install.assert_called_once_with(main._ctx)
    artifacts.assert_called_once_with(main._ctx)
    clients = adapter.create_metadata_client.call_args_list
    assert {c.kwargs["port_offset"] for c in clients} == {0, 10000}

    managers = main.nixl_manager, draft.nixl_manager
    with (
        patch.object(loader, "unpublish_metadata") as withdraw,
        patch.object(loader, "register_tensors") as register,
        patch.object(loader, "publish_metadata") as publish,
    ):
        main.on_sleep(1)
        assert withdraw.call_args_list == [call(main._ctx), call(draft._ctx)]
        for manager in managers:
            manager.shutdown.assert_called_once()
        main.on_wake_up(["kv_cache"])
        publish.assert_not_called()
        main.on_wake_up(["weights"])
        assert publish.call_args_list == [call(main._ctx), call(draft._ctx)]
        assert register.call_count == 2
        draft.on_sleep(2)
        draft.on_wake_up(None)
        assert withdraw.call_args.args == (draft._ctx,)
        assert publish.call_count == 2


@pytest.mark.parametrize(
    "path,weights,revision,draft_uri,expected_uri,expected_revision",
    [
        ("/cache/main", None, "rev", None, "s3://main", "main-pin"),
        ("/cache/main", "s3://main", "rev", None, "s3://main", "main-pin"),
        ("/cache/main", None, "rev", "s3://other", "s3://other", "rev"),
        ("/cache/main", None, "other-rev", None, "/cache/main", "other-rev"),
        ("/cache/main", "/other/weights", "rev", None, "/other/weights", "rev"),
        ("org/draft", None, "rev", None, "org/draft", "rev"),
    ],
)
def test_draft_resolves_storage_and_revision_without_a_main_loader(
    config, monkeypatch, path, weights, revision, draft_uri, expected_uri, expected_revision,
):
    monkeypatch.setenv("MX_MODEL_URI", "s3://main")
    monkeypatch.setenv("MX_MODEL_REVISION", "main-pin")
    monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", "main-alias")
    if draft_uri:
        monkeypatch.setenv("MX_DRAFT_MODEL_URI", draft_uri)
    config.model_config.model = "/cache/main"
    config.model_config.model_weights = "s3://main"
    draft = config.speculative_config.draft_model_config
    draft.model, draft.model_weights, draft.revision = path, weights, revision
    ctx = adapter.build_vllm_load_context(config, draft)
    assert _resolve_model_uri(ctx) == expected_uri
    assert ctx.identity.revision == expected_revision
    assert ctx.version_model_name == "main-alias"
    assert (ctx.identity.model_name == "main-alias") == (expected_revision == "main-pin")
    assert is_pinned_revision(config, draft) == (expected_revision == "main-pin")

    monkeypatch.setenv("MX_DRAFT_MODEL_REVISION", "draft-pin")
    assert ctx.adapter.build_identity().revision == "draft-pin"
    assert is_pinned_revision(config, draft)


def test_draft_context_uses_target_name_for_version_checks(config):
    draft = config.speculative_config.draft_model_config
    draft.model = "org/draft"
    config.model_config = draft

    ctx = adapter.build_vllm_load_context(config, draft)
    assert ctx.version_model_name == "org/model"
    assert ctx.identity.model_name == "org/draft"


def test_draft_identity_keeps_loader_parallelism_across_methods_and_uris(config, monkeypatch):
    spec = config.speculative_config
    spec.method = "draft_model"
    spec.draft_parallel_config = SimpleNamespace(tensor_parallel_size=2)
    draft = spec.draft_model_config
    # vLLM can also pass a draft-scoped VllmConfig into the loader.
    config.model_config = draft
    config.parallel_config = spec.draft_parallel_config
    monkeypatch.setenv("MX_MODEL_URI", "s3://shared")
    ctx = adapter.build_vllm_load_context(config, draft)
    assert ctx.identity.tensor_parallel_size == 2
    assert dict(ctx.identity.extra_parameters) == {"model_role": "draft"}
    assert _resolve_model_uri(ctx) == "s3://shared"

    spec.method = "eagle"
    assert ctx.adapter.build_identity() == ctx.identity
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://different")
    other = adapter.build_vllm_load_context(config, draft)
    assert _resolve_model_uri(other) == "s3://different"
    assert other.identity == ctx.identity


@pytest.mark.parametrize("cold_start", [False, True])
def test_mtp_identity_uses_the_loaded_expert_layout(config, monkeypatch, cold_start):
    monkeypatch.setenv("MX_P2P_COLD_START", "1" if cold_start else "0")
    spec = config.speculative_config
    spec.draft_parallel_config = SimpleNamespace(tensor_parallel_size=2)
    config.parallel_config.tensor_parallel_size = 2
    source_ids = set()
    for enable_ep, dp, expected_ep in [(False, 1, 1), (True, 1, 2), (True, 2, 4)]:
        config.parallel_config.enable_expert_parallel = enable_ep
        config.parallel_config.data_parallel_size = dp
        ctx = adapter.build_vllm_load_context(config, spec.draft_model_config)
        assert ctx.identity.expert_parallel_size == expected_ep
        if cold_start:
            assert ctx.identity.extra_parameters["vllm_data_parallel_size"] == str(dp)
        source_ids.add(compute_mx_source_id(ctx.identity))
    assert len(source_ids) == 3


def test_draft_peer_miss_loads_its_own_checkpoint(config, monkeypatch):
    monkeypatch.setenv("MX_MODEL_URI", "s3://target")
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://draft")
    ctx = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    ctx.accelerator_backend.rdma_p2p = True
    ctx.mx_client.list_sources.return_value.instances = []
    model = nn.Linear(1, 1, bias=False)
    model.load_weights = lambda weights: model.load_state_dict(dict(weights))
    saved = {"weight": torch.full_like(model.weight, 42)}
    with (
        patch("modelexpress.load_strategy.rdma_strategy.is_nixl_available", return_value=True),
        patch.object(ctx.adapter, "all_gather_state", side_effect=lambda state: (state,)),
        patch.object(ModelStreamerStrategy, "supports_explicit_uri", return_value=True),
        patch.object(
            ctx.adapter, "build_model_streamer_weight_iter", return_value=saved.items()
        ) as read,
        patch.object(ctx.adapter, "after_weight_iter_load"),
        patch.object(base, "is_nixl_available", return_value=False),
    ):
        loaded = execute_load_strategies(model, ctx, [RdmaStrategy(), ModelStreamerStrategy()])
    assert ctx.mx_client.list_sources.call_args.kwargs["identity"] == ctx.identity
    read.assert_called_once_with("s3://draft", model=model)
    torch.testing.assert_close(loaded.weight, saved["weight"])


def test_fatal_draft_load_releases_cold_start_lease_and_preserves_main(config, monkeypatch):
    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "http://localhost/health")
    main, draft = (loader.MxModelLoader(config.load_config) for _ in range(2))
    manager, lease = MagicMock(), MagicMock()

    def load(model, ctx):
        assert ctx.source_ready_fn()
        if ctx.p2p_role == "draft":
            raise RuntimeError("draft failed")
        ctx.nixl_manager = manager
        ctx.donor_lease = lease
        return model

    with (
        patch("modelexpress.cold_start.coordinate") as elect,
        patch.object(loader, "_vllm_health_ready", return_value=True) as health,
        patch.object(loader, "initialize_model", side_effect=lambda **kw: nn.Linear(1, 1)),
        patch.object(loader, "install_vllm_cache_artifacts"),
        patch.object(loader, "schedule_vllm_cache_artifact_publish"),
        patch.object(loader, "run_load_strategy_chain", side_effect=load),
        patch.object(loader, "unpublish_metadata") as withdraw,
    ):
        main.load_model(config, config.model_config)
        with pytest.raises(RuntimeError, match="draft failed"):
            draft.load_model(config, config.speculative_config.draft_model_config)
    elect.assert_called_once_with(main._ctx, 1)
    assert [c.args[0].p2p_role for c in health.call_args_list] == ["main", "draft"]
    lease.stop.assert_called_once()
    withdraw.assert_not_called()
    manager.shutdown.assert_not_called()
    assert loader.get_model_loader(0) is main
    assert loader.get_model_loader(0, "draft") is None


def test_disabled_draft_uses_its_storage_and_leaves_main_enabled(config, monkeypatch):
    monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "1")
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://draft")
    monkeypatch.setenv("MX_DRAFT_PORT_OFFSET", "0")
    main = adapter.build_vllm_load_context(config, config.model_config)
    draft = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    assert main.p2p_enabled
    assert not RdmaStrategy().is_available(draft)
    assert draft.port_offset == 0
    assert not InstantTensorStrategy().is_available(draft)
    assert _resolve_model_uri(draft) == "s3://draft"


@pytest.mark.parametrize("method", ["mtp", "draft_model", "dflash", "dspark", "eagle3"])
def test_only_mtp_filters_target_shared_weights_when_flags_are_absent(config, method):
    config.speculative_config.method = method
    draft = config.speculative_config.draft_model_config
    draft.model = "org/draft"
    ctx = adapter.build_vllm_load_context(config, draft)
    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(3, 2)
    model.model.decoder = nn.Linear(2, 2, bias=False)
    model.model.shared_head = nn.Module()
    model.model.shared_head.head = nn.Linear(2, 3, bias=False)
    model.lm_head = nn.Linear(2, 3, bias=False)
    result = LoadResult(model, model)
    tensors = ctx.adapter.discover_tensors(result)
    expected = {"model.decoder.weight", "_mx_draft_ownership"}
    shared = {"model.embed_tokens.weight", "lm_head.weight", "model.shared_head.head.weight"}
    if method != "mtp":
        expected |= shared
    assert set(tensors) == expected
    assert tensors["_mx_draft_ownership"].tolist() == [2, 2]
    assert not ctx.adapter.requires_exact_tensor_catalog()
    ctx.adapter.after_rdma_receive(result)
    assert not hasattr(model, "has_own_embed_tokens")
    assert not hasattr(model, "has_own_lm_head")


@pytest.mark.parametrize(
    "method", ["mtp", "eagle", "eagle3", "dflash", "dspark", "draft_model", "unknown"]
)
@pytest.mark.parametrize("own_embed", [False, True])
@pytest.mark.parametrize("own_head", [False, True])
def test_draft_receive_restores_checkpoint_ownership(config, method, own_embed, own_head):
    spec = config.speculative_config
    spec.method = method
    draft = spec.draft_model_config
    draft.model = "org/draft"
    donor = adapter.build_vllm_load_context(config, draft)
    peer = adapter.build_vllm_load_context(config, draft)

    def make_result(embed, head):
        model = nn.Module()
        model.model = nn.Module()
        # vLLM allocates both modules even when the checkpoint omits them.
        model.model.embed_tokens = nn.Embedding(3, 2)
        model.lm_head = nn.Linear(2, 3, bias=False)
        model.has_own_embed_tokens = embed
        model.has_own_lm_head = head
        return LoadResult(model, model)

    source = make_result(own_embed, own_head)
    target = make_result(not own_embed, not own_head)
    source_tensors = donor.adapter.discover_tensors(source)
    target_tensors = peer.adapter.discover_tensors(target)
    assert source_tensors.keys() == target_tensors.keys()
    assert set(source_tensors) == {
        "model.embed_tokens.weight", "lm_head.weight", "_mx_draft_ownership"
    }
    ownership = source_tensors["_mx_draft_ownership"]
    assert ownership.dtype == torch.uint8
    assert ownership.tolist() == [int(own_embed), int(own_head)]
    with torch.no_grad():
        for name, tensor in target_tensors.items():
            tensor.copy_(source_tensors[name])
    peer.adapter.after_rdma_receive(target)

    assert target.model.has_own_embed_tokens is own_embed
    assert target.model.has_own_lm_head is own_head
    assert set(target.model.state_dict()) == {"model.embed_tokens.weight", "lm_head.weight"}
    torch.testing.assert_close(target.model.state_dict(), source.model.state_dict())


@pytest.mark.parametrize(
    "present,absent,expected",
    [
        ("has_own_embed_tokens", "has_own_lm_head", [0, 2]),
        ("has_own_lm_head", "has_own_embed_tokens", [2, 0]),
    ],
)
def test_draft_distinguishes_absent_and_false_flags(config, present, absent, expected):
    spec = config.speculative_config
    spec.method = "dflash"
    ctx = adapter.build_vllm_load_context(config, spec.draft_model_config)
    source, target = nn.Linear(2, 2), nn.Linear(2, 2)
    setattr(source, present, False)
    setattr(target, absent, True)
    src = ctx.adapter.discover_tensors(LoadResult(source, source))
    result = LoadResult(target, target)
    dst = ctx.adapter.discover_tensors(result)
    assert src["_mx_draft_ownership"].tolist() == expected
    dst["_mx_draft_ownership"].copy_(src["_mx_draft_ownership"])
    ctx.adapter.after_rdma_receive(result)
    assert getattr(target, present) is False
    assert not hasattr(target, absent)
    assert "_mx_draft_ownership" not in result.metadata


@pytest.mark.parametrize("invalid", [[1, 3], [1], [1, 0, 2]])
def test_draft_rejects_invalid_ownership_before_changing_the_model(config, invalid):
    spec = config.speculative_config
    spec.method = "eagle3"
    ctx = adapter.build_vllm_load_context(config, spec.draft_model_config)
    model = nn.Linear(2, 2)
    model.has_own_embed_tokens = False
    model.has_own_lm_head = False
    result = LoadResult(model, model)
    tensors = ctx.adapter.discover_tensors(result)
    tensors["_mx_draft_ownership"].resize_(len(invalid)).copy_(torch.tensor(invalid))
    with pytest.raises(ManifestMismatchError, match="ownership flags"):
        ctx.adapter.after_rdma_receive(result)
    assert model.has_own_embed_tokens is False
    assert model.has_own_lm_head is False


def test_draft_rejects_reserved_tensor_name(config):
    ctx = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    model = nn.Linear(2, 2)
    model.register_buffer("_mx_draft_ownership", torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(ValueError, match="Reserved transfer tensor name"):
        ctx.adapter.discover_tensors(LoadResult(model, model))


def test_draft_rejects_absence_of_class_flag_before_changing_the_model(config):
    class Draft(nn.Linear):
        has_own_lm_head = True

    ctx = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    model = Draft(2, 2)
    model.has_own_embed_tokens = False
    result = LoadResult(model, model)
    flags = ctx.adapter.discover_tensors(result)["_mx_draft_ownership"]
    assert flags.tolist() == [0, 1]
    flags.copy_(torch.tensor([1, 2]))
    with pytest.raises(ManifestMismatchError, match="has_own_lm_head"):
        ctx.adapter.after_rdma_receive(result)
    assert model.has_own_embed_tokens is False
    assert model.has_own_lm_head is True
