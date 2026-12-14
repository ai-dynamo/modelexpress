# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime state must stay local even when another catalog name aliases it."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from modelexpress.engines.vllm.adapter import VllmAdapter
from modelexpress.load_strategy.context import LoadResult
from modelexpress import tensor_utils
from modelexpress.tensor_utils import collect_module_tensors


def _model(
    *, registered=False, subclass=False, module_name=None, backend_name="FLASHINFER_MLA"
):
    cls = type(
        "FlashInferMLAImpl",
        (nn.Module,) if registered else (object,),
        {"__module__": module_name or "vllm.v1.attention.backends.mla.flashinfer_mla"},
    )
    if subclass:
        cls = type("ApplicationImpl", (cls,), {"__module__": "application"})
    impl = cls()
    counter = torch.arange(16, dtype=torch.uint8)
    if registered:
        impl.register_buffer("_multi_ctas_kv_counter_buffer", counter, persistent=False)
        impl.register_buffer("scale_recip", torch.tensor([0.5]))
    else:
        impl._multi_ctas_kv_counter_buffer = counter
        impl.scale_recip = torch.tensor([0.5])
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(8))
    model.impl = impl
    model.attn_backend = SimpleNamespace(get_name=lambda: backend_name)
    return model, counter


def _discover(model, backend):
    adapter = VllmAdapter.__new__(VllmAdapter)
    adapter.accelerator_backend = backend
    adapter.vllm_config = SimpleNamespace(speculative_config=None)
    adapter.model_config = SimpleNamespace()
    return adapter.discover_tensors(LoadResult(value=model, model=model))


def test_ascend_attention_scratch_and_alias_stay_local(mock_accelerator_backend_cls):
    model, _ = _model(backend_name="ASCEND_SFA")
    workspace = torch.ones(16)
    model.impl.topk_indices_buffer = workspace
    model.register_buffer("scratch_view", workspace[2:5])
    builder_cls = type(
        "AscendMLAMetadataBuilder", (), {"__module__": "vllm_ascend.attention.mla_v1"}
    )
    model.builder = builder_cls()
    model.builder.chunked_prefill_workspace = torch.ones(4)
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    tensors = _discover(model, backend)
    assert "scratch_view" not in tensors
    assert all(tensor.data_ptr() != workspace.data_ptr() for tensor in tensors.values())
    assert all("chunked_prefill_workspace" not in name for name in tensors)
    assert "weight" in tensors
    assert any("scale_recip" in name for name in tensors)


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
def test_counter_and_aliases_stay_local(registered, subclass, mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, counter = _model(registered=registered, subclass=subclass)
    before = counter.clone()
    model.register_buffer("counter_alias", counter)
    model.register_buffer("counter_slice", counter[4:8])
    model.register_buffer("counter_transpose", counter.view(4, 4).T)
    for _ in range(2):
        catalog = _discover(model, backend)
        assert len(catalog) == 2
        assert catalog["weight"].data_ptr() == model.weight.data_ptr()
        scale = next(t for n, t in catalog.items() if "scale_recip" in n)
        assert scale.item() == 0.5
        assert torch.equal(counter, before)


@pytest.mark.parametrize("registered", [False, True])
def test_backend_identity_survives_impl_rename(registered, mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, counter = _model(registered=registered, module_name="application.attention")
    type(model.impl).__name__ = "CustomAttentionImpl"
    catalog = _discover(model, backend)
    assert len(catalog) == 2
    assert all(t.data_ptr() != counter.data_ptr() for t in catalog.values())


@pytest.mark.parametrize("backend_name", ["FLASHINFER", "FLASHMLA", None])
def test_same_field_on_other_backend_is_not_silently_dropped(
    backend_name, mock_accelerator_backend_cls
):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, counter = _model(backend_name=backend_name)
    if backend_name is None:
        del model.attn_backend
    catalog = _discover(model, backend)
    assert any(t.data_ptr() == counter.data_ptr() for t in catalog.values())
    assert len(catalog) == 3


def test_counter_is_not_adopted_as_a_module_buffer(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, counter = _model()
    for _ in range(2):
        catalog = _discover(model, backend)
        assert len(catalog) == 2
        assert all(t.data_ptr() != counter.data_ptr() for _, t in model.named_buffers())


def test_no_instance_counter_is_a_noop(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, _ = _model()
    del model.impl._multi_ctas_kv_counter_buffer
    catalog = _discover(model, backend)
    assert len(catalog) == 2


def test_arbitrary_registered_buffers_are_retained(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model, _ = _model()
    model.register_buffer("runtime_counter", torch.ones(3))
    catalog = _discover(model, backend)
    assert "runtime_counter" in catalog


@pytest.mark.parametrize("kind", ["parameter", "partial_buffer", "widened_storage"])
def test_conflicting_transfer_is_rejected(kind, mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    allocation = torch.arange(32, dtype=torch.float32)
    counter = allocation[16:]
    if kind == "parameter":
        model.weight = nn.Parameter(counter)
    elif kind == "partial_buffer":
        model.register_buffer("derived", allocation[8:24])
    else:
        model.weight = nn.Parameter(allocation[:16].view(4, 4).T)
    before = allocation.clone()
    with pytest.raises(ValueError, match="overlaps local runtime state"):
        collect_module_tensors(model, backend, preserve_local=[counter])
    assert torch.equal(allocation, before)


def test_disjoint_contiguous_weight_sharing_storage_is_retained(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    allocation = torch.arange(32, dtype=torch.float32)
    model.weight = nn.Parameter(allocation[:16])
    model.register_buffer("local", allocation[16:])
    catalog = collect_module_tensors(model, backend, preserve_local=[model.local])
    assert list(catalog) == ["weight"]
    assert torch.equal(catalog["weight"], allocation[:16])


def test_noncontiguous_local_definition_is_rejected(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    with pytest.raises(ValueError, match="must be contiguous"):
        collect_module_tensors(nn.Module(), backend, preserve_local=[torch.ones(4, 4).T])


def test_empty_local_tensor_does_not_hide_empty_weights(mock_accelerator_backend_cls):
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = nn.Module()
    model.weight = nn.Parameter(torch.empty(0))
    catalog = collect_module_tensors(model, backend, preserve_local=[torch.empty(0)])
    assert list(catalog) == ["weight"]


@pytest.mark.parametrize(
    "backend_name",
    ["FLASHINFER_MLA_SPARSE", "FLASHINFER_MLA_SPARSE_SM120"],
)
@pytest.mark.parametrize("registered", [False, True])
def test_sparse_mla_restore_keeps_runtime_buffers_local(
    backend_name, registered, mock_accelerator_backend_cls
):
    """Cold and restored catalogs match while target scratch stays intact."""
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    source, _ = _model(backend_name=backend_name, registered=registered)
    target, _ = _model(backend_name=backend_name, registered=registered)
    for model in (source, target):
        del model.impl._multi_ctas_kv_counter_buffer
        topk = torch.arange(16, dtype=torch.int32)
        model.impl.topk_indices_buffer = topk
        model.indexer = nn.Module()
        model.indexer.topk_indices_buffer = topk
    workspace = torch.full((32,), 7, dtype=torch.uint8)
    target.impl._workspace_buffer = workspace
    target.register_buffer("workspace_alias", workspace[4:8])
    target.register_buffer("topk_alias", target.impl.topk_indices_buffer)
    tensor_utils.adopt_bare_tensors(target, backend)
    source_catalog = _discover(source, backend)
    target_catalog = _discover(target, backend)
    assert source_catalog.keys() == target_catalog.keys()
    assert len(source_catalog) == 2
    assert "weight" in target_catalog
    assert any("scale_recip" in name for name in target_catalog)
    with torch.no_grad():
        for tensor in target_catalog.values():
            tensor.fill_(9)
    assert torch.equal(workspace, torch.full((32,), 7, dtype=torch.uint8))
    assert torch.equal(target.impl.topk_indices_buffer, torch.arange(16, dtype=torch.int32))


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("registered", [False, True])
def test_kimi_zero_residual_stays_local(
    subclass: bool, registered: bool, mock_accelerator_backend_cls: type
) -> None:
    """Match cold and warmed catalogs without transferring the zero residual.

    Args:
        subclass: Whether the runner is an application subclass.
        registered: Whether the scratch tensor has already been adopted.
        mock_accelerator_backend_cls: CPU accelerator fixture.
    """
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    cls = type("LatentMoERunner", (torch.nn.Module,), {
        "__module__": "vllm.models.kimi_k3.nvidia.latent_moe_runner",
    })
    if subclass:
        cls = type("ApplicationRunner", (cls,), {"__module__": "application"})
    source, target = cls(), cls()
    for model in (source, target):
        model.weight = torch.nn.Parameter(torch.ones(8))
        model.register_buffer("scale_recip", torch.tensor([0.5]))
    target._zero_residual = torch.zeros(32)
    if registered:
        tensor_utils.adopt_bare_tensors(target, backend)
    target.register_buffer("residual_alias", target._zero_residual[4:8])
    source_catalog = _discover(source, backend)
    for _ in range(2):
        target_catalog = _discover(target, backend)
        assert source_catalog.keys() == target_catalog.keys()
        assert set(target_catalog) == {"weight", "scale_recip"}
        with torch.no_grad():
            for tensor in target_catalog.values():
                tensor.fill_(9)
        assert torch.count_nonzero(target._zero_residual) == 0


def test_unrelated_zero_residual_is_transferred(
    mock_accelerator_backend_cls: type,
) -> None:
    """Retain a same-named buffer on unrelated modules.

    Args:
        mock_accelerator_backend_cls: CPU accelerator fixture.
    """
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    model = torch.nn.Module()
    model.register_buffer("_zero_residual", torch.ones(8))
    assert "_zero_residual" in _discover(model, backend)


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("engine_module", [
    "vllm.model_executor.models.kimi_k25_vit", "application.vision",
])
def test_kimi_vision_rope_cache_stays_local(
    subclass: bool, engine_module: str,
    mock_accelerator_backend_cls: type,
) -> None:
    """Preserve the deterministic vision cache only for its engine class.

    Args:
        subclass: Whether the encoder is an application subclass.
        engine_module: Module identifying the real or unrelated encoder.
        mock_accelerator_backend_cls: CPU accelerator fixture.
    """
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    cls = type("Rope2DPosEmbRepeated", (torch.nn.Module,), {
        "__module__": engine_module,
    })
    if subclass:
        cls = type("ApplicationRope", (cls,), {"__module__": "application"})
    source, target = cls(), cls()
    for model in (source, target):
        model.weight = torch.nn.Parameter(torch.ones(8))
        model.register_buffer("scale_recip", torch.tensor([0.5]))
    cache = torch.arange(32, dtype=torch.float32).to(torch.complex64)
    target.register_buffer("freqs_cis", cache, persistent=False)
    target.register_buffer("cache_alias", cache[4:8], persistent=False)
    before = cache.clone()
    for _ in range(2):
        catalog = _discover(target, backend)
        if engine_module == "application.vision":
            assert "freqs_cis" in catalog
        else:
            assert catalog.keys() == _discover(source, backend).keys()
            assert set(catalog) == {"weight", "scale_recip"}
            with torch.no_grad():
                for tensor in catalog.values():
                    tensor.fill_(9)
            assert torch.equal(cache, before)


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("engine_module", [
    "vllm.v1.attention.ops.cp_common", "application.collective",
])
def test_dcp_peer_mappings_stay_local(
    subclass: bool, engine_module: str,
    mock_accelerator_backend_cls: type,
) -> None:
    """Exclude DCP peer mappings, pointers and synchronization state.

    Args:
        subclass: Whether the workspace subclasses the engine base class.
        engine_module: Module identifying the real or unrelated workspace.
        mock_accelerator_backend_cls: CPU accelerator fixture.
    """
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    cls = type("DirectCPWorkspace", (), {"__module__": engine_module})
    if subclass:
        cls = type("DirectDCPA2AWorkspace", (cls,), {
            "__module__": "vllm.v1.attention.ops.dcp",
        })
    workspace = cls()
    storage = torch.arange(32, dtype=torch.int32)
    peer_mapping = torch.zeros(32, dtype=torch.int32)
    pointers = torch.tensor([storage.data_ptr(), peer_mapping.data_ptr()])
    workspace._allocations = [(storage, object(), [storage, peer_mapping])]
    workspace.peer_signal_ptrs = pointers
    workspace.epoch = torch.zeros(1, dtype=torch.int64)
    workspace.cutedsl_counters = torch.zeros(9, dtype=torch.int32)
    model, _ = _model()
    model.impl.dcp_manager = SimpleNamespace(direct_a2a=workspace)
    for _ in range(2):
        catalog = _discover(model, backend)
        if engine_module == "application.collective":
            assert any(t.data_ptr() == peer_mapping.data_ptr()
                       for t in catalog.values())
        else:
            assert len(catalog) == 2
            assert "weight" in catalog
            assert any("scale_recip" in name for name in catalog)
            assert all("dcp_manager" not in name for name, _ in model.named_buffers())
            with torch.no_grad():
                for tensor in catalog.values():
                    tensor.fill_(9)
            assert torch.equal(storage, torch.arange(32, dtype=torch.int32))
            assert torch.count_nonzero(peer_mapping) == 0
            assert pointers.tolist() == [storage.data_ptr(), peer_mapping.data_ptr()]


def test_symmetric_memory_pointer_tables_stay_local(
    monkeypatch: pytest.MonkeyPatch, mock_accelerator_backend_cls: type,
) -> None:
    """Peer addresses from a rendezvous are process-local, whatever module owns them."""
    import torch.distributed._symmetric_memory as symm_mem

    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    handle = SimpleNamespace(
        buffer_ptrs=[0x7F0000000000, 0x7F0000100000], signal_pad_ptrs=[0, 0]
    )
    monkeypatch.setattr(symm_mem, "rendezvous", lambda *args, **kwargs: handle)
    monkeypatch.setattr(tensor_utils, "_symmetric_memory_pointers", set())
    with tensor_utils.record_symmetric_memory_pointers():
        symm_mem.rendezvous(torch.empty(0), "group")
    model, _ = _model()
    model.register_buffer(
        "peer_ptrs", torch.tensor(handle.buffer_ptrs), persistent=False
    )
    model.register_buffer("token_ids", torch.arange(4), persistent=False)
    catalog = _discover(model, backend)
    assert "peer_ptrs" not in catalog
    assert "token_ids" in catalog
