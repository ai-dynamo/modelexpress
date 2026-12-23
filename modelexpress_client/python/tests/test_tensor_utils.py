# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for tensor_utils: hidden tensor adoption, capture_tensor_attrs, checksums."""

import types

import pytest
import torch
import torch.nn as nn

from modelexpress import tensor_utils
from modelexpress.accelerators import CudaAcceleratorBackend
from modelexpress.tensor_utils import (
    _find_hidden_accel_tensors,
    adopt_bare_tensors,
    adopt_hidden_tensors,
    capture_tensor_attrs,
    collect_module_tensors,
    safe_checksum,
    storage_view,
    undiscovered_parameters,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class QuantConfig:
    """Simulates a quant config with hidden tensors (like FusedMoEQuantConfig)."""

    def __init__(self, device="cpu"):
        self.a1_gscale = torch.randn(8, device=device)
        self.a2_gscale = torch.randn(8, device=device)
        self.some_int = 42
        self.some_string = "hello"


class NestedObj:
    """Object with tensors nested in dicts and lists."""

    def __init__(self, device="cpu"):
        self.scales = {"w1": torch.randn(4, device=device), "w2": torch.randn(4, device=device)}
        self.buffers = [torch.randn(2, device=device)]


class FakeQuant:
    """Simulates a quant method object with a config."""

    def __init__(self, device="cpu"):
        self.config = QuantConfig(device)


class SimpleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


class ModuleWithQuant(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.quant_method = FakeQuant(device="cpu")


class ModuleWithNested(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.nested = NestedObj(device="cpu")


# ---------------------------------------------------------------------------
# _find_hidden_accel_tensors
# ---------------------------------------------------------------------------


class TestFindHiddenAccelTensors:
    def test_default_cuda_backend_ignores_cpu_tensor(self):
        config = QuantConfig(device="cpu")
        # CUDA backend: CPU tensors must be ignored.
        results = _find_hidden_accel_tensors(
            config, visited={}, accelerator_backend=CudaAcceleratorBackend()
        )
        assert len(results) == 0

    def test_finds_backend_tensor_on_plain_object(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        config = QuantConfig(device="cpu")
        results = _find_hidden_accel_tensors(config, visited={}, accelerator_backend=backend)
        assert len(results) == 2  # a1_gscale, a2_gscale

    def test_finds_tensors_in_nested_dicts_and_lists(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        nested = NestedObj(device="cpu")
        results = _find_hidden_accel_tensors(nested, visited={}, accelerator_backend=backend)
        assert len(results) == 3  # w1, w2, buffers[0]

    def test_skips_non_tensor_attrs(self):
        config = QuantConfig(device="cpu")
        # CUDA backend: CPU tensors must be ignored.
        results = _find_hidden_accel_tensors(
            config, visited={}, accelerator_backend=CudaAcceleratorBackend()
        )
        # CPU tensors are not CUDA; ints and strings are not tensors.
        # Nothing should be found.
        assert len(results) == 0

    def test_handles_circular_references(self):
        class Circular:
            pass

        obj = Circular()
        obj.self_ref = obj
        # CUDA backend: this no-op CPU object graph must stay ignored.
        results = _find_hidden_accel_tensors(
            obj, visited={}, accelerator_backend=CudaAcceleratorBackend()
        )
        assert len(results) == 0

    def test_respects_depth_limit(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")

        class Deep:
            pass

        # Build a chain deeper than the limit
        root = Deep()
        current = root
        for _ in range(25):
            child = Deep()
            current.child = child
            current = child
        current.tensor = torch.randn(4)

        results = _find_hidden_accel_tensors(root, visited={}, accelerator_backend=backend)
        # Depth 20 limit should prevent finding the deep tensor
        assert len(results) == 0


# ---------------------------------------------------------------------------
# adopt_hidden_tensors
# ---------------------------------------------------------------------------


class TestAdoptHiddenTensors:
    def test_no_hidden_tensors(self):
        model = SimpleModule()
        # Default CUDA backend: CPU tensors must be ignored.
        count = adopt_hidden_tensors(model)
        assert count == 0

    def test_adopts_backend_tensors_from_quant_method(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = ModuleWithQuant()
        count = adopt_hidden_tensors(module, backend)
        assert count == 2  # a1_gscale, a2_gscale

        # Verify they're now in named_buffers
        buffer_names = {name for name, _ in module.named_buffers()}
        assert any("a1_gscale" in name for name in buffer_names)
        assert any("a2_gscale" in name for name in buffer_names)

    def test_skips_already_registered_tensors(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = nn.Module()
        tensor = torch.randn(4)
        module.register_buffer("existing", tensor)

        class Holder:
            pass

        holder = Holder()
        holder.ref = tensor  # same tensor, already registered
        module.holder = holder

        # The CPU mock marks holder.ref as accelerator-owned; zero means dedup skipped it.
        count = adopt_hidden_tensors(module, backend)
        assert count == 0

    def test_adopts_nested_tensors(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = ModuleWithNested()
        count = adopt_hidden_tensors(module, backend)
        assert count == 3  # w1, w2, buffers[0]

    def test_cpu_tensors_ignored(self):
        module = ModuleWithQuant()  # CPU tensors by default
        # Default CUDA backend: CPU tensors must be ignored.
        count = adopt_hidden_tensors(module)
        assert count == 0

    def test_buffer_name_collisions_disambiguated(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = nn.Module()

        # Two hidden tensors under one module attribute whose paths sanitize
        # to the same base name: sanitization strips "[" and "]", so dict keys
        # "k[0]" and "k0" both normalize to `_mx_q_k0_t`. The second adoption
        # must hit the `while hasattr(...)` suffix branch instead of
        # overwriting the first buffer.
        module.q = {"k[0]": torch.randn(4), "k0": torch.randn(4)}

        count = adopt_hidden_tensors(module, backend)
        assert count == 2
        buffer_ptrs = {buf.data_ptr() for _, buf in module.named_buffers()}
        assert len(buffer_ptrs) == 2  # both survived, neither overwritten
        # The collision forced a numeric suffix onto the second buffer.
        buf_names = {name for name, _ in module.named_buffers()}
        assert any(name.endswith("_0") for name in buf_names)

    def test_shared_object_scanned_once(self, mock_accelerator_backend_cls, monkeypatch):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        shared = QuantConfig(device="cpu")
        model = nn.Sequential(*(ModuleWithQuant() for _ in range(8)))
        for layer in model:
            layer.quant_config = shared

        # Each attribute still reaches `shared`; what must happen once is the walk into it.
        inner_visits = 0
        original = tensor_utils._find_hidden_accel_tensors

        def counting(obj, *args, **kwargs):
            nonlocal inner_visits
            if obj is shared.a1_gscale:
                inner_visits += 1
            return original(obj, *args, **kwargs)

        monkeypatch.setattr(tensor_utils, "_find_hidden_accel_tensors", counting)

        # 8 layers x 2 own quant_method tensors, plus the shared config's 2 once.
        assert adopt_hidden_tensors(model, backend) == 18
        assert inner_visits == 1
        first_buffers = {name for name, _ in model[0].named_buffers()}
        assert any(name.startswith("_mx_quant_config_") for name in first_buffers)
        for layer in list(model)[1:]:
            assert not any(
                name.startswith("_mx_quant_config_") for name, _ in layer.named_buffers()
            )

    def test_shallower_path_revisits_object_cut_off_by_depth_limit(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        shared = QuantConfig(device="cpu")
        deep: object = shared
        for _ in range(20):
            deep = [deep]
        module = nn.Module()
        # `deep` is scanned first and reaches `shared` at the depth limit, too deep for its tensors.
        module.deep = deep
        module.shallow = shared

        assert adopt_hidden_tensors(module, backend) == 2
        buffer_names = {name for name, _ in module.named_buffers()}
        assert any(name.startswith("_mx_shallow_") for name in buffer_names)


class TestAdoptBareTensors:
    def test_promotes_bare_backend_tensors_only(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = nn.Module()
        module.child = nn.Module()
        module.child.W_UV = torch.randn(4)
        module.param = nn.Parameter(torch.randn(4))
        module.register_buffer("buf", torch.randn(4))
        module.kv_cache = torch.randn(4)

        assert adopt_bare_tensors(module, backend) == 1
        assert set(dict(module.named_buffers())) == {"buf", "child.W_UV"}
        assert set(dict(module.named_parameters())) == {"param"}
        assert "kv_cache" not in dict(module.named_buffers())

    def test_cpu_tensors_ignored(self):
        module = nn.Module()
        module.W_UV = torch.randn(4)
        assert adopt_bare_tensors(module) == 0


# ---------------------------------------------------------------------------
# capture_tensor_attrs
# ---------------------------------------------------------------------------


class TestCaptureTensorAttrs:
    def test_promotes_bare_backend_tensor_to_buffer(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = nn.Module()
        tensor = torch.randn(4)
        with capture_tensor_attrs(backend):
            module.my_tensor = tensor

        assert "my_tensor" in dict(module.named_buffers())

    def test_does_not_promote_parameter(self):
        module = nn.Module()
        param = nn.Parameter(torch.randn(4))
        with capture_tensor_attrs(CudaAcceleratorBackend()):
            module.my_param = param

        assert "my_param" in dict(module.named_parameters())
        assert "my_param" not in dict(module.named_buffers())

    def test_does_not_promote_cpu_tensor(self):
        module = nn.Module()
        with capture_tensor_attrs(CudaAcceleratorBackend()):
            module.cpu_tensor = torch.randn(4)

        assert "cpu_tensor" not in dict(module.named_buffers())

    def test_restores_setattr_after_exit(self):
        original = nn.Module.__setattr__
        with capture_tensor_attrs(CudaAcceleratorBackend()):
            assert nn.Module.__setattr__ is not original
        assert nn.Module.__setattr__ is original


# ---------------------------------------------------------------------------
# safe_checksum
# ---------------------------------------------------------------------------


class TestSafeChecksum:
    def test_deterministic(self):
        t = torch.ones(10)
        assert safe_checksum(t) == safe_checksum(t)

    def test_different_tensors_different_checksums(self):
        t1 = torch.ones(10)
        t2 = torch.zeros(10)
        assert safe_checksum(t1) != safe_checksum(t2)

    def test_scalar_tensor(self):
        t = torch.tensor(3.14)
        result = safe_checksum(t)
        assert not result.startswith("err:")

    def test_returns_8_hex_chars(self):
        t = torch.randn(100)
        result = safe_checksum(t)
        assert len(result) == 8
        int(result, 16)  # should be valid hex

    def test_permutation_sensitive(self):
        t1 = torch.tensor([1, 255], dtype=torch.uint8)
        t2 = torch.tensor([255, 1], dtype=torch.uint8)
        assert safe_checksum(t1) != safe_checksum(t2)

    def test_compensating_byte_delta_detected(self):
        t1 = torch.tensor([10, 20, 30], dtype=torch.uint8)
        t2 = torch.tensor([11, 19, 30], dtype=torch.uint8)
        assert safe_checksum(t1) != safe_checksum(t2)

    def test_multi_dim_tensor(self):
        t = torch.randn(4, 8)
        assert not safe_checksum(t).startswith("err:")

    def test_shape_independent(self):
        t = torch.randn(2, 3, 5)
        expected = safe_checksum(t.reshape(-1))
        assert safe_checksum(t) == expected
        assert safe_checksum(t.reshape(6, 5)) == expected

    def test_chunk_size_independent(self, monkeypatch):
        t = torch.randn(3, 17)
        expected = safe_checksum(t)
        monkeypatch.setattr(tensor_utils, "_CHECKSUM_CHUNK_BYTES", 7)
        assert safe_checksum(t) == expected

    def test_matches_unchunked_definition(self, monkeypatch):
        monkeypatch.setattr(tensor_utils, "_CHECKSUM_CHUNK_BYTES", 5)
        t = torch.arange(13, dtype=torch.uint8) * 19
        expected = sum(
            (b * ((i * 2654435761 + 1) & 0xFFFFFFFF)) & 0xFFFFFFFF
            for i, b in enumerate(t.tolist())
        ) & 0xFFFFFFFF
        assert safe_checksum(t) == format(expected, "08x")


# ---------------------------------------------------------------------------
# storage_view
# ---------------------------------------------------------------------------


class TestStorageView:
    def test_returns_contiguous_uint8(self):
        t = torch.randn(4, 4)
        sv = storage_view(t)
        assert sv.dtype == torch.uint8
        assert sv.is_contiguous()

    def test_covers_full_storage(self):
        t = torch.randn(4, 4)  # 16 floats * 4 bytes = 64 bytes
        sv = storage_view(t)
        assert sv.numel() == t.numel() * t.element_size()

    def test_non_contiguous_tensor_gets_full_storage(self):
        base = torch.randn(4, 4)
        view = base.T  # non-contiguous
        sv = storage_view(view)
        assert sv.numel() == base.numel() * base.element_size()


# ---------------------------------------------------------------------------
# undiscovered_parameters
# ---------------------------------------------------------------------------


class TestUndiscoveredParameters:
    def test_lists_non_empty_parameters_outside_accelerator(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="meta")
        model = nn.Module()
        model.on_accel = nn.Parameter(torch.empty(4, device="meta"))
        model.on_host = nn.Parameter(torch.empty(4))
        model.empty_on_host = nn.Parameter(torch.empty(0))
        model.register_buffer("host_buffer", torch.empty(4))
        assert undiscovered_parameters(model, backend) == ["on_host"]

    def test_empty_when_all_parameters_on_accelerator(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        assert undiscovered_parameters(nn.Linear(4, 4), backend) == []

    @pytest.mark.parametrize(
        ("include_host_parameters", "expected"),
        [(False, ["on_host", "on_meta"]), (True, ["on_meta"])],
    )
    def test_host_parameters_count_as_transferred_only_when_discovered(
        self, mock_accelerator_backend_cls, include_host_parameters, expected
    ):
        backend = mock_accelerator_backend_cls()
        model = nn.Module()
        model.on_host = nn.Parameter(torch.empty(4))
        model.on_meta = nn.Parameter(torch.empty(4, device="meta"))
        assert (
            undiscovered_parameters(
                model, backend, include_host_parameters=include_host_parameters
            )
            == expected
        )


# ---------------------------------------------------------------------------
# collect_module_tensors
# ---------------------------------------------------------------------------


class TestCollectModuleTensors:
    def test_collects_backend_parameters(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        model = nn.Linear(4, 4)
        tensors = collect_module_tensors(model, backend)
        assert "weight" in tensors
        assert "bias" in tensors

    def test_deduplicates_tied_weights(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        model = nn.Module()
        shared = nn.Parameter(torch.randn(4, 4))
        model.register_parameter("a", shared)
        model.register_parameter("b", shared)
        tensors = collect_module_tensors(model, backend)
        # Only one should be collected (same data_ptr)
        assert len(tensors) == 1

    def test_preserves_distinct_empty_parameters(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        model = nn.Module()
        model.register_parameter("a", nn.Parameter(torch.empty(0)))
        model.register_parameter("b", nn.Parameter(torch.empty(0)))

        tensors = collect_module_tensors(model, backend)

        assert set(tensors) == {"a", "b"}

    @pytest.mark.parametrize("include_host_parameters", [False, True])
    def test_host_parameters_only_when_requested(
        self, mock_accelerator_backend_cls, include_host_parameters
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="meta")
        model = nn.Module()
        model.on_accel = nn.Parameter(torch.empty(4, device="meta"))
        model.on_host = nn.Parameter(torch.zeros(4))
        model.register_buffer("host_buffer", torch.zeros(4))

        tensors = collect_module_tensors(
            model, backend, include_host_parameters=include_host_parameters
        )

        expected = {"on_accel", "on_host"} if include_host_parameters else {"on_accel"}
        assert set(tensors) == expected

    def test_host_parameter_overlapping_local_host_state_raises(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="meta")
        model = nn.Module()
        model.on_host = nn.Parameter(torch.zeros(4))

        with pytest.raises(ValueError, match="overlaps local runtime state"):
            collect_module_tensors(
                model,
                backend,
                preserve_local=[model.on_host.data],
                include_host_parameters=True,
            )

    def test_host_parameter_beside_unrelated_local_host_state_is_collected(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="meta")
        model = nn.Module()
        model.on_host = nn.Parameter(torch.zeros(4))

        tensors = collect_module_tensors(
            model,
            backend,
            preserve_local=[torch.zeros(4)],
            include_host_parameters=True,
        )

        assert set(tensors) == {"on_host"}

    def test_non_contiguous_registered_as_storage(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        model = nn.Module()
        base = torch.randn(4, 4)
        view = base.T  # non-contiguous
        model.register_buffer("nc_view", view, persistent=False)
        tensors = collect_module_tensors(model, backend)
        assert "nc_view.__storage" in tensors

    # Issue #1093: dedupe by data_ptr alone kept whichever same-address view
    # was visited first, so a shorter view first dropped the longer one and
    # its tail was never transferred.
    @staticmethod
    def _same_address_views(storage, order):
        # a.weight is the first half of b.weight: same data_ptr, different length.
        views = {"a": storage[:2], "b": storage}
        model = nn.Module()
        for name in order:
            model.add_module(name, nn.Linear(1, 1, bias=False))
            getattr(model, name).weight = nn.Parameter(views[name], requires_grad=False)
        return model

    @pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
    def test_same_address_views_keep_longest_range(
        self, mock_accelerator_backend_cls, order
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        storage = torch.tensor([1.0, 2.0, 3.0, 4.0])

        tensors = collect_module_tensors(
            self._same_address_views(storage, order), backend
        )

        assert {k: (v.data_ptr(), v.nbytes) for k, v in tensors.items()} == {
            "b.weight": (storage.data_ptr(), storage.nbytes)
        }

    @pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
    def test_same_address_views_fully_received(self, order):
        """CPU reproduction from #1093: receive_from_source copies every byte."""
        import ctypes

        from modelexpress.nixl_transfer import NixlTransferManager

        class HostOnly(CudaAcceleratorBackend):
            def is_accel_tensor(self, tensor):
                return tensor.device.type == "cpu"

            def set_device(self, device_id):
                pass

            def synchronize(self, device_id=None):
                pass

        class MemcpyAgent:  # stands in for NIXL: copies exactly the requested ranges
            def prep_xfer_dlist(self, xfer_list, **kw):
                return xfer_list

            def make_prepped_xfer(
                self, operation, local_xfer_side, remote_xfer_side, *a, **kw
            ):
                return list(zip(local_xfer_side, remote_xfer_side))

            def transfer(self, pairs):
                for (dst, n, _), (src, _, _) in pairs:
                    ctypes.memmove(dst, src, n)

            def check_xfer_state(self, pairs):
                return "DONE"

            def release_xfer_handle(self, pairs):
                pass

        src = torch.tensor([1.0, 2.0, 3.0, 4.0])
        dst = torch.zeros(4)
        managers = []
        for storage in (src, dst):
            tensors = collect_module_tensors(
                self._same_address_views(storage, order), HostOnly()
            )
            manager = NixlTransferManager("t1093", 0, accelerator_backend=HostOnly())
            manager._build_tensor_descriptors(tensors)
            managers.append(manager)
        receiver = managers[1]
        receiver._agent = MemcpyAgent()

        nbytes, _, _ = receiver.receive_from_source(
            b"",
            managers[0]._tensor_descriptors,
            remote_agent_name="src",
            require_exact_match=True,
        )

        assert nbytes == src.nbytes
        assert dst.tolist() == [1.0, 2.0, 3.0, 4.0]

    @pytest.mark.parametrize("prefix_first", [True, False])
    def test_contiguous_prefix_does_not_hide_storage_view(
        self, mock_accelerator_backend_cls, prefix_first
    ):
        """A contiguous prefix at the storage base must not suppress the
        full-storage view of a non-contiguous tensor sharing that base."""
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        base = torch.randn(4, 4)
        entries = [("prefix", base[0]), ("nc_view", base.T)]
        if not prefix_first:
            entries.reverse()
        model = nn.Module()
        for name, t in entries:
            model.register_buffer(name, t, persistent=False)

        tensors = collect_module_tensors(model, backend)

        assert {k: (v.data_ptr(), v.nbytes) for k, v in tensors.items()} == {
            "nc_view.__storage": (base.data_ptr(), base.nbytes)
        }


# ---------------------------------------------------------------------------
# Traversal robustness. Both shapes below were hit on SGLang + Kimi-K3, where
# they aborted registration entirely and left the worker serving without its
# container-held tensors. The trigger in each case is an attribute lookup made
# by the walk itself: on an object with no real __dict__, the `hasattr` probe
# reaches __getattr__, which is where lazy-import machinery runs.
# ---------------------------------------------------------------------------


class LazyProxy:
    """No real __dict__; __getattr__ raises for anything it cannot resolve.

    Mirrors transformers' _LazyModule asked for a class the installed version
    does not ship:
      Could not find VoxtralRealtimeTextModel neither in <module 'transformers.models'>
    """

    __slots__ = ()

    def __getattr__(self, name):
        raise RuntimeError(
            f"Could not find {name} neither in <module 'transformers.models'>"
        )


class CachingProxy:
    """No real __dict__; the lookup caches into the container being walked."""

    __slots__ = ("_parent",)

    def __init__(self, parent):
        object.__setattr__(self, "_parent", parent)

    def __getattr__(self, name):
        self._parent[f"cached_{len(self._parent)}"] = torch.zeros(1)
        raise AttributeError(name)


class TestTraversalRobustness:
    def test_raising_proxy_does_not_abort_the_scan(
        self, mock_accelerator_backend_cls
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        holder = {"weight": torch.randn(4), "proxy": LazyProxy()}
        found = _find_hidden_accel_tensors(
            holder, visited={}, accelerator_backend=backend
        )
        assert [t.numel() for _, t in found] == [4]

    def test_container_mutated_during_scan(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        holder = {"weight": torch.randn(4)}
        holder["proxy"] = CachingProxy(holder)
        found = _find_hidden_accel_tensors(
            holder, visited={}, accelerator_backend=backend
        )
        assert any(t.numel() == 4 for _, t in found)

    def test_module_objects_are_not_walked(self, mock_accelerator_backend_cls):
        """A module is an import registry; walking it runs lazy imports."""
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        mod = types.ModuleType("fake_transformers_models")
        mod.lazy = LazyProxy()
        holder = {"weight": torch.randn(4), "mod": mod}
        found = _find_hidden_accel_tensors(
            holder, visited={}, accelerator_backend=backend
        )
        assert [t.numel() for _, t in found] == [4]


def test_hidden_tensor_exclusion_is_optional_and_recursive(mock_accelerator_backend_cls):
    """An engine predicate prunes subtrees without changing default discovery."""
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    local = types.SimpleNamespace(tensor=torch.zeros(8))
    quant = torch.ones(4)
    graph = types.SimpleNamespace(nested=[{"local": local, "quant": quant}])
    found = _find_hidden_accel_tensors(graph, {}, backend)
    assert {t.data_ptr() for _, t in found} == {local.tensor.data_ptr(), quant.data_ptr()}
    found = _find_hidden_accel_tensors(
        graph, {}, backend, exclude=lambda obj: obj is local
    )
    assert [t.data_ptr() for _, t in found] == [quant.data_ptr()]


class _ClassDefaultModule(nn.Module):
    """A module whose post-load tensor has a class-level default."""

    _derived: torch.Tensor | None = None


class TestClassLevelDefault:
    def test_capture_promotes_over_class_default(self, mock_accelerator_backend_cls):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu")
        module = _ClassDefaultModule()
        value = torch.ones(2)
        with capture_tensor_attrs(backend):
            module._derived = value
        assert dict(module.named_buffers())["_derived"] is value
        assert module._derived is value
        assert "_derived" not in module.state_dict()
        assert _ClassDefaultModule()._derived is None

    def test_adopt_bare_tensors_over_class_default(self, mock_accelerator_backend_cls):
        module = _ClassDefaultModule()
        value = torch.ones(2)
        object.__setattr__(module, "_derived", value)
        assert adopt_bare_tensors(module, mock_accelerator_backend_cls(torch_device_type="cpu")) == 1
        assert dict(module.named_buffers())["_derived"] is value
        assert module._derived is value


@pytest.mark.parametrize("capture", [True, False])
def test_class_default_buffer_tracks_module_updates(mock_accelerator_backend_cls, capture):
    class Base(nn.Module):
        _derived = None

    class Derived(Base):
        pass

    module, sibling = Derived(), Derived()
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    if capture:
        with capture_tensor_attrs(backend):
            module._derived = torch.ones(2)
    else:
        module._derived = torch.ones(2)
        assert adopt_bare_tensors(module, backend) == 1

    assert "_derived" not in vars(module)
    replacement = torch.zeros(2)
    module._derived = replacement
    assert module._derived is dict(module.named_buffers())["_derived"] is replacement
    module.double()
    assert module._derived.dtype == torch.float64
    assert module._derived is dict(module.named_buffers())["_derived"]
    assert "_derived" not in module.state_dict()
    assert Base._derived is sibling._derived is None

    module._derived = None
    assert module._derived is None
    assert module._buffers["_derived"] is None
    del module._derived
    assert module._derived is None
    sibling._derived = "untouched"
    assert sibling._derived == "untouched"


@pytest.mark.parametrize("capture", [True, False])
def test_class_default_buffer_compiles_unpromoted_sibling(mock_accelerator_backend_cls, capture):
    class Module(nn.Module):
        _derived = None

        def forward(self, x):
            if self._derived is None:
                return x + 1
            return x + self._derived

    promoted, sibling = Module(), Module()
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    if capture:
        with capture_tensor_attrs(backend):
            promoted._derived = torch.full((2,), 3.0)
    else:
        promoted._derived = torch.full((2,), 3.0)
        adopt_bare_tensors(promoted, backend)
    for module in (sibling, promoted, Module()):
        x = torch.ones(2)
        compiled = torch.compile(module, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), module(x))
