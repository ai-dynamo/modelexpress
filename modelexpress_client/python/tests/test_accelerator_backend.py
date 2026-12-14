# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for accelerator backend abstractions and capability gates."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.cuda._utils import _get_device_index

from modelexpress import p2p_pb2
from modelexpress.accelerators import (
    CudaAcceleratorBackend,
    NpuAcceleratorBackend,
    XpuAcceleratorBackend,
    accelerator_backend_for,
    current_accelerator_backend,
)
from modelexpress.adapter import EngineAdapter
from modelexpress.load_strategy.context import LoadResult
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress.types import TensorDescriptor


class TestCudaAcceleratorBackend:
    def test_cuda_backend_uses_nixl_vram_segment(self):
        backend = CudaAcceleratorBackend()

        assert backend.name == "cuda"
        assert backend.torch_device_type == "cuda"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p() is True
        assert backend.supports_pool_reg() is True
        assert backend.supports_vmm() is True
        assert backend.supports_gds() is True
        assert backend.requires_classic_alloc_pool() is True

    def test_cuda_backend_delegates_torch_calls(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            torch.cuda,
            "set_device",
            lambda device_id: calls.append(("set", device_id)),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
        monkeypatch.setattr(
            torch.cuda,
            "synchronize",
            lambda device_id=None: calls.append(("sync", device_id)),
        )
        monkeypatch.setattr(
            torch.cuda,
            "empty_cache",
            lambda: calls.append(("empty", None)),
        )

        backend = CudaAcceleratorBackend()
        backend.set_device(2)
        assert backend.current_device() == 3
        backend.synchronize(2)
        backend.synchronize()
        backend.empty_cache()

        assert calls == [
            ("set", 2),
            ("sync", 2),
            ("sync", None),
            ("empty", None),
        ]

    def test_cuda_backend_is_accel_tensor_uses_tensor_cuda_flag(self):
        backend = CudaAcceleratorBackend()

        assert backend.is_accel_tensor(torch.zeros(1)) is False

        class FakeCudaTensor:
            is_cuda = True

        assert backend.is_accel_tensor(FakeCudaTensor()) is True

    def test_cuda_backend_tensor_mem_type(self):
        backend = CudaAcceleratorBackend()

        class FakeCudaTensor:
            is_cuda = True

        assert backend.tensor_mem_type(FakeCudaTensor()) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(torch.zeros(1)) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="meta"):
            backend.tensor_mem_type(torch.empty(1, device="meta"))

    def test_accelerator_backend_for_cuda(self):
        assert isinstance(
            accelerator_backend_for(torch.device("cuda:0")),
            CudaAcceleratorBackend,
        )

    def test_accelerator_backend_for_rejects_unsupported_device(self):
        with pytest.raises(ValueError, match="supported device types"):
            accelerator_backend_for(torch.device("cpu"))


class TestXpuAcceleratorBackend:
    def test_xpu_backend_uses_nixl_vram_segment_and_disables_cuda_fast_paths(self):
        backend = XpuAcceleratorBackend()

        assert backend.name == "xpu"
        assert backend.torch_device_type == "xpu"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p() is True
        assert backend.supports_pool_reg() is False
        assert backend.supports_vmm() is False
        assert backend.supports_gds() is False
        assert backend.requires_classic_alloc_pool() is False

    def test_xpu_backend_delegates_torch_calls(self, monkeypatch):
        calls = []

        class FakeXpu:
            def set_device(self, device_id):
                calls.append(("set", device_id))

            def current_device(self):
                return 3

            def synchronize(self, device_id=None):
                calls.append(("sync", device_id))

            def empty_cache(self):
                calls.append(("empty", None))

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        backend = XpuAcceleratorBackend()
        backend.set_device(2)
        assert backend.current_device() == 3
        backend.synchronize(2)
        backend.synchronize()
        backend.empty_cache()

        assert calls == [
            ("set", 2),
            ("sync", 2),
            ("sync", None),
            ("empty", None),
        ]

    def test_xpu_backend_synchronize_falls_back_when_device_arg_unsupported(
        self,
        monkeypatch,
    ):
        calls = []

        class FakeXpu:
            def set_device(self, device_id):
                calls.append(("set", device_id))

            def current_device(self):
                return 7

            def synchronize(self):
                calls.append(("sync", None))

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        XpuAcceleratorBackend().synchronize(2)

        assert calls == [
            ("set", 2),
            ("sync", None),
            ("set", 7),
        ]

    def test_xpu_backend_empty_cache_noops_when_optional_api_absent(self, monkeypatch):
        class FakeXpu:
            pass

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        XpuAcceleratorBackend().empty_cache()

    def test_xpu_backend_is_accel_tensor_uses_device_type(self):
        backend = XpuAcceleratorBackend()

        class FakeTensor:
            def __init__(self, device_type):
                self.device = SimpleNamespace(type=device_type)

        assert backend.is_accel_tensor(FakeTensor("xpu")) is True
        assert backend.is_accel_tensor(FakeTensor("cuda")) is False
        assert backend.is_accel_tensor(FakeTensor("cpu")) is False

    def test_xpu_backend_tensor_mem_type(self):
        backend = XpuAcceleratorBackend()

        class FakeTensor:
            def __init__(self, device_type):
                self.device = SimpleNamespace(type=device_type)

        assert backend.tensor_mem_type(FakeTensor("xpu")) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(FakeTensor("cpu")) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="cuda"):
            backend.tensor_mem_type(FakeTensor("cuda"))

    def test_xpu_backend_torch_device(self):
        assert XpuAcceleratorBackend().torch_device(1) == torch.device("xpu", 1)

    def test_accelerator_backend_for_xpu_when_available(self, monkeypatch):
        fake_xpu = SimpleNamespace(is_available=lambda: True)
        monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

        assert isinstance(
            accelerator_backend_for(torch.device("xpu:0")),
            XpuAcceleratorBackend,
        )

    def test_accelerator_backend_for_xpu_rejects_unavailable_runtime(
        self,
        monkeypatch,
    ):
        fake_xpu = SimpleNamespace(is_available=lambda: False)
        monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

        with pytest.raises(ValueError, match="torch.xpu is not available"):
            accelerator_backend_for(torch.device("xpu:0"))


class TestCurrentAcceleratorBackend:
    @pytest.mark.parametrize(
        ("device_type", "backend_type"),
        [("cuda", CudaAcceleratorBackend), ("xpu", XpuAcceleratorBackend)],
    )
    def test_resolves_the_active_accelerator(
        self, monkeypatch, device_type, backend_type
    ):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.accelerator,
            "current_accelerator",
            lambda *args, **kwargs: torch.device(device_type),
        )
        monkeypatch.setattr(
            torch, "xpu", SimpleNamespace(is_available=lambda: True), raising=False
        )

        assert isinstance(current_accelerator_backend(), backend_type)

    def test_rejects_without_querying_when_no_accelerator_is_available(
        self, monkeypatch
    ):
        def current_accelerator(*args, **kwargs):
            raise AssertionError("current_accelerator must not be queried")

        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
        monkeypatch.setattr(
            torch.accelerator, "current_accelerator", current_accelerator
        )

        with pytest.raises(ValueError, match="No torch accelerator is available"):
            current_accelerator_backend()


class TestNpuAcceleratorBackend:
    def test_capabilities_and_memory_types(self):
        backend = NpuAcceleratorBackend()
        assert backend.name == backend.torch_device_type == "npu"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p()
        assert not backend.supports_vmm()
        assert not backend.supports_pool_reg()
        assert not backend.supports_gds()
        assert not backend.requires_classic_alloc_pool()

        tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
        assert backend.is_accel_tensor(tensor)
        assert backend.tensor_mem_type(tensor) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(torch.zeros(1)) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="meta"):
            backend.tensor_mem_type(torch.empty(1, device="meta"))

    def test_device_control(self, monkeypatch):
        runtime = MagicMock()
        runtime.current_device.return_value = 2
        monkeypatch.setattr(torch, "npu", runtime, raising=False)
        backend = NpuAcceleratorBackend()
        backend.set_device(2)
        assert backend.current_device() == 2
        backend.synchronize(2)
        backend.synchronize()
        backend.empty_cache()
        runtime.set_device.assert_called_once_with(2)
        assert [args.args for args in runtime.synchronize.call_args_list] == [(2,), (None,)]
        runtime.empty_cache.assert_called_once_with()
        with patch.object(torch, "device") as device:
            assert backend.torch_device(2) is device.return_value
            device.assert_called_once_with("npu", 2)

    def test_loads_extension_before_parsing_device(self, monkeypatch):
        monkeypatch.delattr(torch, "npu", raising=False)
        runtime = SimpleNamespace(is_available=lambda: True)

        def load_extension(name):
            assert name == "torch_npu"
            monkeypatch.setattr(torch, "npu", runtime, raising=False)

        def parse_device(device):
            assert torch.npu is runtime
            assert device == "npu:1"
            return SimpleNamespace(type="npu", index=1)

        with patch("modelexpress.accelerators.npu.import_module", side_effect=load_extension):
            with patch.object(torch, "device", side_effect=parse_device):
                assert isinstance(accelerator_backend_for("npu:1"), NpuAcceleratorBackend)

    def test_missing_extension(self, monkeypatch):
        monkeypatch.delattr(torch, "npu", raising=False)
        with patch("modelexpress.accelerators.npu.import_module", side_effect=ImportError):
            with pytest.raises(ValueError, match="torch_npu"):
                accelerator_backend_for("npu:0")

    def test_unavailable_runtime(self, monkeypatch):
        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False), raising=False)
        with patch.object(torch, "device", return_value=SimpleNamespace(type="npu")):
            with pytest.raises(ValueError, match=r"torch\.npu is not available"):
                accelerator_backend_for("npu:0")

    def test_cuda_selection_does_not_load_npu_extension(self, monkeypatch):
        monkeypatch.delattr(torch, "npu", raising=False)
        with patch("modelexpress.accelerators.npu.import_module") as load_extension:
            assert isinstance(accelerator_backend_for("cuda"), CudaAcceleratorBackend)
        load_extension.assert_not_called()


class TestAcceleratorCapabilityGates:
    def _make_manager(self, backend) -> NixlTransferManager:
        mgr = NixlTransferManager(
            agent_name="test",
            device_id=0,
            accelerator_backend=backend,
        )
        mgr._agent = MagicMock()
        mgr._agent.get_agent_metadata.return_value = b"metadata"
        return mgr

    def test_pool_reg_unsupported_falls_back_to_tensor_registration(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu", pool_reg=False)
        mgr = self._make_manager(backend)
        tensor = torch.zeros(4, dtype=torch.float32)
        monkeypatch.setenv("MX_POOL_REG", "1")

        with patch.object(
            NixlTransferManager,
            "_find_cuda_allocations",
            side_effect=AssertionError("pool discovery should not run"),
        ):
            assert mgr.register_tensors({"w": tensor}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )

    def test_tensor_registration_skips_zero_sized_regions(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        monkeypatch.delenv("MX_POOL_REG", raising=False)
        mgr = self._make_manager(mock_accelerator_backend_cls(torch_device_type="cpu"))
        tensor = torch.zeros(4, dtype=torch.float32)
        empty = torch.empty(0, dtype=torch.float32)

        assert mgr.register_tensors({"w": tensor, "empty": empty}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )
        assert [descriptor.name for descriptor in mgr.tensor_descriptors] == [
            "w",
            "empty",
        ]

    def test_vmm_arena_unsupported_falls_back_to_tensor_registration(
        self,
        mock_accelerator_backend_cls,
    ):
        class FakeArena:
            def registered_range(self):
                return 0x1000, 0x2000

        backend = mock_accelerator_backend_cls(torch_device_type="cpu", vmm=False)
        mgr = self._make_manager(backend)
        tensor = torch.zeros(1)

        assert mgr.register_arena(FakeArena(), {"w": tensor}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )

    def test_receive_uses_backend_device_ops_and_mem_type(
        self,
        mock_accelerator_backend_cls,
    ):
        backend = mock_accelerator_backend_cls(nixl_mem_type="VRAM")
        mgr = self._make_manager(backend)
        local = torch.zeros(4, dtype=torch.float32)
        mgr._tensors = {"w": local}
        mgr._agent.prep_xfer_dlist.side_effect = ["src", "dst"]
        mgr._agent.make_prepped_xfer.return_value = "handle"
        mgr._agent.check_xfer_state.return_value = "DONE"

        bytes_transferred, tensor_count, _ = mgr.receive_from_source(
            source_metadata=b"",
            source_tensors=[
                TensorDescriptor(
                    name="w",
                    addr=0x1000,
                    size=local.numel() * local.element_size(),
                    device_id=0,
                    dtype=str(local.dtype),
                )
            ],
            remote_agent_name="source",
        )

        assert bytes_transferred == local.numel() * local.element_size()
        assert tensor_count == 1
        assert backend.set_device_calls == [0]
        assert backend.synchronize_calls == [0]

    def test_gds_strategy_unavailable_when_backend_does_not_support_gds(
        self,
        mock_accelerator_backend_cls,
    ):
        """GDS is unavailable when the selected backend lacks GDS support."""
        from modelexpress.load_strategy.context import LoadContext
        from modelexpress.load_strategy.gds_strategy import GdsStrategy

        class Adapter(EngineAdapter):
            def apply_weight_iter(self, result: LoadResult, weights_iter):
                return result

        ctx = LoadContext(
            model_config=MagicMock(),
            load_config=MagicMock(),
            target_device=torch.device("cpu"),
            global_rank=0,
            worker_rank=0,
            local_rank=0,
            device_id=0,
            identity=MagicMock(),
            mx_client=MagicMock(),
            worker_id="test-worker",
            adapter=Adapter(),
            accelerator_backend=mock_accelerator_backend_cls(gds=False),
        )

        with patch(
            "modelexpress.gds_transfer.is_gds_available",
            side_effect=AssertionError("system GDS probe should not run"),
        ):
            assert GdsStrategy().is_available(ctx) is False

    def test_registered_buffer_scope_is_a_noop_without_a_pool_requirement(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(classic_alloc_pool=False)

        with patch.object(
            cuda_pool,
            "_get_pool",
            side_effect=AssertionError("classic pool should not be built"),
        ):
            scope = registered_buffer_alloc_scope(backend)
            assert isinstance(scope, type(nullcontext()))
            with scope:
                pass

    def test_registered_buffer_scope_uses_the_classic_pool_when_required(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(
            name="cuda",
            classic_alloc_pool=True,
        )
        entered = []

        @contextmanager
        def fake_use_mem_pool(pool, device=None):
            if device is not None:
                # Validate like the real use_mem_pool, which rejects indexless devices.
                _get_device_index(device)
            entered.append((pool, device))
            yield

        with (
            patch.object(cuda_pool, "_get_pool", side_effect=lambda i: f"pool{i}"),
            patch.object(torch.cuda, "use_mem_pool", fake_use_mem_pool),
            patch.object(torch.cuda, "current_device", return_value=3),
        ):
            with registered_buffer_alloc_scope(backend):
                pass
            with registered_buffer_alloc_scope(backend, device=torch.device("cuda", 1)):
                pass
            with registered_buffer_alloc_scope(backend, device=torch.device("cuda")):
                pass

        # Each device uses its own pool: the buffer's device when given,
        # otherwise the current one, which is also where an indexless device
        # allocates. use_mem_pool itself rejects an indexless device.
        assert entered == [("pool3", 3), ("pool1", 1), ("pool3", 3)]

    def test_classic_pool_is_created_per_device_with_that_device_current(self):
        from modelexpress_rl.refit.reshard import cuda_pool

        current = []

        @contextmanager
        def fake_device(index):
            current.append(index)
            yield
            current.pop()

        def fake_mem_pool(_allocator):
            # A MemPool registers with the device current at construction.
            return SimpleNamespace(created_on=current[-1])

        allocator = SimpleNamespace(allocator=lambda: "allocator")
        with (
            patch.dict(cuda_pool._pools, clear=True),
            patch.object(cuda_pool, "_get_allocator", return_value=allocator),
            patch.object(torch.cuda, "device", fake_device),
            patch.object(torch.cuda, "MemPool", fake_mem_pool),
        ):
            pool0, pool1 = cuda_pool._get_pool(0), cuda_pool._get_pool(1)
            assert (pool0.created_on, pool1.created_on) == (0, 1)
            assert cuda_pool._get_pool(1) is pool1

    def test_registered_buffer_scope_rejects_an_unimplemented_backend_pool(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(
            name="rocm",
            classic_alloc_pool=True,
        )

        with patch.object(
            cuda_pool,
            "_get_pool",
            side_effect=AssertionError("CUDA pool should not be built"),
        ):
            with pytest.raises(NotImplementedError, match="rocm"):
                registered_buffer_alloc_scope(backend)

    @pytest.mark.parametrize("device", ["cpu", "xpu:1"])
    def test_classic_cuda_alloc_rejects_a_non_cuda_device(self, device):
        from modelexpress_rl.refit.reshard import classic_cuda_alloc, cuda_pool

        with patch.object(cuda_pool, "_get_pool") as get_pool:
            with pytest.raises(ValueError, match="needs a CUDA device"):
                with classic_cuda_alloc(device):
                    pass

        get_pool.assert_not_called()

    def test_vmm_runtime_noops_when_backend_does_not_support_arena(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        from modelexpress.vmm import runtime as vmm_runtime

        monkeypatch.setenv("MX_VMM_ARENA", "1")

        class Ctx:
            global_rank = 0
            device_id = 0
            target_device = nullcontext()
            p2p_enabled = True
            is_reload = False

        ctx = Ctx()
        ctx.accelerator_backend = mock_accelerator_backend_cls(vmm=False)

        entered = False
        with vmm_runtime.maybe_enter_vmm_arena(ctx):
            entered = True

        assert entered is True
