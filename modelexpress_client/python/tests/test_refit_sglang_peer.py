# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang peer refit with a real tensor lease server and CPU-backed transfers."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress import p2p_pb2
from modelexpress_rl.inference.engines.sglang import runtime as sglang_runtime
from modelexpress_rl.inference.methods import installed_tensor as peer
from modelexpress_rl.inference.engines.sglang.installer import _SglangInstaller
from modelexpress_rl.inference.plan import (
    InstalledRuntimeTensors,
    PreparedRuntimeTensors,
)
from modelexpress_rl.inference.runtime import (
    GeneratorRuntime,
    _create_installed_tensor_method,
)


@pytest.fixture
def workers(monkeypatch, request):
    monkeypatch.setenv("MX_WORKER_HOST", "127.0.0.1")
    monkeypatch.setenv("MX_WORKER_GRPC_PORT", "0")
    monkeypatch.setenv("MX_P2P_METADATA", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    manager = Mock(_listen_port=12345, agent_name="agent")
    manager.accelerator_backend.tensor_mem_type.return_value = (
        p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
    )
    monkeypatch.setattr(peer, "NixlTransferManager", Mock(return_value=manager))
    client = Mock()
    ready = {}

    def publish(identity, worker, worker_id):
        client.get_metadata.return_value = SimpleNamespace(found=True, worker=worker)
        return identity.revision

    def status(*, mx_source_id, worker_rank, worker_id, status, **kwargs):
        ready[mx_source_id] = (
            [
                SimpleNamespace(
                    mx_source_id=mx_source_id,
                    worker_rank=worker_rank,
                    worker_id=worker_id,
                )
            ]
            if status == p2p_pb2.SOURCE_STATUS_READY
            else []
        )
        return True

    client.publish_metadata.side_effect = publish
    client.update_status.side_effect = status
    client.list_sources.side_effect = lambda identity, status_filter: SimpleNamespace(
        instances=ready.get(identity.revision, [])
    )

    def runner():
        return SimpleNamespace(
            model_config=SimpleNamespace(model_path="test", dtype=torch.bfloat16),
            gpu_id=0,
            model=torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16),
            weight_updater=Mock(),
        )

    seed, follower = runner(), runner()
    quantization = getattr(request, "param", None)
    if quantization == "packed_int4":
        for worker in (seed, follower):
            worker.model_config.quantization = quantization
            worker.model.weight = torch.nn.Parameter(
                torch.zeros(4, 2, dtype=torch.int32).T, requires_grad=False
            )
            worker.model.scales = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    if quantization == "fp8":
        for worker in (seed, follower):
            worker.model_config.quantization = "fp8"
            model = worker.model
            model.weight = torch.nn.Parameter(
                model.weight.detach().to(torch.float8_e4m3fn), requires_grad=False
            )
            model.weight_scale_inv = torch.nn.Parameter(
                torch.zeros(2, 3).T, requires_grad=False
            )
            model.register_buffer(
                "weight_scale_inv_swizzled", torch.zeros(8, dtype=torch.uint8)
            )
            model.register_buffer("scratch", torch.zeros(2))
            model.k_scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)
            model.k_scale_float = 1.0

    parallel = SimpleNamespace(dp_size=1, pp_size=1, tp_rank=0)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: parallel),
    )

    def method(runner, worker_id):
        runner.server_args = SimpleNamespace(dist_init_addr=worker_id)
        engine = sglang_runtime.create_trainer_engine_runtime(runner)
        return _create_installed_tensor_method(
            capability=engine.installed_tensor,
            client=client,
            worker_id=worker_id,
            timeout=2,
        )

    donor = method(seed, "seed")
    reader = method(follower, "follower")
    try:
        yield donor, reader, seed, follower, manager
    finally:
        reader.close()
        donor.close()


def test_exact_version_peer_holds_seed_until_install(workers):
    donor, reader, seed, follower, manager = workers
    donor.publish("v1")
    resolver = reader.resolver()
    assert not list(resolver.candidates(SimpleNamespace(version_id="v2")))
    version = SimpleNamespace(version_id="v1")
    (source,) = resolver.candidates(version)
    prepared = reader.prepare(version=version, source=source)
    try:
        # A blocked seed must fail staging before SGLang can restore weights.
        session = Mock()
        runtime = GeneratorRuntime(
            engine=Mock(),
            session=session,
            methods=(),
            p2p_client=None,
            initial_version_id=None,
            peer=donor,
        )
        donor._timeout = 0
        with pytest.raises(TimeoutError, match="tensor readers"):
            runtime.stage(SimpleNamespace(version_id="v2"))
        session.release.assert_called_once_with(session.stage.return_value)

        def receive(*, destination_tensors, on_transfer_start, **kwargs):
            on_transfer_start()
            with torch.no_grad():
                destination_tensors["weight"].copy_(seed.model.weight)
            return 8, 1, 0.001

        manager.receive_from_source.side_effect = receive
        follower.weight_updater.end_weight_update.return_value = None
        installer = _SglangInstaller(
            follower, artifact_types=frozenset({PreparedRuntimeTensors})
        )
        with reader.installation_context(prepared):
            installer.install(prepared)
        follower.weight_updater.begin_weight_update.assert_not_called()
        follower.weight_updater.end_weight_update.assert_not_called()
        assert torch.equal(follower.model.weight, seed.model.weight)
    finally:
        reader.release(prepared)
    runtime.stage(SimpleNamespace(version_id="v2"))
    assert not list(resolver.candidates(version))


def test_peer_rejects_replaced_storage_during_receive(workers):
    _, reader, _, seed, _ = workers
    seed.model.weight = torch.nn.Parameter(seed.model.weight.clone())
    with pytest.raises(RuntimeError, match="storage changed"):
        reader._check_layout()


def test_publication_timeout_withdraws_source(workers):
    donor, _, _, _, _ = workers
    donor._client.list_sources.side_effect = lambda **kwargs: SimpleNamespace(
        instances=[]
    )
    donor._ready_timeout = 0
    with pytest.raises(TimeoutError, match="did not become ready"):
        donor.publish("v1")
    assert peer._get_worker_server(0, donor._namespace) is None


@pytest.mark.parametrize(
    "setting, expected",
    [
        (None, ["TRAINER"]),
        ("GENERATOR", ["GENERATOR"]),
        ("TRAINER,GENERATOR", ["TRAINER", "GENERATOR"]),
    ],
)
def test_sglang_source_selection(monkeypatch, setting, expected):
    import sys

    from modelexpress_rl import ModelExpressGeneratorClient
    from modelexpress_rl.inference import runtime
    from modelexpress_rl.inference.engines.sglang import get_modelexpress_generator

    monkeypatch.delenv("MX_GENERATOR_SOURCE_ORDER", raising=False)
    if setting:
        monkeypatch.setenv("MX_GENERATOR_SOURCE_ORDER", setting)
    parallel = SimpleNamespace(dp_size=1, pp_size=1, tp_rank=0)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: parallel),
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(model_path="test"),
        gpu_id=0,
        server_args=SimpleNamespace(
            modelexpress_config={"weight_source": "TRAINER", "model_name": "test"}
        ),
    )
    monkeypatch.setattr(
        ModelExpressGeneratorClient, "initialize", staticmethod(lambda config: config)
    )
    config = get_modelexpress_generator(runner)
    from modelexpress_rl.inference.engines.sglang.runtime import (
        create_trainer_engine_runtime,
    )

    engine = create_trainer_engine_runtime(runner)
    order = runtime._resolve_source_order(
        engine=engine, object_storage=None, source_order=config.source_order
    )
    assert [source.value for source in order] == expected


@pytest.mark.parametrize("workers", ["fp8"], indirect=True)
def test_fp8_peer_copies_installed_bytes_without_repacking(workers):
    donor, reader, seed, follower, manager = workers
    installer = _SglangInstaller(
        follower, artifact_types=frozenset({PreparedRuntimeTensors})
    )

    def receive(*, destination_tensors, source_tensors, on_transfer_start, **kwargs):
        from ctypes import memmove

        on_transfer_start()
        for descriptor in source_tensors:
            target = destination_tensors[descriptor.name]
            memmove(target.data_ptr(), descriptor.addr, descriptor.size)
        return sum(t.size for t in source_tensors), len(source_tensors), 0.001

    manager.receive_from_source.side_effect = receive
    seed.model.scratch.fill_(9)
    for step in (1, 2):
        version = SimpleNamespace(version_id=f"v{step}")
        if step == 2:
            # A trainer reload replaced the scale allocation after withdrawal.
            seed.model.weight_scale_inv.data = seed.model.weight_scale_inv.clone()
        seed.model.weight.copy_(torch.full((2, 2), step, dtype=torch.float32))
        seed.model.weight_scale_inv.copy_(torch.arange(6).reshape(3, 2) + step)
        seed.model.weight_scale_inv_swizzled.fill_(step)
        seed.model.k_scale.fill_(step + 1)
        donor.publish(version.version_id)
        (source,) = reader.resolver().candidates(version)
        prepared = reader.prepare(version=version, source=source)
        try:
            with reader.installation_context(prepared):
                installer.install(prepared)
        finally:
            reader.release(prepared)
            donor.withdraw()
        for name in ("weight", "weight_scale_inv", "weight_scale_inv_swizzled"):
            actual = getattr(follower.model, name).contiguous().view(torch.uint8)
            expected = getattr(seed.model, name).contiguous().view(torch.uint8)
            assert torch.equal(actual, expected)
        assert follower.model.k_scale_float == step + 1
        assert not follower.model.scratch.any()
        follower.weight_updater.end_weight_update.assert_not_called()


@pytest.mark.parametrize("workers", ["fp8"], indirect=True)
def test_fp8_peer_rejects_same_bytes_in_a_different_scale_layout(workers):
    donor, _, seed, _, manager = workers
    seed.model.weight_scale_inv.data = seed.model.weight_scale_inv.contiguous()
    with pytest.raises(RuntimeError, match="storage changed"):
        donor.publish("v1")
    manager.shutdown.assert_not_called()


@pytest.mark.parametrize("workers", ["packed_int4"], indirect=True)
def test_packed_integer_peer_preserves_runtime_layout(workers):
    donor, reader, seed, follower, manager = workers
    seed.model.weight.fill_(0x12345678)
    seed.model.scales.fill_(0.25)
    packed = follower.model.weight
    address = packed.data_ptr()

    def receive(*, destination_tensors, on_transfer_start, **kwargs):
        on_transfer_start()
        for name, tensor in destination_tensors.items():
            tensor.copy_(donor._runtime_tensors[name])
        return sum(t.nbytes for t in destination_tensors.values()), 2, 0.001

    manager.receive_from_source.side_effect = receive
    donor.publish("v1")
    version = SimpleNamespace(version_id="v1")
    (source,) = reader.resolver().candidates(version)
    prepared = reader.prepare(version=version, source=source)
    installer = _SglangInstaller(
        follower, artifact_types=frozenset({PreparedRuntimeTensors})
    )
    try:
        with reader.installation_context(prepared):
            installer.install(prepared)
    finally:
        reader.release(prepared)
    assert packed.data_ptr() == address
    assert torch.equal(packed, seed.model.weight)
    assert torch.equal(follower.model.scales, seed.model.scales)
    follower.weight_updater.begin_weight_update.assert_not_called()
    follower.weight_updater.end_weight_update.assert_not_called()


@pytest.mark.parametrize("workers", ["fp8"], indirect=True)
def test_fp8_installer_refreshes_dispatch_without_reallocating(workers, monkeypatch):
    import sys

    _, _, _, follower, _ = workers
    model = follower.model
    model.quant_method = SimpleNamespace(
        block_fp8_as_mxfp8=True, weight_block_size=[32, 32]
    )
    model.block_fp8_mxfp8_ready = False
    model.weight_scale_inv.power_of_two = False
    model.weight_scale_inv.fill_(2.0)
    before = model.weight_scale_inv_swizzled.data_ptr()
    encode = Mock()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.quantization.fp8_utils",
        SimpleNamespace(block_fp8_scale_to_mxfp8_e8m0=encode),
    )
    installer = _SglangInstaller(
        follower, artifact_types=frozenset({PreparedRuntimeTensors})
    )
    installer.install(InstalledRuntimeTensors(staged=Mock()))
    assert model.block_fp8_mxfp8_ready and model.weight_scale_inv.power_of_two
    assert model.weight_scale_inv_swizzled.data_ptr() == before
    encode.assert_called_once()
    follower.weight_updater.end_weight_update.assert_not_called()


@pytest.mark.parametrize("workers", ["fp8"], indirect=True)
def test_fp8_peer_refreshes_gemma_weight_in_place(workers):
    _, _, _, follower, _ = workers

    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
            self.register_buffer(
                "gemma_weight", torch.zeros_like(self.weight), persistent=False
            )

        def refresh_gemma_weight(self):
            self.gemma_weight.copy_(self.weight).add_(1.0)

    norm = follower.model.norm = Norm()
    address = norm.gemma_weight.data_ptr()
    installer = _SglangInstaller(
        follower, artifact_types=frozenset({PreparedRuntimeTensors})
    )
    for value in (0.5, -0.25):
        with torch.no_grad():
            norm.weight.fill_(value)
        installer.install(InstalledRuntimeTensors(staged=Mock()))
        assert norm.gemma_weight.data_ptr() == address
        torch.testing.assert_close(norm.gemma_weight, norm.weight + 1)
    follower.weight_updater.end_weight_update.assert_not_called()
