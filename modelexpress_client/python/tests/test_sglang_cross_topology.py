# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from modelexpress.cross_topology.capture import CheckpointCapture
from modelexpress.cross_topology.planner import (
    plan_tensor,
    validate_domains,
)
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int64]
)
def test_captured_inputs_reconstruct_without_model_rules(tp, dtype):
    weights = {
        "arbitrary.expert.weight": torch.arange(35).reshape(5, 7).to(dtype).t(),
        "bias": torch.arange(3).to(dtype),
        "scalar": torch.tensor(2, dtype=dtype),
    }
    sources = []
    for rank in range(tp):
        capture = CheckpointCapture(rank, tp, "cpu", 10000)
        inputs = {name: t.clone() for name, t in weights.items()}
        for name, tensor in capture(iter(inputs.items())):
            assert tensor is inputs[name]
            tensor.zero_()  # Native loaders may transform inputs in place.
        assert capture.complete
        sources.append(capture.shards)
    transport = InMemoryReferenceTransport()
    for name, expected in weights.items():
        domains = [
            Shard(offset, tuple(t.shape), str(rank), t.data_ptr(), t.element_size())
            for rank, source in enumerate(sources)
            if name in source
            for t, offset, _ in [source[name]]
        ]
        target = torch.zeros_like(expected).contiguous()
        transport.read(plan_tensor(name, target, domains))
        torch.testing.assert_close(target, expected, rtol=0, atol=0)
    assert transport.bytes_moved == sum(
        t.numel() * t.element_size() for t in weights.values()
    )


def test_capture_rejects_duplicate_budget_and_incomplete_stream():
    tensor = torch.ones(4)
    with pytest.raises(ValueError, match="duplicate"):
        list(CheckpointCapture(0, 1, "cpu", 100)([("x", tensor), ("x", tensor)]))
    with pytest.raises(ValueError, match="staging budget"):
        list(CheckpointCapture(0, 1, "cpu", 1)([("x", tensor)]))
    capture = CheckpointCapture(0, 1, "cpu", 100)
    stream = capture([("x", tensor)])
    next(stream)
    adapter = SimpleNamespace(all_gather_state=lambda state: (state,))
    with pytest.raises(ValueError, match="complete HF stream"):
        capture.validate_group(adapter)
    list(stream)
    capture.validate_group(adapter)
    adapter.all_gather_state = lambda state: (state, (True, []))
    with pytest.raises(ValueError, match="complete HF stream"):
        capture.validate_group(adapter)


@pytest.mark.parametrize(
    "domains,error",
    [
        ([Shard((0, 0), (2, 4), "a", 1, 2)], "incomplete"),
        (
            [Shard((0, 0), (3, 4), "a", 1, 2), Shard((2, 0), (2, 4), "b", 2, 2)],
            "overlapping",
        ),
        ([Shard((0, 0), (5, 4), "a", 1, 2)], "out of bounds"),
        ([Shard((0,), (4,), "a", 1, 2)], "rank mismatch"),
        ([Shard((0, 0), (4, 4), "a", 1, 4)], "invalid source"),
    ],
)
def test_invalid_coverage_rejected(domains, error):
    with pytest.raises(ValueError, match=error):
        validate_domains((4, 4), domains)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_receive_verifies_checksum_and_rejects_corruption(monkeypatch, dtype):
    import base64
    import json

    from modelexpress.cross_topology import transfer as cross

    source = torch.arange(16).to(dtype).reshape(4, 4)
    shards = [source[:2].clone(), source[2:].clone()]
    manifests = []
    for rank, shard in enumerate(shards):
        manifests.append(
            {
                "schema": "test",
                "regions": [[shard.data_ptr(), shard.nbytes]],
                "publication_id": cross._publication_id([(0, "0"), (1, "1")], 2),
                "catalog": [
                    [
                        "weight",
                        {"shape": [4, 4], "dtype": str(dtype).removeprefix("torch.")},
                    ]
                ],
                "rank": rank,
                "tp": 2,
                "agent": str(rank),
                "device": 0,
                "memory_type": "DRAM",
                "metadata": base64.b64encode(str(rank).encode()).decode(),
                "tensors": {
                    "weight": {
                        "shape": [4, 4],
                        "offset": [rank * 2, 0],
                        "local_shape": [2, 4],
                        "addr": shard.data_ptr(),
                        "digest": cross.tensor_digest(shard),
                    }
                },
            }
        )
    monkeypatch.setattr(
        cross.CheckpointReads,
        "read",
        lambda self, endpoint, *args: json.dumps(manifests[int(endpoint)]).encode(),
    )

    class Manager:
        def __init__(self, *args):
            pass

        def initialize(self):
            pass

        def register_additional_tensors(self, buffers):
            pass

        def deregister_tensors(self, names):
            pass

        def add_remote_agent(self, metadata):
            return metadata

        def shutdown(self):
            pass

    monkeypatch.setattr(cross, "NixlTransferManager", Manager)
    monkeypatch.setattr(
        cross,
        "_receive_buffer",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        cross,
        "NixlReshardTransport",
        lambda *args, **kwargs: InMemoryReferenceTransport(),
    )
    adapter = SimpleNamespace(
        get_target_device=lambda: "cpu",
        get_device_id=lambda: 0,
        get_worker_rank=lambda: 0,
        all_gather_state=lambda state: (state,),
    )
    options = {
        "source_endpoints": ["0", "1"],
        "group_id": "test",
        "verify_checksums": True,
    }
    original_sessions = len(cross._failed_reads)
    try:
        stream = cross._receive(adapter, options, {"schema": "test"})
        buffers = dict(stream)
        assert stream.complete
        torch.testing.assert_close(buffers["weight"], source, rtol=0, atol=0)
        manifests[1]["catalog"][0][1]["shape"] = [4, 5]
        with pytest.raises(ValueError, match="catalogs differ"):
            cross._receive(adapter, options, {"schema": "test"})
        manifests[1]["catalog"][0][1]["shape"] = [4, 4]
        shards[1].zero_()
        with pytest.raises(ValueError, match="checksum mismatch"):
            dict(cross._receive(adapter, options, {"schema": "test"}))
        with pytest.raises(ValueError, match="staging budget"):
            cross._receive(
                adapter, dict(options, max_staging_bytes=1), {"schema": "test"}
            )
        with pytest.raises(ValueError, match="checkpoint, config or group mismatch"):
            cross._receive(adapter, options, {"schema": "wrong"})
        adapter.all_gather_state = lambda state: (state, (None, "another run"))
        with pytest.raises(ValueError, match="different source publications"):
            cross._receive(adapter, options, {"schema": "test"})
        adapter.all_gather_state = lambda state: (state, ("peer timed out", None))
        with pytest.raises(ValueError, match="peer timed out"):
            cross._receive(adapter, options, {"schema": "test"})
        adapter.all_gather_state = lambda state: (state,)
        before = len(cross._failed_reads)

        def fail_init(self):
            raise RuntimeError("NIXL unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(Manager, "initialize", fail_init)
            with pytest.raises(
                ValueError, match="source binding failed: .*NIXL unavailable"
            ):
                cross._receive(adapter, options, {"schema": "test"})
            assert len(cross._failed_reads) == before
        manifests[1]["metadata"] = manifests[0]["metadata"]
        with pytest.raises(ValueError, match="stale NIXL CPU registration"):
            cross._receive(adapter, options, {"schema": "test"})
        assert len(cross._failed_reads) == before
        manifests[1]["regions"][0][1] -= 1
        with pytest.raises(ValueError, match="exceeds registered arena"):
            cross._receive(adapter, options, {"schema": "test"})
        manifests[1]["regions"][0][1] += 1
        manifests[1]["agent"] = "restarted"
        with pytest.raises(ValueError, match="mixed or incomplete"):
            cross._receive(adapter, options, {"schema": "test"})
        manifests[1]["rank"] = 0
        with pytest.raises(ValueError, match="each TP rank exactly once"):
            cross._receive(adapter, options, {"schema": "test"})
    finally:
        del cross._failed_reads[original_sessions:]


def test_scalar_digest_preserves_dtype():
    from modelexpress.cross_topology.capture import tensor_digest

    assert tensor_digest(torch.tensor(2.0)) == tensor_digest(torch.tensor([2.0]))
    assert tensor_digest(torch.tensor(2.0)) != tensor_digest(torch.tensor(2))


def test_native_loader_captures_before_postprocessing(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    from modelexpress.engines.sglang import adapter as adapter_module
    from modelexpress.load_strategy.context import LoadResult

    config_module = ModuleType("sglang.srt.configs.load_config")
    config_module.LoadFormat = SimpleNamespace(AUTO="auto")
    loader_module = ModuleType("sglang.srt.model_loader.loader")
    original = torch.arange(8, dtype=torch.float32)
    checkpoint = original.clone()
    model = SimpleNamespace(postprocessed=False)

    class NativeLoader:
        def __init__(self, config):
            assert config.load_format == "auto"

        def _get_all_weights(self, config, destination):
            assert destination is model
            yield "new_architecture.weight", checkpoint

        @staticmethod
        def load_weights_and_postprocess(destination, weights, device):
            for name, tensor in weights:
                destination.name = name
                tensor.add_(100)
            destination.postprocessed = True

    loader_module.DefaultModelLoader = NativeLoader
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    monkeypatch.setitem(sys.modules, loader_module.__name__, loader_module)
    monkeypatch.setattr(adapter_module, "capture_tensor_attrs", lambda _: nullcontext())
    adapter = object.__new__(adapter_module.SglangAdapter)
    adapter.load_config = SimpleNamespace(load_format="remote_instance")
    adapter.model_config = SimpleNamespace()
    adapter.target_device = "cpu"
    adapter.accelerator_backend = None
    capture = CheckpointCapture(0, 2, "cpu", 1000)
    result = LoadResult(value=model, model=model)
    assert adapter.load_via_native(result, weight_iter_transform=capture) is result
    assert model.postprocessed
    assert capture.complete
    torch.testing.assert_close(capture.shards[model.name][0], original[:4])
    torch.testing.assert_close(checkpoint, original + 100)
    assert adapter.load_config.load_format == "remote_instance"


def test_source_catalog_agreement_allows_threaded_iterator_order():
    captures = [CheckpointCapture(rank, 2, "cpu", 1000) for rank in range(2)]
    weights = [("a", torch.ones(4)), ("b", torch.ones(2))]
    list(captures[0](weights))
    list(captures[1](reversed(weights)))
    states = tuple((capture.complete, capture.catalog) for capture in captures)
    adapter = SimpleNamespace(all_gather_state=lambda _: states)
    for capture in captures:
        capture.validate_group(adapter)


def test_stream_preserves_retained_views_and_bounds_registration(monkeypatch):
    from modelexpress.cross_topology import transfer as cross

    source = {f"weight{i}": torch.full((8,), float(i)) for i in range(3)}
    domains = {
        name: [Shard((0,), (8,), "source", t.data_ptr(), 4, cross.tensor_digest(t))]
        for name, t in source.items()
    }
    registered = {}

    class Manager:
        def register_additional_tensors(self, tensors):
            assert not registered
            registered.update(tensors)

        def deregister_tensors(self, names):
            for name in names:
                del registered[name]

    monkeypatch.setattr(
        cross,
        "_receive_buffer",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
    )
    fences = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: fences.append(True))
    stream = cross.ReceivedWeights(
        Manager(),
        {k: v.shape for k, v in source.items()},
        {k: v.dtype for k, v in source.items()},
        domains,
        max_staging_bytes=32,
    )
    stream.transport = InMemoryReferenceTransport()
    views = {}
    for name, tensor in stream:
        assert registered
        views[name] = tensor[2:]  # Native MoE loaders may keep aliases for later.
    assert stream.complete and not registered
    assert not fences
    assert stream.peak_registered_bytes == 32
    assert stream.transport.bytes_moved == 96
    for name, view in views.items():
        torch.testing.assert_close(view, source[name][2:])
    with pytest.raises(RuntimeError, match="only be consumed once"):
        list(stream)


def test_failed_read_keeps_registered_arena(monkeypatch):
    from modelexpress.cross_topology import transfer as cross

    registered = {}
    manager = SimpleNamespace(register_additional_tensors=registered.update)
    stream = cross.ReceivedWeights(
        manager,
        {"x": (4,)},
        {"x": torch.float32},
        {"x": [Shard((0,), (4,), "source", 1, 4)]},
    )

    def fail_read(descriptors):
        raise TimeoutError("completion unknown")

    stream.transport = SimpleNamespace(read=fail_read)
    monkeypatch.setattr(
        cross,
        "_receive_buffer",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
    )
    with pytest.raises(TimeoutError, match="completion unknown"):
        list(stream)
    assert not stream.complete
    assert list(registered.values()) == list(stream.arenas.values())


def test_capture_packs_registrations_and_counts_padding(monkeypatch):

    monkeypatch.setattr("modelexpress.cross_topology.capture._CAPTURE_CHUNK_BYTES", 512)
    capture = CheckpointCapture(0, 1, "cpu", 1024)
    weights = [(f"scale{i}", torch.tensor(float(i))) for i in range(4)]
    list(capture(weights))
    assert len(capture.arenas) == 2
    assert capture.allocated_bytes == 1024
    assert capture.bytes == 16
    for name, original in weights:
        tensor = capture.shards[name][0]
        torch.testing.assert_close(tensor, original)
        assert any(
            a.data_ptr() <= tensor.data_ptr() < a.data_ptr() + a.numel()
            for a in capture.arenas
        )
    with pytest.raises(ValueError, match="allocation exceeds staging budget"):
        list(
            CheckpointCapture(0, 1, "cpu", 1024)(
                weights + [("extra", torch.tensor(5.0))]
            )
        )


@pytest.mark.parametrize(
    "engine,checkpoint,accepted",
    [
        (None, None, True),
        ("modelopt_fp4", {"quant_method": "modelopt_fp4", "quant_algo": "NVFP4"}, True),
        ("modelopt_fp4", {"quant_method": "modelopt", "quant_algo": "NVFP4"}, True),
        *[
            (
                "modelopt_fp4",
                {"quant_method": "modelopt", "quant_algo": "NVFP4", key: value},
                False,
            )
            for key, value in [
                ("kv_cache_scheme", "FP8"),
                ("kv_cache_quant_algo", "FP8"),
                ("kv_cache_scheme", {"type": "float", "num_bits": 8}),
            ]
        ],
        ("modelopt_fp4", None, False),
        (
            "modelopt_fp4",
            {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
            False,
        ),
        (None, {"quant_method": "modelopt", "quant_algo": "NVFP4"}, False),
        ("fp8", {"quant_method": "fp8"}, False),
    ],
)
def test_only_explicit_serialized_nvfp4_is_enabled(engine, checkpoint, accepted):
    from modelexpress.engines.sglang.cross_topology import checkpoint_quantization

    config = SimpleNamespace(
        quantization=engine, hf_config=SimpleNamespace(quantization_config=checkpoint)
    )
    if accepted:
        assert checkpoint_quantization(config) == engine
    else:
        with pytest.raises(ValueError, match="serialized ModelOpt NVFP4"):
            checkpoint_quantization(config)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_packed_weights_and_scales_keep_exact_bytes(dtype):
    from modelexpress.cross_topology.capture import tensor_digest

    original = (torch.arange(35) * 7).reshape(5, 7).to(dtype)
    captures = [CheckpointCapture(rank, 2, "cpu", 2048) for rank in range(2)]
    for capture in captures:
        list(capture([("packed.weight_or_scale", original)]))
    shards = [
        Shard(offset, tuple(t.shape), str(rank), t.data_ptr(), t.element_size())
        for rank, capture in enumerate(captures)
        for t, offset, _ in capture.shards.values()
    ]
    target = torch.empty_like(original)
    InMemoryReferenceTransport().read(
        plan_tensor("packed.weight_or_scale", target, shards)
    )
    assert tensor_digest(target) == tensor_digest(original)


def mxfp4_checkpoint():
    return {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 32,
                    "symmetric": True,
                    "dynamic": False,
                },
            },
        },
    }


@pytest.mark.parametrize("location", ["root", "text", "text_dict", "hf_text", "both"])
def test_serialized_mxfp4_in_multimodal_config(location):
    from modelexpress.engines.sglang.cross_topology import checkpoint_quantization

    checkpoint = mxfp4_checkpoint()
    root = SimpleNamespace()
    config = SimpleNamespace(quantization="compressed-tensors", hf_config=root)
    if location in ("root", "both"):
        root.quantization_config = checkpoint
    if location in ("text", "both"):
        root.text_config = SimpleNamespace(quantization_config=checkpoint)
    elif location == "text_dict":
        root.text_config = {"quantization_config": checkpoint}
    elif location == "hf_text":
        config.hf_text_config = SimpleNamespace(quantization_config=checkpoint)
    assert checkpoint_quantization(config) == "compressed-tensors"
    config.quantization = None
    with pytest.raises(ValueError, match="serialized compressed-tensors MXFP4"):
        checkpoint_quantization(config)


@pytest.mark.parametrize(
    "scope,key,value",
    [
        ("root", "format", "pack-quantized"),
        ("root", "quantization_status", "frozen"),
        ("root", "quant_method", "mxfp4"),
        ("root", "kv_cache_scheme", {"num_bits": 8}),
        ("root", "config_groups", {}),
        ("group", "input_activations", {"num_bits": 8}),
        ("group", "output_activations", {"num_bits": 8}),
        ("group", "format", "float-quantized"),
        ("group", "weights", None),
        ("weight", "num_bits", 8),
        ("weight", "type", "int"),
        ("weight", "group_size", 64),
        ("weight", "strategy", "channel"),
        ("weight", "symmetric", False),
        ("weight", "dynamic", True),
    ],
)
def test_mxfp4_rejects_unsupported_schemes(scope, key, value):
    from modelexpress.engines.sglang.cross_topology import checkpoint_quantization

    checkpoint = mxfp4_checkpoint()
    group = checkpoint["config_groups"]["group_0"]
    target = {"root": checkpoint, "group": group, "weight": group["weights"]}[scope]
    target[key] = value
    config = SimpleNamespace(
        quantization="compressed-tensors",
        hf_config=SimpleNamespace(quantization_config=checkpoint),
    )
    with pytest.raises(ValueError, match="serialized compressed-tensors MXFP4"):
        checkpoint_quantization(config)


def test_conflicting_multimodal_quantization_fails_closed():
    from modelexpress.engines.sglang.cross_topology import checkpoint_quantization

    config = SimpleNamespace(
        quantization="compressed-tensors",
        hf_config=SimpleNamespace(
            quantization_config=mxfp4_checkpoint(),
            text_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
        ),
    )
    with pytest.raises(ValueError, match="conflicting"):
        checkpoint_quantization(config)


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, []])
def test_checksum_option_requires_boolean(value):
    from modelexpress.cross_topology.transfer import receive_settings

    with pytest.raises(TypeError, match="JSON boolean"):
        receive_settings({"verify_checksums": value})


def test_receive_settings_defaults_and_limits():
    from modelexpress.cross_topology.transfer import receive_settings

    assert receive_settings({})["verify_checksums"] is False
    assert "receive_mode" not in receive_settings({})
    for option in ("max_staging_bytes", "max_batch_bytes", "max_batch_descriptors"):
        for value in (0, -1, True, "64"):
            with pytest.raises(ValueError, match="positive integer"):
                receive_settings({option: value})
    with pytest.raises(ValueError, match="65536"):
        receive_settings({"max_batch_descriptors": 65537})
    with pytest.raises(ValueError, match="receive_mode"):
        receive_settings({"receive_mode": "unknown"})


def arena_stream(monkeypatch, *, verify=True, budget=128):
    from modelexpress.cross_topology import transfer as cross

    source = {
        "tiny": torch.tensor(3.0),
        "first": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "scale": torch.tensor(7, dtype=torch.int64),
        "receive": torch.arange(20, dtype=torch.bfloat16),
        "last": torch.arange(16, dtype=torch.uint8),
    }
    domains = {
        name: [
            Shard(
                (0,) * t.ndim,
                tuple(t.shape),
                "peer",
                t.data_ptr(),
                t.element_size(),
                cross.tensor_digest(t),
            )
        ]
        for name, t in source.items()
    }
    registered = {}
    calls = []

    class Manager:
        def register_additional_tensors(self, tensors):
            assert not registered.keys() & tensors.keys()
            registered.update(tensors)
            assert (
                sum(t.numel() * t.element_size() for t in registered.values()) <= budget
            )
            calls.append(tuple(tensors))

        def deregister_tensors(self, names):
            for name in names:
                del registered[name]

    class Transport(InMemoryReferenceTransport):
        batch_sizes = None

        def read(self, descriptors):
            if self.batch_sizes is None:
                self.batch_sizes = []
            self.batch_sizes.append(len(descriptors))
            assert 0 < len(descriptors) <= 2
            for d in descriptors:
                assert any(
                    t.data_ptr() <= d.dst_addr
                    and d.dst_addr + d.nbytes
                    <= t.data_ptr() + t.numel() * t.element_size()
                    for t in registered.values()
                )
            super().read(descriptors)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    stream = cross.ReceivedWeights(
        Manager(),
        {n: t.shape for n, t in source.items()},
        {n: t.dtype for n, t in source.items()},
        domains,
        verify_checksums=verify,
        max_staging_bytes=budget,
        max_batch_bytes=64,
        max_batch_descriptors=2,
    )
    stream.transport = Transport()
    return stream, source, registered, calls


@pytest.mark.parametrize("verify", [False, True])
def test_arena_reconstruction_and_retained_inputs(monkeypatch, verify):
    from modelexpress.cross_topology import transfer as cross

    stream, source, registered, calls = arena_stream(monkeypatch, verify=verify)
    if not verify:

        def unexpected_digest(tensor):
            raise AssertionError("verification must not run")

        monkeypatch.setattr(cross, "tensor_digest", unexpected_digest)
    outputs = {}
    for name, value in stream:
        torch.testing.assert_close(value, source[name], rtol=0, atol=0)
        outputs[name] = value
        value.add_(1)  # A native loader may retain and mutate its input.
    assert list(outputs) == list(source)
    for name, value in outputs.items():
        torch.testing.assert_close(value, source[name] + 1, rtol=0, atol=0)
    assert not registered and stream.complete
    assert stream.verified_inputs == (len(source) if verify else 0)
    assert stream.transport.bytes_moved == sum(
        t.numel() * t.element_size() for t in source.values()
    )
    assert len(calls) == 1
    assert stream.read_batches < len(source)
    assert stream.peak_registered_bytes <= stream.max_staging_bytes


def test_arena_largest_input_fits_exact_budget(monkeypatch):
    stream, source, registered, _ = arena_stream(monkeypatch, budget=48)
    values = dict(stream)
    assert not stream.tiny_views
    assert stream.peak_registered_bytes == 48
    assert not registered
    for name, value in values.items():
        torch.testing.assert_close(value, source[name], rtol=0, atol=0)


def test_arena_corruption_rejected_before_handoff(monkeypatch):
    stream, source, registered, _ = arena_stream(monkeypatch)
    source["tiny"].zero_()
    with pytest.raises(ValueError, match="checksum mismatch"):
        next(iter(stream))
    assert not stream.complete
    assert registered and stream.arenas


def test_arena_partial_read_failure_retains_all_destinations(monkeypatch):
    stream, source, registered, _ = arena_stream(monkeypatch)
    read = stream.transport.read
    calls = 0

    def fail_later(descriptors):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError("completion uncertain")
        read(descriptors)

    stream.transport.read = fail_later
    with pytest.raises(TimeoutError, match="uncertain"):
        list(stream)
    assert source["tiny"].item() == 3.0
    assert calls == 2
    assert not stream.complete
    assert len(registered) == len(stream.arenas) == 2


def test_arena_early_iterator_close_keeps_storage(monkeypatch):
    stream, source, registered, _ = arena_stream(monkeypatch)
    iterator = iter(stream)
    _, retained = next(iterator)
    iterator.close()
    assert not stream.complete
    assert registered and stream.arenas
    assert retained.item() == source["tiny"].item()


def test_batched_input_split_across_descriptor_sets(monkeypatch):
    from modelexpress.cross_topology import transfer as cross

    stream, source, registered, _ = arena_stream(monkeypatch)
    original = source["first"]
    shards = [original[i : i + 1].clone() for i in range(3)]
    stream.domains["first"] = [
        Shard(
            (i, 0),
            tuple(t.shape),
            str(i),
            t.data_ptr(),
            t.element_size(),
            cross.tensor_digest(t),
        )
        for i, t in enumerate(shards)
    ]
    result = dict(stream)
    torch.testing.assert_close(result["first"], original, rtol=0, atol=0)
    assert max(stream.transport.batch_sizes) == 2
    assert stream.verified_inputs == len(source)
    assert not registered


def test_native_publication_replays_rank_zero_order(monkeypatch):
    from modelexpress.cross_topology import transfer as cross

    class Manager:
        def __init__(self, name, device):
            self.agent_name = f"agent-{device}"

        def initialize(self):
            pass

        def shutdown(self):
            pass

        def register_tensors(self, registrations):
            return self.agent_name.encode()

    monkeypatch.setattr(cross, "NixlTransferManager", Manager)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cross, "_failed_reads", [])
    options = {
        "bind_host": "127.0.0.1",
        "port": 0,
        "source_endpoints": [],
        "group_id": "test",
    }
    identity = {"schema": cross._SCHEMA, "group_id": "test"}
    reads = cross.CheckpointReads()
    weights = [("w", torch.arange(8)), ("b", torch.ones(4))]
    members = [(0, "agent-0", None), (1, "agent-1", None)]
    servers = []
    try:
        for rank in range(2):
            capture = CheckpointCapture(rank, 2, "cpu", 1000)
            list(capture(weights if rank == 0 else reversed(weights)))
            adapter = SimpleNamespace(
                get_worker_rank=lambda rank=rank: rank,
                get_device_id=lambda rank=rank: rank,
                build_identity=lambda: SimpleNamespace(tensor_parallel_size=2),
                all_gather_state=lambda state, rank=rank: (
                    [None, None]
                    if state is None
                    else [
                        *members[:rank],
                        state,
                        *members[rank + 1 :],
                    ]
                ),
            )
            session = cross._publish(capture, adapter, options, identity)
            servers.append(session)
            options["source_endpoints"].insert(0, f"127.0.0.1:{session.server.port}")
        manifests, shapes, _, domains = cross._native_metadata(
            options, identity, cross.receive_settings(options), reads
        )
        assert [m["rank"] for m in manifests] == [0, 1]
        assert list(shapes) == ["w", "b"]
        assert [s.session for s in domains["w"]] == ["agent-0", "agent-1"]
    finally:
        reads.close()
        for session in servers:
            session.close()


@pytest.mark.parametrize("local", [True, False])
def test_failed_registration_stops_publication(monkeypatch, local):
    from unittest.mock import Mock

    from modelexpress.cross_topology import transfer as cross

    manager = Mock(agent_name="agent-0")
    if local:
        manager.register_tensors.side_effect = RuntimeError("registration unavailable")
    monkeypatch.setattr(cross, "NixlTransferManager", lambda *args: manager)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cross, "_failed_reads", [])
    adapter = Mock()
    adapter.get_worker_rank.return_value = 0
    adapter.build_identity.return_value.tensor_parallel_size = 2
    other_error = None if local else "registration unavailable"
    adapter.all_gather_state.side_effect = lambda state: (
        state,
        (1, "agent-1", other_error),
    )
    capture = CheckpointCapture(0, 2, "cpu", 1000)
    list(capture([("w", torch.arange(8))]))
    with pytest.raises(
        ValueError, match="source registration failed: .*registration unavailable"
    ):
        cross._publish(capture, adapter, {"bind_host": "127.0.0.1", "port": 0}, {})
    adapter.all_gather_state.assert_called_once()
    manager.shutdown.assert_called_once()
    assert not cross._failed_reads


def test_checkpoint_read_holds_source_until_explicit_release(monkeypatch):
    from unittest.mock import Mock

    import grpc

    from modelexpress.cross_topology.session import (
        CHECKPOINT_FORMAT,
        CheckpointReads,
        SourceSession,
        close_source,
    )
    from modelexpress.metadata.worker_server import WorkerGrpcServer

    server = WorkerGrpcServer(
        [],
        "group",
        checkpoint_manifests={CHECKPOINT_FORMAT: b"{}"},
        bind_host="127.0.0.1",
    )
    endpoint = f"127.0.0.1:{server.start()}"
    model = torch.nn.Module()
    manager = Mock()
    registrations = {"a": torch.ones(1)}
    session = SourceSession(server, manager, registrations, "generation")
    session.attach(model)
    reads = CheckpointReads()
    try:
        with pytest.raises(ValueError, match="max_manifest_bytes"):
            reads.read(endpoint, "group", 0)
        with pytest.raises(grpc.RpcError) as error:
            reads.read(endpoint, "group", 1)
        assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        with pytest.raises(grpc.RpcError) as error:
            reads.read(endpoint, "wrong", 100)
        assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert reads.read(endpoint, "group", 2) == b"{}"
        with pytest.raises(TimeoutError):
            close_source(model, timeout=0)
        manager.shutdown.assert_not_called()
        assert registrations
    finally:
        reads.close()
        close_source(model, timeout=1)
    close_source(model)
    manager.shutdown.assert_called_once()
    assert not registrations and server.port is None


def test_model_unload_stops_idle_source():
    import gc
    from unittest.mock import Mock

    from modelexpress.cross_topology.session import SourceSession

    model = torch.nn.Module()
    server, manager = Mock(), Mock()
    session = SourceSession(server, manager, {"a": torch.ones(1)}, "g")
    session.attach(model)
    del model
    gc.collect()
    server.stop.assert_called_once()
    manager.shutdown.assert_called_once()
    assert not session.registrations


def test_batch_waits_for_each_copy_stream_once(monkeypatch):
    from unittest.mock import Mock

    stream, _, _, _ = arena_stream(monkeypatch)
    cuda_stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: cuda_stream)
    for _ in range(3):
        stream._copy_owned(Mock(is_cuda=True))
    cuda_stream.record_event.assert_not_called()
    stream._wait_for_copies()
    stream._wait_for_copies()
    cuda_stream.record_event.assert_called_once()
    cuda_stream.record_event.return_value.synchronize.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [None, {"dynamic": True}, {"num_bits": 4}, {"type": "int"}, {"other": True}],
)
def test_static_fp8_kv_requires_finalized_nvfp4(change):
    from modelexpress.engines.sglang.cross_topology import checkpoint_quantization

    scheme = {"dynamic": False, "num_bits": 8, "type": "float"}
    scheme.update(change or {})
    checkpoint = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "kv_cache_scheme": scheme,
    }
    config = SimpleNamespace(
        quantization="modelopt_fp4",
        hf_config=SimpleNamespace(quantization_config=checkpoint),
    )
    with pytest.raises(ValueError, match="serialized ModelOpt NVFP4"):
        checkpoint_quantization(config)
    if change:
        with pytest.raises(ValueError, match="serialized ModelOpt NVFP4"):
            checkpoint_quantization(config, finalized_experts=True)
    else:
        assert checkpoint_quantization(config, finalized_experts=True) == "modelopt_fp4"
        checkpoint["kv_cache_quant_algo"] = "NVFP4"
        with pytest.raises(ValueError, match="serialized ModelOpt NVFP4"):
            checkpoint_quantization(config, finalized_experts=True)
