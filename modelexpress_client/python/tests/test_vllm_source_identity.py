# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for build_source_identity on the vLLM engine path.

The expert-parallel coverage here exists because vLLM's ParallelConfig has no
expert_parallel_size attribute. Reading one with a getattr default silently
published a constant, so every assertion below pins a value that a missing
attribute cannot produce.
"""

from types import SimpleNamespace

import pytest
import torch

from modelexpress import p2p_pb2
from modelexpress.engines.vllm.source_identity import (
    _derive_expert_parallel_size,
    build_source_identity,
)


def _parallel_config(**overrides):
    """A ParallelConfig stand-in carrying only the attributes vLLM really has.

    Deliberately does NOT define expert_parallel_size: the defect under test
    was reading an attribute that does not exist on the real object.
    """
    fields = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_expert_parallel": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _model_config(**overrides):
    fields = {
        "model": "deepseek-ai/DeepSeek-V2-Lite",
        "dtype": torch.bfloat16,
        "quantization": None,
        "revision": "abc123",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _vllm_config(parallel):
    return SimpleNamespace(parallel_config=parallel)


@pytest.mark.parametrize("model_name", [None, "", "mx_model_abc"])
def test_build_source_identity_uses_supplied_model_name(monkeypatch, model_name):
    """Identity construction uses its supplied config, regardless of MX_MODEL_NAME_OVERRIDE."""
    if model_name is None:
        monkeypatch.delenv("MX_MODEL_NAME_OVERRIDE", raising=False)
    else:
        monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", model_name)
    model_path = "/root/.cache/vllm/assets/model_streamer/0088a9aa"
    model_config = _model_config(model=model_path)

    identity = build_source_identity(_vllm_config(_parallel_config()), model_config)

    assert identity.model_name == model_path
    assert model_config.model == model_path


def test_expert_parallel_disabled_is_one_not_zero():
    assert _derive_expert_parallel_size(_parallel_config()) == 1
    assert (
        _derive_expert_parallel_size(
            _parallel_config(tensor_parallel_size=2, data_parallel_size=4)
        )
        == 1
    )


def test_expert_parallel_world_size_spans_data_parallelism():
    """The MX-440 breaking pair: same flags, different DP, must not collide."""
    dp1 = _derive_expert_parallel_size(
        _parallel_config(tensor_parallel_size=2, enable_expert_parallel=True)
    )
    dp2 = _derive_expert_parallel_size(
        _parallel_config(
            tensor_parallel_size=2, data_parallel_size=2, enable_expert_parallel=True
        )
    )

    assert dp1 == 2
    assert dp2 == 4
    assert dp1 != dp2


def test_expert_parallel_world_size_includes_prefill_context_parallelism():
    assert (
        _derive_expert_parallel_size(
            _parallel_config(
                tensor_parallel_size=2,
                data_parallel_size=2,
                prefill_context_parallel_size=3,
                enable_expert_parallel=True,
            )
        )
        == 12
    )


def test_prefill_context_parallel_size_absent_defaults_to_one():
    """Older vLLM has no prefill-context parallelism; absence means 1, not 0."""
    parallel = _parallel_config(tensor_parallel_size=2, enable_expert_parallel=True)
    del parallel.prefill_context_parallel_size

    assert _derive_expert_parallel_size(parallel) == 2


def test_decode_context_parallel_size_is_not_in_the_product():
    parallel = _parallel_config(tensor_parallel_size=2, enable_expert_parallel=True)
    parallel.decode_context_parallel_size = 8

    assert _derive_expert_parallel_size(parallel) == 2


@pytest.mark.parametrize(
    "overrides, expected_ep",
    [
        ({}, 1),
        ({"enable_expert_parallel": True, "tensor_parallel_size": 2}, 2),
        (
            {
                "enable_expert_parallel": True,
                "tensor_parallel_size": 2,
                "data_parallel_size": 2,
            },
            4,
        ),
    ],
)
def test_build_source_identity_publishes_derived_expert_parallel_size(
    overrides, expected_ep
):
    parallel = _parallel_config(**overrides)
    identity = build_source_identity(_vllm_config(parallel), _model_config())

    assert identity.expert_parallel_size == expected_ep


def test_build_source_identity_carries_the_remaining_vllm_fields():
    parallel = _parallel_config(
        tensor_parallel_size=4, pipeline_parallel_size=2, enable_expert_parallel=True
    )
    identity = build_source_identity(
        _vllm_config(parallel), _model_config(quantization="fp8")
    )

    assert identity.mx_source_type == p2p_pb2.MX_SOURCE_TYPE_WEIGHTS
    assert identity.backend_framework == p2p_pb2.BACKEND_FRAMEWORK_VLLM
    assert identity.model_name == "deepseek-ai/DeepSeek-V2-Lite"
    assert identity.tensor_parallel_size == 4
    assert identity.pipeline_parallel_size == 2
    # Pipeline parallelism is NOT part of the expert-parallel product: the EP
    # group row spans data, prefill-context and tensor parallelism only.
    assert identity.expert_parallel_size == 4
    assert identity.dtype == "bfloat16"
    assert identity.quantization == "fp8"
    assert identity.revision == "abc123"


def test_expert_parallel_config_never_reads_a_nonexistent_attribute():
    """Guard against a regression to getattr(parallel, 'expert_parallel_size').

    A ParallelConfig that happens to carry the attribute must still be ignored,
    because the real vLLM object does not have it and the derived value is the
    only correct source.
    """
    parallel = _parallel_config(tensor_parallel_size=2, enable_expert_parallel=True)
    parallel.expert_parallel_size = 99

    assert _derive_expert_parallel_size(parallel) == 2


@pytest.mark.parametrize("field", [
    "data_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"
])
def test_cold_start_identity_scopes_parallel_topology(monkeypatch, field):
    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    first = build_source_identity(_vllm_config(_parallel_config()), _model_config())
    second = build_source_identity(
        _vllm_config(_parallel_config(**{field: 2})), _model_config()
    )
    assert first.extra_parameters != second.extra_parameters


def test_default_identity_remains_unchanged(monkeypatch):
    monkeypatch.delenv("MX_P2P_COLD_START", raising=False)
    identity = build_source_identity(_vllm_config(_parallel_config()), _model_config())
    assert not identity.extra_parameters


def test_npu_identity_scopes_ascend_runtime_and_soc(monkeypatch):
    from modelexpress.engines.vllm import source_identity
    from modelexpress.metadata.source_id import compute_mx_source_id

    device = SimpleNamespace(type="npu", index=2)
    versions = {"vllm-ascend": "0.28.0", "modelexpress": "0.1", "vllm": "0.28.0"}
    names = {2: "Ascend910_9362"}
    runtime = SimpleNamespace(get_device_name=names.__getitem__, get_cann_version=lambda: "9.0")
    monkeypatch.setattr(torch, "npu", runtime, raising=False)
    monkeypatch.setattr(source_identity, "pkg_version", versions.__getitem__)

    def identity():
        return build_source_identity(_vllm_config(_parallel_config()), _model_config(), target_device=device)

    first = identity()
    assert first.extra_parameters["vllm_ascend_version"] == "0.28.0"
    assert first.extra_parameters["ascend_soc"] == names[2]
    assert first.extra_parameters["cann_version"] == "9.0"
    assert first.extra_parameters["npu_nixl_backend"] == "UCX"
    with monkeypatch.context() as env:
        env.setenv("MX_NIXL_BACKEND", "ASCEND")
        other_plugin = identity()
        assert other_plugin.extra_parameters["npu_nixl_backend"] == "ASCEND"
        assert compute_mx_source_id(other_plugin) != compute_mx_source_id(first)
    with monkeypatch.context() as env:
        env.setenv("MX_NPU_TRANSFER_BACKEND", " HIXL ")
        other = identity()
        assert other.extra_parameters["npu_transfer_backend"] == "hixl"
        assert "npu_nixl_backend" not in other.extra_parameters
        assert compute_mx_source_id(other) != compute_mx_source_id(first)
        env.setenv("MX_NPU_TRANSFER_BACKEND", "unknown")
        with pytest.raises(ValueError, match="MX_NPU_TRANSFER_BACKEND"):
            identity()
    versions["vllm-ascend"] = "0.28.1"
    assert compute_mx_source_id(identity()) != compute_mx_source_id(first)
    versions["vllm-ascend"] = "0.28.0"
    names[2] = "Ascend910B3"
    assert compute_mx_source_id(identity()) != compute_mx_source_id(first)


def test_npu_identity_falls_back_when_vllm_ascend_dist_metadata_missing(monkeypatch):
    import sys
    from importlib.metadata import PackageNotFoundError
    from modelexpress.engines.vllm import source_identity

    device = SimpleNamespace(type="npu", index=0)
    runtime = SimpleNamespace(get_device_name=lambda _idx: "Ascend950DT", get_cann_version=lambda: "9.3")
    monkeypatch.setattr(torch, "npu", runtime, raising=False)

    def fake_pkg_version(name):
        if name == "vllm-ascend":
            raise PackageNotFoundError(name)
        return "0.1"

    monkeypatch.setattr(source_identity, "pkg_version", fake_pkg_version)
    monkeypatch.setitem(sys.modules, "vllm_ascend", SimpleNamespace(__version__="0.30.0.dev"))
    ident = build_source_identity(_vllm_config(_parallel_config()), _model_config(), target_device=device)
    assert ident.extra_parameters["vllm_ascend_version"] == "0.30.0.dev"


def test_identity_separates_vllm_versions(monkeypatch):
    from modelexpress.engines.vllm import source_identity
    from modelexpress.metadata.source_id import compute_mx_source_id

    ids = []
    for version in ("0.28.0", "0.31.0"):
        monkeypatch.setattr(source_identity, "_vllm_version", lambda v=version: v)
        identity = build_source_identity(
            _vllm_config(_parallel_config()), _model_config()
        )
        assert identity.backend_framework_version == version
        ids.append(compute_mx_source_id(identity))
    assert ids[0] != ids[1]
