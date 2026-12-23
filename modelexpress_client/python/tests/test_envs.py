# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the centralized environment-variable registry."""

import pytest

from modelexpress import envs


def test_defaults_when_unset(monkeypatch):
    for name in (
        "MX_NIXL_BACKEND",
        "MX_ARTIFACT_BACKEND",
        "MX_METADATA_PORT",
        "MX_WORKER_GRPC_PORT",
        "MX_POOL_REG",
        "MX_VMM_ARENA",
        "MX_MS_DISTRIBUTED",
        "MX_LOAD_STRATEGY_CHAIN",
        "MX_DISABLE_DRAFT_P2P",
        "MX_ENABLE_SEPARATE_DRAFT_P2P",
        "MX_DRAFT_MODEL_URI",
        "MX_DRAFT_MODEL_REVISION",
        "MX_DRAFT_PORT_OFFSET",
        "MX_PLUGIN_DIR",
        "MX_LOAD_PLUGIN",
        "MX_LOAD_PLUGIN_BEFORE",
        "MX_INSTANT_TENSOR",
        "VLLM_ATTENTION_BACKEND",
        "SGLANG_CACHE_DIR",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "MODEL_EXPRESS_URL",
        "MX_SERVER_ADDRESS",
        "MODEL_EXPRESS_CACHE_DIRECTORY",
        "MODEL_EXPRESS_NO_SHARED_STORAGE",
        "MODEL_EXPRESS_TRANSFER_CHUNK_SIZE",
        "MX_GDS_TIMEOUT",
        "MX_HEARTBEAT_INTERVAL_SECS",
    ):
        monkeypatch.delenv(name, raising=False)

    assert envs.MX_NIXL_BACKEND == "UCX"
    assert envs.MX_ARTIFACT_BACKEND == "nixl"
    assert envs.MX_METADATA_PORT == 5555
    assert envs.MX_WORKER_GRPC_PORT == 6555
    assert envs.MX_DRAFT_PORT_OFFSET == 10000
    assert envs.MX_DRAFT_MODEL_URI is None
    assert envs.MX_DRAFT_MODEL_REVISION == ""
    assert envs.MX_POOL_REG is True
    assert envs.MX_VMM_ARENA is False
    assert envs.MX_MS_DISTRIBUTED is True
    assert envs.MX_LOAD_STRATEGY_CHAIN == "INFERENCE"
    assert envs.MX_DISABLE_DRAFT_P2P is False
    assert envs.MX_ENABLE_SEPARATE_DRAFT_P2P is False
    assert envs.MX_PLUGIN_DIR == "/opt/modelexpress/plugins"
    assert envs.MX_LOAD_PLUGIN is None
    assert envs.MX_LOAD_PLUGIN_BEFORE == "server-cache"
    assert envs.MX_INSTANT_TENSOR is True
    assert envs.VLLM_ATTENTION_BACKEND == "auto"
    assert envs.SGLANG_CACHE_DIR is None
    assert envs.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR is None
    assert envs.MODEL_EXPRESS_URL is None
    assert envs.MX_SERVER_ADDRESS is None
    assert envs.MODEL_EXPRESS_CACHE_DIRECTORY is None
    assert envs.MODEL_EXPRESS_NO_SHARED_STORAGE is False
    assert envs.MODEL_EXPRESS_TRANSFER_CHUNK_SIZE is None
    assert envs.MX_GDS_TIMEOUT == pytest.approx(120.0)
    assert envs.MX_HEARTBEAT_INTERVAL_SECS == 30


@pytest.mark.parametrize(
    ("value", "expected"),
    [("nixl", "nixl"), (" NIXL ", "nixl"), (" MOONCAKE ", "mooncake")],
)
def test_artifact_backend_normalization(monkeypatch, value, expected):
    monkeypatch.setenv("MX_ARTIFACT_BACKEND", value)
    assert envs.MX_ARTIFACT_BACKEND == expected


def test_int_and_float_parsing(monkeypatch):
    monkeypatch.setenv("MX_DRAFT_PORT_OFFSET", "2000")
    assert envs.MX_DRAFT_PORT_OFFSET == 2000
    monkeypatch.setenv("MX_METADATA_PORT", "1234")
    monkeypatch.setenv("MX_GDS_TIMEOUT", "1.5")
    monkeypatch.setenv("MX_SOURCE_QUERY_TIMEOUT", "42")
    assert envs.MX_METADATA_PORT == 1234
    assert envs.MX_GDS_TIMEOUT == pytest.approx(1.5)
    assert envs.MX_SOURCE_QUERY_TIMEOUT == 42


@pytest.mark.parametrize(
    ("pool_reg", "vmm_arena", "expected"),
    [(None, "1", False), ("1", "1", True), ("0", None, False)],
)
def test_pool_reg_default_yields_to_vmm_arena(
    monkeypatch, pool_reg, vmm_arena, expected
):
    for name, value in (("MX_POOL_REG", pool_reg), ("MX_VMM_ARENA", vmm_arena)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert envs.MX_POOL_REG is expected

def test_invalid_int_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("MX_METADATA_PORT", "not-a-number")
    assert envs.MX_METADATA_PORT == 5555


def test_bool_parsing(monkeypatch, caplog):
    monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "1")
    assert envs.MX_DISABLE_DRAFT_P2P is True
    monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "0")
    assert envs.MX_DISABLE_DRAFT_P2P is False
    monkeypatch.setenv("MX_ENABLE_SEPARATE_DRAFT_P2P", "1")
    assert envs.MX_ENABLE_SEPARATE_DRAFT_P2P is True
    monkeypatch.setenv("MX_ENABLE_SEPARATE_DRAFT_P2P", "0")
    assert envs.MX_ENABLE_SEPARATE_DRAFT_P2P is False
    monkeypatch.setenv("MX_POOL_REG", "1")
    assert envs.MX_POOL_REG is True
    monkeypatch.setenv("MX_POOL_REG", "0")
    assert envs.MX_POOL_REG is False

    monkeypatch.setenv("MX_MS_DISTRIBUTED", "true")
    assert envs.MX_MS_DISTRIBUTED is True
    monkeypatch.setenv("MX_MS_DISTRIBUTED", "no")
    assert envs.MX_MS_DISTRIBUTED is False

    monkeypatch.setenv("MX_INSTANT_TENSOR", "0")
    assert envs.MX_INSTANT_TENSOR is False
    monkeypatch.setenv("MX_INSTANT_TENSOR", "true")
    assert envs.MX_INSTANT_TENSOR is True

    monkeypatch.setenv("MX_VMM_ARENA", "1")
    assert envs.MX_VMM_ARENA is True

    for truthy in ("1", "TRUE", "yes", "On"):
        monkeypatch.setenv("MODEL_EXPRESS_NO_SHARED_STORAGE", truthy)
        assert envs.MODEL_EXPRESS_NO_SHARED_STORAGE is True
    for falsy in ("0", "FALSE", "no", "Off"):
        monkeypatch.setenv("MODEL_EXPRESS_NO_SHARED_STORAGE", falsy)
        assert envs.MODEL_EXPRESS_NO_SHARED_STORAGE is False
    monkeypatch.setenv("MODEL_EXPRESS_NO_SHARED_STORAGE", "maybe")
    assert envs.MODEL_EXPRESS_NO_SHARED_STORAGE is False

    for truthy in ("1", "TRUE", "yes", "On"):
        monkeypatch.setenv("MX_ARTIFACT_TRANSFER", truthy)
        assert envs.MX_ARTIFACT_TRANSFER is True
    monkeypatch.setenv("MX_ARTIFACT_TRANSFER", "maybe")
    assert envs.MX_ARTIFACT_TRANSFER is False

def test_load_strategy_chain_is_normalized(monkeypatch):
    monkeypatch.setenv("MX_LOAD_STRATEGY_CHAIN", " rl ")
    assert envs.MX_LOAD_STRATEGY_CHAIN == "RL"


def test_normalization(monkeypatch):
    monkeypatch.setenv("MX_NIXL_BACKEND", "  libfabric ")
    assert envs.MX_NIXL_BACKEND == "LIBFABRIC"
    monkeypatch.setenv("MX_METADATA_BACKEND", "  Redis  ")
    assert envs.MX_METADATA_BACKEND == "redis"
    monkeypatch.setenv("MODEL_EXPRESS_LOG_LEVEL", "debug")
    assert envs.MODEL_EXPRESS_LOG_LEVEL == "DEBUG"


def test_raw_optional_passthrough(monkeypatch, tmp_path):
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://bucket/draft")
    monkeypatch.setenv("MX_DRAFT_MODEL_REVISION", "draft-sha")
    assert envs.MX_DRAFT_MODEL_URI == "s3://bucket/draft"
    assert envs.MX_DRAFT_MODEL_REVISION == "draft-sha"
    monkeypatch.delenv("MX_MODEL_URI", raising=False)
    assert envs.MX_MODEL_URI is None
    monkeypatch.setenv("MX_MODEL_URI", "s3://bucket/model")
    assert envs.MX_MODEL_URI == "s3://bucket/model"
    # Raw string; artifact_manifest owns the parse/validation.
    monkeypatch.setenv("MX_ARTIFACT_TRANSFER_CHUNK_SIZE", "12345")
    assert envs.MX_ARTIFACT_TRANSFER_CHUNK_SIZE == "12345"
    autotune_root = tmp_path / "flashinfer-autotune"
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(autotune_root))
    assert envs.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR == str(autotune_root)
    sglang_cache_root = tmp_path / "sglang-cache"
    monkeypatch.setenv("SGLANG_CACHE_DIR", str(sglang_cache_root))
    assert envs.SGLANG_CACHE_DIR == str(sglang_cache_root)


def test_is_set(monkeypatch):
    monkeypatch.delenv("MX_WORKER_HOST", raising=False)
    assert envs.is_set("MX_WORKER_HOST") is False
    monkeypatch.setenv("MX_WORKER_HOST", "")
    assert envs.is_set("MX_WORKER_HOST") is True


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError):
        _ = envs.NOT_A_REAL_ENV_VAR


def test_dir_lists_registered_names():
    names = dir(envs)
    assert "MX_NIXL_BACKEND" in names
    assert "VLLM_ATTENTION_BACKEND" in names
    assert names == sorted(names)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid", "1500", "1501"])
def test_cold_start_wait_invalid_uses_default(monkeypatch, value):
    monkeypatch.setenv("MX_P2P_COLD_START_WAIT_TIMEOUT_SECS", value)
    assert envs.MX_P2P_COLD_START_WAIT_TIMEOUT_SECS == 600


def test_cold_start_wait_default_and_override(monkeypatch):
    monkeypatch.delenv("MX_P2P_COLD_START_WAIT_TIMEOUT_SECS", raising=False)
    assert envs.MX_P2P_COLD_START_WAIT_TIMEOUT_SECS == 600
    monkeypatch.setenv("MX_P2P_COLD_START_WAIT_TIMEOUT_SECS", "12.5")
    assert envs.MX_P2P_COLD_START_WAIT_TIMEOUT_SECS == 12.5
    monkeypatch.setenv("MX_P2P_COLD_START_WAIT_TIMEOUT_SECS", "1499.9")
    assert envs.MX_P2P_COLD_START_WAIT_TIMEOUT_SECS == 1499.9


@pytest.mark.parametrize(
    "raw, expected", [(None, "auto"), ("", "auto"), (" SafeTensors ", "safetensors")]
)
def test_cold_start_format(monkeypatch, raw, expected):
    """MX_COLD_START_FORMAT defaults to auto and is trimmed and lower-cased."""
    if raw is None:
        monkeypatch.delenv("MX_COLD_START_FORMAT", raising=False)
    else:
        monkeypatch.setenv("MX_COLD_START_FORMAT", raw)
    assert envs.MX_COLD_START_FORMAT == expected


def test_gds_defaults_when_unset(monkeypatch):
    for name in ("MX_GDS_MAX_CHUNK_KB", "MX_GDS_THREADS", "MX_GDS_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    assert envs.MX_GDS_MAX_CHUNK_KB == 131072
    assert envs.MX_GDS_THREADS == 8
    assert envs.MX_GDS_TIMEOUT == pytest.approx(120.0)


def test_gds_valid_overrides(monkeypatch):
    monkeypatch.setenv("MX_GDS_MAX_CHUNK_KB", "4096")
    monkeypatch.setenv("MX_GDS_THREADS", "16")
    monkeypatch.setenv("MX_GDS_TIMEOUT", "30")
    assert envs.MX_GDS_MAX_CHUNK_KB == 4096
    assert envs.MX_GDS_THREADS == 16
    assert envs.MX_GDS_TIMEOUT == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("name", "default"), [("MX_GDS_MAX_CHUNK_KB", 131072), ("MX_GDS_THREADS", 8)]
)
@pytest.mark.parametrize("value", ["0", "-4", "128k", "1.5", ""])
def test_gds_int_settings_reject_non_positive_or_malformed(
    monkeypatch, name, default, value
):
    monkeypatch.setenv(name, value)
    assert getattr(envs, name) == default


@pytest.mark.parametrize("value", ["0", "-5", "inf", "nan", "soon"])
def test_gds_timeout_rejects_non_positive_or_non_finite(monkeypatch, value):
    monkeypatch.setenv("MX_GDS_TIMEOUT", value)
    assert envs.MX_GDS_TIMEOUT == pytest.approx(120.0)
