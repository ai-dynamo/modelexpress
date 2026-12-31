# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ModelExpress RL-specific environment variables."""

import os

import pytest

from modelexpress_rl import envs


def test_defaults_when_unset(monkeypatch):
    for name in envs.environment_variables:
        monkeypatch.delenv(name, raising=False)

    assert envs.MX_MAX_REPLAY_CHAIN_LENGTH == 64
    assert envs.MX_REFIT_METADATA_PORT == 7555
    assert envs.MX_TRAINER_STAGING_MODE == "IN_PLACE"
    assert envs.MX_WEIGHT_PAYLOAD_FORMAT == "FULL_TENSOR"
    assert envs.MX_REFIT_CHECKSUM_FORMAT == "adler32"
    assert envs.MX_REFIT_DESIRED_VERSION_UID is None
    assert envs.MX_REFIT_CHECKPOINT_DIR is None
    assert envs.MX_REFIT_DELTA_BUCKET_BYTES == 512 * 1024**2
    assert envs.MX_REFIT_DELTA_WORKERS == min(32, os.cpu_count() or 8)
    assert envs.MX_REFIT_DOWNLOAD_WORKERS == 16
    assert envs.MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES == 4 * 1024**3
    assert envs.MX_REDIS_URL == "redis://localhost:6379"
    assert envs.MX_GENERATOR_SOURCE_ORDER is None
    assert envs.MX_REFIT_STAGE_RECORD is True
    assert envs.MX_REFIT_VLLM_ENABLE_LOAD_PLAN is True
    assert envs.MX_REFIT_DEBUG_VALIDATE_PLAN is False
    assert envs.MX_REFIT_PACK_MODULES is True
    assert envs.MX_REFIT_PREFETCH_REPLICA_METADATA is False
    assert envs.MX_REFIT_DEBUG_VALIDATE_REPLICAS is False
    assert envs.MX_RESHARD_MAX_SEGMENTS_PER_COPY == 64
    assert envs.MX_RESHARD_MIN_GBPS == 0.0
    assert envs.MX_RESHARD_PUBLISH_DIGEST is False
    assert envs.MX_S3_MULTIPART_THRESHOLD_BYTES == 100 * 1024**2
    assert envs.MX_S3_UPLOAD_PART_BYTES == 16 * 1024**2
    assert envs.MX_S3_DOWNLOAD_BACKEND == "transfer_manager"
    assert envs.MX_S3_UPLOAD_WORKERS == 8
    assert envs.MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES == 100 * 1024**2
    assert envs.MX_S3_DOWNLOAD_RANGE_BYTES == 8 * 1024**2
    assert envs.MX_S3_DOWNLOAD_IO_CHUNK_BYTES == 1024**2
    assert envs.MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS == 16
    assert envs.MX_S3_DOWNLOAD_WORKERS == 16
    assert envs.MX_S3_MAX_POOL_CONNECTIONS == 32
    assert envs.MX_S3_MAX_ATTEMPTS == 5
    assert envs.MX_S3_TCP_KEEPALIVE is True
    assert envs.MX_REFIT_DELTA_SURGICAL is False
    assert envs.MX_REFIT_STREAM_WINDOW_LAYERS == 2


def test_values_are_normalized_and_read_live(monkeypatch):
    monkeypatch.setenv("MX_MAX_REPLAY_CHAIN_LENGTH", "128")
    monkeypatch.setenv("MX_REFIT_METADATA_PORT", "8000")
    monkeypatch.setenv("MX_TRAINER_STAGING_MODE", " copy_to_device ")
    monkeypatch.setenv("MX_WEIGHT_PAYLOAD_FORMAT", " xor_delta ")
    monkeypatch.setenv("MX_REFIT_CHECKSUM_FORMAT", " ADLER32 ")
    monkeypatch.setenv("MX_REFIT_DESIRED_VERSION_UID", "version-7")
    monkeypatch.setenv("MX_REFIT_CHECKPOINT_DIR", " /checkpoints ")
    monkeypatch.setenv("MX_REFIT_DELTA_BUCKET_BYTES", "1024")
    monkeypatch.setenv("MX_REFIT_DELTA_WORKERS", "3")
    monkeypatch.setenv("MX_REFIT_DOWNLOAD_WORKERS", "9")
    monkeypatch.setenv("MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES", "8192")
    monkeypatch.setenv("MX_S3_MULTIPART_THRESHOLD_BYTES", "2048")
    monkeypatch.setenv("MX_S3_UPLOAD_PART_BYTES", str(5 * 1024**2))
    monkeypatch.setenv("MX_S3_UPLOAD_WORKERS", "4")
    monkeypatch.setenv("MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES", "4096")
    monkeypatch.setenv("MX_S3_DOWNLOAD_RANGE_BYTES", "1024")
    monkeypatch.setenv("MX_S3_DOWNLOAD_IO_CHUNK_BYTES", "512")
    monkeypatch.setenv("MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS", "6")
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "5")
    monkeypatch.setenv("MX_S3_MAX_POOL_CONNECTIONS", "6")
    monkeypatch.setenv("MX_S3_MAX_ATTEMPTS", "7")
    monkeypatch.setenv("MX_S3_TCP_KEEPALIVE", "off")

    assert envs.MX_MAX_REPLAY_CHAIN_LENGTH == 128
    assert envs.MX_REFIT_METADATA_PORT == 8000
    assert envs.MX_TRAINER_STAGING_MODE == "COPY_TO_DEVICE"
    assert envs.MX_WEIGHT_PAYLOAD_FORMAT == "XOR_DELTA"
    assert envs.MX_REFIT_CHECKSUM_FORMAT == "adler32"
    assert envs.MX_REFIT_DESIRED_VERSION_UID == "version-7"
    assert envs.MX_REFIT_CHECKPOINT_DIR == "/checkpoints"
    assert envs.MX_REFIT_DELTA_BUCKET_BYTES == 1024
    assert envs.MX_REFIT_DELTA_WORKERS == 3
    assert envs.MX_REFIT_DOWNLOAD_WORKERS == 9
    assert envs.MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES == 8192
    assert envs.MX_S3_MULTIPART_THRESHOLD_BYTES == 2048
    assert envs.MX_S3_UPLOAD_PART_BYTES == 5 * 1024**2
    assert envs.MX_S3_UPLOAD_WORKERS == 4
    assert envs.MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES == 4096
    assert envs.MX_S3_DOWNLOAD_RANGE_BYTES == 1024
    assert envs.MX_S3_DOWNLOAD_IO_CHUNK_BYTES == 512
    assert envs.MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS == 6
    assert envs.MX_S3_DOWNLOAD_WORKERS == 9
    assert envs.MX_S3_MAX_POOL_CONNECTIONS == 6
    assert envs.MX_S3_MAX_ATTEMPTS == 7
    assert envs.MX_S3_TCP_KEEPALIVE is False


@pytest.mark.parametrize(
    "name",
    [
        "MX_REFIT_DELTA_BUCKET_BYTES",
        "MX_REFIT_DELTA_WORKERS",
        "MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES",
        "MX_S3_MULTIPART_THRESHOLD_BYTES",
        "MX_S3_UPLOAD_PART_BYTES",
        "MX_S3_UPLOAD_WORKERS",
        "MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES",
        "MX_S3_DOWNLOAD_RANGE_BYTES",
        "MX_S3_DOWNLOAD_IO_CHUNK_BYTES",
        "MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS",
        "MX_S3_DOWNLOAD_WORKERS",
        "MX_S3_MAX_POOL_CONNECTIONS",
        "MX_S3_MAX_ATTEMPTS",
    ],
)
def test_positive_integer_settings_reject_zero(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        getattr(envs, name)


@pytest.mark.parametrize(
    ("neutral", "legacy", "expected"),
    [(None, "3", 3), ("5", "3", 5), ("4", "invalid", 4)],
)
def test_refit_download_workers_precedence(monkeypatch, neutral, legacy, expected):
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", legacy)
    monkeypatch.delenv("MX_REFIT_DOWNLOAD_WORKERS", raising=False)
    if neutral is not None:
        monkeypatch.setenv("MX_REFIT_DOWNLOAD_WORKERS", neutral)
    assert envs.MX_REFIT_DOWNLOAD_WORKERS == expected
    assert envs.MX_S3_DOWNLOAD_WORKERS == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "must be an integer"),
        (" ", "must be an integer"),
        ("invalid", "must be an integer"),
        ("0", "must be positive"),
        ("-1", "must be positive"),
    ],
)
def test_invalid_refit_download_workers_names_setting_without_fallback(
    monkeypatch, value, message
):
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", "3")
    monkeypatch.setenv("MX_REFIT_DOWNLOAD_WORKERS", value)
    for name in ("MX_REFIT_DOWNLOAD_WORKERS", "MX_S3_DOWNLOAD_WORKERS"):
        with pytest.raises(ValueError, match=f"MX_REFIT_DOWNLOAD_WORKERS {message}"):
            getattr(envs, name)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0", "MX_S3_DOWNLOAD_WORKERS must be positive"),
        ("-1", "MX_S3_DOWNLOAD_WORKERS must be positive"),
        ("invalid", "invalid literal"),
    ],
)
def test_refit_download_workers_propagates_invalid_legacy_setting(
    monkeypatch, value, message
):
    monkeypatch.delenv("MX_REFIT_DOWNLOAD_WORKERS", raising=False)
    monkeypatch.setenv("MX_S3_DOWNLOAD_WORKERS", value)
    with pytest.raises(ValueError, match=message):
        _ = envs.MX_REFIT_DOWNLOAD_WORKERS


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError):
        _ = envs.NOT_A_REAL_ENV_VAR


@pytest.mark.parametrize(
    "neutral,legacy,expected",
    [(None, None, 8), (None, "3", 3), ("5", "invalid", 5)],
)
def test_refit_upload_workers_precedence(monkeypatch, neutral, legacy, expected):
    for name, value in (
        ("MX_REFIT_UPLOAD_WORKERS", neutral), ("MX_S3_UPLOAD_WORKERS", legacy),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert envs.MX_REFIT_UPLOAD_WORKERS == expected


@pytest.mark.parametrize("value", ["", "0", "invalid"])
def test_invalid_refit_upload_workers_does_not_fall_back(monkeypatch, value):
    monkeypatch.setenv("MX_REFIT_UPLOAD_WORKERS", value)
    monkeypatch.setenv("MX_S3_UPLOAD_WORKERS", "3")
    with pytest.raises(ValueError, match="MX_REFIT_UPLOAD_WORKERS"):
        _ = envs.MX_REFIT_UPLOAD_WORKERS


def test_blank_desired_version_is_unset(monkeypatch):
    monkeypatch.setenv("MX_REFIT_DESIRED_VERSION_UID", "  ")
    assert envs.MX_REFIT_DESIRED_VERSION_UID is None


def test_refit_metadata_port_must_be_positive(monkeypatch):
    monkeypatch.setenv("MX_REFIT_METADATA_PORT", "0")

    with pytest.raises(ValueError, match="MX_REFIT_METADATA_PORT must be positive"):
        _ = envs.MX_REFIT_METADATA_PORT


def test_dir_lists_registered_names():
    assert set(envs.environment_variables).issubset(dir(envs))


@pytest.mark.parametrize("value", [0, -1])
def test_require_positive_int_rejects_non_positive_values(value):
    with pytest.raises(ValueError, match="count must be positive"):
        envs.require_positive_int(value, "count")


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_require_positive_float_rejects_non_positive_or_non_finite_values(value):
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        envs.require_positive_float(value, "timeout")


def test_s3_tcp_keepalive_rejects_invalid_boolean(monkeypatch):
    monkeypatch.setenv("MX_S3_TCP_KEEPALIVE", "sometimes")
    with pytest.raises(ValueError, match="MX_S3_TCP_KEEPALIVE must be a boolean"):
        _ = envs.MX_S3_TCP_KEEPALIVE


@pytest.mark.parametrize("value", ["0", "-1", "not-an-integer"])
def test_max_replay_chain_length_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("MX_MAX_REPLAY_CHAIN_LENGTH", value)
    with pytest.raises(ValueError, match="MX_MAX_REPLAY_CHAIN_LENGTH"):
        _ = envs.MX_MAX_REPLAY_CHAIN_LENGTH


def test_streaming_diagnostics_default_off_and_packing_on(monkeypatch) -> None:
    from modelexpress_rl import envs as refit_envs

    for name in (
        "MX_REFIT_DEBUG_VALIDATE_PLAN",
        "MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT",
        "MX_REFIT_PACK_MODULES",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.MX_REFIT_DEBUG_VALIDATE_PLAN is False
    assert envs.MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT is False
    assert refit_envs.MX_REFIT_PACK_MODULES is True


def test_refit_replica_settings_default_and_normalization(monkeypatch) -> None:
    from modelexpress_rl import envs as refit_envs

    names = (
        "MX_REFIT_PREFETCH_REPLICA_METADATA",
        "MX_REFIT_DEBUG_VALIDATE_REPLICAS",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)

    assert refit_envs.MX_REFIT_PREFETCH_REPLICA_METADATA is False
    assert refit_envs.MX_REFIT_DEBUG_VALIDATE_REPLICAS is False

    monkeypatch.setenv("MX_REFIT_PREFETCH_REPLICA_METADATA", "yes")
    monkeypatch.setenv("MX_REFIT_DEBUG_VALIDATE_REPLICAS", "on")

    assert refit_envs.MX_REFIT_PREFETCH_REPLICA_METADATA is True
    assert refit_envs.MX_REFIT_DEBUG_VALIDATE_REPLICAS is True


def test_delta_surgical_parses_boolean(monkeypatch):
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "true")
    assert envs.MX_REFIT_DELTA_SURGICAL is True
    monkeypatch.setenv("MX_REFIT_DELTA_SURGICAL", "maybe")
    with pytest.raises(ValueError, match="MX_REFIT_DELTA_SURGICAL"):
        envs.MX_REFIT_DELTA_SURGICAL


@pytest.mark.parametrize(
    "name",
    [
        "MX_REFIT_DEBUG_VALIDATE_PLAN",
        "MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT",
        "MX_REFIT_VLLM_ENABLE_LOAD_PLAN",
    ],
)
def test_debug_flags_use_rl_boolean_parser(monkeypatch, name):
    monkeypatch.setenv(name, "true")
    assert getattr(envs, name) is True
    monkeypatch.setenv(name, "false")
    assert getattr(envs, name) is False
    monkeypatch.setenv(name, "invalid")
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


def test_stream_window_layers_accepts_zero_and_rejects_negative(monkeypatch):
    monkeypatch.setenv("MX_REFIT_STREAM_WINDOW_LAYERS", "0")
    assert envs.MX_REFIT_STREAM_WINDOW_LAYERS == 0
    monkeypatch.setenv("MX_REFIT_STREAM_WINDOW_LAYERS", "-1")
    with pytest.raises(ValueError, match="MX_REFIT_STREAM_WINDOW_LAYERS must be"):
        envs.MX_REFIT_STREAM_WINDOW_LAYERS


def test_moved_reshard_settings_keep_model_express_boolean_parsing(monkeypatch, caplog):
    for name, falsy, truthy, default in (
        ("MX_REFIT_STAGE_RECORD", "no", "true", True),
        ("MX_REFIT_PACK_MODULES", "0", "yes", True),
        ("MX_RESHARD_PUBLISH_DIGEST", "off", "on", False),
    ):
        monkeypatch.setenv(name, falsy)
        assert getattr(envs, name) is False
        monkeypatch.setenv(name, truthy)
        assert getattr(envs, name) is True
        monkeypatch.setenv(name, "invalid")
        with caplog.at_level("WARNING", logger="modelexpress_rl.envs"):
            assert getattr(envs, name) is default
        assert f"Invalid {name}=" in caplog.text


def test_generator_source_order_and_redis_url_keep_raw_defaults(monkeypatch):
    monkeypatch.setenv("MX_GENERATOR_SOURCE_ORDER", "TRAINER,GENERATOR")
    monkeypatch.setenv("MX_REDIS_URL", "redis://redis:6379")
    assert envs.MX_GENERATOR_SOURCE_ORDER == "TRAINER,GENERATOR"
    assert envs.MX_REDIS_URL == "redis://redis:6379"


@pytest.mark.parametrize(
    "value", ["preallocated", " PREALLOCATED ", "transfer_manager"]
)
def test_s3_download_backend_selection(monkeypatch, value):
    monkeypatch.setenv("MX_S3_DOWNLOAD_BACKEND", value)
    assert envs.MX_S3_DOWNLOAD_BACKEND == value.strip().lower()


@pytest.mark.parametrize("value", ["", "auto", "true", "ranged"])
def test_s3_download_backend_rejects_unknown_values(monkeypatch, value):
    monkeypatch.setenv("MX_S3_DOWNLOAD_BACKEND", value)
    with pytest.raises(ValueError, match="MX_S3_DOWNLOAD_BACKEND"):
        _ = envs.MX_S3_DOWNLOAD_BACKEND
