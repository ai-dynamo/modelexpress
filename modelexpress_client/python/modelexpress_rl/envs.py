# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RL-specific deployment policy.

Model identity, server connectivity, worker endpoints, and heartbeat timing
use the shared :mod:`modelexpress.envs` configuration. Rank-local identity and
endpoints are derived from the initialized engine.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from modelexpress.envs import _env_bool, _env_float

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    MX_REFIT_STAGE_RECORD: bool
    MX_REFIT_VLLM_ENABLE_LOAD_PLAN: bool
    MX_REFIT_PACK_MODULES: bool
    MX_REFIT_PREFETCH_REPLICA_METADATA: bool
    MX_REFIT_DEBUG_VALIDATE_REPLICAS: bool
    MX_RESHARD_MAX_SEGMENTS_PER_COPY: int
    MX_RESHARD_MIN_GBPS: float
    MX_RESHARD_PUBLISH_DIGEST: bool
    MX_REDIS_URL: str
    MX_GENERATOR_SOURCE_ORDER: str | None
    AZURE_STORAGE_ACCOUNT_NAME: str | None
    AZURE_STORAGE_ACCOUNT_URL: str | None
    AZURE_STORAGE_CONNECTION_STRING: str | None
    MX_AZURE_DOWNLOAD_CONCURRENCY: int
    MX_AZURE_DOWNLOAD_RANGE_BYTES: int
    MX_AZURE_DOWNLOAD_RANGE_THRESHOLD_BYTES: int
    MX_AZURE_MAX_POOL_CONNECTIONS: int
    MX_AZURE_MAX_ATTEMPTS: int
    MX_AZURE_CONNECTION_TIMEOUT_SECONDS: int
    MX_AZURE_READ_TIMEOUT_SECONDS: int
    MX_REFIT_CHECKSUM_FORMAT: str
    MX_REFIT_DESIRED_VERSION_UID: str | None
    MX_REFIT_CHECKPOINT_MAX_SIZE_GB: int
    MX_REFIT_CHECKPOINT_DIR: str | None
    MX_REFIT_DELTA_BUCKET_BYTES: int
    MX_REFIT_CHECKPOINT_LOAD_PLAN: bool
    MX_REFIT_DELTA_SURGICAL: bool
    MX_REFIT_DEBUG_VALIDATE_PLAN: bool
    MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT: bool
    MX_REFIT_DELTA_WORKERS: int
    MX_REFIT_DOWNLOAD_WORKERS: int
    MX_REFIT_UPLOAD_WORKERS: int
    MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES: int
    MX_REFIT_METADATA_PORT: int
    MX_MAX_REPLAY_CHAIN_LENGTH: int
    MX_REFIT_PREFETCH_S3_WATCH: bool
    MX_REFIT_PREFETCH_WORKERS: int
    MX_REFIT_PREFER_PREPARED: bool
    MX_REFIT_INPLACE: bool
    MX_REFIT_PREFETCH: bool
    MX_REFIT_FULL_STREAMING: bool
    MX_REFIT_STREAM_WINDOW_LAYERS: int
    MX_REFIT_STAGE_PROCESS: bool
    MX_REFIT_STAGE_PROCESS_TIMEOUT_SECONDS: float
    MX_REFIT_STAGE_PROCESS_START_TIMEOUT_SECONDS: float
    MX_REFIT_STAGE_PROCESS_CLOSE_GRACE_SECONDS: float
    MX_REFIT_TIMING: bool
    MX_S3_DOWNLOAD_BACKEND: str
    MX_S3_DOWNLOAD_RANGE_BYTES: int
    MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES: int
    MX_S3_DOWNLOAD_IO_CHUNK_BYTES: int
    MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS: int
    MX_S3_DOWNLOAD_WORKERS: int
    MX_S3_MAX_ATTEMPTS: int
    MX_S3_MAX_POOL_CONNECTIONS: int
    MX_S3_MULTIPART_THRESHOLD_BYTES: int
    MX_S3_TCP_KEEPALIVE: bool
    MX_S3_UPLOAD_PART_BYTES: int
    MX_S3_UPLOAD_WORKERS: int
    MX_TRAINER_STAGING_MODE: str
    MX_WEIGHT_PAYLOAD_FORMAT: str
    LOCAL_RANK: int | None
    RANK: str | None


environment_variables: dict[str, Callable[[], Any]] = {
    "MX_REFIT_VLLM_ENABLE_LOAD_PLAN": lambda: parse_bool(
        os.environ.get("MX_REFIT_VLLM_ENABLE_LOAD_PLAN", "1"),
        "MX_REFIT_VLLM_ENABLE_LOAD_PLAN",
    ),
    # One JSON stage record per refit. On by default: the timings are already
    # computed, and at INFO they were never captured by a benchmark run.
    "MX_REFIT_STAGE_RECORD": lambda: _env_bool("MX_REFIT_STAGE_RECORD", True),
    "MX_REFIT_PREFETCH_REPLICA_METADATA": lambda: _env_bool(
        "MX_REFIT_PREFETCH_REPLICA_METADATA", False
    ),
    "MX_REFIT_DEBUG_VALIDATE_REPLICAS": lambda: _env_bool(
        "MX_REFIT_DEBUG_VALIDATE_REPLICAS", False
    ),
    "MX_RESHARD_MAX_SEGMENTS_PER_COPY": lambda: int(
        os.environ.get("MX_RESHARD_MAX_SEGMENTS_PER_COPY", "64")
    ),
    # Coalesce consecutive owning-module batches up to the staging budget.
    "MX_REFIT_PACK_MODULES": lambda: _env_bool("MX_REFIT_PACK_MODULES", True),
    # Per-rank floor in Gbps below which a refit is reported as degraded. Zero
    # disables it, and is the default for the same reason as the ceiling.
    #
    # The ceiling catches transfers that did not happen. Nothing caught a transfer
    # that happened 20x too slowly: four concurrent receivers collapsed from
    # ~26 GB/s to ~1.5 GB/s with no error, no warning, byte counts exact,
    # descriptor counts exact, coverage 100% and fallback 0. Every signal we had
    # said the refit was healthy. A rate is only interpretable against a bound,
    # and we only ever had the upper one.
    "MX_RESHARD_MIN_GBPS": lambda: _env_float("MX_RESHARD_MIN_GBPS", 0.0),
    # Have publishers digest each shard they advertise, so a receiver-side check has
    # something to compare against. Off by default: it costs a reduction over every
    # published tensor, which is a large relative cost against a ~1.5 s wire, so it
    # belongs in a qualification run rather than a throughput measurement. See
    # modelexpress_rl.refit.reshard.verify.
    "MX_RESHARD_PUBLISH_DIGEST": lambda: _env_bool("MX_RESHARD_PUBLISH_DIGEST", False),
    # ── Trainer pull (live weight sync from a running trainer) ─────────────
    "MX_REDIS_URL": lambda: os.environ.get("MX_REDIS_URL", "redis://localhost:6379"),
    # ── Generator weight sync ──────────────────────────────────────────────
    "MX_GENERATOR_SOURCE_ORDER": lambda: os.environ.get("MX_GENERATOR_SOURCE_ORDER"),
    "AZURE_STORAGE_ACCOUNT_NAME": lambda: (
        os.environ.get("AZURE_STORAGE_ACCOUNT_NAME", "").strip() or None
    ),
    "AZURE_STORAGE_ACCOUNT_URL": lambda: (
        os.environ.get("AZURE_STORAGE_ACCOUNT_URL", "").strip() or None
    ),
    "AZURE_STORAGE_CONNECTION_STRING": lambda: (
        os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip() or None
    ),
    "MX_AZURE_DOWNLOAD_CONCURRENCY": lambda: positive_int_env(
        "MX_AZURE_DOWNLOAD_CONCURRENCY", 1
    ),
    "MX_AZURE_DOWNLOAD_RANGE_BYTES": lambda: positive_int_env(
        "MX_AZURE_DOWNLOAD_RANGE_BYTES", 4 * 1024**2
    ),
    "MX_AZURE_DOWNLOAD_RANGE_THRESHOLD_BYTES": lambda: positive_int_env(
        "MX_AZURE_DOWNLOAD_RANGE_THRESHOLD_BYTES", 32 * 1024**2
    ),
    "MX_AZURE_MAX_POOL_CONNECTIONS": lambda: positive_int_env(
        "MX_AZURE_MAX_POOL_CONNECTIONS", 32
    ),
    "MX_AZURE_MAX_ATTEMPTS": lambda: positive_int_env("MX_AZURE_MAX_ATTEMPTS", 4),
    "MX_AZURE_CONNECTION_TIMEOUT_SECONDS": lambda: positive_int_env(
        "MX_AZURE_CONNECTION_TIMEOUT_SECONDS", 20
    ),
    "MX_AZURE_READ_TIMEOUT_SECONDS": lambda: positive_int_env(
        "MX_AZURE_READ_TIMEOUT_SECONDS", 60
    ),
    "LOCAL_RANK": lambda: (
        int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else None
    ),
    "MX_MAX_REPLAY_CHAIN_LENGTH": lambda: positive_int_env(
        "MX_MAX_REPLAY_CHAIN_LENGTH", 64
    ),
    "MX_REFIT_DEBUG_VALIDATE_PLAN": lambda: parse_bool(
        os.environ.get("MX_REFIT_DEBUG_VALIDATE_PLAN", "false"),
        "MX_REFIT_DEBUG_VALIDATE_PLAN",
    ),
    "MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT": lambda: parse_bool(
        os.environ.get("MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT", "false"),
        "MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT",
    ),
    "MX_REFIT_METADATA_PORT": lambda: require_positive_int(
        int(os.environ.get("MX_REFIT_METADATA_PORT", "7555")),
        "MX_REFIT_METADATA_PORT",
    ),
    "MX_TRAINER_STAGING_MODE": lambda: (
        os.environ.get("MX_TRAINER_STAGING_MODE", "IN_PLACE").strip().upper()
    ),
    "MX_WEIGHT_PAYLOAD_FORMAT": lambda: (
        os.environ.get("MX_WEIGHT_PAYLOAD_FORMAT", "FULL_TENSOR").strip().upper()
    ),
    "MX_REFIT_CHECKSUM_FORMAT": lambda: (
        os.environ.get("MX_REFIT_CHECKSUM_FORMAT", "adler32").strip().lower()
    ),
    "MX_REFIT_DESIRED_VERSION_UID": lambda: (
        os.environ.get("MX_REFIT_DESIRED_VERSION_UID", "").strip() or None
    ),
    "MX_REFIT_CHECKPOINT_MAX_SIZE_GB": lambda: positive_int_env(
        "MX_REFIT_CHECKPOINT_MAX_SIZE_GB", 2000
    ),
    "MX_REFIT_CHECKPOINT_DIR": lambda: (
        os.environ.get("MX_REFIT_CHECKPOINT_DIR", "").strip() or None
    ),
    # Framework integrations read this while constructing ``tensor_iter``;
    # ModelExpress preserves the supplied framework bucket boundaries.
    "MX_REFIT_DELTA_BUCKET_BYTES": lambda: require_positive_int(
        int(os.environ.get("MX_REFIT_DELTA_BUCKET_BYTES", 512 * 1024**2)),
        "MX_REFIT_DELTA_BUCKET_BYTES",
    ),
    "MX_REFIT_DELTA_WORKERS": lambda: require_positive_int(
        int(
            os.environ.get(
                "MX_REFIT_DELTA_WORKERS",
                min(32, os.cpu_count() or 8),
            )
        ),
        "MX_REFIT_DELTA_WORKERS",
    ),
    "MX_REFIT_DOWNLOAD_WORKERS": lambda: (
        require_positive_int(
            parse_int(
                os.environ["MX_REFIT_DOWNLOAD_WORKERS"], "MX_REFIT_DOWNLOAD_WORKERS"
            ),
            "MX_REFIT_DOWNLOAD_WORKERS",
        )
        if "MX_REFIT_DOWNLOAD_WORKERS" in os.environ
        else require_positive_int(
            int(os.environ.get("MX_S3_DOWNLOAD_WORKERS", 16)),
            "MX_S3_DOWNLOAD_WORKERS",
        )
    ),
    "MX_REFIT_UPLOAD_WORKERS": lambda: (
        positive_int_env("MX_REFIT_UPLOAD_WORKERS", 8)
        if "MX_REFIT_UPLOAD_WORKERS" in os.environ
        else environment_variables["MX_S3_UPLOAD_WORKERS"]()
    ),
    "MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES": lambda: require_positive_int(
        int(
            os.environ.get(
                "MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES",
                str(4 * 1024**3),
            )
        ),
        "MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES",
    ),
    "MX_S3_MULTIPART_THRESHOLD_BYTES": lambda: require_positive_int(
        int(os.environ.get("MX_S3_MULTIPART_THRESHOLD_BYTES", 100 * 1024**2)),
        "MX_S3_MULTIPART_THRESHOLD_BYTES",
    ),
    "MX_S3_UPLOAD_PART_BYTES": lambda: require_positive_int(
        int(os.environ.get("MX_S3_UPLOAD_PART_BYTES", 16 * 1024**2)),
        "MX_S3_UPLOAD_PART_BYTES",
    ),
    "MX_S3_UPLOAD_WORKERS": lambda: require_positive_int(
        int(os.environ.get("MX_S3_UPLOAD_WORKERS", 8)),
        "MX_S3_UPLOAD_WORKERS",
    ),
    "MX_S3_DOWNLOAD_BACKEND": lambda: s3_download_backend(),
    "MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES": lambda: require_positive_int(
        int(
            os.environ.get(
                "MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES",
                100 * 1024**2,
            )
        ),
        "MX_S3_DOWNLOAD_RANGE_THRESHOLD_BYTES",
    ),
    "MX_S3_DOWNLOAD_RANGE_BYTES": lambda: require_positive_int(
        int(os.environ.get("MX_S3_DOWNLOAD_RANGE_BYTES", 8 * 1024**2)),
        "MX_S3_DOWNLOAD_RANGE_BYTES",
    ),
    "MX_S3_DOWNLOAD_IO_CHUNK_BYTES": lambda: require_positive_int(
        int(os.environ.get("MX_S3_DOWNLOAD_IO_CHUNK_BYTES", 1024**2)),
        "MX_S3_DOWNLOAD_IO_CHUNK_BYTES",
    ),
    "MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS": lambda: require_positive_int(
        int(os.environ.get("MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS", 16)),
        "MX_S3_DOWNLOAD_MAX_IN_MEMORY_CHUNKS",
    ),
    "MX_S3_DOWNLOAD_WORKERS": lambda: environment_variables[
        "MX_REFIT_DOWNLOAD_WORKERS"
    ](),
    "MX_S3_MAX_POOL_CONNECTIONS": lambda: require_positive_int(
        int(os.environ.get("MX_S3_MAX_POOL_CONNECTIONS", 32)),
        "MX_S3_MAX_POOL_CONNECTIONS",
    ),
    "MX_S3_MAX_ATTEMPTS": lambda: require_positive_int(
        int(os.environ.get("MX_S3_MAX_ATTEMPTS", 5)),
        "MX_S3_MAX_ATTEMPTS",
    ),
    "MX_S3_TCP_KEEPALIVE": lambda: parse_bool(
        os.environ.get("MX_S3_TCP_KEEPALIVE", "true"),
        "MX_S3_TCP_KEEPALIVE",
    ),
    # Install materialized checkpoints through the upstream vLLM load plan.
    "MX_REFIT_CHECKPOINT_LOAD_PLAN": lambda: parse_bool(
        os.environ.get("MX_REFIT_CHECKPOINT_LOAD_PLAN", "false"),
        "MX_REFIT_CHECKPOINT_LOAD_PLAN",
    ),
    # Install a delta by reloading only the modules it changes.
    "MX_REFIT_DELTA_SURGICAL": lambda: parse_bool(
        os.environ.get("MX_REFIT_DELTA_SURGICAL", "false"),
        "MX_REFIT_DELTA_SURGICAL",
    ),
    "MX_REFIT_PREFETCH_S3_WATCH": lambda: parse_bool(
        os.environ.get("MX_REFIT_PREFETCH_S3_WATCH", "false"),
        "MX_REFIT_PREFETCH_S3_WATCH",
    ),
    "MX_REFIT_PREFETCH_WORKERS": lambda: require_positive_int(
        int(os.environ.get("MX_REFIT_PREFETCH_WORKERS", min(8, os.cpu_count() or 8))),
        "MX_REFIT_PREFETCH_WORKERS",
    ),
    "MX_REFIT_PREFER_PREPARED": lambda: parse_bool(
        os.environ.get("MX_REFIT_PREFER_PREPARED", "false"), "MX_REFIT_PREFER_PREPARED"
    ),
    "MX_REFIT_INPLACE": lambda: parse_bool(
        os.environ.get("MX_REFIT_INPLACE", "false"), "MX_REFIT_INPLACE"
    ),
    "MX_REFIT_PREFETCH": lambda: parse_bool(
        os.environ.get("MX_REFIT_PREFETCH", "false"), "MX_REFIT_PREFETCH"
    ),
    "MX_REFIT_FULL_STREAMING": lambda: parse_bool(
        os.environ.get("MX_REFIT_FULL_STREAMING", "false"),
        "MX_REFIT_FULL_STREAMING",
    ),
    # Decoder layers per streamed full-refit request; 0 streams all at once.
    "MX_REFIT_STREAM_WINDOW_LAYERS": lambda: require_non_negative_int(
        int(os.environ.get("MX_REFIT_STREAM_WINDOW_LAYERS", 2)),
        "MX_REFIT_STREAM_WINDOW_LAYERS",
    ),
    # ── Stage process (the staging step outside the engine process) ──
    # Run the generator client's staging step in a child process. On by
    # default. Applies only when object storage is the client's only source.
    # Only the child stages then: the client replaces a child as soon as it
    # exits and never stages itself, except a version whose install reads the
    # weights from their source (a streamed full checkpoint), which has nothing
    # to stage ahead. Off, the client stages in its own process.
    "MX_REFIT_STAGE_PROCESS": lambda: parse_bool(
        os.environ.get("MX_REFIT_STAGE_PROCESS", "true"),
        "MX_REFIT_STAGE_PROCESS",
    ),
    # Deadline for one stage request; a child that exceeds it is killed and
    # the request fails.
    "MX_REFIT_STAGE_PROCESS_TIMEOUT_SECONDS": lambda: positive_float_env(
        "MX_REFIT_STAGE_PROCESS_TIMEOUT_SECONDS", 3600.0
    ),
    # Deadline for the child to start and report ready. Client initialization
    # waits for it, and so does a request that has to replace the child.
    "MX_REFIT_STAGE_PROCESS_START_TIMEOUT_SECONDS": lambda: positive_float_env(
        "MX_REFIT_STAGE_PROCESS_START_TIMEOUT_SECONDS", 60.0
    ),
    # How long closing the client waits for the child before leaving it to
    # finish its current staging step on its own, within that request's
    # deadline.
    "MX_REFIT_STAGE_PROCESS_CLOSE_GRACE_SECONDS": lambda: non_negative_float_env(
        "MX_REFIT_STAGE_PROCESS_CLOSE_GRACE_SECONDS", 2.0
    ),
    # One normalized timing record per generator refit. On by default: the
    # durations are already being measured on the staging path, so recording
    # them costs a few perf_counter calls and one log line, against a refit
    # measured in seconds. Off is for callers that drive their own recorder and
    # do not want a second one nested inside it.
    "MX_REFIT_TIMING": lambda: parse_bool(
        os.environ.get("MX_REFIT_TIMING", "true"),
        "MX_REFIT_TIMING",
    ),
    "RANK": lambda: os.environ.get("RANK"),
}


def parse_int(value: str, name: str) -> int:
    """Parse one integer environment setting."""
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def require_positive_int(value: int, name: str) -> int:
    """Return ``value`` or raise when it is not positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def s3_download_backend() -> str:
    """Select the canonical S3 download implementation."""
    value = os.environ.get("MX_S3_DOWNLOAD_BACKEND", "transfer_manager").strip().lower()
    if value not in {"transfer_manager", "preallocated"}:
        raise ValueError(
            "MX_S3_DOWNLOAD_BACKEND must be transfer_manager or preallocated"
        )
    return value


def positive_int_env(name: str, default: int) -> int:
    """Read a positive integer while retaining its setting name in errors."""
    return require_positive_int(
        parse_int(os.environ.get(name, str(default)), name), name
    )


def require_non_negative_int(value: int, name: str) -> int:
    """Return ``value`` or raise when it is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def require_positive_float(value: float, name: str) -> float:
    """Return ``value`` or raise when it is not finite and positive."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def parse_bool(value: str, name: str) -> bool:
    """Parse one boolean environment setting."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def parse_float(value: str, name: str) -> float:
    """Parse one finite float environment setting."""
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def positive_float_env(name: str, default: float) -> float:
    """Read a finite positive float while retaining its setting name in errors."""
    value = parse_float(os.environ.get(name, str(default)), name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def non_negative_float_env(name: str, default: float) -> float:
    """Read a finite non-negative float while retaining its setting name in errors."""
    value = parse_float(os.environ.get(name, str(default)), name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(environment_variables)
