# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core type definitions for ModelExpress P2P metadata service."""

from dataclasses import dataclass


@dataclass
class TensorDescriptor:
    """Descriptor for a tensor in accelerator or host memory."""
    name: str
    addr: int
    size: int
    device_id: int
    dtype: str
    mem_type: int = 0
    storage_layout: str = ""


@dataclass
class WorkerMetadata:
    """Metadata for a single GPU worker."""
    worker_rank: int
    tensors: list[TensorDescriptor]
    nixl_metadata: bytes = b""
    transfer_engine_session_id: str = ""
    # P2P metadata exchange fields (disable via MX_P2P_METADATA=0)
    metadata_endpoint: str = ""
    agent_name: str = ""
    worker_grpc_endpoint: str = ""
    accelerator: str = ""


@dataclass
class GetMetadataResponse:
    """Response from GetMetadata RPC."""
    found: bool
    workers: list[WorkerMetadata]


class ManifestMismatchError(Exception):
    """Source and target tensor manifests are incompatible.

    Raised during RDMA transfer when tensor names or sizes don't match.
    The caller should try the next source candidate rather than marking
    the source as stale (the mismatch may be due to a rolling update,
    not a source-side failure).
    """
