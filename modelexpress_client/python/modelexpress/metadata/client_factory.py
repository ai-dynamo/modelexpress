# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Metadata client factory.

Selects the metadata client implementation from the
``MX_METADATA_BACKEND`` env var. The returned object duck-types
:class:`MxClient`, so callers (loaders, strategies) never need to
branch on backend.

Supported values:

- ``""`` / ``"server"`` / ``"redis"`` / ``"redis-cluster"`` / ``"kubernetes"`` /
  ``"k8s"`` / ``"crd"`` - central ModelExpress server (default). Returns
  :class:`MxClient`.
- ``"k8s-service"`` / ``"service"`` - K8s-Service-routed decentralized
  backend. Returns :class:`MxK8sServiceClient`.
"""

from __future__ import annotations

import logging

from .. import envs
from ..client import MxClient, MxClientBase
from .k8s_service_client import MxK8sServiceClient

logger = logging.getLogger("modelexpress.metadata.client_factory")

_CENTRAL_BACKEND_ALIASES = frozenset({
    "", "server", "redis", "redis-cluster", "kubernetes", "k8s", "crd",
})
_K8S_SERVICE_ALIASES = frozenset({"k8s-service", "service"})


def create_metadata_client(
    worker_rank: int | None = None,
    server_url: str | None = None,
    port_offset: int = 0,
    listener_device_id: int | None = None,
) -> MxClientBase:
    """Create the metadata client dictated by ``MX_METADATA_BACKEND``.

    ``worker_rank`` is only consumed by backends that resolve a rank-
    specific endpoint (currently :class:`MxK8sServiceClient`);
    others ignore it. ``port_offset`` selects an independent model session's
    listener when using a rank-specific service endpoint. ``listener_device_id``
    selects its automatic port when the device differs from the logical rank.
    """
    backend = envs.MX_METADATA_BACKEND
    if backend in _CENTRAL_BACKEND_ALIASES:
        logger.debug("create_metadata_client: central MxClient (backend=%r)", backend)
        return MxClient(server_url=server_url)
    if backend in _K8S_SERVICE_ALIASES:
        logger.info(
            "create_metadata_client: MxK8sServiceClient "
            "(backend=%r, worker_rank=%s)",
            backend, worker_rank,
        )
        return MxK8sServiceClient(
            worker_rank=worker_rank,
            port_offset=port_offset,
            listener_device_id=listener_device_id,
        )
    raise ValueError(
        f"Unknown MX_METADATA_BACKEND value {backend!r}. "
        f"Supported: {sorted(_CENTRAL_BACKEND_ALIASES | _K8S_SERVICE_ALIASES)}"
    )
