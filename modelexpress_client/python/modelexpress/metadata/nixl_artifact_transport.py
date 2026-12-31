# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIXL implementation of the artifact transport interface."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .. import p2p_pb2
from ..topology import (
    adaptive_enabled,
    blocks_selection,
    resolve_policy,
)
from .artifact_transfer import (
    _is_resource_exhausted,
    ArtifactBundle,
    ArtifactTransfer,
    PublishedArtifactSource,
    iter_artifact_sources,
    publish_artifact_source,
    transfer_artifact_from_worker,
)
from .artifact_transport import (
    ArtifactCacheMiss,
    ArtifactInstallDisposition,
    ArtifactInstallState,
    ArtifactInstallStatus,
    ArtifactTransport,
    ArtifactTransportContext,
    ArtifactTransportUnavailable,
    PublicationHandle,
    StagedArtifact,
)
from .publish import _get_worker_server

if TYPE_CHECKING:
    from ..nixl_transfer import NixlTransferManager
    from .worker_server import WorkerGrpcServer

logger = logging.getLogger("modelexpress.metadata.nixl_artifact_transport")


@dataclass
class NixlPublicationHandle(PublicationHandle):
    """Handle for live NIXL artifact publication resources."""

    source: PublishedArtifactSource
    transport: str = "nixl"

    @property
    def identifier(self) -> str:
        return self.source.endpoint.mx_source_id

    def stop(self) -> None:
        self.source.stop()


class NixlArtifactTransport(ArtifactTransport):
    """Fetch and publish artifacts through ModelExpress/NIXL workers."""

    name = "nixl"
    # NIXL always exposes the local artifact after startup, independently of
    # whether this worker fetched a remote copy or rebuilt it locally.
    publish_requires_install_state = False
    # Retry transient registration and source-publication failures while the
    # serving worker remains available.
    retry_publish_on_failure = True

    def state_after_cache_miss(self) -> ArtifactInstallState:
        """Suppress duplicate remote discovery after a NIXL cache miss."""
        return ArtifactInstallState(ArtifactInstallStatus.ATTEMPTED)

    def resolve_install_state(
        self, state: ArtifactInstallState
    ) -> ArtifactInstallDisposition:
        """Any existing NIXL marker suppresses another fetch in this pod."""
        return ArtifactInstallDisposition.SKIP

    def should_publish(self, state: ArtifactInstallState | None) -> bool:
        """A live NIXL source is published after either a hit or a miss."""
        return True

    def check_publishable(self) -> None:
        """Reject an unknown required domain before cache preparation."""
        if blocks_selection(resolve_policy(timeout=0)):
            raise LookupError("required artifact publish topology is unknown")

    def __init__(
        self,
        *,
        mx_client: Any | None = None,
        nixl_manager: NixlTransferManager | None = None,
        worker_id: str = "",
        worker_rank: int = 0,
        device_id: int = 0,
        worker_grpc_server: WorkerGrpcServer | None = None,
    ) -> None:
        """Bind NIXL-specific runtime dependencies to this adapter."""
        self._mx_client = mx_client
        self._nixl_manager = nixl_manager
        self._worker_id = worker_id
        self._worker_rank = worker_rank
        self._device_id = device_id
        self._worker_grpc_server = worker_grpc_server

    def fetch(
        self,
        artifact: ArtifactTransfer,
        identity: p2p_pb2.SourceIdentity,
        context: ArtifactTransportContext,
    ) -> StagedArtifact:
        if adaptive_enabled():
            raise ArtifactCacheMiss("adaptive artifact fetching is not yet supported")
        if self._mx_client is None or self._nixl_manager is None:
            raise ArtifactTransportUnavailable(
                "NIXL artifact fetch requires ModelExpress client and NIXL manager"
            )
        try:
            sources = iter_artifact_sources(
                self._mx_client,
                identity,
                worker_rank=None,
                node_rank=context.node_rank,
                accelerator=context.accelerator,
                shuffle=True,
            )
        except LookupError as exc:
            raise ArtifactCacheMiss(str(exc)) from exc
        except Exception as exc:
            raise ArtifactTransportUnavailable(
                f"NIXL artifact discovery failed for {artifact.name}: {exc}"
            ) from exc

        target_file_paths = None
        last_exc: Exception | None = None
        all_resource_exhausted = True
        attempted = 0
        try:
            for source in sources:
                if target_file_paths is None:
                    try:
                        target_file_paths = artifact.target_file_paths()
                    except Exception as exc:
                        raise ArtifactTransportUnavailable(
                            "NIXL artifact staging preparation failed for "
                            f"{artifact.name}: {exc}"
                        ) from exc
                attempted += 1
                try:
                    header = transfer_artifact_from_worker(
                        source.worker_grpc_endpoint,
                        source.mx_source_id,
                        source.artifact_id,
                        self._nixl_manager,
                        target_file_paths=target_file_paths,
                    )
                    return StagedArtifact(header=header, transport=self.name)
                except Exception as exc:
                    last_exc = exc
                    if isinstance(exc, TimeoutError):
                        all_resource_exhausted = False
                        logger.warning(
                            "NIXL artifact fetch timed out for %s from source %d "
                            "(endpoint=%s, worker_id=%s): %s; aborting failover to "
                            "avoid overlapping an in-flight RDMA read",
                            artifact.name,
                            attempted,
                            source.worker_grpc_endpoint,
                            source.worker_id,
                            exc,
                        )
                        break
                    if not _is_resource_exhausted(exc):
                        all_resource_exhausted = False
                    logger.warning(
                        "NIXL artifact fetch failed for %s from source %d "
                        "(endpoint=%s, worker_id=%s): %s; failing over to next "
                        "source when available",
                        artifact.name,
                        attempted,
                        source.worker_grpc_endpoint,
                        source.worker_id,
                        exc,
                    )
        except ArtifactTransportUnavailable:
            raise
        except LookupError as exc:
            raise ArtifactCacheMiss(str(exc)) from exc
        except Exception as exc:
            raise ArtifactTransportUnavailable(
                f"NIXL artifact discovery failed for {artifact.name}: {exc}"
            ) from exc

        if last_exc is None:
            raise ArtifactCacheMiss("no ready artifact source found")
        if isinstance(last_exc, TimeoutError):
            reason = "timeout"
        elif all_resource_exhausted:
            reason = "resource_exhausted"
        else:
            reason = "transport_error"
        raise ArtifactTransportUnavailable(
            f"NIXL artifact fetch failed for {artifact.name} after trying "
            f"{attempted} source(s) (reason={reason}): {last_exc}",
            reason=reason,
        ) from last_exc

    def publish(
        self,
        artifact: ArtifactTransfer,
        identity: p2p_pb2.SourceIdentity,
        bundle: ArtifactBundle,
        context: ArtifactTransportContext,
    ) -> PublicationHandle:
        if self._mx_client is None or self._nixl_manager is None:
            raise ArtifactTransportUnavailable(
                "NIXL artifact publish requires ModelExpress client and NIXL manager"
            )
        worker_grpc_server = self._worker_grpc_server or _get_worker_server(
            self._device_id
        )
        if worker_grpc_server is None:
            raise ArtifactTransportUnavailable(
                "NIXL artifact publish requires a worker gRPC server"
            )
        try:
            source = publish_artifact_source(
                mx_client=self._mx_client,
                transfer=artifact,
                bundle=bundle,
                identity=identity,
                nixl_manager=self._nixl_manager,
                worker_id=self._worker_id,
                worker_grpc_server=worker_grpc_server,
                worker_rank=self._worker_rank,
                node_rank=context.node_rank,
                accelerator=context.accelerator,
            )
        except Exception as exc:
            raise ArtifactTransportUnavailable(
                f"NIXL artifact publish failed for {artifact.name}: {exc}"
            ) from exc
        return NixlPublicationHandle(source)
