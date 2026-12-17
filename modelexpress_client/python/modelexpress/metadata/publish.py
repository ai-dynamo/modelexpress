# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metadata building and publishing for MxModelLoader."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import grpc
import torch

from .. import envs
from .publisher import PublisherThread
from .payload import tensor_source_metadata
from ..client import MxClient
from .. import p2p_pb2
from ..accelerators import AcceleratorBackend

if TYPE_CHECKING:
    from ..nixl_transfer import NixlTransferManager
    from .worker_server import WorkerGrpcServer

logger = logging.getLogger("modelexpress.metadata.publish")

PUBLISH_METADATA_MAX_ATTEMPTS = 3
PUBLISH_METADATA_INITIAL_BACKOFF_SECONDS = 1.0
PUBLISH_METADATA_RETRYABLE_STATUS_CODES = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
}

# Heartbeats use worker rank, servers/manifests use local device ordinal.
# Independent sessions add a namespace; main/legacy callers retain integer keys.
PublicationKey = int | tuple[int, str]
_heartbeat_threads: dict[PublicationKey, PublisherThread] = {}
_worker_servers: dict[PublicationKey, "WorkerGrpcServer"] = {}  # P2P mode only
# Centralized mode only: the tensor manifest each device's publisher sends,
# kept extendable so a speculative draft pass can join the publication.
_central_manifests: dict[PublicationKey, "_CentralManifest"] = {}


def publication_key(index: int, namespace: str = "") -> PublicationKey:
    return (index, namespace) if namespace else index


class _CentralManifest:
    """Tensor descriptors a centralized publish_fn sends, read at publish time."""

    def __init__(self, tensor_protos: list["p2p_pb2.TensorDescriptor"]):
        self.tensor_protos = tensor_protos

    def extend(self, tensor_protos: list["p2p_pb2.TensorDescriptor"]) -> None:
        # Copy-on-write so a concurrent publish_fn reads a complete list.
        self.tensor_protos = [*self.tensor_protos, *tensor_protos]


def _get_worker_server(device_id: int, namespace: str = "") -> "WorkerGrpcServer | None":
    return _worker_servers.get(publication_key(device_id, namespace))


def build_tensor_protos(
    tensors: dict[str, torch.Tensor],
    device_id: int,
    global_rank: int,
    *,
    accelerator_backend: AcceleratorBackend,
) -> list["p2p_pb2.TensorDescriptor"]:
    """Build per-tensor descriptor protos from registered tensors."""
    del global_rank  # unused, kept for caller-symmetry with publish_metadata_and_ready
    protos = []
    for name, t in tensors.items():
        mem_type = accelerator_backend.tensor_mem_type(t)
        protos.append(
            p2p_pb2.TensorDescriptor(
                name=name,
                addr=t.data_ptr(),
                size=t.numel() * t.element_size(),
                # NIXL registers host memory under device 0.
                device_id=(
                    0 if mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM else device_id
                ),
                dtype=str(t.dtype),
                mem_type=mem_type,
            )
        )
    return protos


def publish_metadata_and_ready(
    mx_client: MxClient,
    nixl_manager: "NixlTransferManager",
    tensors: dict[str, torch.Tensor],
    worker_rank: int,
    device_id: int,
    identity: "p2p_pb2.SourceIdentity",
    worker_id: str,
    accelerator: str = "cuda",
    ready_fn: Callable[[], bool] | None = None,
    publication_namespace: str = "",
    port_offset: int = 0,
    *,
    accelerator_backend: AcceleratorBackend | None = None,
) -> None:
    """Prepare tensor metadata publication and start the publisher thread.

    When ``ready_fn`` is provided, metadata remains undiscoverable until the
    engine has completed initialization and the callback returns ``True``.
    Without ``accelerator_backend``, tensors are classified by the backend of
    ``nixl_manager``, which registered them.
    """
    logger.info(
        f"[Worker {worker_rank}] Preparing {len(tensors)} tensors for model '{identity.model_name}'"
    )

    tensor_protos = build_tensor_protos(
        tensors,
        device_id,
        worker_rank,
        accelerator_backend=accelerator_backend or nixl_manager.accelerator_backend,
    )
    device_key = publication_key(device_id, publication_namespace)
    worker_key = publication_key(worker_rank, publication_namespace)

    # This node's RDMA-fabric location, published once so the topology_aware
    # selector can rank sources by locality. Empty when unconfigured. With a
    # transfer domain configured, wait for it: a source published without it
    # is permanently ineligible under required enforcement.
    from ..topology import local_topology, wait_for_domain

    transfer_domain = (envs.MX_P2P_TOPOLOGY_DOMAIN or "").strip()
    node_topology = (
        wait_for_domain(transfer_domain) if transfer_domain else local_topology()
    )

    if _is_p2p_metadata_enabled(mx_client):
        from .worker_server import WorkerGrpcServer

        if nixl_manager._listen_port is None:
            raise RuntimeError(
                "P2P metadata exchange requires a NIXL listen port, "
                "but the NIXL manager was initialized without one."
            )

        host = _get_worker_host()

        base_port = envs.MX_WORKER_GRPC_PORT
        worker_grpc_port = base_port + port_offset + device_id

        grpc_server = WorkerGrpcServer(
            tensor_protos=tensor_protos,
            mx_source_id=None,
            port=worker_grpc_port,
            metadata_endpoint=f"{host}:{nixl_manager._listen_port}",
            agent_name=nixl_manager.agent_name,
            worker_rank=worker_rank,
            accelerator=accelerator,
            worker_id=worker_id,
        )
        try:
            actual_port = grpc_server.start()
        except RuntimeError as e:
            offset_term = f" + port_offset ({port_offset})" if port_offset else ""
            raise RuntimeError(
                f"Cannot listen on worker gRPC port {worker_grpc_port} = "
                f"MX_WORKER_GRPC_PORT ({base_port}){offset_term} + device_id ({device_id}); "
                "it may collide with another service on this host. Choose an "
                "MX_WORKER_GRPC_PORT with a free port range for all local "
                f"devices in each session: {e}"
            ) from e
        _worker_servers[device_key] = grpc_server
        _central_manifests.pop(device_key, None)

        worker = p2p_pb2.WorkerMetadata(
            worker_rank=worker_rank,
            metadata_endpoint=f"{host}:{nixl_manager._listen_port}",
            agent_name=nixl_manager.agent_name,
            worker_grpc_endpoint=f"{host}:{actual_port}",
            accelerator=accelerator,
            topology=node_topology,
        )

        def publish_fn() -> str:
            mx_source_id = _publish_metadata_to_server(
                mx_client=mx_client,
                identity=identity,
                worker=worker,
                worker_id=worker_id,
                worker_rank=worker_rank,
            )
            grpc_server.set_mx_source_id(mx_source_id)
            logger.info(
                f"[Worker {worker_rank}] Published P2P metadata to MX server "
                f"(mx_source_id={mx_source_id}, worker_grpc={host}:{actual_port})"
            )
            return mx_source_id

        def cleanup_fn() -> None:
            if _worker_servers.get(device_key) is grpc_server:
                _worker_servers.pop(device_key, None)
            grpc_server.stop()
    else:
        manifest = _CentralManifest(tensor_protos)
        _central_manifests[device_key] = manifest

        def publish_fn() -> str:
            # Built at publish time, not here: a speculative draft pass may
            # have extended the manifest and registered more memory with the
            # shared agent since, so both the descriptors and the NIXL
            # metadata blob must be read fresh.
            protos = manifest.tensor_protos
            # Dual-write the legacy `tensors` field alongside `tensor_source`.
            # Server builds predating the `tensor_source` oneof read only
            # `tensors`; without it they store 0 tensors and targets fall back
            # to disk. The server does the same dual-write on its
            # WorkerRecord -> WorkerMetadata round-trip.
            worker = p2p_pb2.WorkerMetadata(
                worker_rank=worker_rank,
                nixl_metadata=nixl_manager.nixl_metadata,
                tensors=protos,
                tensor_source=tensor_source_metadata(protos),
                accelerator=accelerator,
                topology=node_topology,
            )
            mx_source_id = _publish_metadata_to_server(
                mx_client=mx_client,
                identity=identity,
                worker=worker,
                worker_id=worker_id,
                worker_rank=worker_rank,
            )
            logger.info(
                f"[Worker {worker_rank}] Published metadata to MX server "
                f"(mx_source_id={mx_source_id}, worker_id={worker_id})"
            )
            return mx_source_id

        cleanup_fn = None

    # Refresh this source's load on each heartbeat so the server advertises
    # live load for the load_aware selector.
    from ..nic_metrics import make_source_load_provider

    publisher = PublisherThread(
        mx_client=mx_client,
        worker_id=worker_id,
        worker_rank=worker_rank,
        nixl_manager=nixl_manager,
        publish_fn=publish_fn,
        ready_fn=ready_fn,
        cleanup_fn=cleanup_fn,
        source_load_provider=make_source_load_provider(device_id),
    )
    publisher.start()
    _heartbeat_threads[worker_key] = publisher


def extend_published_tensors(
    tensors: dict[str, torch.Tensor],
    device_id: int,
    worker_rank: int,
    *,
    accelerator_backend: AcceleratorBackend,
) -> bool:
    """Add tensors to this device's existing publication.

    For the speculative draft pass, which shares the main load's NIXL agent
    and SourceIdentity. Starting a second publication would bind
    ``MX_WORKER_GRPC_PORT + device_id`` again and advertise a second source
    under the same ``mx_source_id``. The tensors must already be registered
    with the shared agent.

    Returns False when the device has no publication to extend.
    """
    tensor_protos = build_tensor_protos(
        tensors, device_id, worker_rank, accelerator_backend=accelerator_backend
    )

    server = _get_worker_server(device_id)
    if server is not None:
        # P2P mode: peers fetch the manifest and the NIXL metadata live, so
        # extending the served manifest is enough.
        server.extend_tensors(tensor_protos)
        return True

    manifest = _central_manifests.get(device_id)
    if manifest is None:
        return False
    manifest.extend(tensor_protos)
    publisher = _heartbeat_threads.get(worker_rank)
    if publisher is not None and publisher.mx_source_id is not None:
        # Already published: the server holds the old manifest and NIXL
        # metadata blob, so publish again with both refreshed.
        publisher.republish()
    logger.info(
        f"[Worker {worker_rank}] Extended centralized manifest by "
        f"{len(tensor_protos)} tensors ({len(manifest.tensor_protos)} total)"
    )
    return True


def _publish_metadata_to_server(
    mx_client: MxClient,
    identity: "p2p_pb2.SourceIdentity",
    worker: "p2p_pb2.WorkerMetadata",
    worker_id: str,
    worker_rank: int,
) -> str:
    """Publish metadata with bounded retries and exponential backoff."""
    last_error: grpc.RpcError | None = None

    for attempt in range(1, PUBLISH_METADATA_MAX_ATTEMPTS + 1):
        try:
            return mx_client.publish_metadata(identity, worker, worker_id)
        except grpc.RpcError as exc:
            if exc.code() not in PUBLISH_METADATA_RETRYABLE_STATUS_CODES:
                raise

            last_error = exc
            if attempt == PUBLISH_METADATA_MAX_ATTEMPTS:
                break

            backoff_seconds = PUBLISH_METADATA_INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                f"[Worker {worker_rank}] Publish metadata attempt {attempt}/"
                f"{PUBLISH_METADATA_MAX_ATTEMPTS} failed with retryable gRPC status "
                f"{exc.code().name}: {exc}. Retrying in {backoff_seconds:.1f}s"
            )
            time.sleep(backoff_seconds)

    message = (
        f"[Worker {worker_rank}] Failed to publish metadata after "
        f"{PUBLISH_METADATA_MAX_ATTEMPTS} attempts"
    )
    logger.error("%s: %s", message, last_error)
    raise RuntimeError(f"{message}: {last_error}") from last_error


def _is_p2p_metadata_enabled(mx_client) -> bool:
    """Whether to take the P2P metadata exchange path.

    Some metadata backends (e.g. ``k8s-service``) have no central
    store and REQUIRE this path regardless of the env var: they
    expose a class-level ``REQUIRES_P2P_METADATA = True`` and this
    function returns True for them unconditionally.

    For backends that DON'T force it (``MxClient`` backed by the
    central server), P2P metadata is enabled by default. Set
    ``MX_P2P_METADATA=0`` to publish full metadata to the server.
    """
    # Strict identity check against True so MagicMock's auto-attribute
    # (and any other non-literal truthy value) doesn't accidentally
    # force the P2P path in tests or misconfigured clients.
    if getattr(mx_client, "REQUIRES_P2P_METADATA", False) is True:
        env_value = envs.MX_P2P_METADATA
        if env_value not in ("", "1"):
            logger.warning(
                "MX_P2P_METADATA=%r is ignored for backend %s which "
                "always uses the P2P metadata path",
                env_value, type(mx_client).__name__,
            )
        return True
    return envs.MX_P2P_METADATA == "1"


def _get_worker_host() -> str:
    """Get the routable hostname/IP for this worker.

    Priority: MX_WORKER_HOST env var, then pod IP via socket.
    Falls back to FQDN. Rejects localhost variants.
    """
    import socket
    explicit = envs.MX_WORKER_HOST
    if explicit:
        return explicit
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    fqdn = socket.getfqdn()
    if fqdn in ("localhost", "localhost.localdomain"):
        raise RuntimeError(
            "Cannot determine routable address for P2P metadata exchange. "
            "Set MX_WORKER_HOST or configure DNS."
        )
    return fqdn


def start_streaming_publication(
    *,
    mx_client: MxClient,
    nixl_manager: "NixlTransferManager",
    worker_rank: int,
    device_id: int,
    identity: "p2p_pb2.SourceIdentity",
    worker_id: str,
    accelerator: str = "cuda",
    publication_namespace: str = "",
    port_offset: int = 0,
    max_children: int | None = None,
    is_stream_root: bool = True,
) -> tuple["WorkerGrpcServer", Any, str, str]:
    """Start a WorkerGrpcServer with TensorStreamHub and publish INITIALIZING metadata."""
    from ..nic_metrics import make_source_load_provider
    from ..streaming_fanout import TensorStreamHub
    from ..topology import local_topology, wait_for_domain
    from .worker_server import WorkerGrpcServer

    if nixl_manager._listen_port is None:
        raise RuntimeError(
            "Streaming cold start requires a NIXL listen port on nixl_manager"
        )
    host = _get_worker_host()
    base_port = envs.MX_WORKER_GRPC_PORT
    worker_grpc_port = base_port + port_offset + device_id
    metadata_endpoint = f"{host}:{nixl_manager._listen_port}"

    hub = TensorStreamHub(
        worker_id=worker_id,
        local_host=host,
        agent_name=nixl_manager.agent_name,
        metadata_endpoint=metadata_endpoint,
        max_children=max_children,
        is_root=is_stream_root,
    )
    grpc_server = WorkerGrpcServer(
        tensor_protos=[],
        mx_source_id=None,
        port=worker_grpc_port,
        metadata_endpoint=metadata_endpoint,
        agent_name=nixl_manager.agent_name,
        worker_rank=worker_rank,
        accelerator=accelerator,
        worker_id=worker_id,
        stream_hub=hub,
    )
    actual_port = grpc_server.start()
    device_key = publication_key(device_id, publication_namespace)
    _worker_servers[device_key] = grpc_server
    _central_manifests.pop(device_key, None)

    transfer_domain = (envs.MX_P2P_TOPOLOGY_DOMAIN or "").strip()
    node_topology = (
        wait_for_domain(transfer_domain) if transfer_domain else local_topology()
    )
    worker = p2p_pb2.WorkerMetadata(
        worker_rank=worker_rank,
        status=p2p_pb2.SOURCE_STATUS_INITIALIZING,
        metadata_endpoint=metadata_endpoint,
        agent_name=nixl_manager.agent_name,
        worker_grpc_endpoint=f"{host}:{actual_port}",
        accelerator=accelerator,
        topology=node_topology,
    )
    try:
        mx_source_id = _publish_metadata_to_server(
            mx_client=mx_client,
            identity=identity,
            worker=worker,
            worker_id=worker_id,
            worker_rank=worker_rank,
        )
        # Synchronously stamp INITIALIZING status before any GIL-heavy shard I/O
        # begins so waiting cold-start followers discover this source immediately.
        mx_client.update_status(
            mx_source_id=mx_source_id,
            worker_id=worker_id,
            worker_rank=worker_rank,
            status=p2p_pb2.SOURCE_STATUS_INITIALIZING,
        )
    except BaseException:
        if _worker_servers.get(device_key) is grpc_server:
            _worker_servers.pop(device_key, None)
        grpc_server.stop()
        raise

    grpc_server.set_mx_source_id(mx_source_id)
    worker_key = publication_key(worker_rank, publication_namespace)

    def init_publish_fn() -> str:
        sid = _publish_metadata_to_server(
            mx_client=mx_client,
            identity=identity,
            worker=worker,
            worker_id=worker_id,
            worker_rank=worker_rank,
        )
        grpc_server.set_mx_source_id(sid)
        return sid

    def cleanup_fn() -> None:
        if _worker_servers.get(device_key) is grpc_server:
            _worker_servers.pop(device_key, None)
        grpc_server.stop()

    old_pub = _heartbeat_threads.pop(worker_key, None)
    if old_pub is not None:
        old_pub.stop()
    publisher = PublisherThread(
        mx_client=mx_client,
        mx_source_id=mx_source_id,
        worker_id=worker_id,
        worker_rank=worker_rank,
        nixl_manager=nixl_manager,
        publish_fn=init_publish_fn,
        cleanup_fn=cleanup_fn,
        source_load_provider=make_source_load_provider(device_id),
        hold_initializing_until_ready=True,
    )
    publisher.start()
    _heartbeat_threads[worker_key] = publisher
    logger.info(
        "[Worker %d] Published INITIALIZING streaming endpoint %s:%d "
        "(mx_source_id=%s, fanout=%d, root=%s)",
        worker_rank,
        host,
        actual_port,
        mx_source_id,
        hub.max_children,
        is_stream_root,
    )
    return grpc_server, hub, mx_source_id, host


def promote_streaming_publication_to_ready(
    *,
    mx_client: MxClient,
    nixl_manager: "NixlTransferManager",
    tensors: dict[str, torch.Tensor],
    worker_rank: int,
    device_id: int,
    identity: "p2p_pb2.SourceIdentity",
    worker_id: str,
    mx_source_id: str,
    grpc_server: "WorkerGrpcServer",
    accelerator: str = "cuda",
    ready_fn: Callable[[], bool] | None = None,
    publication_namespace: str = "",
    accelerator_backend: AcceleratorBackend | None = None,
) -> None:
    """Populate full GetTensorManifest descriptors and start READY heartbeats."""
    from ..nic_metrics import make_source_load_provider
    from ..topology import local_topology, wait_for_domain

    tensor_protos = build_tensor_protos(
        tensors,
        device_id,
        worker_rank,
        accelerator_backend=accelerator_backend or nixl_manager.accelerator_backend,
    )
    grpc_server.replace_tensors(tensor_protos)
    device_key = publication_key(device_id, publication_namespace)
    worker_key = publication_key(worker_rank, publication_namespace)
    host = _get_worker_host()
    actual_port = grpc_server.port or (envs.MX_WORKER_GRPC_PORT + device_id)
    transfer_domain = (envs.MX_P2P_TOPOLOGY_DOMAIN or "").strip()
    node_topology = (
        wait_for_domain(transfer_domain) if transfer_domain else local_topology()
    )
    worker = p2p_pb2.WorkerMetadata(
        worker_rank=worker_rank,
        metadata_endpoint=f"{host}:{nixl_manager._listen_port}",
        agent_name=nixl_manager.agent_name,
        worker_grpc_endpoint=f"{host}:{actual_port}",
        accelerator=accelerator,
        topology=node_topology,
    )

    def publish_fn() -> str:
        sid = _publish_metadata_to_server(
            mx_client=mx_client,
            identity=identity,
            worker=worker,
            worker_id=worker_id,
            worker_rank=worker_rank,
        )
        grpc_server.set_mx_source_id(sid)
        return sid

    def cleanup_fn() -> None:
        if _worker_servers.get(device_key) is grpc_server:
            _worker_servers.pop(device_key, None)
        grpc_server.stop()

    existing = _heartbeat_threads.get(worker_key)
    if existing is not None:
        existing.promote_to_ready(ready_fn=ready_fn, publish_fn=publish_fn)
        return

    publisher = PublisherThread(
        mx_client=mx_client,
        mx_source_id=mx_source_id,
        worker_id=worker_id,
        worker_rank=worker_rank,
        nixl_manager=nixl_manager,
        publish_fn=publish_fn,
        ready_fn=ready_fn,
        cleanup_fn=cleanup_fn,
        source_load_provider=make_source_load_provider(device_id),
        hold_initializing_until_ready=(ready_fn is not None),
    )
    if ready_fn is not None:
        publisher.promote_to_ready(ready_fn=ready_fn, publish_fn=publish_fn)
    publisher.start()
    _heartbeat_threads[worker_key] = publisher
