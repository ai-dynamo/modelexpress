# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve installed weights and pull the same layout from another rank."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from contextlib import contextmanager
from uuid import uuid4

import torch

from modelexpress import envs, p2p_pb2
from modelexpress.client import MxClient
from modelexpress.load_strategy.base import unpublish_metadata_for_worker
from modelexpress.metadata.publish import _get_worker_server, publish_metadata_and_ready
from modelexpress.nixl_transfer import NixlTransferManager

from ...refit.buffered.layout import registration_layout, storage_span
from ...refit.reshard.geometry import overlapping_destination_groups
from ..plan import InstalledRuntimeTensors
from ..source.generator import GeneratorSourceResolver
from .runtime_tensor import RuntimeTensorNixlUpdateMethod


class InstalledTensorNixlUpdateMethod(RuntimeTensorNixlUpdateMethod):
    """One rank owns its NIXL registration across successive refit publications."""

    def __init__(
        self,
        *,
        device_id: int,
        worker_rank: int,
        parameters: Callable[[], dict[str, torch.Tensor]],
        build_identity: Callable[[], p2p_pb2.SourceIdentity],
        client: MxClient,
        worker_id: str,
        timeout: float,
    ) -> None:
        if envs.MX_P2P_METADATA != "1":
            raise ValueError("peer refit requires MX_P2P_METADATA=1")
        self._parameters = parameters
        self._build_identity = build_identity
        self._rank = worker_rank
        self._client = client
        self._worker_id = worker_id
        self._ready_timeout = timeout
        self._namespace = f"refit-{worker_id}"
        self._published = False

        tensors = parameters()
        if not tensors or any(not t.is_cuda for t in tensors.values()):
            raise ValueError("peer refit requires CUDA parameters")
        self._layout = registration_layout(tensors)
        self._signature = self._shape_signature(tensors)

        tensors = self._transfer_views(tensors)
        manager = self._create_peer_manager(device_id, tensors)
        try:
            super().__init__(
                manager=manager,
                device_id=device_id,
                accelerator="cuda",
                runtime_tensors=tensors,
            )
        except BaseException:
            manager.shutdown()
            raise

    @staticmethod
    def _transfer_views(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Packed scales can be transposed or padded. Keep the registration
        # attached to the installed allocation even if the engine swaps param.data.
        views = {name: storage_span(t.detach()) for name, t in tensors.items()}
        if overlapping_destination_groups(views.items()):
            raise ValueError("peer refit requires non-overlapping parameters")
        return views

    @staticmethod
    def _shape_signature(tensors: dict[str, torch.Tensor]) -> str:
        # Equal byte counts are insufficient for packed weight layouts.
        shapes = sorted(
            (name, tuple(t.shape), t.stride(), str(t.dtype))
            for name, t in tensors.items()
        )
        return hashlib.sha256(json.dumps(shapes).encode()).hexdigest()

    @staticmethod
    def _create_peer_manager(
        device_id: int, tensors: dict[str, torch.Tensor]
    ) -> NixlTransferManager:
        manager = NixlTransferManager(
            agent_name=f"mx-refit-peer-{uuid4().hex}",
            device_id=device_id,
            listen_port=envs.MX_METADATA_PORT + device_id,
        )
        manager.initialize()
        try:
            manager.register_tensors(tensors)
        except BaseException:
            manager.shutdown()
            raise
        return manager

    def _identity(self, version_id: str) -> p2p_pb2.SourceIdentity:
        identity = self._build_identity()
        identity.revision = version_id
        identity.extra_parameters["refit_layout"] = self._signature
        return identity

    def resolver(self) -> GeneratorSourceResolver:
        return GeneratorSourceResolver(
            p2p_client=self._client,
            worker_id=self._worker_id,
            worker_rank=self._rank,
            build_identity=self._identity,
        )

    def prepare(self, *, version, source):
        prepared = super().prepare(version=version, source=source)
        return InstalledRuntimeTensors(staged=prepared.staged)

    def _check_layout(self, *, publishing: bool = False) -> None:
        tensors = self._parameters()
        layout = registration_layout(tensors)
        if layout == self._layout:
            return
        # Trainer installation can replace scale storage. Only re-register
        # after the old publication has drained, never during a peer read.
        can_rebind = (
            publishing
            and not self._published
            and self._shape_signature(tensors) == self._signature
            and all(
                t.is_cuda and t.device == self._runtime_tensors[name].device
                for name, t in tensors.items()
            )
        )
        if not can_rebind:
            raise RuntimeError("peer parameter storage changed; restart the generator")
        views = self._transfer_views(tensors)
        self._manager.shutdown()
        self._manager = self._create_peer_manager(self._device_id, views)
        self._runtime_tensors = views
        self._layout = layout

    @contextmanager
    def installation_context(self, prepared):
        self._check_layout()
        with super().installation_context(prepared):
            yield

    def publish(self, version_id: str) -> None:
        torch.cuda.synchronize(self._device_id)
        self._check_layout(publishing=True)
        identity = self._identity(version_id)
        self._published = True
        try:
            publish_metadata_and_ready(
                self._client,
                self._manager,
                self._runtime_tensors,
                self._rank,
                self._device_id,
                identity,
                self._worker_id,
                publication_namespace=self._namespace,
            )
            # Publication runs on a heartbeat thread. A successful refit must
            # mean a follower can now find this exact rank and revision.
            deadline = time.monotonic() + self._ready_timeout
            while True:
                sources = self._client.list_sources(
                    identity=identity, status_filter=p2p_pb2.SOURCE_STATUS_READY
                )
                if any(
                    s.worker_id == self._worker_id and s.worker_rank == self._rank
                    for s in sources.instances
                ):
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"peer publication for {version_id} did not become ready"
                    )
                time.sleep(0.05)
        except BaseException:
            self.withdraw()
            raise

    def withdraw(self) -> None:
        if not self._published:
            return
        server = _get_worker_server(self._device_id, self._namespace)
        if server is not None:
            server.drain_tensor_reads(self._timeout)
        unpublish_metadata_for_worker(
            worker_rank=self._rank,
            device_id=self._device_id,
            publication_namespace=self._namespace,
        )
        self._published = False

    def validate_close(self) -> None:
        self.withdraw()

    def close(self) -> None:
        if not self._closed:
            self.withdraw()
            super().close()
            self._manager.shutdown()
