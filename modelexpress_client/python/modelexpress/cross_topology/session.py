# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifetime of checkpoint registrations and worker read leases."""

from __future__ import annotations

import logging
import weakref
from contextlib import ExitStack
from threading import Lock, Thread

import grpc

from modelexpress.metadata.worker_server import TensorReadLease, prepare_tensor_read

logger = logging.getLogger(__name__)

# Older readers do not activate leases and must not receive expiring addresses.
CHECKPOINT_FORMAT = "hf-v5"

# If a peer disappears, elapsed wall time cannot establish RDMA completion.
# Retain buffers and their registration owners until the process is restarted.
_uncertain_sources = []


class SourceSession:
    def __init__(self, server, manager, registrations, generation):
        self.server = server
        self.manager = manager
        self.registrations = registrations
        self.generation = generation
        self.on_close = ExitStack()
        self._lock = Lock()

    def close(self, timeout=30.0, *, final=False):
        with self._lock:
            if self.server is None:
                return
            self.on_close.close()
            self.server.drain_tensor_reads(timeout, final=final)
            self.server.stop()
            self.manager.shutdown()
            self.registrations.clear()
            self.server = None

    def _on_unload(self, timeout=0):
        try:
            try:
                self.close(timeout=timeout, final=True)
            except TimeoutError:
                if timeout is None:
                    raise
                # Keep release RPCs alive without blocking the model finalizer.
                Thread(target=self._on_unload, args=(None,), daemon=True).start()
        except Exception:
            logger.exception("Retaining checkpoint source after incomplete drain")
            _uncertain_sources.append(self)

    def attach(self, model):
        finalizer = weakref.finalize(model, self._on_unload)
        finalizer.atexit = False
        model._mx_checkpoint_source = (self, finalizer)


def close_source(model, timeout=30.0):
    """Stop publishing before replacing a model. A failed drain blocks reload."""
    owner = getattr(model, "_mx_checkpoint_source", None)
    if owner is not None:
        session, finalizer = owner
        session.close(timeout)
        finalizer.detach()
        del model._mx_checkpoint_source


class CheckpointReads:
    """Own one lease per source rank, including concurrent manifest fetches."""

    def __init__(self):
        self._leases: set[TensorReadLease] = set()
        self._lock = Lock()

    def read(
        self, endpoint, group_id, limit, representation=CHECKPOINT_FORMAT, timeout=15
    ):
        if type(limit) is not int or not 0 < limit <= 256 * 1024**2:
            raise ValueError("max_manifest_bytes must be between 1 and 256 MiB")
        lease, _ = prepare_tensor_read(
            endpoint,
            group_id,
            timeout=timeout,
            checkpoint_format=representation,
            max_checkpoint_bytes=limit,
        )
        with self._lock:
            self._leases.add(lease)
        data = lease.checkpoint_manifest
        lease.checkpoint_manifest = b""
        return data

    def close(self):
        failure = None
        with self._lock:
            for lease in self._leases.copy():
                try:
                    lease.close()
                except grpc.RpcError as error:
                    # Still release other ranks and keep this channel for retry.
                    failure = error
                else:
                    self._leases.remove(lease)
        if failure is not None:
            raise failure
