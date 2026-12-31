# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mooncake TransferEngine backend for hardware-agnostic ModelExpress weight transfers."""

from __future__ import annotations

import atexit
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any

import torch

from . import envs
from .accelerators import AcceleratorBackend, CudaAcceleratorBackend
from .metadata.mooncake_env import mx_mc_env_override
from .p2p_pb2 import TensorDescriptor

logger = logging.getLogger("modelexpress.mooncake_transfer")

_BACKEND_TAG = "mooncake"
_RETRY_BACKOFF_SECS = 0.05


def is_mooncake_available() -> bool:
    """Return True if ``mooncake.engine.TransferEngine`` can be imported."""
    try:
        from mooncake.engine import TransferEngine  # noqa: F401
    except ImportError:
        return False
    return True


def _default_engine_factory() -> Any:
    try:
        from mooncake.engine import TransferEngine
    except ImportError as exc:
        raise RuntimeError(
            "Install mooncake-transfer-engine to use MX_TRANSFER_BACKEND=mooncake."
        ) from exc
    return TransferEngine()


def _resolve_host(explicit_host: str | None) -> str:
    for candidate in (explicit_host, envs.MX_MOONCAKE_HOST, envs.MX_WORKER_HOST):
        if candidate and candidate.strip():
            return candidate.strip()
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _decode_peer_metadata(raw: bytes) -> tuple[str, str]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid Mooncake peer metadata") from exc
    if not isinstance(payload, dict) or payload.get("backend") != _BACKEND_TAG:
        raise ValueError(f"Unexpected transfer metadata backend: {payload!r}")
    agent_name, session_id = payload.get("agent_name"), payload.get("session_id")
    if not (
        isinstance(agent_name, str)
        and agent_name
        and isinstance(session_id, str)
        and session_id
    ):
        raise ValueError("Mooncake peer metadata missing agent_name or session_id")
    return agent_name, session_id


def _split_ranges(
    ranges: list[tuple[int, int, int, int]], chunk_bytes: int
) -> list[tuple[int, int, int, int]]:
    if chunk_bytes <= 0:
        return ranges
    out: list[tuple[int, int, int, int]] = []
    for remote_addr, local_addr, nbytes, dev in ranges:
        for offset in range(0, nbytes, chunk_bytes):
            out.append(
                (
                    remote_addr + offset,
                    local_addr + offset,
                    min(chunk_bytes, nbytes - offset),
                    dev,
                )
            )
    return out


@dataclass(frozen=True)
class _PostedRead:
    future: Future[tuple[int, int]]
    posted_at: float


class MooncakeTransferManager:
    """Drop-in ``NixlTransferManager`` counterpart backed by Mooncake ``TransferEngine``."""

    def __init__(
        self,
        agent_name: str,
        device_id: int,
        listen_port: int | None = None,
        accelerator_backend: AcceleratorBackend | None = None,
        *,
        protocol: str | None = None,
        device_name: str | None = None,
        host: str | None = None,
        chunk_bytes: int | None = None,
        max_retries: int | None = None,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._agent_name = agent_name
        self._device_id = device_id
        self._requested_port = listen_port
        self._listen_port = listen_port
        self._accelerator_backend = accelerator_backend or CudaAcceleratorBackend()
        self._protocol = (protocol or envs.MX_MOONCAKE_PROTOCOL).strip().lower()
        self._device_name = (
            device_name.strip()
            if device_name is not None
            else envs.MX_MOONCAKE_DEVICE_NAME
        )
        self._host = host
        self._chunk_bytes = (
            envs.MX_MOONCAKE_CHUNK_BYTES
            if chunk_bytes is None
            else max(0, chunk_bytes)
        )
        self._max_retries = (
            envs.MX_MOONCAKE_MAX_RETRIES
            if max_retries is None
            else max(1, max_retries)
        )
        self._engine_factory = engine_factory or _default_engine_factory

        self._engine: Any = None
        self._session_id = ""
        self._metadata = b""
        self._tensor_descriptors: list[TensorDescriptor] = []
        # Keyed by registered base address -> (nbytes, refcount) because
        # Mooncake's unregister_memory() takes only the base address.
        self._registered_by_addr: dict[int, tuple[int, int]] = {}
        self._tensor_handles: dict[str, int] = {}
        self._remote_sessions: dict[str, str] = {}
        self._timed_out_futures: list[Future[tuple[int, int]]] = []
        self._executor: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self._atexit_registered = False

    @property
    def agent_name(self) -> str:
        return self._agent_name

    @property
    def accelerator_backend(self) -> AcceleratorBackend:
        return self._accelerator_backend

    @property
    def backends(self) -> list[str]:
        return [f"mooncake:{self._protocol}"]

    @property
    def nixl_metadata(self) -> bytes:
        return self._metadata

    @property
    def listen_port(self) -> int | None:
        return self._listen_port

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def tensor_descriptors(self) -> list[TensorDescriptor]:
        return self._tensor_descriptors

    def initialize(self) -> None:
        if self._engine is not None:
            return
        host = _resolve_host(self._host)
        with mx_mc_env_override():
            # Force TCP when requested so RDMA-equipped hosts do not auto-select RDMA.
            forced_tcp = self._protocol == "tcp" and "MC_FORCE_TCP" not in os.environ
            if forced_tcp:
                os.environ["MC_FORCE_TCP"] = "1"
            try:
                engine = self._engine_factory()
                rc = engine.initialize(
                    host, "P2PHANDSHAKE", self._protocol, self._device_name
                )
            finally:
                if forced_tcp:
                    os.environ.pop("MC_FORCE_TCP", None)
        if rc != 0:
            raise RuntimeError(
                f"Mooncake TransferEngine.initialize failed "
                f"(rc={rc}, host={host!r}, protocol={self._protocol!r})"
            )
        rpc_port = int(engine.get_rpc_port())
        self._engine = engine
        self._listen_port = rpc_port
        self._session_id = f"{host}:{rpc_port}"
        self._metadata = json.dumps(
            {
                "backend": _BACKEND_TAG,
                "version": 1,
                "agent_name": self._agent_name,
                "session_id": self._session_id,
                "protocol": self._protocol,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        self._executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="mx-mc-read"
        )
        if not self._atexit_registered:
            atexit.register(self.shutdown)
            self._atexit_registered = True

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError("Mooncake TransferEngine not initialized")
        return self._engine

    def _register_range(self, addr: int, nbytes: int) -> int:
        engine = self._require_engine()
        end = addr + nbytes
        with self._lock:
            for base_addr, (base_len, count) in self._registered_by_addr.items():
                if base_addr <= addr and end <= base_addr + base_len:
                    self._registered_by_addr[base_addr] = (base_len, count + 1)
                    return base_addr
            if addr in self._registered_by_addr:
                existing_len, _ = self._registered_by_addr[addr]
                raise ValueError(
                    f"Conflicting Mooncake registration at {hex(addr)}: "
                    f"existing {existing_len}B < requested {nbytes}B"
                )
            rc = engine.register_memory(addr, nbytes)
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake register_memory({hex(addr)}, {nbytes}) failed: rc={rc}"
                )
            self._registered_by_addr[addr] = (nbytes, 1)
            return addr

    def _unregister_range(self, base_addr: int) -> None:
        if self._engine is None:
            return
        with self._lock:
            entry = self._registered_by_addr.get(base_addr)
            if entry is None:
                return
            base_len, count = entry
            if count > 1:
                self._registered_by_addr[base_addr] = (base_len, count - 1)
                return
            del self._registered_by_addr[base_addr]
        try:
            self._engine.unregister_memory(base_addr)
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup
            logger.warning(
                "Mooncake unregister_memory(%s) failed: %r", hex(base_addr), exc
            )

    def _register_tensor_batch(
        self, tensors: dict[str, torch.Tensor], *, replace_descriptors: bool
    ) -> bytes:
        self._require_engine()
        validated: list[tuple[str, torch.Tensor, int]] = []
        for name, tensor in tensors.items():
            if not tensor.is_contiguous():
                raise ValueError(
                    f"Tensor {name!r} must be contiguous for Mooncake transfer"
                )
            mem_type = self._accelerator_backend.tensor_mem_type(tensor)
            validated.append((name, tensor, mem_type))

        acquired: list[tuple[str, int]] = []
        descriptors: list[TensorDescriptor] = []
        try:
            for name, tensor, mem_type in validated:
                if tensor.nbytes > 0:
                    handle = self._register_range(tensor.data_ptr(), tensor.nbytes)
                    acquired.append((name, handle))
                dev_id = (
                    int(tensor.device.index)
                    if tensor.device.index is not None
                    else (0 if tensor.device.type == "cpu" else self._device_id)
                )
                descriptors.append(
                    TensorDescriptor(
                        name=name,
                        addr=tensor.data_ptr(),
                        size=tensor.nbytes,
                        device_id=dev_id,
                        dtype=str(tensor.dtype),
                        mem_type=mem_type,
                    )
                )
        except Exception:
            for _name, handle in reversed(acquired):
                self._unregister_range(handle)
            raise

        for name, handle in acquired:
            prev = self._tensor_handles.get(name)
            self._tensor_handles[name] = handle
            if prev is not None:
                self._unregister_range(prev)
        if replace_descriptors:
            self._tensor_descriptors = descriptors
        else:
            self._tensor_descriptors.extend(descriptors)
        return self._metadata

    def register_tensors(
        self, tensors: dict[str, torch.Tensor], **_kwargs: Any
    ) -> bytes:
        return self._register_tensor_batch(tensors, replace_descriptors=True)

    def register_additional_tensors(self, tensors: dict[str, torch.Tensor]) -> bytes:
        return self._register_tensor_batch(tensors, replace_descriptors=False)

    def deregister_tensors(self, names: Iterable[str]) -> None:
        name_set = set(names)
        for name in name_set:
            handle = self._tensor_handles.pop(name, None)
            if handle is not None:
                self._unregister_range(handle)
        if name_set and self._tensor_descriptors:
            self._tensor_descriptors = [
                d for d in self._tensor_descriptors if d.name not in name_set
            ]

    def register_dram_buffer(self, buffer: torch.Tensor) -> tuple[int, int]:
        self._require_engine()
        if (
            buffer.device.type != "cpu"
            or buffer.dtype != torch.uint8
            or not buffer.is_contiguous()
        ):
            raise RuntimeError(
                "Mooncake DRAM buffer must be a contiguous CPU uint8 tensor"
            )
        if buffer.nbytes == 0:
            return (0, 0)
        base_addr = self._register_range(buffer.data_ptr(), buffer.nbytes)
        return (base_addr, buffer.nbytes)

    def deregister_memory(self, registered: Any) -> None:
        if isinstance(registered, tuple) and len(registered) == 2 and registered[1] > 0:
            self._unregister_range(registered[0])

    def add_remote_agent(self, source_metadata: bytes) -> str:
        self._require_engine()
        agent_name, session_id = _decode_peer_metadata(source_metadata)
        self._remote_sessions[agent_name] = session_id
        return agent_name

    def _retry(self, fn: Callable[[], int], label: str) -> None:
        last_err: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                rc = fn()
                if rc == 0:
                    return
                last_err = RuntimeError(f"{label} failed with rc={rc}")
            except Exception as exc:  # noqa: BLE001 - retry transient transport error
                last_err = exc
            if attempt < self._max_retries:
                time.sleep(_RETRY_BACKOFF_SECS * attempt)
        raise RuntimeError(
            f"Mooncake read failed after {self._max_retries} attempt(s): {last_err}"
        ) from last_err

    def _run_read(
        self, remote_session_id: str, ranges: list[tuple[int, int, int, int]]
    ) -> tuple[int, int]:
        engine = self._require_engine()
        split = _split_ranges(ranges, self._chunk_bytes)
        use_batch = hasattr(engine, "batch_transfer_sync_read")
        total_bytes = sum(r[2] for r in split)
        if use_batch and self._chunk_bytes <= 0:
            self._retry(
                lambda: engine.batch_transfer_sync_read(
                    remote_session_id,
                    [r[1] for r in split],
                    [r[0] for r in split],
                    [r[2] for r in split],
                ),
                f"batch_transfer_sync_read({remote_session_id})",
            )
            return total_bytes, len(split)
        for ra, la, nb, _dev in split:
            if use_batch:
                self._retry(
                    lambda ra=ra, la=la, nb=nb: engine.batch_transfer_sync_read(
                        remote_session_id, [la], [ra], [nb]
                    ),
                    f"batch_transfer_sync_read({remote_session_id}, {nb})",
                )
            else:
                self._retry(
                    lambda ra=ra, la=la, nb=nb: engine.transfer_sync_read(
                        remote_session_id, la, ra, nb
                    ),
                    f"transfer_sync_read({remote_session_id}, {nb})",
                )
        return total_bytes, len(split)

    def execute_read_batch(
        self,
        remote_agent_name: str,
        ranges: list[tuple[int, int, int, int]],
        mem_type: str | None = None,
        timeout_seconds: float | None = None,
        local_mem_type: str | None = None,
    ) -> tuple[int, int, float]:
        posted = self.post_read_batch(
            remote_agent_name, ranges, mem_type=mem_type, local_mem_type=local_mem_type
        )
        return (
            (0, 0, 0.0)
            if posted is None
            else self.await_read_batches([posted], timeout_seconds)
        )

    def post_read_batch(
        self,
        remote_agent_name: str,
        ranges: list[tuple[int, int, int, int]],
        mem_type: str | None = None,
        local_mem_type: str | None = None,
    ) -> _PostedRead | None:
        del mem_type, local_mem_type
        self._require_engine()
        with self._lock:
            self._timed_out_futures = [f for f in self._timed_out_futures if not f.done()]
            if self._timed_out_futures:
                raise RuntimeError(
                    "Cannot post new Mooncake READ while a timed-out read is still in flight"
                )
        active = [r for r in ranges if r[2] > 0]
        if not active:
            return None
        remote_session_id = self._remote_sessions.get(remote_agent_name)
        if remote_session_id is None:
            raise KeyError(
                f"No remote Mooncake agent registered for {remote_agent_name!r}"
            )
        assert self._executor is not None
        return _PostedRead(
            future=self._executor.submit(self._run_read, remote_session_id, active),
            posted_at=time.perf_counter(),
        )

    def await_read_batches(
        self,
        posted: list[_PostedRead | None],
        timeout_seconds: float | None = None,
    ) -> tuple[int, int, float]:
        batches = [p for p in posted if p is not None]
        if not batches:
            return 0, 0, 0.0
        deadline = (
            None
            if timeout_seconds is None
            else time.perf_counter() + float(timeout_seconds)
        )
        total_bytes, total_reads, first_err = 0, 0, None
        timed_out = False
        for batch in batches:
            if timed_out:
                batch.future.cancel()
                if not batch.future.done():
                    with self._lock:
                        self._timed_out_futures.append(batch.future)
                continue
            remaining = (
                None if deadline is None else max(0.0, deadline - time.perf_counter())
            )
            try:
                moved, count = batch.future.result(timeout=remaining)
                total_bytes += moved
                total_reads += count
            except (TimeoutError, FuturesTimeoutError) as exc:
                timed_out = True
                batch.future.cancel()
                if not batch.future.done():
                    with self._lock:
                        self._timed_out_futures.append(batch.future)
                if first_err is None:
                    first_err = TimeoutError(
                        "Mooncake READ timed out; background read completion is "
                        "unknown and destination buffers may still be written"
                    )
                    first_err.__cause__ = exc
            except Exception as exc:  # noqa: BLE001 - drain all futures before raising
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        return (
            total_bytes,
            total_reads,
            time.perf_counter() - min(p.posted_at for p in batches),
        )

    def shutdown(self) -> None:
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            addrs = list(self._registered_by_addr)
            self._registered_by_addr.clear()
            self._timed_out_futures.clear()
        if self._engine is not None:
            for addr in addrs:
                try:
                    self._engine.unregister_memory(addr)
                except Exception as exc:  # noqa: BLE001 - best-effort shutdown
                    logger.debug(
                        "Mooncake unregister_memory(%s) failed: %r", hex(addr), exc
                    )
        self._engine = None
        self._tensor_handles.clear()
        self._tensor_descriptors.clear()
        self._remote_sessions.clear()
        self._metadata = b""
        self._session_id = ""
        self._listen_port = self._requested_port
