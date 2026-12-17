# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progressive layer/chunk streaming and two-tier topology-aware tree fan-out.

Eliminates whole-model store-and-forward stalls during concurrent cold start:
- The elected donor publishes an INITIALIZING P2P endpoint immediately, reads
  checkpoint weights layer-by-layer (with pinned host `pread` staging), runs
  post-load quantization processing per completed module, registers newly ready
  tensors incrementally with NIXL, and publishes bounded byte-slice chunks
  (sub-slicing oversized contiguous tables such as multi-tens-of-GiB DRAM Engram
  tables into `MX_P2P_STREAM_CHUNK_BYTES` ranges).
- Followers prepare dummy target layouts and register their own NIXL destination
  buffers in parallel with the donor's first disk read, publish their own
  INITIALIZING relay endpoints, attach in a bounded-fanout two-tier tree
  (at most one cross-host gateway child per remote host while intra-node peers
  attach locally with `fanout = MX_P2P_STREAM_TREE_FANOUT`), pull chunks via
  one-sided NIXL RDMA READs, and immediately expose each completed chunk to
  their downstream children.
"""

from __future__ import annotations

import json
import logging
import struct
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import inspect
from threading import Condition
from typing import TYPE_CHECKING, Any

import grpc
import torch

from . import envs, p2p_pb2
from .metadata.payload import accelerators_compatible
from .nixl_transfer import NIXL_DRAM_MEM_TYPE, NIXL_VRAM_MEM_TYPE

if TYPE_CHECKING:
    from .accelerators import AcceleratorBackend
    from .load_strategy.context import LoadContext
    from .nixl_transfer import NixlTransferManager

logger = logging.getLogger("modelexpress.streaming_fanout")

STREAM_SERVICE_NAME = "model_express.p2p.TensorStreamService"
_STREAM_SLOT_TTL_S = 300.0
_REMOTE_GATEWAY_RELAX_S = 3.0
_MAX_SERVER_WAIT_CHUNK_S = 10.0
_HEADER_LEN = struct.Struct(">I")


def _remaining_budget(deadline: float, stage: str) -> float:
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError(f"Streaming cold-start deadline expired during {stage}")
    return rem


def _call_with_optional_timeout(fn: Callable[..., Any], *args: Any, timeout: float, **kwargs: Any) -> Any:
    side_eff = getattr(fn, "side_effect", None)
    sig_fn = side_eff if callable(side_eff) else fn
    try:
        params = inspect.signature(sig_fn).parameters
        accepts_timeout = "timeout" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_timeout = True
    if accepts_timeout:
        return fn(*args, timeout=timeout, **kwargs)
    return fn(*args, **kwargs)


@dataclass(slots=True)
class TensorByteSlice:
    """One contiguous byte sub-range of a registered VRAM or DRAM tensor."""

    name: str
    addr: int
    byte_offset: int
    length: int
    full_tensor_size: int
    device_id: int
    dtype: str
    mem_type: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorByteSlice:
        return cls(
            name=str(data["name"]),
            addr=int(data["addr"]),
            byte_offset=int(data["byte_offset"]),
            length=int(data["length"]),
            full_tensor_size=int(data["full_tensor_size"]),
            device_id=int(data["device_id"]),
            dtype=str(data["dtype"]),
            mem_type=int(data["mem_type"]),
        )


@dataclass(slots=True)
class StreamChunkRecord:
    """One published streaming chunk on a donor or relay worker."""

    chunk_index: int
    slices: list[TensorByteSlice]
    source_metadata: bytes
    is_final: bool = False


@dataclass(slots=True)
class _StreamSlotLease:
    lease_id: str
    follower_worker_id: str
    follower_host: str
    expires_at: float


def slice_tensors_into_chunks(
    tensors: Mapping[str, torch.Tensor],
    device_id: int,
    accelerator_backend: AcceleratorBackend,
    chunk_bytes: int,
) -> list[list[TensorByteSlice]]:
    """Pack small tensors and sub-slice oversized tensors into `<= chunk_bytes` chunks."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    chunks: list[list[TensorByteSlice]] = []
    current: list[TensorByteSlice] = []
    current_bytes = 0

    for name, tensor in tensors.items():
        mem_type = accelerator_backend.tensor_mem_type(tensor)
        nixl_dev = 0 if mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM else device_id
        full_size = tensor.numel() * tensor.element_size()
        base_addr = tensor.data_ptr()
        dtype_str = str(tensor.dtype)

        if full_size == 0:
            current.append(
                TensorByteSlice(
                    name=name,
                    addr=base_addr,
                    byte_offset=0,
                    length=0,
                    full_tensor_size=0,
                    device_id=nixl_dev,
                    dtype=dtype_str,
                    mem_type=mem_type,
                )
            )
            continue

        if full_size <= chunk_bytes:
            if current and current_bytes + full_size > chunk_bytes:
                chunks.append(current)
                current = []
                current_bytes = 0
            current.append(
                TensorByteSlice(
                    name=name,
                    addr=base_addr,
                    byte_offset=0,
                    length=full_size,
                    full_tensor_size=full_size,
                    device_id=nixl_dev,
                    dtype=dtype_str,
                    mem_type=mem_type,
                )
            )
            current_bytes += full_size
        else:
            if current:
                chunks.append(current)
                current = []
                current_bytes = 0
            offset = 0
            while offset < full_size:
                part_len = min(chunk_bytes, full_size - offset)
                chunks.append(
                    [
                        TensorByteSlice(
                            name=name,
                            addr=base_addr + offset,
                            byte_offset=offset,
                            length=part_len,
                            full_tensor_size=full_size,
                            device_id=nixl_dev,
                            dtype=dtype_str,
                            mem_type=mem_type,
                        )
                    ]
                )
                offset += part_len

    if current:
        chunks.append(current)
    return chunks


def _pack_frame(meta: Mapping[str, Any], blob: bytes = b"") -> bytes:
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return _HEADER_LEN.pack(len(header)) + header + blob


def _unpack_frame(raw: bytes) -> tuple[dict[str, Any], bytes]:
    if len(raw) < _HEADER_LEN.size:
        raise ValueError("Truncated TensorStreamService frame")
    (header_len,) = _HEADER_LEN.unpack_from(raw, 0)
    end = _HEADER_LEN.size + header_len
    if end > len(raw):
        raise ValueError("Corrupt TensorStreamService frame header length")
    meta = json.loads(raw[_HEADER_LEN.size : end].decode("utf-8"))
    return meta, raw[end:]


class TensorStreamHub:
    """Thread-safe streaming chunk publisher and bounded tree-fanout coordinator."""

    def __init__(
        self,
        *,
        worker_id: str,
        local_host: str,
        agent_name: str,
        metadata_endpoint: str,
        max_children: int | None = None,
        slot_ttl_s: float = _STREAM_SLOT_TTL_S,
        is_root: bool = True,
    ) -> None:
        self.worker_id = worker_id
        self.local_host = local_host
        self.agent_name = agent_name
        self.metadata_endpoint = metadata_endpoint
        self.max_children = (
            max_children
            if max_children is not None
            else envs.MX_P2P_STREAM_TREE_FANOUT
        )
        self.slot_ttl_s = slot_ttl_s
        self._is_root = is_root
        self._cond = Condition()
        self._mx_source_id: str | None = None
        self._upstream_chain: tuple[str, ...] = ()
        self._accepting = True
        self._chunks: list[StreamChunkRecord] = []
        self._complete = False
        self._aborted_error: str | None = None
        self._slots: dict[str, _StreamSlotLease] = {}

    def wake_waiters(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def ping_status(
        self, *, mx_source_id: str = "", worker_id: str | None = None
    ) -> dict[str, Any]:
        with self._cond:
            mismatch = self._validate_identity_locked(mx_source_id, worker_id)
            if mismatch is not None:
                return {"ok": False, "reason": mismatch}
            return {
                "ok": True,
                "accepting": self._accepting and self._aborted_error is None,
                "aborted": self._aborted_error is not None,
                "complete": self._complete,
                "chunks_published": len(self._chunks),
                "root_attached": self._is_root or bool(self._upstream_chain),
            }

    def set_mx_source_id(self, mx_source_id: str) -> None:
        with self._cond:
            self._mx_source_id = mx_source_id
            self._cond.notify_all()

    def set_upstream_chain(self, upstream_chain: tuple[str, ...]) -> None:
        with self._cond:
            self._upstream_chain = tuple(upstream_chain)

    @property
    def chunks_published(self) -> int:
        with self._cond:
            return len(self._chunks)

    @property
    def is_complete(self) -> bool:
        with self._cond:
            return self._complete

    def publish_chunk(
        self,
        slices: list[TensorByteSlice],
        source_metadata: bytes,
        *,
        is_final: bool = False,
    ) -> int:
        with self._cond:
            if self._aborted_error is not None:
                raise RuntimeError(f"Stream already aborted: {self._aborted_error}")
            if self._complete:
                raise RuntimeError("Cannot publish chunk after final chunk")
            idx = len(self._chunks)
            self._chunks.append(
                StreamChunkRecord(
                    chunk_index=idx,
                    slices=list(slices),
                    source_metadata=source_metadata,
                    is_final=is_final,
                )
            )
            if is_final:
                self._complete = True
            self._cond.notify_all()
            return idx

    def abort(self, error_message: str) -> None:
        with self._cond:
            if self._aborted_error is None:
                self._aborted_error = error_message or "upstream stream aborted"
            self._accepting = False
            self._cond.notify_all()

    def _drop_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [
            lid for lid, slot in self._slots.items() if slot.expires_at <= now
        ]
        for lid in expired:
            self._slots.pop(lid, None)
        if expired:
            self._cond.notify_all()

    def _validate_identity_locked(
        self, mx_source_id: str, worker_id: str | None
    ) -> str | None:
        if self._mx_source_id and mx_source_id and mx_source_id != self._mx_source_id:
            return (
                f"mx_source_id mismatch: expected {self._mx_source_id}, "
                f"got {mx_source_id}"
            )
        if worker_id and self.worker_id and worker_id != self.worker_id:
            return f"worker_id mismatch: expected {self.worker_id}, got {worker_id}"
        return None

    def acquire_slot(
        self,
        *,
        mx_source_id: str,
        worker_id: str | None,
        follower_worker_id: str,
        follower_host: str,
        allow_duplicate_remote_host: bool = False,
    ) -> dict[str, Any]:
        with self._cond:
            self._drop_expired_locked()
            mismatch = self._validate_identity_locked(mx_source_id, worker_id)
            if mismatch is not None:
                return {"accepted": False, "reason": mismatch}
            if not self._accepting or self._aborted_error is not None:
                return {
                    "accepted": False,
                    "reason": self._aborted_error or "source is draining",
                    "stream_aborted": self._aborted_error is not None,
                }
            if not self._is_root and not self._upstream_chain:
                return {
                    "accepted": False,
                    "reason": "relay_not_attached_to_upstream",
                    "stream_aborted": False,
                }
            if follower_worker_id and (
                follower_worker_id == self.worker_id
                or follower_worker_id in self._upstream_chain
            ):
                return {"accepted": False, "reason": "cycle_detected"}

            # Reuse existing slot if the same follower re-dials.
            for slot in self._slots.values():
                if follower_worker_id and slot.follower_worker_id == follower_worker_id:
                    slot.expires_at = time.monotonic() + self.slot_ttl_s
                    return self._slot_accepted_dict_locked(slot.lease_id)

            if len(self._slots) >= self.max_children:
                return {
                    "accepted": False,
                    "reason": "fanout_full",
                    "active_children": len(self._slots),
                    "max_children": self.max_children,
                }

            # Two-tier topology gateway policy: cap at 1 direct child per remote
            # host unless the follower has waited past the relaxation window so
            # co-located siblings form an intra-node subtree under their gateway.
            is_remote = bool(
                follower_host and self.local_host and follower_host != self.local_host
            )
            if is_remote and not allow_duplicate_remote_host:
                if any(
                    s.follower_host == follower_host for s in self._slots.values()
                ):
                    return {
                        "accepted": False,
                        "reason": "remote_host_already_has_gateway",
                        "active_children": len(self._slots),
                        "max_children": self.max_children,
                    }

            lease_id = uuid.uuid4().hex
            self._slots[lease_id] = _StreamSlotLease(
                lease_id=lease_id,
                follower_worker_id=follower_worker_id,
                follower_host=follower_host,
                expires_at=time.monotonic() + self.slot_ttl_s,
            )
            return self._slot_accepted_dict_locked(lease_id)

    def _slot_accepted_dict_locked(self, lease_id: str) -> dict[str, Any]:
        return {
            "accepted": True,
            "slot_lease_id": lease_id,
            "active_children": len(self._slots),
            "max_children": self.max_children,
            "chunks_published": len(self._chunks),
            "stream_complete": self._complete,
            "stream_aborted": False,
            "agent_name": self.agent_name,
            "metadata_endpoint": self.metadata_endpoint,
            "upstream_chain": [*self._upstream_chain, self.worker_id],
        }

    def release_slot(self, slot_lease_id: str) -> bool:
        with self._cond:
            self._drop_expired_locked()
            removed = self._slots.pop(slot_lease_id, None) is not None
            if removed:
                self._cond.notify_all()
            return removed

    def drain_slots(self, timeout_s: float) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            self._accepting = False
            while True:
                self._drop_expired_locked()
                if not self._slots:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._accepting = True
                    self._cond.notify_all()
                    raise TimeoutError(
                        f"Timed out waiting for {len(self._slots)} streaming children"
                    )
                next_exp = min(s.expires_at for s in self._slots.values()) - time.monotonic()
                self._cond.wait(timeout=min(remaining, max(0.01, next_exp)))

    def wait_chunk(
        self,
        *,
        mx_source_id: str,
        worker_id: str | None,
        chunk_index: int,
        wait_timeout_s: float,
        slot_lease_id: str = "",
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        capped_wait = min(_MAX_SERVER_WAIT_CHUNK_S, max(0.0, wait_timeout_s))
        deadline = time.monotonic() + capped_wait
        with self._cond:
            mismatch = self._validate_identity_locked(mx_source_id, worker_id)
            if mismatch is not None:
                return (
                    {
                        "ready": False,
                        "aborted": True,
                        "error_message": mismatch,
                        "chunk_index": chunk_index,
                    },
                    b"",
                )
            self._drop_expired_locked()
            slot = self._slots.get(slot_lease_id) if slot_lease_id else None
            if slot is None:
                return (
                    {
                        "ready": False,
                        "aborted": True,
                        "error_message": "stream slot lease is missing or expired",
                        "chunk_index": chunk_index,
                    },
                    b"",
                )
            slot.expires_at = time.monotonic() + self.slot_ttl_s

            while True:
                if cancel_check is not None and cancel_check():
                    return (
                        {
                            "ready": False,
                            "aborted": False,
                            "cancelled": True,
                            "is_final": False,
                            "chunk_index": chunk_index,
                        },
                        b"",
                    )
                if self._aborted_error is not None:
                    return (
                        {
                            "ready": False,
                            "aborted": True,
                            "error_message": self._aborted_error,
                            "chunk_index": chunk_index,
                        },
                        b"",
                    )
                if chunk_index < len(self._chunks):
                    rec = self._chunks[chunk_index]
                    return (
                        {
                            "ready": True,
                            "aborted": False,
                            "is_final": rec.is_final,
                            "chunk_index": rec.chunk_index,
                            "agent_name": self.agent_name,
                            "slices": [s.to_dict() for s in rec.slices],
                        },
                        rec.source_metadata,
                    )
                if self._complete:
                    return (
                        {
                            "ready": False,
                            "aborted": True,
                            "error_message": (
                                f"chunk_index {chunk_index} out of range "
                                f"(stream completed at {len(self._chunks)} chunks)"
                            ),
                            "chunk_index": chunk_index,
                        },
                        b"",
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return (
                        {
                            "ready": False,
                            "aborted": False,
                            "is_final": False,
                            "chunk_index": chunk_index,
                        },
                        b"",
                    )
                self._cond.wait(timeout=remaining)


def build_tensor_stream_generic_handler(hub: TensorStreamHub) -> grpc.GenericRpcHandler:
    """Build a gRPC GenericRpcHandler attaching TensorStreamService to WorkerGrpcServer."""

    def _acquire(raw_req: bytes, _context) -> bytes:
        req, _ = _unpack_frame(raw_req)
        resp = hub.acquire_slot(
            mx_source_id=str(req.get("mx_source_id", "")),
            worker_id=req.get("worker_id"),
            follower_worker_id=str(req.get("follower_worker_id", "")),
            follower_host=str(req.get("follower_host", "")),
            allow_duplicate_remote_host=bool(
                req.get("allow_duplicate_remote_host", False)
            ),
        )
        return _pack_frame(resp)

    def _release(raw_req: bytes, _context) -> bytes:
        req, _ = _unpack_frame(raw_req)
        released = hub.release_slot(str(req.get("slot_lease_id", "")))
        return _pack_frame({"released": released})

    def _wait_chunk(raw_req: bytes, rpc_context) -> bytes:
        req, _ = _unpack_frame(raw_req)
        req_wait_s = min(
            _MAX_SERVER_WAIT_CHUNK_S,
            max(0.0, float(req.get("wait_timeout_ms", 5000)) / 1000.0),
        )
        time_rem_fn = getattr(rpc_context, "time_remaining", None)
        if callable(time_rem_fn):
            try:
                rpc_rem = time_rem_fn()
                if rpc_rem is not None:
                    req_wait_s = min(req_wait_s, max(0.0, float(rpc_rem)))
            except Exception:
                pass
        add_cb = getattr(rpc_context, "add_callback", None)
        if callable(add_cb):
            try:
                add_cb(hub.wake_waiters)
            except Exception:
                pass
        is_active = getattr(rpc_context, "is_active", None)
        cancel_check = (
            (lambda: not bool(is_active())) if callable(is_active) else None
        )
        meta, blob = hub.wait_chunk(
            mx_source_id=str(req.get("mx_source_id", "")),
            worker_id=req.get("worker_id"),
            chunk_index=int(req["chunk_index"]),
            wait_timeout_s=req_wait_s,
            slot_lease_id=str(req.get("slot_lease_id", "")),
            cancel_check=cancel_check,
        )
        return _pack_frame(meta, blob)

    def _ping(raw_req: bytes, _context) -> bytes:
        req, _ = _unpack_frame(raw_req)
        return _pack_frame(
            hub.ping_status(
                mx_source_id=str(req.get("mx_source_id", "")),
                worker_id=req.get("worker_id"),
            )
        )

    return grpc.method_handlers_generic_handler(
        STREAM_SERVICE_NAME,
        {
            "AcquireSlot": grpc.unary_unary_rpc_method_handler(_acquire),
            "ReleaseSlot": grpc.unary_unary_rpc_method_handler(_release),
            "WaitChunk": grpc.unary_unary_rpc_method_handler(_wait_chunk),
            "PingStream": grpc.unary_unary_rpc_method_handler(_ping),
        },
    )


class TensorStreamClient:
    """gRPC client for `model_express.p2p.TensorStreamService` on a peer worker."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._channel = grpc.insecure_channel(
            endpoint,
            options=[
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ("grpc.max_send_message_length", 16 * 1024 * 1024),
            ],
        )
        self._acquire_rpc = self._channel.unary_unary(
            f"/{STREAM_SERVICE_NAME}/AcquireSlot"
        )
        self._release_rpc = self._channel.unary_unary(
            f"/{STREAM_SERVICE_NAME}/ReleaseSlot"
        )
        self._wait_rpc = self._channel.unary_unary(
            f"/{STREAM_SERVICE_NAME}/WaitChunk"
        )
        self._ping_rpc = self._channel.unary_unary(
            f"/{STREAM_SERVICE_NAME}/PingStream"
        )

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> TensorStreamClient:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def acquire_slot(
        self,
        *,
        mx_source_id: str,
        worker_id: str,
        follower_worker_id: str,
        follower_host: str,
        allow_duplicate_remote_host: bool = False,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        raw = self._acquire_rpc(
            _pack_frame(
                {
                    "mx_source_id": mx_source_id,
                    "worker_id": worker_id or None,
                    "follower_worker_id": follower_worker_id,
                    "follower_host": follower_host,
                    "allow_duplicate_remote_host": allow_duplicate_remote_host,
                }
            ),
            timeout=timeout,
        )
        meta, _ = _unpack_frame(raw)
        return meta

    def release_slot(self, slot_lease_id: str, timeout: float = 5.0) -> None:
        if not slot_lease_id:
            return
        try:
            self._release_rpc(
                _pack_frame({"slot_lease_id": slot_lease_id}), timeout=timeout
            )
        except grpc.RpcError:
            pass

    def wait_chunk(
        self,
        *,
        mx_source_id: str,
        worker_id: str,
        chunk_index: int,
        slot_lease_id: str = "",
        wait_timeout_ms: int = 5000,
        rpc_timeout: float = 15.0,
    ) -> tuple[dict[str, Any], bytes]:
        raw = self._wait_rpc(
            _pack_frame(
                {
                    "mx_source_id": mx_source_id,
                    "worker_id": worker_id or None,
                    "chunk_index": chunk_index,
                    "slot_lease_id": slot_lease_id,
                    "wait_timeout_ms": wait_timeout_ms,
                }
            ),
            timeout=rpc_timeout,
        )
        return _unpack_frame(raw)

    def ping(
        self,
        *,
        mx_source_id: str = "",
        worker_id: str = "",
        timeout: float = 2.0,
    ) -> dict[str, Any]:
        raw = self._ping_rpc(
            _pack_frame(
                {
                    "mx_source_id": mx_source_id,
                    "worker_id": worker_id or None,
                }
            ),
            timeout=timeout,
        )
        meta, _ = _unpack_frame(raw)
        return meta


def endpoint_host(endpoint: str) -> str:
    """Extract the host component of `host:port` or `[ipv6]:port`."""
    if not endpoint:
        return ""
    if endpoint.startswith("["):
        end = endpoint.find("]")
        return endpoint[1:end] if end != -1 else endpoint
    host, _, _port = endpoint.rpartition(":")
    return host or endpoint


@dataclass(slots=True)
class _StreamParentSession:
    client: TensorStreamClient
    mx_source_id: str
    worker_id: str
    endpoint: str
    slot_lease_id: str
    agent_name: str
    upstream_chain: tuple[str, ...]

    def close(self) -> None:
        try:
            self.client.release_slot(self.slot_lease_id, timeout=2.0)
        finally:
            self.client.close()


def select_and_acquire_stream_parent(
    ctx: LoadContext,
    *,
    local_host: str,
    excluded_workers: set[str],
    deadline: float,
) -> _StreamParentSession:
    """Select an INITIALIZING or READY upstream parent in the two-tier tree and acquire a slot."""
    started = time.monotonic()
    identity = ctx.p2p_source_identity or ctx.identity
    target_accel = ctx.accelerator_backend.name

    def _try_attach(
        inst: p2p_pb2.SourceInstanceRef,
        w: p2p_pb2.WorkerMetadata,
        allow_dup_remote: bool,
    ) -> _StreamParentSession | None:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return None
        client = TensorStreamClient(w.worker_grpc_endpoint)
        try:
            reply = client.acquire_slot(
                mx_source_id=inst.mx_source_id,
                worker_id=inst.worker_id,
                follower_worker_id=ctx.worker_id,
                follower_host=local_host,
                allow_duplicate_remote_host=allow_dup_remote,
                timeout=min(5.0, rem),
            )
        except grpc.RpcError as rpc_err:
            client.close()
            # Legacy source without TensorStreamService: signal caller if READY.
            if (
                rpc_err.code() == grpc.StatusCode.UNIMPLEMENTED
                and w.status == p2p_pb2.SOURCE_STATUS_READY
            ):
                raise NotImplementedError(
                    f"Peer {inst.worker_id} does not implement TensorStreamService"
                ) from rpc_err
            return None
        except Exception:
            client.close()
            return None

        if not reply.get("accepted"):
            client.close()
            if reply.get("stream_aborted"):
                excluded_workers.add(inst.worker_id)
            return None

        chain = tuple(str(x) for x in reply.get("upstream_chain", ()))
        logger.info(
            "[Worker %d] Attached to streaming parent %s at %s "
            "(same_host=%s, chunks_published=%s, depth=%d)",
            ctx.global_rank,
            inst.worker_id,
            w.worker_grpc_endpoint,
            endpoint_host(w.worker_grpc_endpoint) == local_host,
            reply.get("chunks_published", 0),
            len(chain),
        )
        return _StreamParentSession(
            client=client,
            mx_source_id=inst.mx_source_id,
            worker_id=inst.worker_id,
            endpoint=w.worker_grpc_endpoint,
            slot_lease_id=str(reply["slot_lease_id"]),
            agent_name=str(reply.get("agent_name") or w.agent_name),
            upstream_chain=chain,
        )

    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        elapsed = time.monotonic() - started
        allow_dup_remote = elapsed >= _REMOTE_GATEWAY_RELAX_S
        try:
            resp = _call_with_optional_timeout(
                ctx.mx_client.list_sources,
                identity=identity,
                timeout=min(10.0, rem),
            )
            instances = [
                inst
                for inst in resp.instances
                if inst.worker_rank == ctx.worker_rank
                and inst.worker_id != ctx.worker_id
                and inst.worker_id not in excluded_workers
                and accelerators_compatible(
                    target_accel,
                    inst.accelerator,
                    mx_source_type=ctx.identity.mx_source_type,
                    quantization=ctx.identity.quantization,
                    dtype=ctx.identity.dtype,
                )
            ]
        except Exception as exc:
            logger.debug(
                "[Worker %d] Streaming parent list_sources error: %s",
                ctx.global_rank,
                exc,
            )
            instances = []

        same_host_init: list[tuple[p2p_pb2.SourceInstanceRef, p2p_pb2.WorkerMetadata]] = []
        remote_peers: list[tuple[p2p_pb2.SourceInstanceRef, p2p_pb2.WorkerMetadata]] = []

        for inst in instances:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                meta_resp = _call_with_optional_timeout(
                    ctx.mx_client.get_metadata,
                    mx_source_id=inst.mx_source_id,
                    worker_id=inst.worker_id,
                    timeout=min(5.0, rem),
                )
            except Exception:
                continue
            if not meta_resp.found:
                continue
            w = meta_resp.worker
            if (
                w.status == p2p_pb2.SOURCE_STATUS_STALE
                or not w.worker_grpc_endpoint
                or not accelerators_compatible(
                    target_accel,
                    w.accelerator,
                    mx_source_type=ctx.identity.mx_source_type,
                    quantization=ctx.identity.quantization,
                    dtype=ctx.identity.dtype,
                    defer_unknown=False,
                )
            ):
                continue
            peer_host = endpoint_host(w.worker_grpc_endpoint)
            if local_host and peer_host == local_host:
                if w.status == p2p_pb2.SOURCE_STATUS_READY:
                    attached = _try_attach(inst, w, allow_dup_remote)
                    if attached is not None:
                        return attached
                else:
                    same_host_init.append((inst, w))
            else:
                remote_peers.append((inst, w))

        same_host_init.sort(key=lambda item: item[0].worker_id)
        remote_peers.sort(
            key=lambda item: (
                0 if item[1].status == p2p_pb2.SOURCE_STATUS_READY else 1,
                item[0].worker_id,
            )
        )

        for inst, w in (*same_host_init, *remote_peers):
            if time.monotonic() >= deadline:
                break
            attached = _try_attach(inst, w, allow_dup_remote)
            if attached is not None:
                return attached

        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.15, rem))

    raise TimeoutError("Timed out waiting to attach to a streaming cold-start parent")


def pull_and_relay_stream_chunks(
    ctx: LoadContext,
    *,
    nixl_manager: NixlTransferManager,
    local_tensors: Mapping[str, torch.Tensor],
    relay_hub: TensorStreamHub | None,
    local_host: str,
    timeout_s: float,
) -> tuple[int, int, float]:
    """Pull progressive chunks from an upstream tree parent via NIXL RDMA READ
    and immediately relay each completed chunk to downstream children."""
    start_time = time.perf_counter()
    deadline = time.monotonic() + timeout_s
    excluded_workers: set[str] = set()
    next_chunk_index = 0
    total_bytes = 0
    covered_ranges: dict[str, list[tuple[int, int]]] = {}

    parent: _StreamParentSession | None = None
    last_source_metadata = b""
    remote_agent_name: str | None = None

    def _drop_current_parent() -> None:
        nonlocal parent, remote_agent_name, last_source_metadata
        if remote_agent_name is not None:
            try:
                nixl_manager.remove_remote_agent(remote_agent_name)
            except Exception:
                pass
            remote_agent_name = None
        last_source_metadata = b""
        if relay_hub is not None:
            relay_hub.set_upstream_chain(())
        if parent is not None:
            excluded_workers.add(parent.worker_id)
            parent.close()
            parent = None

    try:
        while True:
            _remaining_budget(deadline, f"chunk({next_chunk_index})")
            if parent is None:
                if relay_hub is not None:
                    relay_hub.set_upstream_chain(())
                parent = select_and_acquire_stream_parent(
                    ctx,
                    local_host=local_host,
                    excluded_workers=excluded_workers,
                    deadline=deadline,
                )
                if relay_hub is not None:
                    relay_hub.set_upstream_chain(parent.upstream_chain)
                last_source_metadata = b""
                remote_agent_name = None

            try:
                rem = _remaining_budget(deadline, f"wait_chunk({next_chunk_index})")
                wait_ms = max(1, int(min(5000.0, rem * 1000.0)))
                rpc_budget = min(rem, wait_ms / 1000.0 + 5.0)
                meta, source_metadata = parent.client.wait_chunk(
                    mx_source_id=parent.mx_source_id,
                    worker_id=parent.worker_id,
                    chunk_index=next_chunk_index,
                    slot_lease_id=parent.slot_lease_id,
                    wait_timeout_ms=wait_ms,
                    rpc_timeout=rpc_budget,
                )
            except TimeoutError:
                raise
            except Exception as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Streaming cold-start RDMA timed out at chunk {next_chunk_index}"
                    ) from exc
                logger.warning(
                    "[Worker %d] Lost streaming parent %s at chunk %d (%s); re-parenting",
                    ctx.global_rank,
                    parent.worker_id,
                    next_chunk_index,
                    exc,
                )
                _drop_current_parent()
                continue

            if meta.get("aborted"):
                logger.warning(
                    "[Worker %d] Streaming parent %s aborted at chunk %d (%s); re-parenting",
                    ctx.global_rank,
                    parent.worker_id,
                    next_chunk_index,
                    meta.get("error_message"),
                )
                _drop_current_parent()
                continue

            if not meta.get("ready"):
                continue

            slices = [TensorByteSlice.from_dict(d) for d in meta.get("slices", ())]
            is_final = bool(meta.get("is_final", False))

            grouped_ranges: dict[
                tuple[str, str], list[tuple[int, int, int, int]]
            ] = {}
            local_relay_slices: list[TensorByteSlice] = []
            chunk_covered: list[tuple[str, tuple[int, int]]] = []

            for sl in slices:
                local_t = local_tensors.get(sl.name)
                if local_t is None:
                    # Target-derived tensors (e.g. mHC broadcast weights built in
                    # after_rdma_receive) may exist on the donor before the target
                    # derives them; _verify_full_tensor_coverage still enforces
                    # that 100% of local_tensors are covered.
                    continue
                local_full_size = local_t.numel() * local_t.element_size()
                if local_full_size != sl.full_tensor_size:
                    raise RuntimeError(
                        f"Streaming tensor {sl.name!r} size mismatch: "
                        f"source={sl.full_tensor_size}, local={local_full_size}"
                    )
                if str(local_t.dtype) != sl.dtype:
                    raise RuntimeError(
                        f"Streaming tensor {sl.name!r} dtype mismatch: "
                        f"source={sl.dtype}, local={local_t.dtype}"
                    )
                if (
                    sl.byte_offset < 0
                    or sl.length < 0
                    or sl.byte_offset > local_full_size
                    or sl.length > local_full_size - sl.byte_offset
                ):
                    raise RuntimeError(
                        f"Streaming slice [{sl.byte_offset}, {sl.byte_offset + sl.length}) "
                        f"is out of bounds for tensor {sl.name!r} size {local_full_size}"
                    )
                local_mem_enum = ctx.accelerator_backend.tensor_mem_type(local_t)
                local_nixl_dev = (
                    0
                    if local_mem_enum == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
                    else ctx.device_id
                )
                local_slice_addr = local_t.data_ptr() + sl.byte_offset
                if sl.length > 0:
                    r_mem = (
                        NIXL_DRAM_MEM_TYPE
                        if sl.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
                        else NIXL_VRAM_MEM_TYPE
                    )
                    l_mem = (
                        NIXL_DRAM_MEM_TYPE
                        if local_mem_enum == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
                        else NIXL_VRAM_MEM_TYPE
                    )
                    grouped_ranges.setdefault((r_mem, l_mem), []).append(
                        (sl.addr, local_slice_addr, sl.length, sl.device_id)
                    )
                chunk_covered.append(
                    (sl.name, (sl.byte_offset, sl.byte_offset + sl.length))
                )
                local_relay_slices.append(
                    TensorByteSlice(
                        name=sl.name,
                        addr=local_slice_addr,
                        byte_offset=sl.byte_offset,
                        length=sl.length,
                        full_tensor_size=local_full_size,
                        device_id=local_nixl_dev,
                        dtype=sl.dtype,
                        mem_type=local_mem_enum,
                    )
                )

            try:
                if source_metadata and source_metadata != last_source_metadata:
                    if remote_agent_name is not None:
                        nixl_manager.remove_remote_agent(remote_agent_name)
                        remote_agent_name = None
                    remote_agent_name = nixl_manager.add_remote_agent(source_metadata)
                    last_source_metadata = source_metadata
                elif remote_agent_name is None:
                    raise RuntimeError(
                        f"Chunk {next_chunk_index} from {parent.worker_id} omitted NIXL metadata"
                    )

                chunk_bytes_moved = 0
                for (r_mem, l_mem), ranges in grouped_ranges.items():
                    rem = _remaining_budget(
                        deadline, f"execute_read_batch({next_chunk_index})"
                    )
                    moved_bytes, _num_reads, _dur = nixl_manager.execute_read_batch(
                        remote_agent_name,
                        ranges,
                        mem_type=r_mem,
                        local_mem_type=l_mem,
                        timeout_seconds=rem,
                    )
                    chunk_bytes_moved += moved_bytes
                ctx.accelerator_backend.synchronize(ctx.device_id)
            except TimeoutError:
                raise
            except Exception as xfer_exc:
                try:
                    ctx.accelerator_backend.synchronize(ctx.device_id)
                except Exception:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Streaming cold-start RDMA timed out at chunk {next_chunk_index}"
                    ) from xfer_exc
                logger.warning(
                    "[Worker %d] RDMA read from streaming parent %s failed at chunk %d "
                    "(%s); re-parenting and retrying chunk",
                    ctx.global_rank,
                    parent.worker_id if parent is not None else "?",
                    next_chunk_index,
                    xfer_exc,
                )
                _drop_current_parent()
                continue

            total_bytes += chunk_bytes_moved
            for t_name, rng in chunk_covered:
                covered_ranges.setdefault(t_name, []).append(rng)

            if relay_hub is not None:
                relay_hub.publish_chunk(
                    local_relay_slices,
                    nixl_manager.nixl_metadata,
                    is_final=is_final,
                )

            next_chunk_index += 1
            if is_final:
                break

        _verify_full_tensor_coverage(local_tensors, covered_ranges)
        duration = time.perf_counter() - start_time
        bw_gbps = (total_bytes * 8.0) / (duration * 1e9) if duration > 0 else 0.0
        logger.info(
            "[Worker %d] Streaming tree RDMA complete: %d chunks, %d tensors, "
            "%.2f GB in %.2fs (%.1f Gbps)",
            ctx.global_rank,
            next_chunk_index,
            len(local_tensors),
            total_bytes / 1e9,
            duration,
            bw_gbps,
        )
        return total_bytes, len(local_tensors), duration
    finally:
        if parent is not None:
            parent.close()


def _verify_full_tensor_coverage(
    local_tensors: Mapping[str, torch.Tensor],
    covered_ranges: Mapping[str, list[tuple[int, int]]],
) -> None:
    """Verify every local destination tensor had 100% of its bytes written."""
    missing_names = sorted(set(local_tensors) - set(covered_ranges))
    if missing_names:
        raise RuntimeError(
            f"Streaming transfer missed {len(missing_names)} local tensors "
            f"(first: {missing_names[:5]})"
        )
    for name, tensor in local_tensors.items():
        full_size = tensor.numel() * tensor.element_size()
        if full_size == 0:
            continue
        intervals = sorted(covered_ranges.get(name, ()))
        cursor = 0
        for start, end in intervals:
            if start > cursor:
                raise RuntimeError(
                    f"Streaming tensor {name!r} has unwritten gap [{cursor}, {start})"
                )
            cursor = max(cursor, end)
        if cursor < full_size:
            raise RuntimeError(
                f"Streaming tensor {name!r} incomplete: covered {cursor}/{full_size} bytes"
            )
