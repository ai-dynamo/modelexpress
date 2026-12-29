# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronous HIXL reads into a vLLM worker's registered NPU weights."""

import atexit
from bisect import bisect_right
from collections.abc import Callable
import logging
import math
import time
import uuid

import torch

from . import p2p_pb2
from .accelerators import AcceleratorBackend
from .accelerators.npu import npu_runtime
from .metrics import metrics as transfer_metrics
from .tensor_descriptor import describe_tensor
from .types import ManifestMismatchError, TensorDescriptor

logger = logging.getLogger(__name__)
_MAX_BATCH_OPS = 128
_MIN_DISCONNECT_TIMEOUT_MS = 5000
_MAX_DISCONNECT_TIMEOUT_MS = 10000


def _check(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"HIXL {operation} failed with status {status}")


def _registration_segments(
    device_id: int, descriptors: list[TensorDescriptor]
) -> list[tuple[int, int]]:
    """Register each backing allocation once, including for padded formats."""
    raw_segments = [
        (s["address"], s["total_size"], bool(s.get("is_expandable", False)))
        for s in npu_runtime().memory_snapshot()
        if s["device"] == device_id
    ]
    for address, total_size, is_expandable in raw_segments:
        if total_size <= 0:
            if is_expandable:
                raise ValueError(
                    f"HIXL does not support expandable NPU allocator segments on "
                    f"NPU {device_id}; set "
                    "PYTORCH_NPU_ALLOC_CONF=expandable_segments:False"
                )
            raise ValueError(
                f"Invalid NPU allocator segment size {total_size} at 0x{address:x} "
                f"on NPU {device_id}"
            )
        if address <= 0:
            raise ValueError(
                f"Invalid NPU allocator segment address 0x{address:x} on NPU {device_id}"
            )
    segments = sorted(raw_segments)
    bases = [base for base, _, _ in segments]
    for (base, length, _), next_base in zip(segments, bases[1:]):
        if base + length > next_base:
            raise ValueError(f"Overlapping allocator segments on NPU {device_id}")
    selected = set()
    for desc in descriptors:
        if desc.mem_type != p2p_pb2.TENSOR_MEMORY_TYPE_VRAM:
            raise ValueError(f"HIXL requires NPU memory for '{desc.name}'")
        if not desc.size:
            continue
        index = bisect_right(bases, desc.addr) - 1
        if index < 0 or desc.addr <= 0:
            raise ValueError(f"No NPU segment for '{desc.name}'")
        base, length, is_expandable = segments[index]
        if is_expandable:
            raise ValueError(
                f"HIXL does not support expandable NPU allocator segments "
                f"(tensor '{desc.name}' on NPU {device_id}); set "
                "PYTORCH_NPU_ALLOC_CONF=expandable_segments:False"
            )
        if desc.addr + desc.size > base + length:
            raise ValueError(f"Tensor '{desc.name}' extends past its NPU segment")
        selected.add((base, length))
    if not selected:
        raise ValueError("HIXL requires at least one nonempty tensor")
    return sorted(selected)


class HixlTransferManager:
    """Own one HIXL engine and keep its registered tensor storage alive."""

    def __init__(
        self, device_id: int, accelerator_backend: AcceleratorBackend, endpoint: str
    ):
        if accelerator_backend.name != "npu":
            raise ValueError("HIXL requires an NPU backend")
        self._device_id = device_id
        self.accelerator_backend = accelerator_backend
        self.endpoint = endpoint
        self._agent_name = f"hixl-{uuid.uuid4().hex}"
        self._engine = None
        self._handles = []
        self._tensors: dict[str, torch.Tensor] = {}
        self.tensor_descriptors: list[TensorDescriptor] = []
        self._failed = False
        self._data_plane_error: str | None = None

    @property
    def agent_name(self) -> str:
        return self._agent_name

    @property
    def data_plane_error(self) -> str | None:
        """Last data-plane failure observed on a transfer, or None."""
        return self._data_plane_error

    def initialize(self) -> None:
        if self._engine is not None:
            raise RuntimeError("HIXL already initialized")
        self.accelerator_backend.set_device(self._device_id)
        import hixl

        engine = hixl.Hixl()
        _check("initialize", engine.initialize(self.endpoint, {}))
        self._engine = engine
        self._failed = False
        self._data_plane_error = None
        atexit.register(self.shutdown)

    def register_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        if self._engine is None or self._handles:
            raise RuntimeError("HIXL registration requires a fresh engine")
        import hixl

        try:
            self.accelerator_backend.set_device(self._device_id)
            self.accelerator_backend.synchronize(self._device_id)
            self._tensors = dict(tensors)
            descriptors = [
                describe_tensor(name, tensor, self._device_id, self.accelerator_backend)
                for name, tensor in self._tensors.items()
            ]
            segments = _registration_segments(self._device_id, descriptors)
            for base, length in segments:
                status, handle = self._engine.register_mem(
                    hixl.MemDesc(base, length), hixl.MEM_DEVICE
                )
                _check("register_mem", status)
                self._handles.append(handle)
        except BaseException:
            self.shutdown()
            raise
        self.tensor_descriptors = descriptors

    def _match(
        self, source_tensors: list[TensorDescriptor]
    ) -> list[tuple[int, int, int]]:
        remote = {d.name: d for d in source_tensors}
        if len(remote) != len(source_tensors):
            raise ManifestMismatchError("Duplicate HIXL source tensor names")
        if remote.keys() != self._tensors.keys():
            missing = self._tensors.keys() - remote.keys()
            extra = remote.keys() - self._tensors.keys()
            raise ManifestMismatchError(
                f"HIXL source has {len(missing)} missing and {len(extra)} unexpected tensors"
            )
        ranges = []
        for local in self.tensor_descriptors:
            src = remote[local.name]
            for field in ("mem_type", "size", "dtype", "storage_layout"):
                if getattr(src, field) != getattr(local, field):
                    raise ManifestMismatchError(
                        f"HIXL tensor '{src.name}' {field} mismatch: "
                        f"source={getattr(src, field)!r}, local={getattr(local, field)!r}"
                    )
            if not src.size:
                continue
            if src.addr <= 0 or src.addr + src.size > 1 << 64:
                raise ManifestMismatchError(f"Invalid HIXL address for '{src.name}'")
            ranges.append((local.addr, src.addr, src.size))
        return ranges

    def receive_from_peer(
        self,
        endpoint: str,
        source_tensors: list[TensorDescriptor],
        timeout_seconds: float,
    ) -> tuple[int, int, float]:
        if self._engine is None or not self._handles:
            raise RuntimeError("HIXL tensors are not registered")
        if not endpoint or endpoint == self.endpoint:
            raise ManifestMismatchError("Missing or local HIXL peer endpoint")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("HIXL timeout must be finite and positive")
        import hixl

        start = time.monotonic()
        deadline = start + timeout_seconds

        def remaining_ms() -> int:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HIXL transfer timed out")
            return math.ceil(1000 * remaining)

        try:
            ranges = self._match(source_tensors)
        except ManifestMismatchError:
            transfer_metrics.record_nixl_receive("rejected")
            raise
        self.accelerator_backend.set_device(self._device_id)
        self._failed = True
        try:
            _check("connect", self._engine.connect(endpoint, remaining_ms()))
        except TimeoutError as exc:
            self._data_plane_error = str(exc)
            transfer_metrics.record_nixl_error("timeout")
            raise
        except Exception as exc:
            self._data_plane_error = str(exc)
            transfer_metrics.record_nixl_error("status_error")
            raise
        read_complete = False
        try:
            for offset in range(0, len(ranges), _MAX_BATCH_OPS):
                ops = [
                    hixl.TransferOpDesc(*args)
                    for args in ranges[offset : offset + _MAX_BATCH_OPS]
                ]
                _check(
                    "READ",
                    self._engine.transfer_sync(
                        endpoint, hixl.READ, ops, remaining_ms()
                    ),
                )
            self.accelerator_backend.synchronize(self._device_id)
            read_complete = True
        except TimeoutError as exc:
            self._data_plane_error = str(exc)
            transfer_metrics.record_nixl_error("timeout")
            raise
        except Exception as exc:
            self._data_plane_error = str(exc)
            transfer_metrics.record_nixl_error("status_error")
            raise
        finally:
            # Always release the connection with a bounded cleanup floor, even
            # when the read used its full budget.
            remaining = math.ceil(1000 * (deadline - time.monotonic()))
            cleanup_ms = max(
                _MIN_DISCONNECT_TIMEOUT_MS, min(_MAX_DISCONNECT_TIMEOUT_MS, remaining)
            )
            try:
                _check("disconnect", self._engine.disconnect(endpoint, cleanup_ms))
            except Exception as exc:
                if read_complete:
                    self._data_plane_error = str(exc)
                    transfer_metrics.record_nixl_error("status_error")
                    raise
                logger.warning(
                    "HIXL disconnect after failed READ failed", exc_info=True
                )
        self._failed = False
        self._data_plane_error = None
        transfer_metrics.record_nixl_receive("complete")
        return sum(size for _, _, size in ranges), len(ranges), time.monotonic() - start

    def retains_source_read(self, release_source: Callable[[], None]) -> bool:
        del release_source
        return False

    def is_healthy(self) -> bool:
        return (
            self._engine is not None
            and bool(self.tensor_descriptors)
            and not self._failed
        )

    def shutdown(self) -> None:
        engine = self._engine
        if engine is None:
            return
        atexit.unregister(self.shutdown)
        self._engine = None
        try:
            self.accelerator_backend.set_device(self._device_id)
        except Exception:
            logger.warning(
                "Failed to select NPU %d before HIXL shutdown",
                self._device_id,
                exc_info=True,
            )
        for handle in reversed(self._handles):
            try:
                _check("deregister_mem", engine.deregister_mem(handle))
            except Exception:
                logger.warning("Failed to deregister HIXL memory", exc_info=True)
        try:
            engine.finalize()
        except Exception:
            logger.warning("Failed to finalize HIXL engine", exc_info=True)
        self._handles = []
        self._tensors = {}
        self.tensor_descriptors = []
