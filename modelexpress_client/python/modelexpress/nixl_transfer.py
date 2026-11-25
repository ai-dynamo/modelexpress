# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
NIXL Transfer Manager for weight and artifact transfers.

This module provides the NixlTransferManager class that handles all NIXL-related
operations including agent creation, memory registration, and RDMA transfers.

Each vLLM worker creates its own NixlTransferManager instance to manage
a single NIXL agent. The primary path is GPU tensor transfer; artifact transfer
also uses the same agent for host DRAM chunk staging.
"""

from __future__ import annotations

import atexit
import bisect
import ipaddress
import logging
import os
import threading
from contextlib import contextmanager
from typing import Literal
import socket
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from . import envs, p2p_pb2, ucx_utils
from ._nixl import load_nixl_api, require_ephemeral_listener
from .accelerators import (
    AcceleratorBackend,
    CudaAcceleratorBackend,
)
from .metrics import metrics as transfer_metrics
from .types import ManifestMismatchError, TensorDescriptor

if TYPE_CHECKING:
    from .vmm.arena import VmmArena

logger = logging.getLogger("modelexpress.nixl_transfer")

NIXL_AVAILABLE = False
NixlAgent = None
nixl_agent_config = None
_NIXL_NOT_POSTED_ERRORS: tuple[type[Exception], ...] = ()
_nixl_api = load_nixl_api()
if _nixl_api is not None:
    NixlAgent = _nixl_api.nixl_agent
    nixl_agent_config = _nixl_api.nixl_agent_config
    _NIXL_NOT_POSTED_ERRORS = (_nixl_api.nixlBind.nixlNotPostedError,)
    NIXL_AVAILABLE = True


SUPPORTED_NIXL_BACKENDS = ("UCX", "LIBFABRIC")
DEFAULT_NIXL_BACKEND = "UCX"
NIXL_DRAM_MEM_TYPE = "DRAM"
NIXL_VRAM_MEM_TYPE = "VRAM"
#: The memory kinds a published shard may live in, as NIXL names them.
NIXL_MEM_TYPES = (NIXL_VRAM_MEM_TYPE, NIXL_DRAM_MEM_TYPE)
# TensorDescriptor.mem_type values this client can register and read.
_TENSOR_MEM_TYPES = frozenset(
    {p2p_pb2.TENSOR_MEMORY_TYPE_VRAM, p2p_pb2.TENSOR_MEMORY_TYPE_DRAM}
)


class DeviceSynchronizationError(RuntimeError):
    """The local accelerator failed to synchronize after a completed READ."""


def _resolve_metadata_host(host: str, port: int) -> str:
    """Resolve a worker host to the numeric address required by NIXL's socket API."""
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass

    try:
        addresses = socket.getaddrinfo(
            host, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise RuntimeError(f"Could not resolve NIXL metadata host {host!r}: {exc}") from exc

    for family, _, _, _, sockaddr in addresses:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        address = sockaddr[0]
        if family == socket.AF_INET6 and sockaddr[3] and "%" not in address:
            address = f"{address}%{sockaddr[3]}"
        return address

    raise RuntimeError(f"No IPv4 or IPv6 address found for NIXL metadata host {host!r}")


def is_nixl_available(*, ephemeral_listener: bool = False) -> bool:
    """Check NIXL availability and, when requested, random-port listener support."""
    if not NIXL_AVAILABLE:
        return False
    if ephemeral_listener:
        try:
            require_ephemeral_listener(_nixl_api)
        except RuntimeError as error:
            logger.info("Skipping NIXL ephemeral receiver: %s", error)
            return False
    return True


def _resolve_nixl_backend() -> str:
    """Resolve the NIXL backend from MX_NIXL_BACKEND.

    Defaults to UCX. Set MX_NIXL_BACKEND=LIBFABRIC on AWS EFA.
    """
    raw = envs.MX_NIXL_BACKEND
    if raw not in SUPPORTED_NIXL_BACKENDS:
        raise ValueError(
            f"MX_NIXL_BACKEND={raw!r} is not supported. "
            f"Expected one of {SUPPORTED_NIXL_BACKENDS}."
        )
    return raw


def _arena_single_mr_forced() -> bool:
    """Whether to keep the single-MR arena path on a multi-allocation arena.

    MX_ARENA_SINGLE_MR=1 forces it. Only safe on transports that can span
    several cuMemCreate handles in one registration (dmabuf/IB); cuda_ipc
    cannot. Read at call time so tests can toggle the env var.
    """
    return envs.MX_ARENA_SINGLE_MR


def _pool_reg_enabled() -> bool:
    """Whether allocation-level pool registration is enabled.

    On unless MX_POOL_REG=0, or MX_VMM_ARENA=1 with MX_POOL_REG unset. Read
    at call time so tests can toggle the env var without re-importing.
    """
    return envs.MX_POOL_REG


class ReadPreparationError(RuntimeError):
    """NIXL failed to prepare a READ before calling transfer()."""


@dataclass
class PostedRead:
    """A batched RDMA READ that has been posted but not yet waited on.

    Held by the caller between ``post_read_batch`` and ``await_read_batches`` so
    several peers can have transfers in flight at once. The handle is owned by
    ``await_read_batches``, which releases it.
    """

    handle: Any
    remote_agent_name: str
    total_bytes: int
    num_ranges: int
    posted_at: float = field(default_factory=time.perf_counter)


@dataclass
class _PendingWeightRead:
    tensors: dict[str, torch.Tensor]
    handles: list[Any] = field(default_factory=list)
    descriptors: list[Any] = field(default_factory=list)
    submitted: int = 0
    completed: bool = False
    release_source: Callable[[], None] | None = None


class NixlReadCleanupError(RuntimeError):
    """A DRAM READ or registration still owns resources that cannot be freed."""


@dataclass(eq=False)
class _PendingDramRead:
    buffer: torch.Tensor
    source: Any = None
    destination: Any = None
    handle: Any = None
    submitted: bool = False
    completed: bool = False


def _has_memory_range(size: int, addr: int) -> bool:
    """True when a tensor owns allocated bytes that can be registered and read."""
    return size > 0 and addr != 0


def _outermost_descriptors(
    descriptors: list[TensorDescriptor],
) -> list[TensorDescriptor]:
    """Descriptors whose range is not inside another descriptor's range.

    Tied weights and views reach per-tensor registration as several names for
    the same bytes. NIXL rejects agent metadata that describes one region more
    than once, so only the outermost range of each nested group is registered;
    a contained tensor is still reachable through it. Exact duplicates keep the
    first entry. Partially overlapping ranges are both kept. Input order is
    preserved.
    """
    keep: set[int] = set()
    max_end = -1
    order = sorted(
        range(len(descriptors)),
        key=lambda i: (descriptors[i].addr, -descriptors[i].size, i),
    )
    for i in order:
        end = descriptors[i].addr + descriptors[i].size
        if end > max_end:
            keep.add(i)
            max_end = end
    return [d for i, d in enumerate(descriptors) if i in keep]


def _spanning_descriptors(
    descriptors: list[TensorDescriptor],
    allocations: list[tuple[int, int]],
) -> list[tuple[TensorDescriptor, int, int]]:
    """Descriptors that run past the allocation containing their start address.

    ``allocations`` is the sorted output of ``_find_cuda_allocations`` for the
    same descriptors. Returns ``(descriptor, alloc_base, alloc_size)`` tuples.
    """
    bases = [base for base, _ in allocations]
    spanning = []
    for d in descriptors:
        base, size = allocations[bisect.bisect_right(bases, d.addr) - 1]
        if d.addr + d.size > base + size:
            spanning.append((d, base, size))
    return spanning


_UCX_INIT_LOCK = threading.Lock()


class NixlTransferManager:
    """Manage one NIXL agent, registered memory, and RDMA operations.

    The creator controls initialization and shutdown. Borrowers use an active manager
    without taking ownership of its lifecycle. Register accelerator tensors and host
    DRAM buffers, connect remote agents, and execute weight or artifact transfers.

    Args:
        agent_name: Name for the NIXL agent.
        device_id: GPU device ID for this worker.
    """

    def __init__(
        self,
        agent_name: str,
        device_id: int,
        listen_port: int | None = None,
        accelerator_backend: AcceleratorBackend | None = None,
        *,
        ucx_mode: Literal["auto", "tcp"] = "auto",
    ):
        self._agent_name = agent_name
        self._device_id = device_id
        self._listen_port = listen_port
        self._accelerator_backend = accelerator_backend or CudaAcceleratorBackend()

        self._backend = _resolve_nixl_backend()
        self._backends = [self._backend]
        if ucx_mode not in ("auto", "tcp"):
            raise ValueError(f"Unknown UCX mode: {ucx_mode!r}")
        if ucx_mode == "tcp" and self._backend != "UCX":
            raise ValueError("TCP receive contexts require the UCX backend")
        self._ucx_mode = ucx_mode

        self._agent: Any = None
        self._metadata: bytes = b""
        self._tensor_descriptors: list[TensorDescriptor] = []
        self._tensors: dict[str, torch.Tensor] = {}
        # Registration descriptors must be deregistered before destroying the
        # UCX-backed NIXL agent. Dropping an agent with live GPU registrations
        # can abort inside ucp_worker_destroy during framework teardown.
        self._registered_memory: list[Any] = []
        self._base_registration_ranges: list[tuple[int, int]] = []
        # (handle, registered start, registered end) per appended tensor name.
        # Aliases retain the original range even if its first name is removed.
        self._appended_registrations: dict[str, tuple[Any, int, int] | None] = {}
        # Remote agents this manager has loaded, so shutdown can disconnect them.
        # Maps agent name -> (ip, port) for agents reached over the P2P socket, or
        # None for agents loaded from a metadata blob.
        #
        # Tracking exists because NIXL only lets the side that *loaded* a peer
        # disconnect from it: invalidateRemoteMD looks the peer up in
        # remoteBackends_ and is a no-op otherwise. In P2P the target loads the
        # source (it sends NIXLCOMM:SEND and gets back the source's metadata) but
        # the source never loads the target, so the target is the only side that
        # can close the pair. Leaving it to process death leaves the source with
        # a half-open QP it has no way to invalidate.
        self._remote_agents: dict[str, tuple[str, int] | None] = {}
        # Last data-plane failure, used by is_healthy(). None means no failure
        # has been observed on a transfer this manager issued.
        self._data_plane_error: str | None = None
        self._atexit_registered = False
        self._pending_weight_read: _PendingWeightRead | None = None
        self._dram_lock = threading.RLock()
        self._pending_dram_reads: list[_PendingDramRead] = []
        self._dram_registrations: list[tuple[Any, torch.Tensor]] = []
        self._dram_read_error: str | None = None

    @property
    def agent_name(self) -> str:
        """Get NIXL agent name."""
        return self._agent_name

    @property
    def accelerator_backend(self) -> AcceleratorBackend:
        """Backend that classified and registered this agent's tensors."""
        return self._accelerator_backend

    @property
    def backends(self) -> list[str]:
        """NIXL backends this agent was created with (see MX_NIXL_BACKEND).

        Callers that issue their own NIXL calls against :attr:`agent` must pass
        this rather than a literal, or the transfer is prepared on a backend the
        agent does not have (e.g. UCX on AWS EFA).
        """
        return list(self._backends)

    @property
    def nixl_metadata(self) -> bytes:
        """Get NIXL metadata for this agent."""
        return self._metadata

    @property
    def listen_port(self) -> int | None:
        """Get the port serving this agent's NIXL metadata."""
        return self._listen_port

    @property
    def tensor_descriptors(self) -> list[TensorDescriptor]:
        """Get tensor descriptors for registered tensors."""
        return self._tensor_descriptors

    @property
    def ucx_mode(self) -> str:
        return self._ucx_mode

    @contextmanager
    def _ucx_environment(self):
        keys = ("UCX_TLS", "UCX_NET_DEVICES") if self._ucx_mode == "tcp" else ("UCX_TLS",)
        saved = {key: os.environ.get(key) for key in keys}
        try:
            if self._ucx_mode == "tcp":
                os.environ["UCX_TLS"] = "tcp,cuda_copy"
                os.environ["UCX_NET_DEVICES"] = "all"
            else:
                if envs.NIXL_UCX_TLS:
                    os.environ["UCX_TLS"] = envs.NIXL_UCX_TLS
                elif saved["UCX_TLS"] == "tcp":
                    os.environ.pop("UCX_TLS", None)
                ucx_utils.apply_nic_pin_for_device(self._device_id)
            yield
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def initialize(self) -> None:
        """Create this agent without exposing temporary UCX settings to other MX creators."""
        with _UCX_INIT_LOCK:
            if self._agent is None:
                with self._ucx_environment():
                    self._initialize()

    def _initialize(self) -> None:
        """Initialize the NIXL agent.

        Temporarily overrides UCX_TLS to allow NIXL's UCX context to
        auto-detect RoCE/IB transports, even if the global UCX_TLS is
        restricted to TCP (e.g., for MPI). Restores the original value
        after agent creation.

        Optional per-rank NIC pinning (MX_RDMA_NIC_PIN) is delegated to
        ucx_utils.apply_nic_pin_for_device. Default (env var unset) is a
        no-op. See ucx_utils for the topology probe and env var modes.

        MX_UCX_DISABLE_MEM_EVENTS is an opt-in that sets UCX_MEM_EVENTS=n
        before agent creation on the UCX backend, cutting NIXL agent
        creation time roughly in half. Off by default: UCX_MEM_EVENTS is
        process-wide (it backs registration-cache invalidation for every
        UCP context in the process, not just this agent's) and the
        assignment here is permanent, so it is only safe when this
        process owns UCX exclusively for ModelExpress transfers. See
        ucx_utils and docs/DEPLOYMENT.md for the full caveats.
        """
        if not NIXL_AVAILABLE:
            raise RuntimeError("NIXL is not available")

        if self._agent is not None:
            return

        if self._listen_port == 0:
            require_ephemeral_listener(_nixl_api)

        self._accelerator_backend.set_device(self._device_id)

        # Opt-in UCX_MEM_EVENTS=n (MX_UCX_DISABLE_MEM_EVENTS): off by
        # default. This is process-wide, not scoped to this agent - UCX's
        # mem-hook / VM-unmap tracking backs registration-cache
        # invalidation for every UCP context in the process, and the
        # assignment here is permanent, so later UCX consumers (including
        # ones ModelExpress does not own) inherit disabled invalidation
        # too. Only touch it on the UCX backend; LIBFABRIC never
        # constructs a UCX context here. Never override an operator-set
        # value. Note UCX reads this option in a shared-library
        # constructor, so if UCX was already loaded elsewhere in this
        # process before this call, setting the env var here is a no-op.
        if (
            self._backend == "UCX"
            and envs.MX_UCX_DISABLE_MEM_EVENTS
            and not envs.is_set("UCX_MEM_EVENTS")
        ):
            os.environ["UCX_MEM_EVENTS"] = "n"
            logger.info(
                "NIXL: UCX_MEM_EVENTS=n (MX_UCX_DISABLE_MEM_EVENTS=1; faster "
                "agent creation, process-wide effect on UCX registration-cache "
                "invalidation)"
            )

        if self._listen_port is not None and nixl_agent_config:
            config = nixl_agent_config(
                backends=self._backends,
                enable_listen_thread=True,
                listen_port=self._listen_port,
            )
            logger.info(f"NIXL listen thread enabled on port {self._listen_port}")
        elif nixl_agent_config:
            config = nixl_agent_config(backends=self._backends)
        else:
            config = None
        self._agent = NixlAgent(self._agent_name, config)
        self._register_atexit()
        logger.info(
            f"NIXL agent '{self._agent_name}' created on device "
            f"{self._device_id} (backend={self._backend})"
        )

    def _register_atexit(self) -> None:
        """Register manager-owned process teardown once."""
        if self._atexit_registered:
            return
        atexit.register(self._shutdown_at_exit)
        self._atexit_registered = True

    def _shutdown_at_exit(self) -> None:
        self._atexit_registered = False
        try:
            self.shutdown()
        except NixlReadCleanupError as exc:
            logger.warning(f"DRAM READ cleanup incomplete at process exit: {exc}")
        except Exception as exc:
            if not self.receive_cleanup_pending:
                raise
            logger.warning("Model READ cleanup incomplete at process exit: %s", exc)

    def _build_tensor_descriptors(
        self, tensors: dict[str, torch.Tensor]
    ) -> list[TensorDescriptor]:
        """Build NIXL TensorDescriptors from a name -> tensor mapping.

        Validates each tensor is contiguous (non-contiguous tensors would
        require copies that misalign RDMA writes) and records the tensor
        objects + descriptor list on self for the receiver path to resolve
        descriptors back by name.

        CRITICAL: self._tensors must hold the SAME tensor objects as
        param.data in vLLM. Do NOT call .contiguous() here - that would
        create copies and RDMA writes would land in the wrong memory.

        We keep a descriptor and a ``self._tensors`` entry for every tensor,
        including zero-byte or unallocated ones, so the published manifest and
        the receiver's name match see the same name set. Those tensors are
        excluded only from NIXL memory registration because they carry no RDMA
        payload.

        We take a shallow copy of the caller's dict (``dict(tensors)``)
        so ``shutdown()``'s cleanup cannot mutate the caller's container.
        The tensor VALUES are the same objects as ``param.data``; only the
        dict container is owned by the manager.
        """
        self._tensors = dict(tensors)
        tensor_descriptors = []
        for name, tensor in tensors.items():
            descriptor = self._describe_tensor(name, tensor)
            if (
                _has_memory_range(descriptor.size, descriptor.addr)
                and not tensor.is_contiguous()
            ):
                raise RuntimeError(
                    f"Tensor '{name}' is not contiguous. "
                    "Non-contiguous tensors cannot be used for RDMA transfers."
                )
            tensor_descriptors.append(descriptor)
        self._tensor_descriptors = tensor_descriptors
        return tensor_descriptors

    def _describe_tensor(self, name: str, tensor: torch.Tensor) -> TensorDescriptor:
        mem_type = self._accelerator_backend.tensor_mem_type(tensor)
        return TensorDescriptor(
            name=name,
            addr=tensor.data_ptr(),
            size=tensor.numel() * tensor.element_size(),
            # NIXL registers host memory under device 0.
            device_id=(
                0 if mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM else self._device_id
            ),
            dtype=str(tensor.dtype),
            mem_type=mem_type,
        )

    def _nixl_mem_type_name(self, mem_type: int) -> str:
        if mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM:
            return NIXL_DRAM_MEM_TYPE
        return self._accelerator_backend.nixl_mem_type

    def _register_dram_descriptors(self, descriptors: list[TensorDescriptor]) -> Any:
        """Register host-memory tensors as NIXL DRAM, one region per outermost range."""
        not_dram = [
            d.name for d in descriptors if d.mem_type != p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        if not_dram:
            raise ValueError(f"Not host-memory tensors: {not_dram[:5]}")
        return self._agent.register_memory(
            [(d.addr, d.size, d.device_id, "") for d in descriptors],
            mem_type=NIXL_DRAM_MEM_TYPE,
            backends=self._backends,
        )

    def register_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        force_per_tensor: bool = False,
    ) -> bytes:
        """
        Register tensors with NIXL for RDMA access.

        With pool registration on (the default), discovers the unique
        cudaMalloc allocations backing the tensors via cuMemGetAddressRange
        and registers each allocation as a single NIXL block. This
        dramatically reduces the number of memory registrations (kernel
        ibv_reg_mr calls, rkeys, and bytes in the agent metadata blob)
        without changing transfer semantics: receive_from_source still
        matches by tensor name and builds per-tensor RDMA descriptors that
        target addresses inside the registered allocations.

        With MX_POOL_REG=0, falls back to per-tensor registration.

        CRITICAL: self._tensors must hold the SAME tensor objects as
        param.data in vLLM. Do NOT call .contiguous() here - that would
        create copies and RDMA writes would land in the wrong memory.

        We take a shallow copy of the caller's dict (``dict(tensors)``)
        so shutdown's cleanup cannot mutate the caller's container.
        The tensor VALUES are the same objects as ``param.data``;
        only the dict container is owned by the manager.

        Args:
            tensors: Dictionary of tensor name -> tensor

        Returns:
            NIXL metadata bytes for this agent
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")

        tensor_descriptors = self._build_tensor_descriptors(tensors)
        vram_descriptors = [
            descriptor
            for descriptor in tensor_descriptors
            if _has_memory_range(descriptor.size, descriptor.addr)
            and descriptor.mem_type != p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        dram_descriptors = [
            descriptor
            for descriptor in tensor_descriptors
            if _has_memory_range(descriptor.size, descriptor.addr)
            and descriptor.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        vram_tensors = [self._tensors[d.name] for d in vram_descriptors]

        # Phase 1: Discover CUDA allocation boundaries (if pool reg enabled)
        alloc_discovery_start = time.perf_counter()
        if (
            _pool_reg_enabled()
            and not force_per_tensor
            and vram_tensors
            and all(t.is_cuda for t in vram_tensors)
        ):
            if self._accelerator_backend.supports_pool_reg():
                allocations = self._find_cuda_allocations(vram_descriptors)
                # A tensor that runs past its allocation (e.g. a VA reservation
                # backed by several mappings) cannot be covered by one
                # registration: the allocation is too short, and registering
                # the tensor itself trips cuda_ipc's range assertion.
                spanning = _spanning_descriptors(vram_descriptors, allocations)
                if spanning:
                    first, alloc_base, alloc_size = spanning[0]
                    raise RuntimeError(
                        f"{len(spanning)} of {len(vram_descriptors)} tensors "
                        "extend past the CUDA allocation containing their start "
                        f"address and cannot be registered. First: {first.name} "
                        f"at 0x{first.addr:x} ({first.size} bytes) in allocation "
                        f"[0x{alloc_base:x}, 0x{alloc_base + alloc_size:x})"
                    )
            else:
                allocations = None
                log = logger.warning if "MX_POOL_REG" in os.environ else logger.info
                log(
                    "%s does not support pool registration; using per-tensor "
                    "registration",
                    self._accelerator_backend.name,
                )
        else:
            allocations = None
            logger.info(
                "Using per-tensor registration (pool disabled, forced, or non-CUDA tensors)"
            )
        alloc_discovery_time = time.perf_counter() - alloc_discovery_start

        # Phase 2: Register memory with NIXL (ibv_reg_mr kernel calls)
        nixl_reg_start = time.perf_counter()
        if allocations:
            alloc_tuples = [
                (base, size, self._device_id, "") for base, size in allocations
            ]
            self._registered_memory.append(
                self._agent.register_memory(
                    alloc_tuples,
                    mem_type=self._accelerator_backend.nixl_mem_type,
                    backends=self._backends,
                )
            )
            reg_count = len(allocations)
            self._base_registration_ranges = [
                (base, base + size) for base, size in allocations
            ]
        elif vram_tensors:
            outermost = _outermost_descriptors(vram_descriptors)
            self._registered_memory.append(
                self._agent.register_memory(
                    [self._tensors[d.name] for d in outermost],
                    backends=self._backends,
                )
            )
            reg_count = len(outermost)
            self._base_registration_ranges = [
                (d.addr, d.addr + d.size) for d in outermost
            ]
        else:
            reg_count = 0
            self._base_registration_ranges = []
        dram_reg_count = 0
        if dram_descriptors:
            dram_outermost = _outermost_descriptors(dram_descriptors)
            self._registered_memory.append(
                self._register_dram_descriptors(dram_outermost)
            )
            dram_reg_count = len(dram_outermost)
            reg_count += dram_reg_count
            self._base_registration_ranges += [
                (d.addr, d.addr + d.size) for d in dram_outermost
            ]
        nixl_reg_time = time.perf_counter() - nixl_reg_start

        # Phase 3: Get agent metadata blob
        metadata_start = time.perf_counter()
        self._metadata = self._agent.get_agent_metadata()
        metadata_time = time.perf_counter() - metadata_start

        total_time = alloc_discovery_time + nixl_reg_time + metadata_time
        reduction = (
            (1 - reg_count / len(tensor_descriptors)) * 100 if tensor_descriptors else 0
        )
        total_bytes = sum(d.size for d in tensor_descriptors)

        logger.info(
            f"[TIMING] register_tensors: {total_time:.3f}s total "
            f"(alloc_discovery={alloc_discovery_time:.3f}s, "
            f"nixl_register={nixl_reg_time:.3f}s [{reg_count} regions], "
            f"get_metadata={metadata_time:.3f}s [{len(self._metadata)} bytes])"
        )
        logger.info(
            f"Registered {reg_count} regions "
            f"({reg_count - dram_reg_count} VRAM, {dram_reg_count} DRAM) "
            f"from {len(tensor_descriptors)} tensors "
            f"({reduction:.1f}% reduction), {total_bytes / 1e9:.2f} GB total"
        )

        return self._metadata

    def register_additional_tensors(self, tensors: dict[str, torch.Tensor]) -> bytes:
        """Append tensors to an already-registered catalog.

        ``register_tensors`` and ``register_arena`` replace the name ->
        tensor catalog, so a second call would drop the first set from
        ``tensor_descriptors`` and from receive-side name matching. This
        adds to it instead: tensors already covered by the main registration
        reuse it, while uncovered tensors get per-tensor registration (an
        arena MR range cannot grow without invalidating published rkeys).
        Refreshed agent metadata covers both sets.

        Used by the speculative draft pass, which shares the main load's
        agent. Views inside an existing registration reuse its handle.

        Returns:
            NIXL metadata bytes for this agent, covering every registration.
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")

        new_tensors: dict[str, torch.Tensor] = {}
        for name, tensor in tensors.items():
            existing = self._tensors.get(name)
            if existing is not None:
                if existing.data_ptr() == tensor.data_ptr():
                    continue
                raise ValueError(
                    f"Tensor '{name}' is already registered at a different address"
                )
            if _has_memory_range(
                tensor.numel() * tensor.element_size(), tensor.data_ptr()
            ) and not tensor.is_contiguous():
                raise RuntimeError(
                    f"Tensor '{name}' is not contiguous. "
                    "Non-contiguous tensors cannot be used for RDMA transfers."
                )
            new_tensors[name] = tensor
        if not new_tensors:
            return self._metadata

        new_descriptors = [
            self._describe_tensor(name, tensor) for name, tensor in new_tensors.items()
        ]
        # A view can be smaller than its already-registered parent. Register
        # only maximal uncovered ranges, while publishing every tensor name.
        existing_registrations = [
            registration
            for registration in self._appended_registrations.values()
            if registration is not None
        ]
        new_ranges: list[tuple[int, int]] = []
        registrable: list[TensorDescriptor] = []
        for descriptor in sorted(new_descriptors, key=lambda d: d.size, reverse=True):
            start, end = descriptor.addr, descriptor.addr + descriptor.size
            if (
                _has_memory_range(descriptor.size, start)
                and not any(
                    base_start <= start and end <= base_end
                    for base_start, base_end in self._base_registration_ranges
                )
                and not any(
                    reg_start <= start and end <= reg_end
                    for _, reg_start, reg_end in existing_registrations
                )
                and not any(
                    reg_start <= start and end <= reg_end
                    for reg_start, reg_end in new_ranges
                )
            ):
                registrable.append(descriptor)
                new_ranges.append((start, end))
        reused_registrations: dict[str, tuple[Any, int, int] | None] = {}
        new_registration_ranges: dict[str, tuple[int, int]] = {}
        for name, tensor in new_tensors.items():
            size = tensor.numel() * tensor.element_size()
            start, end = tensor.data_ptr(), tensor.data_ptr() + size
            if not _has_memory_range(size, start) or any(
                base_start <= start and end <= base_end
                for base_start, base_end in self._base_registration_ranges
            ):
                reused_registrations[name] = None
                continue
            existing = next(
                (
                    item
                    for item in existing_registrations
                    if item[1] <= start and end <= item[2]
                ),
                None,
            )
            if existing is not None:
                reused_registrations[name] = existing
            else:
                new_registration_ranges[name] = next(
                    region
                    for region in new_ranges
                    if region[0] <= start and end <= region[1]
                )
        vram_registrable = [
            new_tensors[d.name]
            for d in registrable
            if d.mem_type != p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        dram_registrable = [
            d for d in registrable if d.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        registrations: dict[int, Any] = {}
        try:
            if vram_registrable:
                registrations[p2p_pb2.TENSOR_MEMORY_TYPE_VRAM] = (
                    self._agent.register_memory(
                        vram_registrable, backends=self._backends
                    )
                )
            if dram_registrable:
                registrations[p2p_pb2.TENSOR_MEMORY_TYPE_DRAM] = (
                    self._register_dram_descriptors(dram_registrable)
                )
            metadata = self._agent.get_agent_metadata()
        except BaseException:
            for registration in registrations.values():
                try:
                    self._agent.deregister_memory(registration)
                except Exception:
                    # Keep the handle reachable for shutdown even when the
                    # immediate rollback fails.
                    self._registered_memory.append(registration)
                    logger.exception("Failed to roll back appended NIXL memory")
            raise

        self._registered_memory.extend(registrations.values())
        self._tensors = {**self._tensors, **new_tensors}
        self._tensor_descriptors = self._tensor_descriptors + new_descriptors
        for descriptor in new_descriptors:
            name = descriptor.name
            self._appended_registrations[name] = (
                (registrations[descriptor.mem_type], *new_registration_ranges[name])
                if name in new_registration_ranges
                else reused_registrations[name]
            )
        self._metadata = metadata
        logger.info(
            "Appended %d tensors (%d regions) to the registered catalog "
            "(%d tensors total)",
            len(new_tensors),
            len(registrable),
            len(self._tensor_descriptors),
        )
        return self._metadata

    def deregister_tensors(self, names: Iterable[str]) -> None:
        """Release tensors added by :meth:`register_additional_tensors`.

        Drops the names from the catalog and deregisters each backing
        registration once none of its tensors remain. Names that were not
        appended (the base catalog) are ignored: their memory is released
        only by :meth:`shutdown`.
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        self._cleanup_weight_read()
        removed = {name for name in names if name in self._appended_registrations}
        if not removed:
            return
        handles: list[Any] = []
        for name in removed:
            registration = self._appended_registrations.pop(name)
            handle = registration[0] if registration is not None else None
            if handle is not None and not any(handle is h for h in handles):
                handles.append(handle)
        remaining = [
            registration[0]
            for registration in self._appended_registrations.values()
            if registration is not None
        ]
        for handle in handles:
            if any(handle is h for h in remaining):
                continue
            self._agent.deregister_memory(handle)
            self._registered_memory = [
                r for r in self._registered_memory if r is not handle
            ]
        self._tensors = {
            name: t for name, t in self._tensors.items() if name not in removed
        }
        self._tensor_descriptors = [
            d for d in self._tensor_descriptors if d.name not in removed
        ]
        self._metadata = self._agent.get_agent_metadata()

    def register_arena(
        self, arena: VmmArena, tensors: dict[str, torch.Tensor]
    ) -> bytes:
        """Register a VmmArena's full bump range as a single NIXL region.

        The arena owns a contiguous VA range; at end-of-load the bump
        pointer's [base, base+used) covers every allocation we've ever
        made (including holes from intervening frees). NIXL's
        `register_memory` with `mem_type="VRAM"` over this range
        consumes a dmabuf via `ibv_reg_dmabuf_mr` and produces ONE
        lkey/rkey covering all live tensors.

        The multi-handle case is validated on the dmabuf/IB path only.
        On Blackwell + ConnectX over InfiniBand, against a CUDA VMM range
        with multiple cuMemCreate handles and mid-range holes (chunks
        unmapped + released after the export): registration succeeds, the
        dmabuf attach pins the currently-mapped physical pages, and the
        HCA translation table survives subsequent CUDA-side unmaps.

        It does NOT hold on UCX cuda_ipc, where a fabric handle names one
        cuMemCreate allocation and a single MR would publish an rkey
        covering only the first chunk. That is why this method falls back
        to per-tensor registration when the arena spans several
        allocations, unless MX_ARENA_SINGLE_MR overrides it. Upstream fix:
        openucx/ucx#11283.

        Per-tensor descriptors are still built (tensor name -> addr,
        size, dtype) because the receiver matches by name and computes
        an offset into the single registered region.

        Requires `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` on the deployment
        until the upstream UCX cuda_copy_md fix ships, otherwise UCX
        internally truncates the requested length via
        cuMemGetAddressRange (which on multi-handle VMM returns
        per-handle bounds, not the full reserve).
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")

        if self._ucx_mode == "tcp":
            return self.register_tensors(tensors, force_per_tensor=True)

        tensor_descriptors = self._build_tensor_descriptors(tensors)

        base, used = arena.registered_range()
        if used == 0:
            logger.warning(
                "register_arena called with empty arena (used=0); falling back "
                "to per-tensor registration"
            )
            return self.register_tensors(tensors)

        if not self._accelerator_backend.supports_vmm():
            logger.warning(
                "%s does not support VMM arena registration; falling back "
                "to per-tensor registration",
                self._accelerator_backend.name,
            )
            return self.register_tensors(tensors)

        # A CUDA fabric/IPC handle names exactly one cuMemCreate allocation:
        # UCX cuda_ipc resolves a region with cuMemRetainAllocationHandle and
        # cuMemGetAddressRange, which report the FIRST allocation under the
        # range rather than the whole reserve. Registering a multi-allocation
        # arena as one MR therefore publishes an rkey covering only its first
        # chunk, and the peer's cuMemcpyDtoDAsync_v2 reads past what it mapped.
        # Measured on GB200 MNNVL: Kimi-K3 arena, 1019 chunks, segfault in
        # uct_cuda_ipc_ep_get_zcopy. Per-tensor registration is correct because
        # the arena does one cuMemCreate per allocation, so every tensor lies
        # wholly inside one handle.
        #
        # dmabuf/IB registration does span several handles, so deployments that
        # validated the single-MR path there can keep it with
        # MX_ARENA_SINGLE_MR=1.
        live_allocs = arena.live_allocation_count
        if live_allocs > 1 and not _arena_single_mr_forced():
            logger.warning(
                "register_arena: arena spans %d physical allocations; a single "
                "MR would publish an rkey covering only the first, which "
                "cuda_ipc cannot address. Falling back to per-tensor "
                "registration for %d tensors over [0x%x, 0x%x). Set "
                "MX_ARENA_SINGLE_MR=1 to force single-MR (dmabuf/IB only).",
                live_allocs,
                len(tensor_descriptors),
                base,
                base + used,
            )
            return self.register_tensors(tensors, force_per_tensor=True)

        # NIXL resolves descriptors by containment, so one tensor outside
        # [base, base+used) fails prep_xfer_dlist for the whole transfer.
        dram_descriptors = [
            d
            for d in tensor_descriptors
            if _has_memory_range(d.size, d.addr)
            and d.mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        ]
        uncovered = [
            d
            for d in tensor_descriptors
            if _has_memory_range(d.size, d.addr)
            and d.mem_type != p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
            and (d.addr < base or (d.addr + d.size) > (base + used))
        ]
        if uncovered:
            logger.warning(
                "register_arena: %d of %d tensors lie outside the arena range "
                "[0x%x, 0x%x); falling back to per-tensor registration. "
                "First uncovered: %s at 0x%x (%d bytes)",
                len(uncovered),
                len(tensor_descriptors),
                base,
                base + used,
                uncovered[0].name,
                uncovered[0].addr,
                uncovered[0].size,
            )
            # Bypass pool reg: it resolves the same per-handle bounds we just
            # found insufficient.
            return self.register_tensors(tensors, force_per_tensor=True)

        nixl_reg_start = time.perf_counter()
        self._registered_memory.append(
            self._agent.register_memory(
                [(base, used, self._device_id, "")],
                mem_type=self._accelerator_backend.nixl_mem_type,
                backends=self._backends,
            )
        )
        self._base_registration_ranges = [(base, base + used)]
        dram_outermost = []
        if dram_descriptors:
            dram_outermost = _outermost_descriptors(dram_descriptors)
            self._registered_memory.append(
                self._register_dram_descriptors(dram_outermost)
            )
            self._base_registration_ranges += [
                (d.addr, d.addr + d.size) for d in dram_outermost
            ]
        nixl_reg_time = time.perf_counter() - nixl_reg_start

        metadata_start = time.perf_counter()
        self._metadata = self._agent.get_agent_metadata()
        metadata_time = time.perf_counter() - metadata_start

        total_bytes = sum(d.size for d in tensor_descriptors)
        reduction = (1 - 1 / len(tensor_descriptors)) * 100 if tensor_descriptors else 0
        logger.info(
            f"[TIMING] register_arena: {nixl_reg_time + metadata_time:.3f}s total "
            f"(nixl_register={nixl_reg_time:.3f}s "
            f"[1 arena region, {used / 1e9:.2f} GB, {len(dram_outermost)} DRAM], "
            f"get_metadata={metadata_time:.3f}s [{len(self._metadata)} bytes])"
        )
        logger.info(
            f"Registered arena as 1 region ({len(dram_outermost)} DRAM regions "
            f"beside it) from {len(tensor_descriptors)} tensors "
            f"({reduction:.1f}% reduction), {total_bytes / 1e9:.2f} GB live in "
            f"{used / 1e9:.2f} GB arena bump range"
        )

        return self._metadata

    @staticmethod
    def _find_cuda_allocations(
        descriptors: list[TensorDescriptor],
    ) -> list[tuple[int, int]]:
        """
        Find unique CUDA allocations backing the tensor descriptors.

        Uses cuMemGetAddressRange (cuda-python binding for the v2 driver
        ABI) to query each tensor's containing cudaMalloc block. Adjacent
        allocations in virtual address space are NOT merged: UCX's rcache
        produces broken rkeys when a single registered region spans
        multiple cudaMalloc blocks, even when they happen to be adjacent.
        Each unique allocation is registered independently.

        Args:
            descriptors: List of tensor descriptors

        Returns:
            Sorted list of (alloc_base, alloc_size) tuples for unique
            CUDA allocations.

        Raises:
            RuntimeError: a tensor runs past the allocation containing its
                start address, so no single registration could cover it.
        """
        if not descriptors:
            return []

        from cuda.bindings import driver as cuda_driver

        seen: dict[int, int] = {}  # alloc_base -> alloc_size

        for desc in descriptors:
            err, alloc_base, alloc_size = cuda_driver.cuMemGetAddressRange(desc.addr)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemGetAddressRange failed ({err.name}) for tensor "
                    f"'{desc.name}' at 0x{desc.addr:x}. Is the tensor on a CUDA device?"
                )
            base_int = int(alloc_base)
            alloc_end = base_int + int(alloc_size)
            if desc.addr + desc.size > alloc_end:
                raise RuntimeError(
                    f"Tensor '{desc.name}' at 0x{desc.addr:x} ({desc.size} bytes) "
                    f"extends past its CUDA allocation "
                    f"[0x{base_int:x}, 0x{alloc_end:x})"
                )
            if base_int not in seen:
                seen[base_int] = int(alloc_size)

        return sorted(seen.items())

    def _wait_for_xfers(
        self,
        handles: list,
        timeout_seconds: float | None,
        label: str,
        *,
        poll_before_timeout: bool = False,
    ) -> None:
        """Poll several NIXL handles until all complete or one fails.

        Sleeps only when a full sweep completed nothing, so the polling slop is
        paid once for the whole set rather than once per handle.

        Records data-plane failures exactly as :meth:`_wait_for_xfer` does, for the
        same reason: a wedged QP yields neither a completion nor an ERR status, so
        the timeout is the only evidence anything went wrong, and recording it is
        what lets ``is_healthy()`` stop advertising this agent.
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        pending = list(handles)
        waited_on_something = bool(pending)
        wait_start = time.perf_counter()
        while pending:
            if (
                not poll_before_timeout
                and timeout_seconds is not None
                and time.perf_counter() - wait_start >= timeout_seconds
            ):
                self._data_plane_error = (
                    f"{label} timed out after {timeout_seconds:.1f}s with "
                    f"{len(pending)} transfer(s) outstanding and no error status "
                    f"from NIXL"
                )
                transfer_metrics.record_nixl_error("timeout")
                raise TimeoutError(
                    f"{label} timed out with {len(pending)} transfer(s) outstanding"
                )
            poll_before_timeout = False
            still_pending = []
            for handle in pending:
                status = self._agent.check_xfer_state(handle)
                if status in ("DONE", "SUCCESS"):
                    continue
                if status in ("ERR", "ERROR", "FAIL"):
                    self._data_plane_error = f"{label} failed with status {status}"
                    transfer_metrics.record_nixl_error("status_error")
                    raise RuntimeError(f"{label} failed with status {status}")
                still_pending.append(handle)
            if len(still_pending) == len(pending):
                time.sleep(0.001)
            pending = still_pending
        # Only once the whole set has completed, and only if there was a set. Nothing
        # is proven by waiting on no handles, and clearing per handle would let a
        # batch that failed on its last one report healthy. Health must not latch
        # either: a completed batch is proof the data plane works, so a worker
        # demoted for one transient timeout can return to READY.
        if waited_on_something:
            self._data_plane_error = None

    def _wait_for_xfer(
        self,
        handle: Any,
        timeout_seconds: float | None,
        label: str,
    ) -> None:
        """Poll a NIXL transfer handle until completion or failure."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        wait_start = time.perf_counter()
        while True:
            if (
                timeout_seconds is not None
                and time.perf_counter() - wait_start >= timeout_seconds
            ):
                # A timeout here is a data-plane failure even though NIXL never
                # reported one. When a QP is wedged the READ neither completes nor
                # transitions to ERR, so the handle stays incomplete and the
                # timeout is the only evidence that anything went wrong. Recording
                # it is what lets is_healthy() stop advertising this agent.
                self._data_plane_error = (
                    f"{label} timed out after {timeout_seconds:.1f}s with no "
                    f"completion and no error status from NIXL"
                )
                transfer_metrics.record_nixl_error("timeout")
                raise TimeoutError(f"{label} timed out")
            status = self._agent.check_xfer_state(handle)
            if status in ("DONE", "SUCCESS"):
                # A completed transfer is direct proof the data plane works, so it
                # clears any earlier failure. Without this the flag would latch for
                # the life of the process and a worker demoted for one transient
                # timeout could never return to READY, however healthy the fabric
                # became.
                self._data_plane_error = None
                return
            if status in ("ERR", "ERROR", "FAIL"):
                self._data_plane_error = f"{label} failed with status {status}"
                transfer_metrics.record_nixl_error("status_error")
                raise RuntimeError(f"{label} failed with status {status}")
            time.sleep(0.001)

    def fetch_remote_and_wait(
        self,
        remote_agent_name: str,
        ip: str,
        port: int,
        timeout_seconds: float = 120.0,
    ) -> None:
        """Fetch remote NIXL agent metadata via the P2P listen thread.

        Initiates an async fetch and polls until the remote agent's metadata
        is loaded locally. Used in P2P mode instead of add_remote_agent().
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")

        metadata_ip = _resolve_metadata_host(ip, port)
        logger.info(
            "Fetching remote metadata from %s at %s:%s (host=%s)",
            remote_agent_name, metadata_ip, port, ip,
        )
        self._agent.fetch_remote_metadata(remote_agent_name, metadata_ip, port)

        start = time.perf_counter()
        while True:
            if time.perf_counter() - start >= timeout_seconds:
                raise TimeoutError(
                    f"Timed out waiting for remote metadata from "
                    f"{remote_agent_name} at {ip}:{port}"
                )
            if self._agent.check_remote_metadata(remote_agent_name):
                logger.info(
                    f"Remote metadata loaded for {remote_agent_name} "
                    f"({time.perf_counter() - start:.2f}s)"
                )
                self._remote_agents[remote_agent_name] = (metadata_ip, port)
                return
            time.sleep(0.01)

    def add_remote_agent(self, source_metadata: bytes) -> str:
        """Load a remote NIXL agent from a metadata blob."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        remote_agent_name = self._agent.add_remote_agent(source_metadata)
        logger.info(
            "Loaded remote NIXL agent %s from metadata blob (%d bytes)",
            remote_agent_name,
            len(source_metadata),
        )
        self._remote_agents.setdefault(remote_agent_name, None)
        return remote_agent_name

    def send_local_metadata(self, host: str, port: int) -> None:
        """Advertise this agent to an existing NIXL metadata listener."""
        self._agent.send_local_metadata(ip_addr=_resolve_metadata_host(host, port), port=port)

    def has_remote_metadata(self, agent_name: str) -> bool:
        return self._agent.check_remote_metadata(agent_name)

    def send_notification(self, agent_name: str, message: bytes) -> None:
        self._agent.send_notif(agent_name, message)

    def receive_notifications(self) -> dict[str, list[bytes]]:
        return self._agent.get_new_notifs(backends=self._backends)

    def remove_remote_agent(self, remote_agent_name: str) -> bool:
        """Disconnect from a remote agent and drop its cached metadata.

        The counterpart to :meth:`add_remote_agent` and
        :meth:`fetch_remote_and_wait`. NIXL's ``invalidateRemoteMD`` both frees the
        cached metadata and disconnects the backend, so this is what returns the
        QP pair to a clean state instead of leaving it half-open.

        Returns True if NIXL accepted the removal. Never raises: this runs on
        teardown paths where the interesting failure has usually already happened,
        and masking it behind a cleanup error would be worse than logging it.
        """
        if self._agent is None:
            return False
        try:
            self._agent.remove_remote_agent(remote_agent_name)
        except Exception as exc:  # noqa: BLE001 - best-effort peer teardown
            # NOT_FOUND is expected if the peer was already invalidated, e.g. it
            # sent us NIXLCOMM:INVL on its way out.
            logger.warning(
                "Failed to remove remote NIXL agent %s: %s", remote_agent_name, exc
            )
            self._remote_agents.pop(remote_agent_name, None)
            return False
        self._remote_agents.pop(remote_agent_name, None)
        logger.info("Disconnected remote NIXL agent %s", remote_agent_name)
        return True

    def disconnect_remote_agents(self) -> int:
        """Disconnect every remote agent this manager loaded.

        Returns the number successfully disconnected. Iterates a copy because
        :meth:`remove_remote_agent` mutates the tracking map.
        """
        if self._agent is None or not self._remote_agents:
            return 0
        removed = 0
        for name in list(self._remote_agents):
            if self.remove_remote_agent(name):
                removed += 1
        return removed

    def receive_from_source(
        self,
        source_metadata: bytes,
        source_tensors: list[TensorDescriptor],
        timeout_seconds: float | None = None,
        remote_agent_name: str | None = None,
        require_exact_match: bool = False,
        destination_tensors: dict[str, torch.Tensor] | None = None,
        on_transfer_start: Callable[[], None] | None = None,
        release_source: Callable[[], None] | None = None,
    ) -> tuple[int, int, float]:
        """
        Receive weights from a remote source via NIXL RDMA.

        Matches source tensors to local tensors by name and issues per-tensor
        RDMA READs. Both sides may have registered either pools (MX_POOL_REG=1)
        or individual tensors; the addresses inside source_tensors and the
        local tensor data_ptrs are what NIXL prep_xfer_dlist resolves against
        the registered memory metadata.

        Args:
            source_metadata: NIXL metadata from the source agent (unused if
                remote_agent_name is set)
            source_tensors: Tensor descriptors from the source
            timeout_seconds: Maximum time to wait for transfer (None for no
                timeout)
            remote_agent_name: If set, use this pre-loaded agent (P2P mode)
                instead of calling add_remote_agent with source_metadata
                (centralized mode)
            require_exact_match: When True, also reject source-only tensors
                and a zero-match transfer. Used for cross-family (heterogeneous)
                transfers, where a name diff can mean vendor-specific hidden or
                derived tensors. Every mode rejects a local tensor the source
                does not provide, since it would keep its dummy values while
                RDMA reports success.
            destination_tensors: Optional registered destination catalog used for
                name matching. Defaults to the most recently registered catalog.
            on_transfer_start: Optional callback invoked immediately before the
                NIXL transfer is submitted.
            release_source: Retain this source lease if READ cleanup is pending;
                release it only after the outstanding requests can be freed.

        Returns:
            Tuple of (total_bytes, total_tensors, duration)

        Raises:
            ManifestMismatchError: On a size/dtype mismatch for a shared tensor,
                a local tensor missing from the source manifest, a nonempty
                source tensor without an address for an allocated local
                tensor, or a nonempty local tensor without an address. When
                ``require_exact_match`` is set, also on source-only tensors, any
                nonempty source tensor without an address, or a zero-match
                transfer.
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")

        if self.receive_cleanup_pending:
            raise RuntimeError("Previous model READ cleanup is still pending")

        start_time = time.perf_counter()
        self._accelerator_backend.set_device(self._device_id)
        local_tensors = (
            self._tensors if destination_tensors is None else destination_tensors
        )

        if remote_agent_name is None:
            add_start = time.perf_counter()
            remote_agent_name = self.add_remote_agent(source_metadata)
            add_time = time.perf_counter() - add_start
            logger.info(
                f"[TIMING] add_remote_agent: {add_time:.3f}s "
                f"(agent={remote_agent_name}, blob={len(source_metadata)} bytes)"
            )
        else:
            logger.info(f"Using pre-loaded remote agent {remote_agent_name}")

        # Match source tensors to local tensors by name and build raw
        # (addr, size, device_id) descriptor lists for both sides, grouped by
        # (remote, local) memory type because NIXL preps one type per list.
        match_start = time.perf_counter()
        groups: dict[
            tuple[int, int],
            tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]],
        ] = {}
        total_bytes = 0
        matched_tensors = 0
        receive_result = "complete"

        for src_tensor in source_tensors:
            local_tensor = local_tensors.get(src_tensor.name)
            if local_tensor is None:
                continue
            local_size = local_tensor.numel() * local_tensor.element_size()
            if local_size != src_tensor.size:
                transfer_metrics.record_nixl_receive("rejected")
                raise ManifestMismatchError(
                    f"Tensor '{src_tensor.name}' size mismatch: "
                    f"source={src_tensor.size} bytes, local={local_size} bytes"
                )
            local_dtype = str(local_tensor.dtype)
            if local_dtype != src_tensor.dtype:
                transfer_metrics.record_nixl_receive("rejected")
                raise ManifestMismatchError(
                    f"Tensor '{src_tensor.name}' dtype mismatch: "
                    f"source={src_tensor.dtype!r}, local={local_dtype!r}"
                )
            if src_tensor.mem_type not in _TENSOR_MEM_TYPES:
                transfer_metrics.record_nixl_receive("rejected")
                raise ManifestMismatchError(
                    f"Tensor '{src_tensor.name}' has unknown memory type "
                    f"{src_tensor.mem_type}"
                )
            matched_tensors += 1
            if not _has_memory_range(src_tensor.size, src_tensor.addr):
                if src_tensor.size > 0:
                    local_allocated = _has_memory_range(
                        local_size, local_tensor.data_ptr()
                    )
                    if require_exact_match or local_allocated:
                        transfer_metrics.record_nixl_receive("rejected")
                        raise ManifestMismatchError(
                            f"Tensor '{src_tensor.name}' has {src_tensor.size} "
                            "bytes but no source memory address"
                        )
                    receive_result = "partial"
                    logger.warning(
                        "Skipping %d bytes of tensor '%s': source published "
                        "no memory address, so the local tensor keeps its "
                        "current values",
                        src_tensor.size,
                        src_tensor.name,
                    )
                continue
            local_addr = local_tensor.data_ptr()
            if not _has_memory_range(local_size, local_addr):
                transfer_metrics.record_nixl_receive("rejected")
                raise ManifestMismatchError(
                    f"Tensor '{src_tensor.name}' has {local_size} "
                    "bytes but no local memory address"
                )
            local_mem_type = self._accelerator_backend.tensor_mem_type(local_tensor)
            remote_descs, local_descs = groups.setdefault(
                (src_tensor.mem_type, local_mem_type), ([], [])
            )
            remote_descs.append(
                (src_tensor.addr, src_tensor.size, src_tensor.device_id)
            )
            local_descs.append(
                (
                    local_addr,
                    local_size,
                    # NIXL registers host memory under device 0.
                    0
                    if local_mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
                    else self._device_id,
                )
            )
            total_bytes += src_tensor.size

        match_time = time.perf_counter() - match_start

        # Name-set diff between the source manifest and the locally registered
        # tensors.
        src_names = {s.name for s in source_tensors}
        local_only = sorted(set(local_tensors) - src_names)
        source_only = sorted(src_names - set(local_tensors))
        if local_only or (source_only and require_exact_match):
            # A local-only tensor keeps its dummy values while RDMA reports
            # success. Buffers are no exception: bare tensors derived from the
            # weights in process_weights_after_loading are adopted as buffers.
            # Cross-family transfers also reject source-only tensors, which can
            # be vendor-specific hidden or derived tensors.
            transfer_metrics.record_nixl_receive("rejected")
            raise ManifestMismatchError(
                "Tensor name mismatch between source manifest and local "
                f"registration: {len(local_only)} local-only "
                f"(first: {local_only[:5]}), "
                f"{len(source_only)} source-only "
                f"(first: {source_only[:5]})"
            )
        if source_only:
            # Downgrade the outcome rather than recording now: this path falls
            # through to the same return as a clean transfer, and recording here
            # would count the receive twice.
            receive_result = "partial"
            logger.warning(
                "Source manifest has %d tensors this target does not register "
                "(first: %s)",
                len(source_only),
                source_only[:10],
            )

        if matched_tensors == 0:
            if require_exact_match:
                transfer_metrics.record_nixl_receive("rejected")
                raise ManifestMismatchError(
                    "No matching tensors found for heterogeneous transfer"
                )
            logger.warning("No matching tensors found for transfer")
            transfer_metrics.record_nixl_receive("empty")
            return 0, 0, 0.0

        if not groups:
            logger.info("No payload to transfer for %d matching tensors", matched_tensors)
            transfer_metrics.record_nixl_receive(receive_result)
            return 0, matched_tensors, 0.0

        logger.info(
            f"[TIMING] match_tensors: {match_time:.3f}s "
            f"({matched_tensors} tensors, {total_bytes / 1e9:.2f} GB)"
        )

        # Prepare every group before starting any transfer, so a preparation
        # failure leaves local memory untouched and on_transfer_start unfired.
        prep_start = time.perf_counter()
        pending = _PendingWeightRead(local_tensors)
        self._pending_weight_read = pending
        handles = pending.handles
        transfer_failed = False
        try:
            for (remote_mem_type, local_mem_type), (
                remote_descs,
                local_descs,
            ) in groups.items():
                src_prepped = self._agent.prep_xfer_dlist(
                    agent_name=remote_agent_name,
                    xfer_list=remote_descs,
                    mem_type=self._nixl_mem_type_name(remote_mem_type),
                    backends=self._backends,
                )
                pending.descriptors.append(src_prepped)
                dst_prepped = self._agent.prep_xfer_dlist(
                    agent_name="",
                    xfer_list=local_descs,
                    mem_type=self._nixl_mem_type_name(local_mem_type),
                    backends=self._backends,
                )
                pending.descriptors.append(dst_prepped)
                indices = list(range(len(remote_descs)))
                handles.append(
                    self._agent.make_prepped_xfer(
                        operation="READ",
                        local_xfer_side=dst_prepped,
                        local_indices=indices,
                        remote_xfer_side=src_prepped,
                        remote_indices=indices,
                        backends=self._backends,
                    )
                )
            prep_time = time.perf_counter() - prep_start
            logger.info(
                f"[TIMING] prep_xfer_dlist: {prep_time:.3f}s ({len(handles)} groups)"
            )

            if on_transfer_start is not None:
                on_transfer_start()
            for handle in handles:
                # Submission can raise after posting only part of a request.
                pending.submitted += 1
                self._agent.transfer(handle)
            self._wait_for_xfers(handles, timeout_seconds, "Transfer")
            pending.completed = True
        except BaseException:
            transfer_failed = True
            raise
        finally:
            try:
                self._cleanup_weight_read()
            except Exception as error:
                pending.release_source = release_source
                self._register_atexit()
                self._data_plane_error = f"Model READ cleanup failed: {error}"
                if not transfer_failed:
                    raise
                logger.warning(self._data_plane_error)

        # CRITICAL: Synchronize the device to ensure RDMA writes are visible.
        # GPUDirect RDMA writes bypass torch streams, so we must sync.
        try:
            self._accelerator_backend.synchronize(self._device_id)
        except Exception as error:
            raise DeviceSynchronizationError(str(error)) from error

        duration = time.perf_counter() - start_time
        bandwidth_gbps = (total_bytes * 8) / (duration * 1e9) if duration > 0 else 0.0

        logger.info(
            f"Transfer complete: {matched_tensors} tensors, "
            f"{total_bytes / 1e9:.2f} GB in {duration:.2f}s "
            f"({bandwidth_gbps:.1f} Gbps)"
        )

        transfer_metrics.record_nixl_receive(receive_result)
        return total_bytes, matched_tensors, duration

    def execute_read_batch(
        self,
        remote_agent_name: str,
        ranges: list[tuple[int, int, int, int]],
        mem_type: str | None = None,
        timeout_seconds: float | None = None,
        local_mem_type: str | None = None,
    ) -> tuple[int, int, float]:
        """Issue one batched one-sided RDMA READ over arbitrary byte ranges.

        ``ranges`` is a list of ``(remote_addr, local_addr, nbytes,
        remote_device_id)``. Remote addresses must fall within memory the peer
        (``remote_agent_name``, pre-loaded via ``add_remote_agent``) registered;
        local addresses within memory this agent registered. Unlike
        ``receive_from_source`` (whole-tensor, name-matched), this reads the
        exact sub-tensor runs a reshard pull needs - one dest param filled from
        many non-contiguous source segments across a single READ.

        Equivalent to ``post_read_batch`` followed immediately by
        ``await_read_batches``, i.e. one peer at a time. Prefer posting several
        batches and awaiting them together when reading from multiple peers.

        Returns ``(total_bytes, num_reads, duration)``.
        """
        posted = self.post_read_batch(
            remote_agent_name, ranges, mem_type=mem_type, local_mem_type=local_mem_type
        )
        if posted is None:
            return 0, 0, 0.0
        return self.await_read_batches([posted], timeout_seconds=timeout_seconds)

    def post_read_batch(
        self,
        remote_agent_name: str,
        ranges: list[tuple[int, int, int, int]],
        mem_type: str | None = None,
        local_mem_type: str | None = None,
    ) -> PostedRead | None:
        """Prepare and post one batched RDMA READ **without** waiting for it.

        Same ``ranges`` contract as :meth:`execute_read_batch`. Returns ``None``
        when there are no bytes to move. Every returned :class:`PostedRead` must
        be handed to :meth:`await_read_batches`, which owns releasing the handle;
        dropping one leaks it.

        ``mem_type`` describes the remote memory; ``local_mem_type`` describes
        the destination and defaults to ``mem_type``. Pass
        ``local_mem_type="DRAM"`` to read remote accelerator memory into a
        registered pinned host buffer.
        """
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        ranges = [r for r in ranges if r[2] > 0]
        if not ranges:
            return None

        mem = mem_type or self._accelerator_backend.nixl_mem_type
        local_mem = local_mem_type or mem
        local_dev = 0 if local_mem == NIXL_DRAM_MEM_TYPE else self._device_id
        remote_descs = [
            (remote_addr, nbytes, dev) for (remote_addr, _local, nbytes, dev) in ranges
        ]
        local_descs = [
            (local_addr, nbytes, local_dev)
            for (_remote, local_addr, nbytes, _dev) in ranges
        ]

        # Diagnostic (DEBUG only): what we ask NIXL to READ from the remote.
        # NIXL_ERR_NOT_FOUND at prep means these (addr,size,dev) aren't in a
        # registered region of remote_agent_name as this agent knows it. Gated so
        # steady-state refits don't pay the check_remote_metadata call + formatting.
        if logger.isEnabledFor(logging.DEBUG):
            try:
                _known = self._agent.check_remote_metadata(remote_agent_name)
            except Exception as exc:  # noqa: BLE001 - diagnostics must never break the transfer
                _known = f"n/a ({exc!r})"
            logger.debug(
                "post_read_batch: agent=%s mem=%s reads=%d remote_metadata_loaded=%s remote_sample=%s local_dev=%d",
                remote_agent_name,
                mem,
                len(remote_descs),
                _known,
                [(hex(a), n, d) for (a, n, d) in remote_descs[:3]],
                self._device_id,
            )

        posted_at = time.perf_counter()
        try:
            src_prepped = self._agent.prep_xfer_dlist(
                agent_name=remote_agent_name,
                xfer_list=remote_descs,
                mem_type=mem,
                backends=self._backends,
            )
            dst_prepped = self._agent.prep_xfer_dlist(
                agent_name="",
                xfer_list=local_descs,
                mem_type=local_mem,
                backends=self._backends,
            )
            indices = list(range(len(ranges)))
            handle = self._agent.make_prepped_xfer(
                operation="READ",
                local_xfer_side=dst_prepped,
                local_indices=indices,
                remote_xfer_side=src_prepped,
                remote_indices=indices,
                backends=self._backends,
            )
        except Exception as exc:
            raise ReadPreparationError(str(exc)) from exc
        try:
            self._agent.transfer(handle)
        except Exception:
            # A submission error does not prove DMA stopped.
            self._release_xfer_handle(handle)
            raise

        return PostedRead(
            handle=handle,
            remote_agent_name=remote_agent_name,
            total_bytes=sum(nbytes for (_r, _l, nbytes, _d) in ranges),
            num_ranges=len(ranges),
            posted_at=posted_at,
        )

    def _release_xfer_handle(self, handle: Any) -> None:
        """Release one handle, never raising. Used on cleanup paths where a
        release failure must not mask the error that got us here.

        Logged at WARNING rather than DEBUG: a refused release leaks the
        descriptor list backing the transfer, and because every caller is a
        cleanup path the leak has no other symptom. At DEBUG it is invisible in
        production, where nobody runs the client at that level.
        """
        try:
            self._agent.release_xfer_handle(handle)
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the cause
            logger.warning("release_xfer_handle failed, handle leaked: %r", exc)

    def await_read_batches(
        self,
        posted: list,
        timeout_seconds: float | None = None,
    ) -> tuple[int, int, float]:
        """Wait for posted READ batches to complete, then release every handle.

        Accepts ``None`` entries so callers can pass ``post_read_batch`` results
        straight through. Releases all handles even when one transfer fails, and
        synchronizes the device once for the whole set rather than per batch.

        Returns ``(total_bytes, num_reads, duration)`` aggregated over the set.
        """
        batches = [p for p in posted if p is not None]
        if not batches:
            return 0, 0, 0.0

        try:
            self._wait_for_xfers(
                [p.handle for p in batches],
                timeout_seconds,
                "NIXL reshard READ batch",
                # Prefetched reads may have completed while the caller was busy.
                poll_before_timeout=True,
            )
        finally:
            for batch in batches:
                self._release_xfer_handle(batch.handle)

        self._accelerator_backend.synchronize(self._device_id)
        return (
            sum(p.total_bytes for p in batches),
            sum(p.num_ranges for p in batches),
            time.perf_counter() - min(p.posted_at for p in batches),
        )

    def register_dram_buffer(self, buffer: torch.Tensor) -> Any:
        """Register one CPU buffer as NIXL DRAM and refresh agent metadata."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        if buffer.device.type != "cpu":
            raise RuntimeError("NIXL DRAM buffer must be a CPU tensor")
        if buffer.dtype != torch.uint8:
            raise RuntimeError("NIXL DRAM buffer must use torch.uint8")
        if not buffer.is_contiguous():
            raise RuntimeError("NIXL DRAM buffer must be contiguous")

        registered = self._agent.register_memory([buffer], backends=self._backends)
        with self._dram_lock:
            self._dram_registrations.append((registered, buffer))
        self._metadata = self._agent.get_agent_metadata()
        return registered

    def refresh_agent_metadata(self) -> bytes:
        """Refresh and return agent metadata without registering new memory."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        self._metadata = self._agent.get_agent_metadata()
        return self._metadata

    def deregister_memory(self, registered: Any) -> None:
        """Deregister a memory descriptor returned by register_memory."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        if registered is not None:
            with self._dram_lock:
                if self._pending_dram_reads and any(
                    entry[0] is registered for entry in self._dram_registrations
                ):
                    raise NixlReadCleanupError("DRAM READ cleanup is incomplete")
                self._agent.deregister_memory(registered)
                self._dram_registrations = [
                    entry
                    for entry in self._dram_registrations
                    if entry[0] is not registered
                ]
            try:
                self._metadata = self._agent.get_agent_metadata()
            except Exception:
                self._metadata = b""
                logger.warning(
                    "Failed to refresh NIXL metadata after deregistration",
                    exc_info=True,
                )

    def _release_dram_read(self, read: _PendingDramRead) -> None:
        with self._dram_lock:
            try:
                if read.handle is not None:
                    self._agent.release_xfer_handle(read.handle)
                    read.handle = None
                for name in ("destination", "source"):
                    descriptor = getattr(read, name)
                    if descriptor is not None:
                        self._agent.release_dlist_handle(descriptor)
                        setattr(read, name, None)
            except Exception as exc:
                self._dram_read_error = str(exc)
                raise NixlReadCleanupError(f"DRAM READ release failed: {exc}") from exc
            self._pending_dram_reads.remove(read)

    def cleanup_dram_reads(self) -> None:
        """After receive tasks join, release completed or explicitly unposted READs.

        Active or unknown requests retain their memory; this does not cancel
        or wait for them.
        """
        first_error = None
        with self._dram_lock:
            for read in list(self._pending_dram_reads):
                try:
                    if read.submitted and not read.completed:
                        try:
                            status = self._agent.check_xfer_state(read.handle)
                        except _NIXL_NOT_POSTED_ERRORS:
                            read.submitted = False
                        else:
                            if status not in ("DONE", "SUCCESS"):
                                raise NixlReadCleanupError(
                                    f"DRAM READ cleanup is incomplete: {status}"
                                )
                            read.completed = True
                    self._release_dram_read(read)
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                self._dram_read_error = str(first_error)
                raise NixlReadCleanupError(
                    f"DRAM READ cleanup failed: {first_error}"
                ) from first_error
            self._dram_read_error = None

    def receive_dram_into_buffer(
        self,
        remote_agent_name: str,
        remote_addr: int,
        local_buffer: torch.Tensor,
        size: int,
        remote_device_id: int = 0,
        remote_mem_type: str = NIXL_DRAM_MEM_TYPE,
        timeout_seconds: float | None = None,
    ) -> float:
        """Read a remote DRAM range into a registered local CPU uint8 buffer."""
        if self._agent is None:
            raise RuntimeError("NIXL agent not initialized")
        if size < 0:
            raise ValueError("NIXL DRAM transfer size must be non-negative")
        if local_buffer.device.type != "cpu":
            raise RuntimeError("NIXL DRAM destination must be a CPU tensor")
        if local_buffer.dtype != torch.uint8:
            raise RuntimeError("NIXL DRAM destination must use torch.uint8")
        if not local_buffer.is_contiguous():
            raise RuntimeError("NIXL DRAM destination must be contiguous")
        if size > local_buffer.numel():
            raise ValueError(
                f"NIXL DRAM transfer size {size} exceeds destination buffer "
                f"size {local_buffer.numel()}"
            )
        if size == 0:
            return 0.0

        start_time = time.perf_counter()
        read = _PendingDramRead(local_buffer)
        with self._dram_lock:
            if self._dram_read_error is not None:
                raise NixlReadCleanupError(self._dram_read_error)
            self._pending_dram_reads.append(read)
        try:
            read.source = self._agent.prep_xfer_dlist(
                agent_name=remote_agent_name,
                xfer_list=[(remote_addr, size, remote_device_id)],
                mem_type=remote_mem_type,
                backends=self._backends,
            )
            read.destination = self._agent.prep_xfer_dlist(
                agent_name="",
                xfer_list=[(local_buffer.data_ptr(), size, 0)],
                mem_type=NIXL_DRAM_MEM_TYPE,
                backends=self._backends,
            )
            read.handle = self._agent.make_prepped_xfer(
                operation="READ",
                local_xfer_side=read.destination,
                local_indices=[0],
                remote_xfer_side=read.source,
                remote_indices=[0],
                backends=self._backends,
            )
            # Posting can raise after the native operation has already started.
            read.submitted = True
            self._agent.transfer(read.handle)

            self._wait_for_xfer(
                read.handle,
                timeout_seconds,
                "NIXL DRAM transfer",
            )
            read.completed = True
            self._release_dram_read(read)
            duration = time.perf_counter() - start_time
            logger.info(
                "NIXL DRAM READ complete: %.2f MiB in %.3fs",
                size / (1024 * 1024),
                duration,
            )
            return duration
        except BaseException as exc:
            if not read.submitted:
                self._release_dram_read(read)
            else:
                with self._dram_lock:
                    self._dram_read_error = str(exc)
            raise

    def is_healthy(self) -> bool:
        """Whether the agent is initialized and has no observed transfer failure."""
        if self._agent is None or len(self._metadata) == 0:
            return False
        return self._data_plane_error is None

    @property
    def data_plane_error(self) -> str | None:
        """Last data-plane failure observed on a transfer, or None."""
        return self._data_plane_error

    @property
    def receive_cleanup_pending(self) -> bool:
        return self._pending_weight_read is not None

    def retains_source_read(self, release_source: Callable[[], None]) -> bool:
        pending = self._pending_weight_read
        return pending is not None and pending.release_source == release_source

    def _cleanup_weight_read(self) -> None:
        pending = self._pending_weight_read
        if pending is None:
            return
        while pending.handles:
            handle = pending.handles[0]
            if not pending.completed and pending.submitted:
                try:
                    state = self._agent.check_xfer_state(handle)
                except _NIXL_NOT_POSTED_ERRORS:
                    pass
                else:
                    # NIXL latches ERR; it does not prove all UCX writes stopped.
                    if state in ("ERR", "ERROR", "FAIL"):
                        raise RuntimeError(
                            "Model READ cleanup cannot confirm completion after "
                            f"{state}; resources retained until process exit"
                        )
                    if state not in ("DONE", "SUCCESS"):
                        raise RuntimeError(f"Model READ cleanup is incomplete: {state}")
            self._agent.release_xfer_handle(handle)
            pending.handles.pop(0)
            pending.submitted = max(0, pending.submitted - 1)
        self._pending_weight_read = None
        if pending.release_source is not None:
            try:
                pending.release_source()
            except Exception:
                logger.warning(
                    "Failed to release completed model READ source lease", exc_info=True,
                )

    def shutdown(self) -> None:
        """Disconnect remote agents before releasing local NIXL resources."""
        self.cleanup_dram_reads()
        with self._dram_lock:
            while self._dram_registrations:
                registered, _buffer = self._dram_registrations[0]
                try:
                    self._agent.deregister_memory(registered)
                except Exception as exc:
                    raise NixlReadCleanupError(
                        f"DRAM deregistration failed: {exc}"
                    ) from exc
                del self._dram_registrations[0]
        self._cleanup_weight_read()
        if self._atexit_registered:
            atexit.unregister(self._shutdown_at_exit)
            self._atexit_registered = False
        disconnected = self.disconnect_remote_agents()
        if self._agent is not None:
            for registered in reversed(self._registered_memory):
                try:
                    self._agent.deregister_memory(registered)
                except Exception:
                    logger.warning(
                        "Failed to deregister NIXL memory during shutdown",
                        exc_info=True,
                    )
        self._registered_memory = []
        self._base_registration_ranges = []
        self._appended_registrations = {}
        self._agent = None
        self._metadata = b""
        self._tensor_descriptors = []
        self._tensors = {}
        self._remote_agents = {}
        logger.info(
            "NixlTransferManager shutdown complete (%d remote agent(s) disconnected)",
            disconnected,
        )
