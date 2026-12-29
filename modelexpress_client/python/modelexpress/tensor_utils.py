# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor collection, inspection, and registration utilities for MxModelLoader."""

from __future__ import annotations

import logging
import types
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import cast

import torch
import torch.nn as nn

from .accelerators import AcceleratorBackend, CudaAcceleratorBackend
from .accelerators.npu_storage import describe_npu_storage

logger = logging.getLogger("modelexpress.tensor_utils")


def _resolve_accelerator_backend(
    accelerator_backend: AcceleratorBackend | None,
) -> AcceleratorBackend:
    return accelerator_backend or CudaAcceleratorBackend()


# Bounds the int64 scratch per chunk to 8x this many bytes.
_CHECKSUM_CHUNK_BYTES = 16 * 1024 * 1024


def safe_checksum(tensor: torch.Tensor) -> str:
    """Compute a fast fingerprint of tensor contents, staying on GPU when possible.

    Uses position-weighted mixing with Knuth's multiplicative constant so that
    permutations of the same bytes and compensating ±1 byte pairs produce
    different fingerprints — a plain byte sum collides on both.
    """
    try:
        t = tensor.detach().contiguous()
        if t.dim() == 0:
            t = t.unsqueeze(0)
        flat = t.reshape(-1).view(torch.uint8)
        total = torch.zeros((), device=flat.device, dtype=torch.int64)
        for start in range(0, flat.numel(), _CHECKSUM_CHUNK_BYTES):
            chunk = flat[start:start + _CHECKSUM_CHUNK_BYTES]
            idx = torch.arange(
                start, start + chunk.numel(), device=flat.device, dtype=torch.int64
            )
            weights = (idx * 2654435761 + 1) & 0xFFFFFFFF
            mixed = (chunk.to(torch.int64) * weights) & 0xFFFFFFFF
            total = (total + mixed.sum()) & 0xFFFFFFFF
        return format(total.item(), "08x")
    except Exception as e:
        return f"err:{e}"


def _register_bare_buffer(module: nn.Module, name: str, value: torch.Tensor) -> None:
    """Register a non-persistent buffer without shadowing it with a class default."""
    for cls in type(module).__mro__:
        if name in vars(cls):
            default = vars(cls)[name]
            if not isinstance(default, property):
                def get_buffer(instance):
                    buffers = instance._buffers
                    if name in buffers:
                        return buffers[name]
                    if name in instance.__dict__:
                        return instance.__dict__[name]
                    getter = getattr(default, "__get__", None)
                    return getter(instance, type(instance)) if getter is not None else default

                def set_default(instance, new_value):
                    instance.__dict__[name] = new_value

                def delete_default(instance):
                    del instance.__dict__[name]

                setattr(type(module), name, property(get_buffer, set_default, delete_default))
            module._buffers[name] = value
            module._non_persistent_buffers_set.add(name)
            break
    else:
        module.register_buffer(name, value, persistent=False)


@contextmanager
def capture_tensor_attrs(accelerator_backend: AcceleratorBackend):
    """Intercept bare accelerator tensor assignments during post-load processing.

    vLLM's post-processing (quant methods, attention backends) may create
    tensor attributes via plain setattr (e.g. self.W_UV = tensor) instead
    of register_buffer. These are invisible to named_parameters/named_buffers
    and would be missing from the RDMA manifest.

    This context manager patches nn.Module.__setattr__ to auto-promote such
    tensors to non-persistent buffers, making them discoverable by
    named_buffers() and thus included in the manifest.
    """
    original_setattr = nn.Module.__setattr__

    def capturing_setattr(self, name, value):
        if (isinstance(value, torch.Tensor)
                and not isinstance(value, nn.Parameter)
                and accelerator_backend.is_accel_tensor(value)
                and name not in self._parameters
                and name not in self._buffers
                and name not in self._modules):
            if name in vars(self):
                delattr(self, name)
            _register_bare_buffer(self, name, value)
            logger.debug(
                "Captured bare accelerator tensor: %s.%s (shape=%s, dtype=%s)",
                type(self).__name__, name, list(value.shape), value.dtype,
            )
        else:
            original_setattr(self, name, value)

    nn.Module.__setattr__ = capturing_setattr
    try:
        yield
    finally:
        nn.Module.__setattr__ = original_setattr


def _has_own_dict(obj: object) -> bool:
    """Whether obj carries an instance dict worth walking.

    ``hasattr`` reaches ``__getattr__`` on objects without a real ``__dict__``,
    and a lazy proxy can raise there, so a raising probe means "not a
    container" rather than aborting the whole scan.
    """
    try:
        return hasattr(obj, "__dict__")
    except Exception:
        return False


def _find_hidden_accel_tensors(
    obj: object,
    visited: set[int],
    accelerator_backend: AcceleratorBackend,
    depth: int = 0,
    *,
    exclude: Callable[[object], bool] | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Recursively find accelerator tensors in a non-Module Python object graph.

    Known limitation: objects using ``__slots__`` are skipped because they
    lack ``__dict__``. No current vLLM quant class uses slots, but any
    upstream adoption would silently cause hidden tensors to be missed —
    which is exactly the bug class this function exists to fix.
    """
    if depth > 20 or id(obj) in visited:
        return []
    visited.add(id(obj))

    if exclude is not None and exclude(obj):
        return []

    results: list[tuple[str, torch.Tensor]] = []

    if isinstance(obj, torch.Tensor):
        tensor = cast(torch.Tensor, obj)
        if accelerator_backend.is_accel_tensor(tensor) and tensor.numel() > 0:
            results.append(("t", tensor))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(list(obj)):
            for path, tensor in _find_hidden_accel_tensors(
                item,
                visited,
                accelerator_backend,
                depth + 1,
                exclude=exclude,
            ):
                results.append((f"{i}_{path}", tensor))
    elif isinstance(obj, dict):
        # snapshot: traversal can trigger lazy attributes that mutate the
        # container we are walking (seen on SGLang's K3 object graph)
        for k, v in list(obj.items()):
            for path, tensor in _find_hidden_accel_tensors(
                v,
                visited,
                accelerator_backend,
                depth + 1,
                exclude=exclude,
            ):
                results.append((f"{k}_{path}", tensor))
    elif not isinstance(obj, (type, nn.Module, types.ModuleType)) and _has_own_dict(
        obj
    ):
        # Module objects are import registries, not tensor containers, and
        # walking them trips lazy-import machinery (transformers' _LazyModule
        # raises for classes absent from the installed version). Any attribute
        # may also be a property that raises, so failures skip that attribute
        # rather than taking the whole registration down.
        for attr_name, attr_val in list(vars(obj).items()):
            if attr_name.startswith("__"):
                continue
            try:
                nested = _find_hidden_accel_tensors(
                    attr_val,
                    visited,
                    accelerator_backend,
                    depth + 1,
                    exclude=exclude,
                )
            except Exception as exc:
                logger.debug(
                    "Skipping attribute %s on %s while scanning for hidden "
                    "tensors: %s",
                    attr_name, type(obj).__name__, exc,
                )
                continue
            for path, tensor in nested:
                results.append((f"{attr_name}_{path}", tensor))

    return results


#: Attribute names never adopted into the RDMA manifest, however many
#: accelerator tensors they hold.
#:
#: ``kv_cache`` is runtime inference state, not weight-derived state. vLLM's
#: Mamba/GDN layers keep their conv/ssm state in a plain tuple
#: (``mamba/abstract.py``: ``self.kv_cache = tuple(states)``), which is exactly
#: the shape of object this function recurses into, so without an exclusion the
#: state tensors get adopted and published like weights. Three reasons not to:
#:
#:   * the target allocates its own KV cache and wakes it separately from
#:     weights, so a source's cache is never what it should be running on;
#:   * the entries are per-sequence state, meaningless to another replica; and
#:   * they are non-contiguous views into the KV-cache arena, so
#:     collect_module_tensors widens each to its whole underlying storage --
#:     1.48 GiB per layer against a 68 MB tensor. On a Qwen3-Next-80B restore
#:     that added 18.6 GB to the manifest and made registration fail outright:
#:     the arena is multi-handle VMM memory, and ibv_reg_mr rejects a range
#:     spanning cuMemCreate boundaries with EFAULT, which fails the whole
#:     transfer.
#:
#: Only reachable after a restore: on a cold load the attribute still holds
#: placeholder empty tensors, which are skipped for having no elements.
#:
#: ``aot_compiled_fn`` is the torch.compile artifact vLLM attaches to the model
#: after warmup. Its example inputs are accelerator tensors, so a reload --
#: which discovers tensors on an already compiled model -- would publish them
#: as weights: a cold-loaded target never has them, and a reloaded one would
#: have its own overwritten.
_NEVER_ADOPTED_ATTRS = frozenset({"kv_cache", "aot_compiled_fn"})


def adopt_hidden_tensors(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    exclude: Callable[[object], bool] | None = None,
) -> int:
    """Register hidden accelerator tensors as module buffers for RDMA transfer.

    process_weights_after_loading may create accelerator tensors stored on plain
    Python objects attached to modules (e.g. quant configs, kernel objects,
    dataclasses) rather than as nn.Module parameters or buffers. These are
    invisible to named_parameters()/named_buffers() and thus missing from
    the RDMA manifest, causing incorrect inference on the target.

    This function scans each module's non-Module attributes recursively for
    any accelerator tensors not already registered, and adopts them as
    non-persistent buffers so they appear in the manifest and get transferred.
    The optional exclude predicate skips engine-owned objects and their subtrees.

    Attributes named in _NEVER_ADOPTED_ATTRS are skipped: the scan is looking
    for weight-derived state, and not every tensor hanging off a module is that.
    """
    import time
    start = time.perf_counter()
    backend = _resolve_accelerator_backend(accelerator_backend)

    existing_ptrs: set[int] = set()
    for _, p in model.named_parameters():
        existing_ptrs.add(p.data_ptr())
    for _, b in model.named_buffers():
        existing_ptrs.add(b.data_ptr())

    adopted = 0
    for _module_name, module in model.named_modules():
        for attr_name in list(vars(module)):
            if attr_name in _NEVER_ADOPTED_ATTRS:
                continue
            attr_val = getattr(module, attr_name, None)
            if attr_val is None:
                continue
            if isinstance(attr_val, (torch.Tensor, nn.Parameter, nn.Module)):
                continue

            tensors = _find_hidden_accel_tensors(
                attr_val,
                visited=set(),
                accelerator_backend=backend,
                exclude=exclude,
            )
            for tensor_path, tensor in tensors:
                if tensor.data_ptr() in existing_ptrs:
                    continue
                safe_path = (
                    tensor_path.replace(".", "__dot__")
                    .replace("[", "")
                    .replace("]", "")
                )
                buf_name = f"_mx_{attr_name}_{safe_path}"
                if hasattr(module, buf_name):
                    suffix = 0
                    while hasattr(module, f"{buf_name}_{suffix}"):
                        suffix += 1
                    buf_name = f"{buf_name}_{suffix}"
                module.register_buffer(buf_name, tensor, persistent=False)
                existing_ptrs.add(tensor.data_ptr())
                adopted += 1
                logger.debug(
                    "Adopted hidden tensor: %s.%s "
                    "(shape=%s, dtype=%s, from %s.%s)",
                    _module_name, buf_name,
                    list(tensor.shape), tensor.dtype,
                    type(attr_val).__name__, tensor_path,
                )

    elapsed = time.perf_counter() - start
    if adopted:
        logger.info(
            f"Adopted {adopted} hidden accelerator tensors as module buffers "
            f"in {elapsed:.3f}s"
        )
    else:
        logger.debug(f"No hidden accelerator tensors found ({elapsed:.3f}s)")
    return adopted


def adopt_bare_tensors(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
) -> int:
    """Promote bare accelerator tensor attributes to non-persistent buffers.

    What capture_tensor_attrs would have done had this process run the
    post-load processing: a model another loader loaded keeps its W_UV-style
    tensors as plain attributes, which discover_tensors would otherwise miss.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    adopted = 0
    for _, module in model.named_modules():
        for name, value in list(vars(module).items()):
            if (
                name in _NEVER_ADOPTED_ATTRS
                or not isinstance(value, torch.Tensor)
                or isinstance(value, nn.Parameter)
                or not backend.is_accel_tensor(value)
            ):
                continue
            delattr(module, name)
            _register_bare_buffer(module, name, value)
            adopted += 1
    return adopted


def iter_module_tensors(
    module: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    include_host_parameters: bool = False,
) -> list[tuple[str, torch.Tensor, str]]:
    """Iterate over all accelerator tensors in a module tree.

    Uses named_parameters() and named_buffers() to discover tensors.
    When used with capture_tensor_attrs() wrapping process_weights_after_loading,
    bare tensor attributes (e.g. W_UV, W_UK_T) are auto-promoted to
    non-persistent buffers and thus included in named_buffers().

    With ``include_host_parameters``, parameters in host memory are included
    too (e.g. DeepSeek V4.1 Engram tables in pinned host memory). Host buffers
    are not, since they tend to be process-local state.

    Returns:
        List of (qualified_name, tensor, tensor_type) tuples for each
        accelerator tensor.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    results: list[tuple[str, torch.Tensor, str]] = []

    for name, param in module.named_parameters():
        if _discovers_parameter(param, backend, include_host_parameters):
            results.append((name, param, "parameter"))

    for name, buf in module.named_buffers():
        if backend.is_accel_tensor(buf):
            results.append((name, buf, "buffer"))

    return results


def _discovers_parameter(
    param: torch.Tensor,
    backend: AcceleratorBackend,
    include_host_parameters: bool,
) -> bool:
    return backend.is_accel_tensor(param) or (
        include_host_parameters and param.device.type == "cpu"
    )


def undiscovered_parameters(
    module: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    include_host_parameters: bool = False,
) -> list[str]:
    """Return names of non-empty parameters in memory that tensor discovery
    does not collect from.

    A target would keep its initial values for these, e.g. DeepSeek V4.1
    Engram tables in pinned host memory when host parameters are not
    discovered, or a parameter left on the ``meta`` device.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    return [
        name
        for name, param in module.named_parameters()
        if param.numel() > 0
        and not _discovers_parameter(param, backend, include_host_parameters)
    ]


def storage_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat contiguous uint8 view of a tensor's underlying storage.

    For RDMA we transfer raw storage bytes. Both source and target run
    the same post-processing on the same model architecture, so they
    produce identical storage layouts (same sizes, strides, offsets).
    Transferring the full storage block ensures all views into it
    (including partial views like MLA's W_UV and W_UK_T which share
    storage from a dequantized intermediate) get correct data.

    Multiple tensors sharing the same storage are deduplicated by start
    address and byte length in the caller, so only one transfer per storage
    block.
    """
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )


# Peer addresses that symmetric-memory rendezvous handed to this process.
_symmetric_memory_pointers: set[int] = set()

# Pointer tables hold a few entries per rank; this bounds the host reads.
_MAX_POINTER_TABLE_NUMEL = 4096


@contextmanager
def record_symmetric_memory_pointers():
    """Remember the peer addresses symmetric-memory rendezvous returns.

    The addresses are valid only in the process that ran the rendezvous, so a
    tensor holding them is process-local state, whatever module owns it.
    """
    try:
        import torch.distributed._symmetric_memory as symm_mem
    except ImportError:
        yield
        return

    rendezvous = symm_mem.rendezvous

    def recording_rendezvous(*args, **kwargs):
        handle = rendezvous(*args, **kwargs)
        _symmetric_memory_pointers.update(handle.buffer_ptrs)
        _symmetric_memory_pointers.update(handle.signal_pad_ptrs)
        _symmetric_memory_pointers.discard(0)
        return handle

    symm_mem.rendezvous = recording_rendezvous
    try:
        yield
    finally:
        symm_mem.rendezvous = rendezvous


def symmetric_memory_pointer_tables(model: nn.Module) -> list[torch.Tensor]:
    """Integer buffers holding peer addresses from this process's rendezvous."""
    if not _symmetric_memory_pointers:
        return []
    tables = [
        buffer
        for _, buffer in model.named_buffers()
        if buffer.dtype == torch.int64
        and 0 < buffer.numel() <= _MAX_POINTER_TABLE_NUMEL
        and buffer.is_contiguous()
        and not _symmetric_memory_pointers.isdisjoint(buffer.flatten().tolist())
    ]
    if tables:
        logger.info("Keeping %d symmetric-memory pointer tables local", len(tables))
    return tables


def collect_module_tensors(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    preserve_local: Iterable[torch.Tensor] = (),
    local_buffer_names: tuple[str, ...] = (),
    include_host_parameters: bool = False,
) -> dict[str, torch.Tensor]:
    """Collect all accelerator tensors from a module tree into a flat dict.

    Uses iter_module_tensors (named_parameters + named_buffers) to find
    tensors, then returns them as a name -> tensor mapping suitable for
    NIXL registration. Bare tensor attributes created during
    process_weights_after_loading are captured as non-persistent buffers
    by the capture_tensor_attrs context manager.

    Contiguous tensors are registered directly. Non-contiguous tensors
    (DeepGemm TMA-aligned FP8 scales, MLA dequantized projections)
    are registered as a flat byte view of their full underlying storage,
    named as ``name.__storage``. This transfers the raw bytes correctly
    because both source and target have identical storage layouts.
    Multiple views into the same storage (e.g. W_UV and W_UK_T sharing
    a dequantized intermediate) are deduplicated so the storage is
    transferred only once.

    Deduplication is by start address and byte length. Entries that start at
    the same address keep only the longest range, regardless of which is visited first:
    a shorter range at that address is covered by it, while keeping the
    shorter one would leave the rest of the longer one untransferred.

    Zero-element tensors retain their original names and bypass pointer-based
    deduplication because distinct empty tensors can share a null data_ptr.

    Engine-owned contiguous ``preserve_local`` tensors and buffer aliases fully
    inside their byte ranges are omitted before deduplication. A parameter or
    wider transfer overlapping local state is a classification conflict and
    raises rather than silently dropping required data or overwriting state.

    With ``include_host_parameters``, parameters in host memory are collected
    too.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    local_ranges: dict[torch.device, set[tuple[int, int]]] = {}
    for local in preserve_local:
        if local.numel() == 0 or not _discovers_parameter(
            local, backend, include_host_parameters
        ):
            continue
        if backend.name == "npu" and backend.is_accel_tensor(local):
            local_size, _ = describe_npu_storage(local)
        elif not local.is_contiguous():
            raise ValueError("Local runtime tensors must be contiguous")
        else:
            local_size = local.numel() * local.element_size()
        start = local.data_ptr()
        local_ranges.setdefault(local.device, set()).add(
            (start, start + local_size)
        )

    def overlaps_local(tensor: torch.Tensor) -> bool:
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        return any(
            start < right and left < end
            for left, right in local_ranges.get(tensor.device, ())
        )

    tensors: dict[str, torch.Tensor] = {}
    # start address -> (byte length, catalog key) of the entry kept there
    kept_at: dict[int, tuple[int, str]] = {}
    storage_view_count = 0
    skipped_duplicate = 0

    def keep(key: str, entry: torch.Tensor, nbytes: int | None = None) -> bool:
        """Add ``entry`` unless an entry at the same start address already
        covers it; replace a shorter entry at that address."""
        nonlocal storage_view_count, skipped_duplicate
        ptr = entry.data_ptr()
        if nbytes is None:
            nbytes = entry.numel() * entry.element_size()
        prev = kept_at.get(ptr)
        if prev is not None:
            prev_nbytes, prev_key = prev
            skipped_duplicate += 1
            if nbytes <= prev_nbytes:
                logger.debug(
                    f"Skipping duplicate tensor '{key}' (covered by "
                    f"'{prev_key}' at the same data_ptr)"
                )
                return False
            logger.debug(
                f"Replacing '{prev_key}' ({prev_nbytes} bytes) with '{key}' "
                f"({nbytes} bytes) at the same data_ptr"
            )
            del tensors[prev_key]
            if prev_key.endswith(".__storage"):
                storage_view_count -= 1
        kept_at[ptr] = (nbytes, key)
        tensors[key] = entry
        return True

    for name, tensor, tensor_type in iter_module_tensors(
        model, backend, include_host_parameters=include_host_parameters
    ):
        if tensor_type == "buffer" and name.rsplit(".", 1)[-1] in local_buffer_names:
            continue
        t = tensor.data if hasattr(tensor, "data") else tensor

        if t.numel() == 0:
            tensors[name] = t
            continue

        # Preserve the NPU layout before any generic flat byte view can erase it.
        ranges = local_ranges.get(t.device, ())
        npu_size = None
        if backend.name == "npu" and backend.is_accel_tensor(t):
            try:
                npu_size, _ = describe_npu_storage(t)
            except ValueError as exc:
                if ranges and tensor_type == "buffer":
                    start = t.data_ptr()
                    span = 1 + sum(
                        (size - 1) * stride
                        for size, stride in zip(t.shape, t.stride())
                    )
                    end = start + span * t.element_size()
                    if any(left <= start and end <= right for left, right in ranges):
                        logger.debug("Preserving local runtime tensor '%s'", name)
                        continue
                raise ValueError(f"Cannot transfer '{name}': {exc}") from exc
        if ranges:
            start = t.data_ptr()
            span = 1 + sum(
                (size - 1) * stride for size, stride in zip(t.shape, t.stride())
            )
            end = start + (npu_size if npu_size is not None else span * t.element_size())
            if any(start < right and left < end for left, right in ranges):
                if tensor_type == "buffer" and any(
                    left <= start and end <= right for left, right in ranges
                ):
                    logger.debug("Preserving local runtime tensor '%s'", name)
                    continue
                raise ValueError(
                    f"Transfer tensor '{name}' overlaps local runtime state"
                )

        if npu_size is not None or t.is_contiguous():
            keep(name, t, npu_size)
        else:
            sv = storage_view(t)
            if overlaps_local(sv):
                raise ValueError(
                    f"Transfer tensor '{name}.__storage' overlaps local runtime state"
                )
            if not keep(f"{name}.__storage", sv):
                continue
            storage_view_count += 1
            ptr = sv.data_ptr()
            # A storage view covers the whole underlying storage, not the
            # tensor, so it can be orders of magnitude larger than the weight
            # that produced it, and can span more than one allocation -- which
            # ibv_reg_mr rejects. When registration fails the log gives only an
            # address and a length, so record both here to make the region
            # identifiable after the fact.
            logger.debug(
                f"Storage view '{name}.__storage': addr=0x{ptr:x} "
                f"bytes={sv.numel()} (tensor itself: "
                f"{t.numel() * t.element_size()} bytes)"
            )

    if storage_view_count:
        logger.info(
            f"Registered {storage_view_count} non-contiguous tensors "
            f"via storage-level byte transfer"
        )
    if skipped_duplicate:
        logger.info(f"Skipped {skipped_duplicate} duplicate tensors (tied weights)")
    return tensors


def log_tensor_summary(
    tensors: dict[str, torch.Tensor], global_rank: int, label: str
) -> None:
    """Log a summary of tensor count, total size, and optionally per-tensor checksums.

    At DEBUG level, logs a checksum for every tensor. Expensive (GPU reduction
    per tensor) — enable via MODEL_EXPRESS_LOG_LEVEL=DEBUG.
    """
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    logger.info(
        f"[Worker {global_rank}] {label}: {len(tensors)} tensors ({total_size / 1e9:.2f} GB)"
    )

    if logger.isEnabledFor(logging.DEBUG):
        for name, t in tensors.items():
            checksum = safe_checksum(t)
            logger.debug(
                f"[Worker {global_rank}] [CHECKSUM] {label} | {name} | "
                f"shape={list(t.shape)} dtype={t.dtype} | {checksum}"
            )
