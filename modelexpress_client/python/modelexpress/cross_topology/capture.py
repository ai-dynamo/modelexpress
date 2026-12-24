# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture original checkpoint tensors before an engine changes their layout."""

import hashlib
import math

import torch

_CAPTURE_CHUNK_BYTES = 64 * 1024**2


def tensor_digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def checkpoint_dtype(name):
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"unsupported checkpoint dtype: {name}")
    return dtype


class CheckpointCapture:
    """Retain disjoint copies before the native loader can mutate its inputs."""

    def __init__(
        self, rank, tp, device, max_bytes, *, pin_memory=False, cache_filter=None
    ):
        if not 0 <= rank < tp:
            raise ValueError("invalid source TP rank")
        self.rank, self.tp, self.device = rank, tp, device
        self.max_bytes = max_bytes
        self.pin_memory = pin_memory
        self.catalog = {}
        self.shards = {}
        self.arenas = []
        self.allocated_bytes = 0
        # Separate cacheable inputs from matrices already served by another
        # registration so a GPU mirror never duplicates an entire expert bank.
        self.cache_filter = cache_filter
        self.cache_arenas = []
        self._pools = {}
        self.bytes = 0
        self.complete = False
        self.failure = None

    def __call__(self, weights):
        for name, tensor in weights:
            self._capture(name, tensor)
            yield name, tensor
        self.complete = True

    def during_load(self, weights):
        # Keep supplying native inputs after a staging failure so peers can
        # finish any engine collectives before voting down the publication.
        for name, tensor in weights:
            if self.failure is None:
                try:
                    self._capture(name, tensor)
                except Exception as exc:  # noqa: BLE001 - report after native load
                    self.failure = f"{type(exc).__name__}: {exc}"
            yield name, tensor
        self.complete = self.failure is None

    def _capture(self, name, tensor):
        if name in self.catalog:
            raise ValueError(f"duplicate checkpoint tensor: {name}")
        if tensor.layout != torch.strided or tensor.numel() == 0:
            raise ValueError(f"unsupported checkpoint tensor: {name}")
        shape = tuple(tensor.shape)
        self.catalog[name] = {
            "shape": list(shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        offset = [0] * tensor.ndim
        if tensor.ndim:
            start = shape[0] * self.rank // self.tp
            end = shape[0] * (self.rank + 1) // self.tp
            offset[0] = start
            view = tensor[start:end]
        else:
            view = tensor if self.rank == 0 else None
        if view is not None and view.numel():
            self.bytes += view.numel() * view.element_size()
            if self.bytes > self.max_bytes:
                raise ValueError("captured source shards exceed staging budget")
            # Copy before the native loader can mutate the original input.
            cacheable = self.cache_filter is None or self.cache_filter(name)
            retained = self._allocate(view.shape, view.dtype, cacheable)
            retained.copy_(view.detach())
            self.shards[name] = (retained, tuple(offset), shape)

    def _allocate(self, shape, dtype, cacheable):
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        arena, used = self._pools.get(cacheable, (None, 0))
        offset = (used + 255) // 256 * 256
        if arena is None or offset + nbytes > arena.numel():
            available = self.max_bytes - self.allocated_bytes
            if nbytes > available:
                raise ValueError("source capture allocation exceeds staging budget")
            size = min(max(_CAPTURE_CHUNK_BYTES, nbytes), available)
            arena = torch.empty(
                size, dtype=torch.uint8, device=self.device, pin_memory=self.pin_memory
            )
            self.arenas.append(arena)
            if cacheable:
                self.cache_arenas.append(arena)
            self.allocated_bytes += size
            offset = 0
        self._pools[cacheable] = arena, offset + nbytes
        return arena[offset : offset + nbytes].view(dtype).reshape(shape)

    def validate_group(self, adapter):
        state = (self.complete, self.catalog)
        states = adapter.all_gather_state(state)
        if not self.complete or not self.catalog or any(s != state for s in states):
            raise ValueError("source ranks must consume the same complete HF stream")
