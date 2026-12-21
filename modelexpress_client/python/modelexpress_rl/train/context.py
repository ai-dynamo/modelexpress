# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit trainer-engine selection for full-tensor publication."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch


_Reader = tuple[str | None, int, str]


class _PublishBucket(Protocol):
    def __call__(
        self,
        readers: frozenset[_Reader],
        pack: Callable[[torch.Tensor], Mapping[str, torch.Tensor]],
        *,
        checksum: bool = False,
    ) -> None: ...


class BufferedTensorSource(Protocol):
    """Single producer with stable pinned slots and reader IDs across versions."""

    @property
    def buffers(self) -> Sequence[torch.Tensor]: ...

    @property
    def readers(self) -> frozenset[_Reader]:
        """Each reader is (engine endpoint or None, engine rank, runner role)."""
        ...

    def subscribe(
        self,
        *,
        on_bucket: _PublishBucket,
        on_finish: Callable[[], None],
    ) -> None:
        """Replace callbacks for this version without producing during subscription.

        Call on_bucket(readers, pack) serially, optionally passing checksum=True.
        The callback blocks until a slot is free,
        then calls pack(slot) for named views into that slot. Propagate errors
        and call on_finish() once production ends, including on packing failure.
        """
        ...


class TrainerEngineContext:
    """Identifies the trainer engine that owns the published tensors."""


@dataclass(frozen=True)
class BufferedTrainerContext(TrainerEngineContext):
    """Select reusable host slots packed by the trainer."""


@dataclass(frozen=True)
class FSDPTrainerContext(TrainerEngineContext):
    """Select FSDP/DTensor tensor capture and geometry."""

    wire_dtype_overrides: Mapping[str, torch.dtype] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Exact floating state-dict names to transfer as FP16, BF16 or FP32.

    Other floating tensors use BF16; non-floating tensors retain their dtype.
    """


@dataclass(frozen=True)
class MegatronTrainerContext(TrainerEngineContext):
    """Select Megatron tensor capture and geometry."""


__all__ = [
    "BufferedTensorSource",
    "FSDPTrainerContext",
    "MegatronTrainerContext",
    "TrainerEngineContext",
]
