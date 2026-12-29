# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered partial writes shared by the direct and layerwise installers."""

from dataclasses import dataclass
from math import prod

import torch

from modelexpress_rl.refit.reshard.types import IncompleteRefit, RecordedCopy


@dataclass(frozen=True)
class ReplayChunk:
    """Position within one captured write, in logical row-major elements."""

    index: int
    offset: int


@dataclass
class ReplayCursor:
    index: int = 0
    offset: int = 0

    def advance(
        self,
        position: int | ReplayChunk,
        recorded: RecordedCopy,
        source: torch.Tensor,
        total: int,
    ) -> bool:
        """Validate a piece and return whether it completes the current write."""
        chunked = isinstance(position, ReplayChunk)
        index = position.index if chunked else position
        offset = position.offset if chunked else 0
        if index != self.index or index >= total or offset != self.offset:
            raise IncompleteRefit("source replay is not in recorded order")
        if chunked:
            self.offset += source.numel()
            size = prod(recorded.dest_shape)
            if not source.numel() or self.offset > size:
                raise IncompleteRefit("invalid source replay chunk size")
            if self.offset < size:
                return False
        self.index += 1
        self.offset = 0
        return True


def copy_chunk(destination: torch.Tensor, offset: int, source: torch.Tensor) -> None:
    """Copy a linear interval through destination views without flattening storage."""
    if offset + source.numel() > destination.numel():
        raise IncompleteRefit("source replay chunk exceeds its destination")
    if destination.is_contiguous():
        torch.Tensor.copy_(
            destination.view(-1).narrow(0, offset, source.numel()), source
        )
        return

    # A partial first or last row may require descending into the next axis.
    # Copy all complete rows between them with one strided copy.
    while source.numel():
        view = destination
        start = offset
        while True:
            row = prod(view.shape[1:])
            first, inner = divmod(start, row)
            count = min(view.shape[0] - first, source.numel() // row)
            if not inner and count:
                break
            view = view[first]
            start = inner
        target = view.narrow(0, first, count)
        length = target.numel()
        torch.Tensor.copy_(target, source[:length].view(target.shape))
        offset += length
        source = source[length:]
