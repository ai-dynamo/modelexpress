# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progressive cold-start donor strategy: stream post-processed chunks as layers finish."""

from __future__ import annotations

import logging

from .. import envs
from ..adapter import StrategyFailed
from ..metadata.publish import _is_p2p_metadata_enabled
from ..nixl_transfer import is_nixl_available
from .base import (
    LoadContext,
    LoadStrategy,
    _as_load_result,
    _metadata_publication_configured,
    unpublish_metadata,
)
from .context import LoadResult

logger = logging.getLogger("modelexpress.strategy_streaming_donor")


class StreamingDonorStrategy(LoadStrategy):
    """Stream layer/chunk weights to waiting followers while loading from storage."""

    name = "streaming-donor"

    def prepare(self, result: LoadResult, ctx: LoadContext) -> None:
        """Donor streaming runs incremental post-load processing inside load()."""

    def finalize(self, result: LoadResult, ctx: LoadContext) -> None:
        """Donor streaming registers NIXL memory and promotes to READY inside load()."""

    def abort(self, result: LoadResult, ctx: LoadContext) -> None:
        """Clean up streaming publication and NIXL state on failure."""
        self.rollback(ctx)

    def rollback(self, ctx: LoadContext) -> None:
        try:
            unpublish_metadata(ctx)
        except Exception:
            logger.debug("Failed to unpublish streaming donor on rollback", exc_info=True)
        if ctx.nixl_manager is not None:
            try:
                ctx.nixl_manager.shutdown()
            except Exception:
                logger.debug("Failed to shut down donor NIXL on rollback", exc_info=True)
            ctx.nixl_manager = None
        ctx.tensors = {}
        ctx.already_published_by_stream = False

    def is_available(self, ctx: LoadContext) -> bool:
        if getattr(ctx, "cold_start_streaming", False) is not True:
            return False
        if getattr(ctx, "skip_rdma", False) is not True:
            return False
        if ctx.is_reload or getattr(ctx, "p2p_role", "main") != "main":
            return False
        if not ctx.p2p_enabled or getattr(ctx, "serve_p2p_source", True) is False:
            return False
        if not envs.MX_P2P_STREAM_COLD_START:
            return False
        if not is_nixl_available():
            return False
        if not ctx.accelerator_backend.supports_rdma_p2p():
            return False
        if not _metadata_publication_configured(ctx):
            return False
        if not _is_p2p_metadata_enabled(ctx.mx_client):
            return False
        if ctx.adapter is None or not hasattr(ctx.adapter, "load_streaming_donor"):
            return False
        return bool(ctx.adapter.can_stream_cold_start_donor(ctx))

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        result = _as_load_result(result)
        logger.info(
            "[Worker %d] Starting progressive cold-start donor streaming "
            "(chunk_bytes=%d, fanout=%d)...",
            ctx.global_rank,
            envs.MX_P2P_STREAM_CHUNK_BYTES,
            envs.MX_P2P_STREAM_TREE_FANOUT,
        )
        try:
            return ctx.adapter.load_streaming_donor(result, ctx)
        except StrategyFailed:
            self.rollback(ctx)
            raise
        except Exception as exc:
            logger.exception(
                "[Worker %d] Progressive streaming donor load failed; falling back",
                ctx.global_rank,
            )
            self.rollback(ctx)
            raise StrategyFailed(str(exc), mutated=True) from exc
