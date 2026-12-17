# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default loading strategy: engine-native disk or hub loading."""

from __future__ import annotations

import logging

from ..adapter import StrategyFailed, StrategyRecoveryError
from .base import LoadContext, NativeLoadStrategy, _as_load_result
from .context import LoadResult
from .streaming_donor_strategy import StreamingDonorStrategy

logger = logging.getLogger("modelexpress.strategy_default")


class DefaultStrategy(NativeLoadStrategy):
    """Load weights via the engine's native fallback loader (or progressive
    cold-start streaming donor when eligible)."""

    name = "default"

    def __init__(self) -> None:
        super().__init__()
        self._streaming_donor = StreamingDonorStrategy()
        self._used_streaming = False

    def is_available(self, ctx: LoadContext) -> bool:
        return super().is_available(ctx)

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        result = _as_load_result(result)
        self._used_streaming = False
        if self._streaming_donor.is_available(ctx):
            try:
                streamed = self._streaming_donor.load(result, ctx)
                self._used_streaming = True
                return streamed
            except StrategyFailed as exc:
                logger.warning(
                    "[Worker %d] Streaming donor fell back to native load (%s)",
                    ctx.global_rank,
                    exc,
                )
                if exc.mutated and ctx.adapter is not None:
                    try:
                        reinitialized = _as_load_result(
                            ctx.adapter.reinit_for_retry(result)
                        )
                        if reinitialized is not result:
                            vars(result).update(vars(reinitialized))
                    except Exception as reinit_err:
                        raise StrategyRecoveryError(
                            f"Failed to reinitialize model after streaming donor fallback: {reinit_err}"
                        ) from reinit_err

        logger.info(f"[Worker {ctx.global_rank}] Loading weights from disk...")
        try:
            result = ctx.adapter.load_via_native(result)
        except Exception as e:
            raise StrategyFailed(str(e), mutated=True) from e

        logger.info(f"[Worker {ctx.global_rank}] Weights loaded from disk")
        return result

    def finalize(self, result: LoadResult, ctx: LoadContext) -> None:
        if self._used_streaming:
            return
        super().finalize(result, ctx)

    def abort(self, result: LoadResult, ctx: LoadContext) -> None:
        if self._used_streaming:
            self._streaming_donor.abort(result, ctx)
            self._used_streaming = False
            return
        super().abort(result, ctx)

    def rollback(self, ctx: LoadContext) -> None:
        if self._used_streaming:
            self._streaming_donor.rollback(ctx)
            self._used_streaming = False
            return
        super().rollback(ctx)
