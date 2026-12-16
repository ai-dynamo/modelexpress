# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""InstantTensor loading strategy: fast local safetensors via the instanttensor library.

Loads the model's own safetensors directly onto CUDA using distributed loading,
pipelined prefetching, and direct I/O (with GPUDirect Storage when available).
Weight resolution and tensor iteration are delegated to the engine adapter,
which reuses vLLM's built-in ``--load-format instanttensor`` path.
"""

from __future__ import annotations

import importlib.util
import logging
from contextlib import ExitStack

from .. import envs
from ..adapter import EngineAdapter, StrategyFailed
from .base import LoadContext, WeightsIteratorLoadStrategy, _as_load_result
from .context import LoadResult

logger = logging.getLogger("modelexpress.strategy_instant_tensor")

def _has_model_uri() -> bool:
    """Return whether MX_MODEL_URI names a source for ModelStreamer."""
    return bool((envs.MX_MODEL_URI or "").strip())


class InstantTensorStrategy(WeightsIteratorLoadStrategy):
    """Load weights from local safetensors via the instanttensor library.

    Runs right after the RDMA (P2P) strategy: when no peer source is serving,
    InstantTensor is the fastest local-disk path before falling back to
    ModelStreamer, GDS, or the default loader. Unlike ModelStreamer it needs no
    streaming URI; the engine resolves the model's own weight files.

    Enabled by default and gated by ``MX_INSTANT_TENSOR``. Setting
    ``MX_MODEL_URI``, to an object store or a local path, skips this strategy
    so ModelStreamer loads that source. InstantTensor also requires the ``instanttensor`` package,
    a CUDA-like device, and an engine adapter that implements its iterator.
    """

    name = "instant_tensor"
    requires = WeightsIteratorLoadStrategy.requires + (
        EngineAdapter.build_instanttensor_weight_iter,
    )

    def is_available(self, ctx: LoadContext) -> bool:
        if not super().is_available(ctx):
            return False
        if not envs.MX_INSTANT_TENSOR:
            logger.info(
                f"[Worker {ctx.global_rank}] MX_INSTANT_TENSOR disabled, skipping instant tensor"
            )
            return False
        if _has_model_uri():
            logger.info(
                f"[Worker {ctx.global_rank}] MX_MODEL_URI is set, "
                "skipping instant tensor in favor of model streamer"
            )
            return False
        if importlib.util.find_spec("instanttensor") is None:
            logger.info(
                f"[Worker {ctx.global_rank}] instanttensor not installed, skipping instant tensor"
            )
            return False
        if ctx.adapter is None or not ctx.adapter.is_cuda_alike():
            logger.info(
                f"[Worker {ctx.global_rank}] InstantTensor requires a CUDA device, skipping"
            )
            return False
        if (
            getattr(ctx, "cold_start_streaming", False) is True
            and getattr(ctx, "skip_rdma", False) is True
            and ctx.adapter.can_stream_cold_start_donor(ctx)
        ):
            logger.info(
                f"[Worker {ctx.global_rank}] Progressive cold-start donor streaming active, "
                "skipping whole-model InstantTensor"
            )
            return False
        return True

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        result = _as_load_result(result)
        logger.info(f"[Worker {ctx.global_rank}] Attempting InstantTensor loading")
        try:
            weights_iter = ctx.adapter.build_instanttensor_weight_iter(model=result.model)
        except Exception as e:
            logger.warning(
                f"[Worker {ctx.global_rank}] InstantTensor iterator setup failed, "
                f"falling through: {e}"
            )
            raise StrategyFailed(str(e), mutated=False) from e

        try:
            with ExitStack() as cleanup:
                close = getattr(weights_iter, "close", None)
                if close is not None:
                    cleanup.callback(close)
                result = ctx.adapter.apply_weight_iter(result, weights_iter)
        except Exception as e:
            logger.warning(
                f"[Worker {ctx.global_rank}] InstantTensor loading failed, falling through: {e}"
            )
            raise StrategyFailed(str(e), mutated=True) from e

        logger.info(f"[Worker {ctx.global_rank}] InstantTensor weight loading complete")
        return result
