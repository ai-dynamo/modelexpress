# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ModelStreamer loading strategy: stream safetensors via runai-model-streamer.

Supports object storage (S3, GCS, Azure Blob) and local filesystem paths.
File resolution and tensor iteration are delegated to the engine adapter so
native loader integrations stay engine-specific.
"""

from __future__ import annotations

import importlib.util
import logging
from typing import Iterator

import torch

from .. import envs
from ..adapter import EngineAdapter, StrategyFailed, StrategyRecoveryError
from .base import LoadContext, WeightsIteratorLoadStrategy, _as_load_result
from .context import LoadResult

logger = logging.getLogger("modelexpress.strategy_model_streamer")


def _resolve_model_uri(ctx: LoadContext) -> str:
    """Resolve the model URI used by ModelStreamer across engine configs."""
    if ctx.model_streamer_uri:
        return ctx.model_streamer_uri
    if ctx.p2p_role == "draft" and ctx.publication_namespace:
        model_uri = envs.MX_DRAFT_MODEL_URI
        if (
            not model_uri
            and ctx.adapter is not None
            and ctx.adapter.uses_main_checkpoint()
        ):
            model_uri = envs.MX_MODEL_URI
    else:
        model_uri = envs.MX_MODEL_URI
    if model_uri:
        return model_uri
    for attr in ("model_weights", "model", "model_path"):
        value = getattr(ctx.model_config, attr, None)
        if value:
            return value
    return ""


class ModelStreamerStrategy(WeightsIteratorLoadStrategy):
    """Load weights by streaming safetensors via runai-model-streamer.

    Explicit per-load URIs take precedence. Independent drafts use
    MX_DRAFT_MODEL_URI, or inherit MX_MODEL_URI when the
    adapter confirms a shared checkpoint, then fall back to their own config.
    Main and legacy shared drafts require MX_MODEL_URI. Engine adapters provide
    the concrete ModelStreamer iterator.
    """

    name = "model_streamer"
    requires = WeightsIteratorLoadStrategy.requires + (
        EngineAdapter.build_model_streamer_weight_iter,
    )

    def supports_explicit_uri(self, ctx: LoadContext) -> bool:
        """Return whether this engine can stream a caller-supplied URI."""
        if not super().is_available(ctx):
            return False
        if importlib.util.find_spec("runai_model_streamer") is None:
            logger.info(
                f"[Worker {ctx.global_rank}] runai_model_streamer not installed, skipping"
            )
            return False
        return True

    def is_available(self, ctx: LoadContext) -> bool:
        if not self.supports_explicit_uri(ctx):
            return False
        model_uri = (
            _resolve_model_uri(ctx)
            if ctx.p2p_role == "draft" and ctx.publication_namespace
            else envs.MX_MODEL_URI
        )
        if not model_uri:
            logger.info(
                f"[Worker {ctx.global_rank}] No streaming URI configured, skipping model streamer"
            )
            return False
        return True

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        model_uri = _resolve_model_uri(ctx)
        if not model_uri:
            raise StrategyFailed("ModelStreamer model URI is not configured", mutated=False)
        return self.load_uri(result, ctx, model_uri)

    def load_uri(
        self,
        result: LoadResult,
        ctx: LoadContext,
        model_uri: str,
    ) -> LoadResult:
        """Load from an explicit URI without consulting ``MX_MODEL_URI``."""
        result = _as_load_result(result)

        logger.info(f"[Worker {ctx.global_rank}] Attempting model streamer loading from {model_uri}")
        try:
            weights_iter = self._stream_weights(model_uri, ctx, result.model)
        except Exception as e:
            logger.warning(
                f"[Worker {ctx.global_rank}] Model streamer loading failed, falling through: {e}"
            )
            raise StrategyFailed(str(e), mutated=False) from e

        try:
            result = ctx.adapter.apply_weight_iter(result, weights_iter)
        except Exception as e:
            # The failed loader's traceback can keep staging buffers alive
            # until after the next strategy allocates its model.
            close = getattr(weights_iter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as cleanup_error:
                    raise StrategyRecoveryError(
                        f"[Worker {ctx.global_rank}] Failed to close ModelStreamer "
                        "weight iterator before retry"
                    ) from cleanup_error
            logger.warning(
                f"[Worker {ctx.global_rank}] Model streamer loading failed, falling through: {e}"
            )
            raise StrategyFailed(str(e), mutated=True) from e

        logger.info(f"[Worker {ctx.global_rank}] Model streamer weight loading complete")
        return result

    def _stream_weights(
        self,
        model_uri: str,
        ctx: LoadContext,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        logger.info(f"[Worker {ctx.global_rank}] Streaming weights from {model_uri}")
        yield from ctx.adapter.build_model_streamer_weight_iter(
            model_uri,
            model=model,
        )
