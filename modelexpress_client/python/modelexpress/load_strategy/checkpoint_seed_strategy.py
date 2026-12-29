# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-seed loading strategy: stream the raw checkpoint from seed processes.

A seed (``python -m modelexpress.checkpoint_seed``) holds the checkpoint's
safetensors bytes in host memory. Every worker, whatever its tensor, expert or
pipeline layout, reads the tensors over RDMA and hands them to the engine's own
loader, so sharding, fusion and quantization post-processing are the engine's,
as for a disk load. Runs after the same-geometry RDMA path, which is faster when
a matching peer serves, and before the local-disk strategies.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .. import envs
from ..adapter import StrategyFailed
from .base import LoadContext, WeightsIteratorLoadStrategy, _as_load_result
from .context import LoadResult

logger = logging.getLogger("modelexpress.strategy_checkpoint_seed")


def _local_checkpoint(ctx: LoadContext) -> Path | None:
    # An engine that loads its weights from elsewhere than its model path names them here; when that is
    # not a local directory (a Hub ID, an object store), there are no local files to compare.
    weights = getattr(ctx.model_config, "model_weights", None)
    if weights:
        return Path(str(weights)) if Path(str(weights)).is_dir() else None
    for attr in ("model_path", "model"):
        value = getattr(ctx.model_config, attr, None)
        if value and Path(str(value)).is_dir():
            return Path(str(value))
    return None


def _local_fingerprint(ctx: LoadContext) -> str | None:
    """The checkpoint fingerprint of the model's local files, when they exist."""
    from ..checkpoint_seed import checkpoint_files, checkpoint_fingerprint

    path = _local_checkpoint(ctx)
    if path is None:
        return None
    # Index without weight files (a snapshot that skipped weights): nothing local to compare.
    try:
        return checkpoint_fingerprint(checkpoint_files(path))
    except FileNotFoundError:
        return None


def _local_revision(ctx: LoadContext) -> str | None:
    """The revision this worker loads, or None when unknown."""
    from ..checkpoint_seed import checkpoint_revision

    return checkpoint_revision(_local_checkpoint(ctx), getattr(ctx.model_config, "revision", None))


def _select(ctx: LoadContext, result: LoadResult, names, draft: bool) -> set[str] | None:
    chosen = ctx.adapter.select_checkpoint_tensors(result, names)
    if draft and chosen is None:
        raise ValueError("the engine selects no tensors for this draft, which would stream the whole checkpoint")
    if draft and not chosen:
        raise ValueError("the engine selects none of the checkpoint's tensors for this draft")
    return chosen


class CheckpointSeedStrategy(WeightsIteratorLoadStrategy):
    """Load the main model by streaming the checkpoint from MX_CHECKPOINT_SEED_URLS."""

    name = "checkpoint_seed"

    def is_available(self, ctx: LoadContext) -> bool:
        if not super().is_available(ctx):
            return False
        if not envs.MX_CHECKPOINT_SEED_URLS:
            return False
        if ctx.adapter is None or not ctx.adapter.is_cuda_alike():
            logger.info(f"[Worker {ctx.global_rank}] Checkpoint seed loading requires a CUDA device, skipping")
            return False
        return True

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        from ..checkpoint_seed import stream_from_seeds

        result = _as_load_result(result)
        urls = envs.MX_CHECKPOINT_SEED_URLS
        try:
            fingerprint = _local_fingerprint(ctx)
        except Exception as e:
            raise StrategyFailed(f"cannot fingerprint the local checkpoint: {e}", mutated=False) from e
        draft = getattr(ctx, "p2p_role", "main") == "draft"
        # A draft of its own checkpoint must not take the main model's tensors from the seeds: headers and
        # MX_MODEL_REVISION cannot tell two fine-tunes apart, so the engine must confirm the shared checkpoint.
        if draft and (fingerprint is None or not ctx.adapter.uses_main_checkpoint()):
            raise StrategyFailed("a draft loads from seeds only when it shares the main model's checkpoint", mutated=False)
        if fingerprint is None:
            logger.info(f"[Worker {ctx.global_rank}] No local checkpoint headers; trusting the seed's checkpoint")
        revision = _local_revision(ctx)
        if revision is None:
            logger.warning(
                f"[Worker {ctx.global_rank}] Unknown checkpoint revision; trusting the seed's. "
                "Set MX_MODEL_REVISION to refuse seeds of another revision"
            )
        stats: dict = {}
        weights_iter = stream_from_seeds(
            urls,
            ctx.target_device,
            ctx.device_id,
            staging_bytes=envs.MX_CHECKPOINT_SEED_STAGING_BYTES,
            expected_fingerprint=fingerprint,
            stats=stats,
            select=lambda names: _select(ctx, result, names, draft),
            expected_revision=revision,
        )
        try:
            first = next(weights_iter)
        except StopIteration:
            raise StrategyFailed("checkpoint seeds served no tensors", mutated=False) from None
        except Exception as e:
            logger.warning(f"[Worker {ctx.global_rank}] Checkpoint seed unavailable, falling through: {e}")
            raise StrategyFailed(str(e), mutated=False) from e

        def chained():
            yield first
            yield from weights_iter

        try:
            result = ctx.adapter.apply_weight_iter(result, chained())
        except Exception as e:
            logger.warning(f"[Worker {ctx.global_rank}] Checkpoint seed loading failed, falling through: {e}")
            raise StrategyFailed(str(e), mutated=True) from e
        finally:
            weights_iter.close()
        logger.info(
            f"[Worker {ctx.global_rank}] CHECKPOINT_SEED_RECEIVED bytes={stats.get('bytes', 0)} "
            f"seconds={stats.get('seconds', 0.0):.2f} files={stats.get('files', 0)} chunks={stats.get('chunks', 0)} "
            f"revision={stats.get('revision')} "
            f"tensors={stats.get('tensors', 0)} skipped={stats.get('skipped', 0)} "
            + " ".join(f"{k}={stats.get(f'{k}_seconds', 0.0):.2f}" for k in ("post", "wait", "sync", "consumer"))
        )
        return result
