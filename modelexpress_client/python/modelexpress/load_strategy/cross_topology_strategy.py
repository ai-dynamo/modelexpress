# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-topology loading strategy: load from a running engine with a different layout.

The non-expert tensors stream from the sources' host memory through the engine's own
loader and post-processing, shared across the ranks of a node when
MX_CROSS_TOPOLOGY_PEER_PORT is set: each rank stages its share in its own routed-expert
parameters until every peer has read it. The routed experts are then read GPU to GPU
into their final parameters, which post-processing does not touch. One NIXL agent
serves both.
"""

from __future__ import annotations

import base64
import logging
import time
import uuid

import torch

from .. import envs
from ..adapter import StrategyFailed
from .base import LoadContext, WeightsIteratorLoadStrategy, _as_load_result
from .checkpoint_seed_strategy import _local_fingerprint, _local_revision, _select
from .context import LoadResult

logger = logging.getLogger("modelexpress.strategy_cross_topology")


def _new_manager(device_id: int):
    from ..nixl_transfer import NixlTransferManager

    manager = NixlTransferManager(f"mx-xtopo-{uuid.uuid4().hex[:8]}", device_id)
    manager.initialize()
    return manager


class CrossTopologyStrategy(WeightsIteratorLoadStrategy):
    """Load the main model, or a draft sharing its checkpoint, from the engine ranks in MX_CROSS_TOPOLOGY_URLS.

    A draft takes its own tensors from the sources' checkpoint bytes; sources that serve routed
    experts GPU to GPU do not serve the draft's, so the draft refuses them."""

    name = "cross_topology"

    def __init__(self) -> None:
        self._manifests: list[dict] = []
        self._manager = None
        self._agents: dict[str, str] = {}
        self._dense = None
        self._announced = None
        self._timings: dict[str, float] = {}

    def is_available(self, ctx: LoadContext) -> bool:
        if not super().is_available(ctx) or not envs.MX_CROSS_TOPOLOGY_URLS:
            return False
        if getattr(ctx, "is_reload", False):
            logger.info(f"[Worker {ctx.global_rank}] Cross-topology loading serves cold loads only")
            return False
        if ctx.adapter is None or not ctx.adapter.is_cuda_alike():
            return False
        if ctx.p2p_role == "draft" and not ctx.adapter.uses_main_checkpoint():
            logger.info(f"[Worker {ctx.global_rank}] Cross-topology sources serve no draft of its own checkpoint")
            return False
        return True

    def _shutdown(self) -> None:
        try:
            if self._dense is not None:
                self._dense.release()
        finally:
            if self._manager is not None:
                self._manager.shutdown()
            if self._dense is not None:
                self._dense.close()
            self._manager, self._dense = None, None

    def rollback(self, ctx: LoadContext) -> None:
        # Every rank has reported its load by now, so no node peer still reads this rank's regions.
        if self._dense is not None:
            self._dense.abort()
        if self._announced is not None:
            self._announced.close()
        if self._manager is not None:
            self._manager.shutdown()
        self._manager, self._dense, self._announced = None, None, None

    def load(self, result: LoadResult, ctx: LoadContext) -> LoadResult:
        from ..checkpoint_seed import fetch_manifests
        from ..engines.vllm.cross_topology import (
            DenseStream,
            announce_failure,
            check_expert_format,
            check_sources,
            expert_format,
            gpu_expert_layers,
            node_place,
            plan_expert_reads,
            publication,
            warn_if_old_nixl,
        )

        warn_if_old_nixl()
        result = _as_load_result(result)
        t0 = time.perf_counter()
        error, generations = None, None
        draft = getattr(ctx, "p2p_role", "main") == "draft"
        try:
            manifests = fetch_manifests(envs.MX_CROSS_TOPOLOGY_URLS)
            check_sources(manifests)
            generations = publication(manifests)
            check_expert_format(manifests, expert_format())
            if draft and any(m["cross_topology"]["experts"] for m in manifests):
                raise ValueError("the sources serve routed experts GPU to GPU, which do not include the draft's")
            layers = gpu_expert_layers(result.model, manifests)
            plan_expert_reads(layers, manifests)
            fingerprint = _local_fingerprint(ctx)
            if draft and fingerprint is None:
                raise ValueError("a draft loads from the sources only when its local checkpoint matches theirs")
            t1 = time.perf_counter()
            self._manager = _new_manager(ctx.device_id)
            self._agents = {
                m["agent"]: self._manager.add_remote_agent(base64.b64decode(m["metadata"])) for m in manifests
            }
            t2 = time.perf_counter()
            # A draft's few layers are not worth node sharing, and the main load's peers used the port.
            peer_port = 0 if draft else envs.MX_CROSS_TOPOLOGY_PEER_PORT
            node = node_place() if peer_port else (0, 1)
            regions = [p.view.view(torch.uint8).reshape(-1) for layer in layers for p in layer.params] if peer_port else []
            self._dense = DenseStream(
                manifests,
                self._manager,
                self._agents,
                ctx.target_device,
                ctx.device_id,
                staging_bytes=envs.MX_CHECKPOINT_SEED_STAGING_BYTES,
                expected_fingerprint=fingerprint,
                select=lambda names: _select(ctx, result, names, draft),
                expected_revision=_local_revision(ctx),
                node=node,
                peer_port=peer_port,
                regions=regions,
            )
        except Exception as e:  # noqa: BLE001 - every rank votes, even after a local failure
            error = str(e) or type(e).__name__
        # Ranks that saw different source publications, or any rank that cannot load, stop all of them
        # before any weight is written.
        states = ctx.adapter.all_gather_state((error, generations))
        failures = [f"rank {i}: {e}" for i, (e, _) in enumerate(states) if e is not None]
        if not failures and len({g for _, g in states}) != 1:
            failures = ["target ranks saw different source publications"]
        if failures:
            reason = error or failures[0]
            logger.warning(f"[Worker {ctx.global_rank}] Cross-topology sources unusable: {reason}")
            self.rollback(ctx)
            if envs.MX_CROSS_TOPOLOGY_PEER_PORT and not draft:
                self._announced = announce_failure(envs.MX_CROSS_TOPOLOGY_PEER_PORT)
            raise StrategyFailed(reason, mutated=False)
        logger.info(
            f"[Worker {ctx.global_rank}] Cross-topology node rank {node[0]} of {node[1]}, "
            f"{len(self._dense.plan.chunks)} dense chunks, "
            f"{sum(o is not None for o in self._dense.plan.owners)} shared"
        )
        weights_iter = iter(self._dense)
        try:
            result = ctx.adapter.apply_weight_iter(result, weights_iter)
        except Exception as e:
            logger.warning(f"[Worker {ctx.global_rank}] Cross-topology dense load failed: {e}")
            weights_iter.close()
            self._dense.fail()
            raise StrategyFailed(str(e), mutated=True) from e
        weights_iter.close()
        self._manifests = manifests
        self._timings = {"check_seconds": t1 - t0, "nixl_seconds": t2 - t1, "load_seconds": time.perf_counter() - t0}
        return result

    def post_process(self, result: LoadResult, ctx: LoadContext) -> None:
        from ..engines.vllm.cross_topology import pull_experts

        dense = self._dense
        try:
            t0 = time.perf_counter()
            dense.release()
            t1 = time.perf_counter()
            super().post_process(result, ctx)
            t2 = time.perf_counter()
            experts = pull_experts(result.model, self._manifests, self._manager, self._agents)
            fields = {
                **self._timings,
                **{f"dense_{k}": v for k, v in dense.stats.items()},
                "release_seconds": t1 - t0,
                "post_process_seconds": t2 - t1,
                **{f"expert_{k}": v for k, v in experts.items()},
            }
        finally:
            self._shutdown()
        if ctx.target_device.type == "cuda":
            torch.cuda.empty_cache()
            fields["free_gib"] = torch.cuda.mem_get_info(ctx.target_device)[0] / 2**30
        text = " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in fields.items())
        logger.info(f"[Worker {ctx.global_rank}] CROSS_TOPOLOGY_RECEIVED {text}")
